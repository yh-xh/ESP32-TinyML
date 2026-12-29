# 迁移学习与微调

[← 返回目录](README.md)

> 适用场景：手头数据不够从零训练一个大模型，想复用已有预训练模型。
> 本文讲迁移学习的思路、Keras 代码骨架和端侧部署注意事项；训练与保存的通用步骤见 [训练与保存 runbook](training-runbook.md)，TFLM 内存见 [arena.md](arena.md)。

---

## 一句话

**迁移学习**是把在一个任务或数据集上训练好的模型（通常是 backbone）当成通用特征提取器，迁移到新任务上。

最常见的流程是：

```text
预训练 backbone（冻结）
      ↓
新分类头 / 新任务头（随机初始化，训练）
      ↓
（可选）解冻部分或全部层，用较小学习率微调
```

它省的不是“模型文件大小”，而是**训练数据、训练时间和算力**：预训练模型已经学会了边缘、纹理、形状等通用特征，新任务通常只需要学少量领域差异。

---

## 什么时候适合用

| 情况 | 建议 |
|---|---|
| 目标数据少、和预训练数据比较相似（例如自然图像） | 首选：冻结 backbone，只训练新头 |
| 目标数据稍多、领域有一些差异 | 解冻后几层，用较小学习率微调 |
| 目标数据很多、领域差异很大 | 全量微调，或从头训练 |
| 目标数据极少、和预训练领域完全不同 | 预训练特征可能没用，先验证小模型/手工特征；不要盲目迁移 |
| 端侧 Flash/RAM/延迟很紧 | 选小 backbone，或蒸馏/量化/自建小模型；迁移不会自动让模型变小 |

判断顺序通常是：

1. 先做一个**冻结 backbone + 新头**的 baseline；
2. 看训练/验证曲线；
3. 如果欠拟合，再解冻少量顶层做微调；
4. 仍然不够，再考虑换 backbone 或从头训练。

---

## 两种基本方式

### 1. 特征提取：冻结 backbone

```python
base.trainable = False
```

- backbone 的权重不更新，只当特征提取器；
- 只训练新加的分类头/回归头；
- 训练快、需要的目标数据少、不容易破坏预训练特征；
- 如果目标数据和预训练领域差得远，冻结特征可能不够用。

### 2. 微调：解冻部分层

```python
for layer in base.layers[-20:]:
    layer.trainable = True
```

- 让靠近输出的几层适应新任务；
- 通常用比训练新头更小的学习率；
- 解冻后要重新 `compile`；
- 小数据集上不要一上来全解冻，容易过拟合或破坏预训练特征。

> 常见做法：先冻结训练几轮，让新头稳定；再解冻顶层，用低学习率继续训练。

---

## Keras 代码骨架

下面以 `MobileNetV2` 为例，输入假设是 `96×96×3` 的 RGB 图像。实际项目可以换成 `MobileNetV1`、`EfficientNet-Lite` 或你自己的 backbone。

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMG_SIZE = (96, 96)
NUM_CLASSES = 2

# 1. 加载预训练 backbone，去掉原来的分类头
base = keras.applications.MobileNetV2(
    input_shape=(*IMG_SIZE, 3),
    include_top=False,
    weights="imagenet",
    pooling="avg",
)
base.trainable = False

# 2. 新模型：预处理 + backbone + 新分类头
inputs = keras.Input(shape=(*IMG_SIZE, 3))

# ImageNet 预训练权重通常需要它自己的预处理。
# 如果输入已经是 0~1，不要再重复调用 preprocess_input；
# 训练、验证、端侧推理必须使用同一套预处理。
x = keras.applications.mobilenet_v2.preprocess_input(inputs)

# training=False：冻结 backbone 时让 BatchNorm 走推理模式
x = base(x, training=False)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = keras.Model(inputs, outputs)

model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# 3. 先只训练新头
history = model.fit(train_ds, validation_data=val_ds, epochs=10)
```

### 再解冻顶层微调

```python
# 只解冻 backbone 的最后一部分层
for layer in base.layers[-20:]:
    layer.trainable = True

# 修改 trainable 后必须重新 compile
model.compile(
    optimizer=keras.optimizers.Adam(1e-5),   # 微调学习率要小
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

history = model.fit(train_ds, validation_data=val_ds, epochs=10)
```

要点：

- 冻结/解冻状态改变后要重新 `compile`，否则优化器看到的可训练变量不会更新；
- 微调学习率通常比训练新头小 10~100 倍；
- 解冻包含 BatchNorm 的层时要小心：小数据集上 BN 的统计量容易不稳定，可以先保持 BN 冻结，或使用较小学习率；
- 微调后仍要用验证集早停，用测试集只评估一次。

---

## 输入形状和预处理必须对齐

预训练模型不是随便喂什么输入都行：

- **通道数**：ImageNet 预训练模型通常期望 3 通道 RGB。输入如果是灰度图，不能直接把 1 通道塞进去；
  - 可以复制成 3 通道（代价是语义上有重复），或修改第一层卷积并放弃对应预训练权重，或直接用自建小 CNN 从头训练；
- **尺寸**：模型有 `input_shape`；输入尺寸改变时，分类头或全连接层可能受影响，卷积 backbone 加 GAP 对新尺寸相对灵活，但特征分布会变；
- **范围/归一化**：要确认预训练权重期待的是 `[0,255]`、`[0,1]`、`[-1,1]` 还是 ImageNet mean/std；
- **颜色顺序**：RGB/BGR、通道顺序要和训练时一致；
- **训练/推理一致**：如果预处理在训练脚本里，端侧 C 代码要按相同常数、顺序和舍入方式复现；如果预处理层已经放进模型，端侧不要再做一遍。

详见 [预处理层与部署限制](keras/README.md) 和 [预处理对齐](tfdata.md#和-esp32-的关系)。

---

## 端侧部署（TFLite / TFLM）

迁移学习得到的是一个普通 Keras 模型，导出和量化流程不变，但要注意：

- **模型大小不会自动变小**：迁移学习只是训练策略；backbone 的参数量还在；MCU 上仍要选小模型、量化、必要时蒸馏/剪枝；
- **算子支持**：确认预训练 backbone 用到的算子（例如 DepthwiseConv2D、Resize、Mean）在目标 TFLM 版本和 `MicroMutableOpResolver` 里已注册；
- **量化**：先用目标域训练集做代表数据集做 int8 校准；量化后检查精度下降；迁移学习的预训练特征可能对量化更敏感，需要实际测；
- **输入 dtype / scale / zero_point**：上板时输入 tensor 的实际 dtype 和量化参数要和预处理匹配；
- **许可**：预训练权重的许可证要确认，尤其是商业项目；
- **模型卡**：记录 backbone、预训练数据、冻结/解冻策略、目标数据、输入尺寸、量化方式和实测指标。

迁移学习在端侧更常见的做法是：

```text
选小 backbone（MobileNetV1/V2、EfficientNet-Lite 等）
  → 冻结 + 新分类头训练
  → 可选顶层微调
  → int8 量化
  → 检查算子、大小、arena、延迟
```

如果目标任务很小、数据也少，**从零训练一个小 CNN** 有时比迁移一个过大的 backbone 更合适。

---

## 常见坑

- 训练前忘了把 ImageNet 预处理对齐，验证集又用了另一套归一化；
- 灰度图强行套 3 通道预训练模型，输入语义不匹配；
- 只改了 `layer.trainable` 却忘记重新 `compile`；
- 一开始就全量微调，学习率还很大，把预训练权重破坏掉；
- 小数据集上让 BatchNorm 跟着大量更新，训练不稳定；
- 拿测试集调冻结层数、学习率或早停；
- 以为迁移学习能替代数据质量：标签错、类别不平衡、分布泄漏仍然存在；
- 以为迁移后模型一定适合 MCU：backbone 可能太大、算子可能不支持、量化可能掉精度；
- 忽略预训练模型许可证和输入通道/尺寸要求。

---

## 检查清单

- [ ] 输入尺寸、通道、颜色顺序、预处理与预训练权重一致；
- [ ] 先冻结 backbone 训练新头，再决定是否微调；
- [ ] 修改 `trainable` 后重新 `compile`；
- [ ] 微调使用较小学习率；
- [ ] 验证集早停，测试集只评估一次；
- [ ] 记录 backbone、冻结策略、学习率和数据划分；
- [ ] 导出 `.tflite` 前检查输入签名、算子、大小和量化；
- [ ] 板端预处理和训练侧逐项对齐。

---

## 记住

预训练 backbone 提供通用特征，新任务头负责新分类；先冻结、再低学习率微调；输入预处理不能错；迁移学习省的是训练数据和算力，不是端侧模型大小。
