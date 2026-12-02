# 不规则张量（Ragged tensors）

[← 返回目录](README.md)

## 一句话

普通张量要求每一行长度相同；不规则张量允许每一行长度不同，用来表示变长序列，不浪费 padding。

## 先建立心智模型

变长数据有两种处理方式：

```text
padding：补到最长，用 mask 标记填充
ragged ：每行只存真实长度，不补
```

padding 是「用空间换简单」，ragged 是「用结构换空间」。选择取决于长度分布、算子支持、部署目标。

## padding vs ragged

| 维度 | padding | ragged |
|---|---|---|
| 形状 | 固定矩形 | 每行长度不同 |
| 内存 | 补零浪费 | 只存真实值 |
| 计算 | 对填充也计算（除非 mask） | 只算真实值 |
| 算子支持 | 几乎全部 | 有限 |
| Keras/部署 | 兼容性好 | 支持有限 |
| 实现复杂度 | 低 | 高 |
| 适合 | 长度差异小、要部署 | 长度差异大、PC 训练 |

## 内部表示

`tf.RaggedTensor` 的核心是：

- `values`：把所有行的元素展平成一维；
- `row_splits`：每一行在展平数组里的起始位置（长度是行数 + 1）；
- `row_lengths`：每行长度（由 row_splits 推导）。

例如：

```text
行 1: [1, 2]
行 2: [3]
行 3: [4, 5, 6]

values     = [1, 2, 3, 4, 5, 6]
row_splits = [0, 2, 3, 6]
row_lengths= [2, 1, 3]
```

`shape` 是 `(3, None)`：第一维已知，第二维不固定。`bounding_shape` 给出能包住所有行的最小矩形；`.to_tensor()` 会补零到 bounding shape。

ragged 的 rank 可以大于 2，支持嵌套变长结构；但越复杂，算子支持越少。

## 构造和转换

- `tf.ragged.constant([[1, 2], [3], [4, 5, 6]])`：从 Python 嵌套列表创建。
- `tf.RaggedTensor.from_row_lengths(values, row_lengths)`：从展平值和每行长度创建。
- `tf.RaggedTensor.from_tensor(x, lengths=...)`：从普通张量按长度切。
- `.to_tensor()`：补零成普通张量，默认补 0；可以指定 `default_value`。
- `.to_sparse()`：转成稀疏张量。
- `.row_lengths()` / `.row_splits()`：取每行长度/边界。

padding 的 0 和真实值 0 可能混淆，所以转 dense 后通常还要配 mask：

```text
mask = tf.sequence_mask(row_lengths, maxlen)
```

## 能做什么

- 逐元素运算、算术；
- 按行归约，如 `tf.reduce_sum(rt, axis=1)`；
- `tf.ragged.map_flat_values`：对展平后的值做变换；
- `tf.ragged.row_splits`、`tf.ragged.range` 等专用操作；
- 拼接、切片、转换等基础操作；
- 部分 Keras 层支持 ragged 输入（Embedding、RNN 等，具体看版本）。

不是所有 TF 算子都支持 ragged。遇到 `Unsupported`、自动转 dense、或者结果 shape 不对，先查当前版本的支持列表，或者直接退回 padding + mask。

## 梯度和训练

ragged 的很多操作支持梯度，但不是全部：

- 逐元素、map_flat_values、部分归约可以反传；
- 某些形状操作、跨行操作可能没有梯度；
- 转 dense / 转 sparse 的边界可能引入额外操作。

训练时如果遇到 `None` 梯度，先检查操作是否支持 ragged，必要时转 dense + mask。

## 性能

- ragged 省掉 padding 的存储和计算，尤其是长度差异很大时；
- 但 ragged 操作通常比 dense 慢：行分割、变长调度、不规则的 kernel 支持；
- GPU 上对 ragged 的优化有限，很多操作会退化为循环或 dense；
- 转换（to_tensor/to_sparse）本身有成本。

长度差异不大时，padding 更简单也更快；差异巨大且内存受限时，ragged 才有明显价值。

## 文本/序列里的典型用法

- 文本分类：句子长度不同，Embedding 输入可以是 ragged；
- 序列标注：每个 token 一个标签，ragged 的 values 和标签对齐；
- 传感器事件：每次事件数量不同；
- 变长音频/振动窗口。

Keras 中常见两种路线：

1. 直接给 Embedding/RNN 喂 ragged（支持时）；
2. 数据管道里 padding + mask，模型用 mask 屏蔽填充。

后者兼容性更好，尤其是要转 TFLite 时。

## 和稀疏张量的区别

| 维度 | ragged | sparse |
|---|---|---|
| 关注点 | 每行长度不同 | 矩形内大部分为 0 |
| 表示 | values + row_splits | indices + values + dense_shape |
| 典型数据 | 文本、事件序列 | 词袋、one-hot、推荐矩阵 |
| 部署支持 | 很有限 | 很有限 |

一个是「变长」，一个是「多零」，不要混用。

## 和 ESP32 / TFLite 的关系

TFLite 对 ragged 的支持非常有限，TFLM 基本没有。面向 MCU 部署时：

- 训练阶段可以用 ragged 做实验；
- 导出前转成固定 shape 的稠密张量（padding + mask），或者把「变长」在数据管道里切成固定窗口；
- 板端只接收固定 shape 的输入；
- 预处理（padding 长度、归一化、窗口大小）要和训练一致。

## 常见坑

- 以为 ragged 可以随便喂给所有层/算子；先查支持。
- `.to_tensor()` 补 0 后忘了 mask，模型把 padding 当真实数据。
- 用 `bounding_shape` 当真实 shape；它只是能包住所有行的矩形。
- 在 `tf.function` 里对 ragged 做动态 shape 操作，导致重录或图不支持。
- 把 ragged 直接送去 TFLite 转换。
- 长度分布极端时，ragged 的调度开销反而更大。

## 学完能做什么

### 必须能不看资料解释 / 写出来

1. ragged 和 padding 的取舍。
2. `values` / `row_splits` / `row_lengths` 的关系。
3. shape `(n, None)` 和 `bounding_shape` 的含义。
4. `.to_tensor()` 为什么要配 mask。
5. 为什么 TFLite 部署前要转固定 shape。

### 应该理解

- ragged 在内存和计算上的优势与代价。
- 为什么不是所有算子都支持 ragged。
- Keras 里 ragged 和 padding+mask 的两种路线。
- 梯度支持为什么是部分的。

### 知道即可

- 嵌套 ragged（rank > 2）；
- `tf.ragged` 命名空间下的专用操作；
- row_splits_dtype；
- 底层 kernel 实现。

## 和 ESP32 路线的关系

ragged 是 PC 端处理变长序列的便利工具，不是部署格式。能 padding + mask 解决，就不一定要引入 ragged。转 TFLite 前一定要回到固定 shape。

## 记住

ragged 是 PC 端处理变长序列的便利工具，不是部署格式。
能 padding + mask 解决，就不一定要引入 ragged。
转 TFLite 前一定要回到固定 shape。
先看支持列表，再决定用 ragged 还是 dense + mask。

官方页面：<https://www.tensorflow.org/guide/ragged_tensor?hl=zh-cn>
