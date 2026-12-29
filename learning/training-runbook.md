# 模型训练与保存：操作步骤

[← 返回目录](README.md)

> 范围：假设数据已经准备好，从“加载数据、搭模型、训练、评估”走到“保存 `.keras` 模型”为止。
> 不包含 TFLite 转换、量化和上板，那些是保存之后的下一步。

这份文档按操作顺序写：每一步做什么、为什么、产出什么。最后给一份可以直接改的完整脚本，以及图像和 IMU 两种输入模板。

> 本文的模型都用 **Keras Functional API** 构建（`keras.Input` → 层调用 → `keras.Model(inputs, outputs)`），训练使用 **Keras 高层 API**（`compile` / `fit` / `evaluate` / `predict`、回调、`save`）。不写自定义 `train_step`，也不手写 `GradientTape` 循环；需要自定义循环时看 [训练循环](tensorflow-basics/basic_training_loops.md)。

---

## 0. 先确认数据长什么样

训练之前，先固定三件事：

1. **输入 shape**：比如图像 `(96, 96, 1)`，IMU `(200, 3)`；
2. **标签顺序**：比如 `0 = notperson`，`1 = person`，顺序不能中途改；
3. **数据划分**：train / val / test 三份已经分好，test 不参与调参。

推荐目录：

```text
project/
├── data/
│   ├── train/
│   │   ├── notperson/
│   │   └── person/
│   ├── val/
│   │   ├── notperson/
│   │   └── person/
│   └── test/
│       ├── notperson/
│       └── person/
├── train.py
└── artifacts/
    ├── model.keras
    ├── model.weights.h5
    ├── training_log.csv
    ├── history.json
    └── model_card.md
```

如果是 NumPy 数组，对应的是：

```text
x_train (N, 96, 96, 1)   y_train (N,)
x_val   (M, 96, 96, 1)   y_val   (M,)
x_test  (K, 96, 96, 1)   y_test  (K,)
```

划分原则：按人、场次、设备、场景划分，不要让同一段录像的相邻帧同时出现在 train 和 test。

---

## 1. 固定随机种子和环境

```python
import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
keras.utils.set_random_seed(SEED)
```

说明：

- `set_random_seed` 固定 Python、NumPy、TensorFlow 的随机种子；
- `shuffle` 的 seed 也要固定；
- 需要严格可复现时再开 `tf.config.experimental.enable_op_determinism()`，但会变慢；
- 记录 TensorFlow / Keras 版本，便于以后复现。

```python
print("TensorFlow:", tf.__version__)
```

---

## 2. 加载数据

### 2.1 图像目录

用 `image_dataset_from_directory`，最省事：

```python
IMG_SIZE = (96, 96)
BATCH_SIZE = 32
CLASS_NAMES = ["notperson", "person"]   # 标签顺序必须固定

def load_split(path, shuffle):
    return keras.utils.image_dataset_from_directory(
        path,
        labels="inferred",
        class_names=CLASS_NAMES,
        color_mode="grayscale",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=shuffle,
        seed=SEED if shuffle else None,
    )

train_raw = load_split("data/train", shuffle=True)
val_raw   = load_split("data/val",   shuffle=False)
test_raw  = load_split("data/test",  shuffle=False)
```

检查一下形状和标签：

```python
for images, labels in train_raw.take(1):
    print("images:", images.shape, images.dtype)
    print("labels:", labels.shape, labels.dtype)
```

`label_mode="int"` 下标签是整数，后面配 `SparseCategoricalCrossentropy`。

### 2.2 NumPy 数组

```python
train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
val_ds   = tf.data.Dataset.from_tensor_slices((x_val, y_val))
test_ds  = tf.data.Dataset.from_tensor_slices((x_test, y_test))
```

### 2.3 IMU 数组

```python
# x_imu: (N, 200, 3), y_imu: (N,)
train_ds = (
    tf.data.Dataset.from_tensor_slices((x_imu_train, y_imu_train))
    .shuffle(len(x_imu_train), seed=SEED)
    .batch(64)
    .prefetch(tf.data.AUTOTUNE)
)
```

---

## 3. 预处理与数据增强

### 3.1 归一化

图像 `uint8` 在 `0–255`，先转 `float32` 再除以 255：

```python
def normalize(images, labels):
    return tf.cast(images, tf.float32) / 255.0, labels

train_ds = train_raw.map(normalize, num_parallel_calls=tf.data.AUTOTUNE)
val_ds   = val_raw.map(normalize, num_parallel_calls=tf.data.AUTOTUNE)
test_ds  = test_raw.map(normalize, num_parallel_calls=tf.data.AUTOTUNE)
```

IMU 用训练集统计 mean/std，再套到 train/val/test：

```python
mean = x_imu_train.mean(axis=(0, 1), keepdims=True)
std = x_imu_train.std(axis=(0, 1), keepdims=True) + 1e-6
x_imu_train = (x_imu_train - mean) / std
x_imu_val   = (x_imu_val - mean) / std
x_imu_test  = (x_imu_test - mean) / std
```

统计量要保存下来，后面端侧对齐要用。

### 3.2 训练集增强

只对 train 做；验证和测试不做随机增强：

```python
def augment(images, labels):
    images = tf.image.random_flip_left_right(images)
    images = tf.image.random_brightness(images, 0.08)
    return images, labels

train_ds = train_ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
```

最后统一 `batch` 和 `prefetch`：

```python
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds   = val_ds.prefetch(AUTOTUNE)
test_ds  = test_ds.prefetch(AUTOTUNE)
```

注意：`image_dataset_from_directory` 返回的数据集已经 `batch` 过了，后面 `fit` 不要再传 `batch_size`。

---

## 4. 搭模型

这里用的是 **Keras Functional API**：`keras.Input` 定义输入，层调用连边，最后用 `keras.Model(inputs, outputs)` 封装。不是 `Sequential`，也不是 `Model` 子类化；后两种写法的 `compile` / `fit` / 保存步骤不变，只是搭模型那一段不同。

先跑一个简单的小 CNN，把 shape 核对清楚，再考虑加大：

```python
def build_model(input_shape=(96, 96, 1), num_classes=2):
    inputs = keras.Input(shape=input_shape)

    x = layers.Conv2D(16, 3, padding="same", activation="relu")(inputs)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs)

model = build_model()
model.summary()
```

核对：

- 输入是 `(96, 96, 1)`，不含 batch；
- 输出是 `(2,)`，对应两个类别；
- 参数量是否在 Flash / RAM 预算内；
- 最后一层是 `softmax`，配 `SparseCategoricalCrossentropy`（标签是整数）。

IMU 模板（同样是 Functional API）：

```python
def build_imu_model(input_shape=(200, 3), num_classes=3):
    inputs = keras.Input(shape=input_shape)

    x = layers.Conv1D(16, 5, padding="same", activation="relu")(inputs)
    x = layers.MaxPooling1D(4)(x)

    x = layers.Conv1D(32, 5, padding="same", activation="relu")(x)
    x = layers.MaxPooling1D(4)(x)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.2)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs)
```

---

## 5. compile：指定优化器、损失、指标

`compile`、后面的 `fit` / `evaluate` / `predict` 都是 **Keras 高层 API**：前向、算 loss、反向求导、`apply_gradients` 都由 Keras 内部完成，不需要自己操作 `GradientTape`。

```python
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss=keras.losses.SparseCategoricalCrossentropy(),
    metrics=[keras.metrics.SparseCategoricalAccuracy(name="acc")],
)
```

对应关系：

| 标签形式 | 损失 | 指标 |
|---|---|---|
| 整数标签 `0, 1, 2` | `SparseCategoricalCrossentropy` | `SparseCategoricalAccuracy` |
| one-hot 标签 | `CategoricalCrossentropy` | `CategoricalAccuracy` |
| 二分类、单输出 sigmoid | `BinaryCrossentropy` | `BinaryAccuracy` |

注意：模型输出是 `softmax` 时，损失里不要写 `from_logits=True`；如果模型输出 logits，才写 `from_logits=True`。

---

## 6. 回调：早停、检查点、日志

```python
os.makedirs("artifacts", exist_ok=True)

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        min_delta=1e-3,
        restore_best_weights=True,
        verbose=1,
    ),
    keras.callbacks.ModelCheckpoint(
        filepath="artifacts/best_model.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    ),
    keras.callbacks.CSVLogger("artifacts/training_log.csv"),
]
```

说明：

- `EarlyStopping` 在验证损失连续 `patience` 轮没有改善时停，`restore_best_weights=True` 会恢复最好一轮的权重；
- `ModelCheckpoint` 保存最好一轮的完整模型；
- `CSVLogger` 把每轮指标写成 CSV，便于之后画曲线；
- 需要动态调学习率时可以再加 `ReduceLROnPlateau`。

---

## 7. fit：训练

```python
EPOCHS = 30

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=2,
)
```

说明：

- 数据集已经 `batch` 过了，不要再传 `batch_size`；
- `validation_data=val_ds` 每轮结束算 `val_loss` 和 `val_acc`；
- 训练结束后 `model` 里是 `restore_best_weights` 恢复的最好权重；
- `history.history` 里有 `loss`、`acc`、`val_loss`、`val_acc`。

### History 是什么

`model.fit()` 返回的是一个 `History` 对象（`keras.callbacks.History`），每轮的指标存在它的 `history` 属性里，也就是 `history.history` 字典：

```python
history = model.fit(...)
print(type(history))           # <class 'keras.callbacks.History'>
print(history.history.keys())  # dict_keys(['loss', 'acc', 'val_loss', 'val_acc'])
```

| 字段 | 内容 |
|---|---|
| `history.history["loss"]` | 每轮训练集 loss（各 step 的平均） |
| `history.history["acc"]` | `compile` 里 metric 的每轮值；key 来自 metric 的 name |
| `history.history["val_loss"]` | 每轮验证集 loss |
| `history.history["val_acc"]` | 每轮验证集指标；`val_` 前缀是自动加的 |
| `history.params` | 本次 `fit` 的参数（epochs、steps、batch 等） |
| `history.epoch` | 实际跑过的轮次列表 |

几个边界：

- key 的名字来自 `compile`：`loss` 固定；metric 用传进去的 `name`（例如 `SparseCategoricalAccuracy(name="acc")` → `acc`），没起名时可能是 `sparse_categorical_accuracy` 之类的默认名。
- 每轮的值是 **epoch 级平均**，不是每个 batch 的 loss，也不等于 `evaluate` 的结果；要看 per-batch loss，得自己写回调，在 `on_batch_end` 里用 `logs["loss"]` 记录。
- `EarlyStopping(restore_best_weights=True)` 会恢复最优权重，但**不会截断 History**；History 里仍保留实际跑过的所有 epoch，最优轮次要自己用 `val_loss` 找。
- 回调里的 `logs` 和 History 记录的是同一批 epoch 指标：`on_epoch_end` 的 `logs` 在收集，History 就是一个内置回调，把这些值存下来。
- 自定义训练循环没有 History；要自己建 dict / list 记录每轮 loss 和指标。
- `evaluate()` 返回的是 `[loss, ...metrics]` 列表，不是 History。

保存训练历史：

```python
history_dict = {k: [float(x) for x in v] for k, v in history.history.items()}
with open("artifacts/history.json", "w", encoding="utf-8") as f:
    json.dump(history_dict, f, ensure_ascii=False, indent=2)
```

看曲线：

```python
import matplotlib.pyplot as plt

plt.plot(history.history["loss"], label="train loss")
plt.plot(history.history["val_loss"], label="val loss")
plt.legend()
plt.savefig("artifacts/loss_curve.png")
plt.close()
```

判断：

- 训练 loss 降、验证 loss 开始升 → 过拟合，先考虑加数据 / 增强 / 正则；
- 训练和验证都高 → 欠拟合，考虑加容量 / 多训练 / 调学习率；
- 先看数据有没有问题，再调模型。

---

## 8. 测试集评估

先用验证集做所有选择；最后用 test 评估一次：

```python
test_loss, test_acc = model.evaluate(test_ds, verbose=0)
print(f"test loss: {test_loss:.4f}, test acc: {test_acc:.4f}")
```

看混淆矩阵：

```python
from sklearn.metrics import confusion_matrix, classification_report

y_true = np.concatenate([y.numpy() for _, y in test_ds])
y_prob = model.predict(test_ds, verbose=0)
y_pred = np.argmax(y_prob, axis=1)

print(confusion_matrix(y_true, y_pred))
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
```

> 混淆矩阵需要 `scikit-learn`；画曲线需要 `matplotlib`。没装的话先跳过这两段，只看 `evaluate` 的 loss / accuracy 也能完成训练闭环。

错误分析：

- 把错分样本单独保存下来看；
- 记录错在哪些场景 / 光照 / 距离；
- 不要用测试集反过来调超参。

---

## 9. 保存模型

推荐保存 `.keras` 完整模型：

```python
model.save("artifacts/model.keras")
```

`.keras` 里包含：

- 模型结构；
- 权重；
- 优化器状态；
- compile 配置。

也就是说，加载后可以继续训练，也可以直接推理。

再存一份只含权重的文件，方便后续迁移学习（见 [迁移学习与微调](transfer-learning.md)）或体积对比：

```python
model.save_weights("artifacts/model.weights.h5")
```

注意：

- `.keras` 是完整模型；`.weights.h5` 只有权重，必须用相同结构重建模型才能加载；
- 训练过程中 `ModelCheckpoint` 已经保存了 `artifacts/best_model.keras`，最终可以把它作为交付文件，或把最终模型另存为 `model.keras`；
- 自定义层 / 自定义损失需要能通过 `get_config` 重建，必要时加载时传 `custom_objects`；
- SavedModel / TFLite / 量化不在本文范围，属于下一步。

---

## 10. 保存后做一次加载验证

保存不等于结束，必须确认能重新加载：

```python
restored = keras.models.load_model("artifacts/model.keras")
restored_loss, restored_acc = restored.evaluate(test_ds, verbose=0)

print(f"restored loss: {restored_loss:.4f}, restored acc: {restored_acc:.4f}")
```

检查：

- 加载不报错；
- 评估结果和保存前一致（允许极小浮点误差）；
- 用一张样本前向推理，输出 shape 是 `(1, num_classes)`。

---

## 11. 写模型卡

把训练时用到的约定写下来，和模型放在一起：

```markdown
# Model Card

- 任务：person / notperson 图像二分类
- 输入：96×96×1，float32，范围 [0, 1]
- 标签顺序：0 = notperson, 1 = person
- 预处理：grayscale → resize 96×96 → /255；训练时随机水平翻转、亮度扰动
- 训练集 / 验证集 / 测试集：按场景划分，数量和场景说明
- 模型：2×Conv2D + GlobalAveragePooling + Dropout + Dense(softmax)
- 优化器 / 学习率 / batch / epochs：
- 测试集指标：loss, accuracy, 各类 precision / recall
- 已知失败场景：
- 训练环境：TensorFlow / Keras 版本、seed
```

模型卡不是形式主义：后面做 TFLite 转换、量化、端侧预处理对齐时，靠它对齐输入形状、标签顺序和归一化。

---

## 12. 完整脚本（图像模板）

```python
import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
keras.utils.set_random_seed(SEED)

IMG_SIZE = (96, 96)
BATCH_SIZE = 32
EPOCHS = 30
CLASS_NAMES = ["notperson", "person"]
AUTOTUNE = tf.data.AUTOTUNE

train_raw = keras.utils.image_dataset_from_directory(
    "data/train", class_names=CLASS_NAMES, color_mode="grayscale",
    image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="int",
    shuffle=True, seed=SEED,
)
val_raw = keras.utils.image_dataset_from_directory(
    "data/val", class_names=CLASS_NAMES, color_mode="grayscale",
    image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="int",
    shuffle=False,
)
test_raw = keras.utils.image_dataset_from_directory(
    "data/test", class_names=CLASS_NAMES, color_mode="grayscale",
    image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="int",
    shuffle=False,
)

def normalize(images, labels):
    return tf.cast(images, tf.float32) / 255.0, labels

def augment(images, labels):
    images = tf.image.random_flip_left_right(images)
    images = tf.image.random_brightness(images, 0.08)
    return images, labels

train_ds = train_raw.map(normalize, num_parallel_calls=AUTOTUNE).map(augment, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
val_ds = val_raw.map(normalize, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
test_ds = test_raw.map(normalize, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

def build_model(input_shape=(96, 96, 1), num_classes=2):
    inputs = keras.Input(shape=input_shape)
    x = layers.Conv2D(16, 3, padding="same", activation="relu")(inputs)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs)

model = build_model()
model.summary()

model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss=keras.losses.SparseCategoricalCrossentropy(),
    metrics=[keras.metrics.SparseCategoricalAccuracy(name="acc")],
)

os.makedirs("artifacts", exist_ok=True)
callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, min_delta=1e-3,
                                  restore_best_weights=True, verbose=1),
    keras.callbacks.ModelCheckpoint("artifacts/best_model.keras", monitor="val_loss",
                                    save_best_only=True, verbose=1),
    keras.callbacks.CSVLogger("artifacts/training_log.csv"),
]

history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS,
                    callbacks=callbacks, verbose=2)

history_dict = {k: [float(x) for x in v] for k, v in history.history.items()}
with open("artifacts/history.json", "w", encoding="utf-8") as f:
    json.dump(history_dict, f, ensure_ascii=False, indent=2)

test_loss, test_acc = model.evaluate(test_ds, verbose=0)
print(f"test loss: {test_loss:.4f}, test acc: {test_acc:.4f}")

model.save("artifacts/model.keras")
model.save_weights("artifacts/model.weights.h5")

restored = keras.models.load_model("artifacts/model.keras")
print("reloaded:", restored.evaluate(test_ds, verbose=0))
```

---

## 13. 检查清单

训练前：

- [ ] 输入 shape、标签顺序、类别数已固定；
- [ ] train / val / test 已按人 / 场景 / 时间划分，无泄漏；
- [ ] 归一化统计只用训练集算；
- [ ] 增强只加在训练集；
- [ ] 随机种子固定。

训练中：

- [ ] `model.summary()` 的输入输出 shape 正确；
- [ ] loss 和标签形式匹配；
- [ ] 有验证集；
- [ ] 有 EarlyStopping / ModelCheckpoint；
- [ ] 记录 `History` 和配置。

训练后：

- [ ] test 只评估一次；
- [ ] 看混淆矩阵和错例；
- [ ] 保存 `.keras`；
- [ ] 重新加载验证；
- [ ] 写模型卡。

---

## 14. 常见问题

| 现象 | 先查什么 |
|---|---|
| shape 报错 | `model.summary()`、单 batch shape、`Input` 是否含 batch |
| loss 不降 | 标签顺序、学习率、归一化、模型是否太小 |
| 训练高验证低 | 过拟合、数据泄漏、增强过强 |
| 训练低验证也低 | 欠拟合、数据有问题、训练轮数不够 |
| `accuracy` 很高但总判一类 | 类别不平衡，看混淆矩阵和各类召回 |
| 保存后加载报 unknown layer | 自定义层没注册 / 没实现 `get_config` |
| 加载后精度不一致 | 预处理不一致、权重没正确恢复、`compile=False` 后没重新 compile |
| 模型文件很大 | 参数量 / 结构过大；先确认预算再考虑压缩 |
