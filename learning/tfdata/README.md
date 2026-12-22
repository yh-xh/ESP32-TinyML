# tf.data：输入流水线

[← 返回目录](../README.md)

> 官方页面：<https://www.tensorflow.org/guide/data?hl=zh-cn>
> 目标：能独立写出训练 / 验证流水线，能判断瓶颈，知道哪些预处理必须端侧复现。

官方那篇指南很长，从数据集结构一直讲到 TFRecord、并行化和性能优化。这份文档不逐段翻译，而是按“你需要掌握什么”重新组织：先建立模型，再按数据源、变换、训练、性能、端侧对齐展开。

## 一句话

`tf.data` 把「读数据 → 变换 → 组批 → 喂模型」拆成可组合的步骤。`Dataset` 是元素序列，变换是惰性的，迭代时才真正取数。

## 先建立心智模型

### 元素、组件、batch 维

一个 `Dataset` 的元素可以是一个张量，也可以是 `(x, y)`、字典或多个张量的组合。每个组成部分叫 component，各有自己的 shape 和 dtype。

```python
ds = tf.data.Dataset.from_tensor_slices((x, y))
ds.element_spec
# (TensorSpec(shape=(28, 28, 1), dtype=float32),
#  TensorSpec(shape=(), dtype=int64))
```

`batch(32)` 不会改变每个样本的 shape，而是在最前面加一维：

```text
单样本 (28, 28, 1) → 一个 batch (32, 28, 28, 1)
```

最后一个 batch 可能不满；`drop_remainder=True` 会丢掉它。

### 惰性执行

`from_tensor_slices`、`map`、`shuffle`、`batch` 都不会立刻读数据或计算，它们只是在描述一条流水线。真正开始取数，是下面这种迭代：

```python
for batch in ds:
    ...
```

同一个有限 Dataset 可以反复迭代；每次 `for` 都会创建新的迭代器。Keras 的 `fit` 也是按轮重新迭代有限数据集。

### 三种“批”不要混

- **Dataset 的 batch**：`ds.batch(32)`，把样本组成一个张量；
- **模型的 batch 维**：输入张量的第 0 维，通常是 `None`；
- **TFLite 的 batch**：端侧通常固定为 1。

训练时可以是动态 batch，导出前要固定输入 shape。

## 创建 Dataset

### NumPy / 张量

最常用：

```python
ds = tf.data.Dataset.from_tensor_slices((x, y))
```

它沿第 0 维切片，`x[0]` 和 `y[0]` 组成第一个元素。`from_tensors((x, y))` 则把整个 `(x, y)` 当成**一个**元素，不要混。

### Python 生成器

数据不在内存、或者要流式读取时：

```python
def gen():
    for i in range(len(x)):
        yield x[i], y[i]

ds = tf.data.Dataset.from_generator(
    gen,
    output_signature=(
        tf.TensorSpec((6,), tf.float32),
        tf.TensorSpec((), tf.int32),
    ),
)
```

`output_signature` 要写清楚每个组件的 shape 和 dtype。生成器里的 Python 逻辑只适合准备数据，不适合做重计算；它会受 GIL 和 Python 开销限制。

### 文件

| 数据 | API |
|---|---|
| TFRecord | `tf.data.TFRecordDataset(files)` |
| 文本行 | `tf.data.TextLineDataset(files)` |
| CSV | `tf.data.experimental.make_csv_dataset(...)` / `tf.data.CsvDataset(...)` |
| 文件列表 | `tf.data.Dataset.list_files("data/**/*.jpg")` |
| 图像目录 | `tf.keras.utils.image_dataset_from_directory(...)` |
| 文本目录 | `tf.keras.utils.text_dataset_from_directory(...)` |

图像目录是最省事的入口，适合 `class_name/image.jpg` 这种结构：

```python
train_ds = tf.keras.utils.image_dataset_from_directory(
    "data/train",
    image_size=(96, 96),
    color_mode="grayscale",
    batch_size=32,
    label_mode="int",
    shuffle=True,
    seed=42,
)
```

### 从 Dataset 变换

大多数 Dataset 不是从零创建，而是从另一个 Dataset 变换出来：

```python
ds = tf.data.Dataset.range(100)
ds = ds.map(lambda x: x * x).filter(lambda x: x % 2 == 0).batch(8)
```

## 常用变换

| API | 作用 | 关键点 |
|---|---|---|
| `map(fn)` | 逐元素变换 | 解码、增强、归一化都放这里 |
| `batch(n)` | 组批 | 最前面加一维；最后一批可能不满 |
| `unbatch()` | 拆批 | 把 batch 维拆回样本 |
| `shuffle(n)` | 打乱 | `n` 是缓冲区大小；默认每轮重新打乱 |
| `repeat(n)` | 重复 | 不传参数表示无限重复 |
| `prefetch(n)` | 预取 | 放在链尾，和计算重叠 |
| `cache()` | 缓存 | 数据能放进内存时用；放在昂贵 `map` 之后 |
| `filter(fn)` | 过滤 | 谓词返回布尔张量 |
| `take(n)` / `skip(n)` | 取前 n / 跳过前 n | 调试和切分常用 |
| `concatenate(ds)` | 拼接 | 按元素顺序拼接两个 Dataset |
| `zip(a, b)` | 对齐合并 | 两个 Dataset 元素一一配对 |
| `flat_map(fn)` | 展平 | `fn` 返回 Dataset；窗口 / 文件展开常用 |
| `window(n, shift=...)` | 滑窗 | 产生“Dataset 的 Dataset”，常配 `flat_map` |
| `padded_batch(n, ...)` | 变长批 | 补到当前 batch 的最大长度 |
| `ragged_batch(n)` | 变长批 | 返回 `RaggedTensor`，不补零 |
| `interleave(fn, ...)` | 文件级并行 | 多个文件分片读取 |

`map` 的并行版：

```python
ds = ds.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
```

`AUTOTUNE` 让运行时自己决定并行度；先用它，不要手写死数字。

## 一条标准流水线

```python
AUTOTUNE = tf.data.AUTOTUNE

train_ds = (
    tf.data.Dataset.from_tensor_slices((x_train, y_train))
    .shuffle(len(x_train), seed=42)
    .map(preprocess, num_parallel_calls=AUTOTUNE)
    .batch(32)
    .prefetch(AUTOTUNE)
)

val_ds = (
    tf.data.Dataset.from_tensor_slices((x_val, y_val))
    .map(preprocess, num_parallel_calls=AUTOTUNE)
    .batch(32)
    .prefetch(AUTOTUNE)
)
```

顺序不是风格问题：

1. `shuffle` 在 `batch` 前：打乱样本，而不是只打乱 batch 顺序；
2. `map` 在 `batch` 前：逐样本做解码 / 增强；
3. `batch` 把样本组成张量；
4. `prefetch` 放最后，让下一批数据准备和当前计算重叠。

能向量化的运算（比如整批归一化）可以放到 `batch` 之后，一次处理整批，通常更快。

### 洗牌时怎么保证 X 和 y 不错位

核心原则：**洗牌的单位必须是 `(X[i], y[i])` 这一对样本，而不是分别洗 X 和 y。**

**用 `tf.data`**：`from_tensor_slices((X, y))` 已经把每个样本和标签配成一个元素；`shuffle` 打乱元素整体，所以不会错位：

```python
ds = (
    tf.data.Dataset.from_tensor_slices((X, y))
    .shuffle(len(X), seed=42)   # 在 batch 之前；整条样本一起打乱
    .batch(128)
)
```

多输入多输出也一样，用嵌套结构，`shuffle` 会整体移动：

```python
ds = tf.data.Dataset.from_tensor_slices(
    ((X1, X2), (y1, y2))
).shuffle(len(X1)).batch(32)
```

**用 NumPy**：只生成一次排列，`X` 和 `y` 用同一个索引数组：

```python
rng = np.random.default_rng(42)
perm = rng.permutation(len(X))

X_shuffled = X[perm]
y_shuffled = y[perm]
```

也可以用 `sklearn.utils.shuffle(X, y, random_state=42)` 或 `train_test_split(..., random_state=42, stratify=y)`，它们会同步处理 X 和 y。

**常见错误**：

- `rng.shuffle(X); rng.shuffle(y)`：两次独立打乱，顺序对不上；
- 对 `X` 和 `y` 分别生成不同的排列；
- 先 `batch` 再 `shuffle`：只打乱 batch 顺序，不会打乱 batch 内样本；
- 样本 ID / 文件路径没和 `(X, y)` 放在同一个元素里。

**自检**：把样本 id 一起放进 Dataset：

```python
ids = np.arange(len(X))
ds = tf.data.Dataset.from_tensor_slices((X, y, ids)).shuffle(len(X))
for xb, yb, ib in ds.batch(4).take(1):
    # 应满足 yb[k] == y[ib[k]]
    print(ib.numpy(), yb.numpy())
```

## 训练工作流

`fit` 直接接受 Dataset：

```python
model.fit(train_ds, epochs=10, validation_data=val_ds)
```

几个边界：

- Dataset 已经 `batch` 了，**不要再传 `batch_size`**；
- 有限 Dataset 每轮会自动重新迭代，不需要手动 `repeat`；
- 无限 Dataset（`repeat()` 过）必须给 `steps_per_epoch`，否则这一轮永远不结束；
- `shuffle` 默认 `reshuffle_each_iteration=True`，每轮顺序不同；要固定顺序就设成 `False`；
- 验证集一般不要 `shuffle`，除非你确实需要随机抽样；
- `model.evaluate(val_ds)` 的返回值按 `metrics_names` 对应。

自定义循环里，Dataset 不会自动“按 epoch 重置”，需要自己控制：

```python
for epoch in range(epochs):
    for x, y in train_ds:
        ...
```

如果 Dataset 是有限的，内层循环每次都会从头开始；如果用了 `repeat()`，就要自己数 step 或按 `steps_per_epoch` 截断。

## 预处理

### 图像

简单场景用 `image_dataset_from_directory`；需要自定义解码 / 增强时用 `map`：

```python
def load_image(path, label):
    image = tf.io.decode_jpeg(tf.io.read_file(path), channels=1)
    image = tf.image.resize(image, (96, 96))
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

ds = (tf.data.Dataset.from_tensor_slices((paths, labels))
      .shuffle(1000)
      .map(load_image, num_parallel_calls=AUTOTUNE)
      .batch(32)
      .prefetch(AUTOTUNE))
```

随机增强只放在训练流水线里：

```python
def augment(image, label):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, 0.1)
    return image, label

train_ds = train_ds.map(augment, num_parallel_calls=AUTOTUNE)
```

验证 / 测试流水线不要加随机增强。

### IMU / 时间序列

滑动窗口：

```python
series = tf.data.Dataset.from_tensor_slices(imu)  # (T, 6)

windows = (
    series
    .window(50, shift=25, drop_remainder=True)
    .flat_map(lambda w: w.batch(50))
    .batch(32)
    .prefetch(AUTOTUNE)
)
```

`window` 产生的是“Dataset 的 Dataset”，所以要用 `flat_map` 把每个窗口展开成一个样本。窗口长度、步长、重叠必须和端侧预处理一致。

变长序列可以用 `padded_batch`：

```python
ds = ds.padded_batch(32, padded_shapes=([None, 6], []))
```

补零后要配 mask，或者改用 `ragged_batch`。

### 文本 / CSV / TFRecord

- 文本：`TextLineDataset` 读行，`tf.strings` 做拆分，`TextVectorization` 建词表；
- CSV：`make_csv_dataset` 适合带表头的数据，`CsvDataset` 适合固定列；
- TFRecord：先写 `tf.train.Example`，读的时候用 `tf.io.parse_single_example`，schema 必须和写入时一致。

TFRecord 的读取骨架：

```python
def parse(record):
    features = tf.io.parse_single_example(record, {
        "image": tf.io.FixedLenFeature([], tf.string),
        "label": tf.io.FixedLenFeature([], tf.int64),
    })
    image = tf.io.decode_jpeg(features["image"], channels=1)
    return image, features["label"]

ds = tf.data.TFRecordDataset(files).map(parse, num_parallel_calls=AUTOTUNE)
```

## 性能

数据管道做不好，模型再快也会等数据。最常做的四件事：

1. **预取**：`prefetch(tf.data.AUTOTUNE)` 放链尾；
2. **并行 map**：`map(..., num_parallel_calls=AUTOTUNE)`，尤其是解码 / 增强；
3. **缓存**：`cache()` 缓存小数据集或昂贵预处理的结果，放在昂贵 `map` 之后；
4. **向量化**：用 TensorFlow 算子，不要在每个样本里写 Python 循环或 `.numpy()`。

文件多时用 `interleave`：

```python
ds = tf.data.Dataset.list_files("data/*.tfrecord")
ds = ds.interleave(
    tf.data.TFRecordDataset,
    cycle_length=tf.data.AUTOTUNE,
    num_parallel_calls=tf.data.AUTOTUNE,
)
```

`interleave` 同时打开多个文件，比一个文件一个文件读更能喂满计算。

判断瓶颈的方法：

- 只看数据管道：`for batch in ds: pass`，看每秒多少 batch；
- 只看模型：把同一个 batch 反复喂给 `train_on_batch`；
- 两者差距大，说明数据管道是瓶颈；
- 看 `tf.data` 的 `element_spec` 和 `cardinality()`，确认没有意外动态 shape。

## 大型数据集

数据装不进内存时：

- 转成 TFRecord，按 shard 分文件；
- 用 `TFRecordDataset(files, num_parallel_reads=AUTOTUNE)`；
- 用 `interleave` 并行读多个 shard；
- 用 `map(..., num_parallel_calls=AUTOTUNE)` 并行解码；
- 用 `prefetch` 让读取和训练重叠；
- 需要断点续训时，考虑 iterator checkpoint。

TFRecord 不是必须的；如果数据格式简单、文件不大，直接 `list_files` + `map` 也能跑。TFRecord 的价值在“多文件、顺序读、可并行、schema 固定”。

## 检查点

长训练可以把迭代器状态存下来：

```python
iterator = iter(train_ds)
ckpt = tf.train.Checkpoint(iterator=iterator)
ckpt.write("ckpt/iterator-1")
# 恢复
ckpt.read("ckpt/iterator-1").assert_consumed()
```

这属于进阶用法：要求 Dataset 顺序可复现，恢复后数据位置才对得上。大多数项目用 `ModelCheckpoint` 保存模型权重就够了。

## 和 ESP32 的关系

`tf.data` 只活在 PC 训练侧：

- 它不会进 `.tflite`，也不会上板；
- `split` / `shuffle` / `batch` / `prefetch` 都是训练流程，端侧没有对应物；
- 训练时的**确定性预处理**（resize、归一化、窗口）必须在 C 里复现；
- 训练时的**随机增强**只用于训练，端侧不执行；
- 端侧预处理和训练预处理的顺序、常数、颜色顺序、插值方式必须一致。

对应到端到端流程：`tf.data` 属于第 3 阶段“预处理 + 增强（训练侧）”，端侧对齐属于第 8 阶段“推理端预处理对齐”。不要把两者混成一个步骤。

## 掌握标准

### 必须掌握

1. 解释 Dataset、element、component、batch 维的关系；
2. 用 `from_tensor_slices` 搭一条 NumPy 流水线：`shuffle → map → batch → prefetch`；
3. 知道 `map` 放 `batch` 前还是后，`shuffle` 为什么在 `batch` 前；
4. 会用 `cache()` 和 `repeat()`，知道它们放在哪；
5. 能把 Dataset 传给 `fit` / `evaluate`，知道什么时候要 `steps_per_epoch`；
6. 会用 `element_spec`、`cardinality()`、`as_numpy_iterator()` 调试；
7. 能写图像文件流水线：`list_files → map(decode/resize/augment) → batch → prefetch`；
8. 能写 IMU 滑窗流水线：`window → flat_map → batch`；
9. 能解释 `prefetch` 和并行 `map` 为什么能加速；
10. 知道哪些预处理必须端侧复现，哪些只用于训练。

### 应该理解

- `interleave` 和 `num_parallel_reads` 的区别；
- TFRecord / `tf.Example` 的 schema 和解析；
- `padded_batch` / `ragged_batch` 的取舍；
- `from_generator` 的 `output_signature` 和性能代价；
- `shuffle` 的 buffer size、`reshuffle_each_iteration`；
- iterator checkpoint 的适用场景；
- 数据管道的瓶颈怎么定位；
- `AUTOTUNE` 不是万能的，极端情况下要手调。

### 知道即可

- `snapshot`、分布式 `distribute`；
- `tf.data.experimental` 下的实验 API；
- 重采样、音频解码等特定领域算子；
- `tf.Example` 的完整 Feature 类型细节。

## 常见坑

- `shuffle` 放在 `batch` 后：只打乱 batch 顺序，batch 内部仍是连续样本；
- 分别对 `X`、`y` 各自 shuffle：样本和标签会错位；`tf.data` 用 `from_tensor_slices((X, y)).shuffle(...)`，NumPy 用同一个 `perm` 同时索引；
- `shuffle(buffer_size)` 太小：只在小窗口内打乱，近似没打乱；
- 逐样本增强放在 `batch` 后：变成整批一起翻转，语义变了；
- `prefetch` 没放链尾：后面的变换仍然同步执行；
- `cache` 放在 `batch` 后：缓存的是整批，内存可能更大；
- 大数据集上 `cache()`：直接 OOM；
- `map` 里用 `.numpy()` 或 Python 副作用：图模式下失败或重复执行；
- `from_generator` 不写 `output_signature`：shape/dtype 推断错；
- Dataset 已经 `batch`，`fit` 又传 `batch_size`；
- 无限 Dataset 不给 `steps_per_epoch`：一个 epoch 永远不结束；
- `repeat()` 后 `shuffle()` 的 buffer 行为没确认；
- 验证集 `shuffle` 了，指标每次不同；
- `drop_remainder=True` 改变每轮 step 数，BatchNorm 的最后一个 batch 可能只有 1 个样本；
- `padded_batch` 补零后忘记 mask；
- TFRecord 写入和解析的 schema 不一致；
- 训练和端侧预处理顺序 / 常数 / 颜色顺序不一致。

## 最小模板

### NumPy

```python
AUTOTUNE = tf.data.AUTOTUNE

train_ds = (
    tf.data.Dataset.from_tensor_slices((x_train, y_train))
    .shuffle(len(x_train), seed=42)
    .map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y),
         num_parallel_calls=AUTOTUNE)
    .batch(32)
    .prefetch(AUTOTUNE)
)
```

### 图像目录

```python
train_ds = tf.keras.utils.image_dataset_from_directory(
    "data/train",
    image_size=(96, 96),
    color_mode="grayscale",
    batch_size=32,
    label_mode="int",
    shuffle=True,
    seed=42,
).prefetch(tf.data.AUTOTUNE)
```

### IMU 滑窗

```python
windows = (
    tf.data.Dataset.from_tensor_slices(imu)
    .window(50, shift=25, drop_remainder=True)
    .flat_map(lambda w: w.batch(50))
    .batch(32)
    .prefetch(tf.data.AUTOTUNE)
)
```

## 官方章节对照

| 官方章节 | 本文对应 |
|---|---|
| 数据集结构 | 心智模型 |
| 读取输入数据 | 创建 Dataset |
| 批处理数据集元素 | 常用变换 |
| 训练工作流 | 训练工作流 |
| 预处理数据 | 预处理 |
| 迭代器检查点操作 | 检查点 |
| 使用 tf.data 处理大型数据集 | 大型数据集 |
| 并行化数据提取 | 性能 |
| 缓存 | 性能 |
| 性能考虑 | 性能 |
| 总结 | 掌握标准 |

## 记住

- Dataset 是元素序列，变换是惰性的；
- 先 `shuffle` 再 `batch`，逐样本 `map` 在 `batch` 前；
- `prefetch(AUTOTUNE)` 放链尾；
- `tf.data` 只在训练侧，端侧要复现的是确定性预处理；
- 不要为了用 `tf.data` 而用；数据小、流程简单时 NumPy 就够。
