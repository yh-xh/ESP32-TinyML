# NumPy API（tf.experimental.numpy）

[← 返回目录](README.md)

[![NumPy API示意图](diagrams/tf_numpy.svg)](diagrams/tf_numpy.svg)

## 一句话

`tf.experimental.numpy` 让你在 TensorFlow 张量上使用 NumPy 风格的函数；它仍然是 TF 运算，能跑在设备上，也能参与自动微分。它的 ND Array 不是另造的类型，就是 `tf.Tensor` 本身。

## 先建立心智模型

“在 TF 里用 NumPy”有三种完全不同的东西，先分清：

| 方式 | 是什么 | 能进图/部署吗 | 有梯度吗 |
|---|---|---|---|
| 纯 NumPy（`import numpy as np`） | 主机上的 Python 数组计算 | 不能直接进 TFLite | 不参与 TF 求导 |
| `tf.experimental.numpy` | NumPy 风格的 **TF 算子** | 能进图；支持的算子可转换 | 支持的算子可以 |
| `tf.numpy_function` | 把 Python/NumPy 函数包成 TF op | 不能进 TFLite | 通常没有/需手动定义 |

这篇讲的是第二种；第一种是数据预处理，第三种是“在 TF 图里调用一段 Python 代码”的逃生口，三者不要混。关键区别只有一句：`tf.experimental.numpy` 的调用最终 lower 成 TF 算子，纯 NumPy 和 `tf.numpy_function` 的函数体都在 Python 里执行。

## tf.experimental.numpy 是什么

TensorFlow 实现了一套 NumPy 兼容 API，放在 `tf.experimental.numpy` 下，惯例写成：

```python
import tensorflow as tf
import tensorflow.experimental.numpy as tnp
```

官方页面有时把入口简写成 `tf.numpy`；2.15.1 以 `tf.experimental.numpy` 为准，遇到 `tf.numpy` 先确认该版本是否提供这个别名。

常用函数包括：

- `sum`、`mean`、`std`、`min`、`max`；
- `arange`、`linspace`、`zeros`、`ones`；
- `reshape`、`transpose`、`stack`、`concatenate`、`split`；
- `where`、`clip`、`abs`、`exp`、`log`；
- 一部分线性代数、随机、索引操作。

这些函数接收 TF 张量或 NumPy 数组，返回 TF 张量；底层是 TF 算子，不是 NumPy 的 C 实现。因此：

- 可以放在 GPU 上；
- 可以进 `tf.function` 的图；
- 支持梯度的算子可以参与自动微分；
- 不是所有 NumPy API 都实现了，冷门函数可能缺失。

### ND Array 就是 tf.Tensor

`tf.experimental.numpy.ndarray`（常简称 ND Array）是 `tf.Tensor` 的别名，不是另一套数组类型。它表示某个设备上、某个 dtype 的多维稠密数组，属性直接沿用 Tensor：

```python
x = tnp.ones([5, 3], dtype=tnp.float32)

isinstance(x, tf.Tensor)   # True
x.shape, x.ndim, x.dtype, x.device
tnp.transpose(x).shape     # (3, 5)
tnp.reshape(x, -1).shape   # (15,)
```

打开 NumPy 行为后，还可以直接用 `x.T`、`x.reshape(-1)`、`x.ravel()` 这些方法；未打开时用 `tnp.transpose` / `tnp.reshape` 即可。

由此得到几个直接后果：

- 把 ND Array 传给 TF API 不会发生数据拷贝，反过来也一样；
- `tnp.float32`、`tnp.int32` 等只是 dtype 别名，不是新的类型系统；
- `x.numpy()` 仍然返回 `np.ndarray`；
- 类型检查不要写成 `isinstance(x, np.ndarray)`，它不是 NumPy 数组。

### 哪些 NumPy 特性没有

TensorFlow NumPy 是 NumPy 规范的一个子集，而且有些差异是系统性的，不会在近期补齐：

- 不支持 NumPy C API 和 SWIG 集成；
- 只支持 C 存储顺序，不支持 Fortran order；
- 没有 NumPy 的视图和 `stride_tricks`，切片、reshape 不承诺共享内存；
- 不支持 `np.recarray`、`np.object` 等部分 dtype；
- 不提供完整 ufunc 支持，`out=` 这类输出缓冲参数不可用；
- 不支持原地修改，`ndarray[1] = -1` 会抛 `TypeError`；
- API 覆盖面会随时间增加，但迁移前要逐个验证。

所以它是“NumPy 风格的 TF 运算”，不是 NumPy 的完整替代品。

## 和 NumPy 的互操作

- NumPy 数组可以传给 TF 运算，TF 会自动转张量；
- ND Array 实现了 `__array__` 接口，因此 `np.sum(tnp_x)` 这类 NumPy 函数可以接收它，但会先转成 `np.ndarray`；
- 张量转 NumPy 用 `tensor.numpy()` 或 `np.array(tensor)`；
- `tnp` 函数也接受 `np.ndarray`，内部通过 `ndarray.asarray` 转换；
- 显式转换用 `tf.convert_to_tensor` 或 `tnp.asarray`。

数据预处理用 NumPy 很方便；进入模型前转成 TF 张量；训练循环里不要频繁在两边来回转。

### 拷贝发生在哪里

TF NumPy 对内存对齐的要求比 NumPy 严格，混用两套 API 时要意识到拷贝：

- `np.ndarray` 传给 `tnp` 时会检查对齐，不满足就复制一份；
- CPU 上的 ND Array 传给 NumPy 通常已经对齐，一般不需要复制；
- ND Array 在 GPU/TPU/远端设备上时，调用 NumPy 函数会跨设备或跨网络把数据拷回主机；
- `tnp` 调用和 TF 调用交替进行通常是零拷贝的，因为两边操作的是同一类 `tf.Tensor`；
- 真正危险的是在 NumPy 和 `tnp` 之间反复切换，尤其每一步都 `.numpy()`。

一个实用规则：**同一设备上的 `tnp` 与 TF 算子可以放心混用；跨到 NumPy 就当作发生了一次同步和拷贝来估算成本。**

### 混合运算时谁说了算

TF NumPy 的 `__array_priority__` 比 NumPy 高。ND Array 和 `np.ndarray` 一起做运算时，会调用 TF NumPy 的实现，并把 NumPy 那一侧转成 ND Array：

```python
x = tnp.ones([2]) + np.ones([2])
type(x)   # tf.Tensor，不是 np.ndarray
```

不要因为表达式里出现了 `np.ndarray`，就以为结果还是 NumPy 数组。

## 类型提升

TF 默认不做隐式类型提升：普通 TF 算子遇到 `int32 + float32` 往往直接报错。`tnp` 的 API 本身按 NumPy 规则提升输入；`experimental_enable_numpy_behavior()` 的作用是把这套行为扩展到整个 TF，并决定普通 Tensor 运算符使用哪套提升规则。官方页面（TF 2.21）列了四种模式，2.15.1 的函数签名是：

```python
tnp.experimental_enable_numpy_behavior(
    prefer_float32=False,
    dtype_conversion_mode="legacy",
)
```

| 模式 | 打开方式 | 行为 |
|---|---|---|
| TF 默认 | 不调用 | 混合 dtype 报错，不隐式提升 |
| NumPy 规则 | `experimental_enable_numpy_behavior()`（默认 `"legacy"`） | 按 NumPy `result_type` 提升 |
| 新规则 all | `dtype_conversion_mode="all"` | JAX 风格，允许所有自动转换 |
| 新规则 safe | `dtype_conversion_mode="safe"` | JAX 风格，禁止不安全转换 |

`"safe"` 和 `"all"` 要求在任何 TF API 之前调用，否则会警告并可能留下不一致的状态。官方页面基于较新的 TF；2.15.1 已经认识这些参数，但旧代码里默认的 `"legacy"` 更常见。

### NumPy 规则下的提升结果

`tnp` 的输入会按 NumPy 规则提升，普通 TF API 不会改变 `tf.Tensor` 的 dtype。几个容易踩的组合：

| 表达式 | 结果 dtype |
|---|---|
| `tnp.int32 + tnp.int64` | `int64` |
| `tnp.int32 + tnp.float32` | `float64` |
| `tnp.int64 + tnp.float32` | `float64` |
| `tnp.float32 + tnp.float64` | `float64` |

`int32 + float32 -> float64` 是最危险的一条：迁一段 NumPy 代码进 `tnp`，模型输入可能悄悄从 `float32` 变成 `float64`，后面训练变慢、转换器报错。

### 字面量转换也不同

```python
tnp.asarray(1).dtype    # int64
tnp.asarray(1.).dtype   # float64

tf.convert_to_tensor(1).dtype    # int32
tf.convert_to_tensor(1.).dtype   # float32
```

NumPy 倾向宽类型，TF 倾向 `int32`/`float32`。`prefer_float32=True` 只影响浮点字面量，让 `tnp.asarray(1.)` 和 `tnp.add(1., 2.)` 得到 `float32`；整数仍然遵循 NumPy 的宽类型规则。它默认是 `False`。

### 这个开关是全局的

`experimental_enable_numpy_behavior()` 影响整个 TensorFlow，不只是 `tnp` 模块：

- 改变普通 `tf.Tensor` 运算符的类型提升；
- 改变字面量转张量时的 dtype 推断；
- 给 `tf.Tensor` 增加 `T`、`reshape`、`ravel` 等 NumPy 方法；
- 把 `tf.Tensor.__getitem__` 增强为 NumPy 风格索引，包括部分高级索引和按轴布尔掩码。

因此它适合 NumPy 代码迁移和交互式实验，不适合在库代码里悄悄打开。生产代码更可靠的做法是跨库边界显式 `tf.cast`，不依赖全局开关。

## 广播

`tnp` 沿用 NumPy 的广播规则，和 TF 的广播语义基本一致：从右往左对齐 shape，维度相等或其中一个为 1 时相容，缺失的维按 1 处理。

```python
x = tnp.ones([2, 3])
y = tnp.ones([3])
z = tnp.ones([1, 2, 1])
(x + y + z).shape   # (1, 2, 3)
```

`x + y` 先把 `(3,)` 看成 `(1, 3)`，得到 `(2, 3)`；再加 `(1, 2, 1)`，三维对齐后得到 `(1, 2, 3)`。广播本身不要求把输入显式复制成目标 shape，但结果张量按广播后的 shape 分配。部署时要小心：广播出来的 batch 维或通道维如果依赖运行时 shape，转换后可能变成动态 shape。

## 不可变性和视图

NumPy 用户习惯原地修改和视图：

```python
a[0] = 1          # NumPy 可以
b = a[1:3]        # 可能是视图，改 b 会影响 a
```

TF 张量不可变：

- `a[0] = 1` 不成立，`tnp` 下会抛 `TypeError`；
- 切片/reshape 产生新的张量语义，不承诺共享内存，也没有 `stride_tricks`；
- 更新用 `tf.tensor_scatter_nd_update` 或 `tf.Variable`；
- 原地修改的代码要重写成「产生新值」。

这是从 NumPy 迁移到 TF 时最容易出错的地方之一。

### 读索引很丰富，写索引不支持

`tnp` 的读取索引基本对齐 NumPy（高级索引部分需要先调用 `experimental_enable_numpy_behavior()`；只 import `tnp` 不会自动打开）：

```python
x = tnp.arange(24).reshape(2, 3, 4)

x[1, tnp.newaxis, 1:3, ...]              # 基本索引
x[:, (True, False, True)]                # 布尔索引
x[1, (0, 0, 1), tnp.asarray([0, 1, 1])]  # 高级索引
```

但写操作一律不支持，`tnp.arange(6)[1] = -1` 会失败。另一个边界是：未打开 NumPy 行为时，普通 `tf.Tensor` 只支持基本切片和整张量的布尔掩码，不支持 `x[:, mask]`、`x[[0, 2]]` 这类 NumPy 高级索引；打开全局开关后才会改变。迁移和部署时不要把两套索引能力混为一谈。

## 设备

`tf.experimental.numpy` 调用的是 TF 算子，所以张量可以在 CPU/GPU/TPU 上：

- 设备上的运算不经过主机内存；
- `.numpy()` / `np.array(tensor)` 会把结果拷回主机，触发同步；
- 在 GPU 训练循环里频繁转 NumPy 会严重拖慢；
- 混用 NumPy 和 TF 时，注意每一步是否发生拷贝。

设备放置沿用 TF 的标准机制：

```python
tf.config.list_logical_devices()    # 逻辑设备
tf.config.list_physical_devices()   # 物理设备

with tf.device("/device:GPU:0"):
    y = tnp.matmul(x, w)

with tf.device("/device:CPU:0"):
    y_cpu = tnp.copy(y)             # 跨设备拷贝；同设备时是空操作
```

`tnp.copy` 放在某个设备作用域里，会把数据搬到那个设备，除非它已经在那里。输出张量的 `.device` 属性可以用来确认实际放置位置。

## 和 tf.numpy_function 的区别

- `tf.experimental.numpy`：NumPy 风格的 **TF 算子**；能进图、能上设备、支持的算子有梯度。
- `tf.numpy_function`：把一个 **Python/NumPy 函数**包成一个 TF op；函数体在运行时以 Python 执行，不能进 TFLite，也不能可靠地序列化进 SavedModel；会阻断图优化和 XLA，梯度通常需要手动定义，并且要显式声明输出的 dtype 和 shape。

需要部署、求导、跨设备时，用 `tf.experimental.numpy` 的 TF 算子；只是想在训练脚本里调用一段 NumPy 代码，才考虑 `tf.numpy_function`。

## 和 graph / autodiff 的关系

### tf.function：把 tnp 代码追踪成图

大多数 `tnp` 函数会 lower 成 TF 算子，因此可以放进 `tf.function`：

```python
@tf.function
def loss_fn(x, y, w):
    return tnp.sum(tnp.square(tnp.matmul(x, w) - y))
```

追踪编译后，一串小算子可以被融合和优化，官方示例里同一段 `tnp` 训练代码从 eager 的毫秒级降到约四分之一。需要注意：

- 追踪发生在第一次调用，Python 控制流和副作用只在追踪时执行；
- 输入的 dtype 和 shape 变化会触发重新追踪；
- 动态切片边界会让输出 shape 变成 `None`，后续依赖静态 shape 的层可能报错；
- 在 `tf.function` 里直接调用 `np.*` 不会自动进图，只有 `tnp` 的调用才会变成 TF 算子。

### GradientTape：对 tnp 代码求导

支持的算子在 `tf.GradientTape` 下可以求导，梯度本身也是 ND Array，shape 与参数一致：

```python
with tf.GradientTape() as tape:
    tape.watch(w)   # w 是普通张量时必须显式 watch
    loss = tnp.sum(tnp.square(tnp.matmul(x, w) - y))
grad = tape.gradient(loss, w)
```

要点：

- `tf.Variable` 会被自动监视，普通张量作为参数时必须 `tape.watch`，否则梯度是 `None`；
- 不是所有 NumPy API 都有梯度，整数索引、排序、取整等通常不可导；
- `tape.batch_jacobian` 可以按样本求 Jacobian，形状关系是 `(batch, output_dim, input_dim)`；
- 梯度经过 `tf.gather` 这类算子时会散回原位置，重复索引会累加。

### tf.vectorized_map：把逐样本循环变成批量算子

需要对 batch 中每个样本单独计算（例如 per-example gradient）时，Python 循环或 `tf.map_fn` 会产生大量小算子。`tf.vectorized_map` 会把循环向量化，官方示例中有数量级的加速，并且同样适用于 `tnp` 代码：

```python
per_example = tf.vectorized_map(
    lambda xy: compute_gradients(model, *xy),
    (inputs, labels),
)
```

结果是每个参数多出一个 batch 维，例如权重 `(32, 64)` 的逐样本梯度是 `(batch, 32, 64)`。这是训练侧优化，和板端推理无关。

## 性能

官方页面对比了 NumPy 和 TF NumPy 的 sigmoid 基准，结论可以概括为：

- TF NumPy 使用高度优化的 TF kernel，能做算子融合，适合大张量和 CPU/GPU/TPU；
- TF 的算子分发开销比 NumPy 高；
- 单个算子耗时在 10 微秒以下时，分发开销可能占主导，纯 NumPy 反而更快；
- 张量更大、算子更多、能进 `tf.function` 编译时，TF NumPy 通常更快；
- GPU 上调用 `.numpy()` 会强制同步，基准测试和训练循环里都要避免频繁同步；
- 用 Python 循环逐个处理小张量，通常是在放大分发开销，应改成批量算子或 `tf.vectorized_map`。

## 什么时候用

- 把一段 NumPy 预处理代码迁移到 TF 张量上；
- 想在 GPU 上算但语法想保持 NumPy 风格；
- 需要梯度穿过某些数组运算；
- 写和 NumPy 对照的测试；
- 快速实验，不想记两套 API。

模型主体、导出和部署仍然用 TF/Keras 原生 API。TFLite 转换器只认识 TF 图里的算子，不会执行 Python 的 NumPy 代码。

## 常见坑

- 以为 `tf.experimental.numpy` 就是 NumPy；其实 API 覆盖、索引能力、类型提升都有差异。
- 忘了 `tf.cast`，让 `float64` / `int64` 混进模型；`tnp.asarray(1.)` 默认就是 `float64`。
- 在 NumPy 提升规则下，`int32 + float32` 得到 `float64`，不是 `float32`。
- 以为 `experimental_enable_numpy_behavior` 只影响 `tnp`；它会改变整个 TF 的类型提升、字面量转换和索引行为。
- 打开全局开关后，旧代码的 dtype 和索引结果变了。
- 依赖 NumPy 的视图/原地修改语义；`tnp` 不支持写索引。
- 以为 `tnp` 的高级索引语法在普通 `tf.Tensor` 上也能用；未打开全局开关时并不行。
- 在 GPU 张量上频繁 `.numpy()`，性能骤降。
- 把未对齐的 `np.ndarray` 反复喂给 `tnp`，每一步都发生隐式拷贝。
- 把普通张量当参数训练却忘了 `tape.watch`，梯度是 `None`。
- 在 `tf.function` 里直接调用 `np.*`，以为会被追踪。
- 把 `tf.numpy_function` 放进要转 TFLite 的模型，或者以为它能进 SavedModel。
- 全局打开 NumPy 行为后，旧代码的 dtype 行为变了。

## 掌握标准

1. 纯 NumPy、`tf.experimental.numpy`、`tf.numpy_function` 三者的区别。
2. ND Array 就是 `tf.Tensor`；和 TF 算子互传不拷贝，和 NumPy 互转可能拷贝。
3. 为什么 TF 张量不可变、没有 NumPy 的视图语义，也不能写索引。
4. dtype 差异：`float32` vs `float64`，字面量转换差异，何时需要 `tf.cast`。
5. GPU 张量转 NumPy 的代价，以及内存对齐导致的隐式拷贝。
6. 为什么部署逻辑只能用图里的 TF 算子。

### 应该理解

- 类型提升的四种模式，以及 `int32 + float32 -> float64` 为什么危险。
- `prefer_float32` 和 `dtype_conversion_mode` 的作用与全局性。
- `__array_priority__` 如何决定混合运算的结果类型。
- 为什么 `tnp` 的布尔/高级索引不能直接搬到普通 `tf.Tensor`。
- `GradientTape` 为什么要 watch 普通张量，`batch_jacobian` 的 shape 关系。
- `tf.function` 和 `tf.vectorized_map` 为什么能加速 `tnp` 代码。
- API 覆盖为什么不可能 100% 和 NumPy 一致。
- `tf.numpy_function` 为什么不能进 TFLite/SavedModel。
- 小算子场景下 NumPy 可能更快的原因。

### 知道即可

- `tf.experimental.numpy` 的完整 API 列表；
- `ndarray` 兼容层的实现；
- NumPy 2.x 的兼容性变化；
- 设备放置和 `tnp.copy` 的具体策略；
- 官方 sigmoid 基准的具体数字。

## 和 ESP32 路线的关系

- 数据准备、特征工程：NumPy 或 `tf.experimental.numpy` 都可以；
- 模型内部：用 TF/Keras 算子，保证能进图和转换；
- 不要把关键预处理留在 Python/NumPy 里却期望它进入 `.tflite`；需要进模型的逻辑必须写成 TF 运算；
- `tf.numpy_function` 不能转 TFLite，部署路径上不要用；
- `tnp` 的布尔索引、高级索引在转换时可能变成 `Gather`/`Where`，也可能直接不支持；部署前用转换器验证，不要假设一定可转；
- `float64` 是部署边界上的重点排查对象：TFLite 主要支持 `float32`/`float16`/整型，输入、权重、常量都要显式转成目标 dtype；
- 训练和板端预处理要保持一致，否则精度会掉。

## 记住

`tf.experimental.numpy` 是「NumPy 风格的 TF 运算」，不是 NumPy 本身。
ND Array 就是 `tf.Tensor`，和 TF 算子之间不拷贝，和 NumPy 之间可能拷贝。
`tnp.asarray(1.)` 是 float64，模型边界要显式 cast。
打开 NumPy 行为是全局开关，会同时改变类型提升和索引。
`tf.numpy_function` 是「把 Python 函数包成 op」，不能部署。
部署逻辑只能用图里的 TF 算子。

官方页面：<https://www.tensorflow.org/guide/tf_numpy?hl=zh-cn>
