# NumPy API（tf.experimental.numpy）

[← 返回目录](README.md)

## 一句话

`tf.experimental.numpy` 让你在 TensorFlow 张量上使用 NumPy 风格的函数；它仍然是 TF 运算，能跑在设备上，也能参与自动微分。

## 先建立心智模型

“在 TF 里用 NumPy”有三种完全不同的东西，先分清：

| 方式 | 是什么 | 能进图/部署吗 | 有梯度吗 |
|---|---|---|---|
| 纯 NumPy（`import numpy as np`） | 主机上的 Python 数组计算 | 不能直接进 TFLite | 不参与 TF 求导 |
| `tf.experimental.numpy` | NumPy 风格的 **TF 算子** | 能进图；支持的算子可转换 | 支持的算子可以 |
| `tf.numpy_function` | 把 Python/NumPy 函数包成 TF op | 不能进 TFLite | 通常没有/需手动定义 |

这篇讲的是第二种；第一种是数据预处理，第三种是“在 TF 图里调用一段 Python 代码”的逃生口，三者不要混。

## tf.experimental.numpy 是什么

TensorFlow 实现了一套 NumPy 兼容 API，放在 `tf.experimental.numpy` 下：

- `sum`、`mean`、`std`、`min`、`max`；
- `arange`、`linspace`、`zeros`、`ones`；
- `reshape`、`transpose`、`stack`、`concatenate`、`split`；
- `where`、`clip`、`abs`、`exp`、`log`；
- 一部分线性代数、随机、索引操作。

这些函数接收 TF 张量，返回 TF 张量；底层是 TF 算子，不是 NumPy 的 C 实现。因此：

- 可以放在 GPU 上；
- 可以进 `tf.function` 的图；
- 支持梯度的算子可以参与自动微分；
- 不是所有 NumPy API 都实现了，冷门函数可能缺失。

## 和 NumPy 的互操作

- NumPy 数组可以传给 TF 运算，TF 会自动转张量；
- 张量转 NumPy 用 `tensor.numpy()` 或 `np.array(tensor)`；
- 显式转换用 `tf.convert_to_tensor`；
- 两边共享数据通常要拷贝，尤其是 GPU 张量转 NumPy 会同步并拷回主机。

数据预处理用 NumPy 很方便；进入模型前转成 TF 张量；训练循环里不要频繁在两边来回转。

## 类型提升

TF 和 NumPy 的 dtype 默认值、类型提升规则不完全一样：

- NumPy 常见 `float64` / `int64`；TF 常见 `float32` / `int32`。
- TF 的普通算子对 dtype 更严格，`int32 + float32` 往往直接报错。
- `tf.experimental.numpy` 有自己的一套类型提升规则，尽量贴近 NumPy，但仍可能和纯 NumPy 有差异。

`tf.experimental.numpy.experimental_enable_numpy_behavior()` 会让 TF 采用更接近 NumPy 的类型提升和数组转换规则。它是一个全局开关，影响后续运算：

- 适合做 NumPy 代码迁移、交互式实验；
- 生产代码里慎用，先确认 dtype 行为；
- 不同 TF 版本行为可能变化。

跨库边界显式 `tf.cast`，比依赖隐式提升可靠。

## 不可变性和视图

NumPy 用户习惯原地修改和视图：

```python
a[0] = 1          # NumPy 可以
b = a[1:3]        # 可能是视图，改 b 会影响 a
```

TF 张量不可变：

- `a[0] = 1` 不成立；
- 切片/reshape 通常产生新的张量语义，不要依赖共享内存；
- 更新用 `tf.tensor_scatter_nd_update` 或 `tf.Variable`；
- 原地修改的代码要重写成「产生新值」。

这是从 NumPy 迁移到 TF 时最容易出错的地方之一。

## 设备

`tf.experimental.numpy` 调用的是 TF 算子，所以张量可以在 CPU/GPU 上：

- 设备上的运算不经过主机内存；
- `.numpy()` / `np.array(tensor)` 会把结果拷回主机，触发同步；
- 在 GPU 训练循环里频繁转 NumPy 会严重拖慢；
- 混用 NumPy 和 TF 时，注意每一步是否发生拷贝。

## 和 tf.numpy_function 的区别

- `tf.experimental.numpy`：NumPy 风格的 **TF 算子**；能进图、能上设备、支持的算子有梯度。
- `tf.numpy_function`：把一个 **Python/NumPy 函数**包成一个 TF op；函数体在运行时以 Python 执行，不能进 TFLite，梯度通常需要手动定义（或者没有梯度），并且会阻断图优化。

需要部署、求导、跨设备时，用 `tf.experimental.numpy` 的 TF 算子；只是想在训练脚本里调用一段 NumPy 代码，才考虑 `tf.numpy_function`。

## 和 graph / autodiff 的关系

- 大多数 `tf.experimental.numpy` 函数会 Lower 成 TF 算子，可以放进 `tf.function` 的图；
- 支持的算子在 `GradientTape` 下可以求导；
- 不是所有 NumPy API 都有梯度；
- 在 `tf.function` 里用 NumPy 原生函数（`np.*`）不会自动进图，除非它被 `tf.numpy_function` 包装，或者参数是 EagerTensor 且 TF 做了转换。

## 什么时候用

- 把一段 NumPy 预处理代码迁移到 TF 张量上；
- 想在 GPU 上算但语法想保持 NumPy 风格；
- 需要梯度穿过某些数组运算；
- 写和 NumPy 对照的测试；
- 快速实验，不想记两套 API。

模型主体、导出和部署仍然用 TF/Keras 原生 API。TFLite 转换器只认识 TF 图里的算子，不会执行 Python 的 NumPy 代码。

## 常见坑

- 以为 `tf.experimental.numpy` 就是 NumPy；其实 API 覆盖和类型提升都有差异。
- 忘了 `tf.cast`，让 `float64` / `int64` 混进模型。
- 依赖 NumPy 的视图/原地修改语义。
- 在 GPU 张量上频繁 `.numpy()`，性能骤降。
- 在 `tf.function` 里直接调用 `np.*`，以为会被追踪。
- 把 `tf.numpy_function` 放进要转 TFLite 的模型。
- 全局打开 NumPy 行为后，旧代码的 dtype 行为变了。

## 学完能做什么

### 必须能不看资料解释 / 写出来

1. 纯 NumPy、`tf.experimental.numpy`、`tf.numpy_function` 三者的区别。
2. 为什么 TF 张量不可变、没有 NumPy 的视图语义。
3. dtype 差异：`float32` vs `float64`，何时需要 `tf.cast`。
4. GPU 张量转 NumPy 的代价。
5. 为什么部署逻辑只能用图里的 TF 算子。

### 应该理解

- 类型提升规则为什么会影响模型输入。
- `experimental_enable_numpy_behavior` 的全局影响。
- API 覆盖为什么不可能 100% 和 NumPy 一致。
- `tf.numpy_function` 为什么不能进 TFLite。
- 哪些 NumPy 风格算子有梯度。

### 知道即可

- `tf.experimental.numpy` 的完整 API 列表；
- `ndarray` 兼容层的实现；
- NumPy 2.x 的兼容性变化；
- 设备放置和拷贝的具体策略。

## 和 ESP32 路线的关系

- 数据准备、特征工程：NumPy 或 `tf.experimental.numpy` 都可以；
- 模型内部：用 TF/Keras 算子，保证能进图和转换；
- 不要把关键预处理留在 Python/NumPy 里却期望它进入 `.tflite`；需要进模型的逻辑必须写成 TF 运算；
- `tf.numpy_function` 不能转 TFLite，部署路径上不要用；
- 训练和板端预处理要保持一致，否则精度会掉。

## 记住

`tf.experimental.numpy` 是「NumPy 风格的 TF 运算」，不是 NumPy 本身。
`tf.numpy_function` 是「把 Python 函数包成 op」，两者不要混。
边界处转换 dtype，别让 float64 偷偷进模型。
部署逻辑只能用图里的 TF 算子。

官方页面：<https://www.tensorflow.org/guide/tf_numpy?hl=zh-cn>
