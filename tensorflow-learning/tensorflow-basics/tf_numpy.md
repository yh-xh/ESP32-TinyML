# NumPy API（tf.experimental.numpy）

[← 返回目录](README.md)

## 一句话

`tf.experimental.numpy` 让你在 TensorFlow 张量上使用 NumPy 风格的函数；它仍然是 TF 运算，能跑在 GPU 上，也能参与自动微分。

## 它是什么

TensorFlow 实现了一套 NumPy 兼容的 API，放在 `tf.experimental.numpy` 下。常用函数有 `sum`、`mean`、`arange`、`linspace`、`reshape`、`stack`、`concatenate`、`where` 等，名字和语义尽量贴近 NumPy。

它不是把 TF 变成 NumPy，也不是在 TF 里嵌一个 NumPy。调用的是 TF 算子，返回 `tf.Tensor`；因此可以利用设备加速、图执行和梯度。

## 和 NumPy 的互操作

- NumPy 数组可以直接传给 TF 运算，TF 会自动转成张量；
- 张量转 NumPy 用 `tensor.numpy()` 或 `np.array(tensor)`；
- 显式转换用 `tf.convert_to_tensor`；
- 两边共享数据通常要拷贝，尤其是 GPU 张量转 NumPy 会同步并拷回主机。

数据预处理用 NumPy 很方便；进入模型前转成 TF 张量；训练循环里不要频繁在两边来回转。

## NumPy 行为开关

`tf.experimental.numpy.experimental_enable_numpy_behavior()` 会让 TF 采用更接近 NumPy 的类型提升和数组转换规则。它是一个全局开关，影响后续运算，适合做 NumPy 代码迁移或实验；生产代码里慎用，先确认 dtype 行为。

## 和 NumPy 的主要差异

- **不可变**：张量不能原地修改，`a[0] = 1` 不成立；要更新用 `tf.tensor_scatter_nd_update` 或 `tf.Variable`。
- **dtype 默认值**：NumPy 常见 `float64` / `int64`，TF 常见 `float32` / `int32`；跨库混用要显式 `tf.cast`，否则类型提升结果可能和预期不同。
- **没有视图**：切片和 reshape 通常产生新张量（或新的张量视图语义），不要依赖 NumPy 的原地视图行为。
- **设备**：张量可能在 GPU 上，NumPy 数组在主机内存；跨设备要拷贝。
- **API 覆盖**：不是所有 NumPy 函数都有对应实现，冷门函数可能缺失或行为不同。

## 什么时候用

- 把一段 NumPy 预处理代码迁移到 TF 张量上；
- 想在 GPU 上算但语法想保持 NumPy 风格；
- 需要梯度穿过某些数组运算；
- 写和 NumPy 对照的测试。

模型主体、导出和部署仍然用 TF / Keras 原生 API。TFLite 转换器只认识 TF 图里的算子，不会执行 Python 的 NumPy 代码。

## 和 ESP32 路线的关系

- 数据准备、特征工程：NumPy 或 `tf.experimental.numpy` 都可以；
- 模型内部：用 TF / Keras 算子，保证能进图和转换；
- 不要把关键预处理留在 Python / NumPy 里却期望它进入 `.tflite`；需要进模型的逻辑必须写成 TF 运算；
- 训练和板端预处理要保持一致，否则精度会掉。

## 记住

`tf.experimental.numpy` 是「NumPy 风格的 TF 运算」，不是 NumPy 本身。
边界处转换 dtype，别让 float64 偷偷进模型。
部署逻辑只能用图里的 TF 算子。

官方页面：<https://www.tensorflow.org/guide/tf_numpy?hl=zh-cn>
