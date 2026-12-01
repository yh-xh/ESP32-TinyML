# Tensor 切片（Tensor slicing）

[← 返回目录](README.md)

## 一句话

切片是从张量里取子集；TF 张量不可变，切片返回新张量，形状会随索引用法变化。

## Python 索引基础

- `x[0]`：取第 0 个元素，维度减少一维；
- `x[1:3]`：取 1 到 2，保留该维；
- `x[::2]`：步长 2；
- `x[-1]`：最后一个；
- `x[..., 0]`：省略前面所有维，取最后一维的第 0 个；
- `x[None]` / `tf.newaxis`：加一维。

整数索引会降维，切片保留维度。`x[0]` 和 `x[0:1]` 的结果 shape 不同，这是最常见的 shape bug 来源之一。

## 多维切片

`x[i, j]` 等价于 `x[i][j]`；`x[1:3, 0]` 取第 1~2 行的第 0 列；`x[:, 0]` 取所有行的第 0 列。

在批量数据里：

- `x[0]` 取第一个样本；
- `x[:, 0]` 取所有样本的第一个特征；
- `x[..., -1]` 取最后一维的最后一个值。

先写清楚「我要保留哪些维、去掉哪些维」，再写索引。

## TF 的切片算子

Python 索引适合静态、简单的切片；需要动态索引或更复杂的控制时用这些：

- `tf.slice(input, begin, size)`：从 begin 开始取 size；
- `tf.strided_slice`：begin/end/strides，支持负步长和掩码；
- `tf.gather(params, indices, axis=...)`：按索引取整行 / 整列；
- `tf.gather_nd`：按多维坐标取元素；
- `tf.boolean_mask`：按布尔掩码取；
- `tf.split` / `tf.unstack`：拆分；
- `tf.concat` / `tf.stack`：合并。

Python 切片的边界必须是静态的整数；如果索引来自张量，用 `tf.gather` 或 `tf.slice`，不要用 Python 索引。

## 变量切片赋值

张量不可变，不能 `x[0] = 5`。变量可以：

```python
v[0:2].assign(...)
v[0].assign(5.0)
```

对普通张量做「更新」，要用 `tf.tensor_scatter_nd_update` 之类的函数生成新张量；对变量则可以直接切片 `.assign`。

## 梯度和性能

切片、gather、strided_slice 都有梯度，反向会把梯度散回原位置。切片本身通常不复制整个张量，但跨设备或转 NumPy 会拷贝。频繁的小切片比一次大切片慢，能合并就合并。

## 和 ESP32 / TFLite 的关系

- 简单切片和 gather 在 TFLite 里有对应算子；
- 动态索引、负步长、复杂 strided_slice 的支持有限，部署前用转换器验证；
- 输入 shape 要固定，避免在板端做依赖运行时 shape 的花式切片；
- 预处理里的切片尽量放在 PC 上做，模型里只保留必要的切片。

## 记住

整数索引降维，切片保留维度。
张量切片得到新张量，变量切片才能 assign。
动态索引用 gather，静态索引用 Python 切片。
shape 不对时，先打印切片的输入和输出 shape。

官方页面：<https://www.tensorflow.org/guide/tensor_slicing?hl=zh-cn>
