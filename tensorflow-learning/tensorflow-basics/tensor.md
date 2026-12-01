# 张量（Tensors）

[← 返回目录](README.md)

## 一句话

张量是 TensorFlow 的基本数据单位：一个多维数组，带 shape 和 dtype，值不可变。

## 三个属性

- **rank（秩）**：有几个维度。标量 rank 0，向量 rank 1，矩阵 rank 2。
- **shape**：每个维度有多长。`(2, 3)` 表示 2 行 3 列；标量的 shape 是 `()`，不是 `(1,)`。
- **dtype**：元素类型，如 `float32`、`int32`、`bool`、`string`。

`tf.constant([[1, 2], [3, 4]])` 的 rank 是 2，shape 是 `(2, 2)`，dtype 是 `int32`。Python 的 `1.0` 通常变成 `float32`，整数通常变成 `int32`；NumPy 常见的是 `float64` / `int64`，跨库时要留意。

## 张量不可变

张量的值一旦创建就固定。`x[0] = 5` 这种原地修改不成立；所有运算都返回新张量。需要可变状态时用 `tf.Variable`，不是张量。

这也是 TF 和 NumPy 最大的使用差异之一：NumPy 习惯原地改，TF 习惯产生新值。不可变换来的是可以安全地共享、缓存、并行和求梯度。

## 创建方式

最常见的是从 Python 列表或 NumPy 数组创建：`tf.constant(...)`、`tf.convert_to_tensor(...)`。按形状批量创建用 `tf.zeros`、`tf.ones`、`tf.fill`、`tf.random.uniform` / `tf.random.normal`。

不需要背所有构造函数。记住一点：**形状和 dtype 通常要在创建时说清楚**，尤其是面向 TFLite 部署的模型，动态性越少越好。

## 运算

- 逐元素运算：`+`、`-`、`*`、`/`，支持广播。
- 矩阵乘法：`@` 或 `tf.matmul`，不是 `*`。
- 归约：`tf.reduce_sum`、`tf.reduce_mean`、`tf.reduce_max`，注意 axis。
- dtype 必须匹配；`int32` 和 `float32` 直接混用通常报错，用 `tf.cast` 显式转换。

广播规则和 NumPy 基本一致：从右往左对齐维度，长度相同或其中一个为 1 才能广播。shape 对不上时，先 print 两个张量的 shape，再检查是不是少了 batch 维或多了一个通道维。

## 形状变换

- `tf.reshape`：按元素顺序重新解释形状，不改变元素顺序；
- `tf.expand_dims` / `tf.newaxis`：加一维；
- `tf.squeeze`：去掉长度为 1 的维度；
- `tf.transpose`：交换维度顺序。

reshape 和 transpose 不是一回事：reshape 不搬数据，transpose 改变维度顺序。做图像模型时，`(N, H, W, C)` 和 `(N, C, H, W)` 的混用是常见错误来源。

## 设备和数值

张量在 CPU 或 GPU 上；`tf.device(...)` 可以指定放置。`.numpy()` 会把值拷贝回主机内存，所以不要在训练循环里对大张量频繁调用它。查看值时用 `tf.print`，或者在 eager 下直接 print。

## 和变量、切片的关系

- 切片是张量的一种取子集操作，见 [tensor_slicing.md](tensor_slicing.md)；
- 变量是带状态的张量容器，见 [variable.md](variable.md)；
- 先分清「一次性的值」和「跨调用保留的状态」，后面的 GradientTape、tf.function 才不会绕晕。

## 和 ESP32 路线的关系

shape 和 dtype 是第一道坎，也是 TFLite 转换报错最常见的来源：

- 输入模型要有明确的 batch 维和特征维；
- TFLite 喜欢静态 shape，`None` 越少越好；
- `float32` 训练，转 int8 量化时再处理 scale/zero_point；
- 图像是 `(H, W, C)`，批量是 `(N, H, W, C)`，不要和 PyTorch 的 `(N, C, H, W)` 混用。

官方页面：<https://www.tensorflow.org/guide/tensor?hl=zh-cn>
