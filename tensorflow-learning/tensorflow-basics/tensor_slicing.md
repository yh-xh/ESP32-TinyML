# Tensor 切片（Tensor slicing）

[← 返回目录](README.md)

## 一句话

切片是从张量里取子集；TF 张量不可变，切片返回新张量，形状会随索引用法变化。

## 索引的基本语义

- `x[0]`：取第 0 个元素，**降维**。
- `x[0:1]`：取第 0 个元素，**保留维度**。
- `x[1:3]`：取下标 1、2。
- `x[::2]`：步长 2。
- `x[-1]`：最后一个。
- `x[...]`：省略号，代表前面所有维。
- `x[..., 0]`：取最后一维的第 0 个。
- `x[None]` / `tf.newaxis`：加一维。
- `x[:, 0]`：取所有行的第 0 列。

整数索引降维，切片保留维度：

```text
x.shape = (32, 10)
x[0].shape    = (10,)
x[0:1].shape  = (1, 10)
x[:, 0].shape = (32,)
x[:, 0:1].shape = (32, 1)
```

`x[0]` 和 `x[0:1]` 的 shape 不同，是模型 shape bug 的高频来源。

## 多维切片

`x[i, j]` 可以理解为先取第 i 行、再取第 j 列；`x[1:3, 0]` 取第 1~2 行的第 0 列。

在批量数据里：

- `x[0]`：第一个样本；
- `x[:, 0]`：所有样本的第一个特征；
- `x[..., -1]`：最后一维的最后一个值；
- `x[:, None]`：在第二维插入一个长度为 1 的维。

写索引前先明确：要保留哪些维、去掉哪些维。`x[:, 0]` 和 `x[..., 0]` 在二维时一样，在高维时结果不同。

## TF 的切片算子

Python 索引适合静态、简单的切片；需要动态索引或更复杂的控制时用：

- `tf.slice(input, begin, size)`：从 begin 开始取 size；
- `tf.strided_slice`：begin/end/strides，支持负步长和掩码；
- `tf.gather(params, indices, axis=...)`：按索引取整行/整列；
- `tf.gather_nd`：按多维坐标取元素；
- `tf.boolean_mask`：按布尔掩码取；
- `tf.split` / `tf.unstack`：拆分；
- `tf.concat` / `tf.stack`：合并。

## 静态索引 vs 动态索引

在 `tf.function` 里，Python 切片的边界必须是静态整数：

```python
x[i:j]        # i、j 必须是 Python int 或 None
x[tensor]     # 报错，不能用张量做 Python 索引
```

如果索引来自运行时数据：

- 用 `tf.gather(x, indices, axis=...)`；
- 用 `tf.gather_nd` 做多维坐标；
- 用 `tf.slice` / `tf.strided_slice`，参数可以是张量。

静态切片在 tracing 时就定死了，shape 更可预测；动态索引会在图里变成算子，shape 可能含 `None`。

## 变量切片赋值

张量不可变，不能 `x[0] = 5`。变量可以：

```python
v[0:2].assign(...)
v[0].assign(5.0)
```

对普通张量做「更新」，要用：

- `tf.tensor_scatter_nd_update`；
- `tf.scatter_nd`；
- 或者用 `tf.where` 生成新张量。

对变量则可以直接切片 `.assign`，它是原地更新资源。

## 梯度

切片、gather、strided_slice 通常都有梯度：

- 切片/gather 的反向是把梯度散回原位置（scatter-add）；
- 重复索引会累加梯度；
- 整型索引不可导，但索引本身不参与求导；
- 用 `tf.stop_gradient` 可以截断某一路。

如果梯度是 `None`，先检查索引/操作是否可微，或者是否被 `stop_gradient` 截断。

## 性能

- 连续切片（相邻元素）通常比 gather 快；
- gather 会产生不规则的内存访问，GPU 上尤其明显；
- 切片本身可能不复制整个张量，但跨设备、转 NumPy 会拷贝；
- 大量小切片比一次大切片慢；能合并就合并；
- 在训练循环里对张量做 Python 循环切片，通常会产生很多小算子。

## 和 ESP32 / TFLite 的关系

- 简单切片、`SLICE` / `STRIDED_SLICE` / `GATHER` 在 TFLite 里有对应算子；
- 动态索引、负步长、复杂掩码的支持有限，部署前用转换器验证；
- 输入 shape 要固定，避免在板端做依赖运行时 shape 的花式切片；
- 预处理里的切片尽量放在 PC 上做，模型里只保留必要的切片；
- 算子没注册时，TFLM 会报 `Didn't find op`。

## 常见坑

- 整数索引降维，导致后续 Dense/Conv 的输入 rank 不对。
- `x[:, 0]` 和 `x[..., 0]` 混用，高维时结果不同。
- 用张量做 Python 切片边界；应该用 `tf.gather` / `tf.slice`。
- 以为张量切片能原地赋值；需要变量或 scatter。
- gather 的 axis 写错，取到了错误的维度。
- 重复索引 scatter 时梯度累加，数值和预期不同。
- 在 `tf.function` 里用动态切片导致 shape 变成 `None`，后续层报错。

## 记住

整数索引降维，切片保留维度。
张量切片得到新张量，变量切片才能 assign。
动态索引用 gather，静态索引用 Python 切片。
shape 不对时，先打印切片的输入和输出 shape。

官方页面：<https://www.tensorflow.org/guide/tensor_slicing?hl=zh-cn>
