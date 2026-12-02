# Tensor 切片（Tensor slicing）

[← 返回目录](README.md)

## 一句话

切片是从张量里取子集；TF 张量不可变，切片返回新张量，形状会随索引用法变化。

## 先建立心智模型

切片本质上是回答三个问题：

```text
从哪一维取？
取哪些下标？
取完维数变不变？
```

前两个决定数据，第三个决定 shape。绝大多数切片 bug 不是「取错值」，而是「维数变了但后面还按原来的 shape 用」。

## 整数索引 vs 切片

| 写法 | 结果 | 维度 |
|---|---|---|
| `x[0]` | 第 0 个元素 | 降一维 |
| `x[0:1]` | 第 0 个，但保留该维 | 维数不变 |
| `x[1:3]` | 下标 1、2 | 维数不变 |
| `x[::2]` | 步长 2 | 维数不变 |
| `x[-1]` | 最后一个 | 降一维 |
| `x[..., 0]` | 最后一维的第 0 个 | 降一维 |
| `x[None]` | 加一维 | 加一维 |
| `x[:, 0:1]` | 所有行的第 0 列，保留列维 | 维数不变 |

```text
x.shape = (32, 10)
x[0].shape      = (10,)
x[0:1].shape    = (1, 10)
x[:, 0].shape   = (32,)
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

## Python 索引 vs TF 算子

| 场景 | 用什么 | 索引来源 |
|---|---|---|
| 静态、简单切片 | Python 索引 `x[i:j]` | Python int / None |
| 动态范围 | `tf.slice` / `tf.strided_slice` | 张量 |
| 按索引取整行/列 | `tf.gather(x, indices, axis=...)` | 张量 |
| 多维坐标取元素 | `tf.gather_nd` | 张量 |
| 布尔掩码 | `tf.boolean_mask` | 布尔张量 |
| 拆分 | `tf.split` / `tf.unstack` | 静态/动态 |
| 合并 | `tf.concat` / `tf.stack` | — |

在 `tf.function` 里，Python 切片的边界必须是静态整数：

```python
x[i:j]        # i、j 必须是 Python int 或 None
x[tensor]     # 报错，不能用张量做 Python 索引
```

如果索引来自运行时数据，用 `tf.gather` / `tf.gather_nd` / `tf.slice`。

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

## 学完能做什么

### 必须能不看资料解释 / 写出来

1. 整数索引和切片的维度差异；`x[0]` vs `x[0:1]`。
2. 多维切片和 batch 维的取法：`x[0]`、`x[:, 0]`、`x[..., -1]`。
3. 静态索引和动态索引的分界；什么场景用 `tf.gather` / `tf.slice`。
4. 张量不能切片赋值，变量可以 `.assign`。
5. 切片/gather 的梯度如何散回原位置。

### 应该理解

- 为什么 Python 切片边界在 `tf.function` 里必须是静态的。
- 为什么动态索引会让 shape 变成 `None`。
- 为什么 gather 比连续切片慢。
- 重复索引对梯度和 scatter 的影响。
- TFLite 对切片算子的支持限制。

### 知道即可

- `tf.strided_slice` 的掩码参数；
- `tf.gather_nd` 的坐标格式；
- `tf.scatter_nd` 的重复索引语义；
- 底层 slice kernel 的实现。

## 和 ESP32 路线的关系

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
