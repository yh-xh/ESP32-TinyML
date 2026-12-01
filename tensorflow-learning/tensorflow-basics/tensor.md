# 张量（Tensors）

[← 返回目录](README.md)

## 一句话

张量是 TensorFlow 的基本数据单位：带 **shape、dtype、device** 的多维数组，值不可变；所有运算都产生新的张量。

## 四个属性

- **rank（秩）**：有几个维度。标量 rank 0，向量 rank 1，矩阵 rank 2。
- **shape**：每一维的长度。`(2, 3)` 是 2 行 3 列；标量的 shape 是 `()`，不是 `(1,)`。
- **dtype**：元素类型。模型常用 `float32`；索引常用 `int32` / `int64`；量化模型用 `int8` / `uint8`。
- **device**：张量在 CPU 内存还是 GPU 显存上。设备不同，运算可能触发拷贝。

`tf.constant([[1, 2], [3, 4]])` 的 rank 是 2，shape 是 `(2, 2)`，dtype 是 `int32`。Python 浮点数默认 `float32`，整数默认 `int32`；NumPy 常见 `float64` / `int64`，跨库时很容易踩 dtype 坑。

## 不可变意味着什么

张量的值创建后固定。`x[0] = 5`、`x += 1` 这类原地修改不成立；`x + 1` 产生一个新张量，原来的 `x` 不变。

这带来三个直接后果：

1. 张量可以安全地共享、缓存、并行读取，不需要担心某处偷偷改值；
2. 更新状态必须用 `tf.Variable`，不能用张量；
3. 图里每个运算都是纯函数式的节点，输入确定，输出确定，便于优化和求导。

NumPy 的「视图」思维要放下：TF 切片、reshape 通常产生新的张量语义，不要假设它们和原数组共享内存。

## 创建和转换

从 Python/NumPy 创建：`tf.constant`、`tf.convert_to_tensor`。按形状创建：`tf.zeros`、`tf.ones`、`tf.fill`、`tf.random.uniform` / `tf.random.normal`。

```python
x = tf.constant([[1., 2.], [3., 4.]])   # shape (2,2), dtype float32
y = tf.zeros((3, 4))                    # 全 0
z = tf.random.normal((2, 3))            # 正态随机
```

`tf.TensorSpec(shape, dtype)` 是「张量的规格描述」，不是张量本身。`tf.function` 的输入签名、SavedModel 的输入签名、TFLite 的输入描述，都是这种规格。shape 里的 `None` 表示该维长度在运行时才确定。

## 运算的三个层次

**逐元素运算**：`+`、`-`、`*`、`/`、`tf.nn.relu`。两个张量 shape 相同（或可广播），对应位置计算。

**矩阵乘**：`@` 或 `tf.matmul`。`(N, K) @ (K, M) -> (N, M)`。`*` 不是矩阵乘，这是最常见的新手错误之一。

**归约**：`tf.reduce_sum`、`tf.reduce_mean`、`tf.reduce_max`。`axis` 决定消掉哪一维：

```text
(N, 5) reduce_sum(axis=1) -> (N,)
(N, 5) reduce_sum(axis=0) -> (5,)
```

einsum、tensordot、conv 等更复杂的运算，底层也是这些基本操作的组合。

## dtype 比 NumPy 严格

TF 不会默默把 `int32` 和 `float32` 混在一起算，通常会直接报错；需要显式：

```python
tf.cast(x, tf.float32)
```

模型内部要统一 dtype。输入预处理把 `uint8` 转成 `float32`，归一化后再进模型；导出 TFLite 时，输入输出 dtype 又可能变成 `int8`，边界处必须转换。

`tf.constant(1)` 是 `int32`，`tf.constant(1.)` 是 `float32`。写常量时的小数点会改变 dtype。

## 广播规则

广播让不同 shape 的张量临时「扩展」到能逐元素运算。规则和 NumPy 一致：

1. 从最右维开始对齐；
2. 每一维长度相等，或其中一个为 1，或其中一个缺失（视为 1）；
3. 结果取每维较大值。

```text
(3, 1) + (3,)      -> (3, 3)   右对齐：1 广播成 3
(2, 3) + (3,)      -> (2, 3)   第二维匹配
(2, 3) + (2,)      -> 报错     右对齐后 3 与 2 不匹配
```

模型里最常见的坑是 batch 维：

- `(N,)` 是一维，`(N, 1)` 是二维；
- Keras 的 `Input((1,))` 不含 batch，实际输入是 `(N, 1)`；
- 图像是 `(H, W, C)`，批量是 `(N, H, W, C)`；
- 不要把 `(N, 1)` 和 `(N,)` 混着用，广播可能悄悄产生错误形状而不报错。

## 形状变换

- `tf.reshape`：按行优先顺序重新解释形状，不改变元素顺序；元素总数必须一致。
- `tf.expand_dims` / `x[None]` / `tf.newaxis`：加一维。
- `tf.squeeze`：去掉长度为 1 的维。
- `tf.transpose`：交换维度顺序；会搬数据。
- `tf.concat` / `tf.stack`：沿已有维拼接 / 新建一维堆叠。

reshape 和 transpose 不是一回事。`reshape` 只改「怎么解释同一串元素」，`transpose` 改的是维度顺序和内存布局。做图像模型时，`(N, H, W, C)` 与 `(N, C, H, W)` 的混用是常见 bug。

## eager 张量和图张量

eager 下的 `EagerTensor` 有具体值，可以 `.numpy()`、打印、参与 Python 控制流。

图里的张量是符号：只有 dtype 和 shape（有时 shape 也含 `None`），没有值。你在 `tf.function` 里对张量做的每个操作，只是在图里加节点；真正的值要等执行时才有。

同一个函数在 tracing 时看到的是符号张量，所以：

- `.numpy()`、`int(x)`、`bool(x)` 会失败；
- 依赖张量值的 Python `if` / `for` 需要被 AutoGraph 转成 `tf.cond` / `tf.while_loop`；
- shape 变化可能导致重新 tracing（详见图和函数）。

## 内存和设备

张量可能位于 CPU 或 GPU。GPU 张量转 NumPy 会同步设备并把数据拷回主机：

```python
v = x.numpy()   # 可能触发一次 device -> host 拷贝
```

在训练循环里对大张量频繁 `.numpy()` 会严重拖慢速度。查看张量值用 `tf.print`（图内）或少量采样。

## 特殊类型的张量

- **字符串张量**：dtype 是 `tf.string`，元素是字节串；不能直接当数字算。
- **RaggedTensor**：变长行，见 [不规则张量](ragged_tensor.md)。
- **SparseTensor**：只存非零元素，见 [稀疏张量](sparse_tensor.md)。
- **Variant / resource**：如 `tf.Variable` 的句柄，图里以资源形式出现。

它们扩展了「矩形张量」的表达能力，但很多算子和部署工具只支持普通稠密张量。

## 常见误区

- 把 `(N,)` 和 `(N, 1)` 当同一回事，导致 Dense 输出 shape 错。
- 用 `*` 做矩阵乘；应该用 `@`。
- 以为 `reshape` 会重排元素；它只改变形状解释。
- 用 Python `for` 遍历张量元素做计算；这会产生大量小算子，应该向量化。
- 忽略 dtype：NumPy 的 `float64` 直接进模型，导致类型错误或额外转换。
- 以为张量能原地改；需要状态用 `tf.Variable`。
- 在 `tf.function` 里对大张量 `.numpy()`，结果直接报错或破坏图。

## 和 ESP32 路线的关系

shape 和 dtype 是 TFLite 转换报错的两大来源：

- 输入模型要有明确的 batch 维和特征维；MCU 端通常 batch=1。
- TFLite / TFLM 偏好静态 shape，`None` 越少越好；动态 shape 支持有限。
- 量化后输入输出是 `int8` / `uint8`，预处理要按 scale/zero_point 映射。
- 图像 `(H, W, C)`、IMU `(timesteps, axes)`，训练和端侧必须同构。
- 张量在训练后会被固化成权重和算子参数，部署端没有「Python 张量」这一层。

## 记住

shape + dtype + device 是张量的全部身份。
张量不可变，运算产生新值；状态用 Variable。
广播不是万能对齐，先看右对齐后的每一维。
部署前把 shape 和 dtype 写死，比什么优化都重要。

官方页面：<https://www.tensorflow.org/guide/tensor?hl=zh-cn>
