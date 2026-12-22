# 张量（Tensors）

[← 返回目录](README.md)

[![张量示意图](diagrams/tensor.svg)](diagrams/tensor.svg)

## 一句话

张量是 TensorFlow 的基本数据单位：带 **shape、dtype、device** 的多维数组，值不可变；所有运算都产生新的张量。

## 先建立心智模型

把张量想成三样东西的组合：

```text
一块数据（可能为空，也可能是符号占位）
+ shape（每一维多长）
+ dtype（每个元素是什么类型）
```

再加一个运行环境：

```text
device：数据在 CPU 内存还是 GPU 显存
```

TensorFlow 的算子只认这四样信息。shape 和 dtype 决定能连哪些节点，device 决定在哪执行。值在 eager 下存在，在图里只是符号。

## 四个属性

- **rank（秩）**：有几个维度。标量 rank 0，向量 rank 1，矩阵 rank 2。
- **shape**：每一维的长度。`(2, 3)` 是 2 行 3 列；标量的 shape 是 `()`，不是 `(1,)`。
- **dtype**：元素类型。模型常用 `float32`；索引常用 `int32` / `int64`；量化模型用 `int8` / `uint8`。
- **device**：张量在哪个设备上。

```python
x = tf.constant([[1., 2.], [3., 4.]])
x.shape    # (2, 2)
x.dtype    # float32
x.device   # /job:localhost/.../CPU:0 之类
```

TensorFlow 的 Python 浮点数默认 `float32`，整数默认 `int32`；NumPy 常见 `float64` / `int64`，跨库时很容易踩 dtype 坑。

### 形状、秩、大小怎么读

| 想知道 | eager 下 | 图里 |
|---|---|---|
| 秩（轴数） | `x.ndim` | `tf.rank(x)` |
| 形状 | `x.shape`（`TensorShape`） | `tf.shape(x)` |
| 元素总数 | `tf.size(x).numpy()` | `tf.size(x)` |

`.ndim` / `.shape` 是 Python 侧的元数据，返回 `int` 或 `TensorShape`；`tf.rank` / `tf.shape` 返回张量，值要到运行时才算出来。这个区别在 eager 下几乎看不出来，但在 `tf.function` 里很关键：shape 可能只已知一部分（`None`），`.shape` 只能给出静态部分，`tf.shape` 才能拿到运行时真实长度。需要 Python 列表时用 `x.shape.as_list()`；含 `None` 时列表里就是 `None`，不能当具体长度用。

轴的含义比编号重要。常见约定是从全局到局部：batch → 空间维（H, W）→ 特征 C。特征维最靠右，因此同一位置的特征向量在内存中连续（行优先），这也是 TFLite 按通道量化和卷积布局的基础。

## tf.Tensor 和 np.ndarray 的差异

| 维度 | tf.Tensor | np.ndarray |
|---|---|---|
| 可变性 | 不可变，运算产生新值 | 可原地修改 |
| 视图 | 不保证视图语义 | 常见视图/共享内存 |
| 默认 dtype | `float32` / `int32` | `float64` / `int64` |
| 设备 | 可在 CPU/GPU | 主机内存 |
| 计算图 | 图里可以是符号 | 总是具体值 |
| 自动微分 | 支持 TF 算子求导 | 不参与 TF 图求导 |
| 部署 | 可进 SavedModel/TFLite | 需要转换 |

这张表解释了为什么「NumPy 代码直接搬进 TF」经常出问题：默认 dtype、原地修改、视图、设备拷贝都可能不同。

## 不可变意味着什么

张量的值创建后固定。`x[0] = 5`、`x += 1` 这类原地修改不成立；`x + 1` 产生一个新张量，原来的 `x` 不变。

三个直接后果：

1. 张量可以安全地共享、缓存、并行读取；
2. 更新状态必须用 `tf.Variable`，不能用张量；
3. 图里每个运算都是纯函数式的节点，输入确定，输出确定，便于优化和求导。

## 创建和转换

从 Python/NumPy 创建：`tf.constant`、`tf.convert_to_tensor`。按形状创建：`tf.zeros`、`tf.ones`、`tf.fill`、`tf.random.uniform` / `tf.random.normal`。

```python
x = tf.constant([[1., 2.], [3., 4.]])   # (2,2) float32
y = tf.zeros((3, 4))
z = tf.random.normal((2, 3))
```

`tf.TensorSpec(shape, dtype)` 是「张量的规格描述」，不是张量本身。`tf.function` 的输入签名、SavedModel 的输入签名、TFLite 的输入描述，都是这种规格。`None` 表示该维长度运行时才确定。

反向转换：eager 张量用 `t.numpy()` 或 `np.array(t)` 变回 NumPy 数组；图张量没有值，不能转。

## tf.convert_to_tensor：把张量式对象接进来

大多数算子不要求参数一定是 `tf.Tensor`：Python 列表、NumPy 数组、`TensorShape`、`tf.Variable` 都会被自动转换。转换走一张注册表，自定义类型可以用 `tf.register_tensor_conversion_function` 注册。

```python
tf.convert_to_tensor([1, 2, 3])            # int32
tf.convert_to_tensor(np.array([1, 2, 3]))  # int64，保留 NumPy 的 dtype
tf.reduce_max(np.array([1, 2, 3]))         # int64
```

三者的区别：

- `tf.constant(x)` 总是新建一个张量；
- `tf.convert_to_tensor(t)` 在 `t` 已经是张量时直接返回它，不再包一层；
- 传 `tf.Variable` 时读到的是「当前值的快照」，之后再 `assign` 不会改变这个张量。

自动转换很方便，但也让 dtype 跟着来源走：NumPy 的 `int64` / `float64` 不会自动变成 TF 默认的 `int32` / `float32`。

## 索引

索引同时决定两件事：取哪些值、结果的维数变不变。规则和 Python / NumPy 一致：从 0 开始、负索引倒序、`start:stop:step` 切片。

```python
x = tf.constant([[1., 2., 3.], [4., 5., 6.]])
x[0]        # (3,)      整数索引，降一维
x[0:1]      # (1, 3)    切片，保留该维
x[:, 1]     # (2,)      所有行的第 1 列
x[..., 1]   # (2,)      最后一维的第 1 个
x[1, 2]     # ()        标量
```

**整数索引降维，切片保留维**，这是 `(N,)` 与 `(N, 1)` 类 bug 的源头：`x[0]` 是单个样本，`x[0:1]` 是 batch=1 的样本。

`tf.function` 里 Python 切片的边界必须是静态整数；索引来自张量时要用 `tf.gather` / `tf.gather_nd` / `tf.slice`。切片、变量切片赋值和动态索引见 [Tensor 切片](tensor_slicing.md)。

## 运算的三个层次

**逐元素运算**：`+`、`-`、`*`、`/`、`tf.nn.relu`。两个张量 shape 相同（或可广播），对应位置计算。

**矩阵乘**：`@` 或 `tf.matmul`。`(N, K) @ (K, M) -> (N, M)`。`*` 不是矩阵乘，这是最常见的新手错误之一。

**归约**：`tf.reduce_sum`、`tf.reduce_mean`、`tf.reduce_max`。`axis` 决定消掉哪一维：

```text
(N, 5) reduce_sum(axis=1) -> (N,)
(N, 5) reduce_sum(axis=0) -> (5,)
```

函数形式和运算符等价：`tf.add` / `tf.multiply` / `tf.matmul` 与 `+` / `*` / `@` 做同一件事；`tf.nn.softmax`、`tf.math.argmax` 这类算子也在这套体系里。注意 `tf.math.argmax` 返回 **int64** 索引，而 Python 整数常量默认是 int32；拿它和 int32 张量混用时要统一 dtype。

更复杂的 einsum、tensordot、conv，底层也是这些基本操作的组合。

## 归约、比较、排序与 Top-K

除了 `reduce_sum` / `reduce_mean`，还有几类经常一起用的操作：

| 操作 | 作用 | 例子 / 注意点 |
|---|---|---|
| `tf.reduce_min` / `tf.reduce_max` | 全局或沿某个轴取最小 / 最大值 | `tf.reduce_max(x, axis=0)`；不传 `axis` 返回标量 |
| `tf.norm` | 求范数，默认是 L2（平方和开根号） | 输入先转 `float32`；`axis` 指定沿哪维求 |
| `tf.argmax` / `tf.argmin` | 返回最大值 / 最小值所在索引，不返回值 | 默认返回 `int64`，需要 `int32` 时传 `output_type=tf.int32` |
| `tf.equal` | 逐元素比较，返回 `bool` 张量 | 算准确率时通常 `tf.cast(..., tf.float32)` 后求和 |
| `tf.unique` | 一维去重，返回 `(唯一值, 原元素到唯一值的索引)` | 只能处理一维张量 |
| `tf.sort` / `tf.argsort` | 排序 / 返回排序后的原索引 | 默认沿最后一维 `axis=-1`；`direction="DESCENDING"` 降序 |
| `tf.math.top_k` | 取最后一维最大的 k 个值和索引 | 默认降序；`tf.nn.top_k` 是同一操作的别名 |

```python
x = tf.constant([[0, 1, 2, 3],
                 [4, 5, 6, 7],
                 [8, 9, 10, 11]])
tf.reduce_min(x)                    # 0
tf.reduce_max(x, axis=0)            # [8, 9, 10, 11]
tf.cast(x, tf.float32)              # norm 通常要求浮点输入
tf.norm(tf.cast(x, tf.float32), axis=1)
tf.argmax(x, axis=1)                # [3, 3, 3]，与逐行最大值位置一致
tf.argmin(x, axis=0)                # [0, 0, 0, 0]
tf.equal(tf.constant([1, 2, 3]), tf.constant([1, 0, 3]))   # [True, False, True]
tf.unique(tf.constant([10, 20, 10, 30, 20]))               # values [10,20,30]

scores = tf.constant([[3, 1, 4, 2],
                      [9, 7, 5, 8]])
tf.sort(scores, axis=1)             # 每行升序
tf.argsort(scores, axis=1)          # 排序后的原列索引
values, indices = tf.math.top_k(scores, k=2)   # 每行前 2 大
```

几个容易错的点：

- `argmax` / `argmin` / `argsort` / `top_k` 得到的是**索引**，不是值；索引默认 `int64`（`top_k` 的 `indices` 是 `int32`，视版本而定，用前确认）；
- `tf.equal` 的结果是布尔张量，不能直接当数值累加，需要 `tf.cast`；
- `tf.unique` 只接受一维输入；
- `top_k` 沿最后一维取；分类任务中可以对模型输出的 logits 每行取前 k 个候选，计算 top-k 命中；
- `tf.norm` 的整数输入可能报错，先 `tf.cast` 成浮点。

## dtype 比 NumPy 严格

TF 不会默默把 `int32` 和 `float32` 混在一起算，通常会直接报错；需要显式：

```python
tf.cast(x, tf.float32)
```

模型内部要统一 dtype：

- 输入预处理把 `uint8` 转成 `float32`，归一化后再进模型；
- 导出 TFLite 时，输入输出 dtype 又可能变成 `int8`；
- 边界处必须按 scale/zero_point 转换。

`tf.constant(1)` 是 `int32`，`tf.constant(1.)` 是 `float32`。写常量时的小数点会改变 dtype。

NumPy 数组不按这个默认走：`tf.convert_to_tensor(np.array([1, 2, 3]))` 是 `int64`，`np.array([1., 2.])` 是 `float64`。入口处要么 `tf.cast`，要么在造 NumPy 数组时就指定 `np.float32` / `np.int32`。

`tf.cast` 浮点转整数是**截断**（向零取整），不是四舍五入：`tf.cast([2.9, -2.9], tf.int32)` 得到 `[2, -2]`。量化里的取整是「除以 scale、加 zero_point 后再按规则 round」，不能用 `tf.cast` 代替。

复数用 `tf.complex64` / `tf.complex128`，信号处理之外很少见，MCU 部署不支持。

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

广播是逻辑上的扩展，不会真的把小张量复制成大矩阵：算子按索引映射读取同一个元素，所以既省内存也省时间。想强制物化时才用 `tf.broadcast_to`：

```python
tf.broadcast_to(tf.constant([1, 2, 3]), [3, 3])   # 真的分配一个 3x3
```

反向的坑是「广播成功但语义错了」：`(32, 1)` 和 `(32,)` 相减不会报错，而会得到 `(32, 32)`。形状对不上时，先怀疑少了一个 `expand_dims` 或多了一个 `squeeze`。

模型里最常见的坑是 batch 维：

- `(N,)` 是一维，`(N, 1)` 是二维；
- Keras 的 `Input((1,))` 不含 batch，实际输入是 `(N, 1)`；
- 图像是 `(H, W, C)`，批量是 `(N, H, W, C)`；
- 不要把 `(N, 1)` 和 `(N,)` 混着用，广播可能悄悄产生错误形状而不报错。

## shape 相关的操作

| 操作 | 作用 | 是否改变数据顺序 |
|---|---|---|
| `tf.reshape` | 按行优先重新解释形状 | 否（只改解释） |
| `tf.transpose` | 交换维度顺序 | 是（搬数据） |
| `tf.expand_dims` / `x[None]` | 加一维 | 否 |
| `tf.squeeze` | 去掉长度为 1 的维 | 否 |
| `tf.concat` | 沿已有维拼接 | 是（组合数据） |
| `tf.stack` | 新建一维堆叠 | 是（组合数据） |
| `tf.split` / `tf.unstack` | 沿某一维拆成多份 / 拆成去掉该维的切片列表 | 是（拆成多个张量） |
| `tf.pad` | 在边缘补值 | 是（生成新张量） |
| `tf.tile` | 沿各维重复张量 | 是（复制数据） |
| `tf.meshgrid` | 由一维坐标生成坐标网格 | 否（生成坐标张量） |

reshape 和 transpose 不是一回事。做图像模型时，`(N, H, W, C)` 与 `(N, C, H, W)` 的混用是常见 bug。`tf.split` / `tf.unstack`、`tf.gather` / `tf.gather_nd`、`tf.boolean_mask` / `tf.scatter_nd` 和 `tf.where` 的细节见 [Tensor 切片](tensor_slicing.md)。

`tf.reshape` 不复制底层数据，只是用新形状重新解释同一块缓冲区，所以很快。硬性条件只有元素总数不变；实践中合理的用法是只合并/拆分相邻轴（或增删长度为 1 的维）。三个细节：

- 可以用一个 `-1` 让 TF 自动推断该维长度，但只能有一个；
- 元素总数对不上会报 `InvalidArgumentError`，例如 30 个元素不能 reshape 成 `(7, -1)`；
- reshape 不能交换轴的顺序：`(3, 2, 5)` 直接 reshape 成 `(2, 3, 5)` 会打乱元素归属；换轴要用 `tf.transpose`。

`tf.transpose` 改变轴的排列，通常伴随数据搬运；`tf.concat` / `tf.stack` 也会产生新的缓冲区。模型里频繁 transpose 是性能信号，在高维特征图上尤其明显。

对 `tf.Variable` 调用 `tf.reshape` 只会得到一个基于当前值的新张量，变量本身的 shape 不变（见 [变量](variable.md)）。

### 填充、复制和网格

**`tf.pad`**：在张量边缘填充，默认补 0。`paddings` 的形状是 `[rank, 2]`，每一行表示该维 `[前面补多少, 后面补多少]`。

```python
p = tf.constant([[1, 2], [3, 4]])
tf.pad(p, [[1, 0], [0, 1]])                    # (2,2) -> (3,3)，其余补 0
tf.pad(p, [[1, 1], [1, 1]], constant_values=9) # 四周补 1 圈 9
```

**`tf.tile`**：沿每一维重复指定次数，`multiples` 的长度要和 rank 一致。它不会改变 rank，但会产生重复的新数据。

```python
t = tf.constant([[1, 2], [3, 4]])
tf.tile(t, [2, 3])       # 行重复 2 次、列重复 3 次：(2,2) -> (4,6)
```

**`tf.meshgrid`**：把两个一维坐标展开成网格，常用于生成像素坐标、检测框网格。

```python
xs = tf.range(3)         # [0, 1, 2]
ys = tf.range(2)         # [0, 1]
gx, gy = tf.meshgrid(xs, ys)                   # indexing="xy"：shape (2,3)
gx_ij, gy_ij = tf.meshgrid(xs, ys, indexing="ij")  # shape (3,2)
```

- 默认 `indexing="xy"`：输出 shape 是 `(len(y), len(x))`，`gx` 每行重复 `xs`，`gy` 每列重复 `ys`；
- `indexing="ij"`：输出 shape 是 `(len(x), len(y))`，按矩阵行列下标生成网格；
- `meshgrid` 只是生成坐标张量，不会自动读取图像；网格较大时也会占内存。

## eager 张量和图张量

eager 下的 `EagerTensor` 有具体值，可以 `.numpy()`、打印、参与 Python 控制流。

图里的张量是符号：只有 dtype 和 shape（有时 shape 也含 `None`），没有值。你在 `tf.function` 里对张量做的每个操作，只是在图里加节点；真正的值要等执行时才有。

同一个函数在 tracing 时看到的是符号张量，所以：

- `.numpy()`、`int(x)`、`bool(x)` 会失败；
- 依赖张量值的 Python `if` / `for` 需要被 AutoGraph 转成 `tf.cond` / `tf.while_loop`；
- shape 变化可能导致重新 tracing。

shape 含 `None` 的情况只出现在符号化建图 API 里：`tf.function`、Keras 函数式 API；`tf.RaggedTensor` 是例外。eager 张量的 shape 总是完整的。

## 内存和设备

张量可能位于 CPU 或 GPU。GPU 张量转 NumPy 会同步设备并把数据拷回主机：

```python
v = x.numpy()   # 可能触发 device -> host 拷贝
```

在训练循环里对大张量频繁 `.numpy()` 会严重拖慢速度。查看张量值用 `tf.print`（图内）或少量采样。

调试设备放置时可以在程序开头打开日志：

```python
tf.debugging.set_log_device_placement(True)
```

它会打印每个 op 和变量落在哪个设备。TFLite 转换阶段没有设备选择问题，但训练时把变量和计算放在不同设备会引入额外的拷贝。

## 特殊类型的张量

`tf.Tensor` 基类要求数据是「矩形」的：每一维长度固定。下面几类张量放宽了这个限制，或者换了存储方式。

### 字符串张量

`tf.string` 的元素是**变长字节串**，不是 Python 的 Unicode `str`：

- 打印时带 `b'...'` 前缀；传入 Python 字符串会按 UTF-8 编码；
- 字符串长度不是张量的一个轴，所以 `(3,)` 的字符串张量里三个字符串可以长短不一；
- 字符串是原子值，不能像 Python 字符串那样逐字符索引，也不能直接 `tf.cast` 成数字；字节串可以用 `tf.io.decode_raw` 解成 `uint8`，Unicode 可以用 `tf.strings.unicode_decode` 转成码点；
- 操作用 `tf.strings`：`split`、`substr`、`to_number`、`unicode_split` / `unicode_decode`、`bytes_split`；`tf.io` 负责图像、CSV 等字节数据的解码。

```python
text = tf.constant("1 10 100")
nums = tf.strings.to_number(tf.strings.split(text, " "))   # float32
```

对字符串**向量**做 `tf.strings.split` 会返回 `RaggedTensor`，因为每行拆出的段数不同。

### RaggedTensor

某一维长度可变的数据用 `tf.ragged.constant` 创建：

```python
r = tf.ragged.constant([[0, 1, 2, 3], [4, 5], [6, 7, 8], [9]])
r.shape    # (4, None)
```

直接把非矩形列表传给 `tf.constant` 会报 `ValueError: Can't convert non-rectangular Python sequence to Tensor.`。`r.to_tensor()` 会按最长行补齐，变回普通张量。细节见 [不规则张量](ragged_tensor.md)。

### SparseTensor

只存非零元素的坐标和值：

```python
s = tf.sparse.SparseTensor(indices=[[0, 0], [1, 2]],
                           values=[1, 2],
                           dense_shape=[3, 4])
tf.sparse.to_dense(s)   # 3x4，其余位置为 0
```

`indices` 的形状是 `[N, rank]`，一般按行优先排序；`values` 与 `indices` 一一对应；`dense_shape` 是原始形状。省的是存储和部分计算，代价是算子支持有限。细节见 [稀疏张量](sparse_tensor.md)。

### Variant / resource

`tf.Variable` 的句柄、数据集迭代器等以 resource 形式出现在图里。它们不是普通数值张量，不能直接序列化进 TFLite。

这些类型扩展了「矩形张量」的表达能力，但转换器、量化工具和 TFLM 算子通常只接受普通稠密张量。部署前 ragged / sparse 要 `to_tensor` / `to_dense`（或改用 padding），string 要先编码成数字特征。

## 常见误区

- 把 `(N,)` 和 `(N, 1)` 当同一回事，导致 Dense 输出 shape 错。
- 用 `*` 做矩阵乘；应该用 `@`。
- 以为 `reshape` 会重排元素；它只改变形状解释。
- 用 Python `for` 遍历张量元素做计算；会产生大量小算子，应该向量化。
- 忽略 dtype：NumPy 的 `float64` 直接进模型，导致类型错误或额外转换。
- 把 `tf.cast` 当四舍五入用；浮点转整数是截断。
- 拿 `tf.math.argmax` 的 int64 结果去和 int32 索引混用。
- 用 `x[0]` 当 batch=1，实际丢了一维；需要保维时用 `x[0:1]`。
- 对 `tf.Variable` 做 `tf.reshape`，以为变量形状变了；变的只是返回的新张量。
- 以为张量能原地改；需要状态用 `tf.Variable`。
- 在 `tf.function` 里对大张量 `.numpy()`，结果直接报错或破坏图。
- 把字符串张量当 Python 字符串，试图按下标取字符或用 `tf.cast` 转数字。
- 把非矩形列表直接喂给 `tf.constant`；变长数据要用 `tf.ragged.constant`。

## 掌握标准

1. shape、dtype、device、rank 各是什么；标量的 shape 为什么是 `()`。
2. `.shape` / `.ndim` 与 `tf.shape` / `tf.rank` 的区别，以及图里为什么需要后者。
3. 为什么张量不可变；需要可变状态时用什么。
4. 广播的右对齐规则，能判断 `(2,3)+(2,)`、`(3,1)+(3,)` 能不能算；知道广播不物化、`tf.broadcast_to` 会物化。
5. `@` 和 `*` 的区别；reshape 和 transpose 的区别；reshape 的 `-1` 和「只能合并/拆分相邻轴」。
6. 整数索引与切片对维数的影响；为什么 `(N,)` 和 `(N,1)` 不是一回事。
7. `tf.convert_to_tensor` 的自动转换规则，以及 NumPy dtype 为什么会被保留。
8. 为什么在 `tf.function` 里 `.numpy()` 会失败。
9. 常用聚合与排序：`reduce_min` / `reduce_max`、`tf.norm`、`argmax` / `argmin`、`equal`、`unique`、`sort` / `argsort`、`top_k` 分别返回什么、索引是什么 dtype。
10. `tf.pad` 的 `paddings` 形状、`tf.tile` 的 `multiples` 长度、`tf.meshgrid` 两种 `indexing` 的输出 shape。

### 应该理解

- TF 的 dtype 为什么比 NumPy 严格；`tf.cast` 用在哪、截断意味着什么。
- TensorSpec 是什么，和 Tensor 有什么区别。
- eager 张量和图张量的区别；`None` 形状只出现在符号化 API 里。
- 为什么 GPU 张量转 NumPy 会慢；设备放置日志怎么看。
- 字符串张量为什么是字节串；ragged / sparse 各自适合什么数据。
- TFLite 为什么偏好静态 shape。

### 知道即可

- string / variant / resource 张量的细节；
- ragged / sparse 的内部存储与 `to_tensor` / `to_dense` 的补齐行为；
- 设备放置策略与软放置；
- XLA 对 shape 的要求。

## 和 ESP32 路线的关系

shape 和 dtype 是 TFLite 转换报错的两大来源：

- 输入模型要有明确的 batch 维和特征维；MCU 端通常 batch=1。
- TFLite / TFLM 偏好静态 shape，`None` 越少越好；动态 shape 支持有限。
- 量化后输入输出是 `int8` / `uint8`，预处理要按 scale/zero_point 映射。
- 图像 `(H, W, C)`、IMU `(timesteps, axes)`，训练和端侧必须同构。
- 张量在训练后会被固化成权重和算子参数，部署端没有「Python 张量」这一层。
- TFLM 只接受稠密、静态 shape 的普通张量；ragged / sparse / string 通常要在训练端转成稠密并补齐。
- 负索引、切片、reshape 这些规则在转换时会被固化成常量或算子参数，端侧没有 Python 索引这一层。

## 记住

shape + dtype + device 是张量的全部身份。
张量不可变，运算产生新值；状态用 Variable。
整数索引降维、切片保维；广播先看右对齐。
reshape 不换轴，部署前把 shape 和 dtype 写死。

官方页面：<https://www.tensorflow.org/guide/tensor?hl=zh-cn>
