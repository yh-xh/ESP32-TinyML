# Tensor 切片（Tensor slicing）

[← 返回目录](README.md)

[![Tensor 切片示意图](diagrams/tensor_slicing.svg)](diagrams/tensor_slicing.svg)

## 一句话

切片是从张量里取子集；TF 张量不可变，切片返回新张量，形状会随索引用法变化。写回则要用变量或 scatter 算子。

## 先建立心智模型

切片本质上是回答四个问题：

```text
从哪一维取？
取哪些下标？
取完维数变不变？
是读还是写？
```

前两个决定数据，第三个决定 shape，第四个决定用切片读取还是用 scatter 写入。绝大多数切片 bug 不是「取错值」，而是「维数变了但后面还按原来的 shape 用」。

## 整数索引 vs 切片

| 写法 | 结果 | 维度 |
|---|---|---|
| `x[0]` | 第 0 个元素 | 降一维 |
| `x[0:1]` | 第 0 个，但保留该维 | 维数不变 |
| `x[1:3]` | 下标 1、2（stop 不含） | 维数不变 |
| `x[::2]` | 步长 2 | 维数不变 |
| `x[::-1]` | 反序 | 维数不变 |
| `x[-1]` | 最后一个 | 降一维 |
| `x[..., 0]` | 最后一维的第 0 个 | 降一维 |
| `x[None]` / `x[..., None]` | 加一维 | 加一维 |
| `x[:, 0:1]` | 所有行的第 0 列，保留列维 | 维数不变 |

```text
x.shape = (32, 10)
x[0].shape      = (10,)
x[0:1].shape    = (1, 10)
x[:, 0].shape   = (32,)
x[:, 0:1].shape = (32, 1)
```

`x[0]` 和 `x[0:1]` 的 shape 不同，是模型 shape bug 的高频来源。Python 切片的 `stop` 不包含，负下标从尾部数，步长不能为 0。

## 多维切片

`x[i, j]` 可以理解为先取第 i 行、再取第 j 列；`x[1:3, 0]` 取第 1~2 行的第 0 列，结果是 `(2,)`；写成 `x[1:3, 0:1]` 则保留列维，结果是 `(2, 1)`。

`...`（省略号）用来补齐没有写出的维度，只能出现一次；`None`（`tf.newaxis`）在指定位置插入长度为 1 的维，位置不同结果不同：

```python
x = tf.zeros([32, 10, 3])
x[:, None].shape   # (32, 1, 10, 3)
x[None, :].shape   # (1, 32, 10, 3)
```

在批量数据里：

- `x[0]`：第一个样本；
- `x[:, 0]`：所有样本的第一个特征；
- `x[..., -1]`：最后一维的最后一个值；
- `x[:, None]`：在第二维插入一个长度为 1 的维。

写索引前先明确：要保留哪些维、去掉哪些维。`x[:, 0]` 和 `x[..., 0]` 在二维时一样，在高维时结果不同：三维 `x` 上，前者去掉第 1 维，后者去掉最后一维。

## Python 索引 vs TF 算子

| 场景 | 用什么 | 索引来源 |
|---|---|---|
| 简单/基本切片 | Python 索引 `x[i:j]` | Python int / None / 标量整型张量 |
| 显式动态范围 | `tf.slice` / `tf.strided_slice` | 张量 |
| 按索引取整行/列 | `tf.gather(x, indices, axis=...)` | 张量 |
| 多维坐标取元素 | `tf.gather_nd` | 张量 |
| 布尔掩码 | `tf.boolean_mask` | 布尔张量 |
| 拆分 | `tf.split` / `tf.unstack` | 静态/动态 |
| 合并 | `tf.concat` / `tf.stack` | — |

### 动态边界不是不能用

TF 2.15 的 `Tensor.__getitem__` 接受 **标量** `int32`/`int64` 张量作为切片边界，也接受 `None` 和 `...`：

```python
x[i:j]        # i、j 可以是 Python int、None，或标量整型张量
x[0]          # 静态整数，降一维
x[tf.constant(0)]   # 标量张量索引，也降一维
```

标量张量边界会 lower 成 `tf.strided_slice`。问题不在语法，而在 shape：边界是运行时值，输出 shape 的对应维通常变成 `None`，后续依赖静态维度的 Dense/Conv/Reshape 可能报错。需要固定形状时用 `tf.ensure_shape` 检查，或者改用静态边界。

真正不能直接用的是 NumPy 式的高级索引，以及用非标量张量做普通下标：

- `x[[0, 2]]` 这类高级索引，普通 `tf.Tensor` 不支持；它可能被当成多个轴上的下标，结果不对或直接报错。要取多行用 `tf.gather`；
- `x[:, mask]` 这种按轴布尔掩码，普通 `tf.Tensor` 不支持；
- `x[mask]` 整张量布尔掩码是特例，会转成 `tf.boolean_mask`，前提是 `mask` 是布尔张量或布尔 NumPy 数组，不是 Python 列表。

打开全局 `tf.experimental.numpy.experimental_enable_numpy_behavior()` 后，`tf.Tensor.__getitem__` 会切到 NumPy 风格索引，支持更多高级索引和按轴掩码。这是全局副作用，转换 TFLite 时不要依赖它。

如果索引来自运行时数据，优先用 `tf.gather` / `tf.gather_nd` / `tf.slice`：算子明确、shape 规则清楚，也更容易转换和调试。

## 取子集的具体算子

### tf.slice：begin + size

`tf.slice(input, begin, size)` 里 `begin[i]` 是第 i 维的起点，`size[i]` 是这一维取多少个元素，不是终点。`size[i] = -1` 表示取到该维末尾。输出 rank 与输入相同。

```python
x = tf.constant([[0, 1, 2, 3],
                 [4, 5, 6, 7]])

tf.slice(x, [0, 1], [1, 2])    # [[1, 2]]
tf.slice(x, [1, 0], [-1, -1])  # [[4, 5, 6, 7]]
```

要求 `0 <= begin[i] <= begin[i] + size[i] <= dim[i]`。超出范围的 `begin` 或 `size` 会报错，不会自动裁剪。

### tf.strided_slice：begin + end + strides

`tf.strided_slice(input, begin, end, strides)` 是 Python 切片语法的低层编码：`end` 不包含，`strides` 不能为 0，可以为负，负步长产生反向切片。

```python
x = tf.constant([0, 1, 2, 3, 4, 5])
tf.strided_slice(x, [1], [5], [2])   # [1, 3]
x[::-1]                              # [5, 4, 3, 2, 1, 0]
```

实际代码里通常直接写 `x[1:5:2]`、`x[::-1]`，由 `__getitem__` 生成 `strided_slice`。注意 `x[::-1]` 生成的是带 `end_mask` 的调用；反向切片里直接手写 `end=-1` 时，负值会先按维度长度解释，通常得到空结果，不要照搬 Python 的负下标。五个掩码参数是这套语法的编码细节：

| 掩码 | 作用 |
|---|---|
| `begin_mask` | 忽略 `begin[i]`，从该维起点开始 |
| `end_mask` | 忽略 `end[i]`，取到该维终点 |
| `ellipsis_mask` | 用 `...` 补齐中间维度 |
| `new_axis_mask` | 在该位置插入长度为 1 的新维 |
| `shrink_axis_mask` | 该维按下标取单个值，维数减 1 |

整数索引降维，本质上就是 `shrink_axis_mask` 在起作用。负步长在 TFLite/TFLM 上的支持有限，部署前要单独验证。

### tf.gather：沿一个轴按任意下标取

`tf.gather(params, indices, axis=0)` 在 `axis` 这一维上按 `indices` 取切片。`indices` 不必等间距，可以乱序，也可以重复。输出 shape 是：

```text
params.shape[:axis] + indices.shape + params.shape[axis+1:]
```

```python
x = tf.constant([0, 1, 2, 3, 4, 5, 6, 7])
tf.gather(x, [0, 3, 6])       # [0, 3, 6]，等价于 x[::3]
tf.gather(x, [6, 0, 3])       # [6, 0, 3]，gather 不要求有序
```

二维时 `tf.gather(x, [2, 0], axis=1)` 取的是列。`axis` 是算子属性，必须是常量；`indices` 必须是 `int32`/`int64`。重复下标会得到重复输出，反向时梯度会累加。

### tf.gather_nd：按多维坐标取

`tf.gather_nd(params, indices)` 把 `indices` 的最后一维当作坐标向量，索引 `params` 的前 `index_depth` 维：

```text
index_depth = indices.shape[-1]
output.shape = indices.shape[:-1] + params.shape[index_depth:]
```

如果 `index_depth == params.rank`，每个坐标取到一个标量，输出 shape 就是 `indices.shape[:-1]`。

```python
x = tf.constant([[0, 5],
                 [1, 6],
                 [2, 7],
                 [3, 8],
                 [4, 9]])

tf.gather_nd(x, [[2], [3], [0]])        # 取三行，shape (3, 2)
tf.gather_nd(x, [[2, 1], [3, 0]])       # 取两个元素，shape (2,)
```

最容易错的是括号深度：

- `tf.gather_nd(x, [[2], [3], [0]])`：三个坐标向量，每个长度 1，取三行；
- `tf.gather_nd(x, [[2, 1]])`：一个坐标向量，长度 2，输出 shape `(1,)`；
- `tf.gather_nd(x, [2, 1])`：同样是一个长度 2 的坐标，输出标量，不是一行。

高维坐标还可以嵌套。以官方例子中形状 `(2, 3, 3)` 的张量为例，`indices` 形状 `(2, 2, 2)` 会得到 `(2, 2, 3)` 的结果。`batch_dims` 用于让 `params` 和 `indices` 共享前导 batch 维，属于进阶用法。

### 布尔掩码、拆分与合并

`tf.boolean_mask(x, mask, axis=0)` 在 `axis` 维上按 `mask` 选切片。输出 shape 是：

```text
x.shape[:axis] + [num_true] + x.shape[axis + mask.shape.rank:]
```

```python
x = tf.constant([[1, 2], [3, 4], [5, 6]])
mask = tf.constant([True, False, True])
tf.boolean_mask(x, mask)   # shape (2, 2)，选第 0、2 行
```

如果 `mask` 和 `x` 同形，等价于把满足条件的所有元素展平成一个一维张量，rank 会下降，这是另一个高频 shape 坑。

### tf.where：条件选择与 True 坐标

`tf.where` 有两种常用形式：

- `tf.where(cond)`：只给条件，返回所有为 `True` 的元素的坐标，shape 为 `(True 的个数, rank)`。例如 `mask = x >= 6` 时返回二维坐标，可以再交给 `tf.gather_nd` 取值；
- `tf.where(cond, x, y)`：逐元素选择，`cond` 为 `True` 的位置取 `x`，否则取 `y`；条件、`x`、`y` 满足广播规则。

```python
x = tf.constant([[0, 1, 2, 3],
                 [4, 5, 6, 7],
                 [8, 9, 10, 11]])
mask = x >= 6
tf.where(mask)                  # 6 个 [row, col] 坐标
tf.where(mask, x, 0)            # 保留 >=6 的值，其余置 0
tf.where(tf.constant([True, False, True]),
         tf.constant([1, 2, 3]),
         tf.constant([10, 20, 30]))   # [1, 20, 3]
```

`tf.where` 返回新张量，不是原地修改；更新 `tf.Variable` 时要用 `assign`。转换到 TFLite 时通常会变成 `WHERE` / `SELECT_V2` 等算子，部署前要确认目标解释器和 TFLM 是否支持。

`tf.split(x, num_or_size_splits, axis)` 沿某一维拆成 list：传整数表示等分，必须整除；传 list 表示每份的长度。`tf.unstack(x, axis)` 沿某一维拆成单个切片并**去掉该维**，要求该维长度静态可知。

`tf.concat` 沿已有轴拼接，要求 rank 相同、非拼接维长度一致；`tf.stack` 新建一个轴，要求所有输入 shape 完全相同。两者经常和 `split`/`unstack` 配对使用。

启用 `tf.experimental.numpy` 后，还可以用 `tnp.take` / `tnp.take_along_axis` 做更接近 NumPy 的按轴取数（`take_along_axis` 按同一轴上的位置对齐）。它们最终仍要 lower 成 TF 算子，部署前同样要过转换器验证。

## 向张量写入数据

### tf.scatter_nd：从零构造

`tf.scatter_nd(indices, updates, shape)` 是 `tf.gather_nd` 的逆操作：按坐标把 `updates` 写进一个**零初始化**的、形状为 `shape` 的张量。`indices` 最后一维是坐标深度，`updates` 的形状是：

```text
indices.shape[:-1] + shape[index_depth:]
```

```python
tf.scatter_nd([[1], [3]], [10, 30], [5])
# [0, 10, 0, 30, 0]
```

重复索引的 `updates` 会累加（求和），浮点下累加顺序不确定，可能有末位差异；需要完全确定性时打开 `tf.config.experimental.enable_op_determinism()`。

坐标深度小于 `shape` 的 rank 时，一次写入的是一整块切片，而不是单个元素；`updates` 的形状按上面的规则自动匹配。

`scatter_nd` 和稀疏张量的构造很像：

```python
st = tf.SparseTensor(indices=[[0, 2], [2, 1]],
                     values=[2, 11],
                     dense_shape=[4, 5])
dense = tf.sparse.to_dense(st)
```

`gather_nd` + `scatter_nd` 可以模拟一部分稀疏张量操作。但 `scatter_nd` 总会生成稠密结果，真正的大稀疏数据应该直接用 `SparseTensor`，不要用 `scatter_nd` 撑出巨大的零张量。

### tensor_scatter_nd_*：在已有张量上更新

`tf.scatter_nd` 从零开始；如果要在已有值上修改，用 `tf.tensor_scatter_nd_*` 系列。它们的 shape 规则相同：

```text
index_depth = indices.shape[-1]
updates.shape = indices.shape[:-1] + tensor.shape[index_depth:]
```

| 算子 | 语义 | 重复索引 |
|---|---|---|
| `tf.tensor_scatter_nd_update` | 用 `updates` 覆盖原值 | 应用顺序未定义，不要依赖 |
| `tf.tensor_scatter_nd_add` | 原值加上 `updates` | 累加 |
| `tf.tensor_scatter_nd_sub` | 原值减去 `updates` | 累加（按减法） |
| `tf.tensor_scatter_nd_min` | 逐元素取较小值 | 结果确定 |
| `tf.tensor_scatter_nd_max` | 逐元素取较大值 | 结果确定 |

```python
t = tf.constant([[2, 7, 0],
                 [9, 0, 1],
                 [0, 3, 8]])

tf.tensor_scatter_nd_add(t, [[0, 2], [1, 1], [2, 0]], [6, 5, 4])
# [[2, 7, 6],
#  [9, 5, 1],
#  [4, 3, 8]]
```

`tensor_scatter_nd_update` 的重复索引在 CPU/GPU 上语义不完全一致，GPU 上明确是非确定性的；需要确定结果时先去重，或改用 `add`/`min`/`max` 这类与顺序无关的算子。

### 变量切片赋值

张量不可变，不能 `x[0] = 5`。变量可以：

```python
v[0:2].assign(...)
v[0].assign(5.0)
v[0:2].assign_add(...)   # 也有 assign_sub
```

对普通张量做「更新」，要用：

- `tf.tensor_scatter_nd_update` / `_add` / `_sub`；
- 或者用 `tf.where` 生成新张量。

`tf.scatter_nd` 只适合从零构造，它不会保留原值。

对变量则可以直接切片 `.assign`，它更新的是底层资源；读出来的切片仍然是新张量。`assign` 返回变量本身，在 `tf.function` 里要注意读写在控制流中的先后顺序。

## 梯度

切片、gather、strided_slice 通常都有梯度：

- 切片/strided_slice 的反向是把梯度填回原位置，未选中的位置补零；
- gather/gather_nd 的反向是 scatter-add，把梯度散回原位置；
- 重复索引会累加梯度，所以 `tf.gather` 取重复行时，原位置的梯度是多次贡献之和；
- `boolean_mask` 的反向按掩码散回；
- `tf.scatter_nd` 对 `updates` 的梯度是 `gather_nd`；
- `tensor_scatter_nd_update` 对原张量的梯度在被覆盖位置为零，对 `updates` 的梯度是取回对应位置；重复索引仍然不确定；
- 整型索引不可导，但索引本身不参与求导；
- 用 `tf.stop_gradient` 可以截断某一路。

如果梯度是 `None`，先检查索引/操作是否可微、dtype 是否为整型、是否被 `stop_gradient` 截断，以及参数是否被 tape 监视。

## 性能

- 连续切片（相邻元素）通常比 gather 快：前者是规则的内存块，后者是不规则访问；
- gather 在 GPU 上尤其容易变成带宽瓶颈；
- 切片返回新张量，通常会复制选中的数据，不要按 NumPy 的视图语义估算内存；
- 大量小切片比一次大切片慢；能合并就合并；
- 在训练循环里对张量做 Python 循环切片，通常会产生很多小算子；
- `boolean_mask` 需要先算掩码再压缩，通常比静态切片贵；
- `scatter_nd` 生成稠密张量，shape 很大时内存开销明显。

## 常见坑

- 整数索引降维，导致后续 Dense/Conv 的输入 rank 不对。
- `x[:, 0]` 和 `x[..., 0]` 混用，高维时结果不同。
- 以为切片边界必须是静态整数；标量整型张量边界可以用，但输出 shape 会变成 `None`。
- 用非标量张量做 Python 索引；应该用 `tf.gather` / `tf.gather_nd`。
- 以为 `x[:, mask]` 在普通 `tf.Tensor` 上能用；未打开 NumPy 行为时不行。
- 以为张量切片能原地赋值；需要变量或 scatter。
- `tf.slice` 的 `size` 写成终点；它表示长度，`-1` 才表示取到末尾。
- `tf.strided_slice` 的 `end` 当成包含；它是排他的。
- `tf.gather` 的 `axis` 写错，取到了错误的维度。
- `tf.gather_nd` 的括号深度不对，想要取行却只取到一个元素或长度为 1 的结果。
- 用 `tf.scatter_nd` 去更新已有张量，结果原值全丢；它从零开始。
- 重复索引 scatter 时梯度累加，数值和预期不同；`tensor_scatter_nd_update` 的重复索引顺序不确定。
- `tf.split` 的等分份数不能整除该维长度。
- `tf.boolean_mask` 在同形掩码下会把结果展平，rank 下降。
- 在 `tf.function` 里用动态切片导致 shape 变成 `None`，后续层报错。
- 负步长或按轴布尔掩码在 TFLite/TFLM 上支持有限，可能在转换或推理时才暴露。

## 掌握标准

1. 整数索引和切片的维度差异；`x[0]` vs `x[0:1]`。
2. 多维切片和 batch 维的取法：`x[0]`、`x[:, 0]`、`x[..., -1]`、`x[:, None]`。
3. 静态索引和动态索引的分界：标量张量边界可用但 shape 变 `None`；非标量索引用 `tf.gather` / `tf.gather_nd`；整张量布尔掩码是特例。
4. `tf.slice` 的 `begin`/`size` 与 `tf.strided_slice` 的 `begin`/`end`/`strides` 的语义差异。
5. `tf.gather` 和 `tf.gather_nd` 的 shape 规则，尤其是 `gather_nd` 的坐标深度。
6. `tf.scatter_nd` 从零构造、`tensor_scatter_nd_*` 更新已有张量，以及重复索引的不同语义。
7. 张量不能切片赋值，变量可以 `.assign`。
8. 切片/gather 的梯度如何散回原位置。

### 应该理解

- 为什么动态切片会让 shape 变成 `None`，以及为什么部署偏好静态 shape。
- 为什么 `tf.strided_slice` 的掩码参数能编码 Python 切片。
- 为什么 gather 比连续切片慢。
- 为什么 `boolean_mask` 会降 rank，输出 shape 怎么算。
- 重复索引对梯度、`scatter_nd` 和 `tensor_scatter_nd_update` 的不同影响。
- `split`/`unstack`/`concat`/`stack` 的轴语义。
- TFLite/TFLM 对切片算子的支持限制。

### 知道即可

- `tf.strided_slice` 五个掩码参数的位编码；
- `tf.gather_nd` 的 `batch_dims` 和坐标格式；
- 较新 TF 版本里 `tf.scatter_nd` 的 `bad_indices_policy`（2.15.1 没有这个参数）；
- `tf.scatter_nd` 与 `SparseTensor` 的对应关系；
- 底层 slice/scatter kernel 的实现。

## 和 ESP32 / TFLite 的关系

- 简单切片、`SLICE` / `STRIDED_SLICE` / `GATHER` / `GATHER_ND` 在 TFLite 里有对应算子；`split` / `unstack` / `concat` / `stack` 通常 lower 成 `SPLIT` / `SPLIT_V` / `UNPACK` / `CONCATENATION` / `PACK`；
- `tf.boolean_mask`、复杂高级索引、负步长往往需要 `Where` + `Gather` 组合，或者转换器直接不支持；部署前用转换器验证；
- TFLM 的 kernel 覆盖比 TFLite 更窄，且取决于你注册的 `MicroMutableOpResolver`；先查目标版本的 `tensorflow/lite/micro/kernels`，没注册就会报 `Didn't find op`；
- 输入 shape 要固定，避免在板端做依赖运行时 shape 的花式切片；
- `GATHER` 的 `axis` 是算子属性，必须是常量；`indices` 用 `int32`，不要用浮点；
- 动态索引如果必须保留，优先 `GATHER` 且 indices 用 `int32`，并在转换后用 TFLite 解释器核对输出；
- 把切片当作数据搬运来理解：板端只有固定 shape 的 buffer，切片会改变布局或产生新 buffer；
- 模型设计阶段尽量用静态切片，避免运行时才确定的索引；
- `tf.where` 之类条件选择通常 lower 成 `WHERE` / `SELECT_V2` 等算子，确认目标解释器是否注册；
- `scatter_nd` / `tensor_scatter_nd_*` 生成稠密结果，在 MCU 上既占 arena 又未必有 kernel，尽量放在 PC 侧；
- 量化模型里 slice / gather 一般会保留量化参数，但具体算子组合仍要在目标解释器和板子上各跑一遍；
- 训练时的 scatter、布尔掩码、负步长不要直接带进部署模型；它们在 MCU 上要么没有 kernel，要么 arena 开销不可接受；
- 输入、标签、预处理切片尽量在 PC 上完成，`.tflite` 里只保留推理必需的部分；
- 量化模型不参与求导，梯度知识主要用于训练侧和调试。

## 记住

整数索引降维，切片保留维度。
张量切片得到新张量，变量切片才能 assign。
静态切片优先；动态边界可用，但 shape 会变成 `None`。
非标量索引用 gather，整张量布尔掩码用 `boolean_mask`。
`gather_nd` 的最后一维是坐标，括号深度决定取行还是取标量。
`scatter_nd` 从零开始，`tensor_scatter_nd_*` 改已有值。
shape 不对时，先打印切片的输入和输出 shape。

官方页面：<https://www.tensorflow.org/guide/tensor_slicing?hl=zh-cn>
