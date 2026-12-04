# 稀疏张量（Sparse tensors）

[← 返回目录](README.md)

[![稀疏张量示意图](diagrams/sparse_tensor.svg)](diagrams/sparse_tensor.svg)

## 一句话

稀疏张量只存非零元素的位置和值，适合「形状很大、非零很少」的数据；它是存储格式，不是所有算子都支持的万能加速器。

## 先建立心智模型

矩形张量里大部分是 0 时，稠密存储把空间浪费在 0 上：

```text
稠密：存所有位置（包括 0）
稀疏：只存非零位置 + 值
```

稀疏张量换的是**存储和部分计算**，代价是**算子支持、转换开销和实现复杂度**。

典型来源是 TF-IDF 这类词袋特征、大量暗像素的图像预处理，以及 embedding 表这种「维度极大、每行只有少数非零」的数据。COO 编码就是为超稀疏矩阵设计的。

这里说的「非零」是「没有被显式编码的位置」：COO 允许你显式存一个 0，但一般说 nonzero 时指的是 values 里的条目，不是数值上不等于 0。这个区别在调试 `reduce_max` 这类算子时很关键。

## 稠密 vs 稀疏

| 维度 | 稠密张量 | 稀疏张量 |
|---|---|---|
| 存储 | 所有元素 | 只存非零 |
| 编码 | 连续内存 | COO：indices + values + dense_shape |
| 语义 | 原始数据 | 同一数据的紧凑表示，op 结果应与 dense 一致 |
| 内存 | 固定 shape 全量 | 与非零个数成正比 |
| 算子支持 | 几乎全部 | 有限 |
| 计算 | 对 0 也计算 | 只算非零（支持的算子） |
| GPU 支持 | 好 | 有限 |
| 转换 | 无 | to_dense / from_dense 有成本 |
| 适合 | 稠密数据、通用计算 | 极稀疏特征、稀疏矩阵乘 |

## COO 结构

`tf.sparse.SparseTensor(indices, values, dense_shape)`：

- `indices`：形状 `[N, rank]`，每个非零元素的坐标；
- `values`：形状 `[N]`，对应的值；
- `dense_shape`：形状 `[rank]`，原始稠密张量的形状。

例如 3×3 矩阵只有 (0,1)=5 和 (2,0)=7：

```text
indices    = [[0, 1], [2, 0]]
values     = [5, 7]
dense_shape= [3, 3]
```

其余位置默认是 0。

注意：

- 构造 `SparseTensor` 时索引不要求有序；但不少算子假设行优先（row-major）顺序，可能报错或结果不稳定。用 `tf.sparse.reorder` 复制一份并排好序。
- `reorder` 只排序，不合并重复索引。重复索引在不同算子里的行为不一致，最好在源头避免；需要时先合并。
- `dense_shape` 是张量的形状，不是非零元素个数；写错会在 `to_dense` 或 batch 时暴露。
- `indices` 的 dtype 是 `int64`，`values` 可以是任意 dtype，但同一个张量内必须一致。
- 直接 `print(st)` 会分别打印 indices、values、dense_shape 三个分量；调试时最好写个小函数把值和坐标对齐打印。

## 构造和转换

- `tf.sparse.from_dense(x)`：稠密转稀疏，只保留非零。
- `tf.sparse.to_dense(s)`：稀疏转稠密，缺失位置补 0。
- `tf.sparse.to_indicator(s, vocab_size)`：转 one-hot 指示张量。
- `tf.sparse.map_values(fn, s)`：只对非零值做变换，保持结构。
- `tf.sparse.reorder(s)`：按行优先排序，不合并重复索引。
- `tf.sparse.reset_shape(s, new_shape)`：保留坐标，改 `dense_shape`。
- `tf.io.serialize_sparse(s)` / `tf.io.serialize_many_sparse(s)` / `tf.io.deserialize_many_sparse(...)`：把 indices、values、dense_shape 分别序列化，产出长度为 3 的字符串向量（batch 时是 `[N, 3]`），适合写 TFRecord；批量读写用后两个。

来回转换有成本：`from_dense` 要扫描并压缩，`to_dense` 要分配并填 0。如果数据不够稀疏，转换开销可能超过收益。

## 缺失值和显式零

大多数稀疏算子把「缺失」和「显式存的 0」当成一样，这是设计目标：`SparseTensor` 应该表现得和对应的 dense 张量一致。所以 `tf.sparse.add`、`tf.sparse.to_dense` 等不会保留「这个 0 是缺失还是真的 0」的信息。

如果想用「显式 0 = 已知的 0，缺失 = 未知」来编码缺失数据，要非常小心：绝大多数算子会抹掉这个区别。更稳的做法是另配一个 mask 张量，标出哪些位置是已知的。

官方给了一个反例：`tf.sparse.reduce_max` 不把缺失值当成 0。

```text
tf.sparse.reduce_max(tf.sparse.from_dense([-5, 0, -3]))  # -3
tf.math.reduce_max([-5, 0, -3])                          # 0
```

原因是 `from_dense` 只存了 -5 和 -3，缺失的那个 0 没有进 values，`reduce_max` 只在 values 里取最大。dense 版本则把 0 算进去。归约类算子要逐个确认语义，别默认「稀疏结果等于 dense 结果」。

## 能做什么

TF 提供了 `tf.sparse` 命名空间下的一部分算子：

- 加法：`tf.sparse.add`（形状必须相同）；普通 `tf.math.add` 不接受 SparseTensor。
- 拼接/切片：`tf.sparse.concat(axis=..., sp_inputs=[...])`、`tf.sparse.slice(s, start, size)`。`size` 允许某一维为 0，得到空切片。
- 归约：`tf.sparse.reduce_sum`、`tf.sparse.reduce_max`；后者对缺失值的处理见上一节。
- 矩阵乘：`tf.sparse.sparse_dense_matmul(sparse, dense)`，稀疏左矩阵 `[M, K]` 乘稠密右矩阵 `[K, N]`。核心 TF 没有通用的 sparse × sparse matmul，需要时先转 dense 或换用专门的库。
- 形状操作：`tf.sparse.reshape`、`tf.sparse.transpose`、`tf.sparse.expand_dims`、`tf.sparse.reset_shape`。
- 逐值变换：`tf.sparse.map_values(fn, s)`，只改 values，隐式 0 保持为 0。2.4 起可用；更老的版本用 `tf.sparse.SparseTensor(s.indices, fn(s.values), s.dense_shape)` 手写。
- 一元数学：`tf.math.abs`、`negative`、`sign`、`square`、`sqrt`、`erf`、`tanh` 等对 SparseTensor 有重载。
- 转换：`from_dense`、`to_dense`、`to_indicator`、`reorder`。

很多普通 TF 算子不支持稀疏输入，会要求先 `to_dense()`。一旦转稠密，内存优势就没了；所以稀疏路径要整条链路都支持才有意义。`map_values` 也要注意：它只处理已存的值，给稀疏张量「加 5」不会让缺失位置变成 5。

## 和其他 TensorFlow API 的配合

官方列出的透明支持包括 `tf.keras`、`tf.data`、`tf.Example`、`tf.function`、`tf.while_loop`、`tf.cond`、`tf.identity`、`tf.cast`、`tf.print`、`tf.saved_model`，以及 `tf.io.serialize_sparse` / `deserialize_many_sparse` 这一组序列化函数。

### Keras

- 用 `tf.keras.Input(shape=(n,), sparse=True)` 或 `InputLayer(sparse=True)` 声明稀疏输入；
- Keras 只支持一部分层直接吃 SparseTensor；层与层之间可以传递稀疏张量，模型也可以返回稀疏张量；
- `Dense` 接受稀疏输入，但输出是稠密张量。也就是说，稀疏性在第一个 Dense 之后就丢了；
- 模型能训练不代表能导出 TFLite；稀疏输入在转换阶段通常不被支持。

### tf.data

- `Dataset.from_tensor_slices(sparse)` 保留稀疏性，每个元素是一个 SparseTensor；
- `Dataset.batch(n)` / `Dataset.unbatch()` 对稀疏张量有效，batch 后 `dense_shape` 多一维；
- 元素形状不一致时，用 `tf.data.experimental.dense_to_sparse_batch` 把变形的稠密元素批成稀疏张量；
- `Dataset.map(lambda x: x * 2)` 会作用在 values 上，隐式 0 仍是 0。

### tf.Example / TFRecord

- `tf.io.VarLenFeature` 读变长特征，产出 SparseTensor；官方现在更推荐 `tf.io.RaggedFeature`，因为变长列表用 ragged 更自然；
- `tf.io.SparseFeature` 用三个 key 分别存 indices、values、dense_shape，适合真正的稀疏特征；
- 序列化时 `tf.io.serialize_sparse` 把三个分量分别编码成长度为 3 的字符串向量，`tf.io.serialize_many_sparse` 对 batch 产出 `[N, 3]`。

### tf.function

`tf.function` 装饰的函数可以直接接收和返回 SparseTensor，concrete function 也一样。`tf.while_loop`、`tf.cond` 里的稀疏张量按普通结构处理；保存到 SavedModel 时，signature 里的 SparseTensor 会按组件编码。

## 什么时候值得用

值得：

- 非零比例极低（比如 1% 以下），也就是官方说的 hyper-sparse；
- 后续算子明确支持稀疏；
- 内存是瓶颈，或者数据传输量需要压缩；
- CPU 上的稀疏矩阵乘、稀疏特征输入；
- embedding 这类「行极多、每行只有少数非零」的编码。

不值得：

- 非零比例较高（比如 20% 以上）；
- 链路中间要频繁转稠密；
- GPU 上稀疏 kernel 支持不好；
- 对延迟敏感、转换开销大的场景。

1% / 20% 只是经验值，真正的交叉点取决于 dtype、rank、每个非零的索引开销和算子实现，必须实测。先测量密度、算子支持、转换次数，再决定。

## 梯度

稀疏张量的梯度支持是部分的：

- 对稀疏 `values` 求导、经过某些稀疏算子的反向传播可能支持；
- 很多操作在梯度路径上会转稠密；
- 训练路径上使用前先确认当前 TF 版本支持；
- 不确定就转稠密训练，部署前再优化。

注意区分 `tf.IndexedSlices`：它是 Embedding 等操作的稀疏梯度表示，和 `SparseTensor` 不是同一个东西，但都涉及「只存非零部分」的思想。

## 典型用法

- 文本分类：词袋/TF-IDF 作为稀疏输入，TF-IDF 编码本身就常以稀疏形式产生；
- 推荐：用户-物品交互矩阵；
- one-hot 标签：`tf.sparse.to_indicator`；
- 大规模稀疏特征：Embedding 的稀疏输入 / 稀疏梯度；
- 图像预处理：大量暗像素的图像可以先按稀疏存；
- 科学计算：稀疏矩阵。

在小模型/MCU 场景，稀疏通常不是第一优先级；模型大小和算子支持更关键。

## 和 ragged 的区别

| 维度 | sparse | ragged |
|---|---|---|
| 定位 | 同一个 `tf.Tensor` 的紧凑编码 | `tf.Tensor` 的扩展，能表示新数据类 |
| 关注点 | 矩形内大部分为 0 | 每行长度不同 |
| 表示 | indices + values + dense_shape | values + row_partition |
| 和 dense 的运算语义 | 设计上要求一致（个别归约有例外） | 可以不同 |
| 拼接 axis=1 | 按 dense 语义在固定宽度里补洞 | 每行直接接上，长度相加 |
| 行均值 | 除以整体宽度 | 除以实际行宽 |
| 典型数据 | 词袋、one-hot、推荐矩阵 | 文本、事件序列、层次结构 |
| 部署支持 | 很有限 | 很有限 |

关键在语义：sparse 是「同一批数据的紧凑编码」，所以 `sparse op` 应该等于 `to_dense` 后再做同一个 op；ragged 是「dense 表示不了的数据」，op 的定义可以不同。把 ragged 转成 sparse 只是换存储，洞被默认值填上后语义已经变了。

一个是「多零」，一个是「变长」，不要互换。

## 和 ESP32 / TFLite 的关系

TFLite 对稀疏张量的支持很有限，TFLM 基本没有。部署路径应该是：

- PC 端预处理可以用稀疏格式省内存；
- 训练/导出前转成稠密固定 shape；
- 即使 Keras 模型接受 `sparse=True` 输入，第一个 Dense 之后也是稠密，转换仍按稠密图走；
- 量化时按普通稠密权重处理；
- 板端只有稠密张量和固定 shape。

如果把稀疏结构带到部署，通常会遇到算子不支持或转换失败。

## 常见坑

- 索引顺序不对，算子结果不稳定；先 `reorder`。
- 重复索引导致重复计算或不确定行为；`reorder` 不会合并它们。
- `dense_shape` 写错，转换后 shape 不对。
- 以为所有 TF 算子都支持 sparse；实际会要求 `to_dense`，普通 `tf.math.add` 也不接受稀疏输入。
- 以为 `tf.sparse.reduce_max` 会把缺失值当 0；实际只看已存的 values，`[-5, 0, -3]` 会得到 -3。
- 以为 `map_values(fn, s)` 会处理隐式 0；它只改已存的值。
- 用显式 0 编码「缺失」；大多数算子会把显式 0 和缺失当成同一回事。
- 数据不够稀疏，稀疏路径反而更慢。
- GPU 上稀疏支持有限，CPU/GPU 行为不一致。
- 把 `tf.IndexedSlices` 和 `SparseTensor` 混用。
- 以为 `Input(sparse=True)` 会让整个模型保持稀疏；第一个 Dense 之后就变稠密了。
- 训练能跑，导出 TFLite 失败。

## 掌握标准

1. 稠密 vs 稀疏的存储/计算差异；稀疏是编码，不是数据类型或通用加速器。
2. COO 结构：indices / values / dense_shape，`dense_shape` 不是非零个数。
3. 「非零」= 显式编码；显式零、缺失值的区别，以及 `reduce_max` 的反例。
4. 为什么索引要排序、重复索引要小心，`reorder` 只排序不合并。
5. 什么时候稀疏才有收益，什么时候该转稠密。
6. 为什么 TFLite 部署前要转稠密固定 shape；Keras 的稀疏性在 Dense 之后丢失。

### 应该理解

- 稀疏路径的转换成本。
- 为什么算子支持是稀疏方案的关键限制；`tf.sparse` 只是 TF 算子的一小部分。
- Keras、`tf.data`、`tf.Example`、`tf.function` 里怎么接入稀疏张量。
- 梯度支持的局限。
- `IndexedSlices` 和 `SparseTensor` 的区别。

### 知道即可

- 稀疏矩阵乘的 kernel 实现；
- GPU 稀疏库支持；
- 稀疏格式（COO/CSR）的区别；
- 稀疏张量的序列化格式（三个分量分开编码）；
- 底层索引排序算法。

## 和 ESP32 路线的关系

TFLite 对稀疏张量的支持很有限，TFLM 基本没有。PC 端预处理可以用稀疏格式省内存，训练/导出前转成稠密固定 shape，量化时按普通稠密权重处理。

## 版本说明

- 本文按 TensorFlow 2.15.1 / Keras 2.15 写。
- `tf.sparse.map_values` 需要 TF 2.4+，2.15 可用；更老版本用 `SparseTensor(s.indices, fn(s.values), s.dense_shape)`。
- Keras 的 `sparse=True` 输入在 2.15 可用，但 TFLite 转换仍不支持稀疏输入，部署前要 `to_dense`。
- `tf.sparse.reduce_max` 对缺失值的处理是当前实现的行为；不同版本、不同归约算子的语义可能变化，升级后要复测。

## 记住

稀疏张量是存储格式，不是万能的加速器。
只有在「非常稀疏 + 算子支持」时才有收益。
部署前回到稠密。
先测密度和转换成本，再决定用不用。

官方页面：<https://www.tensorflow.org/guide/sparse_tensor?hl=zh-cn>
