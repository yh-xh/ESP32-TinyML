# 不规则张量（Ragged tensors）

[← 返回目录](README.md)

[![不规则张量示意图](diagrams/ragged_tensor.svg)](diagrams/ragged_tensor.svg)

## 一句话

普通张量要求每一行长度相同；不规则张量允许每一行长度不同，用来表示变长序列，不浪费 padding。

## 先建立心智模型

变长数据有两种处理方式：

```text
padding：补到最长，用 mask 标记填充
ragged ：每行只存真实长度，不补
```

padding 是「用空间换简单」，ragged 是「用结构换空间」。选择取决于长度分布、算子支持、部署目标。

官方把适合 ragged 的数据归成四类：

- 变长特征集合，比如一部电影的演员列表；
- 一批变长序列，比如句子、视频片段；
- 层次化输入，比如文档 → 章节 → 段落 → 句子 → 词；
- 结构化输入里的变长字段，比如 protobuf 中的重复字段。

这些数据的共同点是「嵌套深度固定，但每层长度不固定」，正好对应 ragged 的 rank 和 ragged dimension。

## padding vs ragged

| 维度 | padding | ragged |
|---|---|---|
| 形状 | 固定矩形 | 每行长度不同 |
| 形状记号 | `[n, T]` | `[n, None]`，官方也写 `[n, (T)]` |
| 语义 | 同一个 Tensor，用 mask 区分填充 | Tensor 的扩展，能表示 dense 表示不了的数据 |
| 内存 | 补零浪费 | 只存真实值 |
| 计算 | 对填充也计算（除非 mask） | 只算真实值 |
| 算子支持 | 几乎全部 | 有限 |
| Keras/部署 | 兼容性好 | 支持有限 |
| 实现复杂度 | 低 | 高 |
| 适合 | 长度差异小、要部署 | 长度差异大、PC 训练 |

## 内部表示

`tf.RaggedTensor` 由两部分组成：

- `values`：把各行按顺序拼开展平；如果内层还有固定维度，它可以是多维张量；
- `row_partition`：记录「展平后的值怎么切成行」。

例如三行：

```text
行 1: [1, 2]
行 2: [3]
行 3: [4, 5, 6]

values     = [1, 2, 3, 4, 5, 6]
row_splits = [0, 2, 3, 6]
row_lengths= [2, 1, 3]
```

`row_partition` 有四种等价编码，TF 会按操作类型自动选择：

| 编码 | 含义 | 特点 |
|---|---|---|
| `row_splits` | 每行在 values 里的起止位置，长度 nrows+1 | 常数时间索引/切片 |
| `row_lengths` | 每行长度 | 拼接时长度不变，拼接更高效 |
| `value_rowids` | 每个 value 属于哪一行 | 空行很多时更省空间，和 `segment_sum` 的格式一致 |
| `uniform_row_length` | 所有行同一个长度 | 表示某一维是均匀的，所有行等长 |

`value_rowids` / `uniform_row_length` 还可以配一个 `nrows`，用来表示末尾的空行。读取时不要假设内部一定用 `row_splits`，用 `.row_splits()`、`.row_lengths()`、`.value_rowids()` 这些方法拿需要的视图。

### 维度和形状记号

- **ragged dimension**：切片长度可以不同，比如二维 ragged 的列维；
- **uniform dimension**：所有切片长度相同；
- 最外层永远是 uniform（只有一个切片，谈不上长度不同）；
- 其余维度可以是 ragged 或 uniform。

官方用括号标记 ragged 维，比如 `[num_sentences, (num_words), embedding_size]`。`rank` 是总维数（ragged + uniform 都算），不等于 ragged 维的个数。

写通用函数时还会遇到「potentially ragged tensor」：这个值可能是普通 `tf.Tensor`，也可能是 `RaggedTensor`。函数里要么先判断类型，要么用同时支持两者的算子。

`shape` 里 ragged 维显示为 `None`，上面的例子是 `(3, None)`；如果内层还有固定宽度，形状是 `(3, None, 2)`。`bounding_shape` 给出能包住所有行的最小矩形；`.to_tensor()` 默认补到 bounding shape。

### 多级 ragged、ragged_rank 和 flat_values

- `ragged_rank`：values 被分区的次数，也就是嵌套的层数；
- `flat_values`：最内层展平后的 values；
- `nested_row_splits`：每一级的 row_splits 列表。

内部表示是嵌套的 `RaggedTensor`：外层 RaggedTensor 的 `values` 是下一层 RaggedTensor，每嵌套一层就多一个 ragged 维。

例如文档 → 段落 → 句子 → 词，四级结构 ragged_rank=3，shape 是 `[2, None, None, None]`，flat_values 是全部词的一维张量。ragged 的 rank 可以大于 2，但层数越多，支持的算子越少，调试也越难。

内层均匀的例子：`shape=(3, None, 2)` 表示 3 个变长行，每行若干个二维向量；此时 flat_values 是 `(N, 2)`，ragged_rank=1。还有一种「外层固定、内层 ragged」的均匀非内层维度，用 `uniform_row_length` 表示，比如 `(2, 2, None)`。

## 构造和转换

从 Python 嵌套列表：

- `tf.ragged.constant([[1, 2], [3], [4, 5, 6]])`：最常用；元素必须同 dtype、同嵌套深度。
- `tf.ragged.constant(..., ragged_rank=1)`：显式指定有几层变长。
- 混合 dtype（字符串 + 数字）或者不同嵌套深度会直接抛 `ValueError`，不会自动补齐或转成 object。

从「展平 values + 行划分」构造（工厂方法）：

- `tf.RaggedTensor.from_row_splits(values, row_splits)`：已知每行起止；
- `tf.RaggedTensor.from_row_lengths(values, row_lengths)`：已知每行长度；
- `tf.RaggedTensor.from_value_rowids(values, value_rowids, nrows=...)`：已知每个值属于哪行；
- `tf.RaggedTensor.from_uniform_row_length(values, uniform_row_length)`：每行等长，但 values 本身可能是 ragged；
- `tf.RaggedTensor.from_nested_row_splits(flat_values, nested_row_splits)`：一次构造多级 ragged。

这些工厂方法默认会断言行划分和 values 数量一致；确定输入合法时可以传 `validate=False` 跳过检查，代价是错误会推迟到更难定位的地方。

和普通张量互转：

- `tf.RaggedTensor.from_tensor(x, lengths=...)`：按长度切；也可以用 `padding=-1` 指定哪个值代表填充；
- `.to_tensor()`：补成普通张量，默认补 0；可以指定 `default_value`，也可以指定 `shape=[None, T]` 限制最大宽度；
- `.to_sparse()` / `tf.RaggedTensor.from_sparse(st)`：和稀疏张量互转，转换会用默认值填洞，语义会变。

查看内容：

- `.to_list()`：嵌套 Python list；
- `.numpy()`：返回 object 数组，每个元素是一个 NumPy 数组，不是规整的二维数组；
- `.values` / `.row_splits()` / `.row_lengths()` / `.value_rowids()`：拆开看内部表示。

padding 的 0 和真实值 0 可能混淆，所以转 dense 后通常还要配 mask：

```text
mask = tf.sequence_mask(row_lengths, maxlen)
```

## 能做什么

官方说有一百多个 TF 算子支持 ragged，覆盖：

- 数学运算：`tf.add`、`tf.reduce_mean`、`tf.reduce_sum`；
- 数组操作：`tf.concat`、`tf.tile`；
- 字符串操作：`tf.strings.substr`、`tf.strings.split`；
- 控制流：`tf.while_loop`、`tf.map_fn`；
- ragged 专用：`tf.ragged.map_flat_values`、`tf.ragged.range`、`tf.ragged.stack`、`tf.ragged.boolean_mask`。

`tf.ragged.map_flat_values(fn, rt)` 只对展平后的 values 做逐元素变换，行结构不变；这是给 ragged 加自定义逐值逻辑的首选。`tf.ragged.range(row_lengths)` 可以按每行长度生成 `[0..len)` 的 ragged 张量，常用来造位置索引。

不是所有算子都支持 ragged。遇到 `Unsupported`、自动转 dense、或者结果 shape 不对，先查当前版本的支持列表，或者直接退回 padding + mask。

## 索引、运算符和广播

ragged 支持 Python 风格索引和切片，但有一条硬限制：**不能对 ragged 维做整数索引**。

```text
rt[1]        # 取一行，返回 Tensor（这一行长度固定）
rt[1, 2]     # 取一个标量
rt[:, :3]    # 每行前三个，返回 ragged
rt[:, 0]     # 不允许：ragged 维上取单个位置
```

不允许的原因是歧义：某些行有这个位置、某些行没有，应该报错、填默认值还是跳过？TF 选择拒绝猜测。切片（包括负索引切片 `rt[:, -2:]`）是允许的，因为切片对每行都有定义。

三维 ragged 同理：`rt[1]` 返回低一维的 ragged 或 Tensor，`rt[:, 1:3]` 在第二维切片；整数索引只能落在 uniform 维上，不能落在 ragged 维上。

`RaggedTensor` 重载了和普通 Tensor 相同的运算符：一元 `-`、`~`、`abs()`；二元 `+`、`-`、`*`、`/`、`//`、`%`、`**`、`&`、`|`、`^` 和比较运算符。逐元素运算要求两边形状兼容或可广播。

广播规则和 NumPy 类似，但 ragged 维的「大小」是一串行长度，不是一个数：

- 标量可以直接和所有值运算；
- 形状 `[n, 1]` 的稠密张量可以广播到 `[n, (r)]` 的每一行；
- 两个 ragged 张量做逐元素运算时，ragged 维的行长度列表必须完全一致，不能像 `1` 那样广播；
- 内层 uniform 维仍按普通规则广播，但末尾维度必须匹配。

`tf.reduce_mean(rt, axis=1)` 对空行返回 `NaN`（0/0），不是 0。做行均值前要处理空行，或者在 padding 路线里用 mask 排除。

## 一个贯穿多个 ragged 操作的例子

官方用「一句话的 unigram + bigram 平均 embedding」串起 ragged 的常用操作：

- 输入是 `[batch, (num_words)]` 的字符串 ragged；
- `tf.strings.to_hash_bucket_fast` 把每个词映射到桶号，仍是 ragged；
- `tf.nn.embedding_lookup` 接受 ragged 的桶号，输出 `[batch, (num_words), dim]`；
- `queries.nrows()` 取 batch 大小，用 `tf.fill([nrows, 1], '#')` 造每行的边界标记；
- `tf.concat([marker, queries, marker], axis=1)` 在 ragged 维上拼接，每行长度加 2；
- `tf.strings.join([padded[:, :-1], padded[:, 1:]], separator='+')` 用错位切片造 bigram，仍是 ragged；
- 最后按 axis=1 求平均，得到每个句子的定长向量。

这个例子说明 ragged 不只是「读」：它能在变长维上连续做拼接、切片、embedding 查找和归约，最后再变成 dense。代价是每一步都要有对应的 ragged kernel。

## 静态形状和动态形状

- **静态形状**：`.shape`，图构建时已知的部分。ragged 维永远是 `None`。
- **动态形状**：运行时用 `tf.shape(rt)` 取。

注意 `None` 不等于 ragged：一个 uniform 维也可能因为静态未知而显示 `None`。判断是否 ragged 要看 `ragged_rank`，不要看 shape 里的 `None`。

对普通张量，`tf.shape(x)` 返回一维整数张量；对 ragged，它返回 `tf.experimental.DynamicRaggedShape`，因为一维张量表达不了「每行长度不同」。打印出来类似：

```text
<DynamicRaggedShape lengths=[4, (1, 3, 0, 2)] num_row_partitions=1>
```

含义是 4 行，长度分别是 1、3、0、2。它可以：

- 索引 uniform 维，比如 `tf.shape(rt)[0]` 得到行数；
- 对 ragged 维索引会报 `ValueError: Index 1 is not uniform`；
- 切片只要从第 0 维开始，或者只包含 dense 维；
- 传给 `tf.reshape`、`tf.zeros`、`tf.ones`、`tf.fill`、`tf.broadcast_dynamic_shape`、`tf.broadcast_to` 等接受 shape 的算子。

`DynamicRaggedShape` 内部由 `inner_shape`（dense 部分的形状）和 `row_partitions`（一串 `RowPartition`）组成。也可以直接用 `RowPartition.from_row_lengths(...)` 或 `DynamicRaggedShape.from_lengths([...])` 构造，多用于底层代码和测试。2.15 里它在 `tf.experimental` 下，属于实验 API；官方页面按 nightly 更新，接口可能继续调整。写 `tf.function` 时不要把它当普通整数向量用。

## 和 TensorFlow API 的配合

### Keras

官方当前指南的结论很直接：`tf.keras` 没有原生的 ragged 支持，推荐先把 ragged 转成 dense，再用 Keras 的 masking：

```text
words = tf.strings.split(sentences, ' ')        # 得到 ragged
hashed = tf.strings.to_hash_bucket_fast(words, 1000)
x = hashed.to_tensor()                          # 补 0 到最大长度，作为模型输入
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(1000, 16, mask_zero=True),
    tf.keras.layers.LSTM(32),
])
# 之后用 model.fit(x, labels) 训练
```

`mask_zero=True` 让 Embedding 把 0 当作 padding 屏蔽，后面的 RNN/池化层据此跳过填充。这条路线和部署兼容，TFLite 转换也走它。

部分 Keras 层在新版本里能直接接收 RaggedTensor，但 2.15 / Keras 2.15 上不要把「直接喂 ragged」当稳定路线；官方页面本身也是按 nightly 更新的。以实际版本的报错和输出 shape 为准。

### tf.data

- `Dataset.from_tensor_slices(ragged)` 会保留 ragged 结构，每个元素是一行；
- `Dataset.batch(n)` 把连续 n 行合成一个 batch，batch 后多一个外层维，仍是 ragged；
- `Dataset.unbatch()` 拆回去；
- 如果 Dataset 元素是非 ragged 的变长张量，用 `Dataset.ragged_batch(n)` 把它们批成 ragged；官方页面里的 `tf.data.experimental.dense_to_ragged_batch` 已弃用，等价替代是 `ragged_batch`；
- `Dataset.map` 里可以构造和变换 ragged，比如 `tf.ragged.range(lengths)`。

官方页面注明 `Dataset.from_generator` 目前不支持 ragged；从生成器造数据时先产出普通张量，再在 map 里转。

### tf.Example / TFRecord

TFRecord 里的变长特征用 `tf.io.RaggedFeature` 读：

```text
feature_spec = {
    'colors': tf.io.RaggedFeature(tf.string),
    'lengths': tf.io.RaggedFeature(tf.int64),
}
features = tf.io.parse_example(serialized_batch, feature_spec)
```

它支持多维 ragged（通过 `value_key`、`partitions` 等参数配置）。旧的 `tf.io.VarLenFeature` 也能读变长特征，但产出的是 SparseTensor；官方建议优先用 `RaggedFeature`，因为变长列表用 ragged 表达更自然。

### tf.function 和 SavedModel

ragged 可以透明地穿过 `tf.function` 和 concrete function。要固定输入签名时用 `tf.RaggedTensorSpec`：

```text
@tf.function(input_signature=[
    tf.RaggedTensorSpec(shape=[None, None], dtype=tf.int32)
])
def row_max(rt):
    return tf.reduce_max(rt, axis=1)
```

`shape=[None, None]` 表示「行数未知、每行长度未知」。`RaggedTensorSpec` 还可以指定 `ragged_rank` 和 `row_splits_dtype`，把契约写得更紧。如果不写 `input_signature`，每来一种新的行长度组合都可能触发重录（retracing）。

SavedModel 的 signature 也是 concrete function。官方注明：ragged 输入要在 concrete function 里正确工作，需要 TensorFlow 2.3 及以上；更老的版本要先把 ragged 拆成 values + row_splits 再存。自定义 `tf.Module` 保存前，先用 `RaggedTensorSpec` 调一次 `get_concrete_function`，否则签名里没有 ragged 输入。

## 梯度和训练

ragged 的很多操作支持梯度，但不是全部：

- 逐元素、map_flat_values、部分归约可以反传；
- 某些形状操作、跨行操作可能没有梯度；
- 转 dense / 转 sparse 的边界可能引入额外操作；
- 空行上的 `reduce_mean` 会先产生 `NaN`，梯度也会被污染，训练前先检查 `row_lengths`。

训练时如果遇到 `None` 梯度，先检查操作是否支持 ragged，必要时转 dense + mask。

## 性能

- ragged 省掉 padding 的存储和计算，尤其是长度差异很大时；
- 但 ragged 操作通常比 dense 慢：行分割、变长调度、不规则的 kernel 支持；
- 行分区编码会影响成本：`row_splits` 便于常数时间索引，`row_lengths` 便于拼接，`value_rowids` 在空行多时更省内存；
- 动态形状操作（`DynamicRaggedShape`、reshape）可能触发额外调度或重录；
- GPU 上对 ragged 的优化有限，很多操作会退化为循环或 dense；
- 转换（to_tensor/to_sparse）本身有成本。

长度差异不大时，padding 更简单也更快；差异巨大且内存受限时，ragged 才有明显价值。

## 文本/序列里的典型用法

- 文本分类：句子长度不同，Embedding 输入可以是 ragged；
- 序列标注：每个 token 一个标签，ragged 的 values 和标签对齐；
- 层次化文本：文档 → 段落 → 句子 → 词，用多级 ragged 保留结构；
- 变长特征集合：一部电影的演员列表、一次会话的事件集合；
- 传感器事件：每次事件数量不同；
- 变长音频/振动窗口。

Keras 中常见两种路线：

1. 直接给 Embedding/RNN 喂 ragged；只有部分版本、部分层支持，官方指南并不推荐把它当稳定接口；
2. 数据管道里 padding + mask，模型用 mask 屏蔽填充。

后者兼容性更好，尤其是要转 TFLite 时。

## 和稀疏张量的区别

两者经常被放在一起比较，但定位不同：

| 维度 | ragged | sparse |
|---|---|---|
| 定位 | `tf.Tensor` 的扩展，能表示新数据类 | `tf.Tensor` 的紧凑编码，表示同一批数据 |
| 关注点 | 每行长度不同 | 矩形内大部分为 0 |
| 表示 | values + row_partition | indices + values + dense_shape |
| 和 dense 的运算语义 | 可以不同 | 设计上要求一致（个别归约有例外） |
| 拼接 axis=1 | 每行直接接上，长度相加 | 按 dense 语义在固定宽度里补洞 |
| 行均值 | 除以实际行宽 | 除以整体宽度 |
| 典型数据 | 文本、事件序列、层次结构 | 词袋、one-hot、推荐矩阵 |
| 部署支持 | 很有限 | 很有限 |

关键区别在语义：sparse 只是把同一个矩形张量压紧存储，所以「对 sparse 做 op」应该和「先 to_dense 再做 op」结果一致；ragged 表示的是 dense 张量表示不了的数据，所以同一个 op 在 ragged 和 sparse 上可以有不同定义。`tf.concat` 和 `tf.reduce_mean` 是最典型的例子。

两者可以互转，但 `to_sparse()` 会用默认值把「不存在的行/位置」填成洞，转回来语义已经变了。一个是「变长」，一个是「多零」，不要混用。

## 和 ESP32 / TFLite 的关系

TFLite 对 ragged 的支持非常有限，TFLM 基本没有。面向 MCU 部署时：

- 训练阶段可以用 ragged 做实验；
- 导出前转成固定 shape 的稠密张量（padding + mask），或者把「变长」在数据管道里切成固定窗口；
- 板端只接收固定 shape 的输入；
- 预处理（padding 长度、归一化、窗口大小）要和训练一致。

## 常见坑

- 以为 ragged 可以随便喂给所有层/算子；先查支持。
- `.to_tensor()` 补 0 后忘了 mask，模型把 padding 当真实数据。
- 用 `bounding_shape` 当真实 shape；它只是能包住所有行的矩形。
- `tf.reduce_mean(rt, axis=1)` 遇到空行得到 `NaN`，不是 0；行均值、softmax 之前先检查空行。
- 对 ragged 维做整数索引，比如 `rt[:, 0]`；只能切片，不能取单个位置。
- 两个 ragged 张量做逐元素运算，却假设行长度不同的维度也能广播；ragged 维长度必须完全一致。
- `.to_tensor()` 不设 `shape`，某一行特别长时得到一个很宽的矩形，内存瞬间上去；反过来，`shape` 给得比最长行还小会直接报错。
- 工厂方法传 `validate=False` 跳过检查，后面在无关的算子里报 shape 错误。
- `tf.function` 没写 `RaggedTensorSpec`，每种新行长度都重录一次；导出 SavedModel 时签名对不上。
- 以为 Keras 能稳定地直接吃 ragged；官方指南推荐的是 `to_tensor()` + `mask_zero=True`。
- 用 `Dataset.from_generator` 直接产出 ragged；当前官方页面注明还不支持。
- 把 `row_splits` 当成唯一内部表示；实际可能是 `row_lengths`、`value_rowids` 或 `uniform_row_length`。
- 把 ragged 直接送去 TFLite 转换。
- 长度分布极端时，ragged 的调度开销反而更大。

## 掌握标准

1. ragged 和 padding 的取舍。
2. `values` / `row_partition` 的关系，以及 `row_splits`、`row_lengths`、`value_rowids` 三种视图。
3. shape `(n, None)`、`bounding_shape`、ragged dimension 和 uniform dimension 的区别。
4. `.to_tensor()` 为什么要配 mask；`default_value` 和 `shape` 参数的作用。
5. 为什么 TFLite 部署前要转固定 shape。
6. ragged 和 sparse 的语义区别：扩展 vs 编码。

### 应该理解

- ragged 在内存和计算上的优势与代价。
- 为什么不是所有算子都支持 ragged。
- 索引限制和广播限制：ragged 维不能整数索引、长度必须一致。
- 静态形状和动态形状：`tf.shape(rt)` 返回 `DynamicRaggedShape`。
- Keras、`tf.data`、`tf.Example`、`tf.function`/SavedModel 的接入方式。
- 四种行分区编码的取舍。
- 梯度支持为什么是部分的。

### 知道即可

- 嵌套 ragged 的 `ragged_rank`、`flat_values`、`nested_row_splits` 细节；
- `DynamicRaggedShape` / `RowPartition` 的内部结构；
- `uniform_row_length`、`from_nested_row_splits` 等工厂方法；
- SavedModel 签名对 ragged 的支持从 TF 2.3 起；
- `row_splits_dtype`；
- 底层 kernel 实现。

## 和 ESP32 路线的关系

ragged 是 PC 端处理变长序列的便利工具，不是部署格式。能 padding + mask 解决，就不一定要引入 ragged。转 TFLite 前一定要回到固定 shape。

## 版本说明

- 本文按 TensorFlow 2.15.1 / Keras 2.15 写；官方页面在 Setup 里用 `pip install --pre -U tensorflow`，跟的是 nightly，个别 API 可能比 2.15 新。
- `tf.experimental.DynamicRaggedShape`、`tf.experimental.RowPartition` 在 2.15 仍是实验接口。
- `Dataset.ragged_batch` 已替代官网页面上出现的 `tf.data.experimental.dense_to_ragged_batch`。
- SavedModel 的 ragged signature 需要 TF 2.3+；Keras 3 的 ragged 行为与 Keras 2.15 不同，按实际版本验证。

## 记住

ragged 是 PC 端处理变长序列的便利工具，不是部署格式。
能 padding + mask 解决，就不一定要引入 ragged。
转 TFLite 前一定要回到固定 shape。
先看支持列表，再决定用 ragged 还是 dense + mask。

官方页面：<https://www.tensorflow.org/guide/ragged_tensor?hl=zh-cn>
