# 稀疏张量（Sparse tensors）

[← 返回目录](README.md)

## 一句话

稀疏张量只存非零元素的位置和值，适合「形状很大、非零很少」的数据；它是存储格式，不是所有算子都支持的万能加速器。

## 问题背景

很多数据在数学上是矩形张量，但绝大多数位置是 0：

- 词袋 / TF-IDF 向量；
- one-hot 标签；
- 推荐系统的用户-物品矩阵；
- 稀疏特征、稀疏梯度。

如果按稠密存，大部分内存和计算都浪费在 0 上。稀疏张量只记录非零位置。

## COO 结构

`tf.sparse.SparseTensor(indices, values, dense_shape)`：

- `indices`：形状 `[N, rank]`，每个非零元素的坐标；
- `values`：长度 N，对应的值；
- `dense_shape`：原始稠密张量的形状。

例如 3×3 矩阵只有 (0,1)=5 和 (2,0)=7：

```text
indices    = [[0, 1], [2, 0]]
values     = [5, 7]
dense_shape= [3, 3]
```

其余位置默认是 0。

注意：

- 索引通常要求按行优先（lexicographic）排序；构造后可以用 `tf.sparse.reorder` 规整。
- 重复索引的语义取决于算子，先 reorder / 合并，避免意外。
- `dense_shape` 是张量的形状，不是非零元素个数。
- 索引 dtype 通常是 `int64`。

## 构造和转换

- `tf.sparse.from_dense(x)`：稠密转稀疏，只保留非零。
- `tf.sparse.to_dense(s)`：稀疏转稠密，缺失位置补 0。
- `tf.sparse.to_indicator(s, vocab_size)`：转 one-hot 指示张量。
- `tf.sparse.map_values(fn, s)`：只对非零值做变换，保持结构。
- `tf.sparse.reorder(s)`：按行优先排序。

来回转换有成本：`from_dense` 要扫描并压缩，`to_dense` 要分配并填 0。如果数据不够稀疏，转换开销可能超过收益。

## 能做什么

TF 提供了 `tf.sparse` 命名空间下的一部分算子：

- 拼接：`tf.sparse.concat`、`tf.sparse.add`；
- 归约：`tf.sparse.reduce_sum`、`tf.sparse.reduce_max`；
- 矩阵乘：`tf.sparse.sparse_dense_matmul`、`tf.sparse.matmul` 的部分形式；
- 形状操作：`tf.sparse.slice`、`tf.sparse.reshape`、`tf.sparse.transpose`；
- 转换：`to_dense`、`to_indicator`、`from_dense`；
- 逐值变换：`map_values`。

很多普通 TF 算子不支持稀疏输入，会要求先 `to_dense()`。一旦转稠密，内存优势就没了；所以稀疏路径要整条链路都支持才有意义。

## 什么时候值得用

值得：

- 非零比例极低（比如 1% 以下）；
- 后续算子明确支持稀疏；
- 内存是瓶颈，或者数据传输量需要压缩；
- CPU 上的稀疏矩阵乘、稀疏特征输入。

不值得：

- 非零比例较高（比如 20% 以上）；
- 链路中间要频繁转稠密；
- GPU 上稀疏 kernel 支持不好；
- 对延迟敏感、转换开销大的场景。

先测量密度、算子支持、转换次数，再决定。

## 梯度

稀疏张量的梯度支持是部分的：

- 对稀疏 `values` 求导、经过某些稀疏算子的反向传播可能支持；
- 很多操作在梯度路径上会转稠密；
- 训练路径上使用前先确认当前 TF 版本支持；
- 不确定就转稠密训练，部署前再优化。

注意区分 `tf.IndexedSlices`：它是 Embedding 等操作的稀疏梯度表示，和 `SparseTensor` 不是同一个东西，但都涉及「只存非零部分」的思想。

## 典型用法

- 文本分类：词袋/TF-IDF 作为稀疏输入；
- 推荐：用户-物品交互矩阵；
- one-hot 标签：`tf.sparse.to_indicator`；
- 大规模稀疏特征：Embedding 的稀疏输入 / 稀疏梯度；
- 科学计算：稀疏矩阵。

在小模型/MCU 场景，稀疏通常不是第一优先级；模型大小和算子支持更关键。

## 和 ESP32 / TFLite 的关系

TFLite 对稀疏张量的支持很有限，TFLM 基本没有。部署路径应该是：

- PC 端预处理可以用稀疏格式省内存；
- 训练/导出前转成稠密固定 shape；
- 量化时按普通稠密权重处理；
- 板端只有稠密张量和固定 shape。

如果把稀疏结构带到部署，通常会遇到算子不支持或转换失败。

## 和 ragged 的区别

- **稀疏**：矩形形状，大部分位置是 0，存非零坐标 + 值；
- **ragged**：每行长度不同，存行分割 + 值。

两者解决的是不同问题，不要互换。稀疏关心「哪些位置非零」，ragged 关心「每行到哪里结束」。

## 常见坑

- 索引顺序不对，算子结果不稳定；先 `reorder`。
- 重复索引导致重复计算或不确定行为。
- `dense_shape` 写错，转换后 shape 不对。
- 以为所有 TF 算子都支持 sparse；实际会要求 `to_dense`。
- 数据不够稀疏，稀疏路径反而更慢。
- GPU 上稀疏支持有限，CPU/GPU 行为不一致。
- 把 `tf.IndexedSlices` 和 `SparseTensor` 混用。
- 训练能跑，导出 TFLite 失败。

## 记住

稀疏张量是存储格式，不是万能的加速器。
只有在「非常稀疏 + 算子支持」时才有收益。
部署前回到稠密。
先测密度和转换成本，再决定用不用。

官方页面：<https://www.tensorflow.org/guide/sparse_tensor?hl=zh-cn>
