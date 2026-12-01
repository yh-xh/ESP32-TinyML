# 稀疏张量（Sparse tensors）

[← 返回目录](README.md)

## 一句话

稀疏张量只存非零元素的位置和值，适合「形状很大、非零很少」的数据。

## 结构

`tf.sparse.SparseTensor(indices, values, dense_shape)`：

- `indices`：形状 `[N, rank]`，每个非零元素的坐标；
- `values`：长度 N，对应的值；
- `dense_shape`：原始稠密张量的形状。

例如一个 3×3 矩阵只有 (0,1)=5 和 (2,0)=7，就只存这两个坐标和值，其余位置默认是 0。

索引通常要求按行优先排序；构造后可以用 `tf.sparse.reorder` 规整。重复索引的处理要小心，先确认算子的语义。

## 转换

- `tf.sparse.from_dense(x)`：稠密转稀疏；
- `tf.sparse.to_dense(s)`：稀疏转稠密，缺失位置补 0；
- `tf.sparse.to_indicator(s, ...)`：转 one-hot 指示张量；
- `tf.sparse.map_values(fn, s)`：只对非零值做变换。

## 能做什么

- `tf.sparse.add`、`tf.sparse.concat`、`tf.sparse.reduce_sum`；
- `tf.sparse.sparse_dense_matmul`：稀疏 × 稠密矩阵乘；
- `tf.sparse.slice`、`tf.sparse.reshape` 等形状操作；
- 部分 Keras 层（如 Embedding、Dense）可以处理稀疏输入。

和 ragged 一样，不是所有算子都支持稀疏输入；不支持的会要求先 `to_dense()`，这一步可能把内存优势吃掉。

## 什么时候值得用

- 特征极度稀疏：词袋、TF-IDF、推荐系统的用户-物品矩阵；
- 非零比例很低（比如 1% 以下），稠密存储浪费严重；
- 在 CPU 上做稀疏矩阵乘，或作为输入格式减少传输。

如果非零比例较高，或后续算子不支持稀疏，转稠密的开销可能超过收益。GPU 上的稀疏支持也有限，先测再决定。

## 梯度

稀疏张量的梯度支持是部分的：对稀疏值求导、经过某些稀疏算子的反向传播，行为随版本和算子不同。训练路径上使用前先确认当前 TF 版本支持；不确定就转稠密。

## 和 ESP32 / TFLite 的关系

TFLite 对稀疏张量的支持很有限，TFLM 基本没有。部署路径应该是：

- PC 端预处理可以用稀疏格式省内存；
- 训练 / 导出前转成稠密固定 shape；
- 量化时按普通稠密权重处理。

## 和 ragged 的区别

- 稀疏：矩形形状，大部分位置是 0，存坐标 + 值；
- ragged：每行长度不同，存行分割 + 值。

两者解决的是不同问题，不要互换。

## 记住

稀疏张量是存储格式，不是万能的加速器。
只有在「非常稀疏 + 算子支持」时才有收益。
部署前回到稠密。

官方页面：<https://www.tensorflow.org/guide/sparse_tensor?hl=zh-cn>
