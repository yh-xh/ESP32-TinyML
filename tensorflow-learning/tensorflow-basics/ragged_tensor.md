# 不规则张量（Ragged tensors）

[← 返回目录](README.md)

## 一句话

普通张量要求每一行长度相同；不规则张量允许每一行长度不同，用来表示变长序列，不浪费 padding。

## 解决什么问题

文本句子、传感器事件、变长音频片段，样本长度天然不一致。把它们塞进矩形张量有两种做法：

- **padding**：补到最长，短的补零，再配 mask 告诉模型哪些是填充；
- **ragged**：每行只存真实长度，不补零。

padding 简单、兼容性好，但浪费内存和计算；ragged 省空间，但算子支持有限。

## 长什么样

`tf.ragged.constant([[1, 2], [3], [4, 5, 6]])`：

- 3 行；
- 每行长度分别是 2、1、3；
- shape 是 `(3, None)`，第二维不固定；
- `row_lengths` 给出每行长度，`bounding_shape` 给出能包住所有行的最小矩形。

ragged 张量内部用「行分割」的方式存储，展平后是一维值加上每行的边界。

## 转换

- `.to_tensor()`：补零成普通张量，默认补 0；
- `.to_sparse()`：转成稀疏张量；
- `tf.RaggedTensor.from_tensor(x, lengths=...)`：从普通张量按长度切；
- `tf.RaggedTensor.from_row_lengths(values, row_lengths)`：从展平值和每行长度构造。

## 能做什么

- 逐元素运算；
- 按行归约，如 `tf.reduce_sum(rt, axis=1)`；
- `tf.ragged.map_flat_values` 对展平后的值做变换；
- 部分 Keras 层支持 ragged 输入（Embedding、RNN 等，具体看版本）；
- 拼接、切片、转换等基础操作。

不是所有 TF 算子都支持 ragged。遇到 `Unsupported` 或自动转 dense，先查当前版本的支持列表，或者直接退回 padding + mask。

## 什么时候用

- 文本分类 / 序列标注，句子长度差异大；
- 事件序列、点云、变长传感器窗口；
- 先做数据检查、统计每行长度，再决定 padding 还是 ragged。

如果长度差异不大，padding 更省心；如果差异巨大且要长期在 PC 上训练，ragged 能省内存。

## 和 ESP32 / TFLite 的关系

TFLite 对 ragged 的支持非常有限，TFLM 更不可能。面向 MCU 部署时：

- 训练阶段可以用 ragged 做实验；
- 导出前转成固定 shape 的稠密张量（padding + mask），或者把「变长」在数据管道里切成固定窗口；
- 板端只接收固定 shape 的输入。

## 和稀疏张量的区别

- **ragged**：每一行长度不同，非零元素在行内是连续的；
- **稀疏**：整体是矩形，只是大部分位置为 0。

一个是「变长」，一个是「多零」，不要混用。

## 记住

ragged 是 PC 端处理变长序列的便利工具，不是部署格式。
能 padding + mask 解决，就不一定要引入 ragged。
转 TFLite 前一定要回到固定 shape。

官方页面：<https://www.tensorflow.org/guide/ragged_tensor?hl=zh-cn>
