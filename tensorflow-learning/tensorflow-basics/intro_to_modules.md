# 模块、层和模型简介（Modules, layers, and models）

[← 返回目录](README.md)

## 一句话

模块、层、模型解决的是同一件事：把「一堆变量 + 一堆计算」组织成一个可复用、可保存、可训练的单元。

## 三个层次

- **tf.Module**：TensorFlow 的底层容器。它跟踪自己创建的变量和子模块，提供 `variables`、`trainable_variables`、名字作用域，是 checkpoint / SavedModel 保存的基础。
- **tf.keras.layers.Layer**：Keras 的层，本质上是一个可跟踪的模块。它负责建权重（`build`）和前向计算（`call`），支持可训练 / 不可训练权重。
- **tf.keras.Model**：带训练和评估 API 的 Layer。`compile`、`fit`、`evaluate`、`predict`、`save` 都在这一层。

Keras 的层和模型复用了 `tf.Module` 的变量跟踪机制，所以 `model.variables`、`model.trainable_variables`、保存 / 恢复都能工作。

## tf.Module 解决什么

手写 TensorFlow 时，变量散落在各处，保存和恢复时不知道哪些该存。`tf.Module` 把变量和子模块挂到对象上，自动收集：

- `module.variables`：所有变量；
- `module.trainable_variables`：可训练变量；
- 子模块递归收集；
- 支持 `.name`、name scope，方便调试和保存。

不需要继承 `tf.Module` 才能写模型；但需要自己管理变量、checkpoint 或 SavedModel 时，它是标准容器。

## Layer 怎么工作

一个层通常做三件事：

1. 在 `build(input_shape)` 里创建权重（`add_weight`）；
2. 在 `call(inputs)` 里定义前向计算；
3. 由 `__call__` 负责首次调用时触发 build，再调用 call。

所以不要在 `call` 里每次新建权重；权重属于层的状态，应该只建一次。Keras 的 `Dense`、`Conv2D`、`BatchNormalization` 都是这个模式。

## Model 的三种写法

- **Sequential**：按顺序堆层，适合简单的线性结构；
- **Functional**：用输入 / 输出把层连成有向图，适合多输入、多输出、分支、跳连；
- **Subclassing**：继承 `Model`，自己写 `call`，适合需要 Python 控制流或自定义逻辑的模型。

先 Sequential，遇到分支再 Functional，只有确实需要自定义时才 Subclassing。模型结构越声明式，shape 越早暴露，转换 TFLite 越省心。

## 变量归属和训练

- 变量属于层；模型的 `trainable_variables` 是所有子层可训练变量的扁平列表；
- 优化器更新的是这些变量；
- `training=True/False` 会影响 Dropout、BatchNorm 等层的行为；
- `model.summary()` 看层、输出 shape、参数量；
- 保存 `.keras` 会同时保存结构和权重；只存权重用 checkpoint。

## 和 ESP32 路线的关系

Keras 是训练主线，模块 / 层 / 模型是 Keras 的组织方式。部署时：

- 模型结构会变成 TFLite 的算子图；
- 层权重会变成常量（int8 量化后带 scale/zero_point）；
- 自定义层 / 自定义算子要确认 TFLite 转换器支持，否则转换会失败或回退；
- 不要依赖只能在 Python 里运行的 `call` 逻辑。

## 记住

Module 管「变量归谁」，Layer 管「权重 + 前向」，Model 管「训练和评估」。
三者是包含关系：Model 是 Layer，Layer 是 Module。
先把变量放对位置，再谈模型结构。

官方页面：<https://www.tensorflow.org/guide/intro_to_modules?hl=zh-cn>
