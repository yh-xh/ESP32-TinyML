# 模块、层和模型简介（Modules, layers, and models）

[← 返回目录](README.md)

## 一句话

模块、层、模型解决的是同一件事：把「一堆变量 + 一堆计算」组织成一个可复用、可跟踪、可保存、可训练的单元。

## 三个层次

- **tf.Module**：TensorFlow 的底层容器。它跟踪自己创建的变量和子模块，提供 `variables`、`trainable_variables`、名字作用域，是 checkpoint / SavedModel 保存的基础。
- **tf.keras.layers.Layer**：Keras 的层，本质上是可跟踪的模块。它负责建权重（`build`）和前向计算（`call`），支持可训练 / 不可训练权重。
- **tf.keras.Model**：带训练和评估 API 的 Layer。`compile`、`fit`、`evaluate`、`predict`、`save` 都在这一层。

包含关系：Model 是 Layer，Layer 是 Module（Keras 的实现里复用了 `tf.Module` 的变量跟踪机制）。

## tf.Module 解决什么

手写 TensorFlow 时，变量散落在各处，保存和恢复时不知道哪些该存、名字怎么对。`tf.Module` 把变量和子模块挂到对象上，自动收集：

- `module.variables`：所有变量；
- `module.trainable_variables`：可训练变量；
- 子模块递归收集；
- 支持 `.name`、name scope，方便调试和保存；
- checkpoint 按属性路径保存/恢复。

它不是一个训练 API，也不提供 `fit`；它只解决「变量归谁、怎么跟踪、怎么存」。需要自己管理变量、checkpoint 或 SavedModel 时，它是标准容器。

## Layer 的生命周期：build 和 call

一个层通常做三件事：

1. **build(input_shape)**：根据输入形状创建权重（`add_weight`）；
2. **call(inputs)**：定义前向计算；
3. **__call__**：首次调用时触发 build，然后调用 call。

```python
class MyLayer(tf.keras.layers.Layer):
    def build(self, input_shape):
        self.w = self.add_weight(shape=(input_shape[-1], 4), initializer="glorot_uniform")
    def call(self, x):
        return tf.matmul(x, self.w)
```

关键点：

- 权重是层的状态，应该只创建一次；不要在 `call` 里每次 `tf.Variable`。
- `build` 的输入形状不包含 batch 维。
- `add_weight` 创建的变量会被层自动跟踪，保存时自动处理。
- `trainable=False` 的权重不会进 `trainable_variables`，优化器不会更新它。
- `__call__` 还负责训练/推理标记、dtype 转换、mask 传递等外围逻辑。

## Model：层的训练封装

`tf.keras.Model` 在 Layer 之上提供：

- `compile`：绑定优化器、损失、指标；
- `fit` / `evaluate` / `predict`：训练、评估、推理；
- `summary`：查看层、输出 shape、参数量；
- `save` / `load_model`：保存结构和权重；
- `trainable_variables`：所有可训练变量的扁平列表。

三种常见写法：

- **Sequential**：按顺序堆层，适合简单的线性结构。
- **Functional**：用输入/输出把层连成有向图，适合多输入、多输出、分支、跳连。
- **Subclassing**：继承 `Model`，自己写 `call`，适合需要 Python 控制流或自定义逻辑的模型。

先 Sequential，遇到分支再 Functional，只有确实需要自定义时才 Subclassing。模型结构越声明式，shape 越早暴露，转换 TFLite 越省心。

## 变量归属和训练

- 变量属于层；模型的 `trainable_variables` 是所有子层可训练变量的扁平列表。
- 优化器更新的是这些变量；`apply_gradients` 不关心变量在哪个层里。
- BatchNorm 的 moving mean/variance 是变量，但通常不可训练；它们在训练中更新。
- `training=True/False` 会影响 Dropout、BatchNorm 等层的行为，也会传给子层。
- 冻结某些层：设置 `layer.trainable = False`，或在编译前固定。
- 变量创建时机：Keras 在第一次前向时 build；不要在 `call` 里重复建权重。

## 保存和恢复

- `.keras`：Keras 2.15 的推荐格式，保存结构 + 权重 + 训练配置（优化器、损失、指标）。
- SavedModel：TensorFlow 的部署格式，包含图、权重、签名；TFLite Converter 可以消费。
- 权重-only：`save_weights` / checkpoint；加载时先要有同结构的模型。
- Checkpoint：训练中途保存变量，恢复后继续训练；优化器状态也要保存。
- TFLite：只保留推理图；训练相关的层/状态会被剥离或需要转换器支持。

## 自定义层 / 模型和 TFLite

自定义层最终要变成 TFLite 图里的算子：

- 只用 TFLite 支持的标准 op，转换成功率最高；
- 自定义 `call` 里的 Python 控制流需要在 tracing 时定型，或改写成 TF 控制流；
- 自定义 op / Flex op 在 TFLM 上通常不可用；
- 转换后用 `tf.lite.experimental.Analyzer` 或 Netron 检查算子列表；
- 板端算子注册要覆盖模型实际用到的 op。

## 常见误区

- 在 `call` 里创建变量：每次调用都建新权重，或者直接报错。
- 以为 `model.variables` 只包含可训练变量：它包含所有变量；可训练的是 `trainable_variables`。
- 忘记 `training` 参数：Dropout/BatchNorm 在推理时行为不对。
- 用 Python 侧的逻辑处理 batch 数据：导出后没有 Python；逻辑要进图或在预处理里做。
- 以为模型保存只存权重：`.keras` 还存结构和训练配置。
- 以为自定义层一定能转 TFLite：要看算子支持。
- 变量名冲突：用 Module/Layer 组织，别用一堆全局变量。

## 和 ESP32 路线的关系

Keras 是训练主线，模块 / 层 / 模型是组织方式。部署时：

- 模型结构会变成 TFLite 的算子图；
- 层权重会变成常量（int8 量化后带 scale/zero_point）；
- 自定义层 / 自定义算子要确认 TFLite 转换器支持；
- 训练期的优化器状态、损失、回调不会进入 `.tflite`；
- 板端没有层对象，只有算子、权重和 tensor arena。

## 记住

Module 管「变量归谁」，Layer 管「权重 + 前向」，Model 管「训练和评估」。
权重只建一次，变量归层管，优化器只看 `trainable_variables`。
结构越声明式，shape 越早暴露，部署越省心。

官方页面：<https://www.tensorflow.org/guide/intro_to_modules?hl=zh-cn>
