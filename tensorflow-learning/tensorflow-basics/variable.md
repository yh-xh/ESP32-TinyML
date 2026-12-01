# 变量（Variables）

[← 返回目录](README.md)

## 一句话

变量是 TensorFlow 里可变的、跨调用存在的状态；模型权重、偏置、优化器动量都放在变量里。

## 和张量的区别

张量是「一次性的值」：创建后不能改，运算产生新张量。
变量是「有身份的状态」：创建后一直存在，可以原地更新，图里捕获的是它的句柄。

```python
v = tf.Variable(0.0)
v.assign_add(1.0)     # 变量本身变了
```

不要写 `v = v + 1`：那只是让 Python 名字 `v` 指向一个新张量，原来的变量没变。更新变量要用 `assign`、`assign_add`、`assign_sub`。

## 常用操作

- `tf.Variable(initial_value)`：创建；
- `.assign(value)`：整体赋值；
- `.assign_add(delta)` / `.assign_sub(delta)`：增量更新；
- `.read_value()`：读当前值；
- `.numpy()`：转成 NumPy 值（eager 下）；
- `.trainable`：是否参与训练；
- 切片赋值：`v[0:2].assign(...)`。

## 创建位置：必须在 tf.function 外

这是最容易踩的坑。`tf.Variable` 是「建状态」，不是「算一次」。变量应该在函数外创建，`tf.function` 里只更新它：

```python
v = tf.Variable(0.0)      # 外面创建

@tf.function
def step(x):
    v.assign_add(x)        # 里面只更新
    return v
```

在 `tf.function` 函数体里创建变量，会在 tracing 阶段被拒绝：轻则换签名重录时报错，重则第一次调用就报 `tf.function only supports singleton tf.Variables created on the first call`。原因在 [intro_to_graphs.md](intro_to_graphs.md) 里讲了：图是复用的模板，变量是模板外持久存在的状态，图只捕获它的句柄。

Keras 的层、模型、优化器也一样：在训练步外创建，在训练步内更新，不要让装饰器每次去建。

## 变量在训练中的角色

- 模型权重和偏置：`model.trainable_variables`；
- 优化器状态（Adam 的 m、v）：优化器自己持有；
- 梯度：`tape.gradient(loss, model.trainable_variables)` 对变量求导；
- 更新：`optimizer.apply_gradients(zip(grads, variables))`。

训练循环的每一轮只改变量的值，不改变图的结构。这正是同一张图能跨 batch、跨 epoch 复用的原因。

## 初始化、保存和恢复

eager 下 `tf.Variable(...)` 创建时就完成初始化；图模式下初始化是图里的一步，由框架处理。保存时变量按名字/路径存进 checkpoint 或 `.keras` 文件；加载时先要有同结构的变量，再把值填回去。

部署到 TFLite 后，变量会被固化进模型的常量权重，板端没有「Variable」这个东西。训练期的状态和部署期的常量要分清。

## 和 ESP32 路线的关系

- 训练时：权重、优化器状态都是变量；
- 导出时：变量转成 checkpoint/SavedModel 里的权重；
- 转 TFLite 时：权重被量化成 int8 + scale/zero_point，成为 `.tflite` 文件的一部分；
- 板端：只有推理，没有变量、没有梯度、没有更新。

所以「变量放在哪、什么时候建」是训练期的问题；部署期只关心导出的权重是否正确。

官方页面：<https://www.tensorflow.org/guide/variable?hl=zh-cn>
