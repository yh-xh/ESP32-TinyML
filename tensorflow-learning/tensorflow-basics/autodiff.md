# 自动微分（Automatic differentiation）

[← 返回目录](README.md)

## 一句话

`tf.GradientTape` 记录前向计算，反向求出损失对变量的梯度；训练就是拿这些梯度更新变量。

## 它是什么

自动微分不是符号求导，也不是数值差分，而是把链式法则程序化：前向运算被记录下来，反向按记录顺序计算梯度。TensorFlow 用的是反向模式（reverse-mode），适合「很多输入、一个标量输出」的神经网络损失。

## 基本流程

```python
w = tf.Variable(3.0)

with tf.GradientTape() as tape:
    loss = w * w + 2 * w     # 前向，被记录

grad = tape.gradient(loss, w)   # 2w + 2 = 8
```

三件事：

- `with tf.GradientTape()` 划定记录范围；
- 块内算出 loss；
- 块外调用 `tape.gradient(target, sources)`。

`target` 通常是标量 loss；`sources` 是变量或张量，返回值与 sources 结构对应。

## 监视规则

- `tf.Variable` 默认被监视，不需要手动 watch；
- 普通张量不会自动监视，需要 `tape.watch(x)`；
- 常量不参与求导；
- 整型变量没有梯度，求导前转成浮点。

## 一次和多次

非持久化的 tape 调用一次 `gradient()` 后就释放记录，第二次会报错。需要多次求导时：

```python
with tf.GradientTape(persistent=True) as tape:
    ...
g1 = tape.gradient(...)
g2 = tape.gradient(...)
del tape
```

持久化 tape 占内存，用完手动释放。

## 非标量目标

`tape.gradient` 默认对标量目标求导。对非标量目标，它会对输出求和（等价于给每个输出传 1 的权重）。需要指定输出权重时传 `output_gradients`；要逐元素求导用 `tape.jacobian`，要按 batch 求导用 `tape.batch_jacobian`。这些在 [advanced_autodiff.md](advanced_autodiff.md) 展开。

## 放回训练

```python
with tf.GradientTape() as tape:
    logits = model(x, training=True)
    loss = loss_fn(y, logits)

grads = tape.gradient(loss, model.trainable_variables)
optimizer.apply_gradients(zip(grads, model.trainable_variables))
```

- loss 必须是标量；
- 变量必须在函数外创建；
- `apply_gradients` 负责把梯度写回变量；
- 梯度不需要手动清零，因为每轮重新建 tape、重新求。

## 和 tf.function、Keras 的关系

- 自定义训练步常写成 `@tf.function`，tape 和反向运算会一起进入图；
- Keras 的 `fit` 内部也是这套逻辑，只是被封装了；
- eager 和 graph 下都可以用 GradientTape，区别是记录发生在哪一层；
- 在函数里不要用 `.numpy()` 去读中间值，会破坏图；需要看值用 `tf.print`。

## 常见坑

- 忘记 watch 普通张量，梯度返回 None；
- 在 tape 范围外做前向，梯度缺一段；
- 用整型变量求导；
- 对 loss 用了 `tf.stop_gradient` 或把变量转成常量；
- 多次调用同一个非持久化 tape；
- 认为梯度一定非零：某些运算（`tf.argmax`、`tf.round`、离散索引）本来就没有梯度。

## 和 ESP32 路线的关系

训练在 PC 上用梯度；转 TFLite 后板端只做前向，没有 tape。量化感知训练（QAT）会用 fake quant 让梯度穿过量化误差，属于进阶用法，基础训练用不到。

官方页面：<https://www.tensorflow.org/guide/autodiff?hl=zh-cn>
