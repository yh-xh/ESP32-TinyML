# 高级自动微分（Advanced automatic differentiation）

[← 返回目录](README.md)

## 一句话

基础篇解决「标量 loss 对变量求梯度」；高级篇解决高阶导、向量对向量、前向模式、截断梯度和自定义梯度。

## 四个方向

- 高阶导数：梯度的梯度（Hessian）、Jacobian；
- 非标量目标：向量输出对向量输入，需要指定输出权重；
- 前向模式：`ForwardAccumulator` 计算 JVP；
- 自定义：`stop_gradient` 截断，`custom_gradient` 自己写反向。

## 高阶导数

在 tape 里再套一层 tape，外层记录内层求导的过程：

```python
with tf.GradientTape() as outer:
    with tf.GradientTape() as inner:
        y = w ** 3
    dy = inner.gradient(y, w)     # 3w²
d2y = outer.gradient(dy, w)       # 6w
```

代价是计算和内存都增加；Hessian 是 n×n，n 大时不可承受。只在研究、二阶优化、梯度惩罚、对抗样本分析等场景用。

## Jacobian 和 batch Jacobian

- `tape.jacobian(y, x)`：逐个输出求导，得到输出维度 × 输入维度的矩阵；
- `tape.batch_jacobian(y, x)`：保留 batch 维，对每个样本分别求；
- 底层是多次反向传播，输出维度大时很贵。

## 非标量目标和 output_gradients

`tape.gradient(y, x)` 在 y 非标量时默认对 y 求和，相当于给每个输出传 1 的权重。要自定义权重（VJP），传 `output_gradients`：

```python
grad = tape.gradient(y, x, output_gradients=weights)
```

这是反向模式的核心形式：给定输出侧的权重，返回输入侧的梯度。

## 前向模式

反向模式适合「多输入、少输出」；前向模式适合「少输入、多输出」。`tf.autodiff.ForwardAccumulator` 用 JVP（Jacobian-vector product）做前向累积，常用于微分方程、物理仿真、需要逐列 Jacobian 的场景。神经网络训练绝大多数用反向模式，前向模式了解概念即可。

## stop_gradient

`tf.stop_gradient(x)` 在前向时等于 x，反向时不传梯度。用途：

- 目标网络、EMA 教师；
- 对抗训练中不希望某一路更新；
- 截断长序列的梯度；
- 把某部分当常量。

它和「把值转成常量」不同：值仍然参与前向计算，只是不参与反向。

## custom_gradient

`tf.custom_gradient` 允许自己定义前向函数和反向函数。适用：

- 数值稳定性需要特殊处理；
- 使用 TFLite 友好但 TF 没有梯度的运算；
- 量化感知训练里的 fake quant（直通估计器 STE）；
- 自定义算子。

反向函数必须返回与输入对应的梯度；写错不会报错，只会训练不收敛。先用小例子做数值梯度校验。

## 梯度裁剪

不是自动微分 API，但和训练稳定性直接相关：`tf.clip_by_global_norm`、`tf.clip_by_norm`、`tf.clip_by_value` 在 `apply_gradients` 前裁剪梯度，防止梯度爆炸。

## 和 ESP32 路线的关系

普通训练用不到高阶导和 Jacobian。和部署相关的是：

- QAT 的 fake quant 用 `custom_gradient` 实现直通梯度；
- 某些量化 / 剪枝流程会用 `stop_gradient` 控制哪部分参与训练；
- 板端推理没有梯度，这些机制只存在于训练。

## 记住

反向模式是默认；高阶导和 Jacobian 是多次反向的叠加，贵，按需用。
`stop_gradient` 改的是梯度的流向，不是值。
`custom_gradient` 是最后手段，先用数值校验。

官方页面：<https://www.tensorflow.org/guide/advanced_autodiff?hl=zh-cn>
