# 高级自动微分（Advanced automatic differentiation）

[← 返回目录](README.md)

## 一句话

基础篇解决「标量 loss 对变量求梯度」；高级篇解决高阶导、向量对向量、前向模式、截断梯度和自定义梯度。

## 先建立心智模型

自动微分有两个方向：

```text
反向模式：先前向，再从输出往回推梯度（VJP）
前向模式：从前向输入方向推，顺带累积输出方向（JVP）
```

选择哪一种，取决于「输入多还是输出多」：

- 神经网络：输入是几百万参数，输出是一个 loss → 反向模式；
- 微分方程/物理仿真：输入少、输出多 → 前向模式。

`tf.GradientTape` 是反向模式；`tf.autodiff.ForwardAccumulator` 是前向模式。

## 反向模式 vs 前向模式

| 维度 | 反向模式（GradientTape） | 前向模式（ForwardAccumulator） |
|---|---|---|
| 计算方向 | 输出 → 输入 | 输入 → 输出 |
| 一次得到 | 一个输出对所有输入的梯度（VJP） | 一个输入方向对输出的导数（JVP） |
| 适合 | 多输入、少输出 | 少输入、多输出 |
| 典型场景 | 神经网络训练 | 微分方程、物理仿真、逐列 Jacobian |
| TF API | `tf.GradientTape` | `tf.autodiff.ForwardAccumulator` |

## 高阶导数

在 tape 里再套一层 tape，外层记录内层求导的过程：

```python
with tf.GradientTape() as outer:
    with tf.GradientTape() as inner:
        y = w ** 3
    dy = inner.gradient(y, w)     # 3w²
d2y = outer.gradient(dy, w)       # 6w
```

代价：

- 计算量增加；
- 内存增加，尤其是 Hessian；
- 不是所有算子都支持二阶导。

只在研究、二阶优化、梯度惩罚、对抗样本分析、曲率分析等场景用。

## Jacobian 和 Hessian

- `tape.jacobian(y, x)`：输出维度 × 输入维度的矩阵，逐输出求导。
- `tape.batch_jacobian(y, x)`：保留 batch 维，对每个样本分别求。
- 底层是多次反向传播；输出维度越大越贵。
- Hessian = 梯度的 Jacobian，n×n；n 大时不可承受。

## 非标量目标和 output_gradients

`tape.gradient(y, x)` 在 y 非标量时默认对 y 求和：

```text
grad = d(sum(y)) / dx
```

这相当于给每个输出传权重 1。要指定输出权重，用 `output_gradients`：

```python
grad = tape.gradient(y, x, output_gradients=weights)
```

这就是反向模式的核心形式：给定输出侧的权重，返回输入侧的梯度。做 VJP、对抗样本、梯度惩罚时经常需要。

## ForwardAccumulator

`tf.autodiff.ForwardAccumulator` 计算 JVP：

- 在构造时指定「对哪个输入、沿哪个方向」；
- 前向计算时顺带累积方向导数；
- 可以一次算多个方向的 JVP；
- 适合输入维度远小于输出维度的场景。

神经网络训练一般不用前向模式；但做雅可比分析、微分方程、物理约束时有用。

## stop_gradient

`tf.stop_gradient(x)`：

- 前向时等于 x；
- 反向时不传梯度；
- 值仍然参与计算，只是梯度被截断。

用途：

- 目标网络、EMA 教师；
- 对抗训练中不希望某一路更新；
- 截断长序列的梯度（TBPTT）；
- 强化学习里的价值目标；
- 把某部分当常量，但保留前向数值。

它和「把值转成常量」不同：值仍然动态，只是梯度不流。

## custom_gradient

`tf.custom_gradient` 允许自己定义前向函数和反向函数：

```python
@tf.custom_gradient
def f(x):
    y = ...                 # 前向
    def grad(dy):
        return ...          # 反向，返回与输入对应的梯度
    return y, grad
```

适用：

- 数值稳定性需要特殊处理（log-sum-exp、softmax、归一化）；
- 使用 TFLite 友好但 TF 没有梯度的运算；
- 量化感知训练里的 fake quant（直通估计器 STE）；
- 自定义算子、近似梯度。

反向函数必须返回与输入对应的梯度；写错不会报错，只会训练不收敛。先用小例子做数值梯度校验。

## 直通估计器（STE）和 QAT

fake quant 的前向把 float 值量化成离散格点，反向直接传 `dy`，假装量化是恒等映射：

```text
forward:  y = round(clamp(x / scale) + zero_point) * scale
backward: dy / dx = 1
```

这样梯度可以穿过量化，训练出对量化更鲁棒的权重。QAT 的整套流程围绕这个思想展开。

## 梯度裁剪

不是自动微分 API，但和训练稳定性直接相关：

- `tf.clip_by_global_norm(grads, clip_norm)`：按全局范数缩放；
- `tf.clip_by_norm`：单张量；
- `tf.clip_by_value`：逐元素；
- 在 `apply_gradients` 前做。

梯度爆炸时，裁剪比降学习率更直接；但要先确认不是数据/损失函数的问题。

## 数值校验

自定义梯度或高阶导写完后，用有限差分对照：

```text
numerical ≈ (f(x + h) - f(x - h)) / (2h)
```

- 用 `float64`，h 取 1e-4 到 1e-6；
- 比较相对误差；
- 只在小规模输入上做；
- 检查 NaN/Inf 和形状。

## 常见坑

- 对非标量 target 直接求导，误以为得到逐元素梯度；默认是求和。
- 高阶导忘记 `persistent=True` 或嵌套 tape。
- `output_gradients` 的 shape 与输出不匹配。
- `stop_gradient` 截断后，梯度缺一段。
- 自定义反向返回的梯度形状/顺序不对。
- 前向模式和反向模式混用，方向搞反。
- 高阶导内存爆炸；先估算规模。
- 自定义梯度写错，loss 不降但不报错。

## 学完能做什么

### 必须能不看资料解释 / 写出来

1. 反向模式 vs 前向模式；VJP 和 JVP 分别是什么。
2. 嵌套 tape 求二阶导的写法。
3. `output_gradients` 的用途和非标量 target 的默认行为。
4. `stop_gradient` 的语义和典型用途。
5. `custom_gradient` 的契约；STE 为什么能让梯度穿过量化。
6. 梯度裁剪放在训练步的什么位置。

### 应该理解

- Jacobian / Hessian 的成本从哪里来。
- 为什么神经网络默认选反向模式。
- 为什么自定义梯度写错不会报错，只会训练不收敛。
- 为什么高阶导通常只用于分析，不用于常规训练。
- QAT 和普通训练在梯度上的区别。

### 知道即可

- `ForwardAccumulator` 的具体 API；
- JVP/VJP 的矩阵形式；
- 数值校验的步长选择；
- 二阶优化算法；
- `tf.custom_gradient` 在分布式/混合精度下的细节。

## 和 ESP32 路线的关系

普通训练用不到高阶导和 Jacobian。和部署相关的是：

- QAT 的 fake quant 用 `custom_gradient` 实现直通梯度；
- 某些量化/剪枝流程会用 `stop_gradient` 控制哪部分参与训练；
- 板端推理没有梯度，这些机制只存在于训练；
- 训练图里的 fake quant 在导出时会被替换成真正的量化参数。

## 记住

反向模式是默认；高阶导和 Jacobian 是多次反向的叠加，贵，按需用。
`stop_gradient` 改的是梯度的流向，不是值。
`custom_gradient` 是最后手段，先用数值校验。
反向模式适合多输入少输出；前向模式适合少输入多输出。

官方页面：<https://www.tensorflow.org/guide/advanced_autodiff?hl=zh-cn>
