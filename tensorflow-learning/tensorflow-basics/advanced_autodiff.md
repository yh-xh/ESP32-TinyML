# 高级自动微分（Advanced automatic differentiation）

[← 返回目录](README.md)

[![高级自动微分示意图](diagrams/advanced_autodiff.svg)](diagrams/advanced_autodiff.svg)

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

## 控制记录：暂停与重置

除了「监视谁」，tape 还提供两个控制记录范围的方法，适合模型中间有昂贵但不需要求导的运算（指标、可视化中间量、数据增强）时减少开销。

`tape.stop_recording()` 是上下文管理器，在 `with` 块内暂停记录：

```python
x = tf.Variable(2.0)
y = tf.Variable(3.0)

with tf.GradientTape() as tape:
    x_sq = x * x
    with tape.stop_recording():
        y_sq = y * y        # 不记录
    z = x_sq + y_sq

grad = tape.gradient(z, {'x': x, 'y': y})
# dz/dx = 4.0, dz/dy = None
```

`tape.reset()` 丢弃此前记录的全部内容，之后只记录新运算。它适合「已经进入 tape 块、但发现前面一段不该记录」的场景；通常退出并重建 tape 更清晰。

```python
with tf.GradientTape() as tape:
    y_sq = y * y
    tape.reset()
    z = x * x + y_sq

grad = tape.gradient(z, {'x': x, 'y': y})
# dz/dy = None
```

这两个方法是全局的「记录开关」；只想截断某一条路径时，用后面的 `tf.stop_gradient` 更精确。

## 多个 tape

多个 tape 可以并存，互不干扰。每个 tape 只记录自己 watch 的张量路径：

```python
x0 = tf.constant(0.0)
x1 = tf.constant(0.0)

with tf.GradientTape() as tape0, tf.GradientTape() as tape1:
    tape0.watch(x0)
    tape1.watch(x1)
    ys = tf.reduce_sum(tf.math.sin(x0) + tf.nn.sigmoid(x1))

tape0.gradient(ys, x0)   # cos(0) = 1.0
tape1.gradient(ys, x1)   # sigmoid(0) * (1 - sigmoid(0)) = 0.25
```

同一段前向可以同时供两个 tape 使用，适合分别对输入、参数、正则项求导。嵌套多个 tape 则是高阶导的实现方式。

## 高阶导数

在 tape 里再套一层 tape，外层记录内层求导的过程：

```python
w = tf.Variable(2.0)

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

之所以可行：tape 记录的是「在它的上下文里发生的运算」，而求导本身也是一串运算。内层 `gradient()` 在外层 tape 的上下文里执行，所以「求导过程」被外层记录下来，可以对它再求一次导。

注意这只能得到**标量函数**的二阶导。`gradient()` 只返回标量目标的梯度（非标量 target 会被隐式求和）；想要完整的 Hessian，要用 `jacobian`（见下一节），不能用两层 `gradient` 直接拼出来。

### 示例：输入梯度正则化

输入梯度正则化（input gradient regularization）先求输出对输入的梯度，再惩罚这个梯度的模长，让模型对输入扰动不敏感。它需要「梯度的梯度」，是嵌套 tape 的典型用法：

```python
x = tf.random.normal([7, 5])
layer = tf.keras.layers.Dense(10, activation=tf.nn.relu)

with tf.GradientTape() as outer:
    with tf.GradientTape(watch_accessed_variables=False) as inner:
        inner.watch(x)
        out = tf.reduce_sum(layer(x) ** 2)
    g = inner.gradient(out, x)        # 输出对输入的梯度
    g_mag = tf.norm(g)                # 标量化，便于再求导

d_g_mag = outer.gradient(g_mag, layer.trainable_variables)
```

内层 tape 用 `watch_accessed_variables=False`，只监视输入，避免把参数也记进内层反向图；外层则对参数求「梯度模长」的梯度。代价是前向和反向都要多做一遍，规模大时慎用。

## Jacobian 和 Hessian

`gradient` 只处理标量 target；向量值函数的导数是一个矩阵，第 i 行是第 i 个输出的梯度。

### 形状规则

- `tape.jacobian(target, sources)` 的 `target` 必须是**单个张量**（不像 `gradient` 可以接受 list/dict）；`sources` 仍可以是张量或容器。
- source 是标量时，Jacobian 的形状等于 target 的形状。例如 `y.shape == (201,)`、source 是标量 `delta`，则 `jacobian(y, delta).shape == (201,)`。
- source 是张量时，形状是 **target 形状 + source 形状** 拼接。`y` 为 `(7, 10)`、kernel 为 `(5, 10)`，则 `jacobian(y, kernel).shape == (7, 10, 5, 10)`。
- 对 target 的所有维度求和，会得到 `tape.gradient(y, source)` 的结果；可以用这个恒等式检查 Jacobian 是否算对。
- `tape.jacobian` 本质是多次反向传播（每个输出一次，底层会并行化），成本随输出维度线性增长；输出很大时不要直接构造完整矩阵。

```python
x = tf.random.normal([7, 5])
layer = tf.keras.layers.Dense(10, activation=tf.nn.relu)

with tf.GradientTape(persistent=True) as tape:
    y = layer(x)

j = tape.jacobian(y, layer.kernel)          # (7, 10, 5, 10)
g = tape.gradient(y, layer.kernel)          # (5, 10)
tf.reduce_max(abs(g - tf.reduce_sum(j, axis=[0, 1])))   # 接近 0
```

### Hessian

Hessian 是「梯度的 Jacobian」，形状为参数形状 + 参数形状；对 n 个参数就是 n×n，参数量大时内存和计算都不可承受。它适合小模型、曲率分析、二阶优化演示，不适合常规训练。

```python
x = tf.random.normal([7, 5])
layer = tf.keras.layers.Dense(8, activation=tf.nn.relu)
kernel = layer.kernel

with tf.GradientTape() as outer:
    with tf.GradientTape() as inner:
        loss = tf.reduce_mean(layer(x) ** 2)
    g = inner.gradient(loss, kernel)
h = outer.jacobian(g, kernel)      # kernel.shape + kernel.shape
```

使用时先把 h reshape 成 `(n, n)`、把 g reshape 成 `(n, 1)`。Hessian 应对称；牛顿法一步是解线性方程组，而不是显式求逆：

```python
n = kernel.shape.num_elements()
h_mat = tf.reshape(h, [n, n])
g_vec = tf.reshape(g, [n, 1])
update = tf.linalg.solve(h_mat + 1e-3 * tf.eye(n), g_vec)
kernel.assign_sub(tf.reshape(update, kernel.shape))
```

真正需要二阶信息时，Hessian-vector product（HVP）只需一次额外的反向传播，比构造完整 Hessian 便宜得多；可以用嵌套 tape 实现 `outer.gradient(inner_grad_dot_v, params)`。

### batch_jacobian

`tape.batch_jacobian(y, x)` 假设每个样本的梯度相互独立，直接返回 `(batch, output_dim, input_dim)`，省掉完整 Jacobian 里重复的 batch 维。

它只检查 source 和 target 的 batch 维是否一致，**不检查独立性**。如果模型里有跨样本的运算（`BatchNormalization`、跨样本的 reduce/attention），独立性被破坏，结果形状仍然正确但含义错误。此时应改用完整 `jacobian`，再取每个样本对应的块（对重复的 batch 维求和，或 `tf.einsum('bxby->bxy', j)`）。

```python
x = tf.random.normal([7, 5])
with tf.GradientTape(persistent=True, watch_accessed_variables=False) as tape:
    tape.watch(x)
    y = tf.keras.layers.Dense(6)(x)

jb = tape.batch_jacobian(y, x)     # (7, 6, 5)
# 有 BatchNormalization 时，jb 仍能跑，但不再是每个样本自己的 Jacobian
```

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

`tf.autodiff.ForwardAccumulator(primals, tangents)` 计算 JVP（Jacobian-vector product），即「输入沿某个方向扰动时，输出如何变化」。

`primals` 是要微分的输入（张量、变量，或嵌套结构）；`tangents` 是与它同结构的「方向」，每个元素的形状/元素个数要与对应 primal 匹配。在上下文管理器内正常做前向，`acc.jvp(y)` 取结果：

```python
x = tf.constant([[1., 2.], [3., 4.]])
w = tf.Variable([[1.], [2.]])

with tf.autodiff.ForwardAccumulator(
        primals=w, tangents=tf.constant([[1.], [0.]])) as acc:
    y = tf.matmul(x, w)

jvp = acc.jvp(y)   # 输出对 w 沿 [1, 0] 方向的方向导数
```

要点：

- 前向模式一次传播得到一个 **Jacobian 列**（一个输入方向），反向模式一次得到一个 **Jacobian 行**（一个输出方向）。输入少、输出多时前向更省。
- 一个 accumulator 对每个 primal 只给一个方向的 JVP；要扫描多个输入方向（完整 Jacobian 的多列），需要为每个方向各建一个 accumulator，再拼起来。
- 前向模式不保留中间激活，内存在适用场景下比反向传播低。
- `acc.jvp` 只查表，不触发计算；只要 accumulator 还能访问，在 `with` 块外也可以调用，但新的 JVP 只在块内计算。primal 张量被释放后，对应 JVP 也会被删除。
- 嵌套 accumulator 按进入顺序生效，内层看不到外层的 JVP；高阶 JVP 要写成 `outer.jvp(inner.jvp(y))`，反过来取不到。
- 与 `GradientTape` 嵌套时，更深层的 tape 会忽略外层 accumulator 的乘积；利用这一点可以做省内存的 forward-over-backward HVP：`acc.jvp(tape.gradient(loss, v))`。
- `jvp()` 支持 `unconnected_gradients=tf.UnconnectedGradients.ZERO`；`primals` 中重复指定同一个张量会抛 `ValueError`。

版本提示：当前官方 advanced_autodiff 页面（抓取时）已不再包含前向模式一节，但 TensorFlow 2.15 仍提供 `tf.autodiff.ForwardAccumulator`，本节的 API 以 2.15 为准。

神经网络训练一般不用前向模式；做雅可比分析、微分方程、物理约束、HVP 时有用。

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

它和「把值转成常量」不同：值仍然动态，只是梯度不流。它也不需要访问 tape，可以直接写在模型或 `tf.function` 内部，因此比全局的记录控制更精确。

几种控制方式的区别：

| 方式 | 作用范围 | 典型用途 |
|---|---|---|
| `tape.stop_recording()` | 时间上的一段代码 | 指标、日志、数据增强 |
| `tape.reset()` | 丢弃已经记录的内容 | 中途放弃整段记录 |
| `tf.stop_gradient(x)` | 某一条数据路径 | 目标网络、TBPTT、常量式分支 |
| `watch_accessed_variables=False` | 默认监视策略 | 只对指定张量求导 |

如果变量到 loss 的所有路径都被 `stop_gradient` 截断，梯度仍是 `None`；这时要先确认截断是不是有意为之。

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

需要自定义梯度的典型情况：

- 新算子没有定义梯度：用 `tf.RegisterGradient` 给底层 op 注册；注册表是全局的，改错会影响整个进程。
- 默认梯度数值不稳定（`log-sum-exp`、softmax、归一化）：换成代数等价但稳定的表达式。
- 想缓存前向里昂贵的计算结果，反向直接复用。
- 想改变前向的值但不想改变梯度（`tf.clip_by_value`、`tf.round`），或想裁剪/缩放梯度。
- 量化感知训练里的 fake quant（直通估计器 STE）。
- 使用 TFLite 友好但 TF 没有梯度的运算。

对后几类，`tf.custom_gradient` 比 `tf.RegisterGradient` 更局部、更安全。

契约细节：

- 前向返回 `(y, grad_fn)`；`y` 可以是嵌套结构。
- `grad_fn(*grad_ys)` 收到的 `grad_ys` 与输出一一对应，是上游传下来的梯度；返回的梯度数量/结构与输入（展平后）一致。
- 如果前向读取了 `tf.Variable`（不是通过参数传入），`grad_fn` 还要接受 `variables` 参数，并额外返回 `grad_vars`，为每个变量给出梯度；不需要时 `variables` 为 `None`。
- 反向写错通常不会立刻报错，只会让训练不收敛或梯度数值不对；先用小例子做数值校验。
- 在 tape 仍监视时调用 `tf.function`，会为其中的运算构建梯度图；如果内部用了没有注册梯度的 op，会抛 `LookupError`，可以用 `tf.stop_gradient` 把不需要求导的部分包住。

一个典型用法是「前向恒等，反向裁剪」：

```python
@tf.custom_gradient
def clip_gradients(y):
    def backward(dy):
        return tf.clip_by_norm(dy, 0.5)
    return y, backward

v = tf.Variable(2.0)
with tf.GradientTape() as tape:
    output = clip_gradients(v * v)
tape.gradient(output, v)   # 上游 dy=1 被裁到 0.5，再乘局部导数 4，最终为 2
```

嵌套 `@tf.custom_gradient` 不会自动得到高阶导；它的内层 `grad` 是对上游梯度 `dy` 求导，而不是对输入 `x` 的二阶导。需要高阶导时，用外层函数包住整个自定义反向，或改用 `ForwardAccumulator`/嵌套 tape 的方案。

### SavedModel 中的自定义梯度

自定义梯度默认不会写进 SavedModel；加载到新进程后可能报 `LookupError: No gradient defined for operation 'IdentityN'`。TensorFlow 2.6 起可以显式保存；把包含自定义梯度的函数包进 `tf.Module`/`tf.function` 后：

```python
tf.saved_model.save(
    model, 'saved_model',
    options=tf.saved_model.SaveOptions(experimental_custom_gradients=True))
```

前提是梯度函数可以被 trace（内部运算都能进图）。只在当前进程里测试时，梯度注册表可能还留着自定义函数，看起来「不加选项也能用」；换个新进程就会暴露问题。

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

- 用 `float64`，h 取 1e-4 到 1e-6；太大截断误差明显，太小舍入误差明显；
- 比较相对误差，不要要求逐位相等；
- 只在小规模输入上做；
- 避开不可导点（ReLU 的 0、`round`/`floor` 的跳变处），否则差分和解析梯度本来就不一致；
- 检查 NaN/Inf 和形状。

TensorFlow 自带 `tf.test.compute_gradient(f, x, delta=None)`：给定函数 `f` 和输入列表 `x`，返回解析 Jacobian 与数值 Jacobian，适合写成回归测试。它内部同样是数值差分；自定义梯度上线前，至少在一个小例子上确认相对误差在 1e-5 量级。

## 常见坑

- 对非标量 target 直接求导，误以为得到逐元素梯度；默认是求和。
- 高阶导忘记 `persistent=True` 或嵌套 tape；外层 tape 没包住内层 `gradient()` 调用。
- `jacobian` 的 target 传了 list/dict；它只接受单个张量。
- `output_gradients` 的 shape 与输出不匹配。
- `stop_gradient` 截断后，梯度缺一段。
- 在 `stop_recording()` 块内算了需要梯度的张量，事后拿到 `None`。
- `batch_jacobian` 用在含 BatchNorm/跨样本运算的模型上，形状对但数值含义错。
- 直接构造大模型 Hessian，n² 内存爆炸；需要二阶信息时用 HVP。
- 自定义反向返回的梯度形状/顺序不对；前向读了变量却忘了 `variables` 参数。
- 自定义梯度保存到 SavedModel 时没加 `experimental_custom_gradients=True`，换进程加载后报 `LookupError`。
- 前向模式和反向模式混用，方向搞反；嵌套 accumulator 的取值顺序反了。
- ForwardAccumulator 在 `with` 块外新建运算再取 `jvp`，拿不到对应结果。
- 自定义梯度写错，loss 不降但不报错。

## 掌握标准

1. 反向模式 vs 前向模式；VJP 和 JVP 分别是什么，各自适合输入多还是输出多。
2. 嵌套 tape 求二阶导的原理；为什么它只适用于标量函数，Hessian 要用 `jacobian`。
3. `output_gradients` 的用途和非标量/多 target 的默认行为。
4. `stop_gradient` 的语义和典型用途；它与 `stop_recording()`、`reset()` 的作用范围区别。
5. 多个 tape 并存与嵌套的规则。
6. `custom_gradient` 的契约（`grad_ys`、返回结构、变量参数）；STE 为什么能让梯度穿过量化。
7. `custom_gradient` 的常见用途，以及保存到 SavedModel 需要的选项。
8. Jacobian 的形状规则（target 形状 + source 形状）；求和恒等式。
9. `batch_jacobian` 的独立性假设和 BatchNorm 反例。
10. Hessian 的 n² 成本、与 HVP 的区别；牛顿法用 `solve` 而不是求逆。
11. `ForwardAccumulator` 的构造、`jvp` 取值时机、嵌套与 forward-over-backward HVP。
12. 梯度裁剪放在训练步的什么位置。

### 应该理解

- Jacobian / Hessian 的成本从哪里来。
- 为什么神经网络默认选反向模式；前向模式为什么在少输入多输出时更省。
- 为什么 `stop_recording` 是全局开关，而 `stop_gradient` 只截断一条路径。
- `batch_jacobian` 只检查 batch 维、不检查独立性，这个假设什么时候会失效。
- 完整 Hessian 和 HVP 的成本差异，为什么二阶优化通常只用 HVP。
- 为什么自定义梯度写错不会报错，只会训练不收敛。
- 为什么自定义梯度默认不进入 SavedModel，以及梯度注册表的全局性。
- 为什么高阶导通常只用于分析，不用于常规训练。
- QAT 和普通训练在梯度上的区别。

### 知道即可

- `tf.RegisterGradient` 与 `tf.raw_ops` 的梯度标注；
- JVP/VJP 的矩阵形式；
- 数值校验的步长选择与 `tf.test` 梯度检查工具；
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
Jacobian 的形状是「target 形状 + source 形状」；对它按 target 维求和会回到普通梯度。
`batch_jacobian` 假设样本独立；BatchNorm 等跨样本运算会破坏这个假设。
Hessian 是 n²，常规训练用不到；需要二阶信息时用 HVP。
`stop_recording`/`reset` 是全局记录开关，`stop_gradient` 只截断一条路径，改的是流向不是值。
`custom_gradient` 是最后手段，先用数值校验；要进 SavedModel 记得开 `experimental_custom_gradients`。
反向模式适合多输入少输出；前向模式适合少输入多输出，`acc.jvp` 只查表不计算。

官方页面：<https://www.tensorflow.org/guide/advanced_autodiff?hl=zh-cn>
