# 自动微分（Automatic differentiation）

[← 返回目录](README.md)

[![自动微分示意图](diagrams/autodiff.svg)](diagrams/autodiff.svg)

## 一句话

`tf.GradientTape` 记录前向计算，反向应用链式法则，算出损失对变量的梯度。训练就是用这些梯度更新变量。

## 先建立心智模型

训练循环的核心只有四步：

```text
前向 → 算 loss → 求梯度 → 更新变量
```

自动微分负责第三步。它不做符号推导，也不做数值差分；它记录前向实际发生的运算，反向逐层调用每个算子的梯度函数。

TensorFlow 用的是**反向模式**（reverse-mode）：一次前向、一次反向，得到「一个标量输出对所有输入的梯度」。这正好匹配神经网络：loss 是标量，参数很多。

## 它不是什么

| 方法 | 原理 | 精度 | 成本 | 适合 |
|---|---|---|---|---|
| 自动微分（反向模式） | 记录运算，反向应用链式法则 | 浮点精度 | 一次前向 + 一次反向 | 神经网络、复杂计算图 |
| 符号求导 | 推导解析表达式 | 精确 | 表达式可能膨胀 | 小公式、手工推导 |
| 数值差分 | `(f(x+h)-f(x))/h` | 有截断/舍入误差 | 每个输入维度一次前向 | 校验、极小规模 |

自动微分不是「先跑一遍再补算」：前向和记录是同一遍发生的。

## GradientTape 的机制

```python
w = tf.Variable(3.0)

with tf.GradientTape() as tape:
    y = w * w + 2 * w       # 前向，tape 记录
grad = tape.gradient(y, w)  # dy/dw = 2w + 2 = 8
```

内部顺序：

1. 进入 `with`，tape 开始记录；
2. `w * w` 记录乘法和它的梯度函数；
3. `+ 2 * w` 记录加法和乘法；
4. `tape.gradient(y, w)` 从 `y` 出发，反向遍历记录，按链式法则相乘；
5. 返回结构匹配 `sources` 的梯度。

`target` 通常是标量 loss；`sources` 是要对谁求导。`sources` 可以是单个张量/变量，也可以是嵌套的 list、tuple、dict；返回的梯度结构与 `sources` 一一对应（内部用 `tf.nest` 处理）。

```python
w = tf.Variable(tf.random.normal((3, 2)))
b = tf.Variable(tf.zeros(2))
x = tf.constant([[1., 2., 3.]])

with tf.GradientTape() as tape:
    y = x @ w + b
    loss = tf.reduce_mean(y ** 2)

grads = tape.gradient(loss, {'w': w, 'b': b})   # dict 进，dict 出
dl_dw, dl_db = tape.gradient(loss, [w, b])      # list 进，list 出
```

每个梯度的形状与对应 source 相同：`w` 是 `(3, 2)`，`dl_dw` 也是 `(3, 2)`。`None` 也按同样的结构占位，所以按下标遍历时不会错位。

## 对模型求梯度

`tf.Module` 及其子类（`tf.keras.layers.Layer`、`tf.keras.Model`）会把变量汇总到 `trainable_variables`。训练时直接对整个列表求导，返回的列表与变量一一对应：

```python
layer = tf.keras.layers.Dense(2, activation='relu')
x = tf.constant([[1., 2., 3.]])

with tf.GradientTape() as tape:
    y = layer(x)
    loss = tf.reduce_mean(y ** 2)

grads = tape.gradient(loss, layer.trainable_variables)
for var, g in zip(layer.trainable_variables, grads):
    print(var.name, var.shape, g.shape)   # kernel (3, 2) (3, 2)；bias (2,) (2,)
```

这比手工收集变量可靠：层和子模块里的变量会被 `trainable_variables` 递归聚合；`trainable=False` 的变量不会出现在里面，也不会被默认监视。

## tape 监视什么

| 值 | 是否自动监视 | 说明 |
|---|---|---|
| `tf.Variable`（`trainable=True`） | 是 | 训练参数默认被记录 |
| 普通 `tf.Tensor` | 否 | 需要 `tape.watch(x)` |
| Python 常量 / NumPy 值 | 否 | 不参与梯度 |
| tape 范围外算出的张量 | 否 | 运算没被记录 |

```python
x = tf.constant(2.0)
with tf.GradientTape() as tape:
    tape.watch(x)
    y = x * x
grad = tape.gradient(y, x)   # 4.0
```

watch 必须在运算之前。watch 之后产生的中间张量会被自动跟踪；不需要对每个中间结果手动 watch。

默认策略是「访问到可训练变量就记录它参与的所有运算」。这样设计有三个原因：tape 需要知道前向里哪些运算要进反向图；tape 会持有中间结果的引用，记录越多内存越高；最常见需求就是对全部可训练变量求 loss 的梯度。

默认监视只针对可训练变量，而且只针对「作为 Variable 使用」的那次读取。下面这个例子里只有 `x0` 能拿到梯度：

```python
x0 = tf.Variable(3.0)                          # 可训练，监视
x1 = tf.Variable(3.0, trainable=False)         # 不可训练，不监视
x2 = tf.Variable(2.0) + 1.0                    # Variable + Tensor 得到 Tensor，不监视
x3 = tf.constant(3.0)                          # Tensor，不监视

with tf.GradientTape() as tape:
    y = x0 ** 2 + x1 ** 2 + x2 ** 2

print(tape.gradient(y, [x0, x1, x2, x3]))      # [6.0, None, None, None]
print([v.name for v in tape.watched_variables()])  # ['x0:0']
```

需要临时关掉默认监视、只 watch 指定的张量时：

```python
with tf.GradientTape(watch_accessed_variables=False) as tape:
    tape.watch(x1)
    y = tf.math.sin(x0) + tf.nn.softplus(x1)

grad = tape.gradient(y, {'x0': x0, 'x1': x1})   # x0 为 None，x1 有值
```

`watched_variables()` 能看到 tape 当前监视了哪些变量，排查「为什么是 None」时很有用。

## 中间结果也能求梯度

`gradient` 的 source 不一定是输入或变量，也可以是 tape 记录到的任意中间张量：

```python
x = tf.constant(3.0)
with tf.GradientTape() as tape:
    tape.watch(x)
    y = x * x          # y = 9
    z = y * y

dz_dy = tape.gradient(z, y)   # 2y = 18
```

这适合分析某一层的贡献、实现梯度惩罚或逐层调试。中间张量必须由 tape 内的运算产生；tape 外部算出的张量不在记录里。

## 为什么梯度会返回 None

常见原因：

- 忘了 `watch` 普通张量；
- 变量和 loss 之间没有可微的连接（比如被 `tf.stop_gradient` 截断）；
- 用了离散操作：`tf.argmax`、`tf.round`、`tf.cast` 到整型、索引/embedding 的某些路径；
- loss 是在 tape 外算的；
- 对整型张量求导。

整型没有梯度，求导前要转成浮点：

```python
x = tf.cast(x, tf.float32)
```

官方文档把断开的原因归成四类，值得分别记住。

**用张量替换了变量。** `x = x + 1` 产生新的 `EagerTensor`，下一轮 tape 不再监视它；应改用 `x.assign_add(1)` 原地更新变量。

```python
x = tf.Variable(2.0)
with tf.GradientTape() as tape:
    y = x + 1
print(tape.gradient(y, x))   # 1.0

x = x + 1                    # 变成 Tensor
with tf.GradientTape() as tape:
    y = x + 1
print(tape.gradient(y, x))   # None
```

**在 TensorFlow 之外计算。** NumPy、Python 数学、`math` 模块等绕过了 tape；结果再转回 Tensor 时只是一个常量，梯度路径已经断掉。中间值要用 `tf.*` 运算。

**经过整数或字符串。** 整型/字符串不可微。`tf.constant(10)` 默认是 `int32`，watch 它会给出 dtype 警告并返回 `None`；显式写 `tf.constant(10.0)`，或先 `tf.cast`。TensorFlow 不会自动在类型间转换，实践中更常见的是直接抛类型错误。

**经过有状态对象。** 从有状态对象读值时，tape 只能看到当前状态，看不到状态的历史。典型例子是「先 `assign_add` 再读取」：读取点之前的更新不会进入反向图。`tf.data.Dataset` 的迭代器、`tf.queue` 同样会截断梯度。

```python
x0 = tf.Variable(3.0)
x1 = tf.Variable(0.0)

with tf.GradientTape() as tape:
    x1.assign_add(x0)   # 状态更新不被记录为可微路径
    y = x1 ** 2

print(tape.gradient(y, x0))   # None
```

需要 `x0` 的梯度时，把更新写成普通张量运算，或让 `x1` 保持为 tape 内的中间结果，而不是先写入变量再读。

## 没有注册梯度

「返回 None」和「没有梯度」是两件事：

- 算子被显式标记为不可微（如 `tf.argmax`、`tf.round`），或输出与输入之间没有连接 → 返回 `None`；
- 浮点算子压根没有注册梯度 → tape 抛 `LookupError`，而不是悄悄返回 `None`。

```python
image = tf.Variable([[[0.5, 0.0, 0.0]]])
delta = tf.Variable(0.1)

with tf.GradientTape() as tape:
    new_image = tf.image.adjust_contrast(image, delta)

tape.gradient(new_image, [image, delta])
# LookupError: gradient registry has no entry for: AdjustContrastv2
```

`tf.raw_ops` 文档会标注哪些底层算子有梯度。遇到这种情况，要么用其他算子重写，要么实现梯度并用 `tf.RegisterGradient` 注册（梯度注册表是全局的，修改要谨慎）。`tf.custom_gradient` 是更安全的局部方案，见[高级自动微分](advanced_autodiff.md)。

## 零而不是 None

如果下游代码不希望处理 `None`，可以让未连接的梯度返回零：

```python
x = tf.Variable([2., 2.])
y = tf.Variable(3.)

with tf.GradientTape() as tape:
    z = y ** 2

g = tape.gradient(z, x, unconnected_gradients=tf.UnconnectedGradients.ZERO)
# [0. 0.]
```

零的形状与 source 一致。它只改变「未连接」时的返回值，不会把真实断开的路径变成可微路径。

## 一次和多次求导

默认 tape 是非持久化的：调用一次 `gradient()` 后记录释放，再调用会报错。需要多次求导时：

```python
with tf.GradientTape(persistent=True) as tape:
    y = f(x)
g1 = tape.gradient(y, x)
g2 = tape.gradient(y, x)
del tape
```

持久化 tape 会占更多内存，用完手动 `del`。训练循环里通常每步新建 tape，不需要 persistent。

## 性能：tape 的成本

- 进入 tape 的运算有很小的额外开销；eager 下通常感觉不到，但仍应只把需要求导的代码放进 `with`，不要把整个训练循环或数据加载包进去。
- tape 为了反向传播会保留中间结果（包括输入和输出）。像 ReLU 这类算子不需要保存中间值，前向时会被剪枝；`persistent=True` 时不会丢弃任何东西，峰值内存更高。
- 训练步用非持久化 tape；确实需要多次求导才用 persistent，并在用完 `del tape`；推理、评估、指标计算放在 tape 外，或用 `stop_recording()`（见高级篇）。

## 非标量目标

`tape.gradient` 对标量 target 最自然。target 是向量时，默认对所有输出求和（等价于每个输出传 1 的权重）：

```text
grad = d(sum(y)) / dx
```

要指定输出权重（VJP），传 `output_gradients`：

```python
grad = tape.gradient(y, x, output_gradients=weights)
```

target 是多个张量（list/dict）时规则相同：返回的是「各 target 梯度之和」。

```python
x = tf.Variable(2.0)
with tf.GradientTape() as tape:
    y0 = x ** 2
    y1 = 1 / x

grad = tape.gradient({'y0': y0, 'y1': y1}, x)   # d(y0+y1)/dx = 4 - 0.25 = 3.75
```

如果 target 的每个元素只依赖对应的输入元素（逐元素运算），那么「和的梯度」正好给出每个元素的导数，不必构造 Jacobian。sigmoid、ReLU、逐元素乘法都属于这种情况；一旦元素之间发生混合（矩阵乘、reduce、BatchNorm），就需要 Jacobian，或用 `output_gradients` 指定每个输出的权重。

要逐个输出求导，用 `tape.jacobian` / `tape.batch_jacobian`，见 [高级自动微分](advanced_autodiff.md)。

## 和 tf.function 的关系

训练步常见写法：

```python
@tf.function
def train_step(x, y):
    with tf.GradientTape() as tape:
        logits = model(x, training=True)
        loss = loss_fn(y, logits)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss
```

发生的事：

- tracing 时，tape 和反向运算被记录进图；
- 执行时，前向、反向、更新一起跑；
- 变量在图外创建，图捕获的是句柄；
- 第一次调用 tracing 慢，之后复用。

在 `tf.function` 里不要用 `.numpy()` 读中间值；需要看梯度用 `tf.print`，或者临时切到 eager。

## 控制流和梯度

反向模式依赖「记录运算」：

- 每个可微算子都注册了梯度函数；
- tape 保存前向运算的引用，反向时调用对应的梯度函数；
- 控制流（`tf.cond` / `tf.while_loop`）也会被记录，反向沿实际执行的分支传播；
- 如果前向走了 `if` 的某个分支，梯度只经过那个分支。

AutoGraph 把 `tf.function` 里的 Python 控制流改写成图里的控制流（`tf.cond` / `tf.while_loop`），梯度才能穿过。若条件在 tracing 时已经是 Python 值，`if` 只会保留走过的那条路径，梯度也只对应那条路径；关闭 AutoGraph 后对张量条件做 Python `if` 通常会直接报错。

控制语句本身不可微：即使分支选择依赖 `x`，`tape.gradient(result, x)` 通常也是 `None`，因为 tape 只记录分支内实际执行的运算，不记录「比较」这个动作。优化器看不到控制流，只能看到被选中路径上的运算。

```python
x = tf.constant(1.0)
v0 = tf.Variable(2.0)
v1 = tf.Variable(2.0)

with tf.GradientTape() as tape:
    tape.watch(x)
    result = v0 if x > 0 else v1 ** 2

tape.gradient(result, [v0, v1])   # [1.0, None]
tape.gradient(result, x)          # None
```

## 常见坑

- **在 tape 外做前向**：梯度缺一段。
- **忘了 watch 普通张量**：返回 None。
- **用 `x = x + 1` 更新变量**：变量被替换成 Tensor，下一轮不再被监视；用 `assign_add`。
- **先 `assign_add` 再读变量**：状态更新截断梯度，读到的是新状态而不是可微历史。
- **依赖默认监视去覆盖不可训练变量或张量**：默认策略不覆盖它们，需要手动 `tape.watch()`；配合 `watch_accessed_variables=False` 可以只监视指定对象。
- **对 loss 做了 `tf.stop_gradient`**：梯度不会流过去。
- **用整型变量**：没有梯度。
- **多次调用非持久化 tape**：第二次报错。
- **把变量转成 NumPy 再算**：断了图，梯度不存在。
- **以为梯度一定非零**：离散操作本来就没有梯度。
- **把 `LookupError` 当成普通 None**：没有注册梯度的浮点算子会直接报错，需要重写或自定义梯度。
- **梯度爆炸/消失**：不是 tape 的问题，是网络/学习率/初始化；用裁剪、归一化、合适的初始化。

## 调试梯度

- 先确认 `grads` 不是 `None`；如果是，检查 watch 和计算是否在 tape 内，并打印 `tape.watched_variables()` 看实际监视对象。
- 打印梯度范数：`tf.linalg.global_norm(grads)`；NaN/Inf 通常意味着数值问题。`tf.debugging.check_numerics(g, 'grad')` 能在梯度出现 NaN/Inf 时直接失败并指出张量。
- 梯度裁剪：`tf.clip_by_global_norm`，在 `apply_gradients` 前做。
- 数值校验：对一个小函数用有限差分对照，确认自定义梯度写对。
- 怀疑 tape 行为时，切到 eager（`run_functions_eagerly(True)`）对照；再把出问题的层或运算缩小成最小复现。

## 掌握标准

1. 自动微分和符号求导、数值差分的区别。
2. `GradientTape` 的记录范围和 `tape.gradient` 的调用方式。
3. 变量和普通张量的 watch 规则；`watch_accessed_variables`、`watched_variables()` 的用途。
4. 梯度会是 `None` 的四类原因：变量被替换、计算离开 TensorFlow、整型/字符串、有状态对象。
5. 非标量/多 target 的默认行为，以及 `output_gradients` 的用途。
6. 一次/多次求导：persistent、`del tape`；tape 的内存成本来自哪里。
7. `sources` 的嵌套结构与返回梯度的对应关系；梯度形状与 source 一致。
8. 对模型求梯度：`trainable_variables` 与返回值一一对应。
9. 对中间结果求导的条件和用途。
10. 未注册梯度抛 `LookupError` 与返回 `None` 的区别；`unconnected_gradients=ZERO`。
11. 标准训练步中的 tape、loss、grads、`apply_gradients`。

### 应该理解

- 为什么反向模式适合神经网络。
- 为什么默认只监视可训练变量，以及这样设计对内存的意义。
- tape 记录的是运算，不是「值的来源」；有状态对象为什么截断梯度。
- 控制流如何影响梯度路径，为什么控制条件本身不可微。
- persistent tape 为什么峰值内存更高（不剪枝中间结果）。
- 为什么 `.numpy()` 会切断图。
- 梯度爆炸/消失与 tape 无关，是模型/训练问题。

### 知道即可

- `tf.nest` 的结构匹配规则；
- 梯度函数注册的内部结构，`tf.RegisterGradient` 与 `tf.raw_ops` 的梯度标注；
- VJP 的数学形式；
- 梯度检查的数值细节；
- 分布式/混合精度下的梯度缩放。

## 和 ESP32 路线的关系

- 训练在 PC 上用梯度；转 TFLite 后板端只做前向，没有 tape、没有梯度。
- 量化感知训练（QAT）会在训练图里插入 fake quant，用直通估计器（STE）让梯度穿过量化；那是进阶用法，基础训练用不到。
- 只在训练图里调用、且不在推理输出依赖路径上的算子，导出时会被剥离；如果自定义前向本身就在推理路径上，仍需 TFLite 支持或换成等价算子，梯度函数则不会进入推理图。

## 记住

tape 记录前向，反向按链式法则求导。
变量默认被监视；普通张量、不可训练变量、`Variable + Tensor` 得到的新 Tensor 要显式 watch 才能作为 source。
一次 tape 默认只求一次梯度，多次用 persistent；persistent 不剪枝中间结果，更费内存。
梯度流的是「计算路径」，不是「值的来源」；有状态读取会截断路径。
未连接返回 None，浮点算子没注册梯度则抛 LookupError。
中间结果也可以作为 source 求梯度。

官方页面：<https://www.tensorflow.org/guide/autodiff?hl=zh-cn>
