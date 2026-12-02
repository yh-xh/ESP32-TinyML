# 自动微分（Automatic differentiation）

[← 返回目录](README.md)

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

`target` 通常是标量 loss；`sources` 是要对谁求导，通常是一组变量。

## tape 监视什么

| 值 | 是否自动监视 | 说明 |
|---|---|---|
| `tf.Variable` | 是 | 训练参数默认被记录 |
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

## 非标量目标

`tape.gradient` 对标量 target 最自然。target 是向量时，默认对所有输出求和（等价于每个输出传 1 的权重）：

```text
grad = d(sum(y)) / dx
```

要指定输出权重（VJP），传 `output_gradients`：

```python
grad = tape.gradient(y, x, output_gradients=weights)
```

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

AutoGraph 把 Python 控制流改写成图里的控制流，梯度才能穿过。依赖张量值的 Python `if` 在 tracing 时定死，梯度也只对应走过的路径。

## 常见坑

- **在 tape 外做前向**：梯度缺一段。
- **忘了 watch 普通张量**：返回 None。
- **对 loss 做了 `tf.stop_gradient`**：梯度不会流过去。
- **用整型变量**：没有梯度。
- **多次调用非持久化 tape**：第二次报错。
- **把变量转成 NumPy 再算**：断了图，梯度不存在。
- **以为梯度一定非零**：离散操作本来就没有梯度。
- **梯度爆炸/消失**：不是 tape 的问题，是网络/学习率/初始化；用裁剪、归一化、合适的初始化。

## 调试梯度

- 先确认 `grads` 不是 `None`；如果是，检查 watch 和计算是否在 tape 内。
- 打印梯度范数：`tf.linalg.global_norm(grads)`；NaN/Inf 通常意味着数值问题。
- 梯度裁剪：`tf.clip_by_global_norm`，在 `apply_gradients` 前做。
- 数值校验：对一个小函数用有限差分对照，确认自定义梯度写对。
- 怀疑 tape 行为时，切到 eager（`run_functions_eagerly(True)`）对照。

## 学完能做什么

### 必须能不看资料解释 / 写出来

1. 自动微分和符号求导、数值差分的区别。
2. `GradientTape` 的记录范围和 `tape.gradient` 的调用方式。
3. 变量和普通张量的 watch 规则；为什么梯度会是 `None`。
4. 非标量 target 的默认行为，以及 `output_gradients` 的用途。
5. 一次/多次求导：persistent、`del tape`。
6. 标准训练步中的 tape、loss、grads、`apply_gradients`。

### 应该理解

- 为什么反向模式适合神经网络。
- tape 记录的是运算，不是「值的来源」。
- 控制流如何影响梯度路径。
- 为什么 `.numpy()` 会切断图。
- 梯度爆炸/消失与 tape 无关，是模型/训练问题。

### 知道即可

- 梯度函数注册的内部结构；
- VJP 的数学形式；
- 梯度检查的数值细节；
- 分布式/混合精度下的梯度缩放。

## 和 ESP32 路线的关系

- 训练在 PC 上用梯度；转 TFLite 后板端只做前向，没有 tape、没有梯度。
- 量化感知训练（QAT）会在训练图里插入 fake quant，用直通估计器（STE）让梯度穿过量化；那是进阶用法，基础训练用不到。
- 如果模型里有自定义梯度/TFLite 不支持的训练期算子，通常只存在于训练图，推理图会被剥离。

## 记住

tape 记录前向，反向按链式法则求导。
变量默认被监视，普通张量要 watch。
一次 tape 默认只求一次梯度，多次用 persistent。
梯度流的是「计算路径」，不是「值的来源」。

官方页面：<https://www.tensorflow.org/guide/autodiff?hl=zh-cn>
