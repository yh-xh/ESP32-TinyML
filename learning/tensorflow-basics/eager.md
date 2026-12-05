# 即刻执行（Eager execution）

[← 返回目录](README.md)

[![即刻执行示意图](diagrams/eager.svg)](diagrams/eager.svg)

## 一句话

TensorFlow 2 的默认执行方式：每个 `tf.*` 运算在调用时立即执行，结果作为**具体的张量值**返回给 Python。Python 控制代码怎么走，TensorFlow 负责把每一条运算算出来。

## 先建立心智模型

模型本身始终是「前向函数 + 变量」。eager 和 graph 的区别不在模型，而在**执行的时机和方式**：

```text
eager：调用一个算子 → 立刻在设备上算 → 返回值
graph：先把算子记成图节点 → 之后整体执行 → 返回值
```

TensorFlow 2 默认走 eager，所以写起来像 NumPy；但它没有删掉图，只是把图的构建推迟到 `tf.function` 需要的时候。

## 它替代了什么

TensorFlow 1.x 的默认流程是：

```text
定义计算图 → Session.run(fetches, feed_dict) → 拿到结果
```

`y = tf.matmul(x, W)` 只是往图里加节点，`sess.run(y)` 才真正计算。调试时看到的是图结构，不是中间值。

TensorFlow 2 把这一层默认隐藏了：

- 没有 `Session`、没有 `Placeholder`；
- `tf.constant(2.0) * 3` 立刻得到 6.0；
- 每个运算返回 `EagerTensor`，可以直接 `.numpy()`、打印、参与 Python 控制流。

## 机制：一次调用发生了什么

`simple_module(tf.constant(5.0))` 在 eager 下大致经历：

1. Python 调用 `__call__`；
2. 里面的 `tf.matmul`、`+` 等算子被分派到设备（CPU / GPU）；
3. 每个算子立即执行，返回新的 `EagerTensor`；
4. 张量带着值、shape、dtype、device；
5. 结果返回 Python，可以继续 print、判断、循环。

几个直接后果：

- **有值**：`x.numpy()` 可以拿到真实数值。
- **不可变**：`x[0] = 5` 不成立；运算产生新张量。
- **设备放置**：`tf.device(...)` 可以指定；跨设备运算会触发拷贝。
- **自动微分**：`GradientTape` 记录实际发生的运算，再反向求梯度。
- **可直接观察**：print、调试器、`.numpy()` 检查中间张量不会中断 `GradientTape` 的记录；真正切断梯度的是把张量转成 Python 值后再参与后续计算。
- **Keras 正常执行**：`model(x)` 就是逐层调用算子。

### 和 NumPy 的互操作

eager 张量和 NumPy 数组可以互相转换，但边界处有拷贝：

```python
a = tf.constant([[1, 2], [3, 4]])
b = tf.add(a, 1)
np.multiply(a, b)   # NumPy 函数接受 tf.Tensor，内部先转成 ndarray
a.numpy()           # 设备 -> 主机拷贝
```

- `tf.*` 运算会把 Python 数值、列表、NumPy 数组自动转成张量；
- NumPy 函数作用于张量时，会先经 `__array__` 转成 ndarray，可能触发设备同步；
- 反过来把 NumPy 数组交给 `tf.constant` 也会拷贝。

数据在 Python/NumPy 和张量两个世界之间来回穿，是训练循环里容易被忽略的开销。广播、运算符重载（`a * b`）都按 TensorFlow 的规则走，不会因为操作数是 NumPy 数组就变成 NumPy 语义。

## EagerTensor 和 Graph Tensor

| 维度 | EagerTensor | Graph Tensor |
|---|---|---|
| 有没有值 | 有，真实数据 | 没有，只有符号 |
| 能不能 `.numpy()` | 可以 | 不行 |
| 能不能用于 Python `if` | 可以 | 不行（需要 AutoGraph / TF 控制流） |
| 生命周期 | 一次执行 | 图构建时的占位符 |
| 典型场景 | 调试、研究、自定义循环 | `tf.function`、SavedModel、TFLite |

这是理解很多报错的钥匙：

- 在 `tf.function` 里 `.numpy()` 失败，是因为拿到的是符号张量；
- `if tensor:` 失败，是因为符号张量的值在 tracing 时不存在；
- 图里能跑的代码必须只用 TF 运算和 TF 控制流。

## eager 和 graph 对比

| 维度 | eager | graph（`tf.function`） |
|---|---|---|
| 执行时机 | 调用时立即执行 | 先建图，之后整体执行 |
| Python 参与 | 每个算子都要经过 Python | 图执行时不需要 Python |
| 调试 | 直观，print/断点/异常栈 | 需要 `tf.print`、切 eager、看图 |
| 控制流 | 原生 Python | AutoGraph 转 `tf.cond` / `tf.while_loop`，或在 tracing 时定死 |
| 优化 | 局部优化为主 | 常量折叠、CSE、并行、算子融合、设备放置 |
| 部署 | 需要先 trace/export | 图可序列化，SavedModel/TFLite 直接消费 |
| 适合 | 开发、调试、研究、自定义逻辑 | 训练步、推理、性能敏感、部署 |

两者不是二选一，而是同一套 TensorFlow 的两层。

## eager 的优势

- **调试直观**：报错就是当前这一行的 Python traceback，栈里能看到具体值。
- **控制流自然**：依赖数值的条件直接用 Python `if` / `for`。
- **和 NumPy 贴近**：NumPy 数组可以直接参与运算，结果能转回 NumPy。
- **交互式开发**：改一行、跑一次、立刻看到结果。
- **自定义逻辑**：数据相关的分支、动态循环、Python 侧日志和检查，eager 下最省事。

## eager 下的训练与调试

官方 eager 指南的重心不是「eager 对比 graph」，而是 eager 下完整的训练路径：用 `GradientTape` 求梯度，用变量、检查点和指标保存状态，用摘要做观测，用自定义梯度处理特殊导数。

### GradientTape：把这一次执行变成梯度

`tf.GradientTape` 在 `with` 块里记录实际执行的前向运算，出块后对指定输入反向求导：

```python
w = tf.Variable([[1.0]])
with tf.GradientTape() as tape:
    loss = w * w
grad = tape.gradient(loss, w)   # [[2.]]
```

机制和边界：

- **变量自动被监视**：`tf.Variable` 不需要 `tape.watch`；普通 `tf.Tensor` 必须显式 `tape.watch(x)`，否则 `gradient` 返回 `None`。
- **默认一条 tape 一次梯度**：再次调用 `gradient` 会抛运行时错误；确实要对同一段前向求多个梯度时用 `tf.GradientTape(persistent=True)`，并在用完后释放。
- **记录的是本次真正执行的运算**：eager 下前向可以走不同分支、跑不同循环次数，tape 只记录实际跑过的算子，所以动态模型（例如依赖张量值的回溯线搜索）天然可微。
- **训练循环的顺序**：tape 内算 loss，出块后 `tape.gradient`，再在 tape 外 `optimizer.apply_gradients(zip(grads, variables))`；参数更新本身不应该被记进 tape。
- **梯度为 `None`**：说明该变量没参与前向，或梯度源不是被监视的张量；优化器会跳过 `None`，但这通常意味着代码有问题。
- **先直调模型再封装**：eager 下可以 `model(images, training=True)` 直接看 logits 和 shape；`tf.debugging.assert_equal` 这类断言在 eager 和图里都有效，适合放在训练步里做形状检查。

### 变量、检查点和指标

eager 训练的状态都挂在 Python 对象上：

| 载体 | 管什么 | 常用 API |
|---|---|---|
| `tf.Variable` | 参数、步数等可变值 | `assign`、`assign_add` |
| `tf.keras.Model` / `Layer` | 变量 + `call` 的封装 | `save_weights` / `load_weights` |
| `tf.train.Checkpoint` | 模型、优化器、步数的完整训练状态 | `save` / `restore` |
| `tf.keras.metrics.*` | 跨 batch 累积的指标状态 | 调用即更新、`result()`、`reset_state()` |

- **变量生命周期**：`tf.Variable` 跟着 Python 对象走，最后一个引用消失后才释放；需要长期保存的状态要挂在 model 或 checkpoint 上。
- **检查点恢复有延迟**：`restore` 可以先于变量创建；之后创建的变量会自动恢复。没报错不等于恢复完整，用 `assert_consumed()` 确认全部匹配，或用 `expect_partial()` 明确表示允许部分加载。
- **指标是有状态对象**：`m = tf.keras.metrics.Mean()`，`m(0)`、`m(5)` 是更新，`m.result()` 读当前值；它不会因为调用一次就清零，也不会像普通函数那样直接返回本次输入的结果。
- **TensorBoard**：`writer = tf.summary.create_file_writer(logdir)`，在 `with writer.as_default():` 里写 `tf.summary.scalar("loss", loss, step=step)`；TensorBoard 读的是生成的事件文件，不是 Python 里的变量。写摘要不必每步一次，按观测粒度决定频率。

### 自定义梯度

`@tf.custom_gradient` 让前向函数同时返回输出和梯度函数，用来修正数值不稳定或实现特殊导数：

```python
@tf.custom_gradient
def log1pexp(x):
    e = tf.exp(x)
    def grad(dy):
        return dy * (1 - 1 / (1 + e))
    return tf.math.log(1 + e), grad
```

- 朴素写法 `log(1 + exp(x))` 在 `x` 很大时 `exp(x)` 溢出，梯度变成 `nan`；上面的梯度复用前向算出的 `e`，既稳定又省一次 `exp`。
- 梯度函数返回列表，元素与输入一一对应；不可导的输入返回 `None`。
- 它只改反向传播，前向必须仍然正确；梯度写错通常不报错，只表现为训练不收敛。
- 量化感知训练（QAT）里的直通估计器（STE）就是这一类：前向做取整/量化，反向把梯度原样传回去。TFLite 的 QAT 流程依赖这种写法；纯训练后量化不涉及梯度。

## eager 的代价

- **逐算子 Python 开销**：每个小运算都要从 Python 进一次 TF runtime；算子很多、单次计算很小时，调度开销会盖过计算。
- **没有整图优化**：常量折叠、算子融合、跨算子并行、全局内存规划，需要先有一张图。
- **部署需要图**：SavedModel、TFLite、TF Serving 的产物都是图；eager 代码不能直接部署到没有 Python 的环境。
- **Python 控制流不会被自动捕获**：数据相关的 `if` 导出时只会保留走过的那条；要进图必须写成 `tf.cond` / `tf.while_loop`。
- **设备同步**：`.numpy()`、打印 GPU 张量会触发同步和拷贝，训练循环里频繁做会很慢。

### 性能怎么量

eager 的基准测试有三个容易漏掉的点：

- **预热**：第一次 GPU 运算包含初始化和上下文建立，先跑一次再计时。
- **同步**：GPU 运算异步入队，计时必须包含 `.numpy()`（或等价的同步），否则只量到「入队时间」，不是真实完成时间。
- **设备放置**：`tf.device("/GPU:0")` / `tf.device("/CPU:0")` 控制位置；`Tensor.gpu()` / `Tensor.cpu()` 官方已标注弃用（新版本可能移除），改用 `tf.identity` 配合 `tf.device` 表达拷贝。

官方基准的结论比「eager 慢」更细：大算子为主的模型（如 GPU 上的 ResNet50），eager 与 `tf.function` 接近；大量小算子的模型差距才明显。不要拿单个小算子的微基准给整个模型下结论。

官方页面基于较新的 TensorFlow 版本；其中优化器内部 `_update_step_xla` 的 retracing 警告在 2.15 上不一定原样出现，但处理思路相同：避免在循环里定义 `@tf.function`、保持输入形状稳定、传张量而不是 Python 对象，必要时用 `reduce_retracing=True`。

## eager 和 graph 的边界怎么划

- 默认顶层是 eager；
- `@tf.function` 在首次调用时把函数追踪成图；
- Keras 的 `fit` 内部把训练步包进 `tf.function`；
- 纯 eager 调试：`model.fit(..., run_eagerly=True)`，或全局 `tf.config.run_functions_eagerly(True)`；
- 判断当前模式：`tf.executing_eagerly()`；在 `@tf.function` 内部是 `False`。

常见做法：

```text
数据加载、日志、回调、早停：Python / eager
训练步、推理函数、导出：tf.function / graph
```

## 常见误区

- **「eager 就是没有图」**：Keras 和 `tf.function` 内部依然建图；只是默认执行路径是 eager。
- **「eager 一定慢」**：大算子、GPU 计算里 Python 调度占比很小；难受的是大量小算子。
- **「eager 下不能导出」**：可以导出，但导出的是追踪出来的图，不是你的 Python 源码。
- **「`.numpy()` 是零成本视图」**：它把设备上的值拷回主机内存，GPU 张量尤其明显。
- **「Python `if` 会在端侧执行」**：导出后没有 Python；条件必须变成图里的控制流，或者在 tracing 时定死。
- **「eager 和 tf.function 的行为一定一致」**：Python 副作用、控制流、异常处理在两种模式下可能不同。
- **「GradientTape 可以反复求梯度」**：默认不行，第二次调用直接报错；需要 `persistent=True`。
- **「检查点没报错就是恢复完整」**：延迟创建的变量可能没被匹配上，用 `assert_consumed()` 检查。
- **「自定义梯度可以随便改导数」**：前向仍须正确；错梯度不报错，只会把训练带偏。
- **「eager 支持所有算子」**：官方只说支持大部分；遇到没有 eager kernel 的运算会在调用时失败，只能回到图模式或换实现。

## 掌握标准

1. eager 和 graph 的执行区别；为什么 TF2 默认 eager。
2. EagerTensor 和 Graph Tensor 的区别；`.numpy()` 为什么在 `tf.function` 里失败。
3. 为什么 eager 下 Python `if` / `for` 能直接工作，而图里需要 `tf.cond` / `tf.while_loop`。
4. `tf.function`、`run_eagerly`、`tf.executing_eagerly()` 各自的作用。
5. 什么时候用 eager，什么时候用 `tf.function`。
6. `GradientTape` 的记录机制；变量为什么自动被监视、普通张量为什么要 `watch`；一条 tape 为什么默认只能求一次梯度。
7. eager 训练循环的顺序；变量生命周期；检查点延迟恢复和 `assert_consumed()` 的含义。
8. 怎么正确测量 eager 性能：预热、同步、设备放置；为什么不能拿小算子微基准推断整个模型。

### 应该理解

- 逐算子 Python 调度的成本来自哪里。
- 为什么 eager 下能调试、图里要靠 `tf.print`。
- 为什么导出后的模型没有 Python 控制流。
- 为什么 `.numpy()` 在 GPU 上可能成为性能瓶颈。
- NumPy 与张量互转时的拷贝和同步成本。
- Keras 指标对象为什么需要 `result()` / `reset_state()`，而不是直接返回值。
- TensorBoard 的写入路径：summary writer → 事件文件 → TensorBoard。
- `@tf.custom_gradient` 为什么能同时解决数值稳定和重复计算。
- 优化器内部可能包着 `tf.function`，什么写法会加剧 retracing。

### 知道即可

- `tf.device` 的设备放置细节；
- EagerTensor 的内存布局；
- `persistent=True` 的 tape 内部实现；
- `tf.train.Checkpoint` 的文件格式与分片；
- XLA / `jit_compile` 的具体编译流程；
- TensorRT / libcupti 之类的环境警告。

## 和 ESP32 路线的关系

- 训练、调参、排查 shape/dtype：eager 最舒服。
- 模型导出、TFLite 转换、量化：走图。`TFLiteConverter` 会追踪 Keras 模型，得到一张推理图。
- 部署前要检查：模型里有没有依赖 Python 数值的 `if`、`.numpy()`、文件/网络操作；这些不会进入 `.tflite`。
- 量化感知训练里的直通估计器（`@tf.custom_gradient`）只服务于反向传播；转换后的 `.tflite` 里没有梯度节点。
- `tf.train.Checkpoint` 保存的是训练状态，用于续训和评估；它不是部署产物，别把检查点当成模型文件。
- 训练循环里的 eager 习惯（每步 print、每步转 NumPy、每步建 writer）要收敛，否则上板前会误以为模型行为一致。

## 记住

eager 是「现在就算」，图是「先描述再算」。
eager 负责开发体验，图负责性能与部署。
`tf.function` 不是另一个框架，而是把 eager 函数录成图的那道门。
`GradientTape` 记录的是「这一次实际跑了什么」，所以 eager 的动态控制流也能求导。
写代码时可以 eager，交付前一定要知道哪些东西进了图。

官方页面：<https://www.tensorflow.org/guide/eager?hl=zh-cn>
