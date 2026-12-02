# 即刻执行（Eager execution）

[← 返回目录](README.md)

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
- **Keras 正常执行**：`model(x)` 就是逐层调用算子。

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

## eager 的代价

- **逐算子 Python 开销**：每个小运算都要从 Python 进一次 TF runtime；算子很多、单次计算很小时，调度开销会盖过计算。
- **没有整图优化**：常量折叠、算子融合、跨算子并行、全局内存规划，需要先有一张图。
- **部署需要图**：SavedModel、TFLite、TF Serving 的产物都是图；eager 代码不能直接部署到没有 Python 的环境。
- **Python 控制流不会被自动捕获**：数据相关的 `if` 导出时只会保留走过的那条；要进图必须写成 `tf.cond` / `tf.while_loop`。
- **设备同步**：`.numpy()`、打印 GPU 张量会触发同步和拷贝，训练循环里频繁做会很慢。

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

## 学完能做什么

### 必须能不看资料解释 / 写出来

1. eager 和 graph 的执行区别；为什么 TF2 默认 eager。
2. EagerTensor 和 Graph Tensor 的区别；`.numpy()` 为什么在 `tf.function` 里失败。
3. 为什么 eager 下 Python `if` / `for` 能直接工作，而图里需要 `tf.cond` / `tf.while_loop`。
4. `tf.function`、`run_eagerly`、`tf.executing_eagerly()` 各自的作用。
5. 什么时候用 eager，什么时候用 `tf.function`。

### 应该理解

- 逐算子 Python 调度的成本来自哪里。
- 为什么 eager 下能调试、图里要靠 `tf.print`。
- 为什么导出后的模型没有 Python 控制流。
- 为什么 `.numpy()` 在 GPU 上可能成为性能瓶颈。

### 知道即可

- `tf.device` 的设备放置细节；
- EagerTensor 的内存布局；
- XLA / `jit_compile` 的具体编译流程；
- TensorRT / libcupti 之类的环境警告。

## 和 ESP32 路线的关系

- 训练、调参、排查 shape/dtype：eager 最舒服。
- 模型导出、TFLite 转换、量化：走图。`TFLiteConverter` 会追踪 Keras 模型，得到一张推理图。
- 部署前要检查：模型里有没有依赖 Python 数值的 `if`、`.numpy()`、文件/网络操作；这些不会进入 `.tflite`。
- 训练循环里的 eager 习惯（每步 print、每步转 NumPy）要收敛，否则上板前会误以为模型行为一致。

## 记住

eager 是「现在就算」，图是「先描述再算」。
eager 负责开发体验，图负责性能与部署。
`tf.function` 不是另一个框架，而是把 eager 函数录成图的那道门。
写代码时可以 eager，交付前一定要知道哪些东西进了图。

官方页面：<https://www.tensorflow.org/guide/eager?hl=zh-cn>
