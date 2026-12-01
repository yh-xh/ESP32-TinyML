# 即刻执行（Eager execution）

[← 返回目录](README.md)

## 一句话

TensorFlow 2 的默认执行方式：每个 `tf.*` 运算在调用时立即执行，结果作为**具体的张量值**返回给 Python。Python 控制代码怎么走，TensorFlow 负责把每一条运算算出来。

## 它替代了什么

TensorFlow 1.x 的默认模型是「先定义图，再开 Session 执行」：

```text
定义计算图 → Session.run(fetches, feed_dict) → 拿到结果
```

图和值是分离的。你写 `y = tf.matmul(x, W)` 时并没有算，只是在图里加了一个节点；要等 `sess.run(y)` 才真正计算。调试时看到的是图的结构，不是中间值。

TensorFlow 2 把这一层默认隐藏了。没有 `Session`，没有 `Placeholder`；`tf.constant(2.0) * 3` 立刻得到 6.0。图并没有消失，只是变成了 `tf.function` 按需生成的内部表示。

## 它是怎么执行的

- 每次调用 `tf.*`，Python 层会把运算分派给对应设备（CPU / GPU）上的 kernel。
- 返回的是 `EagerTensor`，里面装着真实的数值、shape、dtype 和所在设备。
- Python 拿到的是值，不是符号。所以可以 `print(x)`、`x.numpy()`、`if x > 0:`、`for i in range(...)`。
- 张量一旦创建就不可变；每个运算分配新结果，不原地改。
- 设备放置可以用 `tf.device(...)` 指定；跨设备运算会触发数据拷贝。
- `tf.GradientTape` 在 eager 下也能工作：它围观实际发生的运算，记录前向，再反向求梯度。

## 一个关键区别：EagerTensor 和 Graph Tensor

eager 下的张量有值：

```python
x = tf.constant([1.0, 2.0])
x.numpy()          # array([1., 2.], dtype=float32)
```

图里的张量是符号，只有 dtype/shape，没有值。在 `tf.function` 内部 tracing 时，`.numpy()` 会失败，原因就在这里。

同一段代码可以既在 eager 下跑、又被 `tf.function` 追踪；但一旦进入图，Python 能做的事就受限制了。理解 eager，主要是理解这条边界。

## eager 的优势

- **调试直观**：报错就是当前这一行的 Python traceback，栈里能看到具体值；`print`、断点、`pdb` 都能用。
- **控制流自然**：依赖数值的条件直接用 Python `if` / `for`，不需要先想 `tf.cond`。
- **和 NumPy 贴近**：NumPy 数组可以直接参与运算，结果能转回 NumPy；研究和小实验的摩擦很低。
- **交互式开发**：改一行、跑一次、立刻看到结果，适合探索数据和模型。
- **自定义逻辑**：数据相关的分支、动态循环、Python 侧的日志和检查，在 eager 下最省事。

## eager 的代价

- **逐算子 Python 开销**：每个小运算都要从 Python 进一次 TF runtime。算子很多、单次计算很小时，调度开销会盖过计算本身。
- **没有整图优化**：常量折叠、算子融合、跨算子并行、全局内存规划，这些需要先有一张图。纯 eager 只能做局部优化。
- **部署需要图**：SavedModel、TFLite、TF Serving 的产物都是图。eager 代码不能直接部署到没有 Python 的环境，要先 trace/export。
- **Python 控制流不会被自动捕获**：`if` 根据具体值走哪条路，导出时只会保留走过的那条；数据相关的分支要写成 `tf.cond` / `tf.while_loop` 才能进图。
- **设备同步**：`.numpy()`、`print` 一个 GPU 张量会触发同步和拷贝，在训练循环里频繁做会很慢。

## eager 和 graph 不是二选一

TensorFlow 2 是混合模式：

- 默认顶层是 eager；
- `@tf.function` 在首次调用时把函数追踪成图；
- Keras 的 `fit` 内部把训练步包进 `tf.function`；
- 需要纯 eager 调试时，可以 `model.fit(..., run_eagerly=True)`，或者全局 `tf.config.run_functions_eagerly(True)`。

几个判断点：

- `tf.executing_eagerly()`：当前是否 eager；在 `@tf.function` 内部是 `False`。
- `model.run_eagerly`：Keras 模型是否强制 eager 训练。
- 训练循环里，通常让数据加载、日志、回调留在 Python，把 `train_step` 包进 `tf.function`。

## 常见误解

- **「eager 就是没有图」**：Keras 和 `tf.function` 内部依然建图；只是默认执行路径是 eager。
- **「eager 一定慢」**：大算子、GPU 上的计算，Python 调度占比很小；真正难受的是大量小算子。
- **「eager 下不能导出」**：可以导出，但导出的是追踪出来的图，不是你的 Python 源码。eager-only 的写法会在追踪时失败或被固化。
- **「`.numpy()` 是零成本视图」**：它把设备上的值拷回主机内存，GPU 张量尤其明显。
- **「Python `if` 会在端侧执行」**：导出后没有 Python；条件必须变成图里的控制流，或者在 tracing 时定死。

## 和 ESP32 路线的关系

- 训练、调参、排查 shape/dtype：eager 最舒服。
- 模型导出、TFLite 转换、量化：走图。`TFLiteConverter` 会追踪 Keras 模型，得到一张推理图。
- 部署前要检查：模型里有没有依赖 Python 数值的 `if`、`.numpy()`、文件/网络操作；这些不会进入 `.tflite`。
- 训练循环里的 eager 习惯（每步 print、每步转 NumPy）要收敛，否则上板前会误以为模型行为一致。

## 记住

eager 是「现在就算」，图是「先描述再算」。
eager 负责开发体验，图负责性能与部署。
`tf.function` 不是另一个框架，而是把 eager 函数录成图的那道门。

官方页面：<https://www.tensorflow.org/guide/eager?hl=zh-cn>
