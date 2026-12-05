# 图和函数简介（Graphs and functions）

[← 返回目录](README.md)

[![图与 tf.function示意图](diagrams/intro_to_graphs.svg)](diagrams/intro_to_graphs.svg)

## 一句话

计算图是一份「怎么算」的静态说明书：节点是运算，边是张量。`tf.function` 把 Python 函数在第一次调用时追踪（tracing）成图，之后复用图执行，不再跑 Python。

## 先建立心智模型

把执行过程想成两层：

```text
Python 层：定义计算、控制流程、处理数据
图执行层：TF runtime 按图调度算子、读写变量、使用设备
```

eager 是「Python 每调用一个算子，执行层立刻算一个」；graph 是「先在 Python 层把整张图描述出来，再交给执行层整体跑」。

`tf.function` 就是这两层之间的转换器。

## 图到底是什么

一张 `tf.Graph` 主要包含：

- `tf.Operation` 节点：矩阵乘、加法、卷积、赋值……
- `tf.Tensor` 边：节点之间流动的数据；
- 函数库：`tf.cond` / `tf.while_loop` 的分支、嵌套函数等子图；
- 捕获：变量句柄、外部资源。

图在 `tf.Graph` 上下文里定义；构建完成后它是一份自包含的数据结构，可以序列化、保存、加载、在没有 Python 的环境里执行。SavedModel 和 `.tflite` 的核心都是图。TensorBoard 的 graph 面板画的就是这些 `tf.Operation` 和 `tf.Tensor`。

TensorFlow 2 里不需要 `Placeholder` 和 `Session`：`tf.function` 负责从 Python 函数生成图，执行由图运行时接管。

## 为什么需要图

eager 是「Python 逐行调用算子」，好处是直观，代价是：

- 每个小算子都要经过 Python 调度；
- 没有全局视角，无法跨算子做常量折叠、算子融合、并行调度；
- 不能脱离 Python 部署。

图把「描述计算」和「执行计算」分开，于是可以：

- **整图优化**：常量折叠、公共子表达式消除、死代码消除、算子融合、内存规划；
- **并行与设备放置**：独立子图分到多线程/多设备；
- **脱离 Python**：SavedModel、TF Serving、TFLite、TFLM 都消费图；
- **跨语言/跨进程**：图是序列化格式，不依赖定义它的 Python 代码。

## eager 和 graph 对比

| 维度 | eager | graph（`tf.function`） |
|---|---|---|
| 执行时机 | 调用时立即执行 | 先建图，之后整体执行 |
| Python 参与 | 每个算子都要经过 Python | 图执行时不需要 Python |
| 调试 | 直观，print/断点/异常栈 | 需要 `tf.print`、切 eager、看图 |
| 控制流 | 原生 Python | AutoGraph 转 `tf.cond` / `tf.while_loop` |
| 优化 | 局部优化为主 | 常量折叠、CSE、并行、融合、设备放置 |
| 部署 | 需要先 trace/export | 图可序列化，SavedModel/TFLite 直接消费 |
| 适合 | 开发、调试、研究 | 训练步、推理、性能敏感、部署 |

两者不是二选一。Keras 的 `fit` 内部就是「Python 循环 + `tf.function(train_step)`」。

## tf.function 的生命周期

`@tf.function` 装饰函数时，返回的是一个包装器（`PolymorphicFunction`），**不会立刻建图**。

第一次用某种输入调用时：

1. 计算输入的签名（dtype、shape、结构、Python 字面量）；
2. 新建一张 `FuncGraph`；
3. 真正执行一遍 Python 函数体（tracing）；
4. 把执行中遇到的每个 `tf.*` 运算记录成图节点；
5. 产出「图 + 输入输出规格 + 捕获」的 `ConcreteFunction`，存入缓存；
6. 执行这张图，返回结果。

之后同签名的调用直接执行图，Python 函数体不再运行。新签名才会 tracing 新图。

`tf.function(fn)` 直接调用和 `@tf.function` 装饰等价，返回的都是 `PolymorphicFunction` 包装器。

### 装饰器覆盖被调用的函数

`@tf.function` 不只追踪函数体本身，也追踪 tracing 期间它调用到的普通 Python 函数：

```python
def inner(x):
    return tf.matmul(x, x) + 1.0

@tf.function
def outer(x):
    return inner(x)
```

`inner` 里的算子会直接进入同一张 `FuncGraph`。把逻辑拆成辅助函数不会漏掉图捕获，但辅助函数里的 Python 副作用同样只在 tracing 时发生。

## 签名和多态

签名描述的是**输入规格**，不是这一次的数值；它的类型是 `tf.types.experimental.FunctionType`，`ConcreteFunction` 靠它选择已有的图：

| 参数类型 | 签名记录什么 | 值变化会重录吗 |
|---|---|---|
| Tensor | dtype + shape（以及 sparse/ragged 结构） | 不会；dtype/shape 变才会 |
| Python 值 | 值本身（如 `Literal[5]`） | 会 |
| 容器 | 结构递归描述 | 元素值变可能重录 |

既不是张量、也不能转成张量的 Python 对象，会按对象身份（`id()`）进入签名；每次新建对象都可能触发重录。

一个 `tf.function` 可以持有多张图，对应多种签名。这就是官方说的「多态」：同一个调用入口，按参数规格选择不同的具体实现。它和面向对象的子类型多态不是同一种，更接近函数重载；实现不是手写的，而是 tracing 自动生成的。

几个对象的关系值得分清：

| 对象 | 是什么 | 谁持有 |
|---|---|---|
| `tf.types.experimental.PolymorphicFunction` | 用户拿到的可调用包装器 | 一个 `tf.function` |
| `ConcreteFunction` | 某个签名的图 + 输入输出规格 + 捕获 | 包装器持有多个 |
| `tf.Graph` | `ConcreteFunction` 包着的数据结构 | 每个具体函数一张 |

`pretty_printed_concrete_signatures()` 会按签名列出每个 `ConcreteFunction` 的 Input Parameters、Output Type 和 Captures。`ConcreteFunction` 不只记录输入规格，也带着返回类型和 shape 的信息。

同一函数的调用参数在签名上可能落成完全不同的类别：Python 列表 `[1, -1]` 记成 `List[Literal[1], Literal[-1]]`，换值就重录；`tf.constant([3., -3.])` 记成 `TensorSpec(shape=(2,), dtype=float32)`，换数值不重录。

## tracing 时到底发生了什么

- Python 语句真的执行：`print`、list 操作、Python 的 `if` / `for`、文件读写都只在 tracing 时发生。
- TF 运算不计算真实结果，只往图里加节点。
- Tensor 参数变成符号占位符，没有值；`.numpy()`、`int(tensor)` 会失败。
- Python 数值/字符串保持 Python 对象；参与 TF 运算时被固化成常量。
- 条件是 Tensor 的 `if` / `for` 会被 AutoGraph 改写成 `tf.cond` / `tf.while_loop`，进入图。
- 条件是 Python 值的 `if` / `for` 在 tracing 时定死，换值可能重录。

这解释了最常见的一类「为什么和预期不一样」：print 只打一次、Python 计数器不增长、数据相关的分支不生效、随机数每次一样。

```python
@tf.function
def f(x):
    print("Tracing!")
    return x * x + 2

f(tf.constant(2)); f(tf.constant(3))   # 同签名，只 tracing 一次
f(2); f(3)                             # Python 值各触发一次 tracing
```

### AutoGraph 和看图

`tf.function` 用 AutoGraph（`tf.autograph`）把 Python 的 `if` / `for` / `break` / `return` 改写成图里的控制流（`tf.cond` / `tf.while_loop`）。两个观察工具：

- `tf.autograph.to_code(fn)`：看改写后的 Python 代码，理解控制流变成了什么；
- `fn.get_concrete_function(...).graph.as_graph_def()`：看真正的图定义，节点多、可读性差，日常不用逐行读。

知道「Python 控制流被改写、不是被丢弃」就够了；真正影响行为的是签名和 tracing 时机。

## 变量、捕获和副作用

- 变量在函数外创建，函数内只更新；图捕获的是变量句柄，值变化不重录。
- 普通 Python 全局变量被当作常量固化，改外部变量不会影响已录好的图。
- 文件写入、网络请求、Python 随机数都只在 tracing 时发生；要每次执行都发生的，用 `tf.print` / TF 运算 / `tf.random`。
- 图是「非严格执行」：只算能产生可观察效果的运算；没被用到的节点可能被剪掉。
- 因此不能依赖「写出来的代码一定执行」来触发异常或副作用。

### 非严格执行（non-strict execution）

图执行只计算能产生**可观察效果**的运算：

- 函数返回值；
- 有文档保证的副作用：`tf.print`、`tf.debugging` 断言；
- `tf.Variable` 的修改。

运行时错误检查不属于可观察效果。一个返回值用不到的 `tf.gather(x, [1])` 在 eager 下会越界报 `InvalidArgumentError`，在图里可能被直接剪掉，错误永远不会出现。调试图时如果某个异常「消失」了，先确认产生它的运算是否真的被需要。

## 执行和优化

图执行时，TF runtime 会按依赖顺序调度节点，可能：

- 把常量折叠成更少的节点；
- 消除重复子表达式；
- 把独立分支并行；
- 把相邻算子融合（XLA / Grappler）；
- 决定每个节点放在 CPU 还是 GPU。

`tf.function(jit_compile=True)` 会走 XLA 编译，对控制流多、小张量多的代码收益更明显；普通训练不一定需要。

### 图能快多少

官方示例用 `timeit` 对比同一个函数（每次调用循环 100 次 10×10 矩阵乘，共调用 1000 次）：eager 约 4.4 秒，图执行约 0.8 秒（示例值，换机器会变）。差距来自 Python 逐算子调度，运算本身很小。

结论有三条：

- 图执行消掉的是 Python 调度开销，不是计算开销；大算子占比高时收益小。
- 建图本身有成本。小函数可能「建图比执行还贵」，收益靠后续多次执行摊薄；大模型训练前几步变慢是 tracing 的正常现象。
- 如果性能异常差，先检查是不是在意外重录，而不是先怀疑图优化不够。

## 重新 tracing（retracing）

以下情况会产生新图：

- 新的 dtype / shape / 结构；
- 新的 Python 参数值；
- 在函数里把 Tensor 当 Python 值读（`.numpy()` 等）导致 trace 依赖具体值；
- 分布式策略、设备上下文变化。

代价：

- 第一次 tracing 有开销，训练第一步慢是正常的；
- 新签名反复出现会反复 tracing，训练会明显变慢；
- 每张图都占内存。

控制手段：

- 用 Tensor 传每步变化的量，Python 值只传配置；
- `input_signature` 把 shape 标成 `None`，避免 batch 大小变化重录；
- `tf.function(reduce_retracing=True)` 让形状在多次 tracing 后泛化；
- 监控 tracing 次数：函数里放 `print("Tracing!")`，或看 `pretty_printed_concrete_signatures()`。

## 调试和观察

- `tf.config.run_functions_eagerly(True)`：让 `tf.function` 退化为逐行执行，用来对比行为；用完关掉。
- `tf.print`：在图内打印张量值，每次执行都会输出。
- `get_concrete_function(...)`：取某个签名的具体函数，查看 `.graph`、`.function_type`、捕获。
- TensorBoard 的 graph 面板：可视化图结构；不需要读懂 graph def 的每个节点。
- `experimental_get_tracing_count()`：看已经 tracing 了多少次。

## 写图友好代码的几条准则

- **早对比、常对比**：用 `tf.config.run_functions_eagerly(True/False)` 在 eager 和图之间切换，定位行为分叉发生在哪一步。
- **变量在外创建，在内更新**：`tf.Variable`、Keras layer/model/optimizer 都属于这一类；在 `tf.function` 里创建变量通常会在第二次 trace 时报错，或产生只在首次 trace 生效的变量。
- **少依赖外部 Python 变量**：除 `tf.Variable` 和 Keras 对象外，自由变量、全局变量会被固化成常量。
- **输入优先用张量**：Python 标量、列表、dict 也能传，但它们的值进入签名，容易触发重录。
- **把计算尽量放进一个 `tf.function`**：整个训练步甚至整个训练循环包进去，收益最大；不要给每个小函数都贴装饰器，tracing 开销会分散且难管理。

## 常见误解

- **「装饰器一用就建图」**：不，首次调用才 tracing；不调用就没有图。
- **「一个 tf.function 只有一张图」**：每个签名一张，多个签名多张。
- **「Python 值也会变成占位符」**：不会，值被固化；要动态就传 Tensor。
- **「Tensor 的值会影响签名」**：正常写法下不会，dtype/shape 才会；Python 值才按值区分。
- **「图里 print 每次都会执行」**：普通 print 只在 tracing 时；用 `tf.print`。
- **「图里创建变量没问题」**：变量必须在外创建。
- **「重录是 bug」**：是机制；但频繁重录是性能问题。
- **「图只会执行写出来的代码」**：非严格执行，没用到的节点可能被剪掉。
- **「tf.function 只追踪函数本身」**：调用链上的普通 Python 函数也会被收进同一张图。
- **「Python 列表和 Tensor 参数一样」**：列表按 `Literal` 记录，换值就重录；Tensor 按 dtype/shape 记录。
- **「必须读懂 graph def」**：不需要；看签名、tracing 计数和 TensorBoard 更有效。

## 掌握标准

1. 图是什么：节点、边、函数库、捕获。
2. eager 和 graph 的差异，以及为什么需要图。
3. `tf.function` 的 tracing 生命周期；首次调用为什么慢。
4. 签名是什么；Tensor 参数和 Python 值参数的区别；为什么会重录。
5. tracing 时 Python 副作用只发生一次；`.numpy()` 为什么失败。
6. 变量为什么必须在外创建、图为什么捕获句柄。
7. 调试图函数的常用手段：`tf.print`、`run_functions_eagerly`、tracing 计数。
8. AutoGraph 把 Python 控制流改写成什么；`tf.autograph.to_code` 和 `graph.as_graph_def()` 各看什么。
9. `PolymorphicFunction`、`ConcreteFunction`、`tf.Graph` 的包含关系；Python 值和 Tensor 参数在签名上的差别。
10. 非严格执行的可观察效果清单；为什么未使用节点里的错误可能不出现。
11. 写图友好代码的准则：变量在外、少依赖外部 Python 值、尽量把计算放进图。

### 应该理解

- 非严格执行（只算可观察效果）意味着什么。
- AutoGraph 如何把 Python 控制流转成图。
- 常量折叠、CSE、算子融合、XLA 的收益和代价。
- 为什么频繁重录会让训练变慢。
- 建图开销可能超过执行，收益靠后续调用摊薄。
- 官方测速对比中 eager 与 graph 的差距来自 Python 调度，而不是计算本身。
- `ConcreteFunction` 的 captures 为什么影响内存和重录判断。
- 为什么 Python 列表会按 `Literal` 记录。
- SavedModel / TFLite 为什么需要图。

### 知道即可

- `FuncGraph` / `ConcreteFunction` / `FunctionType` 的内部结构；
- AutoGraph 生成代码的结构（`ag__.if_stmt` 等）；
- Grappler 的优化 pass 列表；
- XLA 的编译细节；
- graph def 的文本格式。

## 和 ESP32 路线的关系

TFLite 转换器要的是图，不是 Python 代码：

- Keras 模型 → 追踪成 ConcreteFunction / SavedModel → Converter → `.tflite`；
- `.tflite` 是静态推理图，TFLM 只负责按图执行；
- 任何 eager-only 的 Python 逻辑都不会进入 `.tflite`；
- 转换器消费的是某一签名对应的 `ConcreteFunction` 图；训练时 trace 出多张图，导出只取固定输入的那一张；
- 导出前要保证输入签名固定、算子可转换、没有动态 Python 控制流。AutoGraph 改写的控制流会进图，但 TFLite 对动态控制流支持有限，能静态展开的分支更稳。

`tf.function` 是训练代码和部署产物之间的桥：训练步用它提速，导出时用它固定输入签名和动态维度。

## 记住

图是「先描述再算」，eager 是「现在就算」。
`tf.function` 不是把 Python 变快，而是把函数录成图，后续调用不再经过 Python。
tracing 是录制，图是录像带，执行是播放。
谁影响图的结构，谁就必须在 tracing 时确定；谁只是数据，谁就可以留到运行时。
图执行只保证可观察效果，不要把「写了就会跑、跑了一定报错」当成前提。

官方页面：<https://www.tensorflow.org/guide/intro_to_graphs?hl=zh-cn>
