# 图和函数简介（Graphs and functions）

[← 返回目录](README.md)

## 一句话

计算图是一份「怎么算」的静态说明书：节点是运算，边是张量。`tf.function` 把 Python 函数在首次调用时追踪（tracing）成这样的图，之后复用图执行，不再跑 Python。

## 为什么需要图

eager 所见即所得，但每个小算子都要经过 Python 调度。图有两个 eager 给不了的东西：

- **整图优化与并行**：常量折叠、公共子表达式消除、独立子图并行、算子融合、设备放置；
- **脱离 Python 的部署**：SavedModel、TF Serving、TFLite 都是图，板子上没有 Python。

图是数据流图，不是代码文本；它可以保存、加载、序列化，在不同环境下执行。

## eager 和 graph 的分工

- 开发、调试、看中间值：eager；
- 训练步、推理函数、导出：`@tf.function` 生成图；
- 两者不是互斥模式，而是同一套 TensorFlow 的两层。

## tf.function 做了什么

`@tf.function` 装饰一个 Python 函数，返回一个可调用的包装器。它不会立刻建图：

1. 首次用某种输入调用时，真正执行一遍 Python 函数（tracing）；
2. 执行过程中，每个 `tf.*` 运算被记录成图节点，Tensor 参数变成占位符；
3. 产出一份「图 + 输入输出规格」的 ConcreteFunction，缓存起来；
4. 之后同签名的调用直接执行图，Python 函数体不再运行。

所以「第一次调用慢、后面快」是正常的：第一次付 tracing 成本，后面省 Python 调度。

## 签名和多态

签名描述输入规格，不是这一次的数值：

- Tensor 的签名是 dtype + shape；值不进签名，因为值只在执行时流入；
- Python 值（int、float、bool、str、None、由它们组成的容器）的**值本身**进签名，因为 tracing 时 Python 代码可能用它决定分支、循环次数、常量；
- 新签名 → 重新 tracing → 新图；同签名 → 复用。

一个 `tf.function` 可以持有多张图（对应多种签名），这就是官方说的「多态」。它和面向对象的子类型多态不是同一种多态，更接近「函数重载」：同一个调用入口，按参数规格选择不同的实现（图）。

## tracing 时发生了什么

- Python 语句真的执行，所以 `print`、list 操作、Python 的 if/for 只在 tracing 时发生一次；
- TF 运算不计算真实结果，只往图里加节点；
- Tensor 参数是符号张量，没有值；`.numpy()`、`int(tensor)` 会失败；
- 条件是 Tensor 的 if/for 会被 AutoGraph 改写成 `tf.cond` / `tf.while_loop`，这样分支和循环进入图；
- 条件是 Python 值的 if/for 在 tracing 时定死，换值可能要重录。

这解释了最常见的一类「为什么和预期不一样」：print 只打一次、Python 计数器不增长、分支不随数据变化。

## 变量和副作用

- 变量在函数外创建，函数内只更新；图捕获的是变量句柄；
- 普通 Python 全局变量被当作常量固化，改它不会影响已录好的图；
- 文件写入、网络请求、Python 随机数都只在 tracing 时发生；要每次执行都发生的，用 `tf.print` / TF 运算 / `tf.random`；
- 图是「非严格执行」：只算能产生可观察效果的运算，没被用到的节点可能被剪掉，里面的错误也不一定抛。

## 好处和代价

好处：去 Python 开销、整图优化、多设备调度、可导出部署。

代价：首次 tracing 慢；调试要靠 `tf.print`、`run_functions_eagerly`、TensorBoard；签名不稳会反复重录；Python 副作用语义变了。

## 实践规则

- 装饰最外层的一块（训练步、整个推理函数），不要给每个小函数都加；
- 每步变化的数据用 Tensor 传，配置类用 Python 值；
- 变量在函数外创建；
- 避免签名漂移（batch shape、Python 参数、dtype）；
- 想看 tracing 次数，在函数里放 `print("Tracing!")`；
- 调试图函数时临时 `tf.config.run_functions_eagerly(True)`。

## 和 ESP32 路线的关系

TFLite 转换器要的是图（SavedModel 里的 ConcreteFunction），不是 Python 代码。`tf.function` 是训练代码和部署产物之间的桥：训练步用它提速，导出时用它固定输入签名和动态维度。

部署前要保证模型里的算子都能进图、能被 TFLite 支持；依赖 Python 控制流或 eager 行为的写法，到转换那一步会暴露。

## 记住

eager 是「现在就算」，图是「先描述再算」。
`tf.function` 不是把 Python 变快，而是把函数录成图，让后续调用不再经过 Python。
tracing 是录制过程，图是录像带，执行是播放。

官方页面：<https://www.tensorflow.org/guide/intro_to_graphs?hl=zh-cn>
