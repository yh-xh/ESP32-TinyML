# 即刻执行（Eager execution）

[← 返回目录](README.md)

## 一句话

即刻执行是 TensorFlow 2 的默认模式：每条 TensorFlow 运算都被立即执行，结果直接返回给 Python。你写一行，它算一行。

## 它解决什么问题

TensorFlow 1.x 的默认写法是先建一张计算图，再开 Session 把数据喂进去执行。图和执行是分开的，调试时看到的是图结构，不是具体的值。

TensorFlow 2 把「先建图、后执行」这一步藏了起来。默认情况下没有 Session，也没有 Placeholder；`tf.constant(2.0) * 3` 马上得到 6.0，和写 NumPy 的体验一样。

## 心智模型

- Python 是导演：每个 `tf.*` 调用立即在 CPU 或 GPU 上执行。
- 返回的是具体的张量值（EagerTensor），可以打印，可以 `.numpy()` 转成 NumPy 数组。
- Python 的 `if`、`for`、函数调用、异常都在真实值上工作，不需要特殊语法。
- 出错时 Python traceback 直接指向出错的那一行，栈里能看到实际数值。

## 带来的好处

- 调试直观：先 print，再看值，再改代码，不需要先想「图里这一步有没有执行」。
- 控制流自然：条件依赖具体值时，直接用 Python 的 if/for。
- 和 NumPy 互操作方便：NumPy 数组可以直接参与 TF 运算，结果可以转回 NumPy。
- 适合研究和试验：改一行、跑一次，立刻看到结果。

## 代价和边界

- 每个小运算都要经过 Python 调度。小算子很多时，Python 开销会盖过计算本身，性能不如图执行。
- 图的全局优化、跨设备并行、算子融合，在纯 eager 下拿不到。
- 部署格式（SavedModel、TFLite）表示的是图，不是 Python 代码；导出前需要把计算变成图。
- 所以 eager 不是「比图更好」，而是默认的开发层；性能敏感和部署路径用 `tf.function` 生成图。

## 和 tf.function 的关系

不是二选一：

- 平时写代码、调试、看中间值：eager。
- 训练步、推理函数、导出：`@tf.function`，首次调用 tracing 成图，之后复用。

调试图函数时，可以临时打开：

```python
tf.config.run_functions_eagerly(True)   # 让 tf.function 退化为逐行执行
```

用完记得关掉。也可以随时用 `tf.executing_eagerly()` 查看当前是不是 eager 模式。

## 和 ESP32 路线的关系

- 训练、调参、排查 shape/dtype：eager 最方便。
- 模型导出、TFLite 转换、量化：走图（SavedModel / ConcreteFunction），不是 eager 的 Python 执行。
- 不要在设计部署模型时依赖只有 eager 才成立的 Python 行为；模型里能进图的运算，才能被转换和部署。

## 记住

eager 让 TensorFlow 像 NumPy：所见即所得，适合开发和调试。
图让 TensorFlow 像一台可优化、可导出、可脱离 Python 运行的引擎。
两者是同一套 TensorFlow 的两个执行层，不是两个框架。

官方页面：<https://www.tensorflow.org/guide/eager?hl=zh-cn>
