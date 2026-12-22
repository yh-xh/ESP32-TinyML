# TensorFlow 基础知识（官方指南通俗笔记）

> 对应 TensorFlow 官方指南左侧「TensorFlow basics / TensorFlow 基础知识」中的 12 个主题。
> 版本：TensorFlow 2.15.1 / Keras 2.15。
> 定位：每篇按「一句话 → 机制 → 边界 → 常见坑 → 掌握标准」展开，用通俗的中文讲清楚，不逐字翻译，不堆源码示例；细节以每篇末尾的官方链接为准。
> 英文站现在把 Tensor slicing、Advanced autodiff、Ragged/Sparse tensor、NumPy API 放在「TensorFlow in depth」分组，中文旧版侧栏把它们都归在基础知识下；这里按截图顺序收齐。
> 图示：每篇开头有一张 SVG 架构示意图；总览见 [diagrams/overview.svg](diagrams/overview.svg)。
> Keras 指南的 6 张图见 [keras/README.md](../keras/README.md)。

## 这组笔记解决什么

官方指南按概念组织，适合查 API；这份笔记按「先建立心智模型，再看和训练/部署的关系」组织，适合从头读一遍，也适合遇到问题时回查。

它和仓库里其他文件的分工：

- `../concepts.md`：整个学习路线的概念速查；
- `../python-notes.md`：Python 语法和报错笔记；
- `../practice/`：动手练习和可运行脚本；
- 本目录：把官方基础章节的 12 个主题各讲一遍，重点解释「为什么」和「什么时候用」。

## 怎么读

和当前 ESP32 路线最相关的是前六篇，建议按顺序读：

1. 即刻执行
2. 张量
3. 变量
4. 自动微分
5. 图和函数简介
6. 训练循环

后六篇按需查：

- 模块、层和模型简介：开始搭 Keras 模型时读；
- 高级自动微分：需要 Jacobian、Hessian、自定义梯度、QAT 时读；
- 不规则张量 / 稀疏张量 / NumPy API / Tensor 切片：遇到对应数据形态或预处理需求时读。

阅读方法：

- 第一遍只读每篇的「一句话」、对比表和「记住」，先建立骨架；
- 第二遍再读机制、边界和常见坑；
- 不要求背 API。能用自己的话解释机制、说清什么时候用，才算读懂。

## 掌握程度

| 层级 | 内容 | 标准 |
|---|---|---|
| 核心 | 张量 shape/dtype、变量、GradientTape、tracing/`tf.function`、Layer 的 build/call、训练循环、三种保存方式 | 能用自己的话解释机制和取舍，能看懂最小例子 |
| 应该理解 | eager/graph 的边界、广播、重录、优化器状态、Keras vs Module、ragged/sparse 的取舍 | 能说清「为什么」，不要求背 API |
| 知道即可 | CheckpointManager、TensorBoard trace、`get_config`、分布式、Sonnet | 知道名字、用途和什么时候查 |

## 目录

| # | 主题 | 一句话 | 文件 |
|---|---|---|---|
| 1 | 即刻执行 | TF2 默认逐行执行，像 NumPy 一样直观 | [eager.md](eager.md) |
| 2 | 张量 | TF 的数据单位：shape + dtype + 不可变值 | [tensor.md](tensor.md) |
| 3 | 变量 | 跨调用存在的可变状态：模型权重、优化器槽 | [variable.md](variable.md) |
| 4 | 自动微分 | GradientTape 记录前向，再反向求梯度 | [autodiff.md](autodiff.md) |
| 5 | 图和函数简介 | tf.function 把 Python 函数追踪成可复用、可部署的图 | [intro_to_graphs.md](intro_to_graphs.md) |
| 6 | 训练循环 | epoch/batch、前向、loss、梯度、更新的完整循环 | [basic_training_loops.md](basic_training_loops.md) |
| 7 | 模块、层和模型简介 | 用 tf.Module 和 Keras 组织变量与计算 | [intro_to_modules.md](intro_to_modules.md) |
| 8 | 高级自动微分 | 高阶导、Jacobian、JVP/VJP、stop_gradient、custom_gradient | [advanced_autodiff.md](advanced_autodiff.md) |
| 9 | 不规则张量 | 变长序列，每行长度可以不同 | [ragged_tensor.md](ragged_tensor.md) |
| 10 | 稀疏张量 | 只存非零元素，节省内存和计算 | [sparse_tensor.md](sparse_tensor.md) |
| 11 | NumPy API | 在 TF 张量上用 NumPy 风格函数 | [tf_numpy.md](tf_numpy.md) |
| 12 | Tensor 切片 | 索引、gather、strided_slice 与对应 shape 变化 | [tensor_slicing.md](tensor_slicing.md) |

## 每篇读完后应能解释

| 文件 | 至少能解释 |
|---|---|
| `eager.md` | eager 和 graph 的区别；EagerTensor 和符号张量；`.numpy()` 的代价；什么时候需要 `tf.function` |
| `tensor.md` | shape/dtype/device；广播规则；reshape 和 transpose 的区别；reduce/argmax/sort/top_k；pad/tile/meshgrid；为什么张量不可变 |
| `variable.md` | 变量和张量的区别；为什么变量要在 `tf.function` 外创建；`assign` 和 `=` 的区别；`trainable_variables` |
| `autodiff.md` | tape 记录什么；watch 规则；为什么梯度会是 `None`；一次和多次求导；训练步由哪几步组成 |
| `intro_to_graphs.md` | tracing 是什么；签名和多态；Python 值 vs Tensor 值；为什么会重录；变量怎么被捕获 |
| `intro_to_modules.md` | Module/Layer/Model 的差异；Sequential / Functional / Subclassing 的取舍；声明式 vs 命令式；Functional 的 DAG、分支/合并/残差；`__call__` vs `call`；build 生命周期；三种保存方式 |
| `basic_training_loops.md` | `fit` 内部做了什么；自定义循环每步做什么；优化器状态；验证集和早停 |
| `advanced_autodiff.md` | 反向模式 vs 前向模式；JVP/VJP；Jacobian/Hessian；STE 和 `custom_gradient` |
| `ragged_tensor.md` | `row_splits` 表示法；padding vs ragged；为什么 TFLite 部署前要转稠密 |
| `sparse_tensor.md` | COO 结构；什么时候稀疏才有收益；算子/梯度支持；部署限制 |
| `tf_numpy.md` | 类型提升差异；不可变/无视图；`tf.experimental.numpy` 和 `tf.numpy_function` 的区别 |
| `tensor_slicing.md` | 整数索引降维、切片保维；静态索引 vs 动态 gather；`tf.where` 条件选择；变量切片赋值 |

## 一条主线

```text
即刻执行（怎么跑）
  -> 张量（数据长什么样）
  -> 变量（状态放哪里）
  -> 自动微分（梯度怎么来）
  -> 图与 tf.function（怎么跑得稳、跑得快、怎么导出）
  -> 模块 / 层 / 模型（怎么组织计算与变量）
  -> 训练循环（把上面这些串成可训练的流程）
```

进阶主题（高级自动微分、不规则/稀疏张量、NumPy API、切片）都是这条主线的旁支：需要时再展开，不影响先把模型训练出来。

## 原生 TF 与 Keras：隔阂与交界

这一节把散在各篇里的边界集中起来。结论先放：**Keras 不是另一套框架，而是原生 TF 之上的一层约定；隔阂来自约定没被满足，不是底层不兼容。** 详细机制分别见 [模块、层和模型](intro_to_modules.md)、[变量](variable.md)、[自动微分](autodiff.md)、[训练循环](basic_training_loops.md)、[即刻执行](eager.md) 和 [图和函数](intro_to_graphs.md)。

### 一张总表

| 维度 | 原生 TF | Keras | 混用时要注意 |
|---|---|---|---|
| 变量收集 | `tf.Module` 属性赋值自动收集 | Layer 自己的跟踪 + `add_weight` | 不要把原始 `tf.Module` 塞进 Keras 指望它收变量 |
| 前向入口 | 自己写 `__call__` | 写 `call`，Keras 的 `__call__` 做簿记 | 不要直接调 `layer.call(x)` |
| 建变量 | 手动，随时可建 | `build(input_shape)` / `add_weight` | 不要在 `call` 里建变量 |
| 训练 | 自己写 `GradientTape` 循环 | `compile` / `fit` | 自定义循环要自己处理 loss/metrics/training |
| 执行模式 | 你决定 eager 还是 `tf.function` | `fit` 的 step 默认编译成图 | 顶层 `model(x)` 是 eager |
| 保存 | checkpoint / SavedModel | `.keras` / SavedModel / checkpoint | 三种保存的内容不同 |
| 指标/回调 | 自己做 | 内置 | 自定义循环要手动接 |

### 1. 变量归属：最容易被坑的隔阂

原生 TF 的 `tf.Module` 靠“把变量挂在属性上”收集变量；Keras Layer 有自己的跟踪机制，推荐用 `add_weight`。官方提醒过：**Keras 层/模型里嵌套原始 `tf.Module`，它的变量可能不会被 Keras 收集用于训练或保存。**

实际后果：

- `model.trainable_variables` 里没有那些变量，优化器不更新；
- `model.save()` / checkpoint 漏变量；
- 训练时 loss 看着在动，某些参数其实一直没变。

规则：用 Keras 就全用 Keras 层/模型；用 `tf.Module` 就全用 `tf.Module`；自定义层继承 `tf.keras.layers.Layer`，用 `build` + `add_weight`。详见 [模块、层和模型](intro_to_modules.md) 和 [变量](variable.md)。

### 2. 前向入口：`call`、`__call__`、`build`

Keras 的 `layer(x)` 会走 Keras 的 `__call__`：首次调用触发 `build(input_shape)`，处理 `training=True/False`、mask、dtype，收集层内 loss/metric，然后才调用你写的 `call`。

- Keras 里实现 `call`，不要实现 `__call__`；
- 不要直接调用 `layer.call(x)`，会绕过 build 和训练逻辑；
- 原生 `tf.Module` 没有这些，`__call__` 就是普通前向。

Keras 的 `build` 会在训练前把变量建好；在原生 `tf.Module` 的 `__call__` 里懒建变量再包进 `tf.function`，可能撞上 singleton 变量报错。详见 [模块、层和模型](intro_to_modules.md)。

### 3. 训练循环：`fit` 替你做了很多事

`fit` 不只循环调用 `train_step`，还处理：

- `training=True` 的传递（Dropout、BatchNorm）；
- 层和正则化产生的 `model.losses`（含 `add_loss` 的中间损失），加到总 loss；
- 指标累计、重置、打印；
- 验证集、EarlyStopping、ModelCheckpoint 等回调；
- 分布式、混合精度等外围逻辑。

自定义 `GradientTape` 循环里要自己补：

```python
with tf.GradientTape() as tape:
    logits = model(x, training=True)
    loss = loss_fn(y, logits)
    loss += sum(model.losses)   # 正则化 / add_loss

grads = tape.gradient(loss, model.trainable_variables)
optimizer.apply_gradients(zip(grads, model.trainable_variables))
```

层里 `add_loss` 的中间损失也会进 `model.losses`；层上与模型上的区别、`compile(loss=None)` 的条件，见 [训练循环的「附加损失与中间监督」](basic_training_loops.md#附加损失与中间监督)。

常见缺口：忘记 `model.losses`（L2 静默失效）、忘记 `training=True`（Dropout/BN 行为错）、忘记 reset 指标、忘记保存优化器状态。详见 [训练循环](basic_training_loops.md) 和 [自动微分](autodiff.md)。

### 4. 执行模式：同一模型，两种上下文

- 顶层 `model(x)`：eager；
- 在 `@tf.function` 里调用：graph；
- `fit` / `evaluate` / `predict` 的 step：默认编译成图；
- 自定义循环：默认 eager，除非包 `tf.function`。

所以 `call` 里的 `print` 在 `fit` 下通常只在 tracing 时打印一次；回调里的 `print` 每轮都执行。调试用 `run_eagerly=True` 或 `tf.config.run_functions_eagerly(True)`，确认后关掉。详见 [即刻执行](eager.md) 和 [图和函数](intro_to_graphs.md)。

### 5. `training` 标志：Keras 的隐性约定

Dropout 只在 `training=True` 时丢；BatchNorm 训练时更新 moving mean/var，推理时用固定统计量。`fit` 自动传，自定义循环必须自己传：

```python
model(x, training=True)    # 训练
model(x, training=False)   # 验证/推理
```

顶层直接 `model(x)` 时 `training` 往往是默认值，行为可能按推理模式走。这是“训练脚本能跑，但效果不对”的常见原因。

### 6. 保存和导出：三种格式不是一回事

| 格式 | 保存什么 | 谁需要 |
|---|---|---|
| checkpoint | 变量值 + 对象路径 | 同结构 Python 模型，用于续训 |
| SavedModel | 图 + 变量 + 签名 | 部署/转换，不需要原类 |
| `.keras` | 结构 + 权重 + 编译配置 | Keras 工作流 |

隔阂点：

- 原生 `tf.Module` 没有 `get_config`，Keras 的 `.keras` 序列化不适用于它；
- Keras 模型可以用 `tf.saved_model.save`，但 `tf.saved_model.load` 回来的是通用对象，不是原来的 Keras Model；
- 自定义 Module/层进 TFLite，必须能 tracing 成图，并确认算子支持；
- 混用 Module 和 Keras 保存时，漏变量的风险更高。

详见 [模块、层和模型](intro_to_modules.md)。

### 7. 没有隔阂的地方

- Keras Layer 是 `tf.Module` 的子类；
- `GradientTape` 可以对 Keras 模型求导；
- `tf.keras.optimizers` 可以在自定义循环里 `apply_gradients`；
- `tf.function` 可以包住 Keras 的 `call`；
- `fit` 可以接受 `tf.data.Dataset`、NumPy 数组、生成器；
- Keras 模型可以转 SavedModel / TFLite，原生 `tf.Module` 也可以通过 `tf.function` + SavedModel 走同一条路。

隔阂不是“不能一起用”，而是两层的约定不同。

### 实用规则

1. 变量层只选一种：Keras 或 `tf.Module`，不要混着收变量。
2. 自定义层用 Keras Layer：`build` + `call` + `add_weight`。
3. 自定义训练循环可以用 Keras 模型，但要自己补 `model.losses`、metrics、`training=True`、回调。
4. 调试切 eager：`run_eagerly=True`；确认后关掉。
5. 导出走 Keras 模型 / SavedModel：TFLite 转换器需要图，不是 Python 对象。
6. 不要用 `layer.call()` 绕过 `__call__`；不要用 `v = v + 1` 更新变量。

一句话：**Keras 是原生 TF 之上的高层约定，不是另一个框架。隔阂来自“高层约定没被满足”，不是来自“底层不兼容”。**

## 和 ESP32 部署的关系

- 训练和调试在 eager 下完成；
- 训练步用 `tf.function` 包装，第一次 tracing 会慢，之后复用图；
- 导出 SavedModel / 转 TFLite 依赖图，不依赖 Python；
- 部署端没有 Variable、没有梯度、没有 tf.function 的 Python 部分；
- 不规则/稀疏张量、NumPy API 这些 PC 端便利工具，转 TFLite 前通常要回到普通稠密张量。

官方章节入口（Overview）：<https://www.tensorflow.org/guide/basics?hl=zh-cn>
