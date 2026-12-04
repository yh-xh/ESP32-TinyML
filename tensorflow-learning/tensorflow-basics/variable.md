# 变量（Variables）

[← 返回目录](README.md)

[![变量示意图](diagrams/variable.svg)](diagrams/variable.svg)

## 一句话

变量是 TensorFlow 里**可变的、跨调用持久存在的状态**。模型权重、偏置、优化器动量、计数器，都放在变量里；图捕获的是变量的句柄，不是它的当前值。

## 先建立心智模型

张量和变量是两种东西：

```text
张量：一次计算的值，不可变，用完就丢
变量：跨调用保留的状态，可原地更新，有身份
```

模型训练的本质就是「前向计算（张量）+ 更新状态（变量）」。理解这个分工，才能理解为什么变量通常要在 `tf.function` 外创建、为什么图捕获的是句柄、为什么 checkpoint 只保存变量。

## 变量和张量对比

| 维度 | tf.Tensor | tf.Variable |
|---|---|---|
| 可变性 | 不可变 | 可 `assign` / `assign_add` |
| 身份 | 一次计算的结果 | 有持久身份，跨调用存在 |
| shape | 每次运算可不同 | 创建时固定，`assign` 不能改 |
| reshape | `tf.reshape` 得到新张量 | 变量本身不能 reshape，只能得到新张量 |
| 转成张量 | 本身 | `tf.convert_to_tensor(v)` 得到当前值快照 |
| 图里表示 | 数据边 | 资源句柄（capture） |
| 生命周期 | 计算结束即可释放 | 跟随 Python 对象引用；无引用即回收 |
| 值变化触发重录吗 | 不涉及 | 不触发 |
| 用途 | 中间结果、输入输出 | 权重、偏置、优化器状态 |

```python
v = tf.Variable(0.0)
v.assign_add(1.0)     # 变量本身变了
```

不要写 `v = v + 1`：这只会让 Python 名字 `v` 指向一个新张量，原来的变量没变。更新变量必须用 `assign*` 系列。

## 底层：ResourceVariable

TF2 的 `tf.Variable` 默认是 `ResourceVariable`：

- 变量持有一个资源句柄（resource handle），真正的值在运行时资源管理器里；
- 读变量是一个 `ReadVariableOp`，写变量是 `AssignVariableOp` / `AssignAddVariableOp`；
- 在图里，变量以「捕获的输入」形式出现；图里存的是句柄，执行时读写同一个资源；
- 变量的值变化不会改变图的结构，也不会触发重新 tracing。

这解释了为什么同一张 `tf.function` 图可以跨 batch、跨 epoch 复用：图描述「怎么读、怎么算、怎么写」，值在变量里。

变量也能当张量用：`tf.convert_to_tensor(v)` 返回当前值的张量快照，`v + 1` 会自动读取当前值。但 `tf.reshape(v, ...)` 只是基于快照新建张量，不会改变变量的 shape；变量没有「原地 reshape」。

## 创建

```python
w = tf.Variable(tf.random.normal((3, 4)), name="w", trainable=True)
b = tf.Variable(tf.zeros((4,)), name="b")
```

变量和 Tensor 一样有 `.shape`、`.dtype`，eager 下可以 `.numpy()`；区别主要在可写性和固定 shape。

常用参数：

- `initial_value`：初始值，可以是张量、NumPy 数组、Python 值；变量的 dtype 和 shape 从这里推断；
- `trainable`：是否出现在 `trainable_variables` 里，优化器是否更新它；
- `name`：调试和保存时的名字，默认自动生成唯一名；
- `dtype`：显式指定，避免默认推断不符合预期；
- `shape`：配合可调用的 initializer 使用；不指定时完全由 `initial_value` 决定；
- `constraint`：优化器每步后施加的投影（如非负约束），普通训练可以不填；
- `synchronization` / `aggregation`：分布式场景的同步策略，普通单机不用管。

几个容易忽略的点：

- dtype 跟随 `initial_value`：Python `float` 得到 `float32`，Python `int` 得到 `int32`，传 `float64` 张量创建的就是 `float64` 变量；
- 变量不限于浮点：bool、complex、string 都可以存；
- shape 在创建时固定，之后不能通过 `assign` 改变；
- `tf.Variable(existing_variable)` 会**复制**底层张量，两个变量不共享内存，改一个不影响另一个。

在 eager 下，创建即初始化。TF2 不需要 `tf.compat.v1.global_variables_initializer` 那套显式初始化；在 `tf.function` 里创建变量则受下面的 singleton 规则限制。

## 读和写

```python
v.assign(5.0)          # 整体赋值
v.assign_add(0.1)      # 增量
v.assign_sub(0.1)      # 减量
v.read_value()         # 读当前值（张量）
v.numpy()              # 转 NumPy（eager）
v[0:2].assign(...)     # 切片赋值
```

`assign` 有三个容易忽略的约束：

- shape 必须与变量创建时一致，不能借 assign 改变量形状；否则报 `Shape mismatch`；
- dtype 以变量为准：给 float32 变量 `assign([1, 2])`，整数列表会变成 float32 存进去；
- 返回变量本身，所以 `a.assign_add([2, 3]).numpy()` 可以链式读回。

`assign` 通常复用已有的缓冲区，而不是重新分配一块内存；这也是变量适合高频更新的原因。`read_value()` 和 `value()` 都返回当前值的张量，日常用 `read_value()` 或 `.numpy()` 即可。

变量可以出现在任何需要张量的地方，TF 会自动读取它的当前值；但图里显式 `read_value()` 更清晰。

## 变量必须在 tf.function 外创建

这是最硬的一条规则，也是新手最常撞的报错：

```python
v = tf.Variable(0.0)      # 外面创建

@tf.function
def step(x):
    v.assign_add(x)        # 里面只更新
    return v
```

如果在 `tf.function` 函数体里 `tf.Variable(...)`，会在 tracing 阶段被拒绝。在 2.15.1 实测，简单的无条件创建连第一次调用就可能直接报错；即使某些版本/写法允许首次 tracing 建出 singleton（整个函数生命周期内只有这一个），只要函数因为新签名、新 dtype 或控制流分支重新 tracing，也会尝试再建一个，报：

```text
ValueError: tf.function only supports singleton tf.Variables created on the
first call. Make sure the tf.Variable is only created once or created outside
tf.function.
```

更隐蔽的是条件创建：某条分支第一次没走到，第二次走到时才建变量，同样违反 singleton 规则。

原因有两层：

1. 建图时函数体会真的执行一遍，变量创建是一个「建状态」的动作，不是「算一次」；
2. 图会被复用，如果每次 tracing 都建一个新变量，第一次调用建的 v 和第二次建的 v 不是同一个对象，图该引用哪一个、状态怎么延续都说不清。

`tf.init_scope()` 在 2.15.1 里不能可靠绕过这个检查（实测仍会报错），不要把它当通用解法。确实需要懒建权重时，用 `tf.Module` / Keras 层的 `build` + `add_weight`，让框架在正确的时机创建。可移植的规则还是：**变量在函数外创建，函数内只更新**。

Keras 的层、模型、优化器也一样：在训练步外创建，在训练步内更新。Keras 的 `build` 机制负责在第一次前向时创建权重，但那是 Keras 内部管理的，不是让你在 `call` 里随手 `tf.Variable`。

## 初始化、保存、恢复

- eager：`tf.Variable(...)` 创建时就初始化，读到的就是初始值。
- 图：变量的创建和初始化被抬到图外（lifting）或只执行一次；TF2 不需要手写 `global_variables_initializer`，那是 `tf.compat.v1` 的兼容路径。
- 保存：变量按对象路径/名字存进 checkpoint 或 `.keras` 文件；`tf.train.Checkpoint(model=model, optimizer=optimizer)` 是底层写法。
- 恢复：先要有同结构的变量，再把值填回去；结构不匹配会报错。`checkpoint.restore(path)` 默认按对象图匹配，可用 `assert_consumed()` 检查是否全部匹配，或用 `expect_partial()` 明确允许部分恢复。
- Keras 的 `model.save()` 保存结构、权重和编译配置（编译过且 `include_optimizer=True` 时还包括优化器状态）；`model.save_weights()` / checkpoint 只保存权重。

变量名和对象路径会影响保存/恢复。用 `tf.Module` / Keras 层组织变量，比散落的全局变量可靠。checkpoint 恢复的是「变量到值的映射」，不恢复图结构；所以加载代码里必须先建出同样的对象和变量。

## 生命周期和命名

### Python 对象的生命周期

TF2 里 `tf.Variable` 的生命周期跟普通 Python 对象一样：没有引用就被垃圾回收，底层缓冲区随之释放。不需要显式销毁，也没有 TF1 的 session 生命周期；想提前释放就删掉所有引用：

```python
v = tf.Variable([1.0, 2.0])
del v          # 没有其他引用时，变量和它的值一起被回收
```

训练脚本里变量通常挂在 model / optimizer 上，生命周期跟随这些对象。临时计数器不要用全局 Python 变量，交给 `tf.keras.metrics` 或 Module 管理。

### 命名

- `name` 主要给调试、可视化和保存用；不指定时会自动生成唯一名字（`Variable:0`、`Variable_1:0` 之类）。
- 两个变量可以同名，但它们是不同对象、不同缓冲区；同名不代表相等。
- 保存/加载时变量名会被保留。自己命名要有稳定规则，但不要拿显示名当唯一键。

### 谁在监视变量

`tf.GradientTape` 默认自动监视**可训练变量**：在 tape 上下文里读到的 `trainable=True` 变量会被记录，供 `tape.gradient` 使用。`trainable=False` 的变量不会自动进梯度；确实需要对它求导时显式 `tape.watch(v)`。这也是 BatchNorm 的 moving mean/variance 只更新、不参与训练的原因。

## 放置变量和张量

默认策略是「放在与 dtype 兼容的最快设备上」：有 GPU 时，浮点变量大多在 GPU。可以用 `tf.device` 覆盖：

```python
with tf.device("CPU:0"):
    a = tf.Variable([[1., 2., 3.], [4., 5., 6.]])
    b = tf.constant([[1., 2.], [3., 4.], [5., 6.]])
    c = tf.matmul(a, b)      # 全部在 CPU
```

变量放 CPU、计算放 GPU 也能跑，但每次跨设备读变量都要拷贝，延迟明显；只有「多 GPU 共享一份变量」这类场景才值得这么做。

调试时在程序开头打开设备日志：

```python
tf.debugging.set_log_device_placement(True)
```

日志会打印每个 op 和变量落在哪个设备。`tf.config.set_soft_device_placement` 默认开启：某个设备没有对应 kernel 时会回退到 CPU，代码不会直接失败，但性能可能不对。手动放置适合调试；规模化的多设备训练应该用分布策略。

## 跟踪：变量归谁管

`tf.Module` 和 Keras 层会自动跟踪自己创建的变量：

- `module.variables`：所有变量；
- `module.trainable_variables`：可训练变量；
- 子模块递归收集；
- checkpoint 按属性路径保存。

这就是为什么模型、层、优化器要组织成对象，而不是一堆全局变量。训练时优化器拿到的就是 `model.trainable_variables` 这个列表。

跟踪看的是「对象属性」：直接赋给 Module 属性的变量、层、优化器会被递归收集；放进 list / dict 的 Trackable 也会被跟踪，但普通 Python 属性里的裸值不会。`tf.saved_model.save(module, path)` 保存的就是这些被跟踪的对象。

在自定义层里创建权重用 `self.add_weight(...)`，不要直接 `tf.Variable`：`add_weight` 会处理命名、dtype、正则化、`trainable` 和首次 build 的时机。

## 变量在训练中的角色

- 模型权重和偏置：`model.trainable_variables`；
- BatchNorm 的 moving mean/variance：不可训练变量，但在训练中更新；
- 优化器状态：SGD 的动量、Adam 的 m/v，都是优化器自己持有的变量；
- `optimizer.iterations`：优化器步数，本身也是变量，学习率 schedule 和恢复训练都依赖它；
- 梯度：`tape.gradient(loss, variables)` 对变量求导；
- 更新：`optimizer.apply_gradients(zip(grads, variables))`。

优化器的 slot 变量（Adam 的 m/v）不是构造时就建好的，而是在第一次 `apply_gradients` 时按参数形状惰性创建。所以第一步之前 `optimizer.variables()` 可能只有 `iterations`；checkpoint 要在建好 slot 之后再存，否则恢复出来的优化器状态不完整。

训练循环每步只改变量的值，不改变图。变量是「模型的状态」，图是「模型的算法」。

## 变量和 TensorFlow 的图

- 图捕获变量句柄，不捕获当前值；
- 同一变量可以在多张图/多个 `tf.function` 之间共享；
- 触发重录的是输入签名、Python 控制流和 shape 变化，不是变量值；变量作为参数时，签名看 dtype/shape，不看对象身份；
- 变量值变化不会重录；
- 变量在 `tf.function` 里被读取时，自动控制依赖保证「先写后读」的顺序。

读变量在图里展开为 `ReadVariableOp`，写展开为 `AssignVariableOp`。同一个 `tf.function` 内对同一变量的读写会自动加控制依赖；跨函数、跨线程的并发更新没有全局顺序，需要自己保证（例如把更新放进同一个 step，或用 `tf.control_dependencies`）。

## 分布式场景

多设备训练时，变量可能是 `MirroredVariable` 等分布式变量，有同步策略（`ON_WRITE` / `ON_READ`）：

- `MirroredVariable`：每个副本一份，写入时同步，读到的值一致；
- `SyncOnReadVariable`：各副本独立更新，读取时再聚合，BatchNorm 的统计量常用这种（`aggregation=ON_READ`）；
- 变量必须在 `strategy.scope()` 内创建才会被镜像；在 scope 外创建的普通变量不会自动同步。

这些是训练基础设施的细节；单机单卡先不用管，但要记住：**变量是状态，不是每步新建的数据**。

## 常见误区

- 用 `v = v + 1` 更新变量；变量没变，只是 Python 名字换了。
- 在 `tf.function` 里创建变量；2.15.1 首次调用就可能报错，即使侥幸通过，重新 tracing 或条件创建时也会报 singleton 错误。
- 用 Python 全局变量当状态；它会被当成常量固化进图，改外部变量不影响已建的图。
- 对 `tf.Variable` 做 `tf.reshape`，以为变量形状变了；变的只是返回的新张量。
- 用 `assign` 给变量换一个不同 shape 的值；变量不能 resize，直接报 `Shape mismatch`。
- `b = tf.Variable(a)` 后以为两个变量共享内存；实际是复制，`a.assign` 不影响 `b`。
- 忘记 `trainable=False` 的变量不会进 `trainable_variables`，优化器不会更新它。
- 以为 `trainable=False` 就完全不更新；BN 的 moving mean/variance 仍然靠 `assign` 更新。
- 以为两个变量同名就是同一个；同名只是显示名，`a == b` 得到的是逐元素布尔张量，不是身份比较。
- 在第一次 `apply_gradients` 之前就去 checkpoint 优化器；Adam 的 slot 变量还没建出来。
- 以为保存 `.keras` 只存权重；它同时存结构、编译配置，默认还包括优化器状态。
- 以为 TFLite 里还有变量；导出后权重是常量，没有可写状态。
- 以为变量顺序固定；`variables` 的顺序不要依赖。
- 变量放在 CPU、计算在 GPU，频繁跨设备读取；每次读都有拷贝开销。

## 掌握标准

1. 变量和张量的区别；什么时候必须用变量。
2. 为什么 `v = v + 1` 不改变量；`assign` / `assign_add` 怎么用。
3. 变量的 shape 为什么固定；`assign` 为什么不能改 shape，`tf.reshape(v, ...)` 为什么只得到新张量。
4. 为什么变量要在 `tf.function` 外创建；singleton 报错的原因和条件创建的坑。
5. `variables` 和 `trainable_variables` 的区别；冻结层怎么实现。
6. 训练中哪些东西是变量（权重、BN 统计、优化器状态、`iterations`）；优化器的 slot 变量何时创建。
7. 图捕获变量句柄、值变化不重录的机制。
8. 从一个变量创建另一个是复制而不是共享。
9. 变量生命周期跟 Python 引用；同名变量不是同一个变量。
10. 默认设备放置、`tf.device` 覆盖，以及跨设备拷贝的代价。

### 应该理解

- 为什么 checkpoint 只靠变量路径和对象图就能恢复；`assert_consumed()` / `expect_partial()` 的区别。
- 为什么 TFLite 里没有变量。
- 为什么变量放在 Module/Layer 里比全局变量可靠；`add_weight` 替你做了什么。
- 为什么优化器状态要跟着 checkpoint 一起保存。
- `tf.GradientTape` 自动监视哪些变量，`tape.watch` 什么时候用。
- 软放置（soft placement）的行为和代价。

### 知道即可

- `ResourceVariable` 和读/写 op 的细节；
- 变量的 synchronization / aggregation 策略；
- 分布式变量类型（`MirroredVariable` / `SyncOnReadVariable`）；
- 初始化 lifting 的具体实现。

## 和 ESP32 路线的关系

- 训练期：权重、偏置、BN 统计量、优化器状态都是变量。
- 导出期：变量转成 checkpoint / SavedModel 权重；转换器会把所有变量**冻结**成常量，`.tflite` 里的 tensor 只是缓冲区。
- 转 TFLite：权重量化成 int8 + scale/zero_point，成为 `.tflite` 的一部分。
- 板端：没有 Variable、没有梯度、没有 `assign`、没有更新，只有固定权重和前向计算。
- 导出前要确认 BN 的 moving 统计量已经更新完、权重已经 `load_weights()`；量化校准读的是变量的当前值，校准之后再改权重就白校准了。

所以「变量在哪建、什么时候建」是训练期的问题；部署期只关心导出的权重和量化参数是否正确。

## 记住

变量是状态，张量是值。
变量在图外创建，在图内更新。
图捕获的是句柄，值变了不用重录。
变量 shape 固定，assign 只换值不换形。
训练改变量，部署固化变量。

官方页面：<https://www.tensorflow.org/guide/variable?hl=zh-cn>
