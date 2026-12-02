# 变量（Variables）

[← 返回目录](README.md)

## 一句话

变量是 TensorFlow 里**可变的、跨调用持久存在的状态**。模型权重、偏置、优化器动量、计数器，都放在变量里；图捕获的是变量的句柄，不是它的当前值。

## 先建立心智模型

张量和变量是两种东西：

```text
张量：一次计算的值，不可变，用完就丢
变量：跨调用保留的状态，可原地更新，有身份
```

模型训练的本质就是「前向计算（张量）+ 更新状态（变量）」。理解这个分工，才能理解为什么变量必须在 `tf.function` 外创建、为什么图捕获的是句柄、为什么 checkpoint 只保存变量。

## 变量和张量对比

| 维度 | tf.Tensor | tf.Variable |
|---|---|---|
| 可变性 | 不可变 | 可 `assign` / `assign_add` |
| 身份 | 一次计算的结果 | 有持久身份，跨调用存在 |
| 图里表示 | 数据边 | 资源句柄（capture） |
| 生命周期 | 计算结束即可释放 | 直到显式销毁/程序结束 |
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

## 创建

```python
w = tf.Variable(tf.random.normal((3, 4)), name="w", trainable=True)
b = tf.Variable(tf.zeros((4,)), name="b")
```

常用参数：

- `initial_value`：初始值，可以是张量、NumPy 数组、Python 值；
- `trainable`：是否出现在 `trainable_variables` 里，优化器是否更新它；
- `name`：调试和保存时的名字；
- `dtype`：显式指定，避免默认推断不符合预期；
- `synchronization` / `aggregation`：分布式场景的同步策略，普通单机不用管。

在 eager 下，创建即初始化。图模式下，初始化是图里的一步，由框架或 `tf.function` 的 lifting 机制处理。

## 读和写

```python
v.assign(5.0)          # 整体赋值
v.assign_add(0.1)      # 增量
v.assign_sub(0.1)      # 减量
v.read_value()         # 读当前值（张量）
v.numpy()              # 转 NumPy（eager）
v[0:2].assign(...)     # 切片赋值
```

`assign` 返回变量本身（或等价的资源），方便链式调用；读值时不要依赖 Python 的 `=`。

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

如果在 `tf.function` 函数体里 `tf.Variable(...)`，会在 tracing 阶段被拒绝：

```text
ValueError: tf.function only supports singleton tf.Variables created on the
first call. Make sure the tf.Variable is only created once or created outside
tf.function.
```

原因有两层：

1. 建图时函数体会真的执行一遍，变量创建是一个「建状态」的动作，不是「算一次」；
2. 图会被复用，如果每次 tracing 都建一个新变量，第一次调用建的 v 和第二次建的 v 不是同一个对象，图该引用哪一个、状态怎么延续都说不清。

TF 只支持「首次 tracing 创建一次、之后一直用同一个」的 singleton 模式；在实际版本里，第一次调用就可能触发检查。可移植的做法只有：**变量在函数外创建，函数内只更新**。

Keras 的层、模型、优化器也一样：在训练步外创建，在训练步内更新。Keras 的 `build` 机制负责在第一次前向时创建权重，但那是 Keras 内部管理的，不是让你在 `call` 里随手 `tf.Variable`。

## 初始化、保存、恢复

- eager：`tf.Variable(...)` 创建时就初始化。
- 图：初始化是图里的一组 op；`tf.function` 会把初始值 lifting 出去，或者用条件初始化。
- 保存：变量按对象路径/名字存进 checkpoint 或 `.keras` 文件。
- 恢复：先要有同结构的变量，再把值填回去；结构不匹配会报错。
- Keras 的 `model.save()` 保存结构和权重；`model.save_weights()` / checkpoint 只保存权重。

变量名和对象路径会影响保存/恢复。用 `tf.Module` / Keras 层组织变量，比散落的全局变量可靠。

## 跟踪：变量归谁管

`tf.Module` 和 Keras 层会自动跟踪自己创建的变量：

- `module.variables`：所有变量；
- `module.trainable_variables`：可训练变量；
- 子模块递归收集；
- checkpoint 按属性路径保存。

这就是为什么模型、层、优化器要组织成对象，而不是一堆全局变量。训练时优化器拿到的就是 `model.trainable_variables` 这个列表。

## 变量在训练中的角色

- 模型权重和偏置：`model.trainable_variables`；
- BatchNorm 的 moving mean/variance：不可训练变量，但在训练中更新；
- 优化器状态：SGD 的动量、Adam 的 m/v，都是优化器自己持有的变量；
- 梯度：`tape.gradient(loss, variables)` 对变量求导；
- 更新：`optimizer.apply_gradients(zip(grads, variables))`。

训练循环每步只改变量的值，不改变图。变量是「模型的状态」，图是「模型的算法」。

## 变量和 TensorFlow 的图

- 图捕获变量句柄，不捕获当前值；
- 同一变量可以在多张图/多个 `tf.function` 之间共享；
- 不同变量对象在签名里是不同资源，可能触发重新 tracing；
- 变量值变化不会重录；
- 变量在 `tf.function` 里被读取时，自动控制依赖保证「先写后读」的顺序。

## 分布式场景的一句话

多设备训练时，变量可能是 `MirroredVariable` 等分布式变量，有同步策略（`ON_WRITE` / `ON_READ`）。这些是训练基础设施的细节；单机单卡先不用管，但要记住：**变量是状态，不是每步新建的数据**。

## 常见误区

- 用 `v = v + 1` 更新变量；变量没变，只是 Python 名字换了。
- 在 `tf.function` 里创建变量；首次或重录时报错。
- 用 Python 全局变量当状态；它会被当成常量固化进图，改外部变量不影响已建的图。
- 忘记 `trainable=False` 的变量不会进 `trainable_variables`，优化器不会更新它。
- 以为保存 `.keras` 只存权重；它同时存结构和训练配置。
- 以为 TFLite 里还有变量；导出后权重是常量，没有可写状态。
- 多个变量对象同名，保存/恢复时混淆；用 Module/Layer 管理命名。
- 以为变量顺序固定；`variables` 的顺序不要依赖。

## 学完能做什么

### 必须能不看资料解释 / 写出来

1. 变量和张量的区别；什么时候必须用变量。
2. 为什么 `v = v + 1` 不改变量；`assign` / `assign_add` 怎么用。
3. 为什么变量要在 `tf.function` 外创建；singleton 报错的原因。
4. `variables` 和 `trainable_variables` 的区别；冻结层怎么实现。
5. 训练中哪些东西是变量（权重、BN 统计、优化器状态）。
6. 图捕获变量句柄、值变化不重录的机制。

### 应该理解

- 为什么 checkpoint 只靠变量路径就能恢复。
- 为什么 TFLite 里没有变量。
- 为什么变量放在 Module/Layer 里比全局变量可靠。
- 为什么优化器状态要跟着 checkpoint 一起保存。

### 知道即可

- `ResourceVariable` 和读/写 op 的细节；
- 变量的 synchronization / aggregation 策略；
- 分布式变量类型；
- 初始化 lifting 的具体实现。

## 和 ESP32 路线的关系

- 训练期：权重、偏置、BN 统计量、优化器状态都是变量。
- 导出期：变量转成 checkpoint / SavedModel 权重。
- 转 TFLite：权重量化成 int8 + scale/zero_point，成为 `.tflite` 的一部分。
- 板端：没有 Variable、没有梯度、没有更新，只有固定权重和前向计算。

所以「变量在哪建、什么时候建」是训练期的问题；部署期只关心导出的权重和量化参数是否正确。

## 记住

变量是状态，张量是值。
变量在图外创建，在图内更新。
图捕获的是句柄，值变了不用重录。
训练改变量，部署固化变量。

官方页面：<https://www.tensorflow.org/guide/variable?hl=zh-cn>
