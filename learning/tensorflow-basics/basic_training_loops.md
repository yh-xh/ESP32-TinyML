# 训练循环（Training loops）

[← 返回目录](README.md)

[![训练循环示意图](diagrams/basic_training_loops.svg)](diagrams/basic_training_loops.svg)

## 一句话

训练循环就是把「前向 → 损失 → 梯度 → 更新」重复很多次；`fit` 是封装好的循环，自定义循环是把封装拆开自己写。

## 先建立心智模型

训练不是「把数据喂给模型，它自己变聪明」，而是在优化一组参数：

```text
minimize  (1/N) * Σ loss(model(x_i), y_i)
```

实际做法是 mini-batch 梯度下降：

- 取一小批样本；
- 用当前参数前向算 loss；
- 反向算梯度；
- 沿梯度反方向更新参数；
- 重复。

batch 越大，梯度越稳、单步越慢；batch 越小，噪声越大、更新越频繁。

官方把解决一个机器学习问题拆成六步：获得训练数据 → 定义模型 → 定义损失 → 遍历数据算 loss → 用梯度调整变量 → 评估结果。注意最后一步是评估，不是训练；训练循环本身覆盖的是前五步，评估和保存要在循环外单独做。

## 四个基本单位

| 单位 | 含义 | 关系 |
|---|---|---|
| sample | 一条数据 | batch 的组成 |
| batch | 一次喂给模型的一组样本 | 一次更新 |
| step | 一次参数更新 | 通常一个 batch |
| epoch | 把训练集完整过一遍 | 若干 step |

```text
steps_per_epoch = ceil(样本数 / batch_size)
总更新次数      = steps_per_epoch × epochs
```

最后一个 batch 可能不满；是否丢掉用 `drop_remainder` 控制。它对最终权重影响不大，但会让 BatchNorm 等对 batch 统计敏感的层见到不同形状；导出 TFLite 时输入 shape 是另外固定的，不受 `drop_remainder` 直接控制。

## 官方最小例子：一条直线

官方页面没有一上来就写通用循环，而是用线性回归把整条链路串起来：数据来自 `y = 3x + 2` 加高斯噪声，`x` 在 [-2, 2] 取 201 个点；模型只有 `w`、`b` 两个变量，初始值故意设成 `w=5`、`b=0`；损失是均方误差；学习率 0.1，跑 10 轮。

关键不在代码，而在这几个选择：

- **整批训练**：201 个点一次喂进去，所以 1 个 epoch 只有 1 个 step。这样手写循环和后面 Keras `fit(batch_size=1000)` 的更新次数才一致。
- **初始值远离真值**：`W` 从 5 往 3 走、`b` 从 0 往 2 走，损失从 10.73 降到 0.94，能直观看到「梯度方向对不对」。
- **从最原始更新开始**：官方先用 `assign_sub` 演示更新公式，再换成 `optimizer.apply_gradients`，最后才用 `fit`。三层是同一件事的不同封装。

只看几个节点（官方输出）：

| epoch | W | b | loss |
|---|---|---|---|
| 0 | 4.45 | 0.41 | 6.59 |
| 4 | 3.38 | 1.38 | 1.58 |
| 9 | 3.04 | 1.83 | 0.94 |

这三列就是训练循环的全部产出：参数在动、损失在降，且没有一步跳变。若第 0 轮 loss 不降反升，先查梯度符号、学习率和 loss 归约，而不是换模型。

官方示例固定 `w=5`、`b=0` 只是为了让曲线好读；真实训练要用随机初始化，否则对称性和坏初始值问题会被掩盖。另外，训练前先算一次初始 loss、画一下预测线和数据，是成本最低的 sanity check：如果初始 loss 就是 NaN 或大得离谱，循环写得再对也没用。

## 每一步发生什么

1. 取一个 batch 的 `x, y`；
2. 前向：`logits = model(x, training=True)`；
3. 算损失：`loss = loss_fn(y, logits)`；
4. 求梯度：`grads = tape.gradient(loss, model.trainable_variables)`；
5. 更新参数：`optimizer.apply_gradients(zip(grads, model.trainable_variables))`；
6. 更新指标，记录日志。

`training=True` 不是可有可无的：Dropout 只在训练时生效，BatchNorm 在训练和推理时统计方式不同。验证/推理传 `training=False`。

### 不用 optimizer 的版本

官方先不引入优化器，用最原始的三行展示「更新」到底是什么：

```python
with tf.GradientTape() as tape:
    current_loss = loss_fn(y, model(x))
dw, db = tape.gradient(current_loss, [model.w, model.b])
model.w.assign_sub(learning_rate * dw)
model.b.assign_sub(learning_rate * db)
```

- `GradientTape` 默认自动监视 `trainable=True` 的 `tf.Variable`，所以 `model.w`/`model.b` 不用 `watch`；普通张量（比如想对输入求梯度）才需要。
- `assign_sub(lr * grad)` 就是 SGD 的公式 `w ← w - lr * g`，原地修改变量；写成 `w = w - lr * g` 只会得到一个新张量，变量本身没变。
- `optimizer.apply_gradients` 做的是同一件事，外加动量/二阶矩、`iterations` 计数、梯度裁剪等簿记；`optimizer.minimize(loss, var_list)` 再把 tape 和求导也包进去。
- 手动更新只适合教学和极小模型；一旦需要 Momentum/Adam、混合精度、梯度累积，直接用优化器，不要自己维护状态。

tape 的 watch、`persistent`、`None` 梯度等边界见 [自动微分](autodiff.md)。

### loss 的归约方式和组成

训练循环里最容易静默出错的是 loss，不是梯度：

- `tf.keras.losses.MeanSquaredError()` 默认 `reduction=SUM_OVER_BATCH_SIZE`，即先对 batch 求和再除以样本数；`tf.reduce_mean(tf.square(...))` 在单输出时等价。
- 如果用 `reduction=SUM`，梯度会随 batch size 线性放大；换 batch size 或做梯度累积时必须同步缩放，否则等效学习率变了。
- 自定义循环只算「预测 loss」不够：层里的正则化损失在 `model.losses` 里，`fit` 会自动加，手写循环要写 `loss += sum(model.losses)`，否则 L2/权重衰减看起来配置了却没生效。
- 多输出/多任务要把多个 loss 加权合成一个标量再求导；`loss_fn` 返回 dict/list 时不能直接 `tape.gradient`。
- 样本权重、类别权重、`sample_weight` 在自定义循环里不会自动应用；`fit` 会按约定传给 loss。

判断 loss 是否「对」的一个办法：用同一个 batch、同一组初始权重，手写循环和 `fit` 各跑一步，比较更新后的变量；数值不一致通常就是归约方式、正则项或 batch 划分不同。

### 附加损失与中间监督

主损失通常由 `compile(loss=...)` 指定，但模型内部也可以产生损失。常见来源有四类：

- 层里的正则项：`kernel_regularizer`、`activity_regularizer`；
- 自定义层在前向中算出的辅助损失，例如 `self.add_loss(...)`；
- 辅助分类头 / 多任务 / deep supervision：中间层也要有监督信号；
- 把损失直接写进层里：如 `LogisticEndpoint` 用 targets 输入在层内算 BCE。

这些损失不经过 `compile`，但会进入 `model.losses`，`fit` 会自动把它们加到总损失里。

#### add_loss：把损失挂到模型上

```python
class ActivityRegularization(tf.keras.layers.Layer):
    def call(self, inputs):
        self.add_loss(tf.reduce_sum(inputs) * 0.1)
        return inputs
```

`add_loss` 不返回损失，也不改变前向结果；它把张量登记到 `_losses`，模型递归收集后暴露为 `model.losses`。总损失是：

```text
total_loss = compile 指定的 loss + sum(model.losses)
```

`model.losses` 里既有 `add_loss` 的项，也有权重正则、活动正则的项。

#### 层上添加 vs 模型上添加

| | 层上 `self.add_loss` | 模型上 `model.add_loss` |
|---|---|---|
| 写在哪 | `Layer.call` 里 | 模型对象上，Functional 建图后 |
| 归属 | 该层 | 顶层模型 |
| 触发 | 每次前向经过该层 | 手动调用时 |
| 共享层 | 每调用一次加一次 | 只加一次 |
| 作用域 | 只能看该层输入/输出 | 可看整张图的张量 |

- 层上适合：活动正则、该层自己的辅助损失、可复用模块。
- 模型上适合：跨分支/多输出组合、临时实验、没有合适自定义层可放。
- 子类化 Model 的 `call` 里写 `self.add_loss`，语义上就是模型级。
- `add_loss` 必须在有前向张量之后调用；不要放在 `__init__` 里。

#### compile(loss=None) 的条件

Keras 允许 `compile(optimizer=...)` 不传 `loss`，前提是模型里至少有一项损失（`add_loss` 或正则项）。此时总损失就是 `sum(model.losses)`。

监督信号完全在模型里时，才可以省略 `compile` 的 `loss`。正则项只是约束，不能代替监督信号。普通「输出 + 标签」的模型，主损失仍要传给 `compile`；`add_loss` 通常只是正则/辅助项。两者都传时，Keras 会相加，不会冲突，但要注意是否重复计算。

如果既没有 `compile` loss，模型里也没有任何损失，就没有可优化的目标，不要依赖这种写法。

#### add_metric 不是损失

`add_metric` 只记录指标，不参与梯度：

```python
self.add_metric(tf.reduce_mean(inputs), name="mean_activation", aggregation="mean")
```

`add_loss` 决定参数怎么更新；`add_metric` 只影响日志和 `model.metrics`。`fit` 会把 `add_metric` 纳入日志；自定义循环要自己 reset 和读取。

#### 自定义循环里怎么加

`model.losses` 在前向之后才有值，所以要放在 tape 内、前向之后：

```python
with tf.GradientTape() as tape:
    logits = model(x, training=True)
    loss = loss_fn(y, logits)
    if model.losses:
        loss += tf.add_n(model.losses)
```

`tf.add_n([])` 会报错，所以先判断空列表；如果所有损失都来自 `add_loss`，也可以直接令 `loss = tf.add_n(model.losses)`。

更稳的写法是沿用 Keras 的 `compiled_loss`：

```python
loss = model.compiled_loss(y, logits, regularization_losses=model.losses)
```

在 `train_step` 里则写成：

```python
loss = self.compiled_loss(y, y_pred, regularization_losses=self.losses)
```

#### 坑

- 在 `__init__` 里 `add_loss`：此时还没有前向张量，图也未必建好。
- `add_loss` 的张量不依赖模型输入/权重：梯度为空，损失不会推动任何参数。
- 共享层在 `call` 里 `add_loss`：两路调用会加两次，确认这是你要的。
- 自定义循环忘记 `sum(model.losses)`：正则/辅助损失静默失效。
- 在模型前向之前读 `model.losses`：拿到的是空列表或上一次的旧值。
- `compile(loss=None)` 但模型没有自带监督：没有可优化的目标。
- 手动 `model.add_loss` 的损失不一定会随模型配置保存；需要长期保存时，放在自定义层的 `call` 里更稳。

### tape 在训练循环里的三个边界

- 指标更新放在 tape 外：`train_loss.update_state(loss)` 不需要梯度，放在 tape 内只会让 tape 多记一堆无关运算，增加内存。
- 一个 tape 默认只调用一次 `gradient`；GAN 这种一步要多组梯度的场景用 `persistent=True`，并在最后 `del tape`。
- `tape.gradient` 对没有通路的变量返回 `None`；`apply_gradients` 遇到 `None` 会报错。要么检查过滤，要么先确认变量确实参与了前向。

## fit 和自定义循环对比

| 维度 | `model.fit` | 自定义循环 |
|---|---|---|
| 循环/批处理 | 自动 | 自己写 |
| 指标累计/打印 | 自动 | 自己维护 |
| 验证集 | 自动 | 自己写 |
| 回调 | 完整支持 | 手动调用或不用 |
| 特殊更新逻辑 | 受限 | 完全自由 |
| 逐 batch 调试 | 较难 | 容易 |
| 适合 | 绝大多数训练 | GAN、RL、多优化器、研究 |

`fit` 不是黑魔法，它做的就是上面那个循环。

### 官方对照：同一个循环跑 tf.Module 和 Keras Model

官方把上面的 `train()` 原封不动用在 `tf.keras.Model` 子类上也能跑，因为 Keras Model 最终继承自 Module。这个对照说明 `fit` 不是另一套训练机制，只是把同一循环产品化：

| 等价条件 | 手写循环 | Keras `fit` |
|---|---|---|
| batch 划分 | 自己按 batch 取 | 传 NumPy 数组时自动切；默认 `batch_size=32` |
| 更新次数 | `ceil(N/batch_size) × epochs` | 同样，但默认 32 会改变步数 |
| 优化器/学习率 | 自己建、自己调 | `compile(optimizer=...)` |
| loss 归约/正则项 | 自己算、自己加 `model.losses` | 自动 |
| 指标/验证/回调 | 自己写 | 自动 |
| 执行模式 | 默认 eager | step 默认 `tf.function` |

几个容易误读的细节：

- `fit(x, y, epochs=10, batch_size=1000)` 对 201 个样本是 1 step/epoch，和官方整批循环一致；如果省略 `batch_size`，默认 32，会变成 7 step/epoch，轨迹和最终值都不同。
- `compile(..., run_eagerly=False)` 是默认值，step 会编译成图；调试时设 `run_eagerly=True` 或 `tf.config.run_functions_eagerly(True)`，会明显变慢，确认后关掉。
- 官方页面说 Keras 在训练后打印 loss、第一行会显得较低；在 2.15 里更准确的口径是：`fit` 打印每轮训练 loss（各 step 前向 loss 的平均），和训练前单独算的初始 loss、`evaluate` 的评估 loss 都不同；单 batch 时第一行可能等于初始 loss，多 batch 时是整轮平均。对照手写循环看 `history.history['loss']`。
- `fit` 返回 `History`，曲线在 `history.history['loss']` / `['val_loss']`；Keras 模型还能直接 `save_weights("my_checkpoint")`，但那只保存权重，不含优化器状态。History 的字段、epoch 级平均和与回调 `logs` 的区别见 [训练 runbook · History 是什么](../training-runbook.md#history-是什么)。
- 官方对照里两边初始值、数据顺序、学习率都相同，才得到几乎相同的数值；只改 `fit` 的 batch size 或 loss 归约，就不能再逐行对比。

## 自定义循环的骨架

```python
for epoch in range(epochs):
    for x, y in train_ds:
        with tf.GradientTape() as tape:
            logits = model(x, training=True)
            loss = loss_fn(y, logits)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        train_loss(loss)
        train_acc(y, logits)
    # 每个 epoch 结束：打印、重置指标、跑验证
```

细节：

- 指标对象（如 `tf.keras.metrics.Mean`）会跨 step 累计，每个 epoch 结束要 `reset_state()`。
- 验证用单独的指标对象，`training=False`，不需要 tape。
- 多个输出/损失时，loss 要合成标量再求导。
- 梯度裁剪、梯度累积、学习率调度都插在 `apply_gradients` 前后。
- `optimizer.apply_gradients` 只更新传入的变量；传 `None` 梯度会报错，需要过滤。

## 优化器内部在做什么

| 优化器 | 核心更新 | 额外状态 | 特点 |
|---|---|---|---|
| SGD | `w = w - lr * g` | 无 | 简单、噪声大 |
| Momentum | 累积速度项 | 速度 | 减少震荡 |
| Adam | 一阶矩 m、二阶矩 v + 偏差修正 | m、v | 自适应学习率，常用 |
| AdamW | Adam + 解耦权重衰减 | m、v | 正则更清晰 |

优化器状态（m、v、动量）也是变量，会随 checkpoint 保存/恢复。换了优化器或恢复训练时没恢复状态，训练曲线可能突变。

补充几个和训练循环直接相关的状态：

- `optimizer.iterations` 是优化器自己的变量，`apply_gradients` 每调用一次加 1；学习率调度器通常按它算步数。它和动量/二阶矩一样，只有 optimizer 在 checkpoint 的可达对象里才会被保存：原生 Module 要显式 `tf.train.Checkpoint(model=model, optimizer=optimizer)`，Keras 模型 compile 后 optimizer 通常挂在模型上，但显式列出更稳。
- `optimizer.learning_rate` 在 2.15 里可能是变量，也可能是学习率 schedule；改变量用 `assign`，用 schedule 就按它的约定设置。不要只在 Python 侧改一个数字，已经 trace 的 step 不会自动跟着变。
- 梯度裁剪可以配在优化器上（`clipnorm`、`clipvalue`），也可以在 `apply_gradients` 前用 `tf.clip_by_global_norm`；前者按变量裁剪，后者按全局范数，数值行为不同。
- L2 正则（加在 loss 里，进 `model.losses`）和 AdamW 的解耦权重衰减不是一回事：前者进梯度，后者直接缩权重；不要同时开两份还以为是一份。
- `optimizer.minimize(loss, var_list)` 等价于 tape 内求 loss、tape 外求梯度再 `apply_gradients`，适合不需要检查梯度的简单场景；要梯度裁剪、梯度累积或看梯度，就自己写。

## 数据管道

训练循环通常用 `tf.data.Dataset`：

- `batch` 组批；
- `shuffle` 打乱；
- `prefetch` 让数据准备和计算重叠；
- `map` 做预处理，`num_parallel_calls` 并行；
- `cache` 缓存小数据集；
- `repeat` 循环；
- `drop_remainder` 丢掉不满的 batch。

数据管道做得好，GPU 不会等数据；做不好，模型再快也会被输入拖住。对 MCU 项目，训练侧的数据管道和端侧预处理必须同构：归一化、通道顺序、采样窗口、标签顺序都要一致。

### 链式调用的顺序

`tf.data` 的顺序会改变语义，不只是性能：

- 训练集先 `shuffle` 再 `batch`；反过来只打乱 batch 的顺序，batch 内部仍是连续样本。
- `shuffle(buffer_size)` 的 buffer 至少要覆盖数据规模才接近真随机；太小只在小窗口内打乱。`seed` + `reshuffle_each_iteration=False` 可以固定每轮顺序。
- 逐样本的 `map` 放在 `batch` 前；能向量化的运算放在 `batch` 后，一次处理整批更快。
- `cache` 放在昂贵的 `map` 之后、`shuffle` 之前，缓存预处理结果；数据集大到放不下内存时不要用。
- `prefetch(tf.data.AUTOTUNE)` 放链尾；`num_parallel_calls=tf.data.AUTOTUNE` 给 `map`。
- `repeat` 的位置决定 epoch 边界；自定义循环里如果先 `repeat`，就要自己数 step 或按 `steps_per_epoch` 截断，否则内层循环永远不结束。
- `drop_remainder=True` 时每轮 step 数是 `floor(N/batch_size)`；不丢时是 `ceil`，最后一个 batch 可能只有 1 个样本，BatchNorm 的统计会不稳定，甚至报错。
- 用了 `filter` 后 `cardinality` 可能未知，`fit`/自定义循环要显式给 `steps_per_epoch`。

## 验证、过拟合和保存

- 每个 epoch 在验证集上算 loss 和指标，使用 `training=False`。
- 训练 loss 降、验证 loss 升，是过拟合的信号。
- EarlyStopping 在验证指标不再改善时停；`restore_best_weights=True` 恢复到最好一轮。
- ModelCheckpoint 保存最好的一轮；恢复训练时要同时恢复优化器状态。
- 最终用测试集评估一次，不要拿测试集调参。
- 数据划分要按真实场景：按人、按场次、按设备划分，避免同一段数据的相邻窗口同时出现在训练和测试里。

### 回调与评估的边界

- `validation_split=0.2` 取的是**末尾** 20%，不是随机抽样；数据有时间/设备顺序时会切出分布不同的验证集，时间序列更不能随便用。
- `ModelCheckpoint(..., save_best_only=True, monitor='val_loss')` 默认保存完整模型；`save_weights_only=True` 只存权重。恢复训练还要优化器状态：完整 `.keras`/SavedModel 通常包含，纯权重或只存变量的 checkpoint 不包含；用 `tf.train.Checkpoint` 时要把 optimizer 一起传进去。
- `EarlyStopping(patience=..., min_delta=..., restore_best_weights=True)` 的 `patience` 是「连续多少轮没改善」，不是总轮数；`restore_best_weights` 只恢复权重，不恢复优化器状态。
- `model.evaluate` 返回 loss + metrics 的标量列表；`model.predict` 只返回输出数组，不返回 loss，且默认按 batch 32 推理。
- 自定义循环的验证要单独建指标对象、`training=False`、不建 tape；每个 epoch 结束 `reset_state()`，否则验证指标会跨轮累计。
- 回调依赖 `logs` 字典（如 `val_loss`）；自定义循环不调 `callbacks` 就不会有 EarlyStopping/Checkpoint，需要自己按同样逻辑实现。

## 和 tf.function 的关系

自定义循环的 `train_step` 通常用 `@tf.function` 包装：

- 第一次调用 tracing，慢是正常的；
- 变量在函数外创建；
- Python 参数（比如 `training` 标志）变化会重录，必要时用 Tensor 或拆成两个函数；
- 不要在 train_step 里创建变量或做 Python 副作用；
- 用 `input_signature` 固定输入规格，避免 batch shape 变化重录。

补充几个训练场景常用的：

- `@tf.function(reduce_retracing=True)` 让形状相近的调用复用同一张图，减少 batch 变化导致的重录；更严格的做法仍是 `input_signature`。tracing 的完整机制见 [图和函数](intro_to_graphs.md)。
- 调试时不要删 `@tf.function`，用 `model.compile(run_eagerly=True)` 或 `tf.config.run_functions_eagerly(True)`；前者只影响 `fit`/`evaluate`/`predict`，后者影响全局。确认问题后关掉，否则训练会慢很多。
- `tf.function` 里不能用 `.numpy()`、不能随意 `print` 张量值；用 `tf.print`、`tf.debugging`。依赖张量值的 Python `if` 会被 AutoGraph 尝试转换，转换不了就报错；明确用 `tf.cond`/`tf.while_loop` 更可控。
- 第一次 tracing 的慢只发生一次；如果每步都慢，先看 `experimental_get_tracing_count()` 和输入 shape 是否在变。

## 可复现性

- `tf.keras.utils.set_random_seed(42)` 固定 Python、NumPy、TF 的随机种子。
- 数据打乱、权重初始化、Dropout 都受种子影响。
- GPU 上某些算子是非确定性的；需要严格复现时设置 `tf.config.experimental.enable_op_determinism()`，但会慢。
- `Dataset.shuffle(seed=42, reshuffle_each_iteration=False)` 固定数据顺序；只设全局种子而每轮重新 shuffle，顺序仍会变。
- `enable_op_determinism()` 会让没有确定性实现的算子直接报错，而不是悄悄给出不确定结果；分布式/多线程归约、GPU 原子加是常见来源。同一份代码在不同 CPU/GPU、不同 TF/cuDNN 版本上也不一定完全复现，记录环境比追求 bitwise 一致更实际。
- 记录数据版本、划分方式、超参数、环境版本，比只记种子更有用。

## 调试训练

| 现象 | 常见原因 | 先查什么 |
|---|---|---|
| loss NaN | 学习率太大、数值不稳、log(0)、除 0 | 降 lr、检查输入范围、加 epsilon |
| loss 不降 | lr 太小、标签错、预处理不一致、断梯度 | 小 batch 过拟合、打印梯度 |
| 训练高验证低 | 过拟合、数据泄漏、分布不一致 | 划分方式、正则、早停 |
| 训练低验证也低 | 欠拟合、容量不够、训练不足 | 模型容量、特征、epoch |
| 速度慢 | 数据管道瓶颈、重录、小算子多 | prefetch、tracing 计数、profile |
| 验证 loss 比训练低 | Dropout/BN 训练模式、验证集更容易、数据泄漏 | 确认 `training` 标志、划分方式 |
| `fit` 第一条 loss 和预期对不上 | 训练 loss 是 step 平均，不是初始/评估 loss | 看 `history`、训练前单独算一次 |
| 梯度为 `None` / 参数不动 | 变量没参与前向、被 `stop_gradient`、计算在 tape 外 | 打印梯度、检查 tape 范围 |
| loss 有 NaN 但没报错 | 后续算子掩盖、log(0)、除零 | `tf.debugging.enable_check_numerics()` |
| step 时间忽快忽慢 | 验证/checkpoint 插入、重录、数据管道抖动 | 分阶段计时、看 tracing 计数 |
| 启动时报 libnvinfer/TensorRT 警告 | 缺少可选的 TensorRT 库 | 不用管；不用 TensorRT 就不影响训练 |

先在一个小 batch 上过拟合：如果连几个样本都学不会，先查代码而不是调参。数值异常时 `tf.debugging.enable_check_numerics()` 能让出错的 op 直接停下，比等 NaN 传遍全模型再查容易得多。

## 常见坑

- 忘记 `training=True/False`，Dropout/BatchNorm 行为错。
- 指标不 reset，跨 epoch 累计。
- 验证集用了 `training=True`。
- 在 train_step 里创建变量。
- Python 参数变化导致反复 tracing。
- 数据管道没有 prefetch，GPU 等数据。
- 只保存权重，没有保存优化器状态，恢复训练曲线跳变。
- 用测试集调参，导致最终评估虚高。
- loss 用 `SUM` 归约却按 `MEAN` 调学习率；换 batch size 后等效步长变了。
- 忘记把 `model.losses` 加进总 loss，正则化静默失效。
- 在 `__init__` 里 `add_loss`，或在前向之前读 `model.losses`。
- `compile(loss=None)` 但模型没有自带监督损失。
- 在 tape 内更新指标，白白记录无关运算。
- 训练和验证共用一组指标对象，验证值被训练值污染。
- 以为 `fit` 默认 batch_size 和手写循环一样；默认是 32。
- 训练函数已经 trace 后改动 `layer.trainable`，没有重新 `compile`，优化器仍按旧的变量集合更新（Keras 2.x）。
- 手动 `assign_sub` 时把符号写反，或忘了乘学习率。

## 掌握标准

1. sample / batch / step / epoch 的关系，以及 steps 怎么算。
2. 每步的前向、loss、梯度、更新四件事。
3. `fit` 帮你做了什么；什么时候需要自定义循环。
4. 标准自定义循环由哪几部分组成。
5. 指标为什么要 reset；验证为什么要 `training=False`。
6. 优化器状态为什么也是变量，为什么要跟 checkpoint 一起保存。
7. loss 的归约方式（`SUM` / `MEAN` / `SUM_OVER_BATCH_SIZE`），以及正则项 `model.losses` 为什么手写循环要自己加。
8. `GradientTape` 自动监视哪些变量、普通张量为什么要 `watch`、梯度为什么会是 `None`。
9. `fit` 的默认 `batch_size=32`、`run_eagerly`、`History`，以及它和手写循环等价的条件。
10. `add_loss` / `model.losses` 的组成，层上与模型上的区别，`compile(loss=None)` 的条件。

### 应该理解

- mini-batch 梯度下降的噪声/稳定性权衡。
- SGD / Momentum / Adam 的差别。
- 优化器的 `iterations`、学习率调度和梯度裁剪分别在哪里生效。
- L2 正则和 AdamW 解耦权重衰减的区别。
- 数据管道为什么影响 GPU 利用率；`shuffle`/`batch`/`prefetch` 的顺序为什么重要。
- EarlyStopping / ModelCheckpoint 在做什么，它们恢复/不恢复哪些状态。
- 重录为什么会让训练变慢。

### 知道即可

- 梯度累积的写法；
- 分布式训练策略；
- 混合精度与 loss scaling；
- 学习率调度的具体实现；
- `jit_compile`/XLA、`tf.profiler` 的使用；
- 确定性开关的底层原因。

## 和 ESP32 路线的关系

训练循环完全在 PC 上，板端不参与。循环怎么写不影响 TFLite 转换；影响部署的是最终的模型结构和权重。QAT（量化感知训练）会把 fake quant 放进训练图，那是另一套循环，属于进阶。

落到 ESP32 路线上：

- 训练时的 batch size、学习率、epoch 只影响最后得到的权重；部署图里没有优化器、没有 tape、没有 `tf.data`。
- 转 TFLite 时输入 batch 通常固定为 1；训练用动态 batch 没问题，导出前把输入 shape 固定下来。
- QAT 的 fake quant 必须留在前向图里，训练循环不能把它们优化掉；先用普通训练把模型和预处理跑对，再上 QAT。
- 训练侧的数据顺序、归一化和端侧预处理保持一致，比多训几轮更能缩小 PC 与板端的差距。

## 记住

`fit` 不是黑魔法，它做的就是上面那个循环。
自定义循环的意义是控制和可观测性，不是「更高级」。
先把一个 epoch 跑对，再谈多卡、混合精度和分布式。
训练和端侧预处理同构，比多训几轮更重要。

官方页面：<https://www.tensorflow.org/guide/basic_training_loops?hl=zh-cn>

延伸阅读：<https://www.tensorflow.org/tutorials/customization/custom_training_walkthrough?hl=zh-cn>（自定义训练演练）、<https://www.tensorflow.org/guide/keras/writing_a_training_loop_from_scratch?hl=zh-cn>（从零写 Keras 训练循环）、<https://www.tensorflow.org/guide/keras/train_and_evaluate?hl=zh-cn>（Keras 训练与评估）。
