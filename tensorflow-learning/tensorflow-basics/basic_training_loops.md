# 训练循环（Training loops）

[← 返回目录](README.md)

## 一句话

训练循环就是把「前向 → 损失 → 梯度 → 更新」重复很多次；`fit` 是封装好的循环，自定义循环是把封装拆开自己写。

## 训练到底在优化什么

模型是一组参数（变量）定义的函数。训练要在这组参数上最小化训练集上的平均损失：

```text
minimize  (1/N) * Σ loss(model(x_i), y_i)
```

实际做法不是一次看完全部数据，而是：

- 取一小批（batch）样本；
- 用当前参数前向算 loss；
- 反向算梯度；
- 沿梯度反方向更新参数；
- 重复。

这叫 mini-batch 梯度下降。batch 越大，梯度越稳、单步越慢；batch 越小，噪声越大、更新越频繁。

## 四个基本单位

- **sample**：一条数据；
- **batch**：一次喂给模型的一组样本；
- **step**：一次参数更新，通常对应一个 batch；
- **epoch**：把训练集完整过一遍。

关系：

```text
steps_per_epoch = ceil(样本数 / batch_size)
总更新次数      = steps_per_epoch × epochs
```

最后一个 batch 可能不满；是否丢掉用 `drop_remainder` 控制。对训练影响不大，对固定 shape 的 TFLite 模型有影响。

## 每一步发生什么

1. 取一个 batch 的 `x, y`；
2. 前向：`logits = model(x, training=True)`；
3. 算损失：`loss = loss_fn(y, logits)`；
4. 求梯度：`grads = tape.gradient(loss, model.trainable_variables)`；
5. 更新参数：`optimizer.apply_gradients(zip(grads, model.trainable_variables))`；
6. 更新指标，记录日志。

`training=True` 不是可有可无的：Dropout 只在训练时生效，BatchNorm 在训练和推理时统计方式不同。验证/推理传 `training=False`。

## fit 帮你做了什么

`model.fit(dataset, epochs=..., validation_data=...)` 内部完成了：

- 遍历 epoch 和 batch；
- 前向、损失、反向、更新；
- 指标累计和打印；
- 验证集评估；
- 回调：EarlyStopping、ModelCheckpoint、TensorBoard、ReduceLROnPlateau 等；
- 分布式策略、混合精度等外围处理。

绝大多数训练用 `fit` 就够了。自定义循环的价值在于：

- 需要特殊更新逻辑（GAN、强化学习、对比学习、多优化器）；
- 逐 batch 调试、查看梯度/中间值；
- 需要精细控制数据流和更新时机；
- 想看清训练到底发生了什么。

`fit` 不是黑魔法，它做的就是上面那个循环。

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

优化器不只是「减去梯度」：

- **SGD**：`w = w - lr * g`。
- **Momentum**：累积一个速度项，减少震荡。
- **Adam**：维护一阶矩 m 和二阶矩 v，做偏差修正，按参数自适应缩放学习率。
- **权重衰减 / AdamW**：把权重衰减和梯度更新解耦。
- **学习率调度**：按 epoch/step 改变 lr，如余弦退火、warmup、ReduceLROnPlateau。

优化器状态（m、v、动量）也是变量，会随 checkpoint 保存/恢复。换了优化器或恢复训练时没恢复状态，训练曲线可能突变。

## 数据管道

训练循环不直接处理 NumPy 数组，通常用 `tf.data.Dataset`：

- `batch` 组批；
- `shuffle` 打乱；
- `prefetch` 让数据准备和计算重叠；
- `map` 做预处理，`num_parallel_calls` 并行；
- `cache` 缓存小数据集；
- `repeat` 循环；
- `drop_remainder` 丢掉不满的 batch。

数据管道做得好，GPU 不会等数据；做不好，模型再快也会被输入拖住。对 MCU 项目，训练侧的数据管道和端侧预处理必须同构：归一化、通道顺序、采样窗口、标签顺序都要一致。

## 验证、过拟合和保存

- 每个 epoch 在验证集上算 loss 和指标，使用 `training=False`。
- 训练 loss 降、验证 loss 升，是过拟合的信号。
- EarlyStopping 在验证指标不再改善时停；`restore_best_weights=True` 恢复到最好一轮。
- ModelCheckpoint 保存最好的一轮；恢复训练时要同时恢复优化器状态。
- 最终用测试集评估一次，不要拿测试集调参。
- 数据划分要按真实场景：按人、按场次、按设备划分，避免同一段数据的相邻窗口同时出现在训练和测试里。

## 和 tf.function 的关系

自定义循环的 `train_step` 通常用 `@tf.function` 包装：

- 第一次调用 tracing，慢是正常的；
- 变量在函数外创建；
- Python 参数（比如 `training` 标志）变化会重录，必要时用 Tensor 或拆成两个函数；
- 不要在 train_step 里创建变量或做 Python 副作用；
- 用 `input_signature` 固定输入规格，避免 batch shape 变化重录。

## 可复现性

- `tf.keras.utils.set_random_seed(42)` 固定 Python、NumPy、TF 的随机种子。
- 数据打乱、权重初始化、Dropout 都受种子影响。
- GPU 上某些算子是非确定性的；需要严格复现时设置 `tf.config.experimental.enable_op_determinism()`，但会慢。
- 记录数据版本、划分方式、超参数、环境版本，比只记种子更有用。

## 调试训练

- loss 变 NaN：学习率太大、数值不稳、log(0)、除以 0；先降 lr、检查输入范围、加 epsilon。
- loss 不降：学习率太小、标签错、预处理不一致、模型结构断梯度。
- 训练 accuracy 高、验证低：过拟合、数据泄漏、分布不一致。
- 先在一个小 batch 上过拟合：如果连几个样本都学不会，先查代码而不是调参。
- 打印梯度范数、每层输出范围、学习率；比盲目加 epoch 有效。

## 和 ESP32 路线的关系

训练循环完全在 PC 上，板端不参与。循环怎么写不影响 TFLite 转换；影响部署的是最终的模型结构和权重。QAT（量化感知训练）会把 fake quant 放进训练图，那是另一套循环，属于进阶。

## 记住

`fit` 不是黑魔法，它做的就是上面那个循环。
自定义循环的意义是控制和可观测性，不是「更高级」。
先把一个 epoch 跑对，再谈多卡、混合精度和分布式。
训练和端侧预处理同构，比多训几轮更重要。

官方页面：<https://www.tensorflow.org/guide/basic_training_loops?hl=zh-cn>
