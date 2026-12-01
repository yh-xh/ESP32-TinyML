# 训练循环（Training loops）

[← 返回目录](README.md)

## 一句话

训练循环就是把「前向 → 损失 → 梯度 → 更新」重复很多次；`fit` 是封装好的循环，自定义循环是把封装拆开自己写。

## 训练的基本单位

- **sample**：一条数据；
- **batch**：一次喂给模型的一组样本；
- **step**：一次参数更新，通常对应一个 batch；
- **epoch**：把训练集完整过一遍。

一个 epoch 有若干个 step；训练通常跑多个 epoch。batch 大小决定一次更新用多少样本，也决定显存占用。

## 每一步发生什么

1. 取一个 batch 的 `x, y`；
2. 前向：`logits = model(x, training=True)`；
3. 算损失：`loss = loss_fn(y, logits)`；
4. 求梯度：`grads = tape.gradient(loss, model.trainable_variables)`；
5. 更新参数：`optimizer.apply_gradients(zip(grads, model.trainable_variables))`；
6. 更新指标，记录日志。

`training=True` 不是可有可无的：Dropout 只在训练时生效，BatchNorm 在训练和推理时统计方式不同。验证 / 推理要传 `training=False`。

## fit 帮你做了什么

`model.fit(dataset, epochs=..., validation_data=...)` 内部完成了：

- 遍历 epoch 和 batch；
- 前向、损失、反向、更新；
- 指标累计和打印；
- 验证集评估；
- 回调（EarlyStopping、ModelCheckpoint、TensorBoard 等）。

绝大多数训练用 `fit` 就够了。自定义循环的价值在于：需要特殊更新逻辑、多个优化器、GAN / 强化学习、逐 batch 调试，或者想看清训练到底发生了什么。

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

指标对象（如 `tf.keras.metrics.Mean`）会跨 step 累计，所以每个 epoch 结束要 `reset_state()`；验证用单独的指标对象。

## 和 tf.data 的关系

训练循环不直接处理 NumPy 数组，通常用 `tf.data.Dataset`：

- `batch` 组批；
- `shuffle` 打乱；
- `prefetch` 让数据准备和计算重叠；
- `map` 做预处理；
- `cache`、`repeat` 按需。

数据管道做得好，GPU 不会等数据；做不好，模型再快也会被输入拖住。

## 和 tf.function 的关系

自定义循环的 `train_step` 通常用 `@tf.function` 包装，把前向、反向、更新一起编译成图。注意：

- 第一次调用会 tracing，慢是正常的；
- 变量在函数外创建；
- Python 参数（比如 `training` 标志）变化会重录，必要时用 Tensor 或拆成两个函数；
- 不要在 train_step 里创建变量或做 Python 副作用。

## 验证、过拟合和保存

- 每个 epoch 在验证集上算 loss 和指标，使用 `training=False`；
- 训练 loss 降、验证 loss 升，是过拟合的信号；
- EarlyStopping 在验证指标不再改善时停；
- ModelCheckpoint 保存最好的一轮；
- 最终用测试集评估一次，不要拿测试集调参。

## 和 ESP32 路线的关系

训练循环完全在 PC 上，板端不参与。循环怎么写不影响 TFLite 转换；影响部署的是最终的模型结构和权重。QAT（量化感知训练）会把 fake quant 放进训练图，那是另一套循环，属于进阶。

## 记住

`fit` 不是黑魔法，它做的就是上面那个循环。
自定义循环的意义是控制和可观测性，不是「更高级」。
先把一个 epoch 跑对，再谈多卡、混合精度和分布式。

官方页面：<https://www.tensorflow.org/guide/basic_training_loops?hl=zh-cn>
