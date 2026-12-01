# TensorFlow 基础知识（官方指南通俗笔记）

> 对应 TensorFlow 官方指南左侧「TensorFlow basics / TensorFlow 基础知识」中的 12 个主题。
> 版本：TensorFlow 2.15.1 / Keras 2.15。
> 定位：每篇按「机制 → 边界 → 常见坑 → 与训练/部署的关系」展开，用通俗的中文讲清楚，不逐字翻译，不堆源码示例；细节以每篇末尾的官方链接为准。
> 英文站现在把 Tensor slicing、Advanced autodiff、Ragged/Sparse tensor、NumPy API 放在「TensorFlow in depth」分组，中文旧版侧栏把它们都归在基础知识下；这里按截图顺序收齐。

## 这组笔记解决什么

官方指南按概念组织，适合查 API；这份笔记按「先建立心智模型，再看和训练/部署的关系」组织，适合从头读一遍，也适合遇到问题时回查。

它和仓库里其他文件的分工：

- `../concepts.md`：整个学习路线的概念地图；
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

## 和 ESP32 部署的关系

- 训练和调试在 eager 下完成；
- 训练步用 `tf.function` 包装，第一次 tracing 会慢，之后复用图；
- 导出 SavedModel / 转 TFLite 依赖图，不依赖 Python；
- 部署端没有 Variable、没有梯度、没有 tf.function 的 Python 部分；
- 不规则/稀疏张量、NumPy API 这些 PC 端便利工具，转 TFLite 前通常要回到普通稠密张量。

官方章节入口（Overview）：<https://www.tensorflow.org/guide/basics?hl=zh-cn>
