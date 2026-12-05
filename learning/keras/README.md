# Keras 指南图解

> 对应 TensorFlow 官方 Keras 指南中的 6 个章节，每章一张独立 SVG。
> 图的组织方式按章节内容决定，不套同一张模板；图中覆盖核心 API、边界条件、常见坑和部署注意事项。
> 官方页面：<https://www.tensorflow.org/guide/keras/train_and_evaluate?hl=zh-cn>

| # | 章节 | 图 | 一句话 |
|---|---|---|---|
| 1 | Sequential 模型 | [sequential_model.svg](sequential_model.svg) | 线性层栈；输入 shape 决定 build 与 summary |
| 2 | Functional API | [functional_api.svg](functional_api.svg) | 层组成的 DAG；多输入输出、共享层、分支合并 |
| 3 | 训练与评估 | [train_and_evaluate.svg](train_and_evaluate.svg) | compile → fit → evaluate → predict 全链路 + 核心基类/组件家族 |
| 4 | 通过子类化构建层和模型 | [custom_layers_and_models.svg](custom_layers_and_models.svg) | Layer 的 build/call、Model 训练/保存与序列化 |
| 5 | 保存与加载模型 | [serialization_and_saving.svg](serialization_and_saving.svg) | `.keras` / SavedModel / 权重 / 自定义对象 |
| 6 | 预处理层 | [preprocessing_layers.svg](preprocessing_layers.svg) | 文本/数值/类别/图像预处理、adapt 与部署 |

## 对应官方页面

- [Sequential 模型](https://www.tensorflow.org/guide/keras/sequential_model?hl=zh-cn)
- [Functional API](https://www.tensorflow.org/guide/keras/functional?hl=zh-cn)
- [训练与评估](https://www.tensorflow.org/guide/keras/train_and_evaluate?hl=zh-cn)
- [通过子类化构建新层和模型](https://www.tensorflow.org/guide/keras/custom_layers_and_models?hl=zh-cn)
- [保存和加载 Keras 模型](https://www.tensorflow.org/guide/keras/serialization_and_saving?hl=zh-cn)
- [使用预处理层](https://www.tensorflow.org/guide/keras/preprocessing_layers?hl=zh-cn)

> 这些图是阅读索引，不是官方文档的逐字翻译；细节以官方页面为准。
