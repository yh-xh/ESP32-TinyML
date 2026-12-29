# ESP32 TinyML：从训练到 TFLite Micro

> 目标：把模型训练、int8 量化，并部署到 XIAO ESP32-S3 / ESP32-C5 的 TFLite Micro + esp-nn 上。
> 环境：TensorFlow 2.15.1 / Keras 2.15 / ESP-IDF 5.5.x / esp-tflite-micro / esp-nn。

## 从哪里开始

| 想做什么 | 入口 |
|---|---|
| 直接看完整部署链路、两个案例和实测数据 | [deployment/README.md](deployment/README.md) |
| 从零开始学 TensorFlow / Keras | [learning/README.md](learning/README.md) |
| 查 TensorFlow、Keras、TFLite、TFLM 的关系与边界 | [docs/tensorflow.md](docs/tensorflow.md) |
| 看官方基础章节的通俗笔记和架构图 | [learning/tensorflow-basics/README.md](learning/tensorflow-basics/README.md) |
| 学 tf.data 输入流水线 | [learning/tfdata.md](learning/tfdata.md) |
| 按步骤训练并保存模型 | [learning/training-runbook.md](learning/training-runbook.md) |
| 做迁移学习与微调 | [learning/transfer-learning.md](learning/transfer-learning.md) |
| 理解 TFLM tensor arena 内存 | [learning/arena.md](learning/arena.md) |
| 看 Keras 指南的 6 张主题图 | [learning/keras/README.md](learning/keras/README.md) |
| 直接跑练习 | [learning/practice/README.md](learning/practice/README.md) |

## 目录

```text
deployment/                 # TFLM + esp-nn 端到端部署笔记（C5 手势 / S3 人形检测）
docs/                       # TensorFlow 生态与格式参考
learning/                   # 学习路线、概念、官方基础、Keras 指南、动手练习
├── README.md               # 从零开始的学习路线
├── concepts.md             # 概念速查
├── python-notes.md         # Python 语法与报错
├── training-runbook.md     # 训练与保存操作步骤
├── transfer-learning.md    # 迁移学习与微调
├── tfdata.md               # tf.data 输入流水线笔记
├── arena.md                # TFLM tensor arena 内存、估算与排查
├── tensorflow-basics/      # 官方基础章节笔记 + 12 张章节图
├── keras/                  # Keras 指南 6 张主题图
└── practice/               # 01–08 动手练习
```

## 快速开始

```bash
conda activate tf-esp
python learning/practice/01-first-run/first_run.py
```

## 推荐顺序

1. 先读 [learning/README.md](learning/README.md) 的路线和阶段验收；
2. 跑 `learning/practice/01` 到 `08`，遇到概念查 [learning/concepts.md](learning/concepts.md)；
3. 需要系统补基础时读 [learning/tensorflow-basics/](learning/tensorflow-basics/README.md)；
4. 要导出、量化、上板时读 [deployment/README.md](deployment/README.md)。

## 两个案例

- **ESP32-C5 手势识别**：IMU、3 分类、float32 模型，验证完整链路；float32 不走 esp-nn。
- **XIAO ESP32-S3 人形检测**：OV2640 96×96、2 分类、int8 模型，验证量化和 esp-nn 性能。

具体参数、产物大小、arena 和实测数据都在 [deployment/README.md](deployment/README.md)。
