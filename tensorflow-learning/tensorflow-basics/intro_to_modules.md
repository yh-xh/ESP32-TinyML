# 模块、层和模型简介（Modules, layers, and models）

[← 返回目录](README.md)

## 一句话

模型 = 一个前向函数 + 一组可更新变量。`tf.Module` 是最小的变量容器，Keras Layer 在它之上加了 `build`/`call` 生命周期，Keras Model 再加训练和保存 API。

## 先建立心智模型

抽象地看，一个模型只有两部分：

- **前向函数**：输入张量，输出张量；
- **变量**：跨调用保留、训练时更新的状态。

所有“保存/恢复”方式，本质上是在保存这两样东西的不同组合：

- checkpoint：只保存变量值 + 对象路径；
- SavedModel：保存图（前向计算）+ 变量 + 输入签名；
- Keras `save`：保存结构 + 权重 + 训练配置。

理解这一点，后面的 Module / Layer / Model 和三种保存方式就不会混。

## 一、tf.Module：最小的变量容器

`tf.Module` 只做一件事：**把变量和子模块挂在对象属性上，自动收集**。

```python
class SimpleModule(tf.Module):
    def __init__(self, name=None):
        super().__init__(name=name)
        self.a_variable = tf.Variable(5.0, name="train_me")
        self.non_trainable_variable = tf.Variable(
            5.0, trainable=False, name="do_not_train_me"
        )

    def __call__(self, x):
        return self.a_variable * x + self.non_trainable_variable

simple_module = SimpleModule(name="simple")
simple_module(tf.constant(5.0))   # 5*5 + 5 = 30
```

要点：

- `tf.Variable` 赋值给 `self.xxx`，就被模块跟踪；`tf.Module` 子对象也递归跟踪。
- `variables` 是全部变量；`trainable_variables` 是可训练变量。
- `trainable=False` 的变量仍然参与前向、仍然被保存，只是优化器不会更新它。冻结层用的就是这个标记。
- `__call__` 没有任何魔法，就是让对象变成可调用；`module(x)` 等价于调用 `__call__`。
- `submodules` 递归列出子模块；保存/恢复依赖这个对象结构。

```text
SequentialModule
├── dense_1: Dense
│   ├── w
│   └── b
└── dense_2: Dense
    ├── w
    └── b
```

`my_model.variables` 的输出顺序由内部遍历/命名决定，**不是创建顺序**。不要依赖顺序，按名字或路径取。

`tf.Module` 没有：

- `build` 生命周期；
- `compile` / `fit` / `evaluate`；
- loss / metric / `training` 参数的自动处理；
- `get_config` / `from_config`。

它是“变量容器 + 前向”，不是训练框架。

## 二、Keras Layer：在 Module 上加生命周期

`tf.keras.layers.Layer` 继承 `tf.Module`，但把“建变量”和“前向”拆成了两个明确步骤：

```python
class FlexibleDense(tf.keras.layers.Layer):
    def __init__(self, out_features, **kwargs):
        super().__init__(**kwargs)
        self.out_features = out_features

    def build(self, input_shape):
        self.w = self.add_weight(
            shape=(input_shape[-1], self.out_features),
            initializer="glorot_uniform",
            name="w",
        )
        self.b = self.add_weight(
            shape=(self.out_features,), initializer="zeros", name="b"
        )

    def call(self, inputs):
        return tf.matmul(inputs, self.w) + self.b
```

### `__call__` 和 `call` 的分工

- 你写 `call`。
- Keras 实现 `__call__`。
- 调用 `layer(x)` 时，Keras 的 `__call__` 会做一堆簿记，然后调用 `call`：
  - 首次调用触发 `build(input_shape)`；
  - 处理 `training=True/False`；
  - 处理 mask、dtype、输入转换；
  - 收集层内部的 loss / metric；
  - 管理 name scope。

**不要直接调用 `layer.call(x)`**，否则会绕过这些逻辑。

### build 只在第一次调用时执行

`build` 的参数是**不含 batch 的输入形状**，只调用一次：

```text
flexible_dense = FlexibleDense(out_features=3)
flexible_dense.variables          # []，还没 build

flexible_dense([[2., 2., 2.], [3., 3., 3.]])
# 第一次调用 → build([3]) → 创建 w (3,3)、b (3,)

flexible_dense.variables          # [w, b]
```

之后输入形状不兼容时，Keras 会直接报错：

```text
Matrix size-incompatible: In[0]: [1,4], In[1]: [3,3]
```

这正是“等待创建变量”的正式版本。Keras 的 `Dense(units=...)` 只需要输出维度，输入维度由 `build` 从 `input_shape[-1]` 推出。

两条硬规则：

1. **不要在 `call` 里创建变量**。权重是层的状态，只建一次。
2. **不要在 `call` 里写依赖 Python 值的控制流**，除非你清楚它在 tracing 时会被定死。需要运行时分支用 TF 控制流。

### Keras Layer 比 Module 多出的能力

- 可选 loss；
- 可选 metric；
- 内置 `training` 参数，区分训练/推理；
- `get_config` / `from_config`，支持序列化和克隆；
- `add_weight` 统一处理跟踪、初始化、可训练性、保存。

### 混用警告

官方明确提醒：**Keras 有自己的一套变量收集机制，原始 `tf.Module` 嵌套在 Keras 层/模型里，可能不会被 Keras 收集用于训练或保存。**

规则很简单：

- 用 `tf.Module` 就全用 `tf.Module`；
- 用 Keras 就全用 Keras 层/模型，不要在 Keras 里塞原始 Module。

## 三、Keras Model：完整的训练 API

`tf.keras.Model` 继承 `Layer`，所以模型可以像层一样嵌套、保存；它额外提供：

- `compile`：绑定优化器、损失、指标；
- `fit` / `evaluate` / `predict`；
- `save` / `load_model`；
- 分布式训练、混合精度、回调等。

### 三种写法

**Sequential**：按顺序堆层，适合简单线性结构。

**Functional**：用 `Input` 和层调用连成有向图：

```python
inputs = tf.keras.Input(shape=[3])
x = FlexibleDense(3)(inputs)
x = FlexibleDense(2)(x)
model = tf.keras.Model(inputs=inputs, outputs=x)
model.summary()
```

参数量：`3*3+3 + 3*2+2 = 12 + 8 = 20`。输入 shape 在构造时确定，`summary()` 能直接看到每层输出 shape 和参数量。

**Subclassing**：继承 `Model`，写 `call`：

```python
class MySequentialModel(tf.keras.Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.dense_1 = FlexibleDense(3)
        self.dense_2 = FlexibleDense(2)

    def call(self, x):
        return self.dense_2(self.dense_1(x))
```

最 Python 化，适合需要自定义控制流的模型；输入 shape 在第一次调用时才确定。子类化模型不需要 `InputLayer`，即使写了也会被忽略。

### 选择建议

- 简单堆叠：Sequential；
- 多输入/多输出/分支/跳连：Functional；
- 自定义训练逻辑、动态结构：Subclassing。

结构越声明式，shape 越早暴露，序列化和 TFLite 转换越省心。

## 四、tf.Module / Layer / Model 对比

| 维度 | tf.Module | Keras Layer | Keras Model |
|---|---|---|---|
| 定位 | 最小容器，只负责变量收集 | 可复用的层 | 完整模型 |
| 继承关系 | 基类 | 继承 `tf.Module` | 继承 `Layer` |
| 前向方法 | 自己写 `__call__` | 写 `call`，由 Keras `__call__` 调用 | 同 Layer |
| 变量创建 | `__init__` / `__call__` 手动 | `build` + `add_weight`（推荐） | 同 Layer |
| build 生命周期 | 没有，自己用 `is_built` 模拟 | 有，首次调用执行一次 | 有 |
| 训练 API | 没有 | 部分：losses、metrics、`training` | 完整：`compile` / `fit` / `evaluate` / `predict` |
| 序列化 | checkpoint / SavedModel；类自己维护 | `get_config` / `from_config` | `save` / `load_model` |
| 适合 | 理解底层、自定义基础设施 | 自定义层、可复用模块 | 训练和部署 |

## 五、保存和恢复：三种方式不要混

| 方式 | 保存什么 | 需要原 Python 类吗 | 典型用途 |
|---|---|---|---|
| checkpoint | 变量值 + 对象路径 | 需要同结构对象 | 续训、保存最优权重 |
| SavedModel | 图 + 变量 + 签名 + 资源 | 不需要 | 部署、分享、转 TFLite |
| Keras `save` | 结构 + 权重 + 编译配置（取决于格式） | 需要 Keras | Keras 日常工作流 |

### checkpoint

```python
checkpoint = tf.train.Checkpoint(model=model)
checkpoint.write("my_checkpoint")
```

保存的是变量值和对象路径，例如：

```text
model/dense_1/w/.ATTRIBUTES/VARIABLE_VALUE
```

不保存：Python 类、前向代码、计算图、输入签名。

恢复时必须先构造结构相同的 Python 模型，再 `restore`。路径不匹配会漏变量。长时间训练用 `tf.train.CheckpointManager` 管理最近/最优的 checkpoint。

### SavedModel

```python
tf.saved_model.save(model, "the_saved_model")
```

目录里：

- `saved_model.pb`：图/函数和签名；
- `variables/`：变量 checkpoint；
- `assets/`：额外资源；
- `fingerprint.pb`：指纹。

加载：

```python
loaded = tf.saved_model.load("the_saved_model")
isinstance(loaded, MySequentialModel)   # False
```

它返回 TF 内部对象，不是原来的类。签名在保存时固定，加载后不能随意新增。适合没有 Python 原类的环境、TF Serving、TFLite 转换。

### Keras save

```python
model.save("model.keras")
reconstructed = tf.keras.models.load_model("model.keras")
```

`.keras` 保存结构、权重和编译配置；加载后还是 Keras 模型。如果保存时没有 `compile`，会提示 “No training configuration found”，推理仍可用，但重新训练前要重新 `compile`。

### 和 @tf.function 的关系

- `@tf.function` 把 `call` / `__call__` 追踪成图；
- 每个唯一签名一张图；
- SavedModel 里的函数就是这些 ConcreteFunction / 签名；
- TFLite Converter 需要图（Keras 模型、SavedModel 或 ConcreteFunction），不是 Python 对象；
- 部署后没有 Python、没有变量、没有 checkpoint，只有 `.tflite` 里的算子、权重和量化参数。

## 六、常见误区

- **在 `call` 里创建变量**：权重应只在 `build` 里建一次。
- **直接调用 `layer.call(x)`**：绕过 Keras 的 `__call__`，build、training、mask 等都不生效。
- **在 Keras 层里嵌套原始 `tf.Module`**：变量可能不被 Keras 收集，训练/保存漏变量。
- **以为 `model.variables` 只包含可训练变量**：全部变量在 `variables`，可训练子集在 `trainable_variables`。
- **以为 SavedModel 加载后还是原类**：不是，`isinstance` 为 False。
- **以为 checkpoint 能直接部署**：checkpoint 没有图，只有变量值。
- **忘记 `training=True/False`**：Dropout、BatchNorm 行为会错。
- **在 `@tf.function` 里懒建变量**：可能触发 singleton 变量错误；用 Keras `build`。
- **依赖 `variables` 的顺序**：内部遍历顺序，不是创建顺序。

## 七、学完能做什么

### 必须能不看资料解释 / 写出来

1. 模型 = 前向函数 + 变量；三种保存方式各保存了什么。
2. 写一个 `tf.Module`，用 `variables` / `trainable_variables` 找到变量。
3. 把 Module 改成 Keras Layer：继承 Layer、写 `build` 和 `call`、用 `add_weight`。
4. 解释 `__call__` 和 `call` 的区别；为什么不直接调用 `call`。
5. 解释 `build` 为什么只调用一次、为什么变量要在 build 里创建。
6. 选 Sequential / Functional / Subclassing，并说明理由。
7. 保存/加载 checkpoint、SavedModel、Keras 模型；说清各自依赖什么、丢失什么。
8. 解释 SavedModel 为什么能脱离 Python 类运行，而 checkpoint 不能。

### 应该理解

- 为什么 Keras 层只要求输出维度，输入维度可以延迟推断。
- 为什么原始 `tf.Module` 嵌在 Keras 里可能不被收集。
- 为什么 SavedModel 的签名加载后不能新增。
- 为什么变量顺序不能依赖。
- 为什么 `is_built` 手动标志在 `tf.function` 下不稳健。
- 为什么 TensorRT / libcupti 警告不是模型错误。

### 知道即可

- `CheckpointManager` 的具体 API；
- TensorBoard 的 `trace_on` / `trace_export`；
- `get_config` / `from_config` 的完整写法；
- `.index` / `.data` 文件格式和分片；
- Sonnet、`fingerprint.pb`、assets；
- 文中随机初始化的具体数值。

## 八、和 ESP32 路线的关系

- **续训**：checkpoint（权重 + 优化器状态）。
- **交付/转换**：Keras `.keras` 或 SavedModel；SavedModel 是转 TFLite 的标准中间格式。
- **部署**：`.tflite`，没有 Python、没有变量、没有 optimizer；权重被量化成 int8 + scale/zero_point。
- **自定义层**：用 Keras 的 `build` / `call` / `add_weight`，并确认 TFLite 支持它用到的算子。
- **不要**在 `call` 里建变量，也不要在 `@tf.function` 里懒建变量。

## 记住

模型 = 前向函数 + 变量。
`tf.Module` 管变量归谁；Keras Layer 管 build + call；Keras Model 管训练和保存。
checkpoint 保存状态，SavedModel 保存图 + 状态 + 签名，Keras save 保存整个 Keras 工作流。
Keras 和 tf.Module 不要混着用。

官方页面：<https://www.tensorflow.org/guide/intro_to_modules?hl=zh-cn>
