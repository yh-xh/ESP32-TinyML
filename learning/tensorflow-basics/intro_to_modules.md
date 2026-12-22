# 模块、层和模型简介（Modules, layers, and models）

[← 返回目录](README.md)

[![模块、层和模型示意图](diagrams/intro_to_modules.svg)](diagrams/intro_to_modules.svg)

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

`my_model.variables` 的输出顺序不是创建顺序：当前模块的变量按属性名排序，然后按子模块广度优先递归。不要依赖顺序，按名字或路径取。官方例子里每层的变量按名字排成 `b, w`，也不是代码里先建 `w` 再建 `b` 的顺序。

### 变量名、属性路径和 name scope

`tf.Module(name=...)` 主要提供一个 `name_scope`：在 `with self.name_scope:` 或 `@tf.Module.with_name_scope` 下创建的变量/运算会带上前缀（如 `simple/a_variable:0`），TensorBoard 里也按这个层级分组。checkpoint 的可恢复路径则按「对象属性名」组织，例如：

```text
model/dense_1/w/.ATTRIBUTES/VARIABLE_VALUE
```

- 这里的 `model`、`dense_1`、`w` 分别是 `tf.train.Checkpoint(model=...)` 的关键字、子模块属性名、变量属性名。它们不是模块的 `name`，也不是变量值。
- 因此改属性名、改嵌套结构最容易让旧 checkpoint 对不上；只改 `tf.Module(name=...)` 通常不改变这条路径，但会改变变量名/name scope 和 TensorBoard 显示。
- 变量重名时 TF 会自动加后缀（`Variable:0`、`Variable_1:0`），不要依赖自动后缀，显式 `name` 更稳。
- Keras 的 H5 `load_weights(..., by_name=True)` 按层名匹配，改层名会对不上；默认 `by_name=False` 按拓扑/顺序匹配，改结构同样会错。TF checkpoint 看的是属性路径，两者不是一套规则。
- `name` 不是模型身份，两个不同模型可以同名；它只影响作用域和显示。

`tf.Module` 没有：

- `build` 生命周期；
- `compile` / `fit` / `evaluate`；
- loss / metric / `training` 参数的自动处理；
- `get_config` / `from_config`。

它是“变量容器 + 前向”，不是训练框架。

### 手动 `is_built`：Module 版的「延迟建变量」

官方在讲 Keras `build` 之前，先给了一个 Module 的做法：在 `__call__` 里用 Python 标志判断是否第一次调用。

```python
class FlexibleDenseModule(tf.Module):
    def __init__(self, out_features, **kwargs):
        super().__init__(**kwargs)
        self.out_features = out_features
        self.is_built = False

    def __call__(self, x):
        if not self.is_built:
            self.w = tf.Variable(
                tf.random.normal([x.shape[-1], self.out_features]), name="w"
            )
            self.b = tf.Variable(tf.zeros([self.out_features]), name="b")
            self.is_built = True
        return tf.matmul(x, self.w) + self.b
```

它在 eager 下能工作，但边界很窄：

- `if not self.is_built` 是 **Python 分支**，在 `@tf.function` 第一次 tracing 时就被执行并定死。换一个最后一维不同的 shape 会重录，但 `is_built` 已经是 True，不会重建变量，直接矩阵维度不匹配；如果第一次 tracing 的最后一维是 `None`（Functional API 的符号张量），`x.shape[-1]` 是 `None`，变量根本建不出来。
- 第一次 tracing 如果只见到小 shape，后续大 shape 会复用已建好的变量并报矩阵维度不匹配；这时的「自动推断」并不可靠。
- `is_built` 是普通 Python 属性，不参与 checkpoint。恢复到新对象时对象先是未构建状态，必须先跑一次前向建变量，再 `restore`；顺序错了会报 shape 不匹配。
- 它没有锁，多线程/多副本同时第一次调用可能建两套变量。
- 训练循环里如果在 `tf.function` 内第一次建变量，还可能撞上「变量必须在函数外创建」的 singleton 错误。

Keras 的 `build` 把这个模式标准化了：由框架在第一次 `__call__` 时用输入 shape 调一次，设置 `built` 标志，并和变量跟踪、序列化、保存对齐。所以自定义层不要再手写 `is_built`。

## 二、Keras Layer：在 Module 上加生命周期

`tf.keras.layers.Layer` 继承 `tf.Module`，但把“建变量”和“前向”拆成了两个明确步骤。从上面的 Module 迁移过来只需要改三处：父类换成 Layer，`__call__` 改名 `call`，`__init__` 接受 `**kwargs` 并传给 `super().__init__`。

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
        super().build(input_shape)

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

`build` 的参数是**整个输入的 shape**（Keras 2.15 里包含 batch 维，首维通常是 `None` 或实际 batch），只调用一次：

```text
flexible_dense = FlexibleDense(out_features=3)
flexible_dense.variables          # []，还没 build

flexible_dense([[2., 2., 2.], [3., 3., 3.]])
# 第一次调用 → build([2, 3]) → 创建 w (3,3)、b (3,)

flexible_dense.variables          # [w, b]
```

之后输入形状不兼容时，Keras 会直接报错：

```text
Matrix size-incompatible: In[0]: [1,4], In[1]: [3,3]
```

这正是“等待创建变量”的正式版本。Keras 的 `Dense(units=...)` 只需要输出维度，输入维度由 `build` 从 `input_shape[-1]` 推出。

注意一个容易混的点：**`Input(shape=[3])` 里的 shape 不含 batch；但 `build(input_shape)` 收到的是包含 batch 的完整 shape。** 前者是声明接口，后者是内部生命周期，两者不矛盾。

两条硬规则：

1. **不要在 `call` 里创建变量**。权重是层的状态，只建一次。
2. **不要在 `call` 里写依赖 Python 值的控制流**，除非你清楚它在 tracing 时会被定死。需要运行时分支用 TF 控制流。

### `build` 的补充规则

官方示例里 `build` 直接 `self.w = tf.Variable(...)`，本地例子用 `add_weight`，两者都能被跟踪，但职责不同：

- `tf.Variable` 只负责「变量」；`add_weight` 还统一处理名字、dtype、`trainable`、正则化器、约束和同步。自定义层优先 `add_weight`。
- 重写 `build` 时建议最后调用 `super().build(input_shape)`。Keras 2.15 的 `_maybe_build` 会在用户 `build` 之后补调 `Layer.build`，所以不写通常也能工作（官方示例就没写）；但显式调用能保证 `built`、`_build_input_shape` 和跨版本行为一致，也避免以后换实现时踩坑。
- `build` 的 `input_shape` 包含 batch 维（首维通常是 `None` 或实际 batch），取特征维用 `input_shape[-1]`，不要把首维算进权重；最后一维也可能是 `None`（Functional 的符号输入），这时不能建权重，要报一个清楚的错。
- 如果输入形状已知，也可以在 `__init__` 里建变量（官方第一版 `MyDense` 就是），Keras 会跟踪；但这样失去「按输入 shape 延迟推断」的能力，且 `build` 仍应负责设置 `built`。
- `build` 只应建状态，不应做依赖具体数值的计算；具体数值的计算放 `call`。

### Keras Layer 比 Module 多出的能力

- 可选 loss：`add_loss` 把层内产生的损失登记到 `model.losses`，`fit` 会加到总损失；层上与模型上的区别见 [训练循环](basic_training_loops.md#附加损失与中间监督)；
- 可选 metric：`add_metric` 只记录指标，不参与梯度；
- 内置 `training` 参数，区分训练/推理；
- `get_config` / `from_config`，支持序列化和克隆；
- `add_weight` 统一处理跟踪、初始化、可训练性、保存。

这些能力在写自定义层时会以参数/属性出现：

- `call(self, inputs, training=None)`：Keras 的 `__call__` 会把 `training` 传进来；Dropout/BN 就靠它切换行为。
- `self.add_weight(...)` / `self.built` / `self.dtype` / `self.compute_dtype`：变量、生命周期和混合精度策略。
- `get_config()` 要返回 `__init__` 能重建层的配置（含 `super().get_config()`）；自定义层不实现它，`.keras`/H5 加载时会找不到类或参数。
- 需要序列化的自定义类用 `@tf.keras.utils.register_keras_serializable()` 注册；加载时也可以用 `custom_objects={...}`。
- 掩码：`supports_masking=True` + `compute_mask`；改变序列长度的层必须处理，否则下游 mask 会错。
- 混合精度下不要在 `call` 里硬编码 `tf.float32`；用 `self.compute_dtype` 或让 Keras 的 autocast 处理。

### 混用警告：Module、Layer、Model 的边界

官方明确提醒：**Keras 有自己的一套变量收集机制，原始 `tf.Module` 嵌套在 Keras 层/模型里，可能不会被 Keras 收集用于训练或保存。**

“不能乱着用”不是语法层面的——很多写法能跑通，但变量可能悄悄没被收集。先看继承关系：

```text
tf.Module
  └── tf.keras.layers.Layer
        └── tf.keras.Model
              ├── Sequential
              └── Functional
```

Keras 的 Layer / Model **本身就是 `tf.Module`**；反过来，普通 `tf.Module` 不是 Keras Layer。

| 组合 | 能不能 | 说明 |
|---|---|---|
| `tf.Module` 里放 Keras Layer / Model | 可以 | Keras 层是 Trackable，`module.variables` 通常能递归收集；但训练入口仍是 Module，不能 `module.fit()` |
| Keras Layer / Model 里放普通 `tf.Module` | 不推荐 | Keras 的 `weights` / `trainable_weights` / `save` 可能漏掉 Module 里的变量，`fit` 不会更新它们 |
| Functional / Sequential 里直接用 `tf.Module` | 不行 | Functional 需要 Keras Layer；普通 Module 没有 Keras 的 `__call__`、build、符号张量支持 |
| Keras Model 里嵌套 Keras Model / Layer | 可以 | 标准做法；`model.layers` 会包含子模型，`summary(expand_nested=True)` 可展开 |
| Keras Model 放进 `tf.Module` 的自定义循环 | 可以 | 调 `model(x, training=True)`，用 `model.trainable_variables` 更新 |
| 把 `tf.Module` 直接传给 `model.fit` | 不行 | 它没有 `compile` / `fit` / `train_step` |

三条实用规则：

1. **训练入口要统一**
   - 用 `fit`：整条链路都应该是 Keras Model / Layer；
   - 用自定义循环：可以用 `tf.Module`，也可以把 Keras Model 当普通可调用对象用，但优化器、`model.losses`、指标都要自己管。见 [训练循环](basic_training_loops.md)。
2. **变量收集要统一**
   - Keras 只认真收集 `add_weight()` 创建的变量和 Keras 子层；
   - 普通 Module 的变量可能不在 `layer.weights` 里；
   - 真要在 Keras 层里用 Module 的逻辑，把它包成一个 Keras Layer，并在 Layer 里用 `add_weight` 重新建变量。
3. **保存方式要统一**
   - Keras 的 `.keras` / SavedModel 保存的是 Keras 对象；
   - `tf.Module` 用 `tf.train.Checkpoint` 或 `tf.saved_model.save`；
   - 普通 Module 塞进 Keras 模型，不保证会出现在 `.keras` 的权重里。

**Module 包 Keras 层（自定义循环）**

```python
class MyModule(tf.Module):
    def __init__(self):
        self.dense = tf.keras.layers.Dense(4)

    def __call__(self, x):
        return self.dense(x)

module = MyModule()
with tf.GradientTape() as tape:
    loss = loss_fn(module(x), y)
grads = tape.gradient(loss, module.trainable_variables)
optimizer.apply_gradients(zip(grads, module.trainable_variables))
```

能跑，但 `module.fit()` 不存在；变量收集和保存都按 Module 的方式走。

**Keras Model 嵌套 Keras Model**

```python
base = tf.keras.Sequential([...])
inputs = tf.keras.Input((4,))
outputs = tf.keras.layers.Dense(1)(base(inputs))
model = tf.keras.Model(inputs, outputs)
model.fit(...)
```

这是标准做法，变量、保存、`fit` 都能正常跟踪。

一句话：**Keras 对象可以当 Module 用，普通 Module 不能当 Keras 层用；训练和保存走哪套 API，就要保证变量由那套 API 收集。**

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

### 自定义 Layer 和自定义 Model：`__init__` / `build` / `call` 的执行区别

`Model` 继承 `Layer`，所以两者共用同一套 `__call__` 包装流程：构造时执行 `__init__`，第一次前向时按需触发 `build`，然后调用 `call`。区别主要来自“层只负责一个变换，模型负责整张网络”。

```text
layer = MyLayer(...)        # ① __init__：保存超参数、创建子层
out = layer(x)              # ② 第一次 __call__：build(input_shape) -> ③ call(x)
out = layer(x)              # 再次调用：只执行 call(x)，不会重新 build

model = MyModel(...)        # ① __init__：创建所有子层（此时子层通常还没 build）
out = model(x)              # ② model.__call__ -> call(x)
                            #    在 call 里第一次调用子层时，子层才各自 build -> call
model.build([(None, 4), (None, 8)])  # 可选手动预建：用占位输入跑一次 call
```

| 阶段 | 自定义 Layer | 自定义 Model |
|---|---|---|
| `__init__` | 调用 `super().__init__(**kwargs)`；保存超参数、创建本层子层；通常不依赖输入 shape 建权重 | 调用 `super().__init__(**kwargs)`；创建整张网络的子层/子模型并挂到 `self`；在 `call` 里组织连接 |
| `build(input_shape)` | 常用钩子：第一次收到输入 shape 时自动调用一次；在这里用 `add_weight` 按输入维度建权重 | 通常不重写；子层在 `call` 里首次被调用时各自 build；手动 `model.build(...)` 用于提前构建整模型 |
| `call(inputs, training=None, mask=None)` | 写本层的前向变换；调用子层；不创建变量 | 写从模型输入到输出的完整前向；可以分支、多输入多输出；由 `fit` 或手动调用触发 |
| `__call__` | Keras 的包装器：触发 build、处理 dtype/mask/training、收集 loss/metric；不要重写 | 继承同一套包装器；同样不要重写 `__call__` 或直接调 `.call()` |
| 额外能力 | `add_loss` / `add_metric`、`get_config`、`compute_mask` | 再加 `compile` / `fit` / `evaluate` / `predict`、`train_step` / `test_step`、`save` |

#### `__init__`：只负责“组装对象”

两者都只做这些事：

- 调用 `super().__init__()`（否则 Keras 的变量/子层追踪可能失效）；
- 保存超参数，方便之后 `get_config` 重建；
- 创建子层/子模块并赋给 `self.xxx`，不要放在局部变量里；
- 不要读取具体输入数据，也不要做依赖输入 shape 的重计算。

区别是规模：

- **自定义 Layer**：创建“这一层内部”的子层或辅助状态；如果权重形状依赖输入维度，留给 `build` 用 `add_weight` 创建。
- **自定义 Model**：创建整张网络需要的所有子层/子模型；网络的连接方式写在 `call` 里。模型也可以像层一样嵌套到别的模型里。

#### `build(input_shape)`：Layer 的正式建权重阶段，Model 的预建入口

**自定义 Layer**：

- `layer(x)` 第一次调用时，Keras 的 `__call__` 会先调用 `build(input_shape)`，再调用 `call(x)`；之后不再重复 build；
- `input_shape` 是这一层收到的输入 shape，包含 batch 维（首维通常是 `None` 或实际 batch）；多输入时可能是 list/tuple/dict 的嵌套结构；
- 在 `build` 里用 `self.add_weight(...)` 创建权重，最后调用 `super().build(input_shape)`；
- `build` 里只建状态，不读具体数值；具体计算放 `call`；
- **不要在 `call` 里创建变量**，否则每次调用可能重新建权重，导致训练/保存出错。

**自定义 Model**：

- 通常不重写 `build`；在 `__init__` 里创建子层即可，每个子层在 `call` 里第一次被调用时，会走它自己的 `build`；
- 手动调用 `model.build(input_shape)` 是为了在没喂数据时提前把所有子层建出来，常用于 `model.summary()`：
  - 单输入：`model.build((None, 4))`
  - 多输入：`model.build([(None, 4), (None, 8)])`，传形状列表/字典，不能写成两个位置参数；
  - Keras 2.15 的默认 `Model.build` 会按 shape 生成占位输入并跑一遍 `call` 来建子层；
- 如果确实重写了 `build`，它收到的是**整个模型输入**的 shape 结构，而不是单个层的 shape；这时要自己保证子层被构建，并知道模型级 build 与层级 build 的职责不同。一般自定义 Model 不需要走这条路。

#### `call`：前向计算写在这里

**自定义 Layer**：

- `call(self, inputs, training=None, mask=None)` 只处理这一层的输入到输出；
- 调用子层时用 `self.sublayer(...)`，让子层也走 Keras 的 `__call__`；
- 若层内有 Dropout / BatchNorm 等依赖训练态的子层，把 `training` 传下去；
- 不创建新变量、不修改 `self` 的状态；
- 需要序列化时实现 `get_config()`，并把构造参数带齐。

**自定义 Model**：

- `call` 写完整前向：可以分支、合并、多输入多输出、调用多个子层；
- 训练时 `fit` 会经 `train_step` 调用 `self(x, training=True)`，评估时会传 `training=False`；
- 可重写 `train_step` / `test_step` / `predict_step` 做自定义训练逻辑；Layer 没有 `train_step`，那是 Model 的训练 API；
- 在 `fit` / `tf.function` 追踪时，不要写依赖张量具体数值的 Python `if` / `for` 控制流，也没有 Python 副作用；需要运行时分支用 TF 控制流或 `training` 标志。

#### 记住这两点

1. **Layer 的 `build` 是自动钩子**：第一次 `layer(x)` 时由 `__call__` 调用，用来按输入 shape 建权重；**Model 的 `build` 是手动预建入口**：通常只在 `model.build(...)` 或调用 `summary()` 前使用，子层也可以在日常 `call` 中自动 build。
2. **无论是层还是模型，都只写 `call`，不要重写 `__call__`，也不要直接调用 `.call()`**；否则会绕过 build、dtype/mask/training 处理和 loss/metric 收集。

### 三种写法对比

| 维度 | Sequential | Functional | Subclassing |
|---|---|---|---|
| 写法 | `Sequential([层1, 层2, ...])` | `Input` + 层调用 + `Model(inputs, outputs)` | 继承 `Model`，写 `call` |
| 结构 | 线性堆叠 | 有向无环图，可分支/跳连 | 任意 Python 逻辑 |
| 输入 shape | 显式 `Input`，或首次前向时推断 | 构造时由 `Input` 声明 | 首次调用时推断 |
| build/变量 | 有 `Input` 时构造期 build；否则首次前向 | 层在 `Input` 上被调用时 build | 层在首次 `call` 时 build |
| 多输入/多输出 | 不擅长 | 支持 | 支持，自己写 `call` |
| `summary()` | 未 build 时可能看不到参数 | 构造后即可看每层 shape/参数量 | 首次前向或显式 build 后才能看 |
| 序列化 | 容易 | 容易 | 依赖 `call` 可追踪；自定义层通常要实现 `get_config`/注册 |
| TFLite 导出 | 通常最稳 | 通常稳，输入签名清楚 | 可行，但更需要显式 `input_signature`，注意动态 shape/分支 |
| 灵活性 | 低 | 中 | 最高 |
| 适合 | 简单线性结构、快速原型 | 多输入/多输出、分支、跳连、需要看清 shape | 自定义训练逻辑、动态结构、研究 |

一句话：**Sequential 是 Functional 的特例；Functional 用声明式图换来 shape、summary、序列化和部署的可预测性；Subclassing 用灵活性换掉这些可预测性。** 结构越声明式，越容易转换成 TFLite。

### 声明式 API 和命令式 API

三种写法可以按“你怎么描述模型”分成两类：

- **声明式**：你描述「模型由哪些层、怎么连接」；Keras 负责建图、推断 shape、触发 build。Sequential 和 Functional 都属于这一类。
- **命令式**：你写 `call` 里的前向代码；模型结构藏在 Python 控制流里，第一次调用时才确定。Subclassing 属于这一类。

| 维度 | 声明式（Sequential / Functional） | 命令式（Subclassing） |
|---|---|---|
| 你写什么 | 层 + 连接关系 | `call` 里的计算步骤 |
| 结构可见性 | 高：`summary()`、plot_model、TFLite 转换都容易 | 低：要跑一次/追踪后才知道 |
| 输入 shape | `Input` 声明，或 Sequential 首次前向推断 | 第一次 `call` 时推断 |
| 动态控制流 | 受限，图必须是静态可描述的 | 自由，可用 Python 分支/循环 |
| 序列化 | 容易 | 依赖 `call` 可追踪和自定义层配置 |
| 调试 | shape 清楚，结构问题早暴露 | Python 调试灵活，结构问题晚暴露 |
| 适合 | 结构固定、要部署 | 研究、动态结构、自定义逻辑 |

注意：**声明式/命令式说的是“怎么写模型”，不是 eager/graph 执行模式。** 三种写法最终都可以在 eager 下调用，也都可以被 `tf.function` / SavedModel 追踪。

### Functional API：把模型写成有向无环图

Functional API 的核心不是“函数”，而是**符号张量上的连接**：

1. `Input(shape=...)` 返回一个符号张量，只描述 shape/dtype，没有数据；
2. 在它上面调用层，Keras 记录「哪个层接哪个张量」；
3. 最后 `Model(inputs, outputs)` 把这张图包成模型。

这张图必须是**有向无环图（DAG）**：数据单向流动，不能绕回自己。分支、合并、残差都是在这张图上做连接。

#### 分支：一个张量喂给多条路径

```python
inputs = tf.keras.Input(shape=(32,))
shared = tf.keras.layers.Dense(64, activation="relu")(inputs)

cls = tf.keras.layers.Dense(10, activation="softmax", name="cls")(shared)
reg = tf.keras.layers.Dense(1, name="reg")(shared)

model = tf.keras.Model(inputs, [cls, reg])   # 两个输出头
```

`shared` 同时喂给 `cls` 和 `reg`，这就是分支（fan-out）。多任务、多尺度特征、共享编码器都是这个模式。同一个层对象被多次调用会共享权重；不同层对象各自独立。

#### 合并：多条路径汇成一个张量

```python
a = tf.keras.Input(shape=(16,), name="a")
b = tf.keras.Input(shape=(16,), name="b")

merged = tf.keras.layers.Concatenate()([a, b])
out = tf.keras.layers.Dense(1)(merged)
model = tf.keras.Model([a, b], out)
```

常见合并层：

| 层 | 规则 | 典型用途 |
|---|---|---|
| `Add` | 逐元素相加，shape 必须相同或可广播 | 残差、特征融合 |
| `Concatenate` | 沿指定 `axis` 拼接，其他维必须一致 | 多模态、通道拼接 |
| `Multiply` / `Average` / `Maximum` | 逐元素运算，shape 需匹配 | 注意力门控、集成 |
| `Subtract` | 逐元素相减 | 对比、差分特征 |

合并的 shape 规则要先算清楚：`Concatenate(axis=-1)` 只允许最后一维不同；`Add` 要求两边能逐元素对齐。

#### 残差：分支 + 恒等短接的合并

残差不是单独的层，而是一种连接方式：

```text
x ──┬── Dense/Conv 变换 F(x) ──┐
    │                          Add ── ReLU
    └──────── x（恒等）────────┘
```

```python
inputs = tf.keras.Input(shape=(32,))
x = tf.keras.layers.Dense(32, activation="relu")(inputs)
shortcut = x

x = tf.keras.layers.Dense(32, activation="relu")(x)
x = tf.keras.layers.Dense(32)(x)
outputs = tf.keras.layers.ReLU()(tf.keras.layers.Add()([shortcut, x]))

model = tf.keras.Model(inputs, outputs)
```

- **分支**是「一分多」；**合并**是「多合一」；**残差**是「分支 + 恒等短接 + 加法合并」的组合。
- 不是所有合并都是残差：`Concatenate` 两条不同特征不是残差；`Add` 两个不同来源也不一定是残差。
- 残差需要 shape 对齐。通道数变化时，shortcut 要做投影：`Dense` / `Conv2D(1×1)`，否则 `Add` 会报 shape 不匹配。
- 残差的作用是给梯度一条更短的路径，同时让层学「残差」而不是完整映射；不是所有任务都必须加。

#### 分支、合并、残差的区别

| 概念 | 拓扑 | 做什么 | 例子 |
|---|---|---|---|
| 分支 | 一分多 | 同一特征喂给不同路径 | 多任务头、多尺度 |
| 合并 | 多合一 | 把多个张量组合起来 | `Concatenate`、`Add` |
| 残差 | 分支 + 合并 | 一条恒等路径与变换路径相加 | `y = F(x) + x` |

记忆方式：**分支是“分开”，合并是“合起来”，残差是“分开后保留一条原路，再合起来”。**

三种写法的补充边界：

- Sequential 也可以显式 `Input` 或先跑一次前向；没有输入 shape 时 `summary()` 可能报未构建或看不到参数。
- Functional 的 `Input(shape=[3])` 不含 batch 维；维度可以留 `None`（如 `shape=[None, 3]` 表示变长序列），但 TFLite/ESP32 端通常要求固定 shape。
- 子类化模型在第一次 `call` 前没有 `build`，`summary()` 可能直接报「model has not been built」；先跑一次前向（不同版本对显式 `build` 的递归支持不同）。
- 子类化模型里写 `InputLayer` 会被忽略；输入 shape 由第一次调用决定。这也是为什么子类化模型导出时更需要显式 `input_signature`。
- 三种写法可以嵌套：Functional 里可以放子类化层，子类化模型里可以放 Sequential/Functional 子模型。

### 应用场景

| 方式 | 典型场景 | 优点 | 代价 |
|---|---|---|---|
| Sequential | 线性堆叠、MLP、简单 CNN、快速 baseline、TFLite 小模型 | 最短、shape 容易看、转换稳 | 不能分支/多输入输出 |
| Functional | 多输入/多输出、多模态、多任务、分支/合并、残差/跳连、共享层 | 结构显式、summary/plot 清楚、序列化和部署可预测 | 图必须静态可描述，动态 Python 控制流受限 |
| Subclassing | 自定义前向、动态控制流、研究、复杂训练逻辑 | 最灵活，Python 原生 | 结构不早暴露，序列化/追踪/TFLite 需要额外工作 |

对 ESP32/TFLite 路线，优先顺序通常是：**Sequential / Functional > Subclassing**。分支、合并、残差在 Functional 里只是图上的连接，转成 TFLite 后是 `ADD` / `CONCATENATION` 等算子；前提是 shape 固定、算子支持。Subclassing 也能转，但要用 `input_signature`，并保证 `call` 可追踪、没有依赖数据的 Python 分支。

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

### checkpoint 里到底有什么

官方在 `write` 之后直接 `ls` 和 `tf.train.list_variables` 看了内部：

```text
my_checkpoint.index
my_checkpoint.data-00000-of-00001
```

- `.index` 是元数据索引：记录有哪些对象/变量、各自的 shape，以及 checkpoint 编号；它本身不含权重。
- `.data-00000-of-00001` 是变量值；`00000-of-00001` 表示分片编号，分布式训练可能有很多片。
- `tf.train.list_variables("my_checkpoint")` 会列出 `_CHECKPOINTABLE_OBJECT_GRAPH` 和 `model/dense_1/w/.ATTRIBUTES/VARIABLE_VALUE` 这类路径，可以用来确认变量有没有被保存。
- `tf.train.Checkpoint.save()` 是 `write()` 的便利封装：它会自动编号、递增 `save_counter`，并更新 `tf.train.latest_checkpoint` 用的元数据；`write()` 只写指定前缀，不编号、不更新这个指针。`CheckpointManager` 就是在 `write()` 之上做「最近 N 个 / 最优」的垃圾回收和编号管理。
- 只写 `tf.train.Checkpoint(model=model)` 时，保存的是 model 可达的 trackable；如果 optimizer 只是外部变量、没挂在 model 上（原生 `tf.Module` 常见），它不会进 checkpoint。续训时显式写 `tf.train.Checkpoint(model=model, optimizer=optimizer)`，否则 Adam 的 m/v、`iterations` 和学习率状态都可能不恢复。Keras 模型 compile 后 optimizer 通常挂在 model 上，但显式列出更清楚。

恢复时的静默坑：路径对不上时 `restore` 默认不报错，只是少恢复几个变量。构造好模型后调用：

```python
status = tf.train.Checkpoint(model=model).restore(path)
status.assert_consumed()   # 有未匹配的变量就报错
```

如果确实只恢复一部分（比如只加载主干做推理），用 `status.expect_partial()` 明确表示「允许缺」。TF2 的恢复是延迟的，`assert_consumed()` 既检查匹配情况，也会促使延迟的恢复依赖被解析；不要只看 `restore` 没抛异常就以为成功。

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

### 签名：SavedModel 的调用约定

SavedModel 的核心是「函数集合 + 变量集合」。`saved_model.pb` 是 protobuf，里面存的是 `tf.Graph`/函数和 `SignatureDef`；`variables/` 是变量 checkpoint；`assets/` 是词表、文件等资源。

- 保存时 `tf.saved_model.save` 会 trace `@tf.function` 修饰的方法；每个唯一输入签名生成一个 `ConcreteFunction`。
- 可以显式指定对外签名（`signatures` 的值必须是 ConcreteFunction，通常来自被 `@tf.function` 装饰的方法）：

  ```python
  tf.saved_model.save(
      model, "the_saved_model",
      signatures={"serving_default": model.__call__.get_concrete_function(
          tf.TensorSpec([None, 3], tf.float32))},
  )
  ```

- 加载后 `loaded.signatures` 是 dict；`loaded.signatures["serving_default"]` 可直接调用。签名在保存时固定，之后不能新增；要新签名只能重新保存。
- 不写 `@tf.function` 的 Module 也能被 `tf.saved_model.save` trace，但签名集合取决于保存时看到的调用；显式装饰和 `input_signature` 更可控。
- 保存的是图能表达的运算和变量，不保存 Python 类、普通 Python 属性、文件句柄、Python 侧随机数状态；`print` 等副作用也不会在加载后发生。`tf.Variable` 里的状态（包括 `tf.random.Generator` 的状态）会作为变量保存。
- 因此 `tf.saved_model.load` 返回的是 TF 内部对象，`isinstance(loaded, MyModel)` 为 False；但它的 `variables`、`signatures` 和调用入口仍然可用。

SavedModel 是 TF Serving、TF Hub 的标准格式，也是 TFLite Converter 接受的输入之一；它的目标是「没有原始 Python 代码也能跑」。

### Keras save

```python
model.save("model.keras")
reconstructed = tf.keras.models.load_model("model.keras")
```

`.keras` 保存结构、权重和编译配置；加载后还是 Keras 模型。如果保存时没有 `compile`，会提示 “No training configuration found”，推理仍可用，但重新训练前要重新 `compile`。

### 格式和版本的坑

官方页面写于 Keras 2.11 左右，用的是：

```python
my_sequential_model.save("exname_of_file")
```

在 TF 2.15 里，没有扩展名的路径会保存成 **SavedModel 目录**；Keras 2.13+ 推荐的新格式是 `.keras` 文件。两者不是同一个东西：

| 写法 | 实际格式 | 加载后 |
|---|---|---|
| `save("model.keras")` | Keras zip（config + 权重 + 编译信息） | Keras 模型 |
| `save("dir")` / `save("dir/", save_format="tf")` | SavedModel | Keras 模型（识别到 Keras 元数据时）或通用对象 |
| `save("model.h5")` | 旧 HDF5 | Keras 模型，逐步淘汰 |

- `.keras` 保存结构、权重和 `compile` 配置；自定义层还需要 `get_config`/注册，否则加载时报「unknown layer」。
- 没有 `compile` 就保存，加载时会提示 “No training configuration found”；推理能用，续训前要重新 `compile`。
- 官方示例的 warning 就是这个原因，不是文件损坏。
- `load_model(..., compile=False)` 可以跳过优化器/损失加载，适合只做推理或环境里没有自定义 loss。
- `save_weights("x")` 只保存权重，不含结构/compile 配置，加载时模型结构要自己先建好。
- 编译并训练过的模型，完整保存通常会带上优化器状态（不同格式/版本有差异）；`save_weights` 不会，checkpoint 则要显式把 optimizer 放进 `tf.train.Checkpoint`。
- `compile` 里的 loss、metrics 配置以及它们的运行状态，完整保存也会一并带走（具体取决于格式）；这也是恢复后能继续 `fit` 的原因。
- Keras 模型本身也是 `tf.Module`，所以 `tf.saved_model.save(model, path)` 也能用；但需要保留 Keras 配置时，优先 Keras 的保存 API。

### 自定义层怎么保存

```python
@tf.keras.utils.register_keras_serializable()
class FlexibleDense(tf.keras.layers.Layer):
    def get_config(self):
        config = super().get_config()
        config.update({"out_features": self.out_features})
        return config
```

没有注册时，加载要传 `custom_objects={"FlexibleDense": FlexibleDense}`。SavedModel 走图，不依赖这个类也能前向，但用 `load_model` 恢复成 Keras 模型时仍需要。

### 和 @tf.function 的关系

- `@tf.function` 把 `call` / `__call__` 追踪成图；
- 每个唯一签名一张图；
- SavedModel 里的函数就是这些 ConcreteFunction / 签名；
- TFLite Converter 需要图（Keras 模型、SavedModel 或 ConcreteFunction），不是 Python 对象；
- 部署后没有 Python、没有变量、没有 checkpoint，只有 `.tflite` 里的算子、权重和量化参数。

### 把 tf.function 的图抓出来

官方用 TensorBoard 观察 `@tf.function` 生成的图，步骤是：

```python
tf.summary.trace_on(graph=True)
model(tf.constant([[2.0, 2.0, 2.0]]))   # 只调用一次，触发 tracing
with writer.as_default():
    tf.summary.trace_export(name="my_func_trace", step=0)
```

- `trace_on(graph=True)` 只记录 `tf.function` 的图；eager 调用不会产生图。
- 要用新模型或新函数触发一次 tracing；已经 trace 过的调用可能不会重新记录。
- 官方还配了 `tf.profiler.experimental.start(logdir)` 和 `trace_export(..., profiler_outdir=logdir)`，用来在 TensorBoard 里看 step 级性能；只关心图时可以省略。
- 然后 `tensorboard --logdir logs/func` 打开 Profile/Graphs 面板。
- 这些是调试/观察手段，不改变模型；正式训练不需要每次开 tracing。

## 六、常见误区

- **在 `call` 里创建变量**：权重应只在 `build` 里建一次。
- **直接调用 `layer.call(x)`**：绕过 Keras 的 `__call__`，build、training、mask 等都不生效。
- **在 Keras 层里嵌套原始 `tf.Module`**：变量可能不被 Keras 收集，训练/保存漏变量。
- **以为 `tf.Module` 能直接 `fit`**：它没有 `compile` / `fit` / `train_step`；要么写自定义循环，要么包成 Keras Model。
- **以为 Module 包了 Keras 层就自动变成 Keras Model**：训练和保存仍要按 Module 的方式走。
- **以为 `model.variables` 只包含可训练变量**：全部变量在 `variables`，可训练子集在 `trainable_variables`。
- **以为 SavedModel 加载后还是原类**：不是，`isinstance` 为 False。
- **以为 checkpoint 能直接部署**：checkpoint 没有图，只有变量值。
- **忘记 `training=True/False`**：Dropout、BatchNorm 行为会错。
- **在 `@tf.function` 里懒建变量**：可能触发 singleton 变量错误；用 Keras `build`。
- **依赖 `variables` 的顺序**：内部遍历顺序，不是创建顺序。
- **自定义 `build` 没调用 `super().build()`**：Keras 2.15 会兜底，但跨版本或自定义 `_maybe_build` 时可能丢 `built`/`_build_input_shape`；显式调用更稳。
- **在 `build` 里用 `input_shape[-1]` 但它是 `None`**（Functional 的符号输入），变量建不出来。
- **自定义层没实现 `get_config`/没注册**：`.keras` 保存成功，加载时报 unknown layer。
- **`layer.trainable=False` 设在 `compile` 之后且训练函数已经 trace**：图里仍是旧的变量集合，改完重新 `compile`（或改 `run_eagerly`）。
- **checkpoint 路径对不上但没 `assert_consumed()`**：变量静默漏恢复。
- **只 checkpoint 模型、不 checkpoint 优化器**：续训时动量/二阶矩和 `iterations` 归零，训练曲线会跳。
- **用 `save_weights` 当完整模型交付**：没有结构、没有 compile 配置，无法直接加载成模型。
- **把 `tf.saved_model.load` 的对象当原类用**：`isinstance` 为 False，自定义方法也不存在。
- **指望给加载后的 SavedModel 新增签名/改输入 shape**：签名在保存时固定。
- **在 `call` 里用 Python `if self.training` 分支**：导出后只剩一个分支；用 `training` 参数并保证推理路径可 trace。

## 七、掌握标准

1. 模型 = 前向函数 + 变量；三种保存方式各保存了什么。
2. 看懂一个 `tf.Module` 的变量收集；能解释 `variables` / `trainable_variables` 的区别。
3. 解释从 Module 改成 Keras Layer 需要改什么：继承 Layer、`build` / `call` 的分工、`add_weight`。
4. 解释 `__call__` 和 `call` 的区别；为什么不直接调用 `call`。
5. 解释 `build` 为什么只调用一次、为什么变量要在 build 里创建。
6. 选 Sequential / Functional / Subclassing，并说明理由。
7. 解释 checkpoint、SavedModel、Keras 模型各自保存什么、加载后得到什么、丢失什么。
8. 解释 SavedModel 为什么能脱离 Python 类运行，而 checkpoint 不能。
9. 解释变量名/name scope 和 checkpoint 属性路径的区别；`.index` / `.data` 的分工和 `assert_consumed()` 的作用。
10. 解释 `build` 里调用 `super().build(input_shape)` 的作用（以及 Keras 2.15 的兜底行为）、`add_weight` 和裸 `tf.Variable` 的差别、`get_config` 的职责。
11. 区分 `.keras`、SavedModel 目录和 `save_weights`：各自保存什么、加载后得到什么。
12. 解释声明式 API 和命令式 API 的差异；为什么 Sequential/Functional 属于声明式，Subclassing 属于命令式。
13. 解释 Functional 为什么是一张有向无环图；能区分分支、合并、残差，并在 Functional 里拼出一个残差块。

### 应该理解

- 为什么 Keras 层只要求输出维度，输入维度可以延迟推断。
- 为什么原始 `tf.Module` 嵌在 Keras 里可能不被收集。
- 为什么 SavedModel 的签名加载后不能新增。
- 为什么变量顺序不能依赖。
- 为什么 `is_built` 手动标志在 `tf.function` 和符号 shape 下不稳健。
- 为什么 checkpoint 的恢复是延迟的，`assert_consumed` / `expect_partial` 各解决什么问题。
- 为什么 Keras 2.x 在训练函数 trace 之后改 `trainable` 要重新 `compile`。
- 为什么 TensorRT / libcupti 警告不是模型错误。
- 为什么声明式/命令式说的是建模方式，不是 eager/graph 执行模式。
- 为什么分支/合并/残差在 Functional 里只是连接，在 Subclassing 里是 Python 代码。
- 为什么残差需要 shape 对齐，通道变化时 shortcut 要做投影。

### 知道即可

- `CheckpointManager` 的具体 API（`max_to_keep`、`latest_checkpoint`）；
- TensorBoard 的 `trace_on` / `trace_export` / profiler；
- `get_config` / `from_config` 的完整写法、`register_keras_serializable` / `custom_objects`；
- `.index` / `.data` 文件格式和分片；
- SavedModel 的 `SignatureDef`、`saved_model_cli`；
- HDF5 旧格式；
- Sonnet、`fingerprint.pb`、assets；
- 文中随机初始化的具体数值。

## 八、和 ESP32 路线的关系

- **续训**：checkpoint（模型变量；续训时把 optimizer 一起放进 checkpoint）。
- **交付/转换**：Keras `.keras` 或 SavedModel；SavedModel 是转 TFLite 的标准中间格式。
- **部署**：`.tflite`，没有 Python、没有变量、没有 optimizer；权重被量化成 int8 + scale/zero_point。
- **自定义层**：用 Keras 的 `build` / `call` / `add_weight`，并确认 TFLite 支持它用到的算子。
- **不要**在 `call` 里建变量，也不要在 `@tf.function` 里懒建变量。
- TFLite Converter 接受 Keras 模型、SavedModel 或 ConcreteFunction；checkpoint 和 `save_weights` 都不够。
- 导出时通常固定 batch=1、固定输入 shape；Functional/Sequential 比子类化更容易给出稳定签名。自定义层的 `call` 必须能被 trace，且只依赖 TFLite 支持的算子。
- `training=True/False` 的分支在导出时只会保留推理路径；不要把训练专用逻辑写成 Python 副作用。BatchNorm 的统计量会折叠/冻结进推理图，Dropout 会被移除。

## 记住

模型 = 前向函数 + 变量。
`tf.Module` 管变量归谁；Keras Layer 管 build + call；Keras Model 管训练和保存。
checkpoint 保存状态，SavedModel 保存图 + 状态 + 签名，Keras save 保存整个 Keras 工作流。
Keras 和 tf.Module 不要混着用。

官方页面：<https://www.tensorflow.org/guide/intro_to_modules?hl=zh-cn>

延伸阅读：<https://www.tensorflow.org/guide/keras/?hl=zh-cn>（Keras 指南集合）、<https://github.com/deepmind/sonnet>（Sonnet，另一个基于 `tf.Module` 的高级 API）。
