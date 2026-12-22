# TFLM tensor arena：内存、估算与排查

[← 返回目录](README.md)

> 范围：TFLite Micro（TFLM）在 MCU 上做推理时使用的 `tensor_arena`。
> 讲清楚它是什么、里面放什么、不算什么、怎么估、怎么调，以及项目里遇到问题时怎么查。
> 部署代码和实测数据见 [部署笔记](../deployment/README.md)；TFLite 与 TFLM 的整体关系见 [docs/tensorflow.md](../docs/tensorflow.md)。

---

## 一句话

`tensor_arena` 是**调用者预先提供的一块连续 RAM**，TFLM 把所有输入、输出、中间张量和运行时临时缓冲都规划在这块内存里；推理期间不再动态分配。

可以先把它想成一块**固定的工作台**：

- 模型权重和常量通常留在模型 buffer（多数情况下在 Flash）；
- 工作台只放“这次推理要用的张量”；
- 工作台不够，`AllocateTensors()` 或后续运行会失败；
- 工作台太大，会挤占摄像头、Wi-Fi、任务栈需要的内部 RAM。

---

## 1. 为什么需要 arena

在 PC 上跑 TFLite 时，解释器可以在堆上动态分配、释放张量。MCU 上通常不这样做，原因很直接：

1. **RAM 很小**，内部 RAM 往往只有几百 KB；
2. **动态分配有碎片和失败风险**，推理过程中不应该突然 OOM；
3. **内存需求应该提前确定**，方便测量、对比和写进预算；
4. **中间张量可以复用**，前提是运行时知道每个张量的生命周期。

TFLM 在 `AllocateTensors()` 阶段做一次内存规划：

1. 根据 `.tflite` 里的张量形状和 dtype 计算每个张量的大小；
2. 分析每个张量什么时候产生、什么时候不再使用；
3. 给张量分配偏移量，生命周期不重叠的张量可以复用同一段内存；
4. 算出整次推理的峰值需求。

之后 `Invoke()` 只按规划读写，不再向系统申请内存。

所以 arena 大小必须满足：

```text
kTensorArenaSize >= 规划后的峰值需求
```

---

## 2. arena 里有什么，没有什么

| 内容 | 在 arena 里？ | 说明 |
|---|---:|---|
| 输入张量 | 是 | `interpreter.input(0)` 指向 arena 中的区域 |
| 输出张量 | 是 | `interpreter.output(0)` 指向 arena 中的区域 |
| 各层中间激活 | 是 | 卷积、全连接、池化等层的输出；会按生命周期复用 |
| 运行时临时缓冲 | 是 | 例如某些算子的工作区；本仓库 S3 的 esp-nn scratch 也算在 arena 里 |
| 少量运行时元数据 | 是 | TFLM 自身规划的张量描述等 |
| 模型权重、偏置、常量 | 通常不在 | 它们在 `.tflite` 的模型 buffer 里；模型放 Flash 时不占 RAM |
| 模型二进制本身 | 不属于 arena | 模型数组放 Flash 还是 RAM，是另一个内存预算 |
| 梯度、优化器状态、训练历史 | 不在 | 推理模型里没有这些东西 |
| 摄像头帧、Wi-Fi 缓冲、任务栈 | 不在 | 应用自己的内存，和 arena 争夺同一块内部 RAM |

一句话：**arena 是“推理运行时的工作内存”，不是“模型文件存储区”。**

### 常见的误解

- **“模型有 300 KB，所以 arena 也要 300 KB”**：不对。300 KB 是模型文件大小，通常在 Flash；arena 主要看激活张量和临时缓冲。
- **“参数量大就一定 arena 大”**：不一定。参数变多主要增加 Flash；如果分辨率、通道数或同时存活的张量变多，才会明显增加 arena。
- **“`arena_used_bytes()` 就是配置的 `kTensorArenaSize`”**：不是。前者是规划后实际用到的字节数，后者是调用者给的总容量。

---

## 3. 为什么中间张量可以复用

假设网络里依次有 `A → B → C` 三个中间结果：

- `A` 产生后，被 `B` 使用；
- `B` 产生后，`A` 就不再需要；
- `B` 用完以后，`C` 才能产生；
- `A` 和 `C` 不会同时存活。

只要生命周期不重叠，TFLM 就可以让 `C` 覆盖 `A` 占过的内存。于是：

```text
arena 峰值 ≈ 同一时刻同时存活的张量总大小
```

它通常小于“所有层输出大小相加”。

这也是为什么：

- 换一个更宽、分辨率更高的模型，arena 可能明显变大；
- 只增加很多参数、但中间特征图大小不变，arena 不一定变大；
- 多分支、跳跃连接可能让某些早期张量存活更久，从而抬高峰值；
- 预处理层如果放在模型内部，也会产生额外张量，arena 需要重新测。

> 注意：复用是按 TFLM 的内存规划和执行顺序做的，不是简单的“一层一层覆盖”；最终以 `arena_used_bytes()` 的实测为准。

---

## 4. 一个简单的容量直觉

张量占用的字节数：

```text
元素个数 × 每个元素的字节数
```

- `float32`：每个元素 4 字节；
- `int8`：每个元素 1 字节。

例如一个中间特征图：

```text
形状 (1, 16, 16, 8) = 2048 个元素
float32：2048 × 4 = 8192 字节 = 8 KB
int8   ：2048 × 1 = 2048 字节 = 2 KB
```

再比如 S3 人形检测模型：

```text
输入：(1, 96, 96, 1)，int8 → 96×96×1×1 = 9,216 字节
输出：(1, 2)，int8       → 2 字节
```

输入、输出也在 arena 里，而且实际峰值还包括中间层和临时缓冲，所以不能只把输入输出加起来。

---

## 5. 本仓库两个项目的 arena 数据

| 项目 | 请求的 arena | 实测 `arena_used_bytes()` | 说明 |
|---|---:|---:|---|
| 练习 07 XIAO 小模型 | 32 KB | 见串口日志 | 16×16 小 CNN，静态数组 `tensor_arena[32 * 1024]` |
| ESP32-C5 手势 | 50 KB | 未单独记录 | float32 模型，静态数组；验证链路为主 |
| XIAO ESP32-S3 人形检测 | 100 KB + 60 KB esp-nn scratch = 163,840 B | 120,996 B | 内部 RAM 优先，失败回退 PSRAM；模型约 300 KB 在 Flash |

S3 的串口日志：

```text
INFO arena=120996/163840 input=9216 output=2 out_scale=3906/1e6 out_zp=-128
```

读法：

- `120996/163840`：规划后实际使用约 118 KB，给了 160 KB；
- 还有约 42 KB 余量，不要因为“还有余量”就立刻缩小，换模型后要重新测；
- `input=9216` 与 `96×96×1 int8` 对上；`output=2` 与二分类输出对上。

---

## 6. 哪些因素会让 arena 变大

| 因素 | 影响 | 说明 |
|---|---|---|
| 输入尺寸 / 分辨率 | 明显 | 输入张量本身变大，后面的特征图也往往变大 |
| batch size | 明显 | MCU 推理通常固定 `batch=1`；改成多 batch 会让所有激活成倍增加 |
| 层数、通道数 | 明显 | 中间激活更多、更大 |
| 多分支 / 跳跃连接 | 视实现 | 早期张量可能被迫存活更久，抬高峰值 |
| float32 vs int8 | 明显 | float32 激活每元素 4 字节；int8 通常更省，但要结合算子实现看 |
| 算子类型 | 有影响 | 某些卷积、深度卷积、resize、softmax 需要临时缓冲 |
| esp-nn scratch | 固定开销 | 本仓库 S3 额外预留 60 KB；关闭 esp-nn 可减掉，但通常变慢 |
| 模型内预处理层 | 有影响 | `Rescaling`、`Normalization`、`Resizing` 等也会引入张量和计算 |
| 多输入 / 多输出 | 有影响 | 所有输入输出张量都要放进 arena |
| 多个 interpreter / 多个模型 | 明显 | 每个 interpreter 需要自己的 arena；并发时内存要相加 |
| 模型权重和常量 | 通常无关 | 主要占 Flash；只有当模型被拷进 RAM 时才另外占 RAM |

> “int8 一定比 float32 arena 小”在多数模型上成立，但不要只凭理论估；最终要以实际转换后的模型在 TFLM 里跑出来的 `arena_used_bytes()` 为准。

---

## 7. 怎么设置和调整

### 7.1 静态数组

小模型、arena 固定且不大时，直接静态分配最省事：

```cpp
constexpr int kTensorArenaSize = 32 * 1024;
uint8_t tensor_arena[kTensorArenaSize];
```

### 7.2 内部 RAM 优先，失败回退 PSRAM

摄像头、Wi-Fi 等场景常用堆分配，优先内部 RAM：

```cpp
uint8_t *tensor_arena = (uint8_t *)heap_caps_malloc(
    kTensorArenaSize, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);

if (tensor_arena == nullptr) {
    tensor_arena = (uint8_t *)heap_caps_malloc(
        kTensorArenaSize, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
}
```

需要知道的取舍：

- 内部 RAM 访问快，但容量小，还要留给摄像头、Wi-Fi、任务栈；
- PSRAM 容量大，但访问慢；arena 放 PSRAM 会拉长推理时间；
- 分配失败要检查返回值，不要直接把 `nullptr` 传给解释器。

### 7.3 初始化和检查

```cpp
static tflite::MicroInterpreter interpreter(
    model, resolver, tensor_arena, kTensorArenaSize);

if (interpreter.AllocateTensors() != kTfLiteOk) {
    ESP_LOGE(TAG, "AllocateTensors failed, arena=%u",
             (unsigned)kTensorArenaSize);
    return;
}

ESP_LOGI(TAG, "arena=%u/%u input=%u output=%u",
         (unsigned)interpreter.arena_used_bytes(),
         (unsigned)kTensorArenaSize,
         (unsigned)interpreter.input(0)->bytes,
         (unsigned)interpreter.output(0)->bytes);
```

### 7.4 选多大

推荐流程：

1. 先用项目经验值或一个小值启动：练习 07 用 32 KB，摄像头项目用 100 KB 左右；
2. 如果启用了 esp-nn，把 scratch（本仓库为 60 KB）一起加进 `kTensorArenaSize`；
3. 检查 `AllocateTensors()` 是否返回 `kTfLiteOk`；
4. 看 `arena_used_bytes()`，在实测值上加 **10–20% 余量**；
5. 不要盲目设 1 MB，先确认内部 RAM 还够不够摄像头、Wi-Fi 和任务栈；
6. 换模型、换输入尺寸、加减预处理层、开关 esp-nn 后，**重新测一次**。

`arena_used_bytes()` 如果是分配失败后拿不到有效值，就先临时加大 arena 让 `AllocateTensors()` 成功，再读取实际用量。

---

## 8. 常见问题和排查

| 现象 / 日志 | 可能原因 | 处理 |
|---|---|---|
| `AllocateTensors() failed` | arena 太小 | 先看是否打印了内存错误；加大 arena，或临时加后读 `arena_used_bytes()`，再加 10–20% 余量 |
| `Didn't find op for builtin opcode ...` | 算子没注册，不是 arena 问题 | 对照模型实际算子补 `AddXxx()`；不要误以为加大 arena 能解决 |
| 编译通过但运行时崩溃 / 分配失败 | 传入了 `nullptr`、arena 被释放或越界 | 检查分配返回值、生命周期和数组大小 |
| 换模型后突然 `AllocateTensors()` 失败 | 新模型激活更大或算子更多 | 重新测 used；检查是否遗漏 esp-nn scratch 或预处理层 |
| 推理变慢 | arena 回退到了 PSRAM | 尽量把 arena 放内部 RAM；检查内部 RAM 占用；对比耗时 |
| 输出异常 / 分数不动 | 输入没填、dtype / 量化参数不对、没调 `Invoke()` | 先核对输入输出 shape、dtype、scale / zero_point 和调用顺序；不要只怀疑 arena |
| 模型很大，但 arena 没想象中大 | 模型大小和 arena 不是一回事 | 模型在 Flash 时不直接占 arena；看的是激活张量峰值 |

---

## 9. 和 PC、TFLite、模型卡的关系

- **PC 上的 TFLite Interpreter**：运行时动态分配张量，不需要你提供 arena；
- **ESP32 上的 TFLM**：同一份 `.tflite`，但需要调用者提供 arena，`MicroInterpreter` 在 `AllocateTensors()` 时做静态规划；
- **模型大小和 arena 分开记账**：模型看 Flash / 分区；arena 看 RAM；
- **模型卡建议记录**：
  - `kTensorArenaSize`；
  - `arena_used_bytes()`；
  - 输入 / 输出字节数和 dtype；
  - arena 放在内部 RAM 还是 PSRAM；
  - 是否启用 esp-nn、是否包含 scratch；
  - 实测 `Invoke()` 耗时和帧率。

---

## 10. 检查清单

- [ ] 知道模型权重在 Flash 还是 RAM，不和 arena 混为一谈；
- [ ] `kTensorArenaSize` 是否包含 esp-nn scratch（如果启用）；
- [ ] `AllocateTensors()` 返回值已检查；
- [ ] 串口日志打印了 `arena_used_bytes()/kTensorArenaSize`；
- [ ] 实测值上留有 10–20% 余量；
- [ ] 知道 arena 放内部 RAM 还是 PSRAM，并测过延迟；
- [ ] 换模型 / 换输入 / 改预处理 / 开关 esp-nn 后重新测；
- [ ] 不把 `Didn't find op` 误判成 arena 不足。

---

## 11. 记住三句话

1. **arena 是推理运行时的工作内存，不是模型权重存储。**
2. **中间张量按生命周期复用，峰值看同时存活的张量，不是所有层简单相加。**
3. **先分配、再 `AllocateTensors()` 规划、读 `arena_used_bytes()`、加余量、实测；换模型重新来一遍。**

---

## 相关文档

- [部署笔记 · 7.3 Tensor arena](../deployment/README.md#73-tensor-arena)
- [部署笔记 · 8. 实测验证](../deployment/README.md#8-阶段六实测验证)
- [docs/tensorflow.md · TFLite Micro](../docs/tensorflow.md)
- [概念速查](concepts.md)
- [练习 07：XIAO 上板](practice/07-xiao/README.md)
- [练习 08：S3 摄像头](practice/08-camera/README.md)
