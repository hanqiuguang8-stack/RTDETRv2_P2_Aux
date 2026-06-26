# COCO-P2Aux → VisDrone 微调实验指导（修订版）

> 目标：将已经在 COCO 上训练得到的 **RT-DETRv2 + P2Aux 特征辅助分支** 最优权重迁移到 VisDrone2019-DET 上微调，验证该结构是否能提升 UAV 小目标检测能力，并判断是否会损伤中大目标检测性能。

---

## 0. 重要修订说明

本文件中的 **P2Aux** 指的是当前已经实现的 **P2 特征辅助增强分支**，不是额外的 P2 检测头，也不是 P2 auxiliary loss。

当前 P2Aux 正确结构应理解为：

```text
P2 → 1×1 Conv → Resize to F3
   → Detail Conv / Spatial Gate
   → F3* = F3 + α × Gate × Detail
   → Decoder 输入 [F3*, F4, F5]
```

因此，本轮 VisDrone 微调实验的消融变量应围绕：

```yaml
p2_alpha
p2_fuse_type
p2_detach
enable_p2_aux
```

不要围绕下面这种不存在或不适用的参数做实验：

```yaml
lambda_p2_aux
p2_aux_loss
auxiliary_p2_head_loss
```

除非工程中确实另外实现了 P2 检测辅助头和辅助损失，否则 Codex 不得新增 P2 auxiliary loss 作为本轮实验主线。

---

## 1. COCO 阶段已有结果

当前 RT-DETRv2 加入 P2Aux 特征辅助分支后，在 COCO 上最佳权重来自：

```text
best epoch = 22
best.pth 对应 epoch 22
```

核心指标如下：

| 指标 | epoch 22 |
|---|---:|
| AP@[0.50:0.95] | 0.5323 |
| AP50 | 0.7134 |
| AP75 | 0.5737 |
| AP small | 0.3539 |
| AP medium | 0.5790 |
| AP large | 0.6961 |
| AR100 | 0.7241 |
| AR small | 0.5570 |
| AR medium | 0.7638 |
| AR large | 0.8843 |

与最后一轮 epoch 71 相比：

| 指标 | epoch 22 | epoch 71 | 变化 |
|---|---:|---:|---:|
| AP | 0.5323 | 0.5272 | -0.0051 |
| AP50 | 0.7134 | 0.7106 | -0.0028 |
| AP75 | 0.5737 | 0.5693 | -0.0044 |
| AP small | 0.3539 | 0.3479 | -0.0060 |
| AP medium | 0.5790 | 0.5723 | -0.0067 |
| AP large | 0.6961 | 0.6924 | -0.0037 |

结论：

```text
VisDrone 微调必须加载 COCO-P2Aux epoch22 best.pth。
不要加载 epoch71.pth、last.pth 或训练最后一轮权重。
```

---

## 2. 本轮实验要验证的问题

本轮实验的核心不是继续盲目增强 P2，而是回答下面几个问题：

```text
1. COCO-P2Aux epoch22 best.pth 迁移到 VisDrone 后，是否能提升 APs / ARs？
2. P2Aux 对 F3 的特征增强是否能改善 VisDrone 小目标检测？
3. P2Aux 是否会像之前 P2-main / DQ-A4 一样带来尺度偏置，即 APs 提升但 APl 下降？
4. 较弱的 p2_alpha 是否比默认 p2_alpha 更适合 VisDrone？
5. gate 融合是否比 add 融合更安全？
6. P2 是否被错误送入 decoder；如果是，这是实现错误，需要修复。
```

重点观察：

```text
APs / ARs 是否提升；
AP75 是否提升；
APm / APl 是否明显下降；
整体 AP 是否稳定；
query source 是否只来自 F3* / F4 / F5。
```

---

## 3. 与之前实验结论的关系

前面几轮实验得到的关键结论如下：

```text
1. 小目标有效像素不足是基础瓶颈；
2. query coverage 不是主要瓶颈；
3. 很多 query 来自 P2 时，可能提升小目标覆盖，但也可能带来浅层语义不足和尺度偏置；
4. P2 信息有用，但不应让 P2 直接主导主 decoder query selection；
5. density / CGFE 强耦合已经验证风险较大，本轮不再混入；
6. 本轮只验证 COCO-P2Aux 特征辅助分支迁移到 VisDrone 是否有效。
```

因此，本轮设计必须保持变量干净：

```text
不加入 1280 高分辨率微调；
不加入切片训练 / 切片推理；
不加入 NWD / DFL / density / CGFE；
不新增 dynamic query；
不新增 P2 auxiliary loss。
```

---

## 4. 工程路径要求

原始工程目录应为：

```bash
cd /path/to/RT-DETRv2/rtdetrv2_pytorch
```

不要写成：

```bash
cd /path/to/RT-DETRv2/rtdetr_pytorch
```

如果本地工程目录名称不同，以实际仓库目录为准，但 Codex 必须先检查当前目录是否存在：

```bash
ls
ls configs
ls tools
ls src
```

---

## 5. 模型结构要求

### 5.1 P2Aux 正确数据流

Codex 需要确认当前 P2Aux 的数据流为：

```text
Backbone 输出：S2 / S3 / S4 / S5
Neck / Encoder 输入前：
    P2_aux = Conv1x1(S2)
    P2_aux_resized = Resize(P2_aux, size=F3)
    Detail = DetailConv(P2_aux_resized)
    Gate = SpatialGate(P2_aux_resized 或 F3)
    F3* = F3 + p2_alpha × Gate × Detail

Decoder 输入：
    [F3*, F4, F5]
```

### 5.2 Decoder 输入必须检查

正确情况：

```text
Decoder / query selection 输入层级数 = 3
对应层级 = F3*, F4, F5
```

错误情况：

```text
Decoder / query selection 输入层级数 = 4
对应层级 = P2, F3, F4, F5
```

如果出现错误情况，说明 P2 被误送进主 decoder。此时该模型不是 P2Aux，而是 P2-main 或 P2-main-like，必须修复。

### 5.3 本轮不实现 P2 auxiliary loss

Codex 不要实现下面内容：

```text
P2 检测辅助头；
P2 auxiliary detection loss；
lambda_p2_aux；
额外的 P2 Hungarian matching；
推理时 P2 auxiliary head 输出合并。
```

除非用户后续单独要求，否则这些不属于本轮实验。

---

## 6. 第一轮必须跑的实验组

### 6.1 推荐实验表

| 编号 | 模型 | 初始化权重 | 关键参数 | 目的 |
|---|---|---|---|---|
| V0 | 原始 RT-DETRv2-R50VD | 原始 RT-DETRv2-R50VD COCO 权重 | 无 P2Aux、无 P2-main | VisDrone baseline |
| V1 | P2Aux-add | COCO-P2Aux epoch22 best.pth | `p2_alpha=0.1`, `p2_fuse_type=add`, `p2_detach=False` | 主实验，验证 COCO-P2Aux 迁移效果 |
| V2 | P2Aux-weak | COCO-P2Aux epoch22 best.pth | `p2_alpha=0.05`, `p2_fuse_type=add`, `p2_detach=False` | 防止 P2 增强过强导致 APm/APl 下降 |
| V3 | P2Aux-gate | COCO-P2Aux epoch22 best.pth | `p2_alpha=0.1`, `p2_fuse_type=gate`, `p2_detach=False` | 验证空间门控是否更稳 |
| V2b 可选 | P2Aux-disabled | COCO-P2Aux epoch22 best.pth | `p2_alpha=0.0` | 判断收益是否主要来自 COCO-P2Aux 权重本身 |
| V4 可选 | P2-main | 对应 COCO-P2-main 权重 | P2 正式进入 decoder | 对比 P2 直接参与 query 的副作用 |

第一轮优先只跑：

```text
V0 / V1 / V2 / V3
```

V2b 和 V4 是可选诊断，不要一开始混入过多变量。

---

## 7. 每组实验的具体设置

### 7.1 V0：原始 RT-DETRv2-R50VD baseline

目的：建立 VisDrone baseline。

要求：

```yaml
model: RT-DETRv2-R50VD
enable_p2_aux: false
enable_p2_main: false
input_size: 1024
seed: 42
```

初始化：

```text
原始 RT-DETRv2-R50VD COCO 权重
```

注意：

```text
V0 不能写成 RT-DETRv2 / RT-DETRv2-P2 混合 baseline。
V0 必须是不加 P2Aux、不加 P2-main 的原始 RT-DETRv2-R50VD。
```

---

### 7.2 V1：P2Aux-add 主实验

目的：验证 COCO-P2Aux epoch22 best.pth 迁移到 VisDrone 是否有效。

建议配置：

```yaml
enable_p2_aux: true
p2_alpha: 0.1
p2_fuse_type: add
p2_detach: false
input_size: 1024
seed: 42
```

初始化：

```text
COCO-P2Aux epoch22 best.pth
```

预期：

```text
如果 V1 的 APs / ARs / AP75 高于 V0，且 APm / APl 不明显下降，说明 P2Aux 迁移有效。
```

---

### 7.3 V2：P2Aux-weak

目的：验证弱化 P2Aux 是否更适合 VisDrone，尤其避免中大目标下降。

建议配置：

```yaml
enable_p2_aux: true
p2_alpha: 0.05
p2_fuse_type: add
p2_detach: false
input_size: 1024
seed: 42
```

初始化：

```text
COCO-P2Aux epoch22 best.pth
```

判断：

```text
如果 V2 的 APs 略低于 V1，但 APm / APl 更稳，则说明强 P2Aux 存在尺度偏置；
如果 V2 全面高于 V1，则后续应采用 weak P2Aux。
```

---

### 7.4 V3：P2Aux-gate

目的：验证 gate 融合是否比直接 add 融合更稳。

建议配置：

```yaml
enable_p2_aux: true
p2_alpha: 0.1
p2_fuse_type: gate
p2_detach: false
input_size: 1024
seed: 42
```

初始化：

```text
COCO-P2Aux epoch22 best.pth
```

判断：

```text
如果 V3 的 APm / APl 高于 V1，同时 APs 不明显下降，说明 gate 更适合 VisDrone；
如果 V3 APs 下降明显，说明 gate 抑制了小目标细节增强。
```

---

### 7.5 V2b 可选：P2Aux-disabled

目的：判断收益是否来自 COCO-P2Aux 权重本身，而不是 VisDrone 阶段继续使用 P2Aux 增强。

建议配置：

```yaml
enable_p2_aux: true
p2_alpha: 0.0
p2_fuse_type: add
p2_detach: false
input_size: 1024
seed: 42
```

含义：

```text
加载 COCO-P2Aux epoch22 best.pth，但训练和推理时 P2Aux 对 F3 没有实际影响。
```

注意：

```text
p2_alpha=0.0 不等于关闭模型结构加载。
它只是让 P2Aux 分支的输出不参与 F3 增强。
如果代码中 p2_alpha 是可学习参数，Codex 需要确认它在本实验中是否会被训练改动。
若 p2_alpha 会被训练改动，则需要将其固定为 0 或关闭该分支。
```

---

### 7.6 V4 可选：P2-main 对照

目的：对比 P2 直接进入 decoder 与 P2Aux 辅助增强 F3 的区别。

该组不是第一轮必跑项。只有在 V1/V2/V3 已经完成后再考虑。

V4 应明确为：

```text
P2 正式作为 encoder / decoder 输入层级之一。
Decoder 输入为 [P2, P3, P4, P5] 或对应融合后的 4 层特征。
```

它用于检查：

```text
P2 直接参与 query selection 是否导致 query 过度偏向 P2，进而损伤 APm / APl。
```

---

## 8. 统一训练设置

为保证可比性，V0-V3 必须保持以下设置一致。

### 8.1 输入分辨率

```yaml
input_size: 1024
```

第一轮不要混入 1280。

### 8.2 训练轮数

建议：

```yaml
epochs: 60
```

如果你之前 VisDrone 常用 72 epoch，也可以统一使用：

```yaml
epochs: 72
```

关键要求：

```text
所有实验必须使用相同 epochs；
必须保存 best.pth；
最终分析以 best.pth 为主，同时记录 last epoch。
```

### 8.3 学习率

如果沿用之前 VisDrone 稳定配置：

```yaml
base_lr: 2.5e-5
backbone_lr: 5e-6
```

如果担心 COCO-P2Aux 权重被破坏，可使用更保守设置：

```yaml
base_lr: 1.0e-5
backbone_lr: 1.0e-6
```

第一轮建议不要在不同实验之间更换学习率。

### 8.4 Batch size

沿用之前 VisDrone 稳定配置：

```yaml
batch_size: 2
num_workers: 8
```

如果显存允许，可以更大，但所有实验必须一致。

### 8.5 随机种子

必须固定：

```bash
--seed 42
```

如果工程配置文件中也有 seed 字段，应保持一致：

```yaml
seed: 42
```

### 8.6 AMP

建议统一启用：

```bash
--use-amp
```

如果某组不使用 AMP，所有组都必须不使用 AMP。不要混用。

---

## 9. 数据集与类别设置

VisDrone2019-DET 类别数：

```yaml
num_classes: 10
```

类别顺序通常为：

```text
1. pedestrian
2. people
3. bicycle
4. car
5. van
6. truck
7. tricycle
8. awning-tricycle
9. bus
10. motor
```

Codex 需要检查：

```text
1. VisDrone annotation 是否已转换为 COCO json；
2. category_id 是否连续并与 num_classes=10 匹配；
3. background / ignored regions 是否按当前工程规范处理；
4. train / val 路径是否正确。
```

---

## 10. 权重加载要求

### 10.1 微调必须使用 -t，不要使用 -r

微调加载 COCO 权重时使用：

```bash
-t /path/to/coco_p2aux_epoch22_best.pth
```

不要使用：

```bash
-r /path/to/coco_p2aux_epoch22_best.pth
```

原因：

```text
-r 通常表示 resume，会继承 optimizer、epoch、lr scheduler 等训练状态；
-t 通常表示 tuning / pretrain loading，只加载模型权重，更适合 COCO → VisDrone 微调。
```

Codex 需要检查当前工程 `tools/train.py` 中 `-t` 和 `-r` 的实际含义。如果工程定义不同，以代码为准，但目标必须是：

```text
只加载模型权重，不继承 COCO 阶段 optimizer / scheduler / epoch。
```

### 10.2 类别头不匹配处理

COCO 是 80 类，VisDrone 是 10 类。加载 COCO 权重时，检测分类头可能 shape 不匹配。

Codex 需要确保：

```text
1. backbone / encoder / decoder 主体权重能够加载；
2. 分类头不匹配时允许跳过或重新初始化；
3. bbox head 应正常加载，除非工程实现不兼容；
4. P2Aux 分支权重应从 COCO-P2Aux best.pth 加载。
```

如果日志中出现 missing / unexpected keys，必须保存到实验日志中，并判断是否合理。

---

## 11. 配置文件建议命名

建议创建：

```text
configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_v0_base.yml
configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_v1_p2aux_add_a01.yml
configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_v2_p2aux_add_a005.yml
configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_v3_p2aux_gate_a01.yml
```

可选：

```text
configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_v2b_p2aux_disabled_a0.yml
configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_v4_p2main.yml
```

---

## 12. 训练命令模板

进入工程目录：

```bash
cd /path/to/RT-DETRv2/rtdetrv2_pytorch
```

### 12.1 V0 baseline

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun \
  --master_port=7770 \
  --nproc_per_node=2 \
  tools/train.py \
  -c configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_v0_base.yml \
  -t /path/to/original_rtdetrv2_r50vd_coco.pth \
  --seed 42 \
  --use-amp
```

### 12.2 V1 P2Aux-add

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun \
  --master_port=7771 \
  --nproc_per_node=2 \
  tools/train.py \
  -c configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_v1_p2aux_add_a01.yml \
  -t /path/to/coco_p2aux_epoch22_best.pth \
  --seed 42 \
  --use-amp
```

### 12.3 V2 P2Aux-weak

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun \
  --master_port=7772 \
  --nproc_per_node=2 \
  tools/train.py \
  -c configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_v2_p2aux_add_a005.yml \
  -t /path/to/coco_p2aux_epoch22_best.pth \
  --seed 42 \
  --use-amp
```

### 12.4 V3 P2Aux-gate

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun \
  --master_port=7773 \
  --nproc_per_node=2 \
  tools/train.py \
  -c configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_v3_p2aux_gate_a01.yml \
  -t /path/to/coco_p2aux_epoch22_best.pth \
  --seed 42 \
  --use-amp
```

---

## 13. 实验输出目录建议

建议统一保存到：

```text
output/visdrone_p2aux_finetune/
```

具体为：

```text
output/visdrone_p2aux_finetune/V0_base/
output/visdrone_p2aux_finetune/V1_p2aux_add_a01/
output/visdrone_p2aux_finetune/V2_p2aux_add_a005/
output/visdrone_p2aux_finetune/V3_p2aux_gate_a01/
```

每个目录必须保留：

```text
config.yml
train.log
eval.log
best.pth
last.pth
metrics.json 或 log.txt
missing_unexpected_keys.log
```

---

## 14. 必须记录的指标

每组实验至少记录：

```text
best epoch
AP@[0.50:0.95]
AP50
AP75
AP small
AP medium
AP large
AR100
AR small
AR medium
AR large
last epoch 指标
best - last 差异
```

推荐表格：

| Exp | Init | p2_alpha | fuse | detach | Best epoch | AP | AP50 | AP75 | APs | APm | APl | AR100 | ARs | ARm | ARl |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V0 | Original COCO | - | - | - | 70 | 0.3529 | 0.5659 | 0.3620 | 0.2590 | 0.4749 | 0.6805 | 0.5144 | 0.4291 | 0.6376 | 0.8120 |
| V1 | COCO-P2Aux ep22 | 0.1 | add | False | 71 | 0.3530 | 0.5653 | 0.3650 | 0.2597 | 0.4750 | 0.6493 | 0.5158 | 0.4314 | 0.6400 | 0.8024 |
| V2-weak | COCO-P2Aux ep22 | 0.05 | add | False |  |  |  |  |  |  |  |  |  |  |  |
| V3 | COCO-P2Aux ep22 | 0.1 | gate | False |  |  |  |  |  |  |  |  |  |  |  |
| V2-diagnostic | Original COCO | 0.5 | add | False | 70 | 0.3532 | 0.5664 | 0.3635 | 0.2603 | 0.4768 | 0.6870 | 0.5133 | 0.4286 | 0.6386 | 0.8073 |

### 14.1 已完成结果记录：V1 P2Aux-add

记录日期：2026-06-17

实验目录：

```text
/home/wang.kui/proj/RTDETR/RTDETR_P2Aux
```

配置文件：

```text
configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_v1_p2aux_add_a01_gpu3_bs4.yml
```

输出目录：

```text
output/visdrone_p2aux_finetune/V1_p2aux_add_a01_gpu3_bs4
```

日志文件：

```text
log_p2aux_visdrone_v1_gpu3_bs4.txt
output/visdrone_p2aux_finetune/V1_p2aux_add_a01_gpu3_bs4/log.txt
```

初始化权重：

```text
output/rtdetrv2_r50vd_6x_coco_p2aux/best.pth
```

关键训练设置：

```text
GPU: 3
input size: 1024 x 1024
seed: 42
AMP: enabled
train batch size: 4
val batch size: 8
epochs: 72
num_queries: 300
decoder feature levels: 3, [8, 16, 32]
p2_alpha: 0.1
p2_fuse_type: add
p2_detach: False
optimizer: AdamW
backbone lr: 5e-6
base lr: 2.5e-5
weight decay: 1e-4
```

权重加载情况：

```text
missed: []
unmatched:
  decoder.anchors
  decoder.valid_mask
  decoder.denoising_class_embed.weight
  decoder.enc_score_head.weight / bias
  decoder.dec_score_head.*.weight / bias
```

这些 unmatched key 属于预期情况，主要来自：

```text
1. COCO 80 类分类头迁移到 VisDrone 10 类；
2. eval_spatial_size 从 COCO 640 改为 VisDrone 1024，anchors / valid_mask 尺寸变化。
```

训练资源与耗时：

```text
trainable parameters: 44,556,323
max GPU memory: 15,546 MB
training time: 13:02:03
```

最终 best 结果：

| 指标 | V1 P2Aux-add |
|---|---:|
| best epoch | 71 |
| AP@[0.50:0.95] | 0.3530 |
| AP50 | 0.5653 |
| AP75 | 0.3650 |
| AP small | 0.2597 |
| AP medium | 0.4750 |
| AP large | 0.6493 |
| AR100 | 0.5158 |
| AR small | 0.4314 |
| AR medium | 0.6400 |
| AR large | 0.8024 |

last epoch 与 best epoch 相同：

```text
best epoch = 71
last epoch = 71
best - last = 0
```

阶段性结论（更新于 2026-06-18）：

```text
V1 已完成，并且训练过程稳定，没有出现中途崩溃或显存不足。
在相同 1024 输入、seed=42、batch size、epoch 设置下，V1 与原始 RT-DETRv2 baseline 基本打平。
当前不能证明 V1 的收益主要来自 P2Aux 结构；更合理的判断是：1024 输入和对齐训练设置已经提供了主要收益，P2Aux-add-a01 的边际增益非常小。
```

### 14.2 已完成结果记录：V0 official RT-DETRv2 baseline

记录日期：2026-06-18

实验目录：

```text
/home/wang.kui/proj/RTDETR/RT-DETRv2/rtdetrv2_pytorch
```

配置文件：

```text
configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_baseline_coco_bs4_seed42.yml
```

输出目录：

```text
output/visdrone_baseline_finetune/rtdetrv2_r50vd_official_coco_1024_bs4_seed42
```

初始化权重：

```text
/home/wang.kui/proj/RTDETR/RT-DETR_copy copy/rtdetrv2_r50vd_6x_coco_ema.pth
```

关键训练设置：

```text
input size: 1024 x 1024
seed: 42
AMP: enabled
train batch size: 4
val batch size: 8
epochs: 72
num_queries: 300
decoder feature levels: 3, [8, 16, 32]
P2Aux: disabled
```

V0 best 结果：

| 指标 | V0 official baseline |
|---|---:|
| best epoch | 70 |
| AP@[0.50:0.95] | 0.3529 |
| AP50 | 0.5659 |
| AP75 | 0.3620 |
| AP small | 0.2590 |
| AP medium | 0.4749 |
| AP large | 0.6805 |
| AR100 | 0.5144 |
| AR small | 0.4291 |
| AR medium | 0.6376 |
| AR large | 0.8120 |

last epoch 结果：

| 指标 | V0 last epoch 71 |
|---|---:|
| AP@[0.50:0.95] | 0.3529 |
| AP50 | 0.5661 |
| AP75 | 0.3616 |
| AP small | 0.2599 |
| AP medium | 0.4744 |
| AP large | 0.6799 |
| AR100 | 0.5137 |
| AR small | 0.4300 |
| AR medium | 0.6361 |
| AR large | 0.8106 |

### 14.3 V1 P2Aux-add 与 V0 baseline 对比

| 指标 | V1 - V0 |
|---|---:|
| AP | +0.0000 |
| AP50 | -0.0006 |
| AP75 | +0.0030 |
| AP small | +0.0006 |
| AP medium | +0.0001 |
| AP large | -0.0312 |
| AR100 | +0.0014 |
| AR small | +0.0023 |
| AR medium | +0.0025 |
| AR large | -0.0096 |

当前判断：

```text
V1 的整体 AP 与 V0 基本一致，AP75、APs、ARs 有很小提升，但幅度低于强有效性阈值。
V1 的 APl 明显低于 V0，说明该 P2Aux-add-a01 版本可能略偏向中小目标，对大目标存在一定副作用。
因此不能写成“P2Aux 明显提升 VisDrone”，更严谨表述应为“P2Aux 在 1024 输入公平对齐下未取得显著整体收益，仅在 AP75 / 小目标召回上有轻微改善”。
```

### 14.4 P2Aux 分支参与度诊断

诊断脚本：

```text
tools/analyze_p2aux_branch.py
```

统计对象：

```text
配置: configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_v1_p2aux_add_a01_gpu3_bs4.yml
权重: output/visdrone_p2aux_finetune/V1_p2aux_add_a01_gpu3_bs4/best.pth
验证集: VisDrone2019-DET-val, 548 images
结果文件: output/visdrone_p2aux_finetune/V1_p2aux_add_a01_gpu3_bs4/p2aux_branch_stats_full.json
```

统计结果：

| 统计项 | 数值 |
|---|---:|
| `||0.1 * Gate * Detail|| / ||F3||` global L2 | 0.0538 |
| batch mean ratio | 0.0553 |
| batch min / max ratio | 0.0383 / 0.0809 |
| Gate mean | 0.6144 |
| Gate std | 0.2390 |
| Gate min / max | 0.0010 / 0.9956 |
| F3 RMS | 0.9742 |
| Detail RMS | 0.7155 |
| Delta RMS | 0.0524 |

诊断结论：

```text
P2 分支不是完全沉默：Gate 有明显响应，Detail 特征也不是零。
但最终注入 F3 的 delta 只有 F3 全局 L2 范数的约 5.4%，属于温和扰动。
这解释了为什么 V1 没有明显拉开 official baseline：P2Aux 当前只是轻量修饰 F3，没有让 decoder 直接使用 stride-4 P2 信息。
```

### 14.5 已完成诊断实验：V2-diagnostic P2Aux-add-a05 + official COCO

该组与原计划 `V2-weak p2_alpha=0.05` 不同，是新增诊断实验，用来判断更强 P2 注入和“不经过 COCO-P2Aux stage”是否会改变结论。

配置文件：

```text
configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_v2_p2aux_add_a05_officialcoco_gpu0_bs4.yml
```

输出目录：

```text
output/visdrone_p2aux_finetune/V2_p2aux_add_a05_officialcoco_gpu0_bs4
```

日志文件：

```text
log_p2aux_visdrone_v2_a05_officialcoco_gpu0_bs4.txt
```

初始化权重：

```text
/home/wang.kui/proj/RTDETR/RT-DETR_copy copy/rtdetrv2_r50vd_6x_coco_ema.pth
```

关键设置：

```text
input size: 1024 x 1024
seed: 42
AMP: enabled
train batch size: 4
val batch size: 8
epochs: 72
num_queries: 300
decoder feature levels: 3, [8, 16, 32]
p2_alpha: 0.5
p2_fuse_type: add
p2_detach: False
```

权重加载情况：

```text
matched: 727 keys
P2Aux missed: encoder.p2_proj / encoder.p2_detail / encoder.p2_gate 全部分支参数
unmatched: decoder anchors / valid_mask / COCO80 -> VisDrone10 class heads
```

解释：

```text
该组直接用 official COCO 权重初始化，所以新增 P2Aux 分支没有 COCO-P2Aux 预训练参数，而是从初始化开始在 VisDrone 上学习。
如果 V2-diagnostic 优于 V0，说明 P2Aux 结构本身可能有效；
如果仍与 V0 打平或更低，则说明当前“P2 修饰 F3”的结构上限有限，需要考虑 concat 融合或 4-level decoder。
```

训练资源与耗时：

```text
状态: 已完成
best epoch: 70
max GPU memory: 15,546 MB
training time: 13:17:53
```

最终 best 结果：

| 指标 | V2-diagnostic |
|---|---:|
| best epoch | 70 |
| AP@[0.50:0.95] | 0.3532 |
| AP50 | 0.5664 |
| AP75 | 0.3635 |
| AP small | 0.2603 |
| AP medium | 0.4768 |
| AP large | 0.6870 |
| AR100 | 0.5133 |
| AR small | 0.4286 |
| AR medium | 0.6386 |
| AR large | 0.8073 |

last epoch 结果：

| 指标 | V2-diagnostic last epoch 71 |
|---|---:|
| AP@[0.50:0.95] | 0.3530 |
| AP50 | 0.5663 |
| AP75 | 0.3630 |
| AP small | 0.2589 |
| AP medium | 0.4774 |
| AP large | 0.6800 |
| AR100 | 0.5125 |
| AR small | 0.4269 |
| AR medium | 0.6394 |
| AR large | 0.8106 |

V2-diagnostic 与 V0 baseline 对比：

| 指标 | V2-diagnostic - V0 |
|---|---:|
| AP | +0.0003 |
| AP50 | +0.0005 |
| AP75 | +0.0015 |
| AP small | +0.0013 |
| AP medium | +0.0019 |
| AP large | +0.0065 |
| AR100 | -0.0011 |
| AR small | -0.0005 |
| AR medium | +0.0011 |
| AR large | -0.0047 |

V2-diagnostic 与 V1 P2Aux-add 对比：

| 指标 | V2-diagnostic - V1 |
|---|---:|
| AP | +0.0002 |
| AP50 | +0.0011 |
| AP75 | -0.0015 |
| AP small | +0.0007 |
| AP medium | +0.0018 |
| AP large | +0.0377 |
| AR100 | -0.0025 |
| AR small | -0.0028 |
| AR medium | -0.0014 |
| AR large | +0.0049 |

权重清理结果：

```text
保留:
  output/visdrone_p2aux_finetune/V2_p2aux_add_a05_officialcoco_gpu0_bs4/best.pth
  output/visdrone_p2aux_finetune/V2_p2aux_add_a05_officialcoco_gpu0_bs4/checkpoint0070.pth

删除:
  其他 checkpoint*.pth
  last.pth
```

诊断结论：

```text
V2-diagnostic 相比 V0 的 AP、APs、APm、APl 都有轻微提升，但提升幅度仍非常小，整体仍可视为基本打平。
与 V1 相比，V2-diagnostic 的大目标 AP 明显恢复，说明 V1 的 APl 下降更可能来自 COCO-P2Aux epoch22 权重或 alpha=0.1 阶段性迁移偏置，而不是 P2Aux-add 结构必然损伤大目标。
但是 V2-diagnostic 的 AR100 / ARs 没有超过 V0/V1，说明更强 alpha=0.5 并没有显著增强小目标召回。
当前最稳妥结论是：在 1024 输入、seed=42、公平训练设置下，P2Aux-add 只带来极小边际收益；当前“P2 修饰 F3”的结构没有证明出明显优于 official RT-DETRv2 baseline。
后续如果继续验证 P2 信息价值，优先考虑条件式 P2Aux、concat(F3, P2_detail)+1x1 conv，或真正 4-level decoder，而不是继续在简单 add 结构上微调 alpha。
```

---

## 15. 成功标准

P2Aux 被认为有效，需要满足：

```text
1. APs 高于 V0；
2. ARs 高于 V0；
3. AP75 不下降，最好提升；
4. APm / APl 不明显下降；
5. 整体 AP 不明显低于 V0。
```

建议使用以下阈值判断：

```text
APs 提升 ≥ +0.003：有小目标收益；
ARs 提升 ≥ +0.003：小目标召回改善；
APl 下降 ≤ -0.010：需要警惕尺度偏置；
AP 下降 ≤ -0.003：需要谨慎判断，不宜直接宣称有效。
```

几种典型情况：

### 情况 A：V1/V2/V3 中某组 APs、ARs、AP75 提升，APl 不降

结论：

```text
COCO-P2Aux 迁移到 VisDrone 有效。
```

下一步可以做：

```text
高分辨率 1280 微调；
切片训练 / 切片推理；
定位损失优化。
```

### 情况 B：APs 提升，但 APl 明显下降

结论：

```text
P2Aux 有小目标收益，但存在尺度偏置。
```

下一步：

```text
降低 p2_alpha；
尝试 gate；
尝试 p2_detach=True；
检查 F3* / F4 / F5 query source。
```

### 情况 C：V2 比 V1 更稳

结论：

```text
VisDrone 上弱 P2Aux 更合适。
```

后续采用：

```yaml
p2_alpha: 0.05
```

### 情况 D：V3 比 V1 更稳

结论：

```text
gate 融合比直接 add 更适合 VisDrone。
```

后续采用：

```yaml
p2_fuse_type: gate
```

### 情况 E：所有 P2Aux 组都不如 V0

结论：

```text
COCO-P2Aux 对 VisDrone 迁移不明显，或者当前 P2Aux 结构不适合 VisDrone。
```

后续不建议继续强推 P2Aux，应转向：

```text
高分辨率训练；
切片训练；
定位质量优化；
D-FINE / YOLO 系强模型对照。
```

---

## 16. 必须做的结构检查

在正式训练前，Codex 需要添加或运行检查脚本，确认 decoder 输入层级。

### 16.1 需要打印的信息

训练开始前打印：

```text
P2Aux enabled: True/False
p2_alpha: xxx
p2_fuse_type: xxx
p2_detach: xxx
encoder/decoder feature levels: xxx
feature names: F3*, F4, F5
feature shapes: [(B,C,H3,W3), (B,C,H4,W4), (B,C,H5,W5)]
```

如果打印出：

```text
P2, F3, F4, F5
```

则必须停止训练并修复。

### 16.2 伪代码参考

Codex 可在模型 forward 或 debug 模式中增加：

```python
if self.training and getattr(self, 'debug_print_once', True):
    print('[P2Aux Debug] enable_p2_aux:', self.enable_p2_aux)
    print('[P2Aux Debug] p2_alpha:', self.p2_alpha)
    print('[P2Aux Debug] p2_fuse_type:', self.p2_fuse_type)
    print('[P2Aux Debug] p2_detach:', self.p2_detach)
    print('[P2Aux Debug] decoder feature levels:', len(feats))
    print('[P2Aux Debug] decoder feature shapes:', [x.shape for x in feats])
    self.debug_print_once = False
```

要求：

```text
P2Aux 模型中 len(feats) 应该为 3；
对应 F3*, F4, F5。
```

---

## 17. Query source 诊断要求

### 17.1 P2Aux 模型中不要统计 P2 / P3 / P4 / P5

P2Aux 正确结构下，P2 不进入 decoder。因此 query source 诊断应统计：

```text
F3* query ratio
F4 query ratio
F5 query ratio
```

不要写成：

```text
P2 / P3 / P4 / P5 query ratio
```

### 17.2 判断标准

正确情况：

```text
query source 只来自 F3* / F4 / F5
```

错误情况：

```text
query source 中出现 P2
```

如果出现 P2，说明：

```text
P2 被误送入 decoder；
当前实验不再是 P2Aux，而是 P2-main-like；
必须修复结构后重新训练。
```

### 17.3 统计方式

在 query selection 阶段，记录 top-k index，根据 `spatial_shapes` 和 `level_start_index` 判断 index 所属层级。

伪代码：

```python
def get_level_from_index(indices, spatial_shapes, level_start_index):
    # spatial_shapes: Tensor[num_levels, 2]
    # level_start_index: Tensor[num_levels]
    # indices: selected top-k token indices
    level_counts = torch.zeros(len(spatial_shapes), device=indices.device)
    for lvl in range(len(spatial_shapes)):
        start = level_start_index[lvl]
        if lvl + 1 < len(spatial_shapes):
            end = level_start_index[lvl + 1]
        else:
            end = sum([h * w for h, w in spatial_shapes])
        mask = (indices >= start) & (indices < end)
        level_counts[lvl] += mask.sum()
    return level_counts / indices.numel()
```

输出命名：

```text
level0 = F3*
level1 = F4
level2 = F5
```

---

## 18. 可选诊断：p2_detach

如果 V1/V2/V3 出现 APs 提升但 APm/APl 下降，可以补做：

```yaml
enable_p2_aux: true
p2_alpha: 0.1
p2_fuse_type: gate
p2_detach: true
```

目的：

```text
验证是否因为 VisDrone 微调阶段 P2 分支反向梯度过强，影响主干 / F3 表达。
```

注意：

```text
p2_detach=True 是第二轮诊断，不是第一轮必跑项。
```

---

## 19. 不要在第一轮加入的内容

Codex 不要在本轮加入：

```text
1. 1280 输入；
2. 切片训练；
3. 切片推理；
4. NWD / DFL / MPDIoU；
5. density map；
6. CGFE；
7. dynamic query；
8. P2 auxiliary loss；
9. 新的检测头；
10. 蒸馏。
```

原因：

```text
本轮只验证 COCO-P2Aux 权重和 P2Aux 特征辅助分支在 VisDrone 上的迁移效果。
变量越少，结论越清晰。
```

---

## 20. 实验完成后的分析模板

每组实验完成后，按下面格式总结。

### 20.1 单组实验记录

```text
Exp: V1_P2Aux_add_a01
Init: COCO-P2Aux epoch22 best.pth
input: 1024
seed: 42
p2_alpha: 0.1
p2_fuse_type: add
p2_detach: False
best epoch: xx

AP: xxx
AP50: xxx
AP75: xxx
APs: xxx
APm: xxx
APl: xxx
AR100: xxx
ARs: xxx
ARm: xxx
ARl: xxx

last epoch AP: xxx
best - last: xxx
```

### 20.2 对比 V0

```text
V1 - V0:
AP:   +x.xxxx
AP50: +x.xxxx
AP75: +x.xxxx
APs:  +x.xxxx
APm:  +x.xxxx
APl:  +x.xxxx
ARs:  +x.xxxx
```

### 20.3 结论判断

```text
是否提升小目标：是 / 否
是否提升定位质量：看 AP75
是否损伤中大目标：看 APm / APl
是否存在尺度偏置：APs ↑ 但 APl ↓
是否值得继续：是 / 否
```

---

## 21. 最终预期结论

最理想结果：

```text
V1 或 V3 相比 V0：
APs 提升；
ARs 提升；
AP75 提升；
APm / APl 不明显下降；
整体 AP 持平或提升。
```

这说明：

```text
COCO-P2Aux epoch22 best 权重能够迁移到 VisDrone；
P2Aux 特征辅助增强 F3 有助于小目标检测；
相比 P2-main，P2Aux 更可能避免 P2 直接主导 query selection。
```

如果结果不理想，也能得到清晰结论：

```text
如果 APs 不升：说明 COCO-P2Aux 对 VisDrone 小目标迁移有限；
如果 APs 升但 APl 降：说明仍存在尺度偏置，需要弱化或 gate；
如果 V2/V3 更好：说明弱增强或门控比直接增强更适合 VisDrone；
如果 query source 出现 P2：说明实现错误，P2 被误送进 decoder。
```

---

## 22. Codex 执行清单

Codex 按顺序完成：

```text
1. 确认工程目录为 rtdetrv2_pytorch；
2. 检查当前 P2Aux 实现，确认不是 P2 auxiliary loss；
3. 确认 P2Aux decoder 输入为 [F3*, F4, F5]；
4. 添加一次性结构 debug print；
5. 准备 VisDrone 10 类配置；
6. 创建 V0/V1/V2/V3 四个配置文件；
7. 确认所有配置 input=1024、seed=42、epochs 一致；
8. 使用 -t 加载权重，不使用 -r；
9. 训练并保存 best.pth / last.pth；
10. 汇总 AP/AP50/AP75/APs/APm/APl/ARs；
11. 如有必要，添加 F3*/F4/F5 query source 诊断；
12. 输出最终对比表和结论。
```

---

## 23. 一句话总结

本轮实验的正确方向是：

```text
加载 COCO-P2Aux epoch22 best.pth，
在 VisDrone 上固定 1024 输入和 seed，
围绕 p2_alpha / p2_fuse_type 做 P2Aux 特征辅助分支消融，
验证它是否提升 APs / ARs / AP75，
并确认不会像 P2-main 那样让 P2 直接主导 query selection 或明显损伤 APl。
```
