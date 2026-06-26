# Condition P2Aux 使用说明

本文档说明如何在当前工程中使用 **条件式 P2Aux** 方案。

工程目录：

```bash
/home/wang.kui/proj/RTDETR/RTDETR_P2Aux
```

当前实现只在本工程内新增独立文件夹和配置，不修改官方 baseline 工程：

```bash
/home/wang.kui/proj/RTDETR/RT-DETRv2/rtdetrv2_pytorch
```

---

## 1. 方案结构

新增 encoder：

```text
src/zoo/rtdetr/condition_p2aux/condition_p2aux_encoder.py
```

注册入口：

```text
src/zoo/rtdetr/__init__.py
```

新 encoder 名称：

```yaml
ConditionP2AuxHybridEncoder
```

结构保持：

```text
Backbone outputs: [P2, P3, P4, P5]

主路径:
P3, P4, P5 -> HybridEncoder -> F3, F4, F5

辅助路径:
P2 -> p2_proj -> resize to F3 -> p2_detail -> detail
P2 -> p2_proj -> resize to F3 -> p2_gate   -> local_gate

条件门控:
small_gate = SmallGate(concat(F3, detail))
scene_gate = SceneGate(pool(F3), pool(F4), pool(F5))  # 可选

融合:
F3_out = F3 + alpha_max * scene_gate * small_gate * local_gate * detail

Decoder input:
[F3_out, F4, F5]
```

关键约束：

```text
P2 不进入 decoder
decoder feature levels = 3
decoder strides = [8, 16, 32]
num_queries = 300
```

---

## 2. 已实现内容

### 2.1 C2：SmallGate-P2Aux

推荐第一组实验。

配置文件：

```text
configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c2_condition_p2aux_smallgate_a05_officialcoco_gpu0_bs4.yml
```

初始化权重：

```text
/home/wang.kui/proj/RTDETR/RT-DETR_copy copy/rtdetrv2_r50vd_6x_coco_ema.pth
```

关键设置：

```yaml
encoder: ConditionP2AuxHybridEncoder
p2_aux_mode: scale_conditioned
alpha_max: 0.5
use_local_gate: True
use_small_gate: True
use_scene_gate: False
p2_detach: False
p2_zero_init: True
small_gate_bias_init: -2.0
```

输出目录：

```text
output/visdrone_condition_p2aux/C2_smallgate_a05_officialcoco_gpu0_bs4
```

### 2.2 C2：SmallGate-P2Aux + COCO-P2Aux 初始化

用于判断 COCO-P2Aux stage 是否对条件门控有帮助。

配置文件：

```text
configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c2_condition_p2aux_smallgate_a05_cocop2aux_ep22_gpu0_bs4.yml
```

初始化权重：

```text
output/rtdetrv2_r50vd_6x_coco_p2aux/best.pth
```

输出目录：

```text
output/visdrone_condition_p2aux/C2_smallgate_a05_cocop2aux_ep22_gpu0_bs4
```

### 2.3 C4：SceneGate + SmallGate

这是可选实验，不建议第一轮直接跑。

配置文件：

```text
configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c4_condition_p2aux_scene_smallgate_a05_officialcoco_gpu0_bs4.yml
```

关键差异：

```yaml
use_scene_gate: True
```

说明：当前 C4 只启用 SceneGate 结构，没有实现显式 small gate / large suppress loss。

---

## 3. 尚未实现的二阶段功能

当前未实现：

```text
lambda_small_gate
lambda_large_suppress
small gate 显式 BCE loss
large object suppression loss
```

原因：

```text
这些功能需要修改 RTDETRCriterionv2，并将 encoder 里的 gate map 传到 loss dict。
这会引入新变量，建议等 C2 结果出来后再做。
```

当前 C2 只依靠检测 loss 学习 `small_gate`。

---

## 4. 自动化脚本

脚本路径：

```text
tools/condition_p2aux/run_condition_p2aux_pipeline.sh
```

查看帮助：

```bash
cd /home/wang.kui/proj/RTDETR/RTDETR_P2Aux
bash tools/condition_p2aux/run_condition_p2aux_pipeline.sh
```

查看 GPU 和 screen 状态：

```bash
bash tools/condition_p2aux/run_condition_p2aux_pipeline.sh status
```

---

## 5. 推荐启动顺序

建议先等待当前正在跑的 `V2-diagnostic / C1` 完成，再启动 C2。

### 5.1 检查 C2 official COCO 配置

该命令只做前向和权重加载检查，不训练：

```bash
cd /home/wang.kui/proj/RTDETR/RTDETR_P2Aux
bash tools/condition_p2aux/run_condition_p2aux_pipeline.sh check-c2-official 0
```

检查通过时应看到：

```text
encoder_outputs: [(1, 256, 128, 128), (1, 256, 64, 64), (1, 256, 32, 32)]
ConditionP2Aux forward check passed.
```

其中：

```text
128 x 128 = stride 8 F3_out
64 x 64  = stride 16 F4
32 x 32  = stride 32 F5
```

如果输出为 4 个 feature level，说明 P2 被错误送入 decoder，必须停止。

### 5.2 启动 C2 official COCO 训练

使用 GPU0：

```bash
cd /home/wang.kui/proj/RTDETR/RTDETR_P2Aux
bash tools/condition_p2aux/run_condition_p2aux_pipeline.sh train-c2-official 0
```

脚本会用 `screen -dmS` 后台启动训练，返回后训练仍在后台运行。

screen 名称：

```text
condition_p2aux_c2_official_gpu0_bs4
```

日志文件：

```text
log_condition_p2aux_c2_official_gpu0_bs4.txt
```

查看日志：

```bash
bash tools/condition_p2aux/run_condition_p2aux_pipeline.sh tail-c2-official 0
```

进入 screen：

```bash
screen -r condition_p2aux_c2_official_gpu0_bs4
```

退出 screen 但不停止训练：

```text
Ctrl-a d
```

停止该训练：

```bash
screen -S condition_p2aux_c2_official_gpu0_bs4 -X quit
```

### 5.3 一条命令检查并启动 C2

如果确定要直接衔接 check + train：

```bash
cd /home/wang.kui/proj/RTDETR/RTDETR_P2Aux
bash tools/condition_p2aux/run_condition_p2aux_pipeline.sh pipeline-c2-official 0
```

该命令会先运行前向检查，检查通过后启动后台训练。

---

## 6. 训练完成后的统计

训练完成并生成：

```text
output/visdrone_condition_p2aux/C2_smallgate_a05_officialcoco_gpu0_bs4/best.pth
```

之后运行：

```bash
cd /home/wang.kui/proj/RTDETR/RTDETR_P2Aux
bash tools/condition_p2aux/run_condition_p2aux_pipeline.sh stats-c2-official 0
```

输出文件：

```text
output/visdrone_condition_p2aux/C2_smallgate_a05_officialcoco_gpu0_bs4/condition_p2aux_stats_full.json
```

重点看：

```text
delta_over_f3_l2_global
small_gate_mean/std/min/max
scene_gate_mean/std/min/max
small_gate_small_box_mean
small_gate_large_box_mean
delta_f3_small_box_ratio
delta_f3_large_box_ratio
```

理想趋势：

```text
small_gate_small_box_mean > small_gate_large_box_mean
delta_f3_small_box_ratio > delta_f3_large_box_ratio
```

如果 small box 和 large box 上没有明显差异，说明 SmallGate 没有学到尺度选择性。

---

## 7. 手动训练命令

如果不使用自动化脚本，也可以手动运行。

### C2 official COCO

```bash
cd /home/wang.kui/proj/RTDETR/RTDETR_P2Aux

CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
/home/wang.kui/conda/envs/RTDETR/bin/torchrun \
  --nproc_per_node=1 \
  --master_port=7791 \
  tools/train.py \
  -c configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c2_condition_p2aux_smallgate_a05_officialcoco_gpu0_bs4.yml \
  -t "/home/wang.kui/proj/RTDETR/RT-DETR_copy copy/rtdetrv2_r50vd_6x_coco_ema.pth" \
  --seed 42 \
  --use-amp
```

### C2 COCO-P2Aux 初始化

```bash
cd /home/wang.kui/proj/RTDETR/RTDETR_P2Aux

CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
/home/wang.kui/conda/envs/RTDETR/bin/torchrun \
  --nproc_per_node=1 \
  --master_port=7792 \
  tools/train.py \
  -c configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c2_condition_p2aux_smallgate_a05_cocop2aux_ep22_gpu0_bs4.yml \
  -t output/rtdetrv2_r50vd_6x_coco_p2aux/best.pth \
  --seed 42 \
  --use-amp
```

### C4 SceneGate official COCO

```bash
cd /home/wang.kui/proj/RTDETR/RTDETR_P2Aux

CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
/home/wang.kui/conda/envs/RTDETR/bin/torchrun \
  --nproc_per_node=1 \
  --master_port=7794 \
  tools/train.py \
  -c configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c4_condition_p2aux_scene_smallgate_a05_officialcoco_gpu0_bs4.yml \
  -t "/home/wang.kui/proj/RTDETR/RT-DETR_copy copy/rtdetrv2_r50vd_6x_coco_ema.pth" \
  --seed 42 \
  --use-amp
```

---

## 8. 对比基线

已有公平 baseline：

```text
V0 official RT-DETRv2:
AP  = 0.35292
APs = 0.25904
APl = 0.68049
ARs = 0.42907

V1 P2Aux-add-a01:
AP  = 0.35297
APs = 0.25967
APl = 0.64927
ARs = 0.43141
```

C2 成功标准：

```text
APs >= baseline + 0.003
ARs >= baseline + 0.003
AP75 不下降
APl 下降不超过 0.010
整体 AP 持平或提升
```

如果 C2 结果仍然与 baseline 打平，说明仅靠条件式 F3 增强仍然不够，后续应考虑：

```text
1. 实现 C3 的 small gate / large suppress 弱监督；
2. 使用 concat(F3, detail) + 1x1 conv 替代纯加法；
3. 或重新评估 4-level decoder / P2-main 类方案。
```

---

## 9. 当前实现边界

当前已经完成：

```text
ConditionP2AuxHybridEncoder
SmallGate
SceneGate
C2/C4 配置
前向检查脚本
训练/统计自动化脚本
条件门控统计脚本
```

当前没有启动任何新的 ConditionP2Aux 训练。

当前未完成：

```text
C3/C4 的显式 gate loss
large suppress loss
训练完成后的结果表自动写入 md
```

这些建议在 C2 实验完成后再补。
