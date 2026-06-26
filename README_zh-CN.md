# RTDETRv2 P2 辅助分支

English version: [README.md](README.md).

本仓库包含基于 RT-DETRv2 R50vd 的 P2 辅助特征分支实验代码。代码来自官方 RT-DETRv2 PyTorch 工程，并整理为只包含 P2Aux 与 Condition P2Aux 实验所需文件的发布版本。

## 核心思路

### P2Aux

Backbone 输出 `[P2, P3, P4, P5]`，但 RT-DETR 主 encoder 和 decoder 仍然只使用三层检测特征 `[P3, P4, P5]`。
P2 不作为 decoder 的第 4 个检测层，而是经过投影、resize 和 gate/detail 分支后增强 F3：

```text
P2 -> projection -> resize 到 F3 -> detail/gate -> F3* = F3 + alpha * gate * detail
Decoder 输入: [F3*, F4, F5]
```

因此 P2Aux 不是 P2 检测头，也不是 P2 auxiliary loss。

### Condition P2Aux

Condition P2Aux 在 P2Aux 的基础上加入条件式门控，主要包括 `SmallGate`，以及可选的 `SceneGate`，让 P2 细节特征更有选择地注入 F3。
当前 VisDrone 实验记录中最适合作为后续基础的路线是：

```text
C2 condition P2Aux + official COCO 初始化 + 1024 输入
```

seed42 和 seed43 两组实验都在对齐训练参数后超过 official RT-DETRv2 baseline。

## 重要文件

- `src/zoo/rtdetr/hybrid_encoder.py`
  - 早期 P2Aux 实现：`P2AuxHybridEncoder`。
- `src/zoo/rtdetr/condition_p2aux/condition_p2aux_encoder.py`
  - 条件式 P2Aux 实现：`ConditionP2AuxHybridEncoder`。
- `configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml`
  - COCO stage-1 P2Aux 训练配置。
- `configs/rtdetrv2/visdrone/`
  - VisDrone 上的 P2Aux 与 Condition P2Aux 微调配置。
- `tools/condition_p2aux/run_condition_p2aux_pipeline.sh`
  - Condition P2Aux 自动化实验脚本。
- `tools/condition_p2aux/check_condition_p2aux_forward.py`
  - Condition P2Aux 前向检查脚本。
- `tools/condition_p2aux/analyze_condition_p2aux_branch.py`
  - P2 分支贡献诊断脚本。
- `Condition_P2Aux_RTDETRv2_Codex_Guide.md`
  - Condition P2Aux 结构、命令、实验记录与结果分析。
- `COCO_P2Aux_to_VisDrone_finetune_Codex_Guide_FIXED.md`
  - 早期 COCO-P2Aux 到 VisDrone 微调指导和结果记录。
- `P2Aux_COCO_Stage1_Codex_Guide.md`
  - COCO stage-1 P2Aux 训练指导。

## 说明

本仓库不包含模型权重、checkpoint、训练输出、TensorBoard 日志、终端日志、数据集和生成结果。这些文件保留在本地，训练前需要根据机器环境修改配置文件中的数据集路径和权重路径。

已排除的典型文件：

```text
output/
weights/
dataset/
*.pth
*.pt
log_*.txt
events.out.tfevents.*
```

## 示例命令

前向检查：

```bash
python tools/check_p2aux_forward.py
python tools/condition_p2aux/check_condition_p2aux_forward.py
```

COCO P2Aux stage-1 训练：

```bash
torchrun --nproc_per_node=1 tools/train.py   -c configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml   -t /path/to/rtdetrv2_r50vd_6x_coco_ema.pth   --seed 42 --use-amp
```

Condition P2Aux VisDrone 微调，official COCO 初始化：

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 tools/train.py   -c configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c2_condition_p2aux_smallgate_a05_officialcoco_gpu0_bs4.yml   -t /path/to/rtdetrv2_r50vd_6x_coco_ema.pth   --seed 42 --use-amp
```

seed43 复现实验：

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 tools/train.py   -c configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c2_condition_p2aux_smallgate_a05_officialcoco_seed43_gpu0_bs4.yml   -t /path/to/rtdetrv2_r50vd_6x_coco_ema.pth   --seed 43 --use-amp
```
