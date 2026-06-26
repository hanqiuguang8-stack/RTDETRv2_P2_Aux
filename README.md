# RTDETRv2 P2 Auxiliary Branch

中文说明见 [README_zh-CN.md](README_zh-CN.md).

This repository contains experimental RT-DETRv2 R50vd variants for improving small-object detection with P2 features. It is derived from the official RT-DETRv2 PyTorch codebase, but keeps only the project files needed for the P2Aux and Condition P2Aux experiments.

## Main Ideas

### P2Aux

The backbone returns `[P2, P3, P4, P5]`, while the main RT-DETR encoder and decoder still use three detection levels `[P3, P4, P5]`.
P2 is projected, resized to the F3 spatial size, and fused into F3 through a gated detail branch:

```text
P2 -> projection -> resize to F3 -> detail/gate -> F3* = F3 + alpha * gate * detail
Decoder input: [F3*, F4, F5]
```

P2Aux is not a P2 detection head and does not add a P2 auxiliary loss.

### Condition P2Aux

Condition P2Aux extends the P2Aux branch with conditional gates, especially `SmallGate` and optional `SceneGate`, so that P2 detail features are injected more selectively. The current strongest setting in the recorded VisDrone experiments is:

```text
C2 condition P2Aux + official COCO initialization + 1024 input
```

Seed-42 and seed-43 experiments both outperform the official RT-DETRv2 baseline under aligned training settings.

## Important Files

- `src/zoo/rtdetr/hybrid_encoder.py`
  - Original P2Aux implementation: `P2AuxHybridEncoder`.
- `src/zoo/rtdetr/condition_p2aux/condition_p2aux_encoder.py`
  - Condition P2Aux implementation: `ConditionP2AuxHybridEncoder`.
- `configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml`
  - COCO stage-1 P2Aux training config.
- `configs/rtdetrv2/visdrone/`
  - VisDrone fine-tuning configs for P2Aux and Condition P2Aux.
- `tools/condition_p2aux/run_condition_p2aux_pipeline.sh`
  - Automation script for Condition P2Aux experiment flow.
- `tools/condition_p2aux/check_condition_p2aux_forward.py`
  - Forward sanity check for Condition P2Aux.
- `tools/condition_p2aux/analyze_condition_p2aux_branch.py`
  - Branch contribution diagnosis script.
- `Condition_P2Aux_RTDETRv2_Codex_Guide.md`
  - Detailed Condition P2Aux design, commands, experiment records, and analysis.
- `COCO_P2Aux_to_VisDrone_finetune_Codex_Guide_FIXED.md`
  - Earlier COCO-P2Aux to VisDrone fine-tuning guide and results.
- `P2Aux_COCO_Stage1_Codex_Guide.md`
  - COCO stage-1 P2Aux guide.

## Notes

Model weights, checkpoints, output folders, tensorboard logs, terminal logs, datasets, and generated results are intentionally excluded from this repository. Keep them locally and adjust the config paths before training.

Excluded examples:

```text
output/
weights/
dataset/
*.pth
*.pt
log_*.txt
events.out.tfevents.*
```

## Example Commands

Forward check:

```bash
python tools/check_p2aux_forward.py
python tools/condition_p2aux/check_condition_p2aux_forward.py
```

COCO P2Aux stage-1 training:

```bash
torchrun --nproc_per_node=1 tools/train.py   -c configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml   -t /path/to/rtdetrv2_r50vd_6x_coco_ema.pth   --seed 42 --use-amp
```

Condition P2Aux VisDrone fine-tuning, official COCO initialization:

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 tools/train.py   -c configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c2_condition_p2aux_smallgate_a05_officialcoco_gpu0_bs4.yml   -t /path/to/rtdetrv2_r50vd_6x_coco_ema.pth   --seed 42 --use-amp
```

Seed-43 repeat:

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 tools/train.py   -c configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c2_condition_p2aux_smallgate_a05_officialcoco_seed43_gpu0_bs4.yml   -t /path/to/rtdetrv2_r50vd_6x_coco_ema.pth   --seed 43 --use-amp
```
