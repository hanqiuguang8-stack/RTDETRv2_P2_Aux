# RTDETRv2 P2 Auxiliary Branch

中文说明见 [README_zh-CN.md](README_zh-CN.md).

This repository contains the RT-DETRv2 R50vd P2 auxiliary feature branch experiment code.

The key modification is `P2AuxHybridEncoder` in `src/zoo/rtdetr/hybrid_encoder.py`.
The backbone returns `[P2, P3, P4, P5]`, while the main RT-DETR encoder and decoder still use `[P3, P4, P5]`.
P2 is projected, resized to the F3 spatial size, and fused into F3 through a gated detail branch.

## Included Training Configs

- `configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml`
  - COCO stage-1 training for the P2Aux model.
- `configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_v1_p2aux_add_a01_gpu3_bs4.yml`
  - VisDrone fine-tuning from the COCO-P2Aux best checkpoint.

## Notes

- Model weights, training outputs, tensorboard logs, and generated result files are intentionally excluded.
- The original official RT-DETR README is not included.
- Dataset paths in the config files should be adjusted to match the local machine before training.

## Example Commands

```bash
python tools/check_p2aux_forward.py
```

```bash
torchrun --nproc_per_node=1 tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml \
  -t /path/to/rtdetrv2_r50vd_6x_coco_ema.pth \
  --seed 42 --use-amp
```

```bash
CUDA_VISIBLE_DEVICES=3 torchrun --nproc_per_node=1 tools/train.py \
  -c configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_v1_p2aux_add_a01_gpu3_bs4.yml \
  -t output/rtdetrv2_r50vd_6x_coco_p2aux/best.pth \
  --seed 42 --use-amp
```
