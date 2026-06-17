# RTDETRv2 P2 辅助分支

English version: [README.md](README.md).

本仓库包含 RT-DETRv2 R50vd 的 P2 辅助特征分支实验代码。

核心修改位于 `src/zoo/rtdetr/hybrid_encoder.py` 中的 `P2AuxHybridEncoder`。
Backbone 输出 `[P2, P3, P4, P5]`，但 RT-DETR 主 encoder 和 decoder 仍然只使用 `[P3, P4, P5]`。
P2 特征会先经过投影，再 resize 到 F3 的空间尺寸，最后通过带 gate 的 detail 分支融合进 F3。

## 包含的训练配置

- `configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml`
  - P2Aux 模型的 COCO stage-1 训练配置。
- `configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_v1_p2aux_add_a01_gpu3_bs4.yml`
  - 从 COCO-P2Aux best 权重微调到 VisDrone 的训练配置。

## 说明

- 权重文件、训练输出、TensorBoard 日志和生成结果文件均已排除。
- 未包含官方 RT-DETR README。
- 训练前需要根据本机环境修改配置文件中的数据集路径和权重路径。

## 示例命令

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
