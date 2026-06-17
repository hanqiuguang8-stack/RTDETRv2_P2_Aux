# RT-DETRv2-R50VD P2 Auxiliary Branch：COCO 第一阶段训练 Codex 指导文件

> 目标：在原始 `zheli-hub/RT-DETRv2` 仓库中，基于 `rtdetrv2_r50vd_6x_coco.yml` 的模型结构，加入 **P2 辅助分支**，先进行 COCO 阶段训练/验证。核心目标是在不破坏中大目标性能 `APm / APl` 的前提下，让模型获得更好的小目标细节感知能力，为后续 VisDrone 微调提供权重初始化。

---

## 0. 背景与核心思想

原始 RT-DETRv2-R50VD 的主检测结构是：

```text
Backbone: PResNet-R50VD
Encoder: HybridEncoder
Decoder: RTDETRTransformerv2
```

原始配置中，`PResNet.return_idx: [1, 2, 3]`，因此 backbone 默认只返回 `P3 / P4 / P5` 三个尺度；`HybridEncoder.in_channels: [512, 1024, 2048]`；`RTDETRTransformerv2.num_levels: 3`，decoder 只接收 stride `[8, 16, 32]` 的三层特征。

本次不要把 P2 作为正式第 4 个 decoder level 加入，也不要把 decoder 改成 4 层。正确做法是：

```text
Backbone 返回 P2/P3/P4/P5
        │
        ├── P2：只进入辅助分支，用于增强 F3
        │
        └── P3/P4/P5：进入原始 HybridEncoder 主分支
                         ↓
                     输出 F3/F4/F5
                         ↓
              P2 辅助增强 F3，但不新增 decoder level
                         ↓
              Decoder 仍然只接收 [F3, F4, F5]
```

关键原则：

```text
P2 可以帮助模型看清小目标；
P2 不直接参与 query selection；
Decoder 仍然只从 F3/F4/F5 生成 query；
避免 query 过度依赖 P2，缓解中大目标性能下降。
```

---

## 1. 仓库克隆与基础环境

在服务器上执行：

```bash
git clone https://github.com/zheli-hub/RT-DETRv2.git
cd RT-DETRv2/rtdetrv2_pytorch

git checkout -b p2aux_coco_stage1
```

如果需要新建环境：

```bash
conda create -n rtdetrv2_p2aux python=3.10 -y
conda activate rtdetrv2_p2aux

# 根据服务器 CUDA 版本安装 torch / torchvision
# 下面只是示例，实际按服务器 CUDA 环境选择合适版本
pip install torch torchvision torchaudio

pip install -r requirements.txt
pip install pycocotools opencv-python scipy tqdm tensorboard
```

---

## 2. COCO 数据集路径

默认工程使用相对路径：

```text
RT-DETRv2/rtdetrv2_pytorch/dataset/coco/
├── train2017/
├── val2017/
└── annotations/
    ├── instances_train2017.json
    └── instances_val2017.json
```

如果 COCO 数据集在其他路径，建议创建软链接：

```bash
mkdir -p dataset
ln -s /your/path/to/coco dataset/coco
```

检查：

```bash
ls dataset/coco/train2017 | head
ls dataset/coco/val2017 | head
ls dataset/coco/annotations
```

---

## 3. 准备原始 RT-DETRv2-R50VD COCO 权重

创建权重目录：

```bash
mkdir -p weights
```

将原始 `rtdetrv2_r50vd_6x_coco.pth` 放到：

```text
weights/rtdetrv2_r50vd_6x_coco.pth
```

后续 P2Aux 训练使用 `-t` 参数加载该权重进行 tuning：

```bash
-t weights/rtdetrv2_r50vd_6x_coco.pth
```

注意：`-t / --tuning` 是为了把已有 COCO 检测能力迁移到新模型中，新增的 P2 辅助模块会随机初始化，原始 backbone / 主 encoder / decoder 尽量加载已有权重。

---

## 4. 需要修改的文件总览

Codex 需要修改或新增以下文件：

```text
1. src/zoo/rtdetr/hybrid_encoder.py
   - 修改 __all__
   - 新增 P2AuxHybridEncoder 类

2. src/zoo/rtdetr/__init__.py
   - 导入 P2AuxHybridEncoder，确保注册系统能找到新 encoder

3. configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml
   - 新建 COCO-P2Aux 配置文件

4. 可选：tools/check_p2aux_forward.py
   - 新建结构检查脚本，确认 backbone 输出 4 层、encoder 输出 3 层
```

不要修改：

```text
src/zoo/rtdetr/rtdetrv2_decoder.py
```

原因：当前目标是让 P2 不进入 query selection，所以不应该改 decoder 支持 4 层输入。

---

## 5. 修改 `src/zoo/rtdetr/hybrid_encoder.py`

### 5.1 修改 `__all__`

找到：

```python
__all__ = ['HybridEncoder']
```

改成：

```python
__all__ = ['HybridEncoder', 'P2AuxHybridEncoder']
```

### 5.2 检查必要 import

确保文件顶部已经有以下 import：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
```

如果原文件已有，不要重复添加。

### 5.3 在 `HybridEncoder` 类后新增 `P2AuxHybridEncoder`

将下面完整代码添加到 `HybridEncoder` 类定义结束之后。不要删除原始 `HybridEncoder`。

```python
@register()
class P2AuxHybridEncoder(HybridEncoder):
    """
    P2 辅助分支版 HybridEncoder。

    核心思想：
        Backbone 返回 [P2, P3, P4, P5]；
        P2 只作为辅助分支增强 F3；
        主检测分支仍然只使用 P3/P4/P5；
        decoder 仍然只接收 [F3, F4, F5]；
        因此 P2 不进入 query selection，避免 query 过度依赖 P2。

    输入 feats:
        feats[0]: P2, stride=4,  channels=256
        feats[1]: P3, stride=8,  channels=512
        feats[2]: P4, stride=16, channels=1024
        feats[3]: P5, stride=32, channels=2048

    输出 outs:
        outs[0]: F3, stride=8,  channels=256
        outs[1]: F4, stride=16, channels=256
        outs[2]: F5, stride=32, channels=256
    """

    __share__ = ['eval_spatial_size', ]

    def __init__(
        self,
        p2_in_channels=256,
        p2_alpha=0.1,
        p2_detach=False,
        p2_fuse_type='add',
        p2_zero_init=True,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        assert p2_fuse_type in ['add', 'gate'], \
            f"p2_fuse_type must be 'add' or 'gate', but got {p2_fuse_type}"

        self.p2_alpha = p2_alpha
        self.p2_detach = p2_detach
        self.p2_fuse_type = p2_fuse_type
        self.p2_zero_init = p2_zero_init

        # ---------------------------------------------------------
        # 1. P2 通道投影
        # ---------------------------------------------------------
        # ResNet50-vd 的 P2/C2 通道数通常是 256。
        # 这里统一投影到 hidden_dim，使其可以和 F3 相加或门控。
        self.p2_proj = ConvNormLayer(
            p2_in_channels,
            self.hidden_dim,
            kernel_size=1,
            stride=1,
            act='silu'
        )

        # ---------------------------------------------------------
        # 2. P2 细节特征分支
        # ---------------------------------------------------------
        # 用低层 P2 提取边缘、纹理、小目标局部细节。
        # 这些细节只增强 F3，不直接进入 decoder。
        self.p2_detail = nn.Sequential(
            ConvNormLayer(self.hidden_dim, self.hidden_dim, 3, 1, act='silu'),
            ConvNormLayer(self.hidden_dim, self.hidden_dim, 3, 1, act='silu'),
        )

        # ---------------------------------------------------------
        # 3. P2 空间门控分支
        # ---------------------------------------------------------
        # 输出 1 通道 gate，范围 0~1。
        # gate 控制哪些空间位置更需要注入 P2 细节。
        self.p2_gate = nn.Sequential(
            ConvNormLayer(self.hidden_dim, self.hidden_dim, 3, 1, act='silu'),
            nn.Conv2d(self.hidden_dim, 1, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid()
        )

        # ---------------------------------------------------------
        # 4. 安全初始化
        # ---------------------------------------------------------
        # 让 P2 分支训练开始时尽量不改变原始 RT-DETRv2 表达：
        #   F3_enhanced ≈ F3
        # 这样可以避免 P2 随机初始化破坏中大目标性能。
        if self.p2_zero_init:
            self._init_p2_aux_as_identity()

    def _init_p2_aux_as_identity(self):
        """
        将 detail 分支最后一层卷积置零。
        这样初始时 detail ≈ 0，F3_enhanced ≈ F3。
        """
        last_detail_layer = self.p2_detail[-1]

        # ConvNormLayer 内部通常有 self.conv。
        if hasattr(last_detail_layer, 'conv'):
            nn.init.zeros_(last_detail_layer.conv.weight)
            if last_detail_layer.conv.bias is not None:
                nn.init.zeros_(last_detail_layer.conv.bias)

        # gate 最后一层是 nn.Conv2d。
        # 初始化为 0 后，sigmoid 输出约 0.5。
        # 因为 detail 初始接近 0，所以不会扰动 F3。
        gate_conv = self.p2_gate[-2]
        nn.init.zeros_(gate_conv.weight)
        if gate_conv.bias is not None:
            nn.init.zeros_(gate_conv.bias)

    def forward(self, feats):
        """
        forward 流程：
            feats = [P2, P3, P4, P5]
            P2 单独走辅助分支
            P3/P4/P5 走原始 HybridEncoder
            P2 辅助增强 F3
            返回 [F3_enhanced, F4, F5]
        """

        assert len(feats) == len(self.in_channels) + 1, \
            f"P2AuxHybridEncoder expects [P2,P3,P4,P5], but got {len(feats)} feats"

        # ---------------------------------------------------------
        # 1. 拆分 P2 和主分支特征
        # ---------------------------------------------------------
        p2 = feats[0]
        main_feats = feats[1:]  # P3/P4/P5

        # ---------------------------------------------------------
        # 2. 主分支仍然完全复用原始 HybridEncoder
        # ---------------------------------------------------------
        # outs = [F3, F4, F5]
        outs = super().forward(main_feats)

        # ---------------------------------------------------------
        # 3. 可选 detach
        # ---------------------------------------------------------
        # 第一阶段建议 p2_detach=False。
        # 这样 P2 辅助分支可以参与训练，学习小目标细节。
        if self.p2_detach:
            p2 = p2.detach()

        # ---------------------------------------------------------
        # 4. P2 投影到 hidden_dim
        # ---------------------------------------------------------
        p2 = self.p2_proj(p2)

        # ---------------------------------------------------------
        # 5. P2 对齐到 F3 尺寸
        # ---------------------------------------------------------
        # P2 stride=4，F3 stride=8。
        # 因此 P2 通常比 F3 大一倍，这里下采样到 F3 的 H,W。
        p2 = F.interpolate(
            p2,
            size=outs[0].shape[-2:],
            mode='bilinear',
            align_corners=False
        )

        # ---------------------------------------------------------
        # 6. 生成 P2 细节和 gate
        # ---------------------------------------------------------
        detail = self.p2_detail(p2)  # [B, 256, H3, W3]
        gate = self.p2_gate(p2)      # [B, 1,   H3, W3]

        # ---------------------------------------------------------
        # 7. 融合到 F3
        # ---------------------------------------------------------
        if self.p2_fuse_type == 'add':
            # add 模式：
            # P2 提供 detail feature，gate 控制注入区域。
            outs[0] = outs[0] + self.p2_alpha * gate * detail

        elif self.p2_fuse_type == 'gate':
            # gate 模式：
            # P2 只提供空间门控，不直接注入 detail。
            outs[0] = outs[0] * (1.0 + self.p2_alpha * gate)

        return outs
```

---

## 6. 修改 `src/zoo/rtdetr/__init__.py`

找到：

```python
from .hybrid_encoder import HybridEncoder
```

改成：

```python
from .hybrid_encoder import HybridEncoder, P2AuxHybridEncoder
```

目的：让配置文件中的 `encoder: P2AuxHybridEncoder` 能被注册系统找到。

---

## 7. 新建 COCO-P2Aux 配置文件

新建：

```text
configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml
```

写入：

```yaml
__include__: [
  '../dataset/coco_detection.yml',
  '../runtime.yml',
  './include/dataloader.yml',
  './include/optimizer.yml',
  './include/rtdetrv2_r50vd.yml',
]

output_dir: ./output/rtdetrv2_r50vd_6x_coco_p2aux


# ------------------------------------------------------------
# 1. 模型结构
# ------------------------------------------------------------
# 原始 RTDETR:
#   backbone: PResNet
#   encoder: HybridEncoder
#   decoder: RTDETRTransformerv2
#
# 这里只替换 encoder。
RTDETR:
  backbone: PResNet
  encoder: P2AuxHybridEncoder
  decoder: RTDETRTransformerv2


# ------------------------------------------------------------
# 2. Backbone: 返回 P2/P3/P4/P5
# ------------------------------------------------------------
PResNet:
  depth: 50
  variant: d
  freeze_at: 0

  # 原始是 [1, 2, 3]，只返回 P3/P4/P5。
  # 这里改成 [0, 1, 2, 3]，让 P2 也返回。
  # 注意：P2 只给 P2AuxHybridEncoder 使用，不进入 decoder。
  return_idx: [0, 1, 2, 3]

  num_stages: 4
  freeze_norm: True

  # 本工程实际执行时设为 False，避免构建模型时联网下载 backbone 预训练权重。
  # COCO 检测权重会通过训练命令的 -t 参数加载。
  pretrained: False


# ------------------------------------------------------------
# 3. P2Aux Encoder
# ------------------------------------------------------------
P2AuxHybridEncoder:
  # 主检测分支仍然只处理 P3/P4/P5。
  # P2 不放进 in_channels。
  in_channels: [512, 1024, 2048]
  feat_strides: [8, 16, 32]

  # P2 辅助分支参数
  p2_in_channels: 256

  # 第一阶段先用 0.1，目标是安全，不伤害 APm/APl。
  p2_alpha: 0.1

  # 第一阶段建议 False，让 P2 分支可以学习。
  p2_detach: False

  # add: 注入 P2 detail + gate；
  # gate: 只做空间门控。
  # 第一轮主实验建议 add。
  p2_fuse_type: add

  # 安全初始化，保证初始状态接近原始 RT-DETRv2。
  p2_zero_init: True

  # 以下保持原始 HybridEncoder 参数
  hidden_dim: 256
  use_encoder_idx: [2]
  num_encoder_layers: 1
  nhead: 8
  dim_feedforward: 1024
  dropout: 0.
  enc_act: 'gelu'

  expansion: 1.0
  depth_mult: 1
  act: 'silu'


# ------------------------------------------------------------
# 4. Decoder 保持 3 层，P2 不进入 query selection
# ------------------------------------------------------------
RTDETRTransformerv2:
  feat_channels: [256, 256, 256]
  feat_strides: [8, 16, 32]
  hidden_dim: 256
  num_levels: 3
  num_layers: 6
  num_queries: 300

  num_denoising: 100
  label_noise_ratio: 0.5
  box_noise_scale: 1.0
  eval_idx: -1

  num_points: [4, 4, 4]
  cross_attn_method: default
  query_select_method: default


# ------------------------------------------------------------
# 5. PostProcessor
# ------------------------------------------------------------
RTDETRPostProcessor:
  num_top_queries: 300


# ------------------------------------------------------------
# 6. Criterion 保持原始
# ------------------------------------------------------------
RTDETRCriterionv2:
  weight_dict: {loss_vfl: 1, loss_bbox: 5, loss_giou: 2,}
  losses: ['vfl', 'boxes', ]
  alpha: 0.75
  gamma: 2.0

  matcher:
    type: HungarianMatcher
    weight_dict: {cost_class: 2, cost_bbox: 5, cost_giou: 2}
    alpha: 0.25
    gamma: 2.0


# ------------------------------------------------------------
# 7. Optimizer 保持原始 r50vd_6x_coco 设置
# ------------------------------------------------------------
optimizer:
  type: AdamW
  params:
    -
      params: '^(?=.*backbone)(?!.*norm).*$'
      lr: 0.00001
    -
      params: '^(?=.*(?:encoder|decoder))(?=.*(?:norm|bn)).*$'
      weight_decay: 0.
  lr: 0.0001
  betas: [0.9, 0.999]
  weight_decay: 0.0001
```

---

## 8. 新建结构检查脚本

新建：

```text
tools/check_p2aux_forward.py
```

写入：

```python
import torch
from src.core import YAMLConfig


def main():
    cfg_path = 'configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml'
    cfg = YAMLConfig(cfg_path)
    model = cfg.model
    model.eval()

    x = torch.randn(1, 3, 640, 640)

    with torch.no_grad():
        feats = model.backbone(x)
        print('Backbone outputs:')
        for i, f in enumerate(feats):
            print(i, tuple(f.shape))

        outs = model.encoder(feats)
        print('Encoder outputs:')
        for i, o in enumerate(outs):
            print(i, tuple(o.shape))

    assert len(feats) == 4, 'Backbone should output [P2, P3, P4, P5].'
    assert len(outs) == 3, 'Encoder should output [F3, F4, F5], P2 must not enter decoder.'
    print('P2Aux forward check passed.')


if __name__ == '__main__':
    main()
```

运行：

```bash
python tools/check_p2aux_forward.py
```

预期输出形状类似：

```text
Backbone outputs:
0 (1, 256, 160, 160)    # P2
1 (1, 512, 80, 80)      # P3
2 (1, 1024, 40, 40)     # P4
3 (1, 2048, 20, 20)     # P5

Encoder outputs:
0 (1, 256, 80, 80)      # F3
1 (1, 256, 40, 40)      # F4
2 (1, 256, 20, 20)      # F5

P2Aux forward check passed.
```

关键判断：

```text
Backbone 输出 4 层：P2/P3/P4/P5
Encoder 输出 3 层：F3/F4/F5
Decoder 仍然只接收 3 层
```

---

## 9. 先验证原始 baseline 权重

训练 P2Aux 前，先验证原始 COCO 权重是否可用，并记录 baseline 指标。

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_r50vd_6x_coco.yml \
  -r weights/rtdetrv2_r50vd_6x_coco.pth \
  --test-only
```

记录：

```text
AP
AP50
AP75
APs
APm
APl
```

后续 P2Aux 结果必须和这个 baseline 对比。

---

## 10. 开始 COCO 第一阶段训练

### 10.1 推荐主实验 A1

实验设置：

```text
实验名：COCO-P2Aux-A1
配置文件：configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml
p2_alpha: 0.1
p2_fuse_type: add
p2_zero_init: True
p2_detach: False
num_queries: 300
初始化：原始 rtdetrv2_r50vd_6x_coco 权重
```

双卡训练命令：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun \
  --nproc_per_node=2 \
  --master_port=7777 \
  tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml \
  -t weights/rtdetrv2_r50vd_6x_coco.pth \
  --use-amp \
  --seed=0 \
  &> log_p2aux_coco_a1.txt 2>&1 &
```

单卡训练命令：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml \
  -t weights/rtdetrv2_r50vd_6x_coco.pth \
  --use-amp \
  --seed=0 \
  &> log_p2aux_coco_a1.txt 2>&1 &
```

查看日志：

```bash
tail -f log_p2aux_coco_a1.txt
```

---

## 11. 权重加载检查

训练日志中如果出现 missing keys，合理的 missing keys 应该主要是新增 P2 辅助模块：

```text
encoder.p2_proj.*
encoder.p2_detail.*
encoder.p2_gate.*
```

如果大量出现下面内容 missing，说明原始权重没有正确加载，需要停止训练排查：

```text
backbone.*
encoder.input_proj.*
encoder.encoder.*
encoder.fpn_blocks.*
encoder.pan_blocks.*
decoder.*
```

---

## 12. 显存不足处理

如果双 3090 训练出现 OOM，可以临时降低 total batch size：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun \
  --nproc_per_node=2 \
  --master_port=7777 \
  tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml \
  -t weights/rtdetrv2_r50vd_6x_coco.pth \
  --use-amp \
  --seed=0 \
  -u train_dataloader.total_batch_size=8 \
  &> log_p2aux_coco_a1_bs8.txt 2>&1 &
```

注意：正式对比时，baseline 和 P2Aux 的 batch size、输入尺寸、训练轮数、增强策略应尽量一致。

---

## 13. 训练完成后验证 P2Aux

假设 best 权重路径为：

```text
output/rtdetrv2_r50vd_6x_coco_p2aux/best.pth
```

验证：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml \
  -r output/rtdetrv2_r50vd_6x_coco_p2aux/best.pth \
  --test-only
```

记录：

```text
AP
AP50
AP75
APs
APm
APl
```

---

## 14. 第一阶段结果记录表

将结果整理成下面格式：

| 实验 | 初始化 | p2_alpha | fuse | AP | AP50 | AP75 | APs | APm | APl |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| COCO-Baseline | 原始 COCO | - | - |  |  |  |  |  |  |
| COCO-P2Aux-A1 | 原始 COCO | 0.1 | add |  |  |  |  |  |  |

---

## 15. 第一阶段结果判断标准

第一阶段不是要求 COCO 大幅涨点，而是验证 P2Aux 是否安全。

### 理想结果

```text
APs ↑
APm ≈ baseline
APl ≈ baseline
AP ↑ 或基本持平
```

结论：P2Aux 在 COCO 上不破坏通用检测能力，可以进入 VisDrone 微调。

### 可接受结果

```text
APs 持平或小幅提升
APm / APl 小幅下降但不明显
整体 AP 基本持平
```

结论：结构基本可用，可进入 VisDrone；同时建议补跑更安全版本。

### 不理想结果

```text
APm / APl 明显下降
整体 AP 明显下降
```

处理顺序：

```text
1. p2_alpha: 0.1 → 0.05
2. p2_fuse_type: add → gate
3. p2_detach: False → True
4. 检查 p2_zero_init 是否生效
5. 检查 P2 是否误进入 decoder
```

---

## 16. 可选补充实验

第一轮只跑 A1。A1 结束后，根据结果决定是否补跑以下实验：

### A2：增强稍强

修改配置：

```yaml
p2_alpha: 0.2
p2_fuse_type: add
```

适用情况：A1 不伤害 APm/APl，但 APs 提升不明显。

### G1：更安全的 gate-only

修改配置：

```yaml
p2_alpha: 0.1
p2_fuse_type: gate
```

适用情况：A1 的 APm/APl 有下降，需要减小 P2 detail 对 F3 的扰动。

### D1：detach P2

修改配置：

```yaml
p2_alpha: 0.1
p2_fuse_type: add
p2_detach: True
```

适用情况：训练不稳定，怀疑 P2 辅助分支反向传播影响 backbone 低层特征。

---

## 17. 第一阶段最终交付物

Codex 完成后，应确认以下文件存在并能正常运行：

```text
src/zoo/rtdetr/hybrid_encoder.py
src/zoo/rtdetr/__init__.py
configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml
tools/check_p2aux_forward.py
```

训练完成后，应保留：

```text
output/rtdetrv2_r50vd_6x_coco_p2aux/best.pth
log_p2aux_coco_a1.txt
```

其中：

```text
output/rtdetrv2_r50vd_6x_coco_p2aux/best.pth
```

将作为第二阶段 VisDrone 微调的初始化权重。

---

## 18. 后续 VisDrone 阶段提醒

进入 VisDrone 微调时需要注意：

```text
COCO 是 80 类；
VisDrone 是 10 类；
分类头需要重新适配；
backbone / encoder / decoder / bbox head 可以迁移；
num_queries 可以根据已有 VisDrone 实验设置调整到 900；
输入尺寸建议和已有 VisDrone 实验保持一致，比如 1024。
```

第二阶段的核心对比应该是：

```text
原始 RT-DETRv2-R50VD COCO 权重 → VisDrone 微调
vs
P2Aux-RT-DETRv2-R50VD COCO 权重 → VisDrone 微调
```

最终目标：

```text
APs 不低于当前 P2-main；
APm / APl 比当前 P2-main 更稳定；
query 不再过度依赖 P2；
整体 AP 不下降或提升。
```

---

## 19. 本次实际落地记录与后续修改入口

本节记录当前 `RTDETR_P2Aux` 工程中已经实际完成的代码修改、设计逻辑和训练参数，后续改实验时优先看这一节。

### 19.1 实际工程与资源路径

```text
工程目录：/home/wang.kui/proj/RTDETR/RTDETR_P2Aux
源码基线：/home/wang.kui/proj/RTDETR/RT-DETR_copy copy/rtdetrv2_pytorch
运行环境：conda env RTDETR
COCO 数据：/mnt/sdb/dataset/2D/COCO2017
COCO 权重：/home/wang.kui/proj/RTDETR/RT-DETR_copy copy/rtdetrv2_r50vd_6x_coco_ema.pth
```

工程内软链接：

```text
dataset/coco -> /mnt/sdb/dataset/2D/COCO2017
weights/rtdetrv2_r50vd_6x_coco.pth -> /home/wang.kui/proj/RTDETR/RT-DETR_copy copy/rtdetrv2_r50vd_6x_coco_ema.pth
```

### 19.2 实际修改文件

```text
src/zoo/rtdetr/hybrid_encoder.py
src/zoo/rtdetr/__init__.py
configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml
tools/check_p2aux_forward.py
```

`src/zoo/rtdetr/hybrid_encoder.py`：

```python
__all__ = ['HybridEncoder', 'P2AuxHybridEncoder']
```

在原始 `HybridEncoder` 后新增 `P2AuxHybridEncoder(HybridEncoder)`，复用原始 `HybridEncoder.forward()` 处理 P3/P4/P5，只额外用 P2 增强 F3。

`src/zoo/rtdetr/__init__.py`：

```python
from .hybrid_encoder import HybridEncoder, P2AuxHybridEncoder
```

保证配置文件中的：

```yaml
RTDETR:
  encoder: P2AuxHybridEncoder
```

可以被注册系统找到。

`tools/check_p2aux_forward.py`：

用于结构检查，确认：

```text
Backbone outputs: P2/P3/P4/P5，共 4 层
Encoder outputs: F3/F4/F5，共 3 层
Decoder input: 仍然只有 F3/F4/F5，不包含 P2
```

运行命令：

```bash
cd /home/wang.kui/proj/RTDETR/RTDETR_P2Aux
conda run -n RTDETR python tools/check_p2aux_forward.py
```

当前已验证通过，输出形状为：

```text
Backbone outputs:
0 (1, 256, 160, 160)
1 (1, 512, 80, 80)
2 (1, 1024, 40, 40)
3 (1, 2048, 20, 20)
Encoder outputs:
0 (1, 256, 80, 80)
1 (1, 256, 40, 40)
2 (1, 256, 20, 20)
P2Aux forward check passed.
```

### 19.3 P2Aux 结构逻辑

输入 `feats`：

```text
feats[0] = P2, stride 4,  channels 256
feats[1] = P3, stride 8,  channels 512
feats[2] = P4, stride 16, channels 1024
feats[3] = P5, stride 32, channels 2048
```

forward 流程：

```text
1. assert len(feats) == len(in_channels) + 1
2. p2 = feats[0]
3. main_feats = feats[1:]  # P3/P4/P5
4. outs = super().forward(main_feats)  # 原始 HybridEncoder 输出 F3/F4/F5
5. p2 可选 detach
6. p2 经过 1x1 ConvNormLayer 投影到 hidden_dim=256
7. p2 resize 到 F3 的 H,W
8. p2_detail 产生 detail feature
9. p2_gate 产生 1 通道空间 gate
10. 只增强 outs[0]，也就是 F3
11. return [F3_enhanced, F4, F5]
```

`add` 模式：

```python
outs[0] = outs[0] + p2_alpha * gate * detail
```

`gate` 模式：

```python
outs[0] = outs[0] * (1.0 + p2_alpha * gate)
```

安全初始化逻辑：

```text
p2_detail 最后一层 conv 置零；
p2_gate 最后一层 conv 置零；
初始时 detail 接近 0，因此 F3_enhanced 约等于 F3；
这样加载原始 COCO 权重时，不会一开始就强扰动主干检测表达。
```

关键约束：

```text
不修改 src/zoo/rtdetr/rtdetrv2_decoder.py
不把 P2 加入 RTDETRTransformerv2.num_levels
不让 P2 进入 query selection
Decoder 始终只接收 3 层特征：[F3, F4, F5]
```

### 19.4 实际 P2Aux 配置参数

实际配置文件：

```text
configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml
```

核心结构参数：

```yaml
RTDETR:
  backbone: PResNet
  encoder: P2AuxHybridEncoder
  decoder: RTDETRTransformerv2

PResNet:
  depth: 50
  variant: d
  freeze_at: 0
  return_idx: [0, 1, 2, 3]
  num_stages: 4
  freeze_norm: True
  pretrained: False
```

这里 `pretrained: False` 是本次实际执行配置，原因是：

```text
1. 训练命令已经通过 -t 加载完整 RT-DETRv2-R50VD COCO 检测权重；
2. 如果 PResNet.pretrained=True，模型构建时可能尝试联网下载 backbone 预训练权重；
3. 当前服务器网络受限，且这个 backbone 预训练对当前 -t 初始化不是必需项。
```

P2Aux 参数：

```yaml
P2AuxHybridEncoder:
  in_channels: [512, 1024, 2048]
  feat_strides: [8, 16, 32]
  p2_in_channels: 256
  p2_alpha: 0.1
  p2_detach: False
  p2_fuse_type: add
  p2_zero_init: True
  hidden_dim: 256
  use_encoder_idx: [2]
  num_encoder_layers: 1
  nhead: 8
  dim_feedforward: 1024
  dropout: 0.
  enc_act: 'gelu'
  expansion: 1.0
  depth_mult: 1
  act: 'silu'
```

Decoder 参数保持 3 层：

```yaml
RTDETRTransformerv2:
  feat_channels: [256, 256, 256]
  feat_strides: [8, 16, 32]
  hidden_dim: 256
  num_levels: 3
  num_layers: 6
  num_queries: 300
  num_denoising: 100
  label_noise_ratio: 0.5
  box_noise_scale: 1.0
  eval_idx: -1
  num_points: [4, 4, 4]
  cross_attn_method: default
  query_select_method: default
```

训练公共参数来自 include 配置：

```yaml
epoches: 72
use_amp: True
use_ema: True
ema.decay: 0.9999
ema.warmups: 2000
clip_max_norm: 0.1
checkpoint_freq: 1
optimizer: AdamW
base lr: 0.0001
backbone lr: 0.00001
weight_decay: 0.0001
lr_warmup_scheduler: LinearWarmup, warmup_duration 2000
lr_scheduler: MultiStepLR, milestones [1000], gamma 0.1
train_dataloader.total_batch_size: 16
val_dataloader.total_batch_size: 32
train num_workers: 4
val num_workers: 4
multi-scale train sizes: [480, 512, 544, 576, 608, 640, 640, 640, 672, 704, 736, 768, 800]
stop_epoch for strong aug / multiscale: 71
```

### 19.5 当前主实验 A1：加载原始 COCO 权重

实验名：

```text
COCO-P2Aux-A1
```

启动方式：

```bash
cd /home/wang.kui/proj/RTDETR/RTDETR_P2Aux

screen -dmS p2aux_coco_a1 bash -lc "
CUDA_VISIBLE_DEVICES=0,2 PYTHONUNBUFFERED=1 \
/home/wang.kui/conda/envs/RTDETR/bin/torchrun \
  --nproc_per_node=2 \
  --master_port=7777 \
  tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml \
  -t weights/rtdetrv2_r50vd_6x_coco.pth \
  --use-amp \
  --seed=0 \
  > log_p2aux_coco_a1.txt 2>&1
"
```

实际参数：

```text
GPU: 0,2
nproc_per_node: 2
total_batch_size: 16
per-GPU train batch size: 8
val total_batch_size: 32
per-GPU val batch size: 16
seed: 0
AMP: enabled
EMA: enabled
初始化: weights/rtdetrv2_r50vd_6x_coco.pth
日志: log_p2aux_coco_a1.txt
输出目录: output/rtdetrv2_r50vd_6x_coco_p2aux
```

权重加载预检结果：

```text
matched=744
missed=26
unmatched=0
```

合理 missing keys 全部来自新增 P2Aux 分支：

```text
encoder.p2_proj.*
encoder.p2_detail.*
encoder.p2_gate.*
```

### 19.6 验证、保存和结果文件

当前训练循环行为：

```text
每个 epoch 训练完成后都会自动跑 val_dataloader 上的 COCO evaluator；
每个 epoch 保存 last.pth；
checkpoint_freq=1，因此每个 epoch 还会保存 checkpointXXXX.pth；
当验证 AP 刷新 best_stat 时，保存 best.pth。
```

主实验关键输出：

```text
output/rtdetrv2_r50vd_6x_coco_p2aux/best.pth
output/rtdetrv2_r50vd_6x_coco_p2aux/last.pth
log_p2aux_coco_a1.txt
```

手动验证 best 权重：

```bash
cd /home/wang.kui/proj/RTDETR/RTDETR_P2Aux
CUDA_VISIBLE_DEVICES=0 /home/wang.kui/conda/envs/RTDETR/bin/python tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml \
  -r output/rtdetrv2_r50vd_6x_coco_p2aux/best.pth \
  --test-only
```

### 19.7 Scratch 对照实验记录

曾启动过一个不加载 `-t` 的 P2Aux scratch 实验，用于验证同结构从零训练能力；后续按需可重跑。

启动命令：

```bash
cd /home/wang.kui/proj/RTDETR/RTDETR_P2Aux

screen -dmS p2aux_coco_scratch bash -lc "
CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 \
/home/wang.kui/conda/envs/RTDETR/bin/python tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml \
  --use-amp \
  --seed=0 \
  --output-dir ./output/rtdetrv2_r50vd_6x_coco_p2aux_scratch \
  -u train_dataloader.total_batch_size=8 val_dataloader.total_batch_size=16 \
  > log_p2aux_coco_scratch.txt 2>&1
"
```

注意：

```text
该实验没有 -t 参数，因此 tuning=None；
同样使用 P2Aux 模型结构；
由于只用 GPU 3 单卡，total_batch_size 改为 8；
该实验已按需停止，不作为当前主实验交付结果。
```

如果要做严格 scratch 结构消融，需要同时跑：

```text
原始 RT-DETRv2 scratch baseline
P2Aux RT-DETRv2 scratch
```

并保持 batch size、epoch、增强、seed、optimizer 完全一致。

### 19.8 后续修改入口

改 P2 注入强度：

```yaml
# configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_p2aux.yml
P2AuxHybridEncoder:
  p2_alpha: 0.05  # 或 0.2
```

改融合方式：

```yaml
P2AuxHybridEncoder:
  p2_fuse_type: gate  # add 或 gate
```

阻断 P2 对 backbone 低层的反传：

```yaml
P2AuxHybridEncoder:
  p2_detach: True
```

如果 APm/APl 下降，建议修改顺序：

```text
1. p2_alpha: 0.1 -> 0.05
2. p2_fuse_type: add -> gate
3. p2_detach: False -> True
4. 检查 p2_zero_init 是否仍为 True
5. 再次确认 decoder num_levels 仍为 3
```

如果要改 P2Aux 模块内部结构，入口是：

```text
src/zoo/rtdetr/hybrid_encoder.py
class P2AuxHybridEncoder
```

优先改这些位置：

```text
p2_proj: P2 通道投影
p2_detail: P2 detail 分支
p2_gate: P2 空间 gate 分支
_init_p2_aux_as_identity: 安全初始化
forward: P2 与 F3 的融合逻辑
```

不建议修改：

```text
src/zoo/rtdetr/rtdetrv2_decoder.py
```

除非实验目标明确变成“P2 作为第 4 个 decoder level 参与 query selection”。当前 P2Aux 设计的核心恰恰是避免这一点。

