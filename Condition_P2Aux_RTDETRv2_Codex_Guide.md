# 条件式 P2Aux：RT-DETRv2-P2 辅助分支改进实现指导（给 Codex）

## 0. 实验目标

在现有 `RTDETR_P2Aux` 工程上继续修改，不要回到官方原始 RT-DETRv2 工程重新实现。

当前 P2Aux 结构为：

```text
P2
 → p2_proj: 1×1 ConvNorm + SiLU
 → Resize 到 F3 空间尺寸
 → p2_detail:
      3×3 ConvNorm + SiLU
      3×3 ConvNorm + SiLU
 → p2_gate:
      3×3 ConvNorm + SiLU
      1×1 Conv
      Sigmoid
 → F3* = F3 + p2_alpha × gate × detail

Decoder 输入: [F3*, F4, F5]
decoder feature levels = 3
decoder strides = [8, 16, 32]
num_queries = 300
```

已有结果表明：

```text
V1: p2_alpha=0.1, add, p2_detach=False, p2_zero_init=True
AP 与官方 baseline 基本持平；
AP75 / APs / ARs 轻微提升；
APl 明显下降。
```

因此，本轮修改目标不是让 P2 作为第 4 个检测尺度进入 decoder，而是：

```text
保留 P2 辅助分支；
保留 decoder 3-level 输入 [F3_out, F4, F5]；
把无条件 F3 增强改成条件式 F3 增强；
让模型在小目标区域更多使用增强 F3，在大目标区域和背景区域少使用或不使用增强 F3。
```

---

## 1. 工程修改位置

请在已有 P2Aux 工程中修改：

```bash
cd /home/wang.kui/proj/RTDETR/RTDETR_P2Aux
```

不要修改官方 baseline 工程：

```bash
/home/wang.kui/proj/RTDETR/RT-DETRv2/rtdetrv2_pytorch
```

建议新建 git 分支或复制工程：

```bash
cd /home/wang.kui/proj/RTDETR/RTDETR_P2Aux
git status
git checkout -b p2aux_condition_gate
```

如果没有 git：

```bash
cp -r /home/wang.kui/proj/RTDETR/RTDETR_P2Aux \
      /home/wang.kui/proj/RTDETR/RTDETR_P2Aux_ConditionGate
```

---

## 2. 关键原则

### 2.1 必须保留的结构约束

```text
1. P2 不进入 decoder；
2. decoder feature levels 必须仍然是 3；
3. decoder 输入必须是 [F3_out, F4, F5]；
4. decoder strides 必须仍然是 [8, 16, 32]；
5. num_queries 第一轮保持 300；
6. 不加入 dynamic query；
7. 不加入 P2 auxiliary detection head；
8. 不加入 P2 auxiliary loss；
9. 不加入 density / CGFE / NWD / 切片 / 1280 分辨率。
```

### 2.2 本轮只改融合策略

当前无条件融合：

```text
F3* = F3 + p2_alpha × gate × detail
```

修改为条件式融合：

```text
F3_out = F3 + alpha_max × scene_gate × small_gate × local_gate × detail
```

其中：

| 名称 | 作用 | 尺寸 |
|---|---|---|
| `detail` | P2 细节增强特征 | `[B, C, H3, W3]` |
| `local_gate` | 当前已有 p2_gate，可理解为局部细节门控 | `[B, 1, H3, W3]` |
| `small_gate` | 新增空间级小目标区域门控 | `[B, 1, H3, W3]` |
| `scene_gate` | 新增图像级小目标密度门控 | `[B, 1, 1, 1]` |
| `alpha_max` | 最大增强强度，不再是全局固定强度 | 标量 |

最终实际增强强度为：

```text
effective_alpha = alpha_max × scene_gate × small_gate × local_gate
```

小目标区域应尽量高，大目标和背景区域应尽量低。

---

## 3. 代码定位方法

先定位现有 P2Aux 代码：

```bash
grep -R "p2_proj" -n src configs tools .
grep -R "p2_detail" -n src configs tools .
grep -R "p2_gate" -n src configs tools .
grep -R "p2_alpha" -n src configs tools .
```

需要在定义 `p2_proj / p2_detail / p2_gate / p2_alpha` 的模块中继续扩展。

不要新建一套和现有 P2Aux 并行但不被调用的模块。必须确保 forward 实际走到新逻辑。

---

## 4. 模块实现方案

### 4.1 保留现有 p2_proj 和 p2_detail

当前：

```text
P2 → p2_proj → resize to F3 → p2_detail → detail
```

继续保留。

伪代码：

```python
p2_aux = self.p2_proj(p2)
p2_aux = F.interpolate(
    p2_aux,
    size=f3.shape[-2:],
    mode='bilinear',
    align_corners=False,
)
detail = self.p2_detail(p2_aux)
```

### 4.2 将现有 p2_gate 作为 local_gate

为了尽量复用已有 COCO-P2Aux 权重，第一版不要改变 `p2_gate` 的输入通道数。

即：

```python
local_gate = self.p2_gate(p2_aux)  # [B,1,H3,W3]
```

不要第一版就改成 `cat(F3, detail)` 输入，否则现有 p2_gate 权重可能无法加载。

后续如果要做更强版本，可以另设：

```yaml
local_gate_input_type: p2_aux | f3_detail
```

第一版使用：

```yaml
local_gate_input_type: p2_aux
```

---

## 5. 新增 SmallGate

### 5.1 作用

`SmallGate` 是本轮最关键模块，用来判断 F3 空间位置是否更像小目标区域。

目标：

```text
small box 区域：small_gate 高；
large box 区域：small_gate 低；
background：small_gate 低。
```

### 5.2 输入

推荐输入：

```text
concat(F3, detail)
```

伪代码：

```python
small_gate_input = torch.cat([f3, detail], dim=1)
small_gate = self.small_gate(small_gate_input)  # [B,1,H3,W3]
```

### 5.3 模块结构

如果工程中已有 `ConvNormLayer / ConvNormAct / ConvNorm` 等封装，优先使用工程已有封装，保持风格一致。

参考结构：

```python
self.small_gate = nn.Sequential(
    ConvNormAct(hidden_dim * 2, hidden_dim, kernel_size=3, stride=1, padding=1),
    nn.Conv2d(hidden_dim, 1, kernel_size=1),
    nn.Sigmoid(),
)
```

如果没有 `ConvNormAct`，可以使用工程中现有的 Conv+BN+SiLU 写法。

### 5.4 初始化

为了避免训练初期强扰动 F3，`small_gate` 最后一层 Conv 的 bias 建议初始化为负值：

```python
nn.init.constant_(self.small_gate_last_conv.bias, -2.0)
```

这样初始：

```text
sigmoid(-2.0) ≈ 0.12
```

模型初始接近 baseline，更安全。

---

## 6. 新增 SceneGate

### 6.1 作用

`SceneGate` 是图像级门控，判断整张图是否小目标密集。

如果图像小目标密集，整体增强强一些；如果图像大目标为主，整体增强弱一些。

### 6.2 输入

使用 `F3, F4, F5` 的全局池化特征：

```python
scene_feat = torch.cat([
    F.adaptive_avg_pool2d(f3, 1).flatten(1),
    F.adaptive_avg_pool2d(f4, 1).flatten(1),
    F.adaptive_avg_pool2d(f5, 1).flatten(1),
], dim=1)
```

### 6.3 模块结构

```python
self.scene_gate = nn.Sequential(
    nn.Linear(hidden_dim * 3, hidden_dim // 4),
    nn.SiLU(),
    nn.Linear(hidden_dim // 4, 1),
    nn.Sigmoid(),
)
```

forward：

```python
scene_gate = self.scene_gate(scene_feat).view(B, 1, 1, 1)
```

### 6.4 初始化

建议最后一层 Linear 的 bias 初始化为 -1.0：

```python
nn.init.constant_(self.scene_gate_last_linear.bias, -1.0)
```

初始：

```text
sigmoid(-1.0) ≈ 0.27
```

---

## 7. 融合公式修改

原始代码大概率类似：

```python
f3_out = f3 + self.p2_alpha * gate * detail
```

改为：

```python
if self.p2_aux_mode == 'add':
    delta = self.p2_alpha * local_gate * detail
    f3_out = f3 + delta

elif self.p2_aux_mode == 'scale_conditioned':
    scene_term = scene_gate if self.use_scene_gate else 1.0
    small_term = small_gate if self.use_small_gate else 1.0
    delta = self.alpha_max * scene_term * small_term * local_gate * detail
    f3_out = f3 + delta
```

第一版配置中：

```yaml
p2_aux_mode: scale_conditioned
alpha_max: 0.5
use_scene_gate: false
use_small_gate: true
```

这样第一版融合为：

```text
F3_out = F3 + alpha_max × small_gate × local_gate × detail
```

---

## 8. 推荐先实现的最小版本 C2

第一版不要一次加入所有 gate loss。

建议先实现：

```text
C2 = SmallGate-P2Aux
```

配置：

```yaml
enable_p2_aux: true
p2_aux_mode: scale_conditioned
alpha_max: 0.5
use_local_gate: true
use_small_gate: true
use_scene_gate: false
p2_detach: false
p2_zero_init: true
small_gate_bias_init: -2.0
scene_gate_bias_init: -1.0
lambda_small_gate: 0.0
lambda_large_suppress: 0.0
decoder_feature_levels: 3
decoder_strides: [8, 16, 32]
num_queries: 300
```

融合为：

```text
F3_out = F3 + alpha_max × small_gate × local_gate × detail
```

目的：

```text
先验证仅靠检测 loss 训练出来的 small_gate，是否能缓解 V1 中 APl 下降的问题。
```

---

## 9. 第二版 C3：SmallGate + LargeSuppress

如果 C2 小目标有收益但 APl 仍下降，再加入弱监督和大目标抑制。

配置：

```yaml
enable_p2_aux: true
p2_aux_mode: scale_conditioned
alpha_max: 0.5
use_local_gate: true
use_small_gate: true
use_scene_gate: false
lambda_small_gate: 0.005
lambda_large_suppress: 0.002
small_gate_loss_detach_input: true
```

目的：

```text
让 small_gate 更明确地区分小目标和大目标区域；
小目标区域增强，large box 内部抑制增强。
```

---

## 10. 第三版 C4：SceneGate + SmallGate + LargeSuppress

配置：

```yaml
enable_p2_aux: true
p2_aux_mode: scale_conditioned
alpha_max: 0.5
use_local_gate: true
use_small_gate: true
use_scene_gate: true
lambda_small_gate: 0.005
lambda_large_suppress: 0.002
small_gate_loss_detach_input: true
```

融合：

```text
F3_out = F3 + alpha_max × scene_gate × small_gate × local_gate × detail
```

目的：

```text
让小目标密集图像整体增强更强；
让大目标为主图像整体增强更弱。
```

---

## 11. 可选 C5：p2_detach=True 诊断

如果 C2/C3/C4 仍然出现 APl 明显下降，补做：

```yaml
p2_detach: true
```

目的：

```text
判断是否是 P2Aux 的反向梯度影响 backbone/F3 表达，导致大目标下降。
```

---

## 12. SmallGate 弱监督实现说明

### 12.1 注意事项

这部分是可选功能。Codex 可以先完成 C2，再实现 C3/C4 所需 loss。

不要把它做成 density map 主任务。loss 权重必须很小。

```yaml
lambda_small_gate: 0.005
lambda_large_suppress: 0.002
```

不要使用 0.1 或 0.2 这类较大权重。

### 12.2 GT box 格式检查

在生成 target 前必须确认当前工程中 `targets[i]['boxes']` 的格式。

常见情况：

```text
normalized cxcywh: 值域 0~1
absolute xyxy: 像素坐标
absolute cxcywh: 像素坐标
```

请在 debug 中打印一次：

```python
print(targets[0]['boxes'].min(), targets[0]['boxes'].max(), targets[0]['boxes'][:3])
```

如果值域在 0~1 且格式为 cxcywh，应按 normalized cxcywh 转 F3 尺度。

### 12.3 small target 生成逻辑

目标尺寸按输入图像尺度或 normalized area 判断。

建议第一版使用 COCO 尺度标准映射到输入尺度：

```text
small: area < 32²
medium: 32² <= area < 96²
large: area >= 96²
```

如果 box 是 normalized，先转成输入尺度像素面积，再判断。

对于 small object，在 F3 heatmap 上把中心位置设为 1，或画一个小半径高斯。

简单第一版：

```python
small_target[b, 0, cy_f3, cx_f3] = 1.0
```

更平滑版本：

```text
以中心为圆心，半径 1~2 个 F3 cell，设置为 1 或高斯值。
```

### 12.4 large suppression mask

对 large object，将其 box 区域映射到 F3 尺度，生成 `large_mask`。

```python
loss_large_suppress = (small_gate * large_mask).sum() / (large_mask.sum() + 1e-6)
```

### 12.5 loss 形式

```python
loss_small_gate = F.binary_cross_entropy(
    small_gate.clamp(1e-4, 1 - 1e-4),
    small_target,
    reduction='mean'
)

loss_gate_total = lambda_small_gate * loss_small_gate \
                + lambda_large_suppress * loss_large_suppress
```

将其加入 loss dict：

```python
loss_dict['loss_small_gate'] = lambda_small_gate * loss_small_gate
loss_dict['loss_large_suppress'] = lambda_large_suppress * loss_large_suppress
```

---

## 13. 结构 debug 必须保留

训练开始时打印一次：

```text
[P2Aux Debug] enable_p2_aux: True
[P2Aux Debug] p2_aux_mode: scale_conditioned
[P2Aux Debug] alpha_max: 0.5
[P2Aux Debug] use_small_gate: True/False
[P2Aux Debug] use_scene_gate: True/False
[P2Aux Debug] p2_detach: True/False
[P2Aux Debug] decoder feature levels: 3
[P2Aux Debug] decoder feature shapes: [F3_out, F4, F5]
[P2Aux Debug] decoder strides: [8,16,32]
```

如果 feature levels 是 4，或者出现 P2 进入 decoder，必须停止训练并修复。

---

## 14. 分支统计脚本必须扩展

当前已有脚本：

```bash
/home/wang.kui/proj/RTDETR/RTDETR_P2Aux/tools/analyze_p2aux_branch.py
```

请扩展统计：

```text
local_gate_mean/std/min/max
small_gate_mean/std/min/max
scene_gate_mean/std/min/max
F3_RMS
Detail_RMS
Delta_RMS
Delta_RMS / F3_RMS
```

按区域统计：

```text
small_gate_small_box_mean
small_gate_medium_box_mean
small_gate_large_box_mean
small_gate_background_mean

delta_f3_small_box_ratio
delta_f3_medium_box_ratio
delta_f3_large_box_ratio
delta_f3_background_ratio
```

理想趋势：

```text
small_gate_small_box_mean > small_gate_large_box_mean
delta_f3_small_box_ratio > delta_f3_large_box_ratio
```

如果 small 和 large 的 gate 没有明显区别，说明条件门控没有学到尺度选择性。

---

## 15. 配置文件建议命名

在现有配置目录下新增：

```text
configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_c2_p2aux_smallgate_a05_officialcoco_gpu0_bs4.yml
configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_c3_p2aux_smallgate_largesup_a05_officialcoco_gpu0_bs4.yml
configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_c4_p2aux_scene_smallgate_largesup_a05_officialcoco_gpu0_bs4.yml
configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_c5_p2aux_scene_smallgate_largesup_detach_a05_officialcoco_gpu0_bs4.yml
```

如果要加载 COCO-P2Aux epoch22 best，可另建：

```text
..._c2_p2aux_smallgate_a05_cocop2aux_ep22_gpu0_bs4.yml
```

---

## 16. 训练设置

保持与当前实验一致：

```yaml
input_size: 1024
batch_size: 4
seed: 42
num_queries: 300
epochs: 72
decoder_feature_levels: 3
decoder_strides: [8, 16, 32]
```

不要混入：

```text
1280 输入
切片训练 / 切片推理
NWD / DFL
density / CGFE
dynamic query
P2-main
```

---

## 17. 训练命令模板

### C2：SmallGate-P2Aux

```bash
cd /home/wang.kui/proj/RTDETR/RTDETR_P2Aux

CUDA_VISIBLE_DEVICES=0 torchrun \
  --master_port=7782 \
  --nproc_per_node=1 \
  tools/train.py \
  -c configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_c2_p2aux_smallgate_a05_officialcoco_gpu0_bs4.yml \
  -t /home/wang.kui/proj/RTDETR/RT-DETRv2/rtdetrv2_pytorch/weights/rtdetrv2_r50vd_6x_coco_ema.pth \
  --seed 42 \
  --use-amp
```

### C3：SmallGate + LargeSuppress

```bash
CUDA_VISIBLE_DEVICES=0 torchrun \
  --master_port=7783 \
  --nproc_per_node=1 \
  tools/train.py \
  -c configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_c3_p2aux_smallgate_largesup_a05_officialcoco_gpu0_bs4.yml \
  -t /home/wang.kui/proj/RTDETR/RT-DETRv2/rtdetrv2_pytorch/weights/rtdetrv2_r50vd_6x_coco_ema.pth \
  --seed 42 \
  --use-amp
```

### C4：SceneGate + SmallGate + LargeSuppress

```bash
CUDA_VISIBLE_DEVICES=0 torchrun \
  --master_port=7784 \
  --nproc_per_node=1 \
  tools/train.py \
  -c configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_c4_p2aux_scene_smallgate_largesup_a05_officialcoco_gpu0_bs4.yml \
  -t /home/wang.kui/proj/RTDETR/RT-DETRv2/rtdetrv2_pytorch/weights/rtdetrv2_r50vd_6x_coco_ema.pth \
  --seed 42 \
  --use-amp
```

如果本地权重路径不同，Codex 必须先用 `ls` 确认权重存在。

---

## 18. 对比表模板

完成后按下面格式汇总：

| Exp | Init | Mode | alpha | SmallGate | SceneGate | Gate loss | LargeSup | Detach | AP | AP50 | AP75 | APs | APm | APl | AR100 | ARs | ARm | ARl |
|---|---|---|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | official COCO | none | - | - | - | - | - | - | 0.35292 | 0.56587 | 0.36200 | 0.25904 | 0.47487 | 0.68049 | 0.51437 | 0.42907 | 0.63756 | 0.81199 |
| V1 | COCO-P2Aux ep22 | add | 0.1 | no | no | 0 | 0 | False | 0.35297 |  |  |  |  |  |  |  |  |  |
| C1 | official COCO | add | 0.5 | no | no | 0 | 0 | False |  |  |  |  |  |  |  |  |  |  |
| C2 | official COCO | smallgate | 0.5 | yes | no | 0 | 0 | False |  |  |  |  |  |  |  |  |  |  |
| C3 | official COCO | smallgate+largesup | 0.5 | yes | no | 0.005 | 0.002 | False |  |  |  |  |  |  |  |  |  |  |
| C4 | official COCO | scene+smallgate | 0.5 | yes | yes | 0.005 | 0.002 | False |  |  |  |  |  |  |  |  |  |  |

---

## 19. 成功标准

条件式 P2Aux 有效，需要满足：

```text
APs >= baseline + 0.003
ARs >= baseline + 0.003
AP75 不下降，最好提升
APl 下降不超过 0.010
整体 AP 持平或提升
```

尤其关注：

```text
是否解决 V1 中 APl 明显下降的问题。
```

如果 C2/C3/C4 出现：

```text
APs / ARs / AP75 提升；
APl 恢复到 baseline 附近；
Delta/F3 在 small box 高于 large box；
```

说明条件式 P2Aux 方向成立。

---

## 20. 失败情况解释

### 情况 A：SmallGate 学到了尺度差异，但 APs 不升

说明：

```text
P2Aux 是否增强 F3 不是主要瓶颈；
问题可能仍在小目标有效像素、定位回归、后处理或训练尺度。
```

### 情况 B：APs 升但 APl 仍降

说明：

```text
P2 细节仍然带来尺度偏置；
需要更强的 large_suppress、detach 或 query-level scale gate。
```

### 情况 C：AP 全面下降

说明：

```text
条件 gate 实现可能扰动过大；
检查 small_gate 初始化、alpha_max、loss 权重和权重加载 missing keys。
```

### 情况 D：decoder feature levels 变成 4

说明：

```text
实现错误，P2 被送入 decoder；
该实验作废，必须修复后重跑。
```

---

## 21. Codex 执行清单

Codex 按顺序执行：

```text
1. 进入 /home/wang.kui/proj/RTDETR/RTDETR_P2Aux；
2. 新建分支或备份工程；
3. grep 定位 p2_proj / p2_detail / p2_gate / p2_alpha；
4. 保留现有 p2_proj、p2_detail、p2_gate；
5. 新增 SmallGate；
6. 新增 SceneGate；
7. 增加 p2_aux_mode=scale_conditioned；
8. 修改融合公式为 alpha_max × scene_gate × small_gate × local_gate × detail；
9. 保证 decoder 输入仍为 [F3_out,F4,F5]；
10. 增加结构 debug print；
11. 增加配置文件 C2/C3/C4；
12. C2 第一版不要启用 gate loss；
13. C3/C4 再实现 lambda_small_gate / lambda_large_suppress；
14. 扩展 analyze_p2aux_branch.py；
15. 训练后输出完整对比表和 gate/Delta 区域统计。
```

---

## 22. 一句话总结

本轮改进不是把 P2 重新加入 decoder，而是在现有 P2Aux 基础上把：

```text
F3* = F3 + p2_alpha × gate × detail
```

升级为：

```text
F3_out = F3 + alpha_max × scene_gate × small_gate × local_gate × detail
```

使 P2 细节只在小目标密集图像和小目标相关区域强增强，在大目标区域和背景区域弱增强或不增强，从而缓解 V1 中小目标收益很弱但 APl 明显下降的问题。

---

## 23. 当前已完成实验与输出位置（2026-06-19）

当前两组条件式 P2Aux C2 实验已经完成。二者使用独立的 `screen` 会话、日志文件、分布式端口和输出目录，没有互相覆盖 checkpoint，也没有破坏自动化脚本流程。

自动化脚本：

```text
/home/wang.kui/proj/RTDETR/RTDETR_P2Aux/tools/condition_p2aux/run_condition_p2aux_pipeline.sh
```


### 23.0 配置文件目录与名称

配置文件所在目录：

```text
/home/wang.kui/proj/RTDETR/RTDETR_P2Aux/configs/rtdetrv2/visdrone/condition_p2aux
```

当前已创建的配置文件：

```text
C2 official COCO:
  rtdetrv2_r50vd_visdrone_1024_c2_condition_p2aux_smallgate_a05_officialcoco_gpu0_bs4.yml

C2 COCO-P2Aux ep22:
  rtdetrv2_r50vd_visdrone_1024_c2_condition_p2aux_smallgate_a05_cocop2aux_ep22_gpu0_bs4.yml

C4 official COCO:
  rtdetrv2_r50vd_visdrone_1024_c4_condition_p2aux_scene_smallgate_a05_officialcoco_gpu0_bs4.yml
```

当前已启动实验实际使用的配置文件：

```text
GPU0 / C2 official COCO:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c2_condition_p2aux_smallgate_a05_officialcoco_gpu0_bs4.yml

GPU2 / C2 COCO-P2Aux ep22:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c2_condition_p2aux_smallgate_a05_cocop2aux_ep22_gpu0_bs4.yml
```

说明：

```text
配置文件名中的 gpu0 是命名遗留后缀，不决定实际使用哪张显卡。
实际 GPU 由启动脚本参数控制，例如 train-c2-cocop2aux 2 会设置 CUDA_VISIBLE_DEVICES=2。
```

### 23.1 C2 official COCO：GPU0，已完成

用途：

```text
验证 ConditionP2Aux C2 结构直接加载官方 RT-DETRv2-R50VD COCO 权重时的 VisDrone 表现。
```

启动命令：

```bash
cd /home/wang.kui/proj/RTDETR/RTDETR_P2Aux
bash tools/condition_p2aux/run_condition_p2aux_pipeline.sh train-c2-official 0
```

运行位置：

```text
GPU: 0
screen: condition_p2aux_c2_official_gpu0_bs4
master_port: 7791
```

配置与权重：

```text
config:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c2_condition_p2aux_smallgate_a05_officialcoco_gpu0_bs4.yml

tuning weight:
  /home/wang.kui/proj/RTDETR/RT-DETR_copy copy/rtdetrv2_r50vd_6x_coco_ema.pth
```

输出位置：

```text
terminal log:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/log_condition_p2aux_c2_official_gpu0_bs4.txt

training output dir:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/output/visdrone_condition_p2aux/C2_smallgate_a05_officialcoco_gpu0_bs4

training json log:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/output/visdrone_condition_p2aux/C2_smallgate_a05_officialcoco_gpu0_bs4/log.txt

checkpoints:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/output/visdrone_condition_p2aux/C2_smallgate_a05_officialcoco_gpu0_bs4/best.pth
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/output/visdrone_condition_p2aux/C2_smallgate_a05_officialcoco_gpu0_bs4/checkpoint*.pth

post-training branch stats:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/output/visdrone_condition_p2aux/C2_smallgate_a05_officialcoco_gpu0_bs4/condition_p2aux_stats_full.json
```

查看状态：

```bash
screen -r condition_p2aux_c2_official_gpu0_bs4
tail -f /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/log_condition_p2aux_c2_official_gpu0_bs4.txt
```

### 23.2 C2 COCO-P2Aux ep22：GPU2，已完成

用途：

```text
验证 ConditionP2Aux C2 结构加载 COCO-P2Aux epoch22 best 权重时的 VisDrone 表现。
该组用于对比 23.1，判断条件式 P2Aux 是否需要 COCO-P2Aux stage 预训练。
```

启动前检查命令：

```bash
cd /home/wang.kui/proj/RTDETR/RTDETR_P2Aux
bash tools/condition_p2aux/run_condition_p2aux_pipeline.sh check-c2-cocop2aux 2
```

检查结果：

```text
ConditionP2Aux forward check passed.
matched_keys: 753
missed_keys: 8
condition_p2aux_missed: only encoder.small_gate.*
decoder feature levels: 3
decoder feature shapes: [(1,256,128,128), (1,256,64,64), (1,256,32,32)]
decoder strides: [8,16,32]
```

启动命令：

```bash
cd /home/wang.kui/proj/RTDETR/RTDETR_P2Aux
bash tools/condition_p2aux/run_condition_p2aux_pipeline.sh train-c2-cocop2aux 2
```

运行位置：

```text
GPU: 2
screen: condition_p2aux_c2_cocop2aux_gpu2_bs4
master_port: 7792
```

配置与权重：

```text
config:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c2_condition_p2aux_smallgate_a05_cocop2aux_ep22_gpu0_bs4.yml

tuning weight:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/output/rtdetrv2_r50vd_6x_coco_p2aux/best.pth
```

输出位置：

```text
terminal log:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/log_condition_p2aux_c2_cocop2aux_gpu2_bs4.txt

training output dir:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/output/visdrone_condition_p2aux/C2_smallgate_a05_cocop2aux_ep22_gpu0_bs4

training json log:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/output/visdrone_condition_p2aux/C2_smallgate_a05_cocop2aux_ep22_gpu0_bs4/log.txt

checkpoints:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/output/visdrone_condition_p2aux/C2_smallgate_a05_cocop2aux_ep22_gpu0_bs4/best.pth
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/output/visdrone_condition_p2aux/C2_smallgate_a05_cocop2aux_ep22_gpu0_bs4/checkpoint*.pth

post-training branch stats:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/output/visdrone_condition_p2aux/C2_smallgate_a05_cocop2aux_ep22_gpu0_bs4/condition_p2aux_stats_full.json
```

查看状态：

```bash
screen -r condition_p2aux_c2_cocop2aux_gpu2_bs4
tail -f /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/log_condition_p2aux_c2_cocop2aux_gpu2_bs4.txt
```

注意：

```text
C2 COCO-P2Aux 配置文件和 output_dir 名称中保留了 gpu0 字样，这是配置文件命名遗留后缀，不表示实际使用 GPU0。
实际训练 GPU 由启动命令中的参数 2 控制，即 CUDA_VISIBLE_DEVICES=2。
该输出目录与 C2 official COCO 的输出目录不同，因此不会覆盖当前 GPU0 实验。
```

### 23.3 自动化流程不被破坏的原因

```text
1. C2 official 使用 screen: condition_p2aux_c2_official_gpu0_bs4；
2. C2 COCO-P2Aux 使用 screen: condition_p2aux_c2_cocop2aux_gpu2_bs4；
3. C2 official 使用 master_port=7791；
4. C2 COCO-P2Aux 使用 master_port=7792；
5. 两组实验使用不同 terminal log 文件；
6. 两组实验使用不同 output_dir；
7. 两组实验 checkpoint 分别写入各自目录；
8. 没有复用同一个训练输出目录，也没有重启/覆盖 GPU0 正在运行的实验。
```

后续统计命令：

```bash
cd /home/wang.kui/proj/RTDETR/RTDETR_P2Aux

# C2 official COCO 完成后
bash tools/condition_p2aux/run_condition_p2aux_pipeline.sh stats-c2-official 0

# C2 COCO-P2Aux 完成后
bash tools/condition_p2aux/run_condition_p2aux_pipeline.sh stats-c2-cocop2aux 2
```

---

## 24. 已完成 C2 条件式 P2Aux 实验结果与分析（2026-06-19）

本节记录两组已经完成的 C2 条件式 P2Aux 实验：

```text
C2 official COCO:
  ConditionP2Aux C2 + official RT-DETRv2-R50VD COCO 权重

C2 COCO-P2Aux ep22:
  ConditionP2Aux C2 + COCO-P2Aux epoch22 best 权重
```

两组实验共同设置：

```text
input size: 1024 x 1024
seed: 42
train batch size: 4
val batch size: 8
epochs: 72
num_queries: 300
decoder feature levels: 3, [8, 16, 32]
encoder: ConditionP2AuxHybridEncoder
p2_aux_mode: scale_conditioned
alpha_max: 0.5
use_local_gate: True
use_small_gate: True
use_scene_gate: False
p2_detach: False
```

### 24.1 完整指标表

| Exp | Init | Best epoch | AP | AP50 | AP75 | APs | APm | APl | AR100 | ARs | ARm | ARl |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V0 official baseline | official COCO | 70 | 0.3529 | 0.5659 | 0.3620 | 0.2590 | 0.4749 | 0.6805 | 0.5144 | 0.4291 | 0.6376 | 0.8120 |
| V1 P2Aux-add-a01 | COCO-P2Aux ep22 | 71 | 0.3530 | 0.5653 | 0.3650 | 0.2597 | 0.4750 | 0.6493 | 0.5158 | 0.4314 | 0.6400 | 0.8024 |
| C2 official COCO | official COCO | 71 | 0.3560 | 0.5708 | 0.3665 | 0.2638 | 0.4786 | 0.6728 | 0.5177 | 0.4313 | 0.6443 | 0.7980 |
| C2 COCO-P2Aux ep22 | COCO-P2Aux ep22 | 70 | 0.3556 | 0.5688 | 0.3665 | 0.2609 | 0.4770 | 0.6695 | 0.5178 | 0.4346 | 0.6404 | 0.8002 |

### 24.2 C2 official COCO 结果

输出位置：

```text
config:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c2_condition_p2aux_smallgate_a05_officialcoco_gpu0_bs4.yml

terminal log:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/log_condition_p2aux_c2_official_gpu0_bs4.txt

output dir:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/output/visdrone_condition_p2aux/C2_smallgate_a05_officialcoco_gpu0_bs4
```

训练结果：

```text
状态: 已完成
best epoch: 71
training time: 14:47:22
best AP: 0.356021323
```

相对 V0 official baseline：

| 指标 | C2 official - V0 |
|---|---:|
| AP | +0.0031 |
| AP50 | +0.0049 |
| AP75 | +0.0045 |
| APs | +0.0047 |
| APm | +0.0037 |
| APl | -0.0077 |
| AR100 | +0.0033 |
| ARs | +0.0023 |
| ARm | +0.0067 |
| ARl | -0.0140 |

相对 V1 P2Aux-add-a01：

| 指标 | C2 official - V1 |
|---|---:|
| AP | +0.0031 |
| AP50 | +0.0055 |
| AP75 | +0.0015 |
| APs | +0.0041 |
| APm | +0.0036 |
| APl | +0.0235 |
| AR100 | +0.0019 |
| ARs | -0.0001 |
| ARm | +0.0043 |
| ARl | -0.0044 |

结论：

```text
C2 official COCO 是目前条件式 P2Aux 中更干净、也更强的一组结果。
它相比 official baseline 同时提升 AP、AP50、AP75、APs、APm 和 AR100。
APs +0.0047，说明条件式 P2Aux 对小目标确实有可测收益。
APl -0.0077，仍有轻微大目标 AP 回落，但比 V1 的 APl 大幅下降明显缓和。
ARl -0.0140，说明大目标召回仍需注意，后续如果继续改结构，应重点看 large-object suppression 或 scene gate 是否能缓解。
```

### 24.3 C2 COCO-P2Aux ep22 结果

输出位置：

```text
config:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c2_condition_p2aux_smallgate_a05_cocop2aux_ep22_gpu0_bs4.yml

terminal log:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/log_condition_p2aux_c2_cocop2aux_gpu2_bs4.txt

output dir:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/output/visdrone_condition_p2aux/C2_smallgate_a05_cocop2aux_ep22_gpu0_bs4
```

训练结果：

```text
状态: 已完成
best epoch: 70
training time: 14:48:32
best AP: 0.355623057
```

相对 V0 official baseline：

| 指标 | C2 COCO-P2Aux - V0 |
|---|---:|
| AP | +0.0027 |
| AP50 | +0.0029 |
| AP75 | +0.0045 |
| APs | +0.0019 |
| APm | +0.0021 |
| APl | -0.0109 |
| AR100 | +0.0034 |
| ARs | +0.0056 |
| ARm | +0.0028 |
| ARl | -0.0118 |

相对 C2 official COCO：

| 指标 | C2 COCO-P2Aux - C2 official |
|---|---:|
| AP | -0.0004 |
| AP50 | -0.0020 |
| AP75 | +0.0000 |
| APs | -0.0029 |
| APm | -0.0015 |
| APl | -0.0033 |
| AR100 | +0.0001 |
| ARs | +0.0033 |
| ARm | -0.0039 |
| ARl | +0.0023 |

结论：

```text
C2 COCO-P2Aux ep22 并没有超过 C2 official COCO 的整体 AP。
它的主要优势是 ARs 更高：相比 V0 提升 +0.0056，相比 C2 official 提升 +0.0033。
但它的 APs、APm、APl 都低于 C2 official，说明 COCO-P2Aux stage 对条件式 C2 的 precision/AP 收益不明显。
当前不能认为“先做 COCO-P2Aux stage 再迁移 VisDrone”对 C2 条件式结构更优。
更合理的判断是：COCO-P2Aux 初始化可能提升小目标召回倾向，但会牺牲一部分 APs/APl 平衡。
```

### 24.4 两组 C2 实验的核心判断

```text
1. C2 条件式 P2Aux 比原始 V1 P2Aux-add 更合理。
   V1 的 APl 是 0.6493，而 C2 official 恢复到 0.6728，C2 COCO-P2Aux 恢复到 0.6695。
   这说明 SmallGate 条件式融合确实缓解了简单 add 结构的大目标损伤。

2. C2 official COCO 是当前更推荐的初始化方案。
   它的 AP、AP50、APs、APm、APl 都优于 C2 COCO-P2Aux。
   后续论文/记录中应把 C2 official COCO 作为条件式 P2Aux 的主结果。

3. C2 COCO-P2Aux ep22 的价值是诊断，不是当前最佳模型。
   它证明 COCO-P2Aux stage 不是 C2 条件式结构取得收益的必要条件。
   其 ARs 更高，说明这一路线可以作为“提高小目标召回”的备选，但不是当前最稳的 AP 方案。

4. 与 official baseline 相比，C2 official COCO 基本达到成功标准。
   AP +0.0031，APs +0.0047，AP75 +0.0045，APl 下降 -0.0077，APl 下降小于 0.010。
   但 ARs 只提升 +0.0023，略低于预设 +0.003 标准；ARl 下降 -0.0140，后续仍需关注。
```

### 24.5 后续建议

```text
1. 优先保留 C2 official COCO 的 best.pth 作为当前条件式 P2Aux 最佳候选。
2. 两组 C2 输出目录当前仍保留大量 checkpoint，建议只保留 best.pth 和 best epoch 对应 checkpoint。
3. C4 official COCO 已完成，结果显示 SceneGate 能改善小目标与大目标平衡，但总 AP 没有超过 C2 official COCO。
4. 后续如果继续诊断，建议对 C2 official、C4 official 跑 condition_p2aux_stats_full.json，比较 small_gate / scene_gate / local_gate / delta/F3 在 small、medium、large、background 区域的差异。
```

## 25. 已完成 C4 条件式 P2Aux 实验结果与分析（2026-06-20）

本节记录 C4 版本的两组 VisDrone 微调实验：

```text
C4 official COCO:
  SceneGate + SmallGate + LocalGate
  初始化权重: 官方 RT-DETRv2 COCO 权重
  seed: 42
  GPU: 2

C4 COCO-P2Aux ep22:
  SceneGate + SmallGate + LocalGate
  初始化权重: COCO-P2Aux stage best/ep22 权重
  seed: 42
  GPU: 3
```

C4 与 C2 的主要差异：

```text
C2:
  F3* = F3 + alpha_max * SmallGate(F3, P2_detail) * LocalGate(P2_detail) * P2_detail

C4:
  F3* = F3 + alpha_max * SceneGate(F3,F4,F5) * SmallGate(F3,P2_detail) * LocalGate(P2_detail) * P2_detail
```

C4 仍然保持 decoder 只使用 3 个特征层：

```text
decoder input levels: [F3*, F4, F5]
decoder strides: [8, 16, 32]
num_queries: 300
```

### 25.1 C4 official COCO：GPU2，已完成

输出位置：

```text
config:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c4_condition_p2aux_scene_smallgate_a05_officialcoco_gpu0_bs4.yml

terminal log:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/log_condition_p2aux_c4_official_gpu2_bs4.txt

output dir:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/output/visdrone_condition_p2aux/C4_scene_smallgate_a05_officialcoco_gpu0_bs4
```

训练结果：

```text
状态: 已完成
epoch 数: 72
best AP epoch: 67
best AP: 0.354919307
training time: 15:01:45
```

best AP epoch 67 指标：

| 指标 | 数值 |
|---|---:|
| AP | 0.3549 |
| AP50 | 0.5689 |
| AP75 | 0.3647 |
| APs | 0.2632 |
| APm | 0.4748 |
| APl | 0.6817 |
| AR100 | 0.5156 |
| ARs | 0.4334 |
| ARm | 0.6381 |
| ARl | 0.8104 |

小目标 APs 最好轮次：

| 指标 | 数值 |
|---|---:|
| best APs epoch | 71 |
| APs | 0.2639 |
| AP | 0.3546 |
| APl | 0.6914 |

相对 V0 official baseline：

| 指标 | C4 official - V0 |
|---|---:|
| AP | +0.0020 |
| AP50 | +0.0030 |
| AP75 | +0.0027 |
| APs | +0.0042 |
| APm | -0.0001 |
| APl | +0.0012 |
| AR100 | +0.0013 |
| ARs | +0.0043 |
| ARm | +0.0005 |
| ARl | -0.0016 |

相对 C2 official COCO：

| 指标 | C4 official - C2 official |
|---|---:|
| AP | -0.0011 |
| AP50 | -0.0019 |
| AP75 | -0.0018 |
| APs | -0.0006 |
| APm | -0.0038 |
| APl | +0.0089 |
| AR100 | -0.0020 |
| ARs | +0.0020 |
| ARm | -0.0063 |
| ARl | +0.0124 |

结论：

```text
C4 official COCO 的总 AP 没有超过 C2 official COCO。
但 C4 official COCO 明显改善了大目标表现：APl 和 ARl 都比 C2 official 更高。
同时 C4 的 best APs epoch 71 达到 APs=0.2639，略高于 C2 official 的 0.2638。
这说明 SceneGate 的价值不是单纯拉高总 AP，而是让 P2 辅助分支更均衡，减少对大目标的负面影响。
如果论文/实验记录只按总 AP 选模型，C2 official 仍是当前主结果。
如果强调小目标与大目标兼顾，C4 official 是更稳的结构证据。
```

### 25.2 C4 COCO-P2Aux ep22：GPU3，已完成

输出位置：

```text
config:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c4_condition_p2aux_scene_smallgate_a05_cocop2aux_ep22_gpu0_bs4.yml

terminal log:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/log_condition_p2aux_c4_cocop2aux_gpu3_bs4.txt

output dir:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/output/visdrone_condition_p2aux/C4_scene_smallgate_a05_cocop2aux_ep22_gpu0_bs4
```

训练结果：

```text
状态: 已完成
epoch 数: 72
best AP epoch: 71
best AP: 0.352409323
training time: 15:03:25
```

best AP epoch 71 指标：

| 指标 | 数值 |
|---|---:|
| AP | 0.3524 |
| AP50 | 0.5635 |
| AP75 | 0.3611 |
| APs | 0.2576 |
| APm | 0.4751 |
| APl | 0.6694 |
| AR100 | 0.5156 |
| ARs | 0.4307 |
| ARm | 0.6403 |
| ARl | 0.7947 |

相对 V0 official baseline：

| 指标 | C4 COCO-P2Aux - V0 |
|---|---:|
| AP | -0.0005 |
| AP50 | -0.0023 |
| AP75 | -0.0009 |
| APs | -0.0015 |
| APm | +0.0002 |
| APl | -0.0111 |
| AR100 | +0.0012 |
| ARs | +0.0016 |
| ARm | +0.0028 |
| ARl | -0.0173 |

相对 C4 official COCO：

| 指标 | C4 COCO-P2Aux - C4 official |
|---|---:|
| AP | -0.0025 |
| AP50 | -0.0053 |
| AP75 | -0.0036 |
| APs | -0.0056 |
| APm | +0.0003 |
| APl | -0.0124 |
| AR100 | -0.0001 |
| ARs | -0.0027 |
| ARm | +0.0023 |
| ARl | -0.0157 |

结论：

```text
C4 COCO-P2Aux ep22 不推荐作为主线结果。
它没有超过 V0 official baseline，也明显低于 C4 official COCO。
尤其 APs 从 C4 official 的 0.2632 下降到 0.2576，说明 COCO-P2Aux stage 并没有帮助 C4 迁移到 VisDrone 小目标。
当前可以认为：对于条件式 P2Aux，直接使用 official COCO 初始化更可靠。
COCO-P2Aux 初始化更适合作为诊断实验，而不是最终模型路线。
```

### 25.3 C4 与前面关键实验对比

| 实验 | 初始化 | best epoch | AP | AP50 | AP75 | APs | APm | APl | AR100 | ARs | ARm | ARl |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V0 official baseline | official COCO | 70 | 0.3529 | 0.5659 | 0.3620 | 0.2590 | 0.4749 | 0.6805 | 0.5144 | 0.4291 | 0.6376 | 0.8120 |
| V1 P2Aux add a0.1 | COCO-P2Aux | 71 | 0.3530 | 0.5653 | 0.3650 | 0.2597 | 0.4750 | 0.6493 | 0.5158 | 0.4314 | 0.6400 | 0.8024 |
| V2 P2Aux add a0.5 | official COCO | 70 | 0.3532 | 0.5664 | 0.3635 | 0.2603 | 0.4768 | 0.6870 | 0.5133 | 0.4286 | 0.6386 | 0.8073 |
| C2 condition official | official COCO | 71 | 0.3560 | 0.5708 | 0.3665 | 0.2638 | 0.4786 | 0.6728 | 0.5177 | 0.4313 | 0.6443 | 0.7980 |
| C2 condition COCO-P2Aux | COCO-P2Aux ep22 | 70 | 0.3556 | 0.5688 | 0.3665 | 0.2609 | 0.4770 | 0.6695 | 0.5178 | 0.4346 | 0.6404 | 0.8002 |
| C4 condition official | official COCO | 67 | 0.3549 | 0.5689 | 0.3647 | 0.2632 | 0.4748 | 0.6817 | 0.5156 | 0.4334 | 0.6381 | 0.8104 |
| C4 condition COCO-P2Aux | COCO-P2Aux ep22 | 71 | 0.3524 | 0.5635 | 0.3611 | 0.2576 | 0.4751 | 0.6694 | 0.5156 | 0.4307 | 0.6403 | 0.7947 |

### 25.4 阶段性最终判断

```text
1. 最高总 AP:
   C2 condition official COCO
   AP=0.3560

2. 小目标 APs 最好:
   C4 condition official COCO 的 epoch 71
   APs=0.2639

3. 大目标恢复最好:
   C4 condition official COCO 的 epoch 71
   APl=0.6914

4. COCO-P2Aux 初始化:
   在 C2 和 C4 中都没有超过 official COCO 初始化。
   后续不建议继续把 COCO-P2Aux stage 作为主线。

5. 结构结论:
   C2 的 SmallGate 能带来最高总 AP。
   C4 的 SceneGate 能让小目标收益和大目标稳定性更平衡，但会损失一部分 APm，使总 AP 低于 C2。
```

### 25.5 后续建议

```text
1. 如果论文/实验报告只选一个主结果:
   使用 C2 condition official COCO。

2. 如果需要展示结构改进的解释性:
   同时报告 C4 condition official COCO，强调 SceneGate 缓解 APl/ARl 下降。

3. 后续消融实验优先级:
   a. C2 official: SmallGate only
   b. C4 official: SceneGate + SmallGate
   c. 可新增 C4_no_scene 或 C4_scene_weaker，用于确认 APm 下降是否来自 SceneGate 过强。

4. 不建议继续优先跑 COCO-P2Aux 初始化路线。
   当前证据显示 official COCO 初始化更可靠、更干净。
```

## 26. seed43 复现实验：C2 condition official COCO vs official baseline

本节补充 seed43 复现实验，用来验证 C2 condition P2Aux 的收益是否只是 seed42 的偶然波动。

本轮对比只改变 seed，其他核心训练条件与前面 VisDrone 1024 实验保持一致：

```text
dataset: VisDrone2019-DET COCO format
input size: 1024 x 1024
epochs: 72
train batch size: 4
val batch size: 8
AMP: enabled
pretrain/tuning weight: official COCO rtdetrv2_r50vd_6x_coco_ema.pth
seed: 43
```

### 26.1 Official RT-DETRv2 baseline seed43：已完成

输出位置：

```text
project:
  /home/wang.kui/proj/RTDETR/RT-DETRv2/rtdetrv2_pytorch

config:
  /home/wang.kui/proj/RTDETR/RT-DETRv2/rtdetrv2_pytorch/configs/rtdetrv2/visdrone/rtdetrv2_r50vd_visdrone_1024_baseline_coco_bs4_seed43.yml

terminal log:
  /home/wang.kui/proj/RTDETR/RT-DETRv2/rtdetrv2_pytorch/log_rtdetrv2_visdrone_baseline_seed43_gpu2_bs4.txt

output dir:
  /home/wang.kui/proj/RTDETR/RT-DETRv2/rtdetrv2_pytorch/output/visdrone_baseline_finetune/rtdetrv2_r50vd_official_coco_1024_bs4_seed43
```

训练结果：

```text
状态: 已完成
epoch 数: 72
best AP epoch: 71
best AP: 0.352961146
training time: 14:11:50
max mem: 14617 MB
```

best AP epoch 71 指标：

| 指标 | 数值 |
|---|---:|
| AP | 0.3530 |
| AP50 | 0.5655 |
| AP75 | 0.3623 |
| APs | 0.2576 |
| APm | 0.4778 |
| APl | 0.6687 |
| AR100 | 0.5148 |
| ARs | 0.4294 |
| ARm | 0.6412 |
| ARl | 0.8112 |

### 26.2 C2 condition P2Aux official COCO seed43：已完成

输出位置：

```text
project:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux

config:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/configs/rtdetrv2/visdrone/condition_p2aux/rtdetrv2_r50vd_visdrone_1024_c2_condition_p2aux_smallgate_a05_officialcoco_seed43_gpu0_bs4.yml

terminal log:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/log_condition_p2aux_c2_official_seed43_gpu0_bs4.txt

output dir:
  /home/wang.kui/proj/RTDETR/RTDETR_P2Aux/output/visdrone_condition_p2aux/C2_smallgate_a05_officialcoco_seed43_gpu0_bs4
```

训练结果：

```text
状态: 已完成
epoch 数: 72
best AP epoch: 68
best AP: 0.356589943
training time: 14:43:58
max mem: 15605 MB
```

best AP epoch 68 指标：

| 指标 | 数值 |
|---|---:|
| AP | 0.3566 |
| AP50 | 0.5718 |
| AP75 | 0.3671 |
| APs | 0.2608 |
| APm | 0.4805 |
| APl | 0.6945 |
| AR100 | 0.5158 |
| ARs | 0.4307 |
| ARm | 0.6405 |
| ARl | 0.8075 |

小目标 APs 最好轮次：

| 指标 | 数值 |
|---|---:|
| best APs epoch | 69 |
| APs | 0.2610 |
| AP | 0.3566 |
| APl | 0.6945 |
| AR100 | 0.5159 |
| ARs | 0.4307 |
| ARm | 0.6411 |
| ARl | 0.8137 |

### 26.3 seed43 对比结论

| 实验 | seed | 初始化 | best epoch | AP | AP50 | AP75 | APs | APm | APl | AR100 | ARs | ARm | ARl |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Official RT-DETRv2 baseline | 43 | official COCO | 71 | 0.3530 | 0.5655 | 0.3623 | 0.2576 | 0.4778 | 0.6687 | 0.5148 | 0.4294 | 0.6412 | 0.8112 |
| C2 condition P2Aux | 43 | official COCO | 68 | 0.3566 | 0.5718 | 0.3671 | 0.2608 | 0.4805 | 0.6945 | 0.5158 | 0.4307 | 0.6405 | 0.8075 |

相对 official baseline seed43：

| 指标 | C2 condition seed43 - baseline seed43 |
|---|---:|
| AP | +0.0036 |
| AP50 | +0.0063 |
| AP75 | +0.0047 |
| APs | +0.0032 |
| APm | +0.0027 |
| APl | +0.0258 |
| AR100 | +0.0011 |
| ARs | +0.0013 |
| ARm | -0.0007 |
| ARl | -0.0037 |

结论：

```text
seed43 复现实验支持 C2 condition P2Aux 的主结论。
在与 official RT-DETRv2 baseline 对齐 official COCO 初始化、1024 输入、batch size、epoch 和 seed 的条件下，
C2 condition P2Aux 仍然取得更高的 AP、AP50、AP75 和 APs。

这说明 C2 的收益不是 seed42 单次实验的偶然波动。
其中 APs 提升约 +0.0032，达到前面设置的“小目标有效提升”阈值；
APl 也明显高于 seed43 baseline，说明 C2 在本次复现实验中没有牺牲大目标性能。

需要注意：ARm/ARl 略低于 baseline，但下降幅度很小。
如果论文或实验报告需要稳定性证据，应将 seed42 和 seed43 两组 C2 official COCO 结果一起报告。
```

