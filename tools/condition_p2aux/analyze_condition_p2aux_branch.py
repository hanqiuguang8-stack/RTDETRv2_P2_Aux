"""Analyze ConditionP2Aux gates and delta strength on VisDrone val set."""

import argparse
import json
import os
import sys
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))

from src.core import YAMLConfig  # noqa: E402
from src.zoo.rtdetr.hybrid_encoder import HybridEncoder  # noqa: E402
from src.zoo.rtdetr.condition_p2aux.condition_p2aux_encoder import ConditionP2AuxHybridEncoder  # noqa: E402


class ScalarStats:
    def __init__(self):
        self.sum = 0.0
        self.sq = 0.0
        self.count = 0
        self.min = None
        self.max = None

    def update(self, x):
        x = x.detach().float()
        self.sum += x.sum().item()
        self.sq += (x * x).sum().item()
        self.count += x.numel()
        vmin = x.min().item()
        vmax = x.max().item()
        self.min = vmin if self.min is None else min(self.min, vmin)
        self.max = vmax if self.max is None else max(self.max, vmax)

    def as_dict(self, prefix):
        mean = self.sum / max(self.count, 1)
        var = self.sq / max(self.count, 1) - mean * mean
        return {
            f'{prefix}_mean': mean,
            f'{prefix}_std': max(var, 0.0) ** 0.5,
            f'{prefix}_min': self.min,
            f'{prefix}_max': self.max,
        }


class ConditionP2AuxStats:
    def __init__(self):
        self.batches = 0
        self.images = 0
        self.f3_sq = 0.0
        self.detail_sq = 0.0
        self.delta_sq = 0.0
        self.f3_count = 0
        self.detail_count = 0
        self.delta_count = 0
        self.local_gate = ScalarStats()
        self.small_gate = ScalarStats()
        self.scene_gate = ScalarStats()
        self.last = None
        self.region = {
            name: {'gate_sum': 0.0, 'gate_count': 0, 'f3_sq': 0.0, 'delta_sq': 0.0}
            for name in ['small', 'medium', 'large', 'background']
        }

    def update_features(self, f3, detail, local_gate, small_gate, scene_gate, delta):
        f3 = f3.detach().float()
        detail = detail.detach().float()
        local_gate = local_gate.detach().float()
        small_gate = small_gate.detach().float()
        scene_gate = scene_gate.detach().float()
        delta = delta.detach().float()

        self.batches += 1
        self.images += int(f3.shape[0])
        self.f3_sq += (f3 * f3).sum().item()
        self.detail_sq += (detail * detail).sum().item()
        self.delta_sq += (delta * delta).sum().item()
        self.f3_count += f3.numel()
        self.detail_count += detail.numel()
        self.delta_count += delta.numel()
        self.local_gate.update(local_gate)
        self.small_gate.update(small_gate)
        self.scene_gate.update(scene_gate)
        self.last = {
            'f3': f3.cpu(),
            'delta': delta.cpu(),
            'small_gate': small_gate.cpu(),
        }

    @staticmethod
    def _box_mask(boxes, select, h, w, image_h, image_w):
        mask = torch.zeros((h, w), dtype=torch.bool)
        if boxes.numel() == 0 or not torch.any(select):
            return mask
        scale_x = w / float(image_w)
        scale_y = h / float(image_h)
        selected = boxes[select].detach().cpu().float()
        for x1, y1, x2, y2 in selected:
            ix1 = max(0, min(w - 1, int(torch.floor(x1 * scale_x).item())))
            iy1 = max(0, min(h - 1, int(torch.floor(y1 * scale_y).item())))
            ix2 = max(0, min(w, int(torch.ceil(x2 * scale_x).item())))
            iy2 = max(0, min(h, int(torch.ceil(y2 * scale_y).item())))
            if ix2 > ix1 and iy2 > iy1:
                mask[iy1:iy2, ix1:ix2] = True
        return mask

    def update_regions(self, targets, image_size=1024):
        if self.last is None:
            return
        f3 = self.last['f3']
        delta = self.last['delta']
        small_gate = self.last['small_gate']
        _, _, h, w = f3.shape

        for b, target in enumerate(targets):
            boxes = target['boxes'].detach().cpu().float()
            if 'orig_size' in target:
                image_h = image_w = image_size
            else:
                image_h = image_w = image_size

            widths = (boxes[:, 2] - boxes[:, 0]).clamp(min=0)
            heights = (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
            area = widths * heights
            small = area < 32 * 32
            medium = (area >= 32 * 32) & (area < 96 * 96)
            large = area >= 96 * 96

            masks = {
                'small': self._box_mask(boxes, small, h, w, image_h, image_w),
                'medium': self._box_mask(boxes, medium, h, w, image_h, image_w),
                'large': self._box_mask(boxes, large, h, w, image_h, image_w),
            }
            object_mask = masks['small'] | masks['medium'] | masks['large']
            masks['background'] = ~object_mask

            for name, mask in masks.items():
                if not torch.any(mask):
                    continue
                gate_vals = small_gate[b, 0][mask]
                f3_vals = f3[b, :, mask]
                delta_vals = delta[b, :, mask]
                bucket = self.region[name]
                bucket['gate_sum'] += gate_vals.sum().item()
                bucket['gate_count'] += gate_vals.numel()
                bucket['f3_sq'] += (f3_vals * f3_vals).sum().item()
                bucket['delta_sq'] += (delta_vals * delta_vals).sum().item()

    def as_dict(self):
        out = {
            'batches': self.batches,
            'images': self.images,
            'delta_over_f3_l2_global': (self.delta_sq ** 0.5) / max(self.f3_sq ** 0.5, 1e-12),
            'f3_rms': (self.f3_sq / max(self.f3_count, 1)) ** 0.5,
            'detail_rms': (self.detail_sq / max(self.detail_count, 1)) ** 0.5,
            'delta_rms': (self.delta_sq / max(self.delta_count, 1)) ** 0.5,
        }
        out.update(self.local_gate.as_dict('local_gate'))
        out.update(self.small_gate.as_dict('small_gate'))
        out.update(self.scene_gate.as_dict('scene_gate'))
        for name, bucket in self.region.items():
            out[f'small_gate_{name}_box_mean'] = (
                bucket['gate_sum'] / bucket['gate_count'] if bucket['gate_count'] else None
            )
            out[f'delta_f3_{name}_box_ratio'] = (
                (bucket['delta_sq'] ** 0.5) / max(bucket['f3_sq'] ** 0.5, 1e-12)
                if bucket['f3_sq'] > 0 else None
            )
        return out


def load_checkpoint(model, checkpoint):
    state = torch.load(checkpoint, map_location='cpu')
    if 'ema' in state and 'module' in state['ema']:
        params = state['ema']['module']
        source = 'ema.module'
    elif 'model' in state:
        params = state['model']
        source = 'model'
    else:
        params = state
        source = 'raw_state_dict'
    missing, unexpected = model.load_state_dict(params, strict=False)
    return source, missing, unexpected


def find_encoder(model):
    for module in model.modules():
        if isinstance(module, ConditionP2AuxHybridEncoder):
            return module
    raise RuntimeError('ConditionP2AuxHybridEncoder was not found.')


def attach_stats(encoder, stats):
    def forward_with_stats(self, feats):
        assert len(feats) == len(self.in_channels) + 1
        p2 = feats[0]
        outs = HybridEncoder.forward(self, feats[1:])
        f3 = outs[0]
        if self.p2_detach:
            p2 = p2.detach()
        p2_aux = self.p2_proj(p2)
        p2_aux = F.interpolate(p2_aux, size=f3.shape[-2:], mode='bilinear', align_corners=False)
        detail = self.p2_detail(p2_aux)
        local_gate = self.p2_gate(p2_aux) if self.use_local_gate else self._one_like_gate(f3)
        small_gate = self.small_gate(torch.cat([f3, detail], dim=1)) if self.use_small_gate else self._one_like_gate(f3)
        scene_gate = self._compute_scene_gate(f3, outs[1], outs[2]) if self.use_scene_gate else f3.new_ones((f3.shape[0], 1, 1, 1))

        if self.p2_aux_mode == 'scale_conditioned':
            delta = self.alpha_max * scene_gate * small_gate * local_gate * detail
            outs[0] = f3 + delta
        elif self.p2_aux_mode == 'add':
            delta = self.p2_alpha * local_gate * detail
            outs[0] = f3 + delta
        else:
            delta = f3 * (self.p2_alpha * local_gate)
            outs[0] = f3 + delta

        stats.update_features(f3, detail, local_gate, small_gate, scene_gate, delta)
        return outs

    encoder.forward = MethodType(forward_with_stats, encoder)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', required=True)
    parser.add_argument('-r', '--resume', required=True)
    parser.add_argument('-o', '--output', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-batches', type=int, default=None)
    args = parser.parse_args()

    cfg = YAMLConfig(args.config)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model = cfg.model.to(device)
    source, missing, unexpected = load_checkpoint(model, args.resume)
    model.eval()

    encoder = find_encoder(model)
    stats = ConditionP2AuxStats()
    attach_stats(encoder, stats)

    for i, (samples, targets) in enumerate(cfg.val_dataloader):
        if args.max_batches is not None and i >= args.max_batches:
            break
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        _ = model(samples)
        stats.update_regions(targets)
        if (i + 1) % 10 == 0:
            print(f'processed {i + 1} batches')

    result = stats.as_dict()
    result.update({
        'config': args.config,
        'checkpoint': args.resume,
        'checkpoint_source': source,
        'missing_keys': list(missing),
        'unexpected_keys': list(unexpected),
        'p2_aux_mode': encoder.p2_aux_mode,
        'alpha_max': encoder.alpha_max,
        'use_small_gate': encoder.use_small_gate,
        'use_scene_gate': encoder.use_scene_gate,
        'p2_detach': encoder.p2_detach,
    })
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
