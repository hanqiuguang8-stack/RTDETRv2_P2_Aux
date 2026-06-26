"""Measure how much the P2 auxiliary branch contributes to F3.

This tool wraps P2AuxHybridEncoder.forward during validation-style inference
and records global feature norms/statistics. It does not change model weights.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from src.core import YAMLConfig  # noqa: E402
from src.zoo.rtdetr.hybrid_encoder import HybridEncoder, P2AuxHybridEncoder  # noqa: E402


class P2AuxStats:
    def __init__(self):
        self.batches = 0
        self.images = 0
        self.f3_sq = 0.0
        self.detail_sq = 0.0
        self.delta_sq = 0.0
        self.f3_abs = 0.0
        self.detail_abs = 0.0
        self.delta_abs = 0.0
        self.f3_count = 0
        self.detail_count = 0
        self.delta_count = 0
        self.gate_sum = 0.0
        self.gate_sq = 0.0
        self.gate_count = 0
        self.gate_min = None
        self.gate_max = None
        self.batch_ratios = []

    def update(self, f3, detail, gate, delta):
        f3 = f3.detach().float()
        detail = detail.detach().float()
        gate = gate.detach().float()
        delta = delta.detach().float()

        self.batches += 1
        self.images += int(f3.shape[0])

        f3_sq = torch.sum(f3 * f3).item()
        detail_sq = torch.sum(detail * detail).item()
        delta_sq = torch.sum(delta * delta).item()

        self.f3_sq += f3_sq
        self.detail_sq += detail_sq
        self.delta_sq += delta_sq

        self.f3_abs += torch.sum(torch.abs(f3)).item()
        self.detail_abs += torch.sum(torch.abs(detail)).item()
        self.delta_abs += torch.sum(torch.abs(delta)).item()

        self.f3_count += f3.numel()
        self.detail_count += detail.numel()
        self.delta_count += delta.numel()

        self.gate_sum += torch.sum(gate).item()
        self.gate_sq += torch.sum(gate * gate).item()
        self.gate_count += gate.numel()
        gate_min = torch.min(gate).item()
        gate_max = torch.max(gate).item()
        self.gate_min = gate_min if self.gate_min is None else min(self.gate_min, gate_min)
        self.gate_max = gate_max if self.gate_max is None else max(self.gate_max, gate_max)

        self.batch_ratios.append((delta_sq ** 0.5) / max(f3_sq ** 0.5, 1e-12))

    def as_dict(self):
        gate_mean = self.gate_sum / max(self.gate_count, 1)
        gate_var = self.gate_sq / max(self.gate_count, 1) - gate_mean * gate_mean
        return {
            'batches': self.batches,
            'images': self.images,
            'delta_over_f3_l2_global': (self.delta_sq ** 0.5) / max(self.f3_sq ** 0.5, 1e-12),
            'delta_over_f3_l2_batch_mean': sum(self.batch_ratios) / max(len(self.batch_ratios), 1),
            'delta_over_f3_l2_batch_min': min(self.batch_ratios) if self.batch_ratios else None,
            'delta_over_f3_l2_batch_max': max(self.batch_ratios) if self.batch_ratios else None,
            'gate_mean': gate_mean,
            'gate_std': max(gate_var, 0.0) ** 0.5,
            'gate_min': self.gate_min,
            'gate_max': self.gate_max,
            'f3_l2': self.f3_sq ** 0.5,
            'detail_l2': self.detail_sq ** 0.5,
            'delta_l2': self.delta_sq ** 0.5,
            'f3_rms': (self.f3_sq / max(self.f3_count, 1)) ** 0.5,
            'detail_rms': (self.detail_sq / max(self.detail_count, 1)) ** 0.5,
            'delta_rms': (self.delta_sq / max(self.delta_count, 1)) ** 0.5,
            'f3_mean_abs': self.f3_abs / max(self.f3_count, 1),
            'detail_mean_abs': self.detail_abs / max(self.detail_count, 1),
            'delta_mean_abs': self.delta_abs / max(self.delta_count, 1),
        }


def load_checkpoint(model, checkpoint_path):
    state = torch.load(checkpoint_path, map_location='cpu')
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


def find_p2aux_encoder(model):
    for module in model.modules():
        if isinstance(module, P2AuxHybridEncoder):
            return module
    raise RuntimeError('P2AuxHybridEncoder was not found in the model.')


def attach_stats(encoder, stats):
    def forward_with_stats(self, feats):
        assert len(feats) == len(self.in_channels) + 1, (
            f'P2AuxHybridEncoder expects [P2, P3, P4, P5], but got {len(feats)} feats'
        )

        p2 = feats[0]
        main_feats = feats[1:]
        outs = HybridEncoder.forward(self, main_feats)

        if self.p2_detach:
            p2 = p2.detach()

        p2 = self.p2_proj(p2)
        p2 = F.interpolate(
            p2,
            size=outs[0].shape[-2:],
            mode='bilinear',
            align_corners=False,
        )

        detail = self.p2_detail(p2)
        gate = self.p2_gate(p2)

        if self.p2_fuse_type == 'add':
            delta = self.p2_alpha * gate * detail
            stats.update(outs[0], detail, gate, delta)
            outs[0] = outs[0] + delta
        elif self.p2_fuse_type == 'gate':
            delta = outs[0] * (self.p2_alpha * gate)
            stats.update(outs[0], detail, gate, delta)
            outs[0] = outs[0] * (1.0 + self.p2_alpha * gate)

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

    encoder = find_p2aux_encoder(model)
    stats = P2AuxStats()
    attach_stats(encoder, stats)

    loader = cfg.val_dataloader
    for i, (samples, targets) in enumerate(loader):
        if args.max_batches is not None and i >= args.max_batches:
            break
        samples = samples.to(device)
        _ = model(samples)
        if (i + 1) % 10 == 0:
            print(f'processed {i + 1} batches')

    result = stats.as_dict()
    result.update({
        'config': args.config,
        'checkpoint': args.resume,
        'checkpoint_source': source,
        'missing_keys': list(missing),
        'unexpected_keys': list(unexpected),
        'p2_alpha': encoder.p2_alpha,
        'p2_detach': encoder.p2_detach,
        'p2_fuse_type': encoder.p2_fuse_type,
        'p2_zero_init': encoder.p2_zero_init,
    })

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
