"""Smoke-check ConditionP2Aux config, checkpoint loading, and encoder outputs."""

import argparse
import os
import sys

import torch


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))

from src.core import YAMLConfig  # noqa: E402


def load_matched_state(model, checkpoint):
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

    current = model.state_dict()
    matched = {}
    missed = []
    unmatched = []
    for key, value in current.items():
        if key in params:
            if value.shape == params[key].shape:
                matched[key] = params[key]
            else:
                unmatched.append(key)
        else:
            missed.append(key)
    model.load_state_dict(matched, strict=False)
    return source, len(matched), missed, unmatched


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', required=True)
    parser.add_argument('-t', '--tuning', default=None)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--input-size', type=int, default=1024)
    args = parser.parse_args()

    cfg = YAMLConfig(args.config)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model = cfg.model.to(device).eval()

    if args.tuning:
        source, matched, missed, unmatched = load_matched_state(model, args.tuning)
        print('checkpoint_source:', source)
        print('matched_keys:', matched)
        print('missed_keys:', len(missed))
        print('unmatched_keys:', len(unmatched))
        print('condition_p2aux_missed:', [k for k in missed if 'encoder.' in k and (
            'small_gate' in k or 'scene_gate' in k or 'p2_' in k
        )])
        print('unmatched_tail:', unmatched[-20:])

    if args.input_size != 1024 and hasattr(model.encoder, 'eval_spatial_size'):
        model.encoder.eval_spatial_size = None

    x = torch.randn(1, 3, args.input_size, args.input_size, device=device)
    with torch.no_grad():
        feats = model.backbone(x)
        outs = model.encoder(feats)

    print('backbone_outputs:', [tuple(t.shape) for t in feats])
    print('encoder_outputs:', [tuple(t.shape) for t in outs])
    assert len(feats) == 4, 'Backbone must output [P2, P3, P4, P5].'
    assert len(outs) == 3, 'Decoder input must stay [F3_out, F4, F5].'
    print('ConditionP2Aux forward check passed.')


if __name__ == '__main__':
    main()
