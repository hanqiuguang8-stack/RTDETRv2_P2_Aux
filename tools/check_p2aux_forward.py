import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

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
        for i, feat in enumerate(feats):
            print(i, tuple(feat.shape))

        outs = model.encoder(feats)
        print('Encoder outputs:')
        for i, out in enumerate(outs):
            print(i, tuple(out.shape))

    assert len(feats) == 4, 'Backbone should output [P2, P3, P4, P5].'
    assert len(outs) == 3, 'Encoder should output [F3, F4, F5].'
    print('P2Aux forward check passed.')


if __name__ == '__main__':
    main()
