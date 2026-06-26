"""Condition-gated P2 auxiliary encoder.

This module keeps the RT-DETRv2 decoder interface unchanged:
the decoder still receives [F3_out, F4, F5] with strides [8, 16, 32].
P2 is only used as an auxiliary feature source to modulate F3.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..hybrid_encoder import ConvNormLayer, HybridEncoder
from ....core import register


__all__ = ['ConditionP2AuxHybridEncoder']


@register()
class ConditionP2AuxHybridEncoder(HybridEncoder):
    """HybridEncoder with condition-gated P2 auxiliary enhancement.

    The backbone must provide [P2, P3, P4, P5]. The main HybridEncoder path
    consumes [P3, P4, P5]. P2 is projected to the F3 resolution and produces
    a detail residual. Optional SmallGate and SceneGate condition where this
    residual is injected.
    """

    __share__ = ['eval_spatial_size', ]

    def __init__(
        self,
        p2_in_channels=256,
        p2_alpha=0.1,
        alpha_max=0.5,
        p2_detach=False,
        p2_fuse_type='add',
        p2_aux_mode='scale_conditioned',
        use_local_gate=True,
        use_small_gate=True,
        use_scene_gate=False,
        p2_zero_init=True,
        small_gate_bias_init=-2.0,
        scene_gate_bias_init=-1.0,
        debug_once=True,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        assert p2_fuse_type in ['add', 'gate'], \
            f"p2_fuse_type must be 'add' or 'gate', but got {p2_fuse_type}"
        assert p2_aux_mode in ['add', 'gate', 'scale_conditioned'], \
            f"p2_aux_mode must be add/gate/scale_conditioned, but got {p2_aux_mode}"

        self.p2_alpha = p2_alpha
        self.alpha_max = alpha_max
        self.p2_detach = p2_detach
        self.p2_fuse_type = p2_fuse_type
        self.p2_aux_mode = p2_aux_mode
        self.use_local_gate = use_local_gate
        self.use_small_gate = use_small_gate
        self.use_scene_gate = use_scene_gate
        self.p2_zero_init = p2_zero_init
        self.small_gate_bias_init = small_gate_bias_init
        self.scene_gate_bias_init = scene_gate_bias_init
        self.debug_once = debug_once
        self._debug_printed = False

        self.p2_proj = ConvNormLayer(
            p2_in_channels,
            self.hidden_dim,
            kernel_size=1,
            stride=1,
            act='silu'
        )
        self.p2_detail = nn.Sequential(
            ConvNormLayer(self.hidden_dim, self.hidden_dim, 3, 1, act='silu'),
            ConvNormLayer(self.hidden_dim, self.hidden_dim, 3, 1, act='silu'),
        )
        self.p2_gate = nn.Sequential(
            ConvNormLayer(self.hidden_dim, self.hidden_dim, 3, 1, act='silu'),
            nn.Conv2d(self.hidden_dim, 1, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid()
        )

        self.small_gate = None
        if self.use_small_gate:
            self.small_gate = nn.Sequential(
                ConvNormLayer(self.hidden_dim * 2, self.hidden_dim, 3, 1, act='silu'),
                nn.Conv2d(self.hidden_dim, 1, kernel_size=1, stride=1, padding=0),
                nn.Sigmoid()
            )

        self.scene_gate = None
        if self.use_scene_gate:
            self.scene_gate = nn.Sequential(
                nn.Linear(self.hidden_dim * 3, max(self.hidden_dim // 4, 1)),
                nn.SiLU(),
                nn.Linear(max(self.hidden_dim // 4, 1), 1),
                nn.Sigmoid()
            )

        self._init_condition_gates()
        if self.p2_zero_init:
            self._init_p2_aux_as_identity()

    def _init_p2_aux_as_identity(self):
        last_detail_layer = self.p2_detail[-1]
        if hasattr(last_detail_layer, 'conv'):
            nn.init.zeros_(last_detail_layer.conv.weight)
            if last_detail_layer.conv.bias is not None:
                nn.init.zeros_(last_detail_layer.conv.bias)

        gate_conv = self.p2_gate[-2]
        nn.init.zeros_(gate_conv.weight)
        if gate_conv.bias is not None:
            nn.init.zeros_(gate_conv.bias)

    def _init_condition_gates(self):
        if self.small_gate is not None:
            small_conv = self.small_gate[-2]
            nn.init.zeros_(small_conv.weight)
            if small_conv.bias is not None:
                nn.init.constant_(small_conv.bias, self.small_gate_bias_init)

        if self.scene_gate is not None:
            scene_linear = self.scene_gate[-2]
            nn.init.zeros_(scene_linear.weight)
            if scene_linear.bias is not None:
                nn.init.constant_(scene_linear.bias, self.scene_gate_bias_init)

    @staticmethod
    def _one_like_gate(x):
        return x.new_ones((x.shape[0], 1, x.shape[2], x.shape[3]))

    def _compute_scene_gate(self, f3, f4, f5):
        assert self.scene_gate is not None, 'scene_gate is disabled but _compute_scene_gate was called'
        scene_feat = torch.cat([
            F.adaptive_avg_pool2d(f3, 1).flatten(1),
            F.adaptive_avg_pool2d(f4, 1).flatten(1),
            F.adaptive_avg_pool2d(f5, 1).flatten(1),
        ], dim=1)
        return self.scene_gate(scene_feat).view(f3.shape[0], 1, 1, 1)

    def _maybe_debug_print(self, outs, local_gate, small_gate, scene_gate):
        if not self.debug_once or self._debug_printed:
            return
        print('[ConditionP2Aux Debug] encoder: ConditionP2AuxHybridEncoder')
        print('[ConditionP2Aux Debug] p2_aux_mode:', self.p2_aux_mode)
        print('[ConditionP2Aux Debug] p2_alpha:', self.p2_alpha)
        print('[ConditionP2Aux Debug] alpha_max:', self.alpha_max)
        print('[ConditionP2Aux Debug] use_local_gate:', self.use_local_gate)
        print('[ConditionP2Aux Debug] use_small_gate:', self.use_small_gate)
        print('[ConditionP2Aux Debug] use_scene_gate:', self.use_scene_gate)
        print('[ConditionP2Aux Debug] p2_detach:', self.p2_detach)
        print('[ConditionP2Aux Debug] decoder feature levels:', len(outs))
        print('[ConditionP2Aux Debug] decoder feature shapes:', [tuple(x.shape) for x in outs])
        print('[ConditionP2Aux Debug] decoder strides:', self.feat_strides)
        with torch.no_grad():
            print('[ConditionP2Aux Debug] local_gate mean:', float(local_gate.mean()))
            if torch.is_tensor(small_gate):
                print('[ConditionP2Aux Debug] small_gate mean:', float(small_gate.mean()))
            if torch.is_tensor(scene_gate):
                print('[ConditionP2Aux Debug] scene_gate mean:', float(scene_gate.mean()))
        self._debug_printed = True

    def forward(self, feats):
        assert len(feats) == len(self.in_channels) + 1, \
            f"ConditionP2AuxHybridEncoder expects [P2, P3, P4, P5], but got {len(feats)} feats"

        p2 = feats[0]
        main_feats = feats[1:]
        outs = super().forward(main_feats)
        f3 = outs[0]

        if self.p2_detach:
            p2 = p2.detach()

        p2_aux = self.p2_proj(p2)
        p2_aux = F.interpolate(
            p2_aux,
            size=f3.shape[-2:],
            mode='bilinear',
            align_corners=False
        )

        detail = self.p2_detail(p2_aux)
        local_gate = self.p2_gate(p2_aux) if self.use_local_gate else self._one_like_gate(f3)

        small_gate = None
        scene_gate = None

        if self.p2_aux_mode == 'add':
            delta = self.p2_alpha * local_gate * detail
            outs[0] = f3 + delta

        elif self.p2_aux_mode == 'gate':
            delta = f3 * (self.p2_alpha * local_gate)
            outs[0] = f3 + delta

        elif self.p2_aux_mode == 'scale_conditioned':
            if self.use_small_gate:
                assert self.small_gate is not None, 'small_gate is enabled but module is not initialized'
                small_gate = self.small_gate(torch.cat([f3, detail], dim=1))
            else:
                small_gate = self._one_like_gate(f3)

            if self.use_scene_gate:
                scene_gate = self._compute_scene_gate(f3, outs[1], outs[2])
            else:
                scene_gate = f3.new_ones((f3.shape[0], 1, 1, 1))

            delta = self.alpha_max * scene_gate * small_gate * local_gate * detail
            outs[0] = f3 + delta

        self._maybe_debug_print(outs, local_gate, small_gate, scene_gate)
        return outs
