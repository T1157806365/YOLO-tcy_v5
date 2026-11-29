"""Low-cost native-grid thermal SR; query exactly the CDGR ROI grid.

A learned 2x residual atlas is defined on native pixel coordinates (0, .5, 1, ...).
The output ROI has arbitrary continuous/anisotropic magnification. This is not a
fully implicit arbitrary-resolution SR network; its learned atlas has 2x density.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class DetailBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, padding=1, groups=c)
        self.pw = nn.Conv2d(c, c, 1)

    def forward(self, x):
        return x + self.pw(F.silu(self.dw(x)))


class ThermalROIReconstruction(nn.Module):
    def __init__(self, channels=8, blocks=2, max_delta=0.15):
        super().__init__()
        if channels < 4 or blocks < 1 or not 0 < max_delta <= 1:
            raise ValueError('Invalid GSAR dimensions or residual bound')
        self.max_delta = float(max_delta)
        self.stem = nn.Conv2d(3, channels, 3, padding=1)
        self.body = nn.Sequential(*(DetailBlock(channels) for _ in range(blocks)))
        self.head = nn.Conv2d(channels, 12, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def atlas(self, x):
        f = self.body(F.silu(self.stem(x)))
        # B,12,H,W -> B,3,2H,2W. PixelShuffle phases: 0 and 1/2.
        return self.max_delta * torch.tanh(F.pixel_shuffle(self.head(f), 2))

    def forward(self, source, q, base, *, collect_stats=False):
        """source B,3,H,W; q BK,h,w,2 in [0,1] coordinate convention;
        base BK,3,h,w from the unchanged original CDGR grid_sample.
        q can lie outside [0,1]. Preserve original border sampling there.
        """
        b, c, h, w = source.shape
        n, oh, ow, xy = q.shape
        if c != 3 or xy != 2 or n % b or min(h, w, oh, ow) < 2:
            raise ValueError('Unexpected GSAR source/query shape')
        if base.shape != (n, c, oh, ow):
            raise ValueError('GSAR base/query shapes do not match')
        k = n // b
        atlas = self.atlas(source)
        # Use the exact same coordinate frame as CDGR, not a second resize.
        # Atlas pixel a=2*x, hence a/(2W-1)=q_x*2(W-1)/(2W-1).
        with torch.autocast(device_type=source.device.type, enabled=False):
            q = q.float()
            step_x = ((q[:, 0, -1, 0] - q[:, 0, 0, 0]).abs()
                      * (w - 1) / (ow - 1))
            step_y = ((q[:, -1, 0, 1] - q[:, 0, 0, 1]).abs()
                      * (h - 1) / (oh - 1))
            # Conservative: apply only when both axes require magnification.
            # Full residual at >=2x in both axes; smooth ramp to zero at 1x.
            gain = (2 * (1 - torch.maximum(step_x, step_y))).clamp(0, 1)
            valid = ((q >= 0) & (q <= 1)).all(-1)
            factor = q.new_tensor([2 * (w - 1) / (2 * w - 1),
                                   2 * (h - 1) / (2 * h - 1)])
            grid = (2 * q.clamp(0, 1) * factor - 1).reshape(b, k * oh, ow, 2)
            # Each original TIR encoded ONCE, then all its ROIs sampled together.
            delta = F.grid_sample(atlas.float(), grid, mode='bilinear',
                                  padding_mode='border', align_corners=True)
            delta = delta.reshape(b, c, k, oh, ow).permute(0, 2, 1, 3, 4).reshape(n, c, oh, ow)
            delta = delta * gain[:, None, None, None] * valid[:, None]
            out = (base.float() + delta).clamp(0, 1)
            stats = {}
            if collect_stats:
                with torch.no_grad():
                    stats = {
                        'gsar_roi_width': (step_x * (ow - 1) + 1).mean(),
                        'gsar_roi_height': (step_y * (oh - 1) + 1).mean(),
                        'gsar_zoom_x': step_x.clamp_min(1e-4).reciprocal().mean(),
                        'gsar_zoom_y': step_y.clamp_min(1e-4).reciprocal().mean(),
                        'gsar_gain': gain.mean(),
                        'gsar_active_frac': (gain > 0).float().mean(),
                        'gsar_valid_frac': valid.float().mean(),
                        'gsar_delta_abs': (out - base.float()).abs().mean(),
                    }
        return out.to(base.dtype), stats

    def reconstruction_loss(self, source, patch_size=128, edge_weight=0.1):
        """Training-only synthetic 2x SR on preprocessed original TIR patches.
        No RGB pseudo-targets, no true high-resolution TIR claim. No GT required.
        """
        source = source.detach().float()
        b, _, h, w = source.shape
        p = min(int(patch_size), h, w)
        p -= p % 2
        if p < 16:
            raise ValueError('GSAR synthetic patch too small')
        ys = torch.randint(h-p+1, (b,), device=source.device).tolist()
        xs = torch.randint(w-p+1, (b,), device=source.device).tolist()
        hr = torch.stack([source[i, :, y:y+p, x:x+p] for i,(y,x) in enumerate(zip(ys,xs))])
        # Low-pass before decimation; align endpoints with the query convention.
        blur = F.avg_pool2d(F.pad(hr, (1,1,1,1), mode='replicate'), 3, stride=1)
        lr = F.interpolate(blur, size=(p//2,p//2), mode='bilinear', align_corners=True)
        v = torch.linspace(0, 1, p, device=source.device, dtype=torch.float32)
        yy, xx = torch.meshgrid(v, v, indexing='ij')
        q = torch.stack((xx, yy), -1)[None].expand(b,-1,-1,-1)
        with torch.autocast(device_type=source.device.type, enabled=False):
            base = F.grid_sample(lr, 2*q-1, mode='bilinear', align_corners=True, padding_mode='border')
        sr, _ = self(lr, q, base)
        sr = sr.float()
        raw = F.l1_loss(sr, hr)
        gx = F.l1_loss(sr[...,1:] - sr[...,:-1], hr[...,1:] - hr[...,:-1])
        gy = F.l1_loss(sr[...,1:,:] - sr[...,:-1,:], hr[...,1:,:] - hr[...,:-1,:])
        loss = raw + float(edge_weight) * (gx + gy) / 2
        return loss, {'gsar_syn_l1': raw.detach(),
                      'gsar_syn_base_l1': F.l1_loss(base,hr).detach(),
                      'gsar_syn_edge': ((gx+gy)/2).detach()}
