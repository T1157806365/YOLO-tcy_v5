"""ALGA-only lightweight anchor heads. No region selection or cropping API."""
import torch
from torch import nn
import torch.nn.functional as F
from .geometry import grid, sem_to_high, pair_gt, box_edges, visible
from .acri import gather


class AlignmentAnchorHead(nn.Module):
    def __init__(self, channels, cfg):
        super().__init__()
        self.cfg = cfg
        self.heads = nn.ModuleList([nn.Conv2d(channels, 5, 1)])
        for head in self.heads:
            nn.init.zeros_(head.bias)
            with torch.no_grad():
                head.bias[0] = -4.
                head.bias[3:5] = -3.5

    def observe(self, r, rm):
        out = []
        with torch.autocast(device_type=r.device.type, enabled=False):
            for i, (feat, mask) in enumerate(((r, rm),)):
                h, w = feat.shape[-2:]
                g = grid(h, w, feat).reshape(1,-1,2).expand(len(feat),-1,-1)
                pred = self.heads[i](feat.float()).flatten(2).transpose(1,2)
                center = (g + pred[...,1:3].tanh()*g.new_tensor([1/w,1/h])*1.5).clamp(0,1)
                wh = pred[...,3:5].clamp(-8,1).exp().clamp(1/640,.95)
                out.append(dict(logit=pred[...,0],center=center,wh=wh,grid=g,valid=mask.flatten(1),hw=(h,w)))
        return out[0]

    def supervise(self, out, boxes, idx):
        h,w=out['hw']; g=out['grid']; target=torch.zeros_like(out['logit']); reg=[]
        for i in range(len(g)):
            for box in boxes[idx==i]:
                d=((g[i]-box[:2])*g.new_tensor([w,h])).square().sum(-1)
                j=d.masked_fill(~out['valid'][i],1e9).argmin()
                y=torch.exp(-d/(2*1.5**2)); y[j]=1.
                target[i]=torch.maximum(target[i],y)
                reg.append(10*F.smooth_l1_loss(out['center'][i,j],box[:2],beta=.02)+F.smooth_l1_loss(out['wh'][i,j].log(),box[2:].clamp_min(1e-4).log(),beta=.2))
        logits=out['logit']; p=logits.sigmoid()
        focal=-(target*(1-p).square()*F.logsigmoid(logits)+(1-target)*p.square()*F.logsigmoid(-logits))
        zero=(out['center'].sum()+out['wh'].sum())*0
        return (focal*out['valid']).sum()/target.sum().clamp_min(1)+(torch.stack(reg).mean() if reg else zero)

