"""Lightweight replacements for whole-module AGLP ablations.
No cross-modal attention/descriptor/quality/uncertainty in FixedCandidates.
No learned matching or geometry refinement in IdentityGeometry.
"""
import torch
from torch import nn
import torch.nn.functional as F
from .geometry import grid, sem_to_high, pair_gt, box_edges, visible
from .acri import gather


class FixedCandidates(nn.Module):
    def __init__(self, channels, cfg, fixed_side=640):
        super().__init__()
        self.cfg = cfg
        self.fixed_side = float(fixed_side)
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

    def forward(self, r, t, rm, tm):
        return self.observe(r, rm), None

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

    def association_loss(self,r,t,batch):
        return r['logit'].sum()*0

    @torch.no_grad()
    def select_regions(self,r,t,batch,epoch,training):
        b,n=r['logit'].shape; h,w=batch['rgb_img'].shape[-2:]; dims=r['center'].new_tensor([w,h])
        c=sem_to_high(batch,r['center']); wh=sem_to_high(batch,r['center'],r['wh'])
        side=min(self.fixed_side,h,w); ex=c.new_tensor([side/w,side/h]);
        o_all=torch.minimum((c-ex/2).clamp_min(0),1-ex)
        score=r['logit'].sigmoid().masked_fill(~r['valid'],-1)
        k=int(self.cfg['topk']);j1=score.argmax(1)
        if k==1:
            chosen=j1[:,None]
        else:
            first=gather(o_all,j1[:,None]); dist=((o_all-first)*dims).norm(dim=-1)
            # Ordinary spatial peak suppression, not ACRI's quality/coverage scoring.
            indices=torch.arange(n,device=c.device)[None]
            distinct=r['valid']&(indices!=j1[:,None])
            allowed=distinct&(dist>=48.)
            allowed=torch.where(allowed.any(1,keepdim=True),allowed,distinct)
            allowed=torch.where(allowed.any(1,keepdim=True),allowed,r['valid'])
            j2=score.masked_fill(~allowed,-1e4).argmax(1); chosen=torch.stack((j1,j2),1)
        o=gather(o_all,chosen).clone(); z=ex.expand(b,k,2).clone(); cc=gather(c,chosen).clone(); wp=gather(wh,chosen).clone()
        assisted=torch.zeros_like(chosen,dtype=torch.bool)
        prob=self.cfg['assist_prob']*max(0.,1-epoch/max(self.cfg['assist_epochs'],1)) if training else 0.
        if prob>0:
            for i in range(b):
                gt=batch['rgb_bboxes'][batch['rgb_batch_idx']==i]
                if len(gt)==1 and torch.rand((),device=o.device)<prob:
                    bb=gt[0]; center=bb[:2]+(torch.rand(2,device=o.device)-.5)*ex*.2
                    o[i,k-1]=torch.minimum((center-ex/2).clamp_min(0),1-ex); cc[i,k-1]=bb[:2]; wp[i,k-1]=bb[2:]; assisted[i,k-1]=True
        anchor=((cc-o)/z).clamp(.01,.99)
        zero=score.new_zeros(());aux={key:zero for key in ('candidate_center','candidate_size','candidate_quality','uncertainty','coverage','margin','compact','association')}
        return dict(origin=o,extent=z,anchor=anchor,assisted=assisted,score=score.gather(1,chosen),pred_extent=z,aux=aux,range_loss=zero,selected_center=cc,selected_index=chosen,selected_error=torch.zeros_like(cc),selected_quality=score.gather(1,chosen)), wp


class IdentityGeometry(nn.Module):
    """No predicted cross-modal translation/scale: q = o + z*u."""
    def forward(self,r,t,p,tm,r2=None,t2=None,tm2=None,feedback=0.):
        a=p['anchor'].reshape(-1,2).detach()
        o=p['origin'].reshape(-1,2).detach()
        s=p['extent'].reshape(-1,2).detach()
        c=o+a*s
        return dict(anchor=a,anchor0=a,center=c,scale=s,det_center=c,det_scale=s,coarse_center=c,coarse_scale=s,p2_center=c,p2_scale=s,quality_logit=c.new_zeros(len(c)))

    def supervise(self,g,p,batch,min_visible):
        b,k=p['origin'].shape[:2]; r,t,ok=pair_gt(batch)
        o,z=p['origin'],p['extent']; rc=(r[:,None,:2]-o)/z; rw=r[:,None,2:]/z
        positive=ok[:,None]&(visible(box_edges(torch.cat((rc,rw),-1)),o.new_tensor([0,0,1,1]))>=min_visible)&((rc>=0)&(rc<=1)).all(-1)
        zero=o.new_zeros(())
        return {key:zero for key in ('corr','p2_corr','anchor','center','size','giou','query','geometry_quality')},dict(positive=positive.flatten())
