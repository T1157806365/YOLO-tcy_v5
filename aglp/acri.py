"""Adaptive cross-modal region interaction. Dense queries, sparse opposite keys.
Unlike selecting RGB top-k before interaction, every valid RGB location may recover.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from .geometry import grid, points, box_edges, iou, visible, sem_to_high


def gather(x,idx):
    return x.gather(1,idx[...,None].expand(-1,-1,x.shape[-1]))


def weighted_mean(x,mask):
    return (x*mask).sum()/mask.sum().clamp_min(1)


class Exchange(nn.Module):
    def __init__(self,d,heads):
        super().__init__();self.attn=nn.MultiheadAttention(d,heads,batch_first=True)
        self.norm=nn.LayerNorm(d);self.gate=nn.Linear(d*2,d);self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*2),nn.GELU(),nn.Linear(d*2,d))
    def forward(self,q,kv):
        delta=self.attn(self.norm(q),kv,kv,need_weights=False)[0]
        z=q+torch.sigmoid(self.gate(torch.cat((q,delta),-1)))*delta
        return z+self.ff(z)


class ACRI(nn.Module):
    def __init__(self,c,cfg):
        super().__init__(); self.cfg=cfg; d=cfg['dim']; self.d=d
        self.proj=nn.ModuleList([nn.Sequential(nn.Conv2d(c,d,1,bias=False),nn.GroupNorm(8,d),nn.SiLU()) for _ in range(2)])
        self.initial=nn.ModuleList([nn.Conv2d(d,1,1) for _ in range(2)])
        self.pos=nn.Linear(2,d)
        self.exchange=nn.ModuleList([nn.ModuleList([Exchange(d,cfg['heads']),Exchange(d,cfg['heads'])]) for _ in range(cfg['layers'])])
        self.pred=nn.ModuleList([nn.Linear(d,7) for _ in range(2)])
        self.desc=nn.ModuleList([nn.Linear(d,32) for _ in range(2)])
        for p in self.initial: nn.init.constant_(p.bias,-4.)
        for p in self.pred:
            nn.init.zeros_(p.bias);p.bias.data[0]=-4.;p.bias.data[3:5]=-3.5;p.bias.data[5:7]=-2.5

    def keys(self,score,valid,h,w):
        # Half local peaks + half spatially stratified candidates. No GT at inference.
        n=min(self.cfg['tokens'],h*w); m=n//2
        score=score.masked_fill(~valid,-1e4); local=score.reshape(-1,1,h,w)
        peak=local==F.max_pool2d(local,3,1,1)
        first=score.masked_fill(~peak.flatten(1),-1e4).topk(m,dim=1).indices
        # 4x4 cells, one candidate each; remaining slots use other high scores.
        g=grid(h,w,score).reshape(-1,2); cell=((g*4).long().clamp(0,3)*g.new_tensor([1,4]).long()).sum(-1)
        strat=torch.stack([score.masked_fill(cell[None]!=i,-1e4).argmax(1) for i in range(16)],1)[:,:n-m]
        inds=torch.cat((first,strat),1)
        if inds.shape[1]<n: inds=torch.cat((inds,score.topk(n-inds.shape[1],dim=1).indices),1)
        best=score.argmax(1,keepdim=True); return torch.where(valid.gather(1,inds),inds,best.expand_as(inds))

    def forward(self,r,t,rm,tm):
        h,w=r.shape[-2:]; g=grid(h,w,r).reshape(1,-1,2).expand(len(r),-1,-1)
        z=[]; init=[]; keys=[]; masks=[rm.flatten(1),tm.flatten(1)]
        for i,f in enumerate((r,t)):
            p=self.proj[i](f); a=self.initial[i](p).flatten(1).float(); init.append(a)
            z.append(p.flatten(2).transpose(1,2)+self.pos(g.to(p.dtype)))
            keys.append(self.keys(a.detach(),masks[i],h,w))
        for rblock,tblock in self.exchange:
            zr,zt=z; z=[rblock(zr,gather(zt,keys[1])),tblock(zt,gather(zr,keys[0]))]
        out=[]
        for i in range(2):
            p=self.pred[i](z[i]).float(); center=(g+p[:,:,1:3].tanh()*g.new_tensor([1/w,1/h])*1.5).clamp(0,1)
            wh=p[:,:,3:5].clamp(-8,1).exp().clamp(1/640,.95)
            sigma=(p[:,:,5:7].sigmoid()*.15+.001)
            out.append(dict(logit=p[:,:,0],initial=init[i],center=center,wh=wh,sigma=sigma,
                            desc=F.normalize(self.desc[i](z[i]).float(),dim=-1),valid=masks[i],grid=g,hw=(h,w)))
        return out

    def supervise(self,o,boxes,idx):
        b,n=o['logit'].shape; h,w=o['hw']; g=o['grid']; target=torch.zeros_like(o['logit']); reg=[]; desc=[]
        for i in range(b):
            bb=boxes[idx==i]
            for box in bb:
                delta=(g[i]-box[:2])*g.new_tensor([w,h]); dist=delta.square().sum(-1)
                j=dist.masked_fill(~o['valid'][i],1e9).argmin()
                t=torch.exp(-dist/(2*1.5**2)); t[j]=1.; target[i]=torch.maximum(target[i],t)
                e=(o['center'][i,j]-box[:2]).abs(); sig=o['sigma'][i,j]
                reg.append(10*F.smooth_l1_loss(o['center'][i,j],box[:2],beta=.02)+F.smooth_l1_loss(o['wh'][i,j].log(),box[2:].clamp_min(1e-4).log(),beta=.2)+.1*(e/sig+sig.log()).mean())
                desc.append((i,j))
        def focal(logits):
            p=logits.sigmoid(); l=-(target*(1-p).square()*F.logsigmoid(logits)+(1-target)*p.square()*F.logsigmoid(-logits))
            return (l*o['valid']).sum()/target.sum().clamp_min(1)
        zero=o['center'].sum()*0+o['wh'].sum()*0+o['sigma'].sum()*0
        return focal(o['logit'])+.5*focal(o['initial'])+(torch.stack(reg).mean() if reg else zero)

    def association_loss(self,r,t,batch):
        losses=[]
        for i in range(len(r['logit'])):
            rb=batch['rgb_semantic_bboxes'][batch['rgb_batch_idx']==i];tb=batch['tir_bboxes'][batch['tir_batch_idx']==i]
            if len(rb)!=1 or len(tb)!=1: continue
            for a,b,aa,bb in ((r,t,rb,tb),(t,r,tb,rb)):
                ia=((a['grid'][i]-aa[0,:2]).square().sum(-1)).masked_fill(~a['valid'][i],1e9).argmin()
                ib=((b['grid'][i]-bb[0,:2]).square().sum(-1)).masked_fill(~b['valid'][i],1e9).argmin()
                l=(b['desc'][i]@a['desc'][i,ia])/.1; l=l.masked_fill(~b['valid'][i],-1e4)
                losses.append(-F.log_softmax(l,dim=0)[ib])
        return torch.stack(losses).mean() if losses else (r['desc'].sum()+t['desc'].sum())*0

    def proposals(self,r,t,batch,epoch,training):
        """Return K RGB regions; TIR probabilities and predicted target sizes retained."""
        cfg=self.cfg;b,n=r['logit'].shape;h,w=batch['rgb_img'].shape[-2:]
        # Map dense RGB predicted sizes + localization uncertainty to high image.
        center=sem_to_high(batch,r['center']);wh=sem_to_high(batch,r['center'],r['wh']);sig=sem_to_high(batch,r['center'],r['sigma'])
        px=wh*wh.new_tensor([w,h]); sp=sig*sig.new_tensor([w,h]); L=torch.maximum(cfg['context']*px.amax(-1),px.amax(-1)+2*(cfg['uncertainty_margin']*sp.amax(-1)+cfg['margin_px']))
        L=L.clamp(cfg['min_crop'],min(cfg['max_crop'],h,w));extent=L[...,None]/L.new_tensor([w,h]);origin=(center-extent/2).clamp_min(0);origin=torch.minimum(origin,1-extent)
        score=r['logit'].sigmoid().masked_fill(~r['valid'],-1);chosen=[]; work=score.clone()
        for _ in range(cfg['topk']):
            j=work.argmax(1); chosen.append(j); o=gather(origin,j[:,None]);z=gather(extent,j[:,None]);rect=torch.cat((origin,origin+extent),-1)
            overlap=iou(rect,torch.cat((o,o+z),-1)); new=work.masked_fill(overlap>cfg['diverse_iou'],-2)
            new.scatter_(1,j[:,None],-2)
            # Preserve a second hypothesis even if every valid ROI overlaps.
            fallback=score.clone()
            for prev in chosen: fallback.scatter_(1,prev[:,None],-2)
            work=torch.where((new.amax(1)>-1)[:,None],new,fallback)
        ids=torch.stack(chosen,1); o=gather(origin,ids); z=gather(extent,ids); c=gather(center,ids); wp=gather(wh,ids)
        # All sampling parameters detached; explicit proposal losses train ACRI.
        o,z,c,wp=[x.detach().clone() for x in (o,z,c,wp)]; desc=gather(r['desc'],ids).detach().clone()
        assisted=torch.zeros(ids.shape,device=ids.device,dtype=torch.bool)
        prob=cfg['assist_prob']*max(0.,1-epoch/max(cfg['assist_epochs'],1)) if training else 0.
        if prob>0:
            for i in range(b):
                gt=batch['rgb_bboxes'][batch['rgb_batch_idx']==i]
                if len(gt)==1 and torch.rand((),device=o.device)<prob:
                    j=cfg['topk']-1; bb=gt[0]; side=(bb[2:]*bb.new_tensor([w,h])).amax(); side=(side*cfg['context']+2*cfg['margin_px']).clamp(cfg['min_crop'],min(cfg['max_crop'],h,w)); ex=side/bb.new_tensor([w,h]); cc=bb[:2]+(torch.rand(2,device=o.device)-.5)*ex*.2
                    z[i,j]=ex;o[i,j]=torch.minimum((cc-ex/2).clamp_min(0),1-ex);c[i,j]=bb[:2];wp[i,j]=bb[2:];assisted[i,j]=True
                    sem=batch['rgb_semantic_bboxes'][batch['rgb_batch_idx']==i][0,:2]; pos=((r['grid'][i]-sem).square().sum(-1)).argmin();desc[i,j]=r['desc'][i,pos].detach()
        anchor=((c-o)/z).clamp(.01,.99)
        # Dense association over complete TIR; conditional probability is never hard cropped.
        match=torch.einsum('bkd,bnd->bkn',desc,t['desc'].detach())/.15
        match=match+F.logsigmoid(t['logit'].detach())[:,None];match=match.masked_fill(~t['valid'][:,None],-1e4)
        prob=match.softmax(-1); tw=torch.einsum('bkn,bnd->bkd',prob,t['wh'].detach().clamp_min(1e-4).log()).exp()
        tc=torch.einsum('bkn,bnd->bkd',prob,t['center'].detach());ts=torch.einsum('bkn,bnd->bkd',prob,t['sigma'].detach())
        var=torch.einsum('bkn,bknd->bkd',prob,(t['center'].detach()[:,None]-tc[:,:,None]).square()); ts=(ts.square()+var).clamp_min(1e-6).sqrt()
        # Prediction-based scale prior, confidence fallback to crop/global ratio.
        raw=z*tw/wp.clamp_min(1e-4); conf=(prob*t['logit'].detach().sigmoid()[:,None]).sum(-1,keepdim=True)
        prior=(conf*raw.clamp(.04,1.5)+(1-conf)*z).clamp(.04,1.2)
        # Direct range supervision on the supervised dense GT locations, before detach.
        # Never executed during prediction; false/missing proposals are not rescued at test.
        range_terms=[]
        if training:
            for i in range(b):
                hi=batch['rgb_bboxes'][batch['rgb_batch_idx']==i]
                sem=batch['rgb_semantic_bboxes'][batch['rgb_batch_idx']==i]
                if len(hi)!=len(sem):raise ValueError('RGB high/semantic labels differ')
                for hb,sb in zip(hi,sem):
                    ix=((r['grid'][i]-sb[:2]).square().sum(-1)).masked_fill(~r['valid'][i],1e9).argmin()
                    rect=torch.cat((origin[i,ix],origin[i,ix]+extent[i,ix]))
                    range_terms.append(1-visible(box_edges(hb),rect)+.1*(L[i,ix]/cfg['max_crop']).square())
        range_loss=torch.stack(range_terms).mean() if range_terms else L.sum()*0
        return dict(range_loss=range_loss,origin=o,extent=z,anchor=anchor,prior=prior,tir_prob=prob,tir_center=tc,tir_sigma=ts,tir_search_extent=(cfg['context']*tw+2*cfg['uncertainty_margin']*ts).clamp(.02,1.),tir_target_wh=tw,assisted=assisted,score=r['logit'].sigmoid().gather(1,ids),pred_extent=gather(extent,ids))
