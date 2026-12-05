"""DMLS + GTGA only. No CDGR module, residual prediction or coordinate feedback."""
import math
import torch
import torch.nn.functional as F
from .geometry import grid, sample
from .alga_dmls import whole_roi_correlation, moment_sigma

def forward_no_cdgr(self,r,t,p,tm,r2,t2,tm2,feedback):
    cfg=self.cfg; b,k=p['origin'].shape[:2]; n=b*k; a=p['anchor'].reshape(n,2).float(); h,w=t.shape[-2:]
    if r2 is None or t2 is None or tm2 is None: raise ValueError('DMLS-GTGA requires P2 and its TIR mask')
    if cfg.get('use_fft') is not True: raise ValueError('DMLS-GTGA requires use_fft=true')
    rr=F.normalize(self.rproj(r),dim=1,eps=1e-4); tt=F.normalize(self.tproj(t),dim=1,eps=1e-4)
    rr2=F.normalize(self.r2proj(r2),dim=1,eps=1e-4); tt2=F.normalize(self.t2proj(t2),dim=1,eps=1e-4)
    target=self.target(rr); target_prob=target.sigmoid(); ah=self.anchor_head(rr2)
    initial=p['prior'].reshape(n,2).float().clamp(.025,1.2)
    owner=p.get('roi_owner');valid=tm[:,None].expand(b,k,h,w).reshape(n,1,h,w).float() if owner is None else tm.index_select(0,owner)[:,None].float()
    corr=whole_roi_correlation(rr,tt,target_prob,a,initial,tm,k,cfg,owner=owner)
    gg=grid(h,w,rr); prior=p['tir_prob'].reshape(n,h,w).float()
    hc=p['hyp_center'].flatten(0,1); he=p['hyp_extent'].flatten(0,1)/2; hp=p['hyp_prob'].flatten(0,1)
    spatial=torch.exp(-.5*((gg[None,None]-hc[:,:,None,None])/he[:,:,None,None].clamp_min(.02)).square().sum(-1))
    mix=(hp[:,:,None,None]*spatial).sum(1)
    prior=.02+.48*prior/prior.amax((1,2),keepdim=True).clamp_min(1e-8)+.5*mix
    logits=(corr/cfg['temperature']+cfg['prior_weight']*prior.log()).masked_fill(~valid[:,0].bool(),-1e4)
    # One dominant basin, not five independently retained hypotheses.
    peak=logits.detach().flatten(1).argmax(1); pc=gg.reshape(-1,2)[peak]
    dist=((gg[None]-pc[:,None,None])*gg.new_tensor([w,h])).abs().amax(-1)
    basin=(dist<=cfg['local_radius']+1e-4)&valid[:,0].bool()
    local=logits.masked_fill(~basin,-1e4).flatten(1).softmax(-1).reshape(n,h,w)
    coarse=(local[...,None]*gg[None]).sum((1,2))
    coarse=torch.where(basin.flatten(1).any(1)[:,None],coarse,p['tir_center'].reshape(n,2).float().clamp(0,1))
    # P2 local search: 1 x 81 positions, 7x7 support, fixed initial scale.
    h2,w2=tt2.shape[-2:]; d2=tt2.shape[1]; z2=rr.new_tensor([w2,h2]); v2=tm2[:,None].expand(b,k,h2,w2).reshape(n,1,h2,w2).float() if owner is None else tm2.index_select(0,owner)[:,None].float()
    t2flat=(tt2[:,None].expand(b,k,-1,-1,-1).reshape(n,d2,h2,w2) if owner is None else tt2.index_select(0,owner))*v2
    rv=torch.arange(-cfg['p2_radius'],cfg['p2_radius']+1,device=r.device,dtype=torch.float32); fy,fx=torch.meshgrid(rv,rv,indexing='ij'); fo=torch.stack((fx,fy),-1).reshape(-1,2)/z2
    rad=int(cfg['p2_kernel_radius']); pv=torch.arange(-rad,rad+1,device=r.device,dtype=torch.float32); py,px=torch.meshgrid(pv,pv,indexing='ij'); off=torch.stack((px,py),-1).reshape(-1,2); ks=len(off)
    fc=coarse[:,None,None]+fo[None,None]; l=fc.shape[2]; rq=a[:,None,None]+off[None,None]/z2/initial[:,None,None]
    rk=F.normalize(sample(rr2,rq),dim=1,eps=1e-4)
    wg=torch.exp(-off.square().sum(-1)/(2*max(rad/2,1)**2))[None,None]*((rq>=0)&(rq<=1)).all(-1)*(.15+.85*sample(ah.sigmoid(),rq)[:,0])
    tq=(fc[:,:,:,None]+off[None,None,None]/z2).reshape(n,l,ks,2)
    tk=sample(t2flat,tq).reshape(n,d2,1,l,ks); vv=sample(v2,tq).reshape(n,1,l,ks)
    fine=(tk*rk[:,:,:,None,:]*wg[:,None,:,None,:]).sum((1,4))/(vv*wg[:,:,None]).sum(-1).clamp_min(1e-4)
    fv=sample(v2,fc)[:,0]>.5; fl=(cfg['p2_weight']*fine/cfg['temperature']).masked_fill(~fv,-1e4)
    fp=fl[:,0].softmax(-1); c2=(fc[:,0]*fp[...,None]).sum(1).clamp(0,1)
    c2=torch.where(fv.flatten(1).any(1)[:,None],c2,coarse)
    # GTGA: estimate scale independently from size-aware P2 response moments.
    mr=self.moment_rgb(rr2); mt0=self.moment_tir(tt2); mt=mt0[:,None].expand(b,k,-1,-1,-1).reshape(n,1,h2,w2) if owner is None else mt0.index_select(0,owner)
    frac=float(cfg.get('moment_window_fraction',.20)); floor=float(cfg.get('moment_floor_cells',.5)); win=initial.new_full(initial.shape,frac)
    sr,okr=moment_sigma(mr,a,win,torch.ones_like(mr),floor)
    st,okt=moment_sigma(mt,c2,win*initial,v2,floor)
    logratio=(st.log()-sr.log()-initial.log()).clamp(-math.log(cfg.get('moment_max_ratio',2.)),math.log(cfg.get('moment_max_ratio',2.)))
    base=(initial*torch.exp(float(cfg.get('moment_blend',.75))*logratio)).clamp(.025,1.5)
    base=torch.where((okr&okt)[:,None],base,initial)
    # Final geometry is exactly P2 center + GTGA scale. No residual head.
    refined,final=c2,base
    # Preserve the original detached detection-coordinate interface; no feedback.
    dc,ds=refined.detach(),final.detach()
    best=logits.flatten(1).amax(1); other=valid[:,0].bool()&(dist>2*cfg['local_radius'])
    second=logits.masked_fill(~other,-1e4).flatten(1).amax(1); gap=torch.where(other.flatten(1).any(1),(best-second).clamp(0,20),torch.zeros_like(best))
    prob=logits.flatten(1).softmax(-1); ent=-(prob*prob.clamp_min(1e-12).log()).sum(-1)/math.log(max(h*w,2))
    qvalid=refined[:,None,None]+(grid(16,16,rr)[None]-a[:,None,None])*final[:,None,None]; vr=sample(valid,qvalid).mean((1,2,3)); ar=sample(ah.sigmoid(),a[:,None,None])[:,0,0,0]
    features=torch.stack((best.clamp(-20,20)/10,gap,ent,((c2-coarse)*z2).norm(dim=-1)/max(float(cfg['p2_radius']),1.),(base.log()-initial.log()).norm(dim=-1),fine.flatten(1).amax(1),ar,vr),-1)
    quality=self.quality(features.detach()).squeeze(-1)
    return dict(logits=logits[:,None],coarse_center=coarse,coarse_scale=initial,p2_center=c2,p2_scale=initial,center=refined,scale=final,det_center=dc,det_scale=ds,scales=initial[:,None],query_target=target,valid=valid,anchor=a,anchor0=a,anchor_heat=ah,fine_logits=fl,fine_centers=fc,fine_scales=initial[:,None],fine_valid=fv,quality_logit=quality,moment_rgb=mr,moment_tir=mt,moment_valid=v2,moment_scale=base,moment_sigma_rgb=sr,moment_sigma_tir=st)

