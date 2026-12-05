"""Single-scale local-to-global FFT + DMLS + target moments + CDGR.
All geometry is normalized pixel-edge coordinates (align_corners=False).
No fixed coarse query window, no scale enumeration, no multi-mode fine matching.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from .geometry import grid, sample
from .fft_corr import _fast_length


def init_dmls(module, channels):
    # Separate size-aware heatmaps: the inherited P3 query/P2 anchor losses
    # supervise fixed-width Gaussians, which are unsuitable for scale moments.
    module.moment_rgb = nn.Conv2d(channels, 1, 1)
    module.moment_tir = nn.Conv2d(channels, 1, 1)
    for head in (module.moment_rgb, module.moment_tir):
        nn.init.normal_(head.weight, std=.01)
        nn.init.constant_(head.bias, -4.)


def signed_fft_corr(source_fft, kernel, shape, hw):
    """kernel offset support [-(H-1),H-1] x [-(W-1),W-1].
    For candidate centers inside the HxW canvas, padding >=2H-1,2W-1
    excludes circular aliasing into all valid outputs. No phase correlation.
    """
    h,w=hw
    kf=torch.fft.rfft2(kernel.float(), s=shape)
    v=torch.fft.irfft2((source_fft*kf.conj()).sum(1), s=shape)
    return torch.roll(v,(h-1,w-1),(-2,-1))[...,:h,:w].contiguous()


def whole_roi_correlation(rr, tt, target_prob, a, scale, tm, k, cfg, owner=None):
    """One fixed *scale*, all geometrically valid ROI support per candidate.
    TIR spectrum computed once per image; chunk ROIs to bound scratch memory.
    """
    b,d,h,w=tt.shape; n=len(rr)
    if owner is None:assert n==b*k
    else:assert owner.shape==(n,)
    mask=tm.reshape(b,1,h,w).float(); shape=(_fast_length(2*h-1),_fast_length(2*w-1))
    tf=torch.fft.rfft2(tt*mask,s=shape); mf=torch.fft.rfft2(mask,s=shape)
    yy,xx=torch.meshgrid(torch.arange(1-h,h,device=rr.device,dtype=torch.float32),torch.arange(1-w,w,device=rr.device,dtype=torch.float32),indexing='ij')
    offsets=torch.stack((xx/w,yy/h),-1)
    chunk=max(1,int(cfg.get('fft_roi_chunk',2))); result=[]
    sigma=float(cfg.get('query_window_sigma',.20))
    for lo in range(0,n,chunk):
        hi=min(n,lo+chunk); ids=torch.arange(lo,hi,device=rr.device)//k if owner is None else owner[lo:hi]
        delta=offsets[None]/scale[lo:hi,None,None]
        q=a[lo:hi,None,None]+delta
        support=((q>=0)&(q<=1)).all(-1)[:,None].float()
        weight=support*torch.exp(-.5*delta.square().sum(-1)/sigma**2)[:,None]*(.15+.85*sample(target_prob[lo:hi],q))
        query=F.normalize(sample(rr[lo:hi],q),dim=1,eps=1e-4)*weight
        dot=signed_fft_corr(tf.index_select(0,ids),query,shape,(h,w))
        den=signed_fft_corr(mf.index_select(0,ids),weight,shape,(h,w)).clamp_min(0)
        nonempty=den>1e-5; dot=torch.where(nonempty,dot,torch.zeros_like(dot))
        ratio=den/weight.sum((1,2,3))[:,None,None].clamp_min(1e-6)
        sim=dot/den.clamp_min(1e-4)-cfg['border_penalty']*(1-ratio).clamp_min(0)
        result.append(sim)
    return torch.cat(result,0)


def moment_sigma(logit, center, window, valid, floor_cells):
    """Target-centered second moments over native feature grids."""
    n,_,h,w=logit.shape; gg=grid(h,w,logit)[None]
    delta=gg-center[:,None,None]
    win=torch.exp(-.5*(delta/window[:,None,None].clamp_min(1e-5)).square().sum(-1))
    v=valid.reshape(n,h,w).float()
    mass=logit[:,0].sigmoid().square()*win*v
    total=mass.sum((1,2),keepdim=True)
    fallback=win*v; fd=fallback.sum((1,2),keepdim=True)
    prob=torch.where(total>1e-8,mass/total.clamp_min(1e-8),fallback/fd.clamp_min(1e-8))
    var=(prob[...,None]*delta.square()).sum((1,2))
    # Clamp BEFORE sqrt to keep empty/degenerate grids finite in backward.
    floor=logit.new_tensor([floor_cells/w,floor_cells/h]).square()
    return torch.sqrt(torch.maximum(var,floor)),fd.reshape(n)>1e-8


def forward_dmls(self,r,t,p,tm,r2,t2,tm2,feedback):
    cfg=self.cfg; b,k=p['origin'].shape[:2]; n=b*k; a=p['anchor'].reshape(n,2).float(); h,w=t.shape[-2:]
    if r2 is None or t2 is None or tm2 is None: raise ValueError('DMLS-GTGA requires P2 and its TIR mask')
    if cfg.get('use_fft') is not True: raise ValueError('DMLS-GTGA requires use_fft=true')
    rr=F.normalize(self.rproj(r),dim=1,eps=1e-4); tt=F.normalize(self.tproj(t),dim=1,eps=1e-4)
    rr2=F.normalize(self.r2proj(r2),dim=1,eps=1e-4); tt2=F.normalize(self.t2proj(t2),dim=1,eps=1e-4)
    target=self.target(rr); target_prob=target.sigmoid(); ah=self.anchor_head(rr2)
    initial=p['prior'].reshape(n,2).float().clamp(.025,1.2)
    valid=tm[:,None].expand(b,k,h,w).reshape(n,1,h,w).float()
    tflat=tt[:,None].expand(b,k,-1,-1,-1).reshape(n,tt.shape[1],h,w)*valid
    corr=whole_roi_correlation(rr,tt,target_prob,a,initial,tm,k,cfg)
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
    h2,w2=tt2.shape[-2:]; d2=tt2.shape[1]; z2=rr.new_tensor([w2,h2]); v2=tm2[:,None].expand(b,k,h2,w2).reshape(n,1,h2,w2).float()
    t2flat=tt2[:,None].expand(b,k,-1,-1,-1).reshape(n,d2,h2,w2)*v2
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
    mr=self.moment_rgb(rr2); mt0=self.moment_tir(tt2); mt=mt0[:,None].expand(b,k,-1,-1,-1).reshape(n,1,h2,w2)
    frac=float(cfg.get('moment_window_fraction',.20)); floor=float(cfg.get('moment_floor_cells',.5)); win=initial.new_full(initial.shape,frac)
    sr,okr=moment_sigma(mr,a,win,torch.ones_like(mr),floor)
    st,okt=moment_sigma(mt,c2,win*initial,v2,floor)
    logratio=(st.log()-sr.log()-initial.log()).clamp(-math.log(cfg.get('moment_max_ratio',2.)),math.log(cfg.get('moment_max_ratio',2.)))
    base=(initial*torch.exp(float(cfg.get('moment_blend',.75))*logratio)).clamp(.025,1.5)
    base=torch.where((okr&okt)[:,None],base,initial)
    # Original center-conditioned CDGR residual and restricted detection feedback.
    v=torch.linspace(-.20,.20,11,device=r.device); yy,xx=torch.meshgrid(v,v,indexing='ij'); off=torch.stack((xx,yy),-1)[None]
    rp=sample(rr,a[:,None,None]+off); tp=sample(tflat,c2[:,None,None]+off*base[:,None,None]); mp=sample(target_prob,a[:,None,None]+off)
    ref_input=torch.cat((rp,tp,(rp-tp).abs(),mp),1); delta=self.refine(ref_input).float()
    refined=(c2+delta[:,:2].tanh()*cfg['max_center_px']/640).clamp(0,1)
    final=(base*torch.exp(delta[:,2:].tanh()*cfg['max_log_scale'])).clamp(.015,1.8)
    dd=self.refine(ref_input.detach()).float() if feedback>0 else delta.detach()
    dc=(c2.detach()+dd[:,:2].tanh()*cfg['max_center_px']/640).clamp(0,1)
    ds=(base.detach()*torch.exp(dd[:,2:].tanh()*cfg['max_log_scale'])).clamp(.015,1.8)
    dc=refined.detach()+feedback*(dc-dc.detach()); ds=final.detach()+feedback*(ds-ds.detach())
    best=logits.flatten(1).amax(1); other=valid[:,0].bool()&(dist>2*cfg['local_radius'])
    second=logits.masked_fill(~other,-1e4).flatten(1).amax(1); gap=torch.where(other.flatten(1).any(1),(best-second).clamp(0,20),torch.zeros_like(best))
    prob=logits.flatten(1).softmax(-1); ent=-(prob*prob.clamp_min(1e-12).log()).sum(-1)/math.log(max(h*w,2))
    qvalid=refined[:,None,None]+(grid(16,16,rr)[None]-a[:,None,None])*final[:,None,None]; vr=sample(valid,qvalid).mean((1,2,3)); ar=sample(ah.sigmoid(),a[:,None,None])[:,0,0,0]
    features=torch.stack((best.clamp(-20,20)/10,gap,ent,delta[:,:2].tanh().norm(dim=-1),delta[:,2:].tanh().norm(dim=-1),fine.flatten(1).amax(1),ar,vr),-1)
    quality=self.quality(features.detach()).squeeze(-1)
    return dict(logits=logits[:,None],coarse_center=coarse,coarse_scale=initial,p2_center=c2,p2_scale=initial,center=refined,scale=final,det_center=dc,det_scale=ds,scales=initial[:,None],query_target=target,valid=valid,anchor=a,anchor0=a,anchor_heat=ah,fine_logits=fl,fine_centers=fc,fine_scales=initial[:,None],fine_valid=fv,quality_logit=quality,moment_rgb=mr,moment_tir=mt,moment_valid=v2,moment_scale=base,moment_sigma_rgb=sr,moment_sigma_tir=st)


def moment_losses(g,diag,cfg):
    """Train size-aware heatmaps and directly supervise the pre-CDGR scale.
    Only unambiguous GT pairs covering the RGB ROI are used.
    """
    positive=diag['positive'].float()
    def avg(v): return (v*positive).sum()/positive.sum().clamp_min(1.)
    def heat(logit,box,valid):
        h,w=logit.shape[-2:]; gg=grid(h,w,logit)[None]; dims=gg.new_tensor([w,h]); sig=(box[:,2:]*dims/4).clamp_min(.5)
        # Bbox extent controls Gaussian spread; the floor reflects grid sampling.
        y=torch.exp(-.5*(((gg-box[:,None,None,:2])*dims)/sig[:,None,None]).square().sum(-1)); z=logit[:,0]; pp=z.sigmoid()
        focal=-(y*(1-pp).square()*F.logsigmoid(z)+(1-y)*pp.square()*F.logsigmoid(-z)); mask=valid[:,0].float()
        return avg((focal*mask).sum((1,2))/(y*mask).sum((1,2)).clamp_min(1.))
    r=heat(g['moment_rgb'],diag['gt_r'],torch.ones_like(g['moment_rgb'])); t=heat(g['moment_tir'],diag['gt_t'],g['moment_valid'])
    s=avg(F.smooth_l1_loss(g['moment_scale'].log(),diag['true_scale'].log(),reduction='none',beta=.2).mean(-1))
    return dict(moment_heat=(r+t)/2,moment_scale=s)
