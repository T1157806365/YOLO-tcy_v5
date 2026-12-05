"""Public region/semantic interface and original parameter-free TIR prior.
No ACRI dependency, no trainable parameters. All prior math is the legacy V2 math.
"""
import torch
import torch.nn.functional as F

def _gather(x, idx):
    return x.gather(1,idx[...,None].expand(-1,-1,x.shape[-1]))

def build_prior(region, query, t, settings, thermal_seed=None, seed_bias=1.):
    """Exact extraction of the old ACRI prior block; independent public inputs.
    Caller uses the same FP32 autocast-disabled scope as legacy V2.
    The prior is detached, exactly as before. GT is never read here.
    """
    z=region.extent; desc=query.descriptor; wp=query.target_wh
    cfg=settings
    match=torch.einsum('bkd,bnd->bkn',desc,t.desc.detach())/.15+F.logsigmoid(t.logit.detach())[:,None]+.5*F.logsigmoid(t.quality.detach())[:,None]
    if thermal_seed is not None:
        hh,ww=t.hw;sg=_gather(t.grid,thermal_seed.clamp_min(0));delta=(t.grid[:,None]-sg[:,:,None])*t.grid.new_tensor([ww,hh]);bonus=torch.exp(-.5*delta.square().sum(-1)/max(settings.peak_radius,1)**2);match=match+seed_bias*bonus*(thermal_seed>=0)[...,None]
    match=match.masked_fill(~t.valid[:,None],-1e4);work=match.clone();hh,ww=t.hw;g=t.grid;hc=[];hw=[];he=[];hp=[]
    for _ in range(cfg.hypotheses):
        idx=work.argmax(-1);peak=_gather(g,idx);dist=(g[:,None]-peak[:,:,None]).abs()*g.new_tensor([ww,hh]);local=(dist.amax(-1)<=cfg.peak_radius)&t.valid[:,None];p=match.masked_fill(~local,-1e4).softmax(-1)
        hc.append(torch.einsum('bkn,bnd->bkd',p,t.center.detach()));hw.append(torch.einsum('bkn,bnd->bkd',p,t.wh.detach().clamp_min(1e-5).log()).exp());he.append(torch.einsum('bkn,bnd->bkd',p,t.sigma.detach()));hp.append(match.gather(-1,idx[...,None]).squeeze(-1));work=work.masked_fill(dist.amax(-1)<=cfg.peak_radius*2,-1e4)
    hc=torch.stack(hc,2);hw=torch.stack(hw,2);he=torch.stack(he,2);hp=torch.stack(hp,2).softmax(-1)
    spread=(cfg.context*hw+2*cfg.uncertainty_margin*he).clamp(.02,1.);tc=hc[:,:,0];tw=hw[:,:,0];ts=he[:,:,0];scales=(z[:,:,None]*hw/wp[:,:,None].clamp_min(1e-5)).clamp(.025,1.5)
    conf=t.logit.detach().sigmoid().amax(-1)[:,None,None];prior=(conf*scales[:,:,0]+(1-conf)*z).clamp(.025,1.2)
    prob=match.softmax(-1)
    return dict(prior=prior,tir_prob=prob,tir_center=tc,tir_sigma=ts,tir_search_extent=spread[:,:,0],tir_target_wh=tw,hyp_center=hc,hyp_extent=spread,hyp_scale=scales,hyp_prob=hp)


@torch.no_grad()
def build_fixed_prior(region, rgb_wh, t):
    """ALGA-only fallback: independent thermal target response (single target dataset)."""
    z=region.extent; b,k,_=z.shape
    tl=t['logit'].masked_fill(~t['valid'],-1e4); ti=tl.argmax(1,keepdim=True)
    tc=_gather(t['center'],ti).expand(-1,k,-1); tw=_gather(t['wh'],ti).expand(-1,k,-1)
    scales=(z*tw/rgb_wh.clamp_min(1e-5)).clamp(.025,1.5)
    conf=tl.sigmoid().amax(-1)[:,None,None]; prior=(conf*scales+(1-conf)*z).clamp(.025,1.2)
    spread=(4*tw).clamp(.02,1.); tp=tl.softmax(-1)[:,None].expand(-1,k,-1)
    return dict(prior=prior,tir_prob=tp,tir_center=tc,tir_sigma=torch.zeros_like(tc),tir_search_extent=spread,tir_target_wh=tw,hyp_center=tc[:,:,None],hyp_extent=spread[:,:,None],hyp_scale=scales[:,:,None],hyp_prob=tc.new_ones(b,k,1))


def identity_diagnostics(region):
    """Shape-compatible placeholders for legacy diagnostics; NOT a learned prior."""
    z=region.extent; c=region.origin+region.anchor*z; b,k,_=z.shape
    return dict(prior=z,tir_prob=z.new_zeros(b,k,1),tir_center=c,tir_sigma=torch.zeros_like(c),tir_search_extent=z,tir_target_wh=z,hyp_center=c[:,:,None],hyp_extent=z[:,:,None],hyp_scale=z[:,:,None],hyp_prob=z.new_ones(b,k,1))
