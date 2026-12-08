"""ACRI training-only paired acquisition assistance; never invoked for validation."""
import torch
from .geometry import pair_gt


@torch.no_grad()
def paired_assist(p, query, thermal_field, batch):
    """Reuse the existing RGB ROI2 GT-assist mask, without adding new sampling.
    If exactly one valid RGB/TIR pair exists, give that already-assisted RGB
    proposal a corresponding thermal crop during the same early training phase.
    All other proposals use predicted correspondence. No extra GT use in eval.
    """
    r,t,ok=pair_gt(batch); mask=p['assisted']&ok[:,None]
    if not bool(mask.any()):return p,mask
    out=dict(p);center=t[:,None,:2].expand_as(p['tir_center']);wh=t[:,None,2:].expand_as(p['tir_target_wh'])
    scale=(p['extent']*wh/query.target_wh.clamp_min(1e-5)).clamp(.025,1.2)
    spread=(4*wh).clamp(.02,1.)
    d=(thermal_field.grid[:,None]-center[:,:,None])*center.new_tensor([thermal_field.hw[1],thermal_field.hw[0]])
    prob=(-d.square().sum(-1)/4.5).masked_fill(~thermal_field.valid[:,None],-1e4).softmax(-1)
    values=dict(tir_center=center,tir_target_wh=wh,tir_sigma=torch.zeros_like(wh),prior=scale,tir_search_extent=spread,tir_prob=prob,hyp_center=center[:,:,None].expand_as(p['hyp_center']),hyp_extent=spread[:,:,None].expand_as(p['hyp_extent']),hyp_scale=scale[:,:,None].expand_as(p['hyp_scale']),hyp_prob=torch.ones_like(p['hyp_prob'])/p['hyp_prob'].shape[-1])
    for key,v in values.items():
        sel=mask.reshape(*mask.shape,*([1]*(v.ndim-mask.ndim)));out[key]=torch.where(sel,v,p[key])
    return out,mask
