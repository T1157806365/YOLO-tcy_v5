"""ALGA sees fixed acquired regions only. All transforms here are local TIR edge coordinates."""
import torch
from .geometry import grid, sample, pair_gt, visible, box_edges
from .alignment_prior import build_fixed_prior
from .region_interface import RegionGeometry


def local_prior(p, so, sz, hw, mask):
    b,k=p['origin'].shape[:2]; n=b*k
    o=so.reshape(n,1,2); z=sz.reshape(n,1,2)
    def flat(x): return x.flatten(0,1).unsqueeze(1)
    g=grid(*mask.shape[-2:],so)[None]
    prob=sample(p['tir_prob'].reshape(n,1,*hw),o[:,None]+g*z[:,None])[:,0]
    prob=prob*mask.float(); prob=prob/prob.sum((1,2),keepdim=True).clamp_min(1e-12)
    out={key:flat(p[key]) for key in ('origin','extent','anchor')}
    out.update(prior=(flat(p['prior'])/z).clamp(.025,1.2),tir_prob=prob.flatten(1)[:,None],tir_center=((flat(p['tir_center'])-o)/z).clamp(0,1),hyp_center=((flat(p['hyp_center'])-o[:,:,None])/z[:,:,None]).clamp(0,1),hyp_extent=(flat(p['hyp_extent'])/z[:,:,None]).clamp(.02,2.),hyp_prob=flat(p['hyp_prob']))
    return out


def full_prior(rgb_observation,tir_observation,geometry):
    """Alignment-only heads predict anchor and size; never generate a crop."""
    r=rgb_observation; ids=r['logit'].masked_fill(~r['valid'],-1e4).argmax(1)
    idx=torch.arange(len(ids),device=ids.device)
    anchor=r['center'][idx,ids][:,None].detach().clamp(.01,.99)
    region=RegionGeometry(geometry.origin,geometry.extent,anchor)
    return {**region.as_dict(),**build_fixed_prior(region,r['wh'][idx,ids][:,None].detach(),tir_observation)}


def global_geometry(g,so,sz):
    """Only export global-coordinate diagnostic geometry, never change acquisition."""
    out=dict(g)
    for key in ('center','det_center','coarse_center','p2_center'):out[key]=so+g[key]*sz
    for key in ('scale','det_scale','coarse_scale','p2_scale','moment_scale'):
        if key in g:out[key]=g[key]*sz
    return out


def supervision_batch(batch,p,so,sz,min_visible):
    """Replicate unambiguous GT pairs; map TIR GT to the frozen crop coordinate.
    Uncovered thermal targets do not train matching/moments to hallucinate a match.
    Return an explicit missed-pair mask for the quality head.
    """
    b,k=p['origin'].shape[:2]; n=b*k
    r,t,ok=pair_gt(batch);r=r.repeat_interleave(k,0);t=t.repeat_interleave(k,0);ok=ok.repeat_interleave(k)
    ro=p['origin'].reshape(n,2);rz=p['extent'].reshape(n,2)
    tc=torch.cat(((t[:,:2]-so)/sz,t[:,2:]/sz),1)
    unit=so.new_tensor([0,0,1,1]); rc=torch.cat(((r[:,:2]-ro)/rz,r[:,2:]/rz),1)
    rcovered=(visible(box_edges(rc),unit)>=min_visible)&((rc[:,:2]>=0)&(rc[:,:2]<=1)).all(1)
    tcovered=(visible(box_edges(tc),unit)>=min_visible)&((tc[:,:2]>=0)&(tc[:,:2]<=1)).all(1)
    keep=ok&rcovered&tcovered;ids=torch.arange(n,device=so.device)[keep]
    return dict(rgb_img=range(n),rgb_bboxes=r[keep],tir_bboxes=tc[keep],rgb_batch_idx=ids,tir_batch_idx=ids),ok&rcovered&~tcovered
