"""Training-only modality supervision for AGLP V2 NoCDGR, single target pairs.
Auxiliary inputs reproduce the same modality interventions as the fusion test.
Only the main pass updates shared neck/head running BN statistics.
"""
from contextlib import contextmanager
import math
import torch
from torch import nn
import torch.nn.functional as F
from .geometry import pair_gt, box_edges, visible, iou, sample


def enabled(cfg):
    return bool(cfg['loss'].get('mono_rgb',0.) or cfg['loss'].get('mono_tir',0.))


def validate(cfg):
    l=cfg['loss']; m=cfg['model']; a=m['acri']; t=cfg['train']
    for key in ('mono_rgb','mono_tir'):
        v=l.get(key,0.)
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0:raise ValueError(f'Invalid {key}')
    if not enabled(cfg):return
    if m['alga'].get('estimator')!='dmls_gtga_no_cdgr' or a['topk']!=2 or cfg['gradient']['det_to_geometry']!=0 or not all(m.get('ablation',{}).get(k,True) for k in ('use_acri','use_alga','use_reliability_fusion')):
        raise ValueError('MonoLoss requires full Top-2 NoCDGR model')
    for key,default in [('mono_min_iou',.35),('mono_min_target_valid',.8),('mono_min_background_valid',.5)]:
        v=l.get(key,default)
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1:raise ValueError(f'Invalid {key}')
    if not isinstance(t.get('mono_warmup',10),int) or t.get('mono_warmup',10)<0:raise ValueError('Invalid mono_warmup')


@contextmanager
def fixed_head_bn(detector):
    # Keep all parameters trainable, including BN affine, and Detect.training=True.
    # Only auxiliary head BN modules use running stats, without updating buffers.
    bns=[m for layer in list(detector.model)[detector.backbone_len:] for m in layer.modules() if isinstance(m,nn.modules.batchnorm._BatchNorm)]
    states=[m.training for m in bns]
    try:
        for m in bns:m.training=False
        yield
    finally:
        for m,state in zip(bns,states):m.training=state


@torch.no_grad()
def select_tir(batch,x,labels,min_visible,l):
    """Select entire ROIs, not individual labels. Reject ambiguous/bad alignments.
    Positive: one paired GT; both covered; mapped TIR/RGB clipped IoU good;
    true RGB label is in the actual valid TIR sampling support.
    Negative: both GT outside footprint, or both images truly empty.
    Never turn a partially visible or misregistered positive into background.
    """
    p,g=x['p'],x['g']; b,k=p['origin'].shape[:2]; n=b*k
    r,t,paired=pair_gt(batch)
    o=p['origin'].float();z=p['extent'].float();a=g['anchor'].detach().float().reshape(b,k,2)
    c=g['det_center'].detach().float().reshape(b,k,2);s=g['det_scale'].detach().float().reshape(b,k,2).clamp_min(1e-6)
    rb=box_edges(torch.cat(((r[:,None,:2]-o)/z,r[:,None,2:]/z),-1))
    tb=box_edges(torch.cat((a+(t[:,None,:2]-c)/s,t[:,None,2:]/s),-1))
    unit=rb.new_tensor([0,0,1,1]); rv=visible(rb,unit); tv=visible(tb,unit)
    rc=rb.clamp(0,1);tc=tb.clamp(0,1)
    ai=iou(rc,tc); finite=torch.isfinite(rb).all(-1)&torch.isfinite(tb).all(-1)&torch.isfinite(ai)
    # Sample a 3x3 lattice within each clipped box; reject padded target regions.
    v=x['valid'].detach().float(); axis=rb.new_tensor([1/6,1/2,5/6]); yy,xx=torch.meshgrid(axis,axis,indexing='ij'); uv=torch.stack((xx,yy),-1)
    def target_valid(box):
        q=box.reshape(n,4); points=q[:,:2,None,None].permute(0,2,3,1)+uv[None]*(q[:,2:]-q[:,:2])[:,None,None]
        return sample(v,points).mean((1,2,3)).reshape(b,k)
    valid_target=torch.minimum(target_valid(rc),target_valid(tc))
    label_count=torch.bincount(labels['rgb_batch_idx'].long().reshape(-1),minlength=n).reshape(b,k)
    pos=paired[:,None]&finite&(rv>=min_visible)&(tv>=min_visible)&(ai>=l.get('mono_min_iou',.35))&(valid_target>=l.get('mono_min_target_valid',.8))&(label_count==1)
    # No annotation in either modality is a true background frame. No assumed
    # negatives when exactly one modality has labels or there are multiple GTs.
    nr=torch.bincount(batch['rgb_batch_idx'].long().reshape(-1),minlength=b);nt=torch.bincount(batch['tir_batch_idx'].long().reshape(-1),minlength=b)
    outside=paired[:,None]&finite&(rv<=1e-6)&(tv<=1e-6)
    neg=(outside|((nr==0)&(nt==0))[:,None])&(label_count==0)&(v.mean((1,2,3)).reshape(b,k)>=l.get('mono_min_background_valid',.5))
    keep=(pos|neg).flatten(); ids=keep.nonzero(as_tuple=True)[0]
    # Remap packed ROI batch indices. Only select labels from retained ROIs.
    remap=torch.full((n,),-1,device=ids.device,dtype=torch.long);remap[ids]=torch.arange(len(ids),device=ids.device)
    idx=labels['rgb_batch_idx'].long().reshape(-1); newidx=remap[idx]; retain=newidx>=0
    out={'rgb_bboxes':labels['rgb_bboxes'][retain], 'rgb_cls':labels['rgb_cls'][retain], 'rgb_batch_idx':newidx[retain], 'rgb_img':labels['rgb_img'].index_select(0,ids), 'tir_img':labels['tir_img'].index_select(0,ids)}
    return ids,out,dict(mono_tir_pos=pos.sum().float(),mono_tir_neg=neg.sum().float(),mono_tir_keep_ratio=keep.float().mean(),mono_tir_align_iou=(ai.masked_fill(~pos,0).sum()/pos.sum().clamp_min(1)),mono_tir_rejected_rgb_positive=((label_count>0)&~pos).sum().float())


def auxiliary(net,batch,x,labels,det):
    l=net.cfg['loss']; warm=net.cfg['train'].get('mono_warmup',10)
    ramp=min(1.,(net.epoch+1)/max(1,warm)); d=net.detector
    zero=det.detach().new_zeros(()); lr=zero;lt=zero
    stat={k:zero for k in ('mono_tir_pos','mono_tir_neg','mono_tir_keep_ratio','mono_tir_align_iou','mono_tir_rejected_rgb_positive')}
    rf=x['mono_rgb_features']; tf=x['tir_aligned_features']; n=x['valid'].shape[0]
    with fixed_head_bn(d):
        if l.get('mono_rgb',0)>0:
            raw=d.forward_head(list(rf));loss,_=d.loss(labels,preds=raw);lr=loss.sum()/max(n,1)
        if l.get('mono_tir',0)>0:
            ids,sub,stat=select_tir(batch,x,labels,net.min_visible,l)
            if len(ids):
                # Match test intervention. No RGB feature leakage, no gradient to reliability gate.
                inputs=[None]*len(rf)
                for i,j in enumerate(d.fusion_indices):
                    f=tf[j].index_select(0,ids); mask=F.interpolate(x['valid'].detach().index_select(0,ids),size=f.shape[-2:],mode='area').to(f.dtype)
                    w=x['weights'][:,i].detach().index_select(0,ids).to(f.dtype)
                    inputs[j]=f*mask*w[:,None,None,None]
                for j,v in enumerate(rf):
                    if inputs[j] is None:inputs[j]=v.new_zeros((len(ids),*v.shape[1:])) if torch.is_tensor(v) else v
                raw=d.forward_head(inputs);loss,_=d.loss(sub,preds=raw)
                # Normalize by all proposed ROIs, not only selected positives,
                # so the auxiliary weight cannot explode on sparse valid subsets.
                lt=loss.sum()/max(n,1)
    wr=l.get('mono_rgb',0.)*ramp;wt=l.get('mono_tir',0.)*ramp
    weighted=wr*lr+wt*lt
    stat.update(mono_rgb=lr.detach(),mono_tir=lt.detach(),mono_rgb_weighted=(wr*lr).detach(),mono_tir_weighted=(wt*lt).detach(),mono_weighted=weighted.detach(),mono_ramp=zero.new_tensor(ramp))
    return weighted,stat
