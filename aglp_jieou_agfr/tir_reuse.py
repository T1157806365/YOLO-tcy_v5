"""ACRI thermal acquisition and shared shallow backbone reuse (fixed Top-2).
Geometry coordinates are normalized pixel edges of the original TIR letterbox.
No GT, no learned extra parameters, no DUARS. ALGA continues full-image search.
"""
import torch
from torch import nn
from .geometry import grid, sample, source_mask, square_context


def settings(cfg):
    m=cfg['model']; a=m.get('tir_reuse',{})
    if not (m.get('ablation',{}).get('use_acri',True) and m.get('ablation',{}).get('use_alga',True) and m.get('fusion')=='reliability' and m.get('tir_square_context') and cfg.get('decoupling',{}).get('enabled',True)):
        raise ValueError('AGFR requires original full ACRI+ALGA+RF and square acquisition')
    if m['acri']['topk']!=2:raise ValueError('AGFR keeps fixed Top-2')
    level=a.get('level','p1');early=a.get('early_crop',True)
    if level not in ('p1','p2') or type(early) is not bool:raise ValueError('tir_reuse.level p1/p2; early_crop boolean')
    context=float(a.get('prior_expand',1.25));ratio=float(a.get('max_side_ratio',1.5));margin=float(a.get('guard_px',2.))
    if not (1<=context<=2 and 1<=ratio<=3 and 0<=margin<=16):raise ValueError('Invalid TIR acquisition guard parameters')
    return dict(level=level,early_crop=early,prior_expand=context,max_side_ratio=ratio,guard_px=margin)


def _refs(layer,i):
    f=getattr(layer,'f',-1)
    if isinstance(f,int):f=[f]
    return [i+j if j<0 else j for j in f]


def remove_local_prefix(detector,cut):
    """Remove only local TIR prefix parameters, preserving YOLO layer indices.
    Validate the suffix has no dependencies on discarded prefix activations.
    """
    layers=detector.tir_backbone
    if not isinstance(layers,nn.ModuleList) or not 0<=cut<len(layers)-1:raise ValueError('Unexpected TIR backbone layout')
    for i in range(cut+1,len(layers)):
        if any(j<cut or j>=i for j in _refs(layers[i],i)):
            raise ValueError(f'TIR tail layer {i} requires discarded prefix; try p1')
    removed=sum(p.numel() for layer in layers[:cut+1] for p in layer.parameters())
    for i in range(cut+1):layers[i]=nn.Identity()
    return removed


def tail_forward(layers,cut,feature):
    out=[None]*cut+[feature]
    for i in range(cut+1,len(layers)):
        layer=layers[i];refs=_refs(layer,i);f=getattr(layer,'f',-1)
        arg=out[refs[0]] if isinstance(f,int) else [out[j] for j in refs]
        if arg is None or isinstance(arg,list) and any(x is None for x in arg):raise RuntimeError('Invalid TIR tail dependency')
        out.append(layer(arg))
    return out


def square(center,scale,anchor,batch,p,m):
    b,k=p['origin'].shape[:2]
    return square_context(center.reshape(b,k,2),scale.reshape(b,k,2),anchor.reshape(b,k,2),batch['tir_img'].shape[-2:],p['origin']+p['extent']/2,m.get('tir_duplicate_iou',.85),m.get('tir_context_fraction',.20),m.get('tir_min_context_px',12.))


def crop_packed(feat,origin,extent,out_side):
    b,k=origin.shape[:2];u=grid(out_side,out_side,feat)[None,None]
    q=origin[:,:,None,None]+u*extent[:,:,None,None]
    x=sample(feat,q.reshape(b,k*out_side,out_side,2))
    return x.reshape(b,feat.shape[1],k,out_side,out_side).permute(0,2,1,3,4).reshape(b*k,feat.shape[1],out_side,out_side).to(feat.dtype)


def acquire(feature,p,batch,m,opts,out_side):
    """Called in ACRI before ALGA. Associated TIR prior -> actual feature crop."""
    o,z=square(p['tir_center'],p['prior'],p['anchor'],batch,p,m)
    # Conservative padding, without moving the predicted window center.
    mid=o+z/2;z=z*opts['prior_expand'];o=mid-z/2
    feat_mask=source_mask(batch,'tir',feature)[:,None].to(feature.dtype)
    source=feature*feat_mask
    patch=crop_packed(source,o,z,out_side) if opts['early_crop'] else None
    return dict(origin=o,extent=z,patch=patch,source=source)


def resolve(acq,g,p,batch,m,opts,out_side):
    """Reuse actual ACRI crop if it contains original ALGA acquisition square.
    Otherwise crop only rejected ROIs from the same cached feature map.
    The ALGA affine transform itself never changes. No local stem recomputation.
    """
    b,k=p['origin'].shape[:2]
    fo,fz=square(g['det_center'],g['det_scale'],g['anchor'].detach(),batch,p,m)
    ao,az=acq['origin'],acq['extent'];dims=ao.new_tensor([batch['tir_img'].shape[-1],batch['tir_img'].shape[-2]])
    margin=opts['guard_px']/dims
    accept=((ao<=fo-margin+1e-6)&(ao+az>=fo+fz+margin-1e-6)).all(-1)
    accept=accept & ((az/fz.clamp_min(1e-6)).amax(-1)<=opts['max_side_ratio'])
    if acq['patch'] is None:accept=torch.zeros_like(accept)
    so=torch.where(accept[...,None],ao,fo);sz=torch.where(accept[...,None],az,fz)
    if acq['patch'] is None:
        patch=crop_packed(acq['source'],fo,fz,out_side)
    else:
        patch=acq['patch'];reject=(~accept).flatten().nonzero(as_tuple=True)[0]
        # Bounded batches avoid materializing all B*K whole shallow maps.
        if reject.numel():
            u=grid(out_side,out_side,patch)[None];flat_o=fo.flatten(0,1);flat_z=fz.flatten(0,1)
            pieces=[]
            for ids in reject.split(4):
                coords=flat_o[ids,None,None]+u*flat_z[ids,None,None]
                pieces.append(sample(acq['source'].index_select(0,ids//k),coords).to(patch.dtype))
            patch=patch.index_copy(0,reject,torch.cat(pieces,0))
    return patch,so.flatten(0,1),sz.flatten(0,1),accept.flatten()
