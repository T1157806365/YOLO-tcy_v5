"""ACRI thermal raw-image acquisition or optional shallow reuse (fixed Top-2).
Geometry coordinates are normalized pixel edges of the original TIR letterbox.
No GT, no learned extra parameters, no DUARS. ALGA operates only on the final ACRI crop.
"""
import torch
from torch import nn
from .geometry import grid, sample, source_mask, square_context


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
    """Called in ACRI before ALGA. Associated TIR prior -> actual image or feature crop."""
    a=m['acri']
    o,z=square(p['tir_center'],p['prior'],p['anchor'],batch,p,m)
    if not a.get('use_adaptive_scale',True):
        # Keep the predicted square center; replace only its side length.
        h,w=batch['tir_img'].shape[-2:];dims=p['tir_center'].new_tensor([w,h]);side=min(float(a.get('fixed_tir_crop',224)),h,w)
        mid=o+z/2;z=(dims.new_full((1,1,1),side)/dims).expand_as(p['tir_center']);o=mid-z/2
    # Conservative padding, without moving the predicted window center.
    mid=o+z/2;z=z*(opts['prior_expand'] if a.get('use_adaptive_scale',True) else 1.);o=mid-z/2
    feat_mask=source_mask(batch,'tir',feature)[:,None].to(feature.dtype)
    source=feature*feat_mask
    patch=crop_packed(source,o,z,out_side)
    return dict(origin=o,extent=z,patch=patch)

