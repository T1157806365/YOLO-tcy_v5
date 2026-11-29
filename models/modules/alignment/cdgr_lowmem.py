"""Memory-efficient implementation of original weighted translation correlation.
No parameters, BN, RNG or training objective changes. Opt-in via environment.
"""
from __future__ import annotations
import math
import os
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def backend():
    mode = os.environ.get('CDGR_ALIGN_BACKEND', 'legacy').strip().lower()
    if mode not in ('legacy', 'chunked', 'fft'):
        raise ValueError(f'Unsupported CDGR_ALIGN_BACKEND={mode!r}')
    return mode


def maybe_checkpoint(fn, *args, **kwargs):
    tensors = (*args, *kwargs.values())
    if torch.is_grad_enabled() and any(torch.is_tensor(x) and x.requires_grad for x in tensors):
        return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False, **kwargs)
    return fn(*args, **kwargs)


def _chunked_logits(ref, src, weight0, src_valid, radius):
    r = int(radius)
    _, _, h, w = src.shape
    sp = F.pad(src, (r,r,r,r), mode='replicate')
    vp = F.pad(src_valid, (r,r,r,r), mode='constant', value=0)
    chunk = int(os.environ.get('CDGR_ALIGN_CHUNK', str(2*r+1)))
    if chunk < 1:
        raise ValueError('CDGR_ALIGN_CHUNK must be >=1')
    offsets = [(dy,dx) for dy in range(-r,r+1) for dx in range(-r,r+1)]
    pieces=[]
    for i in range(0,len(offsets),chunk):
        offsets_i=tuple(offsets[i:i+chunk])
        # Bind this block permanently, including during backward recomputation.
        def block(a,b,weights,mask,offsets_i=offsets_i):
            shifted=torch.stack([b[:,:,r+dy:r+dy+h,r+dx:r+dx+w] for dy,dx in offsets_i],dim=2)
            valid=torch.stack([mask[:,:,r+dy:r+dy+h,r+dx:r+dx+w] for dy,dx in offsets_i],dim=2)
            corr=(a.unsqueeze(2)*shifted).sum(1)
            ww=(weights.unsqueeze(2)*valid)[:,0]
            return (corr*ww).sum((-2,-1))/ww.sum((-2,-1)).clamp_min(1e-6)
        pieces.append(maybe_checkpoint(block,ref,sp,weight0,vp))
    return torch.cat(pieces,dim=1)


def _fft_logits(ref,src,weight0,src_valid,ref_valid,radius):
    """Linear weighted cross-correlation with zero extension.
    Valid mask removes replicated border contributions in the legacy formula.
    FFT roundoff near zero denominators triggers the exact chunked fallback.
    """
    r=int(radius); h,w=src.shape[-2:]
    # Padding to H+r,W+r is sufficient for all requested +/-r shifts.
    fh=1 << (max(h+r,1)-1).bit_length()
    fw=1 << (max(w+r,1)-1).bit_length()
    shape=(fh,fw)
    # Positive displacement d gives sum_x a[x]*b[x+d].
    yy=torch.arange(-r,r+1,device=src.device).remainder(fh)
    xx=torch.arange(-r,r+1,device=src.device).remainder(fw)
    def extract(x):
        return x.index_select(-2,yy).index_select(-1,xx).flatten(1)
    with torch.autocast(device_type=src.device.type,enabled=False):
        a=torch.fft.rfft2(ref.float()*weight0.float(),s=shape)
        b=torch.fft.rfft2(src.float()*src_valid.float(),s=shape)
        num=extract(torch.fft.irfft2((a.conj()*b).sum(1),s=shape))
        da=torch.fft.rfft2(weight0[:,0].float(),s=shape)
        db=torch.fft.rfft2(src_valid[:,0].float(),s=shape)
        den=extract(torch.fft.irfft2(da.conj()*db,s=shape))
        # If denominator is close to numerical noise, avoid division by it.
        # Determine geometric non-overlap independently of trainable weights.
        threshold=(weight0.detach().sum((-3,-2,-1))[:,None]*2e-6).clamp_min(2e-6)
        near=den.detach()<=threshold
        if bool(near.any()):
            with torch.no_grad():
                ma=torch.fft.rfft2(ref_valid[:,0].float(),s=shape)
                mb=torch.fft.rfft2(src_valid[:,0].float(),s=shape)
                overlap=extract(torch.fft.irfft2(ma.conj()*mb,s=shape)).round()>0
            if bool((near & overlap).any()):
                return _chunked_logits(ref,src,weight0,src_valid,r)
            # Original sum and its derivatives are zero for no geometric overlap.
            num=torch.where(overlap,num,torch.zeros_like(num))
            den=torch.where(overlap,den,torch.zeros_like(den))
        return num/den.clamp_min(1e-6)


def correlation_translation(reference,source,weight_map,radius,temperature,
                            reference_valid_mask=None,source_valid_mask=None,*,resize_mask,mode):
    r=int(radius)
    if reference.shape[-2:]!=source.shape[-2:]:
        source=F.interpolate(source,reference.shape[-2:],mode='bilinear',align_corners=False)
    ref=F.normalize(reference.float(),p=2,dim=1,eps=1e-6)
    src=F.normalize(source.float(),p=2,dim=1,eps=1e-6)
    ref_valid=resize_mask(reference_valid_mask,ref).float()
    src_valid=resize_mask(source_valid_mask,src).float()
    weight0=weight_map.float().clamp_min(0)
    if weight0.shape[-2:]!=ref.shape[-2:]:
        weight0=F.interpolate(weight0,ref.shape[-2:],mode='bilinear',align_corners=False)
    weight0=weight0*ref_valid
    if mode=='chunked':
        logits=_chunked_logits(ref,src,weight0,src_valid,r)
    elif mode=='fft':
        logits=_fft_logits(ref,src,weight0,src_valid,ref_valid,r)
    else:
        raise ValueError(mode)
    # Same probability/confidence/offset readout and ordering as original.
    prob=torch.softmax(logits/max(float(temperature),1e-4),dim=1)
    disp=torch.tensor([(float(dx),float(dy)) for dy in range(-r,r+1) for dx in range(-r,r+1)],device=prob.device,dtype=prob.dtype)
    expected=prob@disp
    k=int(prob.shape[1]); maxp=prob.max(1,keepdim=True).values; uniform=1.0/max(k,1)
    confidence=((maxp-uniform)/max(1.0-uniform,1e-6)).clamp(0,1)
    return expected.view(-1,2,1,1),confidence.view(-1,1,1,1),prob,logits
