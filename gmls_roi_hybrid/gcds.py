"""Training-only global correlation distribution supervision for CDGR/DMLS."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F


def correlation_distribution_loss(batch, info, *, radius, local_radius, temperature, sigma):
    """Use exactly the original CDGR GT offset convention: TIR minus RGB.
    Only unique 1:1 pairs in search range are supervised. No GT at inference.
    Returns a differentiable mean KL loss and detached batch diagnostics.
    """
    r=int(radius); lr=int(local_radius); side=2*r+1
    if r<1 or lr<0 or not math.isfinite(float(sigma)) or sigma<=0 or not math.isfinite(float(temperature)) or temperature<=0:
        raise ValueError('Invalid GCDS radius/local_radius/sigma/temperature')
    scale=info['reference_scale']; dbg=info['scale_debug']; dbg=dbg[scale] if scale in dbg else dbg[str(scale)]
    logits=dbg['coarse_score_logits'].float()
    b,_,h,w=dbg['rgb_target_logits'].shape
    if logits.shape!=(b,side*side):
        raise RuntimeError(f'GCDS logits {tuple(logits.shape)} != {(b,side*side)}')
    with torch.autocast(device_type=logits.device.type,enabled=False):
        with torch.no_grad():
            rb=batch['rgb_semantic_bboxes'].detach().float().reshape(-1,4)
            tb=batch['tir_bboxes'].detach().float().reshape(-1,4)
            ri=batch['rgb_batch_idx'].long().reshape(-1); ti=batch['tir_batch_idx'].long().reshape(-1)
            rc=torch.bincount(ri,minlength=b); tc=torch.bincount(ti,minlength=b)
            unique=(rc==1)&(tc==1)
            # Index-add is avoided to keep deterministic CUDA mode compatible.
            # Each eligible image has exactly one annotation per modality.
            ids=[]; offsets=[]; pair_count=0; outside=0
            for i in unique.nonzero(as_tuple=True)[0].tolist():
                rr=rb[ri==i][0]; tt=tb[ti==i][0]
                if not bool(torch.isfinite(rr).all() & torch.isfinite(tt).all()): continue
                if not bool((rr[2:]>0).all() & (tt[2:]>0).all()): continue
                if not bool(((rr[:2]>=0)&(rr[:2]<=1)&(tt[:2]>=0)&(tt[:2]<=1)).all()): continue
                pair_count+=1
                d=(tt[:2]-rr[:2])*logits.new_tensor([max(w-1,1),max(h-1,1)])
                if bool((d.abs()>r).any()):
                    outside+=1; continue
                ids.append(i); offsets.append(d)
        z=logits.sum()*0.0
        stats=dict(gcds_pairs=float(len(ids)),gcds_unique_pairs=float(pair_count),gcds_out_of_range=float(outside),
                   gcds_in_range_fraction=float(len(ids))/max(pair_count,1),gcds_peak_error_px=z.detach(),
                   gcds_basin_hit=z.detach(),gcds_target_mass_r2=z.detach(),gcds_entropy=z.detach())
        if not ids: return z,stats
        ids=torch.tensor(ids,device=logits.device,dtype=torch.long)
        d=torch.stack(offsets).to(logits.device)
        v=torch.arange(-r,r+1,device=logits.device,dtype=torch.float32)
        yy,xx=torch.meshgrid(v,v,indexing='ij')
        grid=torch.stack((xx.flatten(),yy.flatten()),dim=-1)
        diff=grid[None,:,:]-d[:,None,:]
        sq=diff.square().sum(-1)
        # Discrete, renormalized Gaussian. Correct direction and row-major order.
        q=(-sq/(2*float(sigma)**2)).softmax(-1)
        logp=F.log_softmax(logits.index_select(0,ids)/float(temperature),dim=-1)
        # KL differs from soft cross entropy by constant target entropy only.
        loss=F.kl_div(logp,q,reduction='batchmean')
        with torch.no_grad():
            p=logp.exp(); peak=grid[logp.argmax(-1)]
            err=(peak-d).abs()
            stats.update(gcds_peak_error_px=(peak-d).norm(dim=-1).mean(),
                         gcds_basin_hit=(err<=lr).all(-1).float().mean(),
                         gcds_target_mass_r2=(p*(sq<=4)).sum(-1).mean(),
                         gcds_entropy=(-(p*logp).sum(-1)/math.log(side*side)).mean())
        return loss,stats
