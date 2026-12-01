"""ACRI-RQ: response feedback + dense local center/quality supervision.
No additional trainable parameters; no GT read by the inference scoring path.
"""
import math
import torch
import torch.nn.functional as F
from .geometry import box_edges, visible


def gather(x, idx):
    return x.gather(1, idx[..., None].expand(-1, -1, x.shape[-1]))


def response_feedback(r, t, cfg):
    """TIR target keys -> dense RGB soft correspondence. The reverse softmax
    competes across RGB positions, preventing uniform target broadcast.
    Score is a bounded relative boost, not a calibrated probability.
    """
    with torch.autocast(device_type=r['desc'].device.type, enabled=False):
        ts=(t['logit'].float().sigmoid()*t['quality'].float().sigmoid())
        ts=ts.masked_fill(~t['valid'], -1.)
        n=min(int(cfg['feedback_keys']), ts.shape[1])
        ids=ts.topk(n,dim=1).indices
        valid=t['valid'].gather(1,ids)
        tv=ts.gather(1,ids).clamp_min(0)*valid
        sim=torch.einsum('bnd,bkd->bkn',r['desc'].float(),gather(t['desc'].float(),ids)) / float(cfg['feedback_temperature'])
        logp=sim.masked_fill(~r['valid'][:,None],-1e4).log_softmax(-1)
        prob=logp.exp()*r['valid'][:,None]
        weight=tv/tv.sum(-1,keepdim=True).clamp_min(1e-8)
        response=(prob*weight[...,None]).sum(1)
        peak=response.amax(-1,keepdim=True).clamp_min(1e-8)
        rel=response/peak
        # Low-confidence or spatially diffuse correspondence cannot dominate RGB.
        entropy=-(prob*logp).sum(-1)
        denom=r['valid'].sum(-1).float().clamp_min(2).log()[:,None]
        concentration=(1-entropy/denom).clamp(0,1)
        reliability=(weight*concentration).sum(-1,keepdim=True).sqrt().detach()
        strength=(tv.amax(-1,keepdim=True).sqrt()*reliability).clamp(0,1).detach()
        evidence=(rel*strength*r['valid']).clamp(0,1)
        return evidence, {'logp':logp,'ids':ids,'valid':valid,'strength':strength}


def refine_losses(r,t,batch,c,wh,L,dims,raw_score,score,feedback_info,cfg):
    """GT only in training. Local cells with representable offsets receive
    extra center regression; hard pool locations get center-aware quality.
    Supervise reverse association only for TIR keys near a paired target.
    """
    zero=(r['center'].sum()+r['quality'].sum()+r['desc'].sum()+t['desc'].sum())*0
    centers=[];qualities=[];feedback=[]
    h,w=r['hw']; cells=r['center'].new_tensor([w,h]); th,tw=t['hw']
    tcells=cells.new_tensor([tw,th]); n=r['logit'].shape[1]
    for i in range(len(r['logit'])):
        sem=batch['rgb_semantic_bboxes'][batch['rgb_batch_idx']==i]
        high=batch['rgb_bboxes'][batch['rgb_batch_idx']==i]
        tb=batch['tir_bboxes'][batch['tir_batch_idx']==i]
        # Dense offset regression only where GT is reachable by existing +/-1.5 cell head.
        if len(sem):
            delta=(r['grid'][i,:,None]-sem[None,:,:2])*cells
            d=delta.abs().amax(-1); dmin,near=d.min(-1)
            pos=(dmin<=float(cfg['dense_center_radius']))&r['valid'][i]
            if pos.any():
                err=(r['center'][i,pos]-sem[near[pos],:2])*cells
                centers.append(F.smooth_l1_loss(err,torch.zeros_like(err),beta=.5))
        else:
            pos=torch.zeros_like(r['valid'][i])
        ids=torch.unique(torch.cat((raw_score[i].topk(min(int(cfg['quality_pool']),n)).indices,score[i].topk(min(int(cfg['quality_pool']),n)).indices,pos.nonzero().flatten())))
        ids=ids[r['valid'][i,ids]]
        if ids.numel():
            pred=r['quality'][i,ids].float()
            target=torch.zeros_like(pred)
            if len(high) and len(sem)==len(high):
                # Match nearest RGB GT using high-resolution normalized centers.
                err=(c[i,ids,None]-high[None,:,:2])*dims
                near=err.detach().square().sum(-1).argmin(-1)
                gt=high[near]
                semerr=((r['center'][i,ids]-sem[near,:2])*cells).norm(dim=-1)
                ext=L[i,ids,None]/dims
                origin=torch.minimum((c[i,ids]-ext/2).clamp_min(0),1-ext)
                cov=visible(box_edges(gt),torch.cat((origin,origin+ext),-1))
                target=(cov*torch.exp(-semerr/float(cfg['quality_sigma_cells']))).detach().clamp(0,1)
            loss=F.binary_cross_entropy_with_logits(pred,target,reduction='none')
            # Equalize high-quality and low-quality samples when both exist.
            good=target>=.35
            pieces=[loss[m].mean() for m in (good,~good) if m.any()]
            qualities.append(torch.stack(pieces).mean())
        if len(sem)==len(tb)==1:
            ids_t=feedback_info['ids'][i]
            tgrid=t['grid'][i,ids_t]
            near_t=(((tgrid-tb[0,:2])*tcells).abs().amax(-1)<=2.)&feedback_info['valid'][i]
            if near_t.any() and r['valid'][i].any():
                d2=(((r['grid'][i]-sem[0,:2])*cells)**2).sum(-1)
                target=(torch.exp(-d2/(2*1.0**2))*r['valid'][i]);target=target/target.sum().clamp_min(1e-8)
                lp=feedback_info['logp'][i,near_t]
                feedback.append((target*(target.clamp_min(1e-8).log()-lp)).sum(-1).mean())
    return {'dense_center':torch.stack(centers).mean() if centers else zero,
            'dense_quality':torch.stack(qualities).mean() if qualities else zero,
            'feedback':torch.stack(feedback).mean() if feedback else zero}


def choose_second(base_s, ids, valid, distinct, allowed, extra, cd, sep, n_pool, cfg):
    """Prefer viable distinct centers; only relax separation if needed.
    Last resort: a recovery crop at the first target, not a far background.
    """
    s=torch.cat((base_s,base_s),1).detach().clamp_min(0)
    ratio=(s/s[:,:1].clamp_min(1e-8)).clamp(0,1)
    qualified=valid&(ratio>=float(cfg['roi2_min_relative_score']))
    preferred=allowed&qualified
    relaxed=distinct&qualified
    mask=torch.where(preferred.any(1,keepdim=True),preferred,relaxed)
    fallback=~mask.any(1)
    # Recovery crop at the same candidate index allowed when no quality alternative.
    rec=torch.zeros_like(mask);rec[:,n_pool]=True
    mask=torch.where(fallback[:,None],rec,mask)
    div=1-torch.exp(-.5*(cd/sep.clamp_min(1.)).square())
    recovery=torch.cat((torch.zeros_like(base_s),torch.full_like(base_s,.02)),1)
    alt=ratio+float(cfg['roi2_complement_weight'])*extra+float(cfg['roi2_diversity_weight'])*div+recovery
    sel=alt.masked_fill(~mask,-1e4).argmax(1)
    return sel,fallback,ratio.gather(1,sel[:,None]).squeeze(1)


@torch.no_grad()
def diagnostic_counts(p,batch,min_visible,local_size=640):
    info=p.get('rq_info');out={}
    if info is None:return out
    out=dict(rq_images=len(p['origin']),rq_top1_changed=int(info['changed'].sum()),rq_roi2_fallback=int(info['fallback'].sum()),rq_roi2_ratio_sum=float(info['ratio'].sum()),rq_strength_sum=float(info['strength'].sum()),rq_gt=0,rq_raw_hit=0,rq_feedback_hit=0,rq_pool_hit=0,rq_raw_pool_hit=0,rq_local_n=0,rq_local_short_sum=0.,rq_local_short_lt8=0,rq_small_gt=0,rq_small_covered=0,rq_small_local_short_sum=0.,rq_raw_err_sum=0.,rq_feedback_err_sum=0.,rq_pool_err_sum=0.)
    dims=p['origin'].new_tensor([batch['rgb_img'].shape[-1],batch['rgb_img'].shape[-2]])
    for i in range(len(p['origin'])):
        gt=batch['rgb_bboxes'][batch['rgb_batch_idx']==i]
        if not len(gt):continue
        cc=info['centers'][i];o=info['origins'][i];z=info['extents'][i]
        cv=visible(box_edges(gt)[:,None],torch.cat((o,o+z),-1)[None])
        er=((gt[:,None,:2]-cc[None])*dims).norm(dim=-1)
        cv=cv.masked_fill(~info['valid'][i][None],0.)
        er=er.masked_fill(~info['valid'][i][None],float(dims.norm()))
        out['rq_gt']+=len(gt)
        for name,col in [('raw',0),('feedback',1)]:
            out['rq_'+name+'_hit']+=int((cv[:,col]>=min_visible).sum())
            out['rq_'+name+'_err_sum']+=float(er[:,col].sum())
        pool=info['pool_size'];raw_pool=slice(2,2+pool);boost_pool=slice(2+pool,2+2*pool)
        out['rq_raw_pool_hit']+=int((cv[:,raw_pool].amax(-1)>=min_visible).sum())
        out['rq_pool_hit']+=int((cv[:,boost_pool].amax(-1)>=min_visible).sum())
        out['rq_pool_err_sum']+=float(er[:,boost_pool].amin(-1).sum())
        # Actual selected crops: measure the visible target's short side after
        # resize to detector input, using the best-covered/highest-detail crop.
        so=p['origin'][i];sz=p['extent'][i];edges=box_edges(gt)[:,None]
        rect=torch.cat((so,so+sz),-1)[None]
        valid=visible(edges,rect)>=min_visible
        clipped=(torch.minimum(edges[...,2:],rect[...,2:])-torch.maximum(edges[...,:2],rect[...,:2])).clamp_min(0)
        short=(clipped/sz[None]*float(local_size)).amin(-1).masked_fill(~valid,0.)
        best=short.amax(-1);covered=valid.any(-1)
        out['rq_local_n']+=int(covered.sum());out['rq_local_short_sum']+=float(best[covered].sum());out['rq_local_short_lt8']+=int((covered&(best<8)).sum())
        sem=batch['rgb_semantic_bboxes'][batch['rgb_batch_idx']==i]
        if len(sem)==len(gt):
            semdims=sem.new_tensor([batch['rgb_semantic_img'].shape[-1],batch['rgb_semantic_img'].shape[-2]])
            small=(sem[:,2:]*semdims).amin(-1)<16
            out['rq_small_gt']+=int(small.sum());out['rq_small_covered']+=int((small&covered).sum());out['rq_small_local_short_sum']+=float(best[small&covered].sum())
    return out


def summarize_counts(c):
    if not c.get('rq_images'):return {}
    def div(k,d):return c.get(k,0)/max(c.get(d,0),1)
    return dict(rq_raw_top1_coverage=div('rq_raw_hit','rq_gt'),rq_feedback_top1_coverage=div('rq_feedback_hit','rq_gt'),rq_raw_pool_oracle_coverage=div('rq_raw_pool_hit','rq_gt'),rq_pool_oracle_coverage=div('rq_pool_hit','rq_gt'),rq_raw_top1_center_px=div('rq_raw_err_sum','rq_gt'),rq_feedback_top1_center_px=div('rq_feedback_err_sum','rq_gt'),rq_pool_oracle_center_px=div('rq_pool_err_sum','rq_gt'),rq_top1_changed_ratio=div('rq_top1_changed','rq_images'),rq_roi2_fallback_ratio=div('rq_roi2_fallback','rq_images'),rq_roi2_relative_score=div('rq_roi2_ratio_sum','rq_images'),rq_feedback_strength=div('rq_strength_sum','rq_images'),rq_local_short_mean_px=div('rq_local_short_sum','rq_local_n'),rq_local_short_lt8_ratio=div('rq_local_short_lt8','rq_local_n'),rq_small_covered_ratio=div('rq_small_covered','rq_small_gt'),rq_small_local_short_mean_px=div('rq_small_local_short_sum','rq_small_covered'))
