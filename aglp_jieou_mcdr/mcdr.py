"""MCDR: modality-complementary discovery, marginal instance coverage, packed ROIs.
All candidate decisions use predictions only; GT is used only for training aid/loss and audit.
"""
import torch
import torch.nn.functional as F
from .geometry import sem_to_high, box_edges, visible, iou
from .region_interface import ReferenceQuery
from .acri import pinball

DEFAULT=dict(min_rois=1,max_rois=4,rgb_peaks=32,tir_peaks=16,dual_modal_discovery=True,
             score_threshold=.05,relative_threshold=.15,match_cosine=.35,match_margin=.015,
             coverage_threshold=.95,marginal_gain_threshold=.05,area_penalty=.15,roi_cost=.04,
             duplicate_center_px=12.,thermal_prior_bias=1.,joint_candidate_coverage=True,assist=True)

def options(cfg):
    z={**DEFAULT,**cfg.get('mcdr',{})}
    if not 1<=z['min_rois']<=z['max_rois']<=16: raise ValueError('MCDR min/max ROI must be 1..16')
    if z['min_rois']!=1: raise ValueError('MCDR currently requires min_rois=1')
    for key in ('score_threshold','relative_threshold','coverage_threshold','marginal_gain_threshold'):
        if not 0<=z[key]<=1: raise ValueError(key)
    for key in ('rgb_peaks','tir_peaks'):
        if not isinstance(z[key],int) or z[key]<1: raise ValueError(key)
    return z

def peaks(field,i,count):
    """Independent initial responses and exchanged final responses; no spatial coincidence assumption."""
    h,w=field['hw'];valid=field['valid'][i]; vals=field['logit'][i].sigmoid()*field['quality'][i].sigmoid()
    initial=field['initial'][i].sigmoid()
    ids=[]
    for v in (vals,initial):
        x=v.masked_fill(~valid,-1).reshape(1,1,h,w)
        peak=(x==F.max_pool2d(x,3,1,1)).flatten()&valid
        ix=v.masked_fill(~peak,-1).topk(min(count,len(v))).indices
        ids.append(ix[peak[ix]])
    # Unique, ranked later by independent/exchanged confidence.
    return torch.unique(torch.cat(ids)),torch.maximum(vals,.5*initial).masked_fill(~valid,0)

def make_windows(c,L,dims):
    z=L[...,None]/dims
    o=torch.minimum((c-z/2).clamp_min(0),1-z)
    return o,z

def select_regions(r,t,batch,epoch,training,cfg):
    opt=options(cfg);b,n=r['logit'].shape;h,w=batch['rgb_img'].shape[-2:];dims=r['center'].new_tensor([w,h])
    c=sem_to_high(batch,r['center']);wh=sem_to_high(batch,r['center'],r['wh']);err=sem_to_high(batch,r['center'],r['sigma'])
    lo=float(cfg['min_crop']);hi=float(min(cfg['max_crop'],h,w));temp=cfg['range_softness']
    raw=cfg['context']*(wh*dims).amax(-1)+2*cfg['uncertainty_margin']*(err*dims).amax(-1)+2*cfg['margin_px']
    L=lo+temp*(F.softplus((raw-lo)/temp)-F.softplus((raw-hi)/temp))
    o0,z0=make_windows(c,L,dims)
    recovery=lo+(hi-lo)*(1-(1-(L-lo)/max(hi-lo,1e-6)).clamp(0,1)/cfg['recovery_expand'])
    o1,z1=make_windows(c,recovery,dims)
    owners=[];regions=[];descs=[];widths=[];audits=[];loss_ids=[];loss_rec=[]
    # All selection is detached. Differentiable losses below act on original predicted fields/ranges.
    with torch.no_grad():
        for i in range(b):
            ri,rs=peaks(r,i,opt['rgb_peaks']);ti,ts=peaks(t,i,opt['tir_peaks'])
            if not len(ri):ri=r['valid'][i].float().argmax()[None]
            # Always include original highest-quality candidate; keep its base and recovery windows.
            base=(r['logit'][i].sigmoid()*r['quality'][i].sigmoid()).masked_fill(~r['valid'][i],-1)
            legacy=base.topk(min(cfg['candidate_pool'],n)).indices
            legacy=legacy[r['valid'][i,legacy]]
            if not len(legacy):legacy=ri[:1]
            ri=torch.unique(torch.cat((ri,legacy)))
            rgb_only_ids=ri.clone()
            combined=rs.clone();seed_score=rs.new_full((n,),-1.);seed=torch.full((n,),-1,device=c.device,dtype=torch.long);source=torch.zeros(n,device=c.device,dtype=torch.bool)
            if opt['dual_modal_discovery'] and len(ti):
                # TIR -> RGB retrieval using descriptors across all valid RGB positions.
                keep=ts[ti]>=max(opt['score_threshold'],float(ts[ti].max())*opt['relative_threshold'])
                ti=ti[keep]
                if len(ti):
                    sim=t['desc'][i,ti]@r['desc'][i].T
                    merit=(sim+.15*rs[None]).masked_fill(~r['valid'][i][None],-1e4)
                    j=merit.argmax(-1);best=sim.gather(1,j[:,None])[:,0]
                    # Ambiguity is measured outside the matched object neighborhood, not an ROI-sized exclusion.
                    dd=((c[i][None]-c[i,j,None])*dims).norm(dim=-1)
                    far=dd>max(opt['duplicate_center_px'],float(w/r['hw'][1]))
                    alt=merit.masked_fill(~far,-1e4).amax(-1)
                    gap=merit.gather(1,j[:,None])[:,0]-alt
                    accepted=(best>=opt['match_cosine'])&(gap>=opt['match_margin'])&r['valid'][i,j]
                    for jj,tt,ss in zip(j[accepted].tolist(),ti[accepted].tolist(),best[accepted]):
                        p=ts[tt]*((ss+1)/2).clamp(0,1)
                        if p>seed_score[jj]:seed[jj]=tt;seed_score[jj]=p
                        combined[jj]=torch.maximum(combined[jj],p);source[jj]=True
                    ri=torch.unique(torch.cat((ri,j[accepted])))
            # Merge only nearby target hypotheses, NOT overlapping crop windows.
            rank=ri[combined[ri].argsort(descending=True)]
            threshold=max(opt['score_threshold'],float(combined[rank[0]])*opt['relative_threshold'])
            rank=rank[combined[rank]>=threshold]
            if not len(rank):rank=legacy[:1]
            # Precompute all object-level distances once; greedy clustering on small CPU matrix
            # avoids dozens of individual GPU synchronizations per image.
            rc=c[i,rank];rw=wh[i,rank];pairdist=((rc[:,None]-rc[None])*dims).norm(dim=-1)
            side=(rw*dims).amax(-1);limit=torch.maximum(pairdist.new_full(pairdist.shape,opt['duplicate_center_px']),.35*torch.minimum(side[:,None],side[None]))
            bx=box_edges(torch.cat((rc,rw),-1));same=((pairdist<=limit)|(iou(bx[:,None],bx[None])>.5)).cpu()
            ranklist=rank.tolist();reps=[];groups=[];rep_pos=[]
            for k,j in enumerate(ranklist):
                found=next((m for m,pos in enumerate(rep_pos) if bool(same[k,pos])),None)
                if found is None:reps.append(j);groups.append([j]);rep_pos.append(k)
                else:groups[found].append(j)
            # Propagate the best accepted thermal match within each *object* group.
            # Do not equate spatially overlapping crops with identical instances.
            for group in groups:
                gidx=torch.tensor(group,device=c.device);v=gidx[seed[gidx]>=0]
                if len(v):seed[gidx]=seed[v[seed_score[v].argmax()]].clone()
            rep=torch.tensor(reps,device=c.device);pool=rank
            # Base/recovery windows for each surviving candidate; uncertainty-aware expected box coverage.
            all_o=torch.cat((o0[i,pool],o1[i,pool]));all_z=torch.cat((z0[i,pool],z1[i,pool]));all_j=pool.repeat(2)
            boxes=box_edges(torch.cat((c[i,rep],wh[i,rep]),-1));rect=torch.cat((all_o,all_o+all_z),-1)
            # Evaluate nominal predicted box plus four bounded center perturbations.
            offsets=c.new_tensor([[0.,0.],[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
            jit=err[i,rep].clamp(max=.10)[:,None]*offsets[None]
            jb=box_edges(torch.cat((c[i,rep,None]+jit,wh[i,rep,None].expand(-1,5,-1)),-1))
            cv=visible(jb[None],rect[:,None,None]).mul(c.new_tensor([.6,.1,.1,.1,.1])).sum(-1)
            if opt['joint_candidate_coverage']:
                # A single RGB crop may cover nearby objects, but its ONE affine TIR footprint
                # must also plausibly cover their matched thermal hypotheses. This is a soft
                # predicted-geometry check, not a GT or a hard spatial calibration assumption.
                aseed=seed[all_j];rseed=seed[rep];known=(aseed[:,None]>=0)&(rseed[None]>=0)
                ac=t['center'][i,aseed.clamp_min(0)];aw=t['wh'][i,aseed.clamp_min(0)]
                # Same local scale relation used by original prior (normalized RGB/TIR size ratio).
                scale=(aw/wh[i,all_j].clamp_min(1e-5)).clamp(.05,20.)
                tz=(all_z*scale).clamp(.025,1.5);to=ac+(all_o-c[i,all_j])*scale
                trect=torch.cat((to,to+tz),-1).clamp(0,1)
                tbox=box_edges(torch.cat((t['center'][i,rseed.clamp_min(0)],t['wh'][i,rseed.clamp_min(0)]),-1))
                tcov=visible(tbox[None],trect[:,None])
                cv=torch.where(known,torch.minimum(cv,tcov),cv)
            p=combined[rep];p=p/p.max().clamp_min(1e-6)
            covered=torch.zeros_like(p);available=torch.ones(len(all_o),device=c.device,dtype=torch.bool);chosen=[]
            for step in range(opt['max_rois']):
                # Coverage saturates once a hypothesis is sufficiently observed; no hard overlap veto.
                gain=((torch.maximum(cv,covered)-covered).clamp_min(0)*p*(covered<opt['coverage_threshold'])).sum(-1)
                utility=gain-opt['area_penalty']*all_z.prod(-1)-opt['roi_cost']
                utility=utility.masked_fill(~available,-1e4);j=int(utility.argmax())
                if step and (float(gain[j])<opt['marginal_gain_threshold'] or float(utility[j])<=0):break
                chosen.append(j);covered=torch.maximum(covered,cv[j]);available&=(all_j!=all_j[j])
                if not bool(available.any()):break
                if bool((covered>=opt['coverage_threshold']).all()):break
            pick=torch.tensor(chosen,device=c.device);ids=all_j[pick];oo=all_o[pick].clone();zz=all_z[pick].clone();cc=c[i,ids].clone();ww=wh[i,ids].clone();dd=r['desc'][i,ids].clone();ss=seed[ids].clone();assisted=torch.zeros_like(ids,dtype=torch.bool)
            loss_ids.append(ids);loss_rec.append(pick>=len(pool))
            audits.append(dict(rgb_discovery_rect=torch.cat((torch.cat((o0[i,rgb_only_ids],o0[i,rgb_only_ids]+z0[i,rgb_only_ids]),-1),torch.cat((o1[i,rgb_only_ids],o1[i,rgb_only_ids]+z1[i,rgb_only_ids]),-1))),thermal_only_rect=rect[~torch.isin(all_j,rgb_only_ids)],legacy_rect=torch.cat((o0[i,legacy],o0[i,legacy]+z0[i,legacy]),-1),pool_rect=rect,thermal_rect=rect[source[all_j]],hypotheses=len(rep),selected=len(ids),remaining=float((p*(1-covered)).sum()),budget_hit=int(len(ids)==opt['max_rois'] and bool((covered<opt['coverage_threshold']).any()))))
            # GT assistance: only training, only insufficiently covered GT, decays to zero.
            prob=cfg['assist_prob']*max(0.,1-epoch/max(cfg['assist_epochs'],1)) if training and opt['assist'] else 0.
            if prob>0:
                gt=batch['rgb_bboxes'][batch['rgb_batch_idx']==i];sem=batch['rgb_semantic_bboxes'][batch['rgb_batch_idx']==i]
                for gi,g in enumerate(gt):
                    cov=visible(box_edges(g),torch.cat((oo,oo+zz),-1))
                    if float(cov.max())>=opt['coverage_threshold'] or float(torch.rand((),device=c.device))>=prob:continue
                    side=((g[2:]*dims).amax()*cfg['context']+2*cfg['margin_px']).clamp(lo,hi);ex=side/dims;ori=torch.minimum((g[:2]-ex/2).clamp_min(0),1-ex)
                    ix=((r['grid'][i]-sem[gi,:2]).square().sum(-1)).masked_fill(~r['valid'][i],1e9).argmin()
                    if len(ids)<opt['max_rois']:
                        ids=torch.cat((ids,ix[None]));oo=torch.cat((oo,ori[None]));zz=torch.cat((zz,ex[None]));cc=torch.cat((cc,g[None,:2]));ww=torch.cat((ww,g[None,2:]));dd=torch.cat((dd,r['desc'][i,ix,None]));ss=torch.cat((ss,ss.new_full((1,),-1)));assisted=torch.cat((assisted,assisted.new_ones(1)))
                    else:
                        # Replace the least useful crop only if it is not the sole cover of another GT.
                        allcov=visible(box_edges(gt)[:,None],torch.cat((oo,oo+zz),-1)[None])>=opt['coverage_threshold']
                        essential=(allcov&(allcov.sum(1,keepdim=True)==1)).any(0);free=(~essential&~assisted).nonzero().flatten()
                        if not len(free):continue
                        j=int(free[-1]);ids[j]=ix;oo[j]=ori;zz[j]=ex;cc[j]=g[:2];ww[j]=g[2:];dd[j]=r['desc'][i,ix];ss[j]=-1;assisted[j]=True
            owners.extend([i]*len(ids));descs.append(dd);widths.append(ww)
            regions.append(dict(origin=oo,extent=zz,anchor=((cc-oo)/zz).clamp(.01,.99),assisted=assisted,score=combined[ids],pred_extent=zz,selected_center=cc,selected_index=ids,selected_error=err[i,ids],selected_quality=r['quality'][i,ids].sigmoid(),thermal_seed=ss))
    p={key:torch.cat([v[key] for v in regions])[:,None] for key in regions[0]};owner=torch.tensor(owners,device=c.device,dtype=torch.long)
    p['aux']=candidate_losses(r,t,batch,c,wh,err,L,o0,z0,o1,z1,dims,loss_ids,loss_rec,cfg) if training else {k:L.sum()*0 for k in ('candidate_center','candidate_size','candidate_quality','uncertainty','coverage','margin','compact','association')}
    p['range_loss']=p['aux']['coverage']+p['aux']['margin']
    return p,ReferenceQuery(torch.cat(descs)[:,None],torch.cat(widths)[:,None]),owner,audits

def candidate_losses(r,t,batch,c,wh,err,L,o0,z0,o1,z1,dims,selected,recovery,cfg):
    """Reuse original loss names/weights; every GT gets a nearby candidate, even if missed by selection."""
    losses={k:[] for k in ('candidate_center','candidate_size','candidate_quality','uncertainty','coverage','margin','compact','association')}
    for i,ids in enumerate(selected):
        rb=batch['rgb_bboxes'][batch['rgb_batch_idx']==i];tb=batch['tir_bboxes'][batch['tir_batch_idx']==i]
        for f,gt,cent,size,sigma in ((r,rb,c,wh,err),(t,tb,t['center'],t['wh'],t['sigma'])):
            if f is r:ix=ids
            else:ix=f['logit'][i].masked_fill(~f['valid'][i],-1e4).topk(min(8,f['logit'].shape[1])).indices
            if len(gt):
                near=(cent[i,None].detach()-gt[:,None,:2]).square().sum(-1).masked_fill(~f['valid'][i][None],1e9).argmin(-1)
                ix=torch.unique(torch.cat((ix,near)))
            md=cent[i,ix];mw=size[i,ix];me=sigma[i,ix];q=f['quality'][i,ix];target=torch.zeros_like(q)
            if len(gt):
                nearest=(md[:,None].detach()-gt[None,:,:2]).abs().amax(-1).argmin(-1);g=gt[nearest];de=(md-g[:,:2]).abs();pos=de.detach().amax(-1)<cfg['positive_radius']
                if f is r:
                    rec=((ix[:,None]==ids[None])&recovery[i][None]).any(-1)
                    oo=torch.where(rec[:,None],o1[i,ix],o0[i,ix]);zz=torch.where(rec[:,None],z1[i,ix],z0[i,ix]);rect=torch.cat((oo,oo+zz),-1);cv=visible(box_edges(g),rect)
                    target=visible(box_edges(g),torch.cat((o0[i,ix],o0[i,ix]+z0[i,ix]),-1)).detach()*torch.exp(-de.detach().norm(dim=-1)/.05)*pos
                    safe=torch.cat((box_edges(g)[:,:2]-cfg['margin_px']/dims,box_edges(g)[:,2:]+cfg['margin_px']/dims),-1).clamp(0,1)
                    gap=(F.relu(rect[:,:2]-safe[:,:2])+F.relu(safe[:,2:]-rect[:,2:])).sum(-1)
                    if pos.any():
                        losses['coverage'].append((1-cv[pos]).mean());losses['margin'].append((gap[pos]*10).mean());losses['compact'].append(((gap[pos].detach()<1e-4).float()*(zz[pos,0]*dims[0]/cfg['max_crop']).square()).mean())
                else:target=torch.exp(-de.detach().norm(dim=-1)/.05)*pos
                if pos.any():
                    losses['candidate_center'].append(F.smooth_l1_loss(md[pos]*10,g[pos,:2]*10,beta=.1));losses['candidate_size'].append(F.smooth_l1_loss(mw[pos].clamp_min(1e-5).log(),g[pos,2:].clamp_min(1e-5).log(),beta=.2));losses['uncertainty'].append(pinball(de[pos].detach(),me[pos]).mean()*10)
                    if f is r and len(rb)==len(tb)==1:
                        tgt=(t['grid'][i]-tb[0,:2]).square().sum(-1).masked_fill(~t['valid'][i],1e9).argmin();logits=r['desc'][i,ix[pos]]@t['desc'][i].T/.15+F.logsigmoid(t['logit'][i])[None];losses['association'].append(-logits.masked_fill(~t['valid'][i][None],-1e4).log_softmax(-1)[:,tgt].mean())
            losses['candidate_quality'].append(F.binary_cross_entropy_with_logits(q,target.detach()))
    zero=(r['quality'].sum()+t['quality'].sum()+L.sum())*0
    return {k:torch.stack(v).mean() if v else zero for k,v in losses.items()}


def select_field(field,owner):
    return {k:v.index_select(0,owner) if torch.is_tensor(v) else v for k,v in field.items()}


def packed_crop(image,coords,owner):
    """No padded ROIs and no materialization of repeated 1920 images. Owners sorted by image."""
    from .geometry import sample
    counts=torch.bincount(owner,minlength=len(image));starts=counts.cumsum(0)-counts;s=coords.shape[1];out=[];order=[]
    # Group equal K images to use batched grid_sample, without repeating full images.
    for k in counts.unique().tolist():
        if k==0:continue
        ids=(counts==k).nonzero().flatten();ix=starts[ids,None]+torch.arange(k,device=owner.device)[None]
        images=image if len(ids)==len(image) else image.index_select(0,ids)
        q=coords.index_select(0,ix.flatten()).reshape(len(ids),k*s,s,2)
        crop=sample(images,q).reshape(len(ids),image.shape[1],k,s,s).permute(0,2,1,3,4).reshape(-1,image.shape[1],s,s)
        out.append(crop);order.append(ix.flatten())
    return torch.cat(out).index_select(0,torch.cat(order).argsort())


def packed_labels(batch,owner,o,z,min_visible):
    from .geometry import xywh
    boxes=[];classes=[];idx=[]
    for j,i in enumerate(owner.tolist()):
        m=batch['rgb_batch_idx']==i;bb=batch['rgb_bboxes'][m];cc=batch['rgb_cls'][m];ori=o[j,0];ex=z[j,0]
        loc=(box_edges(bb)-torch.cat((ori,ori)))/torch.cat((ex,ex));clip=loc.clamp(0,1);keep=(visible(loc,loc.new_tensor([0,0,1,1]))>=min_visible)&((clip[:,2:]-clip[:,:2])>0).all(-1)
        boxes.append(xywh(clip[keep]));classes.append(cc[keep]);idx.append(torch.full((int(keep.sum()),),j,device=bb.device,dtype=torch.long))
    return dict(rgb_bboxes=torch.cat(boxes),rgb_cls=torch.cat(classes),rgb_batch_idx=torch.cat(idx))


def explicit_pairs(batch,i):
    """Never infer cross-modal instance IDs from arbitrary annotation ordering."""
    rm=batch['rgb_batch_idx']==i;tm=batch['tir_batch_idx']==i;rb=batch['rgb_bboxes'][rm];tb=batch['tir_bboxes'][tm]
    if len(rb)==len(tb)==1 and (rb[:,2:]>0).all() and (tb[:,2:]>0).all():return rb,tb
    if 'rgb_instance_id' not in batch or 'tir_instance_id' not in batch:return rb[:0],tb[:0]
    ri=batch['rgb_instance_id'].to(rm.device).flatten()[rm];ti=batch['tir_instance_id'].to(tm.device).flatten()[tm];rr=[];tt=[]
    for j,v in enumerate(ri.tolist()):
        m=(ti==v).nonzero().flatten()
        if v>=0 and int((ri==v).sum())==1 and len(m)==1:rr.append(rb[j]);tt.append(tb[m[0]])
    return (torch.stack(rr),torch.stack(tt)) if rr else (rb[:0],tb[:0])


def roi_pair_gt(batch,owner,p,min_visible):
    ref=batch['rgb_bboxes'];r=ref.new_zeros((len(owner),4));t=r.clone();valid=torch.zeros(len(owner),device=ref.device,dtype=torch.bool)
    for j,i in enumerate(owner.tolist()):
        rb,tb=explicit_pairs(batch,i)
        if not len(rb):continue
        o=p['origin'][j,0];z=p['extent'][j,0];cov=visible(box_edges(rb),torch.cat((o,o+z)));d=(rb[:,:2]-p['selected_center'][j,0]).square().sum(-1);eligible=cov>=min_visible
        if len(rb)==1 or eligible.any():
            ix=d.masked_fill(~eligible,1e9).argmin();r[j]=rb[ix];t[j]=tb[ix];valid[j]=True
    return r,t,valid


def matched_association_loss(r,t,batch):
    losses=[]
    from .geometry import high_to_sem
    for i in range(len(r['logit'])):
        rb,tb=explicit_pairs(batch,i)
        for a,b in zip(rb,tb):
            sem=high_to_sem(batch,a[:2],i);ir=(r['grid'][i]-sem).square().sum(-1).masked_fill(~r['valid'][i],1e9).argmin();it=(t['grid'][i]-b[:2]).square().sum(-1).masked_fill(~t['valid'][i],1e9).argmin()
            for x,y,ix,iy in ((r,t,ir,it),(t,r,it,ir)):
                l=(y['desc'][i]@x['desc'][i,ix])/.1;losses.append(-l.masked_fill(~y['valid'][i],-1e4).log_softmax(-1)[iy])
    return torch.stack(losses).mean() if losses else (r['desc'].sum()+t['desc'].sum())*0


def square_context_packed(center,scale,anchor,hw,rgb_centers,owner,m):
    """Preserve square geometry. Original duplicate expansion for two crops; generalized pairwise for >2."""
    from .geometry import square_context
    oo=[];zz=[];start=0
    for count in torch.bincount(owner).tolist():
        if count==0:continue
        c=center[start:start+count];s=scale[start:start+count];a=anchor[start:start+count];r=rgb_centers[start:start+count]
        args=(m.get('tir_duplicate_iou',.85),m.get('tir_context_fraction',.20),m.get('tir_min_context_px',12.))
        if count<=2:
            o,z=square_context(c[None],s[None],a[None],hw,r[None],*args);oo.append(o[0]);zz.append(z[0])
        else:
            o,z=square_context(c[:,None],s[:,None],a[:,None],hw,r[:,None],*args);o=o[:,0].clone();z=z[:,0].clone()
            for j in range(1,count):
                rect=torch.cat((o[:j],o[:j]+z[:j]),-1);jrect=torch.cat((o[j],o[j]+z[j]));near=int(iou(rect,jrect).argmax());pair=torch.tensor([near,j],device=c.device)
                a0,z0=square_context(c[pair][None],s[pair][None],a[pair][None],hw,r[pair][None],*args);o[j]=a0[0,1];z[j]=z0[0,1]
            oo.append(o);zz.append(z)
        start+=count
    return torch.cat(oo),torch.cat(zz)


@torch.no_grad()
def diagnostics(batch,x,cfg,min_visible):
    p,g=x['p'],x['g'];owner=x['owner'];b=len(batch['rgb_img']);o=p['origin'][:,0];z=p['extent'][:,0];a=g['anchor'];c=g['center'];sc=g['scale'];co=g['coarse_center'];cs=g['coarse_scale'];dims=o.new_tensor([batch['rgb_img'].shape[-1],batch['rgb_img'].shape[-2]]);tdims=o.new_tensor([batch['tir_img'].shape[-1],batch['tir_img'].shape[-2]]);rect=torch.cat((o,o+z),-1);to=x['tir_origin'];tz=x['tir_extent'];tr=torch.cat((to,to+tz),-1);foot=c-a*sc;fr=torch.cat((foot,foot+sc),-1).clamp(0,1)
    from collections import defaultdict
    C=defaultdict(float);C['mcdr_images']=b;C['roi_count']=len(owner);C['roi_px_sum']=float((z[:,0]*dims[0]).sum());C['tir_w_sum']=float((tz[:,0]*tdims[0]).sum());C['tir_h_sum']=float((tz[:,1]*tdims[1]).sum());C['tir_valid_sum']=float(x['valid'].mean((1,2,3)).sum());C['tir_square_valid_sum']=float(x['tir_square_valid'].mean((1,2,3)).sum());C['mcdr_thermal_seeded']=int((p['thermal_seed']>=0).sum());C['mcdr_single_roi_images']=int((torch.bincount(owner,minlength=b)==1).sum());C['mcdr_multi_roi_images']=b-C['mcdr_single_roi_images']
    for j in range(3):C[f'weight_p{j+3}_sum']=float(x['weights'][:,j].sum())
    side=z[:,0]*dims[0];lo=cfg['model']['acri']['min_crop'];hi=cfg['model']['acri']['max_crop']
    for key,cond in [('roi_min_count',side<=lo+.01),('roi_max_count',side>=hi-.01),('roi_near_min',side<=lo+16),('roi_near_max',side>=hi-16),('roi_lt480',side<480),('roi_480_640',(side>=480)&(side<640)),('roi_ge640',side>=640)]:C[key]=int(cond.sum())
    for i in range(b):
        idx=(owner==i).nonzero().flatten();rb=batch['rgb_bboxes'][batch['rgb_batch_idx']==i];tb=batch['tir_bboxes'][batch['tir_batch_idx']==i];audit=x['audits'][i];k=len(idx);C['mcdr_hypotheses_sum']+=audit['hypotheses'];C['mcdr_budget_hit']+=audit['budget_hit'];C['mcdr_remaining_sum']+=audit['remaining'];C['mcdr_nonempty_images']+=int(len(rb)>0)
        C['rgb_total']+=len(rb);C['mcdr_tir_total']+=len(tb)
        if len(rb):
            v=visible(box_edges(rb)[:,None],rect[idx][None]);best=v.amax(-1);C['rgb_top1']+=int((v[:,0]>=min_visible).sum());C['rgb_topk']+=int((best>=min_visible).sum());C['mcdr_top1_95']+=int((v[:,0]>=.95).sum());C['mcdr_topk_95']+=int((best>=.95).sum());C['mcdr_topk_100']+=int((best>=1-1e-5).sum());C['mcdr_zero']+=int((best<=0).sum());C['mcdr_all_95_images']+=int((best>=.95).all());C['mcdr_best_cov_sum']+=float(best.sum());C['roi2_exclusive']+=int(((v[:,0]<min_visible)&(best>=min_visible)).sum())
            old=visible(box_edges(rb)[:,None],audit['legacy_rect'][None]).amax(-1);oracle=visible(box_edges(rb)[:,None],audit['pool_rect'][None]).amax(-1);C['mcdr_rgb_oracle']+=int((old>=.95).sum());C['mcdr_joint_oracle']+=int((oracle>=.95).sum());C['mcdr_old_miss']+=int((old<.95).sum());C['mcdr_pool_rescued']+=int(((old<.95)&(oracle>=.95)).sum());C['mcdr_selected_rescued']+=int(((old<.95)&(best>=.95)).sum());rgbpool=visible(box_edges(rb)[:,None],audit['rgb_discovery_rect'][None]).amax(-1);C['mcdr_rgb_discovery_oracle']+=int((rgbpool>=.95).sum());C['mcdr_rgb_discovery_miss']+=int((rgbpool<.95).sum());C['mcdr_thermal_only_rescue']+=int(((rgbpool<.95)&(visible(box_edges(rb)[:,None],audit['thermal_only_rect'][None]).amax(-1)>=.95)).sum()) if len(audit['thermal_only_rect']) else 0
            if len(rb)>1:C['mcdr_multi_gt']+=len(rb);C['mcdr_multi_gt_95']+=int((best>=.95).sum());C['mcdr_multi_gt_images']+=1;C['mcdr_multi_all_95']+=int((best>=.95).all())
        if len(tb):C['mcdr_tir_95']+=int((visible(box_edges(tb)[:,None],tr[idx][None].clamp(0,1)).amax(-1)>=.95).sum())
        if k>1:
            pp=torch.triu_indices(k,k,1,device=o.device);ii,jj=idx[pp[0]],idx[pp[1]];ri=iou(rect[ii],rect[jj]);ti=iou(tr[ii],tr[jj]);rd=((o[ii]+z[ii]/2-o[jj]-z[jj]/2)*dims).norm(dim=-1);td=((to[ii]+tz[ii]/2-to[jj]-tz[jj]/2)*tdims).norm(dim=-1)
            C['roi_pair_count']+=len(ii);C['rgb_pair_iou_sum']+=float(ri.sum());C['tir_pair_iou_sum']+=float(ti.sum());C['rgb_center_distance_sum']+=float(rd.sum());C['tir_center_distance_sum']+=float(td.sum());C['rgb_same_center_count']+=int((rd<=1).sum());C['tir_same_center_count']+=int((td<=1).sum());C['rgb_duplicate_index_count']+=int((p['selected_index'][ii]==p['selected_index'][jj]).sum());C['tir_association_similarity_sum']+=float(F.cosine_similarity(p['tir_prob'][ii,0],p['tir_prob'][jj,0],dim=-1).sum());C['mcdr_overlap_pairs']+=int((ri>0).sum())
        rr,tt=explicit_pairs(batch,i)
        for rg,tg in zip(rr,tt):
            C['pair_total']+=1;rv=visible(box_edges(rg),rect[idx]);tv=visible(box_edges(tg),fr[idx]);elig=rv>=min_visible;C['eligible']+=int(elig.sum());C['joint_covered']+=int((elig&(tv>=min_visible)).any());C['tir_covered']+=int((tv>=min_visible).any());C['tir_square_covered']+=int((visible(box_edges(tg),tr[idx].clamp(0,1))>=min_visible).any());C['mcdr_joint95']+=int(((rv>=.95)&(tv>=.95)).any())
            prior=p['tir_center'][idx,0];pe=p['tir_search_extent'][idx,0];pr=torch.cat((prior-pe/2,prior+pe/2),-1).clamp(0,1);C['prior_covered']+=int((visible(box_edges(tg),pr)>=min_visible).any());C['prior_err_sum']+=float((((prior-tg[:2])*tdims).norm(dim=-1)*elig).sum())
            rl=(rg[:2]-o[idx])/z[idx];rw=rg[2:]/z[idx];ref=box_edges(torch.cat((rl,rw),-1));fine=iou(ref,box_edges(torch.cat((a[idx]+(tg[:2]-c[idx])/sc[idx],tg[2:]/sc[idx]),-1)));coarse=iou(ref,box_edges(torch.cat((a[idx]+(tg[:2]-co[idx])/cs[idx],tg[2:]/cs[idx]),-1)));pc=g['p2_center'][idx];ps=g['p2_scale'][idx];p2=iou(ref,box_edges(torch.cat((a[idx]+(tg[:2]-pc)/ps,tg[2:]/ps),-1)));true_scale=tg[2:]/rw.clamp_min(1e-6);se=(sc[idx].log()-true_scale.clamp_min(1e-6).log()).abs().mean(-1)
            C['align_iou_sum']+=float((fine*elig).sum());C['coarse_iou_sum']+=float((coarse*elig).sum());C['align_top1_sum']+=float(fine[0]*elig[0]);C['align_topk_best_sum']+=float((fine*elig).max());C['p2_iou_sum']+=float((p2*elig).sum());C['scale_err_sum']+=float((se*elig).sum());C['candidate_center_sum']+=float(((p['selected_center'][idx[0],0]-rg[:2])*dims).norm());de=(p['selected_center'][idx,0]-rg[:2]).abs();cal=de<=p['selected_error'][idx,0];C['error_calibrated']+=int((cal.all(-1)&elig).sum());C['error_x_calibrated']+=int((cal[:,0]&elig).sum());C['error_y_calibrated']+=int((cal[:,1]&elig).sum());qt=fine*tv*elig;C['quality_count']+=k;C['quality_error_sum']+=float((g['quality_logit'][idx].sigmoid()-qt).abs().sum());px=z[idx]*dims;C['anchor_before_sum']+=float((((g['anchor0'][idx]-rl)*px).norm(dim=-1)*elig).sum());C['anchor_after_sum']+=float((((a[idx]-rl)*px).norm(dim=-1)*elig).sum())
            hc=p['hyp_center'][idx,0];he=p['hyp_extent'][idx,0];hb=torch.cat((hc-he/2,hc+he/2),-1).clamp(0,1);C['hyp_hit']+=int((visible(box_edges(tg),hb)>=min_visible).any())
            C['moment_count']+=int(elig.sum());C['moment_iou_sum']+=float((fine*elig).sum());C['moment_pre_scale_err_sum']+=float(((ps.log()-true_scale.clamp_min(1e-6).log()).abs().mean(-1)*elig).sum());C['moment_scale_err_sum']+=float((se*elig).sum())
    return dict(C)


def summary(c):
    def d(a,b):return c.get(a,0)/c[b] if c.get(b,0)>0 else None
    return dict(mean_roi_count=d('roi_count','mcdr_images'),single_roi_rate=d('mcdr_single_roi_images','mcdr_images'),multi_roi_rate=d('mcdr_multi_roi_images','mcdr_images'),roi_budget_hit_rate=d('mcdr_budget_hit','mcdr_images'),thermal_seed_fraction=d('mcdr_thermal_seeded','roi_count'),mean_target_hypotheses=d('mcdr_hypotheses_sum','mcdr_images'),remaining_evidence_mean=d('mcdr_remaining_sum','mcdr_images'),rgb_top1_coverage95=d('mcdr_top1_95','rgb_total'),rgb_topk_coverage95=d('mcdr_topk_95','rgb_total'),rgb_topk_coverage100=d('mcdr_topk_100','rgb_total'),rgb_best_coverage_mean=d('mcdr_best_cov_sum','rgb_total'),rgb_zero_coverage_rate=d('mcdr_zero','rgb_total'),rgb_all_targets_coverage95=d('mcdr_all_95_images','mcdr_nonempty_images'),tir_instance_coverage95=d('mcdr_tir_95','mcdr_tir_total'),joint_coverage95=d('mcdr_joint95','pair_total'),legacy_rgb_pool_oracle95=d('mcdr_rgb_oracle','rgb_total'),rgb_discovery_oracle95=d('mcdr_rgb_discovery_oracle','rgb_total'),thermal_only_pool_rescue_rate=d('mcdr_thermal_only_rescue','mcdr_rgb_discovery_miss'),mcdr_pool_oracle95=d('mcdr_joint_oracle','rgb_total'),pool_rescue_rate=d('mcdr_pool_rescued','mcdr_old_miss'),selected_rescue_rate=d('mcdr_selected_rescued','mcdr_old_miss'),multi_target_instance_coverage95=d('mcdr_multi_gt_95','mcdr_multi_gt'),multi_target_image_coverage95=d('mcdr_multi_all_95','mcdr_multi_gt_images'),rgb_overlap_pair_rate=d('mcdr_overlap_pairs','roi_pair_count'))
