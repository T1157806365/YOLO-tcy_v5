"""Adaptive cross-modal region interaction. Dense queries, sparse opposite keys.
Unlike selecting RGB top-k before interaction, every valid RGB location may recover.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from .geometry import grid, points, box_edges, iou, visible, sem_to_high
from .region_interface import ReferenceQuery
from .acri_refine import response_feedback, refine_losses, choose_second
from . import compact_top2 as ct


def gather(x,idx):
    return x.gather(1,idx[...,None].expand(-1,-1,x.shape[-1]))


def weighted_mean(x,mask):
    return (x*mask).sum()/mask.sum().clamp_min(1)


class Exchange(nn.Module):
    def __init__(self,d,heads):
        super().__init__();self.attn=nn.MultiheadAttention(d,heads,batch_first=True)
        self.norm=nn.LayerNorm(d);self.gate=nn.Linear(d*2,d);self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*2),nn.GELU(),nn.Linear(d*2,d))
    def forward(self,q,kv):
        delta=self.attn(self.norm(q),kv,kv,need_weights=False)[0]
        z=q+torch.sigmoid(self.gate(torch.cat((q,delta),-1)))*delta
        return z+self.ff(z)


class ACRI(nn.Module):
    def __init__(self,c,cfg):
        super().__init__(); self.cfg=cfg; d=cfg['dim']; self.d=d
        self.proj=nn.ModuleList([nn.Sequential(nn.Conv2d(c,d,1,bias=False),nn.GroupNorm(8,d),nn.SiLU()) for _ in range(2)])
        self.initial=nn.ModuleList([nn.Conv2d(d,1,1) for _ in range(2)])
        self.pos=nn.Linear(2,d)
        self.exchange=nn.ModuleList([nn.ModuleList([Exchange(d,cfg['heads']),Exchange(d,cfg['heads'])]) for _ in range(cfg['layers'])])
        self.pred=nn.ModuleList([nn.Linear(d,8) for _ in range(2)])
        self.desc=nn.ModuleList([nn.Linear(d,32) for _ in range(2)])
        for p in self.initial: nn.init.constant_(p.bias,-4.)
        for p in self.pred:
            nn.init.zeros_(p.bias);p.bias.data[0]=-4.;p.bias.data[3:5]=-3.5;p.bias.data[5:7]=-2.5

    def keys(self,score,valid,h,w):
        # Half local peaks + half spatially stratified candidates. No GT at inference.
        n=min(self.cfg['tokens'],h*w); m=n//2
        score=score.masked_fill(~valid,-1e4); local=score.reshape(-1,1,h,w)
        peak=local==F.max_pool2d(local,3,1,1)
        first=score.masked_fill(~peak.flatten(1),-1e4).topk(m,dim=1).indices
        # 4x4 cells, one candidate each; remaining slots use other high scores.
        g=grid(h,w,score).reshape(-1,2); cell=((g*4).long().clamp(0,3)*g.new_tensor([1,4]).long()).sum(-1)
        strat=torch.stack([score.masked_fill(cell[None]!=i,-1e4).argmax(1) for i in range(16)],1)[:,:n-m]
        inds=torch.cat((first,strat),1)
        if inds.shape[1]<n: inds=torch.cat((inds,score.topk(n-inds.shape[1],dim=1).indices),1)
        best=score.argmax(1,keepdim=True); return torch.where(valid.gather(1,inds),inds,best.expand_as(inds))

    def forward(self,r,t,rm,tm):
        # ACRI's dense response / descriptor gradients must not cross FP16 heads.
        with torch.autocast(device_type=r.device.type,enabled=False):
            return self._forward_fp32(r.float(),t.float(),rm,tm)

    def _forward_fp32(self,r,t,rm,tm):
        h,w=r.shape[-2:]; g=grid(h,w,r).reshape(1,-1,2).expand(len(r),-1,-1)
        z=[]; init=[]; keys=[]; masks=[rm.flatten(1),tm.flatten(1)]
        for i,f in enumerate((r,t)):
            p=self.proj[i](f); a=self.initial[i](p).flatten(1).float(); init.append(a)
            z.append(p.flatten(2).transpose(1,2)+self.pos(g.to(p.dtype)))
            keys.append(self.keys(a.detach(),masks[i],h,w))
        for rblock,tblock in self.exchange:
            zr,zt=z; z=[rblock(zr,gather(zt,keys[1])),tblock(zt,gather(zr,keys[0]))]
        out=[]
        for i in range(2):
            p=self.pred[i](z[i]).float(); center=(g+p[:,:,1:3].tanh()*g.new_tensor([1/w,1/h])*1.5).clamp(0,1)
            wh=p[:,:,3:5].clamp(-8,1).exp().clamp(1/640,.95)
            sigma=(p[:,:,5:7].sigmoid()*.30+.001)
            out.append(dict(logit=p[:,:,0],initial=init[i],center=center,wh=wh,sigma=sigma,
                            quality=p[:,:,7],duars_query=z[i].detach(),desc=F.normalize(self.desc[i](z[i]).float(),dim=-1,eps=1e-4),valid=masks[i],grid=g,hw=(h,w)))
        return out

    def supervise(self,o,boxes,idx, rgb=False):
        b,n=o['logit'].shape; h,w=o['hw']; g=o['grid']; target=torch.zeros_like(o['logit']); reg=[]; desc=[]; qreg=[]
        for i in range(b):
            bb=boxes[idx==i]
            for box in bb:
                delta=(g[i]-box[:2])*g.new_tensor([w,h]); dist=delta.square().sum(-1)
                j=dist.masked_fill(~o['valid'][i],1e9).argmin()
                t=torch.exp(-dist/(2*1.5**2)); t[j]=1.; target[i]=torch.maximum(target[i],t)
                e=(o['center'][i,j]-box[:2]).abs(); sig=o['sigma'][i,j]
                reg.append(10*F.smooth_l1_loss(o['center'][i,j],box[:2],beta=.02)+F.smooth_l1_loss(o['wh'][i,j].log(),box[2:].clamp_min(1e-4).log(),beta=.2)+5*pinball(e.detach(),sig).mean())
                desc.append((i,j))
                if rgb and ct.enabled(self.cfg):
                    # Quality supervision on nearby reachable candidates, not only the nearest cell.
                    near=(delta.abs().amax(-1)<=1.5)&o['valid'][i]
                    near[j]=True
                    js=near.nonzero().flatten()
                    gt=box.expand(len(js),4)
                    q=ct.quality_target(o['center'][i,js],o['wh'][i,js],gt,1/max(h,w))
                    qreg.append(F.binary_cross_entropy_with_logits(o['quality'][i,js],q))
                    reg.append(10*F.smooth_l1_loss(o['center'][i,js],gt[:,:2],beta=.02)+F.smooth_l1_loss(o['wh'][i,js].log(),gt[:,2:].clamp_min(1e-4).log(),beta=.2)+5*pinball((o['center'][i,js]-gt[:,:2]).abs().detach(),o['sigma'][i,js]).mean())
                else:
                    qreg.append(F.binary_cross_entropy_with_logits(o['quality'][i,j],torch.exp(-e.detach().norm()/.05)))
        def focal(logits):
            p=logits.sigmoid(); l=-(target*(1-p).square()*F.logsigmoid(logits)+(1-target)*p.square()*F.logsigmoid(-logits))
            return (l*o['valid']).sum()/target.sum().clamp_min(1)
        zero=o['center'].sum()*0+o['wh'].sum()*0+o['sigma'].sum()*0
        return focal(o['logit'])+.5*focal(o['initial'])+(torch.stack(reg).mean() if reg else zero)+.5*(torch.stack(qreg).mean() if qreg else o['quality'].sum()*0)

    def association_loss(self,r,t,batch):
        losses=[]
        for i in range(len(r['logit'])):
            rb=batch['rgb_semantic_bboxes'][batch['rgb_batch_idx']==i];tb=batch['tir_bboxes'][batch['tir_batch_idx']==i]
            if len(rb)!=1 or len(tb)!=1: continue
            for a,b,aa,bb in ((r,t,rb,tb),(t,r,tb,rb)):
                ia=((a['grid'][i]-aa[0,:2]).square().sum(-1)).masked_fill(~a['valid'][i],1e9).argmin()
                ib=((b['grid'][i]-bb[0,:2]).square().sum(-1)).masked_fill(~b['valid'][i],1e9).argmin()
                l=(b['desc'][i]@a['desc'][i,ia])/.1; l=l.masked_fill(~b['valid'][i],-1e4)
                losses.append(-F.log_softmax(l,dim=0)[ib])
        return torch.stack(losses).mean() if losses else (r['desc'].sum()+t['desc'].sum())*0

    def proposals(self,r,t,batch,epoch,training):
        cfg=self.cfg;b,n=r['logit'].shape;h,w=batch['rgb_img'].shape[-2:];k=int(cfg['topk'])
        dims=r['center'].new_tensor([w,h]); c=sem_to_high(batch,r['center']);wh=sem_to_high(batch,r['center'],r['wh']);err=sem_to_high(batch,r['center'],r['sigma'])
        compact=ct.enabled(cfg); cp=cfg.get('compact_top2',{}); soft=compact and cp.get('selection','hard')=='soft'
        context=cp.get('context',1.5) if compact else cfg['context']
        uncertainty=cp.get('uncertainty_margin',1.25) if compact else cfg['uncertainty_margin']
        raw=context*(wh*dims).amax(-1)+2*uncertainty*(err*dims).amax(-1)+2*cfg['margin_px']
        # Smooth clip: approaches linear inside range, preserves a gradient near bounds.
        lo=float(cfg['min_crop']);hi=float(min(cfg['max_crop'],h,w));temp=cfg['range_softness']
        L=lo+temp*(F.softplus((raw-lo)/temp)-F.softplus((raw-hi)/temp))
        # Candidate pool includes peaks even before quality becomes calibrated.
        score=(r['logit'].sigmoid()*r['quality'].sigmoid()).masked_fill(~r['valid'],-1)
        # ACRI-RQ: keep legacy path identical when disabled.
        rq=cfg.get('refine',{});rq_on=bool(rq.get('enabled',False));rq_info=None
        raw_score=score
        if rq_on:
            evidence,feedback_info=response_feedback(r,t,rq)
            score=(raw_score*(1+float(rq['feedback_alpha'])*evidence)).masked_fill(~r['valid'],-1)
        if k==1:
            # Select exactly one RGB proposal before any recovery/pair scoring.
            n_pool=min(cfg['candidate_pool'],n)
            chosen=score.argmax(1,keepdim=True)
            cc=gather(c,chosen);wp=gather(wh,chosen)
            z=L.gather(1,chosen)[...,None]/dims
            o=torch.minimum((cc-z/2).clamp_min(0),1-z)
        elif compact and not soft:
            if rq_on:raise ValueError('compact_top2 and legacy ACRI-RQ cannot be enabled together')
            n_pool=min(cfg['candidate_pool'],n)
            chosen,o,z=ct.select(c,L,dims,score,r['valid']);cc=gather(c,chosen);wp=gather(wh,chosen)
        else:
            n_pool=min(cfg['candidate_pool'],n);ids=score.topk(n_pool,1).indices
            if rq_on:
                # Record actual pre-selection pool (not GT-selected regions).
                raw_ids=raw_score.topk(n_pool,1).indices
                audit_ids=torch.cat((raw_ids[:,:1],ids[:,:1],raw_ids,ids),1)
                audit_c=gather(c,audit_ids).detach();audit_z=L.gather(1,audit_ids).detach()[...,None]/dims
                audit_o=torch.minimum((audit_c-audit_z/2).clamp_min(0),1-audit_z)
                rq_info=dict(pool_size=n_pool,centers=audit_c,origins=audit_o,extents=audit_z,valid=r['valid'].gather(1,audit_ids).detach(),changed=(audit_ids[:,0]!=audit_ids[:,1]),strength=feedback_info['strength'].flatten().detach())
            # Distinct candidate indices and physical crop centers. Expand the pool
            # outside the first response cluster instead of choosing its enlarged copy.
            diverse=bool(cfg.get('center_diversity',False));j1=ids[:,0]
            if diverse:
                first_c=gather(c,j1[:,None]);first_l=L.gather(1,j1[:,None]);sep=torch.maximum(first_l*cfg.get('center_sep_fraction',.12),first_l.new_full(first_l.shape,cfg.get('center_sep_px',48.)))
                distance=((c-first_c)*dims).norm(dim=-1)
                outside=r['valid']&(distance>=sep)
                extra_ids=score.masked_fill(~outside,-1e4).topk(n_pool,1).indices
                ids=torch.cat((ids,extra_ids),1);n_pool=ids.shape[1]
            base_c=gather(c,ids);base_l=L.gather(1,ids);base_s=score.gather(1,ids)
            # Fine and recovery alternatives at same or different centers.
            centers=torch.cat((base_c,base_c),1);sides=torch.cat((base_l,lo+(hi-lo)*(1-(1-(base_l-lo)/(hi-lo)).clamp(0,1)/cfg['recovery_expand'])),1)
            ext=sides[...,None]/dims;orig=torch.minimum((centers-ext/2).clamp_min(0),1-ext)
            # Marginal probability mass on a compact pool of response positions; no hard overlap veto.
            mass_ids=r['logit'].masked_fill(~r['valid'],-1e4).topk(min(128,n),1).indices
            mass_c=gather(c,mass_ids).detach();mass=r['logit'].gather(1,mass_ids).detach().softmax(-1)
            if rq_on:
                mass_logits=r['logit']+torch.log1p(float(rq['feedback_alpha'])*evidence.detach())
                mass_ids=mass_logits.masked_fill(~r['valid'],-1e4).topk(min(128,n),1).indices
                mass_c=gather(c,mass_ids).detach();mass=mass_logits.gather(1,mass_ids).detach().softmax(-1)
            inside=((mass_c[:,None]>=orig.detach()[:,:,None])&(mass_c[:,None]<= (orig+ext).detach()[:,:,None])).all(-1)
            extra=(inside&~inside[:,0:1]).float().mul(mass[:,None]).sum(-1)
            # Keep the second ROI useful even if all mass is already in ROI1.
            alt=torch.cat((base_s,base_s),1).detach()+cfg['complement_weight']*extra+torch.cat((torch.zeros_like(base_s),torch.full_like(base_s,.02)),1)
            alt[:,0]=-1e4
            if diverse:
                # Measure the actual window center after boundary adjustment as well
                # as the predicted target center; a different index alone is insufficient.
                crop_center=orig.detach()+ext.detach()/2
                cd=((crop_center-crop_center[:,:1])*dims).norm(dim=-1)
                pd=((centers.detach()-centers[:,:1].detach())*dims).norm(dim=-1)
                all_ids=torch.cat((ids,ids),1);valid_pool=r['valid'].gather(1,all_ids)
                distinct=valid_pool&(all_ids!=j1[:,None])&(cd>1.)&(pd>1.)
                allowed=distinct&(cd>=sep)&(pd>=sep)
                # If no candidate meets the full margin, relax it but never select
                # a duplicate center when a distinct valid alternative exists.
                allowed=torch.where(allowed.any(1,keepdim=True),allowed,distinct)
                alt=alt+cfg.get('center_diversity_weight',.15)*(1-torch.exp(-.5*(cd/sep.clamp_min(1.)).square()))
                # Degenerate response maps may have no distinct center at all.
                # Report this fallback instead of inventing a background target.
                alt=torch.where(allowed.any(1,keepdim=True),alt.masked_fill(~allowed,-1e4),alt)
            if soft:
                # Preserve the original recovery + marginal mass + center diversity
                # ranking. Penalize actual crop overlap, not target-center overlap.
                alt=ct.soft_overlap_score(alt,orig,ext,float(cp.get('overlap_lambda',1.0)))
                # Do not let an invalid/padded site win over a valid alternative.
                valid_pool=r['valid'].gather(1,torch.cat((ids,ids),1))
                distinct_pool=valid_pool&(torch.cat((ids,ids),1)!=ids[:,:1])
                # Prefer valid distinct sites; keep the original center-diversity
                # mask when it has a feasible alternative.
                keep=torch.where(distinct_pool.any(1,keepdim=True),distinct_pool,valid_pool)
                alt=torch.where(keep.any(1,keepdim=True),alt.masked_fill(~keep,-float('inf')),alt)
            j2=alt.argmax(1)
            if rq_on:
                if not diverse:raise ValueError('ACRI-RQ requires center_diversity')
                j2,fallback,ratio=choose_second(base_s,ids,valid_pool,distinct,allowed,extra,cd,sep,n_pool,rq)
                rq_info.update(fallback=fallback.detach(),ratio=ratio.detach())
            sel=torch.stack((torch.zeros_like(j2),j2),1)
            chosen=ids.gather(1,sel%n_pool);o=gather(orig,sel);z=gather(ext,sel);cc=gather(c,chosen);wp=gather(wh,chosen)
        # Real selected and hard candidates supervised before any GT replacement.
        losses={key:[] for key in ('candidate_center','candidate_size','candidate_quality','uncertainty','coverage','margin','compact','association')}
        if training:
            for i in range(b):
                rb=batch['rgb_bboxes'][batch['rgb_batch_idx']==i];tb=batch['tir_bboxes'][batch['tir_batch_idx']==i]
                for mod,boxes in ((r,rb),(t,tb)):
                    rgb=mod is r; mid=chosen[i] if rgb else mod['logit'][i].masked_fill(~mod['valid'][i],-1e4).topk(min(n_pool,n)).indices[:2]
                    md= c[i,mid] if rgb else mod['center'][i,mid];mw=wh[i,mid] if rgb else mod['wh'][i,mid];me=err[i,mid] if rgb else mod['sigma'][i,mid]
                    qlog=mod['quality'][i,mid];qtar=torch.zeros_like(qlog)
                    if len(boxes):
                        dist=(md[:,None]-boxes[None,:,:2]).abs();nearest=dist.detach().amax(-1).argmin(1);gt=boxes[nearest];de=(md-gt[:,:2]).abs();pos=de.detach().amax(-1)<cfg['positive_radius']
                        if rgb:
                            rect=torch.cat((o[i],o[i]+z[i]),-1);gt_edges=box_edges(gt);cv=visible(gt_edges,rect);margin=(cfg['margin_px']/dims);safe=torch.cat((gt_edges[:,:2]-margin,gt_edges[:,2:]+margin),-1).clamp(0,1)
                            gap=(F.relu(rect[:,:2]-safe[:,:2])+F.relu(safe[:,2:]-rect[:,2:])).sum(-1)
                            if pos.any():
                                losses['coverage'].append((1-cv[pos]).mean());losses['margin'].append((gap[pos]*10).mean());losses['compact'].append(((gap[pos].detach()<1e-4).float()*(z[i,pos,0]*w/hi).square()).mean())
                            # Location-quality target uses the base crop so duplicate fine/recovery
                            # hypotheses at one center do not impose contradictory quality labels.
                            base_z=L[i,mid,None]/dims;base_o=torch.minimum((md-base_z/2).clamp_min(0),1-base_z);base_cov=visible(gt_edges,torch.cat((base_o,base_o+base_z),-1))
                            if compact:
                                qtar=ct.quality_target(md,mw,gt,1/max(r['hw']))*pos
                            else:
                                qtar=(base_cov.detach()*torch.exp(-de.detach().norm(dim=-1)/.05))*pos
                        else:qtar=torch.exp(-de.detach().norm(dim=-1)/.05)*pos
                        if pos.any():
                            losses['candidate_center'].append(F.smooth_l1_loss(md[pos]*10,gt[pos,:2]*10,beta=.1));losses['candidate_size'].append(F.smooth_l1_loss(mw[pos].clamp_min(1e-5).log(),gt[pos,2:].clamp_min(1e-5).log(),beta=.2));losses['uncertainty'].append(pinball(de[pos].detach(),me[pos]).mean()*10)
                            if rgb and len(rb)==len(tb)==1:
                                target=((t['grid'][i]-tb[0,:2]).square().sum(-1)).masked_fill(~t['valid'][i],1e9).argmin();logits=(r['desc'][i,mid[pos]]@t['desc'][i].T)/.15+F.logsigmoid(t['logit'][i])[None];logits=logits.masked_fill(~t['valid'][i][None],-1e4);losses['association'].append(-logits.log_softmax(-1)[:,target].mean())
                    losses['candidate_quality'].append(F.binary_cross_entropy_with_logits(qlog,qtar.detach()))
        zero=(r['quality'].sum()+t['quality'].sum()+L.sum())*0
        aux={key:torch.stack(v).mean() if v else zero for key,v in losses.items()}
        if rq_on and training:
            aux.update(refine_losses(r,t,batch,c,wh,L,dims,raw_score,score,feedback_info,rq))
        o,z,cc,wp=[x.detach().clone() for x in (o,z,cc,wp)];desc=gather(r['desc'],chosen).detach().clone();assisted=torch.zeros_like(chosen,dtype=torch.bool)
        prob=cfg['assist_prob']*max(0.,1-epoch/max(cfg['assist_epochs'],1)) if training else 0.
        if k==1 and prob>0:
            # A missed sole ROI can be replaced during warmup only. Keep the
            # predicted proposal losses above; no GT path during inference.
            chosen=chosen.clone()
            for i in range(b):
                gt=batch['rgb_bboxes'][batch['rgb_batch_idx']==i]
                if len(gt)!=1:continue
                bb=gt[0]
                if visible(box_edges(bb),torch.cat((o[i,0],o[i,0]+z[i,0])))>=.95:continue
                if torch.rand((),device=o.device)>=prob:continue
                side=((bb[2:]*dims).amax()*context+2*cfg['margin_px']).clamp(lo,hi)
                ex=side/dims;center=bb[:2]
                z[i,0]=ex;o[i,0]=torch.minimum((center-ex/2).clamp_min(0),1-ex)
                cc[i,0]=center;wp[i,0]=bb[2:];assisted[i,0]=True
                sem=batch['rgb_semantic_bboxes'][batch['rgb_batch_idx']==i][0,:2]
                ix=((r['grid'][i]-sem).square().sum(-1)).masked_fill(~r['valid'][i],1e9).argmin()
                chosen[i,0]=ix;desc[i,0]=r['desc'][i,ix].detach()
        elif compact and not soft and prob>0:
            # Losses above always supervise predicted windows. Assistance is training-only;
            # reselect ROI2 AFTER replacement so it cannot overlap ROI1 when feasible.
            chosen=chosen.clone()
            all_o,all_z=ct.windows(c.detach(),L.detach(),dims)
            for i in range(b):
                gt=batch['rgb_bboxes'][batch['rgb_batch_idx']==i]
                if len(gt)!=1 or torch.rand((),device=o.device)>=prob:continue
                bb=gt[0]
                if visible(box_edges(bb),torch.cat((o[i,0],o[i,0]+z[i,0])))>=.95:continue
                side=((bb[2:]*dims).amax()*context+2*cfg['margin_px']).clamp(lo,hi)
                ex=side/dims;center=bb[:2]
                z[i,0]=ex;o[i,0]=torch.minimum((center-ex/2).clamp_min(0),1-ex)
                cc[i,0]=center;wp[i,0]=bb[2:];assisted[i,0]=True
                sem=batch['rgb_semantic_bboxes'][batch['rgb_batch_idx']==i][0,:2]
                ix=((r['grid'][i]-sem).square().sum(-1)).masked_fill(~r['valid'][i],1e9).argmin()
                chosen[i,0]=ix;desc[i,0]=r['desc'][i,ix].detach()
                j=ct.second_index(all_o[i:i+1],all_z[i:i+1],score[i:i+1],r['valid'][i:i+1],ix.reshape(1),o[i:i+1,0],z[i:i+1,0])[0]
                chosen[i,1]=j;o[i,1]=all_o[i,j];z[i,1]=all_z[i,j]
                cc[i,1]=c[i,j].detach();wp[i,1]=wh[i,j].detach();desc[i,1]=r['desc'][i,j].detach()
        elif prob>0:
            for i in range(b):
                gt=batch['rgb_bboxes'][batch['rgb_batch_idx']==i]
                if len(gt)==1 and torch.rand((),device=o.device)<prob:
                    bb=gt[0];side=((bb[2:]*dims).amax()*context+2*cfg['margin_px']).clamp(lo,hi);ex=side/dims;center=bb[:2]+(torch.rand(2,device=o.device)-.5)*ex*.2
                    z[i,1]=ex;o[i,1]=torch.minimum((center-ex/2).clamp_min(0),1-ex);cc[i,1]=bb[:2];wp[i,1]=bb[2:];assisted[i,1]=True
                    sem=batch['rgb_semantic_bboxes'][batch['rgb_batch_idx']==i][0,:2];ix=((r['grid'][i]-sem).square().sum(-1)).argmin();desc[i,1]=r['desc'][i,ix].detach()
                    if soft:
                        ix=((r['grid'][i]-sem).square().sum(-1)).masked_fill(~r['valid'][i],1e9).argmin();desc[i,1]=r['desc'][i,ix].detach();chosen=chosen.clone();chosen[i,1]=ix
        anchor=((cc-o)/z).clamp(.01,.99)
        # Three separate modes, local aggregation of center/size, no global centroid.
        match=torch.einsum('bkd,bnd->bkn',desc,t['desc'].detach())/.15+F.logsigmoid(t['logit'].detach())[:,None]+.5*F.logsigmoid(t['quality'].detach())[:,None]
        match=match.masked_fill(~t['valid'][:,None],-1e4);work=match.clone();hh,ww=t['hw'];g=t['grid'];hc=[];hw=[];he=[];hp=[]
        for _ in range(cfg['hypotheses']):
            idx=work.argmax(-1);peak=gather(g,idx);dist=(g[:,None]-peak[:,:,None]).abs()*g.new_tensor([ww,hh]);local=(dist.amax(-1)<=cfg['peak_radius'])&t['valid'][:,None];p=match.masked_fill(~local,-1e4).softmax(-1)
            hc.append(torch.einsum('bkn,bnd->bkd',p,t['center'].detach()));hw.append(torch.einsum('bkn,bnd->bkd',p,t['wh'].detach().clamp_min(1e-5).log()).exp());he.append(torch.einsum('bkn,bnd->bkd',p,t['sigma'].detach()));hp.append(match.gather(-1,idx[...,None]).squeeze(-1));work=work.masked_fill(dist.amax(-1)<=cfg['peak_radius']*2,-1e4)
        hc=torch.stack(hc,2);hw=torch.stack(hw,2);he=torch.stack(he,2);hp=torch.stack(hp,2).softmax(-1)
        spread=(cfg['context']*hw+2*cfg['uncertainty_margin']*he).clamp(.02,1.);tc=hc[:,:,0];tw=hw[:,:,0];ts=he[:,:,0];scales=(z[:,:,None]*hw/wp[:,:,None].clamp_min(1e-5)).clamp(.025,1.5)
        conf=t['logit'].detach().sigmoid().amax(-1)[:,None,None];prior=(conf*scales[:,:,0]+(1-conf)*z).clamp(.025,1.2)
        prob=match.softmax(-1)
        return dict(**({'rq_info':rq_info} if rq_on else {}),origin=o,extent=z,anchor=anchor,prior=prior,tir_prob=prob,tir_center=tc,tir_sigma=ts,tir_search_extent=spread[:,:,0],tir_target_wh=tw,assisted=assisted,score=score.gather(1,chosen),pred_extent=z,aux=aux,range_loss=aux['coverage']+aux['margin'],hyp_center=hc,hyp_extent=spread,hyp_scale=scales,hyp_prob=hp,selected_center=cc,selected_index=chosen.detach(),selected_error=gather(err,chosen).detach(),selected_quality=r['quality'].sigmoid().gather(1,chosen).detach())


    def select_regions(self,r,t,batch,epoch,training):  # AGLP_EXACT_INTERFACE_V1
        cfg=self.cfg;b,n=r['logit'].shape;h,w=batch['rgb_img'].shape[-2:];k=int(cfg['topk'])
        dims=r['center'].new_tensor([w,h]); c=sem_to_high(batch,r['center']);wh=sem_to_high(batch,r['center'],r['wh']);err=sem_to_high(batch,r['center'],r['sigma'])
        compact=ct.enabled(cfg); cp=cfg.get('compact_top2',{}); soft=compact and cp.get('selection','hard')=='soft'
        context=cp.get('context',1.5) if compact else cfg['context']
        uncertainty=cp.get('uncertainty_margin',1.25) if compact else cfg['uncertainty_margin']
        raw=context*(wh*dims).amax(-1)+2*uncertainty*(err*dims).amax(-1)+2*cfg['margin_px']
        # Smooth clip: approaches linear inside range, preserves a gradient near bounds.
        lo=float(cfg['min_crop']);hi=float(min(cfg['max_crop'],h,w));temp=cfg['range_softness']
        L=lo+temp*(F.softplus((raw-lo)/temp)-F.softplus((raw-hi)/temp))
        # Candidate pool includes peaks even before quality becomes calibrated.
        score=(r['logit'].sigmoid()*r['quality'].sigmoid()).masked_fill(~r['valid'],-1)
        # ACRI-RQ: keep legacy path identical when disabled.
        rq=cfg.get('refine',{});rq_on=bool(rq.get('enabled',False));rq_info=None
        raw_score=score
        if rq_on:
            evidence,feedback_info=response_feedback(r,t,rq)
            score=(raw_score*(1+float(rq['feedback_alpha'])*evidence)).masked_fill(~r['valid'],-1)
        if k==1:
            # Select exactly one RGB proposal before any recovery/pair scoring.
            n_pool=min(cfg['candidate_pool'],n)
            chosen=score.argmax(1,keepdim=True)
            cc=gather(c,chosen);wp=gather(wh,chosen)
            z=L.gather(1,chosen)[...,None]/dims
            o=torch.minimum((cc-z/2).clamp_min(0),1-z)
        elif compact and not soft:
            if rq_on:raise ValueError('compact_top2 and legacy ACRI-RQ cannot be enabled together')
            n_pool=min(cfg['candidate_pool'],n)
            chosen,o,z=ct.select(c,L,dims,score,r['valid']);cc=gather(c,chosen);wp=gather(wh,chosen)
        else:
            n_pool=min(cfg['candidate_pool'],n);ids=score.topk(n_pool,1).indices
            if rq_on:
                # Record actual pre-selection pool (not GT-selected regions).
                raw_ids=raw_score.topk(n_pool,1).indices
                audit_ids=torch.cat((raw_ids[:,:1],ids[:,:1],raw_ids,ids),1)
                audit_c=gather(c,audit_ids).detach();audit_z=L.gather(1,audit_ids).detach()[...,None]/dims
                audit_o=torch.minimum((audit_c-audit_z/2).clamp_min(0),1-audit_z)
                rq_info=dict(pool_size=n_pool,centers=audit_c,origins=audit_o,extents=audit_z,valid=r['valid'].gather(1,audit_ids).detach(),changed=(audit_ids[:,0]!=audit_ids[:,1]),strength=feedback_info['strength'].flatten().detach())
            # Distinct candidate indices and physical crop centers. Expand the pool
            # outside the first response cluster instead of choosing its enlarged copy.
            diverse=bool(cfg.get('center_diversity',False));j1=ids[:,0]
            if diverse:
                first_c=gather(c,j1[:,None]);first_l=L.gather(1,j1[:,None]);sep=torch.maximum(first_l*cfg.get('center_sep_fraction',.12),first_l.new_full(first_l.shape,cfg.get('center_sep_px',48.)))
                distance=((c-first_c)*dims).norm(dim=-1)
                outside=r['valid']&(distance>=sep)
                extra_ids=score.masked_fill(~outside,-1e4).topk(n_pool,1).indices
                ids=torch.cat((ids,extra_ids),1);n_pool=ids.shape[1]
            base_c=gather(c,ids);base_l=L.gather(1,ids);base_s=score.gather(1,ids)
            # Fine and recovery alternatives at same or different centers.
            centers=torch.cat((base_c,base_c),1);sides=torch.cat((base_l,lo+(hi-lo)*(1-(1-(base_l-lo)/(hi-lo)).clamp(0,1)/cfg['recovery_expand'])),1)
            ext=sides[...,None]/dims;orig=torch.minimum((centers-ext/2).clamp_min(0),1-ext)
            # Marginal probability mass on a compact pool of response positions; no hard overlap veto.
            mass_ids=r['logit'].masked_fill(~r['valid'],-1e4).topk(min(128,n),1).indices
            mass_c=gather(c,mass_ids).detach();mass=r['logit'].gather(1,mass_ids).detach().softmax(-1)
            if rq_on:
                mass_logits=r['logit']+torch.log1p(float(rq['feedback_alpha'])*evidence.detach())
                mass_ids=mass_logits.masked_fill(~r['valid'],-1e4).topk(min(128,n),1).indices
                mass_c=gather(c,mass_ids).detach();mass=mass_logits.gather(1,mass_ids).detach().softmax(-1)
            inside=((mass_c[:,None]>=orig.detach()[:,:,None])&(mass_c[:,None]<= (orig+ext).detach()[:,:,None])).all(-1)
            extra=(inside&~inside[:,0:1]).float().mul(mass[:,None]).sum(-1)
            # Keep the second ROI useful even if all mass is already in ROI1.
            alt=torch.cat((base_s,base_s),1).detach()+cfg['complement_weight']*extra+torch.cat((torch.zeros_like(base_s),torch.full_like(base_s,.02)),1)
            alt[:,0]=-1e4
            if diverse:
                # Measure the actual window center after boundary adjustment as well
                # as the predicted target center; a different index alone is insufficient.
                crop_center=orig.detach()+ext.detach()/2
                cd=((crop_center-crop_center[:,:1])*dims).norm(dim=-1)
                pd=((centers.detach()-centers[:,:1].detach())*dims).norm(dim=-1)
                all_ids=torch.cat((ids,ids),1);valid_pool=r['valid'].gather(1,all_ids)
                distinct=valid_pool&(all_ids!=j1[:,None])&(cd>1.)&(pd>1.)
                allowed=distinct&(cd>=sep)&(pd>=sep)
                # If no candidate meets the full margin, relax it but never select
                # a duplicate center when a distinct valid alternative exists.
                allowed=torch.where(allowed.any(1,keepdim=True),allowed,distinct)
                alt=alt+cfg.get('center_diversity_weight',.15)*(1-torch.exp(-.5*(cd/sep.clamp_min(1.)).square()))
                # Degenerate response maps may have no distinct center at all.
                # Report this fallback instead of inventing a background target.
                alt=torch.where(allowed.any(1,keepdim=True),alt.masked_fill(~allowed,-1e4),alt)
            if soft:
                # Preserve the original recovery + marginal mass + center diversity
                # ranking. Penalize actual crop overlap, not target-center overlap.
                alt=ct.soft_overlap_score(alt,orig,ext,float(cp.get('overlap_lambda',1.0)))
                # Do not let an invalid/padded site win over a valid alternative.
                valid_pool=r['valid'].gather(1,torch.cat((ids,ids),1))
                distinct_pool=valid_pool&(torch.cat((ids,ids),1)!=ids[:,:1])
                # Prefer valid distinct sites; keep the original center-diversity
                # mask when it has a feasible alternative.
                keep=torch.where(distinct_pool.any(1,keepdim=True),distinct_pool,valid_pool)
                alt=torch.where(keep.any(1,keepdim=True),alt.masked_fill(~keep,-float('inf')),alt)
            j2=alt.argmax(1)
            if rq_on:
                if not diverse:raise ValueError('ACRI-RQ requires center_diversity')
                j2,fallback,ratio=choose_second(base_s,ids,valid_pool,distinct,allowed,extra,cd,sep,n_pool,rq)
                rq_info.update(fallback=fallback.detach(),ratio=ratio.detach())
            sel=torch.stack((torch.zeros_like(j2),j2),1)
            chosen=ids.gather(1,sel%n_pool);o=gather(orig,sel);z=gather(ext,sel);cc=gather(c,chosen);wp=gather(wh,chosen)
        # Real selected and hard candidates supervised before any GT replacement.
        losses={key:[] for key in ('candidate_center','candidate_size','candidate_quality','uncertainty','coverage','margin','compact','association')}
        if training:
            for i in range(b):
                rb=batch['rgb_bboxes'][batch['rgb_batch_idx']==i];tb=batch['tir_bboxes'][batch['tir_batch_idx']==i]
                for mod,boxes in ((r,rb),(t,tb)):
                    rgb=mod is r; mid=chosen[i] if rgb else mod['logit'][i].masked_fill(~mod['valid'][i],-1e4).topk(min(n_pool,n)).indices[:2]
                    md= c[i,mid] if rgb else mod['center'][i,mid];mw=wh[i,mid] if rgb else mod['wh'][i,mid];me=err[i,mid] if rgb else mod['sigma'][i,mid]
                    qlog=mod['quality'][i,mid];qtar=torch.zeros_like(qlog)
                    if len(boxes):
                        dist=(md[:,None]-boxes[None,:,:2]).abs();nearest=dist.detach().amax(-1).argmin(1);gt=boxes[nearest];de=(md-gt[:,:2]).abs();pos=de.detach().amax(-1)<cfg['positive_radius']
                        if rgb:
                            rect=torch.cat((o[i],o[i]+z[i]),-1);gt_edges=box_edges(gt);cv=visible(gt_edges,rect);margin=(cfg['margin_px']/dims);safe=torch.cat((gt_edges[:,:2]-margin,gt_edges[:,2:]+margin),-1).clamp(0,1)
                            gap=(F.relu(rect[:,:2]-safe[:,:2])+F.relu(safe[:,2:]-rect[:,2:])).sum(-1)
                            if pos.any():
                                losses['coverage'].append((1-cv[pos]).mean());losses['margin'].append((gap[pos]*10).mean());losses['compact'].append(((gap[pos].detach()<1e-4).float()*(z[i,pos,0]*w/hi).square()).mean())
                            # Location-quality target uses the base crop so duplicate fine/recovery
                            # hypotheses at one center do not impose contradictory quality labels.
                            base_z=L[i,mid,None]/dims;base_o=torch.minimum((md-base_z/2).clamp_min(0),1-base_z);base_cov=visible(gt_edges,torch.cat((base_o,base_o+base_z),-1))
                            if compact:
                                qtar=ct.quality_target(md,mw,gt,1/max(r['hw']))*pos
                            else:
                                qtar=(base_cov.detach()*torch.exp(-de.detach().norm(dim=-1)/.05))*pos
                        else:qtar=torch.exp(-de.detach().norm(dim=-1)/.05)*pos
                        if pos.any():
                            losses['candidate_center'].append(F.smooth_l1_loss(md[pos]*10,gt[pos,:2]*10,beta=.1));losses['candidate_size'].append(F.smooth_l1_loss(mw[pos].clamp_min(1e-5).log(),gt[pos,2:].clamp_min(1e-5).log(),beta=.2));losses['uncertainty'].append(pinball(de[pos].detach(),me[pos]).mean()*10)
                            if rgb and len(rb)==len(tb)==1:
                                target=((t['grid'][i]-tb[0,:2]).square().sum(-1)).masked_fill(~t['valid'][i],1e9).argmin();logits=(r['desc'][i,mid[pos]]@t['desc'][i].T)/.15+F.logsigmoid(t['logit'][i])[None];logits=logits.masked_fill(~t['valid'][i][None],-1e4);losses['association'].append(-logits.log_softmax(-1)[:,target].mean())
                    losses['candidate_quality'].append(F.binary_cross_entropy_with_logits(qlog,qtar.detach()))
        zero=(r['quality'].sum()+t['quality'].sum()+L.sum())*0
        aux={key:torch.stack(v).mean() if v else zero for key,v in losses.items()}
        if rq_on and training:
            aux.update(refine_losses(r,t,batch,c,wh,L,dims,raw_score,score,feedback_info,rq))
        o,z,cc,wp=[x.detach().clone() for x in (o,z,cc,wp)];desc=gather(r['desc'],chosen).detach().clone();assisted=torch.zeros_like(chosen,dtype=torch.bool)
        prob=cfg['assist_prob']*max(0.,1-epoch/max(cfg['assist_epochs'],1)) if training else 0.
        if k==1 and prob>0:
            # A missed sole ROI can be replaced during warmup only. Keep the
            # predicted proposal losses above; no GT path during inference.
            chosen=chosen.clone()
            for i in range(b):
                gt=batch['rgb_bboxes'][batch['rgb_batch_idx']==i]
                if len(gt)!=1:continue
                bb=gt[0]
                if visible(box_edges(bb),torch.cat((o[i,0],o[i,0]+z[i,0])))>=.95:continue
                if torch.rand((),device=o.device)>=prob:continue
                side=((bb[2:]*dims).amax()*context+2*cfg['margin_px']).clamp(lo,hi)
                ex=side/dims;center=bb[:2]
                z[i,0]=ex;o[i,0]=torch.minimum((center-ex/2).clamp_min(0),1-ex)
                cc[i,0]=center;wp[i,0]=bb[2:];assisted[i,0]=True
                sem=batch['rgb_semantic_bboxes'][batch['rgb_batch_idx']==i][0,:2]
                ix=((r['grid'][i]-sem).square().sum(-1)).masked_fill(~r['valid'][i],1e9).argmin()
                chosen[i,0]=ix;desc[i,0]=r['desc'][i,ix].detach()
        elif compact and not soft and prob>0:
            # Losses above always supervise predicted windows. Assistance is training-only;
            # reselect ROI2 AFTER replacement so it cannot overlap ROI1 when feasible.
            chosen=chosen.clone()
            all_o,all_z=ct.windows(c.detach(),L.detach(),dims)
            for i in range(b):
                gt=batch['rgb_bboxes'][batch['rgb_batch_idx']==i]
                if len(gt)!=1 or torch.rand((),device=o.device)>=prob:continue
                bb=gt[0]
                if visible(box_edges(bb),torch.cat((o[i,0],o[i,0]+z[i,0])))>=.95:continue
                side=((bb[2:]*dims).amax()*context+2*cfg['margin_px']).clamp(lo,hi)
                ex=side/dims;center=bb[:2]
                z[i,0]=ex;o[i,0]=torch.minimum((center-ex/2).clamp_min(0),1-ex)
                cc[i,0]=center;wp[i,0]=bb[2:];assisted[i,0]=True
                sem=batch['rgb_semantic_bboxes'][batch['rgb_batch_idx']==i][0,:2]
                ix=((r['grid'][i]-sem).square().sum(-1)).masked_fill(~r['valid'][i],1e9).argmin()
                chosen[i,0]=ix;desc[i,0]=r['desc'][i,ix].detach()
                j=ct.second_index(all_o[i:i+1],all_z[i:i+1],score[i:i+1],r['valid'][i:i+1],ix.reshape(1),o[i:i+1,0],z[i:i+1,0])[0]
                chosen[i,1]=j;o[i,1]=all_o[i,j];z[i,1]=all_z[i,j]
                cc[i,1]=c[i,j].detach();wp[i,1]=wh[i,j].detach();desc[i,1]=r['desc'][i,j].detach()
        elif prob>0:
            for i in range(b):
                gt=batch['rgb_bboxes'][batch['rgb_batch_idx']==i]
                if len(gt)==1 and torch.rand((),device=o.device)<prob:
                    bb=gt[0];side=((bb[2:]*dims).amax()*context+2*cfg['margin_px']).clamp(lo,hi);ex=side/dims;center=bb[:2]+(torch.rand(2,device=o.device)-.5)*ex*.2
                    z[i,1]=ex;o[i,1]=torch.minimum((center-ex/2).clamp_min(0),1-ex);cc[i,1]=bb[:2];wp[i,1]=bb[2:];assisted[i,1]=True
                    sem=batch['rgb_semantic_bboxes'][batch['rgb_batch_idx']==i][0,:2];ix=((r['grid'][i]-sem).square().sum(-1)).argmin();desc[i,1]=r['desc'][i,ix].detach()
                    if soft:
                        ix=((r['grid'][i]-sem).square().sum(-1)).masked_fill(~r['valid'][i],1e9).argmin();desc[i,1]=r['desc'][i,ix].detach();chosen=chosen.clone();chosen[i,1]=ix
        anchor=((cc-o)/z).clamp(.01,.99)
        return dict(**({'rq_info':rq_info} if rq_on else {}),origin=o,extent=z,anchor=anchor,assisted=assisted,score=score.gather(1,chosen),pred_extent=z,aux=aux,range_loss=aux['coverage']+aux['margin'],selected_center=cc,selected_index=chosen.detach(),selected_error=gather(err,chosen).detach(),selected_quality=r['quality'].sigmoid().gather(1,chosen).detach()), ReferenceQuery(desc,wp)


def pinball(residual,prediction,tau=.9):
    e=residual-prediction
    return torch.maximum(tau*e,(tau-1)*e)
