"""Standalone AGLP model using only the original base YOLO detector API."""
from copy import deepcopy
import torch
from torch import nn
from torchvision.ops import nms
from models.rgbt_model import RGBTDetectionModel
from engine.evaluator import postprocess_predictions
from .acri import ACRI
from .acri_refine import diagnostic_counts
from .postprocess_refine import local_reliability, finish as finish_cross_roi
from .alga import ALGA, flat
from .region_interface import RegionGeometry, SemanticField, PriorSettings, alignment_view  # AGLP_EXACT_INTERFACE_V1
from .ablation import FixedCandidates, IdentityGeometry
from .alignment_prior import build_fixed_prior, identity_diagnostics
from .settings import choices, validate
from .tir_reuse import settings as reuse_settings, remove_local_prefix, tail_forward, resolve as resolve_thermal
from .geometry import grid, sample, source_mask, high_to_sem, local_labels, pair_gt, box_edges, visible, iou, square_context


# AGLP_AUTO_PYRAMID_V1
@torch.no_grad()
def discover_aglp_pyramid(d):
    # Probe actual backbone outputs; do not update BN or consume random numbers.
    states = [(module, module.training) for module in d.modules()]
    param = next(d.parameters())
    size = 256
    x = torch.zeros(1, 3, size, size, device=param.device, dtype=param.dtype)
    try:
        d.eval()
        r = d.forward_rgb_backbone(x)
        t = d.forward_tir_backbone(x)
    finally:
        for module, training in states:
            module.training = training

    def stride(i):
        a, b = r[i], t[i]
        if not (torch.is_tensor(a) and torch.is_tensor(b) and a.ndim == 4 and a.shape == b.shape):
            raise ValueError(f'AGLP requires matching RGB/TIR backbone features at layer {i}')
        h, w = a.shape[-2:]
        if size % h or size % w or h != w:
            raise ValueError(f'Unexpected feature shape at layer {i}: {a.shape}')
        return size // h

    ids = list(d.fusion_indices)
    strides = [stride(i) for i in ids]
    if strides != [8, 16, 32]:
        raise ValueError(f'AGLP requires P3/P4/P5 (8/16/32); got {list(zip(ids, strides))}')
    p3 = ids[0]
    candidates = [i for i in range(p3) if torch.is_tensor(r[i]) and r[i].ndim == 4
                  and tuple(r[i].shape[-2:]) == (size//4, size//4)]
    if not candidates:
        raise ValueError('AGLP requires a stride-4 P2 backbone feature')
    p2 = candidates[-1]
    stride(p2)
    return p2, p3, int(r[p2].shape[1]), [int(r[i].shape[1]) for i in ids]


class AGLP(nn.Module):
    architecture='aglp_acri_alga_agfr_v1'
    def __init__(self,cfg,pretrained=True,verbose=True):
        super().__init__(); validate(cfg); self.cfg=cfg; m=cfg['model']; self.epoch=0; self.nc=1; self.names={0:'UAV'}
        self.detector=RGBTDetectionModel(model_name=m['name'],nc=1,pretrained=pretrained,fusion='add',align_mode='bilinear',names=self.names,verbose=verbose)
        self.end2end=self.detector.end2end
        self.p2,self.p3,c2,channels=discover_aglp_pyramid(self.detector)

        rgb_layers=list(self.detector.model)[:self.detector.backbone_len]
        tir_layers=list(self.detector.tir_backbone)

        if not 0 <= self.p2 < self.p3 < min(len(rgb_layers),len(tir_layers)):
            raise ValueError('Unexpected global pyramid layout')

        removed_rgb=sum(
            p.numel()
            for layer in rgb_layers[self.p3+1:]
            for p in layer.parameters()
        )

        removed_tir=sum(
            p.numel()
            for layer in tir_layers[self.p3+1:]
            for p in layer.parameters()
        )

        self.global_rgb=deepcopy(
            nn.ModuleList(rgb_layers[:self.p3+1])
        )

        self.global_tir=deepcopy(
            nn.ModuleList(tir_layers[:self.p3+1])
        )

        if verbose:
            print(f'[AGFR PRUNED] Global Backbone ends at P3 layer={self.p3}')
            print(f'[AGFR PRUNED] Removed RGB params={removed_rgb:,}')
            print(f'[AGFR PRUNED] Removed TIR params={removed_tir:,}')
            print(f'[AGFR PRUNED] Total removed={(removed_rgb+removed_tir)/1e6:.6f} M')
        c3=channels[0]
        if verbose:print(f'[AGLP AUTO PYRAMID] P2={self.p2} C={c2}; P3/P4/P5={list(zip(self.detector.fusion_indices,channels))}')
        self.use_acri,self.use_alga,self.fusion_mode,fixed_side=choices(m)
        self.use_reliability_fusion=self.use_alga and self.fusion_mode=='reliability'
        self.strict_no_align=not self.use_alga
        self.no_alga_geometry='identity'
        self.acri=ACRI(c3,m['acri']) if self.use_acri else FixedCandidates(c3,m['acri'],fixed_side)
        self.alga=ALGA(c3,m['alga'],c2) if self.use_alga else IdentityGeometry()
        if self.use_alga and not self.use_acri:
            self.alga.prior_head=FixedCandidates(c3,m['acri'],fixed_side)
        # No global thermal features are consumed in the strict neither-module baseline.
        if not (self.use_acri or self.use_alga):self.global_tir=None
        self.fusion_gate=nn.ModuleList([nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,1)) for _ in range(3)] if self.use_reliability_fusion else [])
        for gate in self.fusion_gate:nn.init.zeros_(gate[-1].weight);nn.init.zeros_(gate[-1].bias)
        if self.fusion_mode=='concat':
            self.concat_reduce=nn.ModuleList([nn.Conv2d(2*c,c,1,bias=False) for c in channels])
            # Initialize as masked Add, then learn the channel mixing.
            with torch.no_grad():
                for c,conv in zip(channels,self.concat_reduce):
                    eye=torch.eye(c,device=conv.weight.device,dtype=conv.weight.dtype)
                    conv.weight.copy_(torch.cat((eye,eye),1)[:,:,None,None])
        self.interface_decoupled=cfg.get('decoupling',{}).get('enabled',True)
        if verbose:
            print(f'[AGLP_JIEOU] ACRI={self.use_acri} ALGA={self.use_alga} fusion={self.fusion_mode} decoupled={self.interface_decoupled}')
            if self.strict_no_align:print('[STRICT NO ALIGN] direct normalized ROI crop; no thermal prior, square context or feature warp')
            if self.fusion_mode=='reliability' and not self.use_alga:print('[FUSION] reliability requires geometry quality; ALGA disabled -> masked Add (weight=1)')
        self.monitor=False
        self.num_rois=m['acri']['topk'];self.size=m['local_input']; self.min_visible=m['min_visible']
        for key in ('box','cls','dfl'):setattr(self.detector.args,key,float(cfg['loss'][key]))
        self.detector.args.epochs=int(cfg['train']['epochs'])
        self.reuse_cfg=reuse_settings(cfg)
        self.tir_cut=0 if self.reuse_cfg['level']=='p1' else self.p2
        self.tir_stride=2 if self.reuse_cfg['level']=='p1' else 4
        # Verify P1 actual stride before deleting any modules.
        states=[(mod,mod.training) for mod in self.global_tir.modules()]
        with torch.no_grad():
            self.global_tir.eval()
            try:
                x0=next(self.global_tir.parameters()).new_zeros(1,3,64,64)
                _,tmp=self.detector._run_layers(self.global_tir,x0)
                if tuple(tmp[self.tir_cut].shape[-2:])!=(64//self.tir_stride,)*2:raise ValueError('AGFR unexpected shared feature stride')
            finally:
                for mod,state in states:mod.training=state
        self.removed_tir_params=remove_local_prefix(self.detector,self.tir_cut)
        if verbose: print(f'[AGFR] TIR {self.reuse_cfg["level"]} cut={self.tir_cut} stride={self.tir_stride}; early_crop={self.reuse_cfg["early_crop"]}; removed local prefix params={self.removed_tir_params}; RGB unchanged; Top-2')
    def set_epoch(self,e):self.epoch=e

    def encode(self,batch,training):
        b=len(batch['rgb_img']);k=self.num_rois;d=self.detector
        _,r=d._run_layers(self.global_rgb,batch['rgb_semantic_img']);r=r[self.p3]
        if self.global_tir is not None:
            _,t=d._run_layers(self.global_tir,batch['tir_img']);stem=t[self.tir_cut];t2=t[self.p2];t=t[self.p3]
        else:
            t=t2=None
        rm=source_mask(batch,'rgb',r)
        # Identity geometry still needs a TIR letterbox mask, not a thermal backbone.
        tm=source_mask(batch,'tir',t if t is not None else r)
        with torch.autocast(device_type=r.device.type,enabled=False):
            ro,to=self.acri(r,t,rm,tm)
            if self.interface_decoupled:
                regions,query=self.acri.select_regions(ro,to,batch,self.epoch,training)
                geometry=RegionGeometry.from_mapping(regions)
                if self.use_alga:
                    if self.use_acri:
                        prior=self.acri.prepare_tir_prior(geometry,query,SemanticField.from_mapping(to),PriorSettings.from_legacy(self.cfg['model']['acri']))
                    else:
                        to=self.alga.prior_head.observe(t,tm)
                        prior=build_fixed_prior(geometry,query,to)
                else:
                    prior=identity_diagnostics(geometry)
                align_input={**geometry.as_dict(),**prior}
                p={**regions,**prior}
            else:
                p=self.acri.proposals(ro,to,batch,self.epoch,training);align_input=p
        acquisition=self.acri.acquire_tir(stem,p,batch,self.cfg['model'],self.reuse_cfg,self.size//self.tir_stride)
        u=grid(self.size,self.size,batch['rgb_img'])[None];o=flat(p['origin']);z=flat(p['extent']);a=flat(p['anchor']);
        # Use a packed grid per original image to avoid materializing K copies of RGB1920.
        rg=(o[:,None,None]+u*z[:,None,None]).reshape(b,k*self.size,self.size,2)
        rgb=sample(batch['rgb_img'],rg).reshape(b,3,k,self.size,self.size).permute(0,2,1,3,4).reshape(b*k,3,self.size,self.size)
        rf=d.forward_rgb_backbone(rgb)
        gc=self.cfg['gradient'];gamma=gc['align_to_feature'];feedback=gc['det_to_geometry']*min(1.,max(0.,(self.epoch+1-gc['feedback_start'])/max(gc['feedback_ramp'],1))) if training else 0.
        g=self.alga(grad_scale(rf[self.p3],gamma),grad_scale(t,gamma),align_input,tm,grad_scale(rf[self.p2],gamma),grad_scale(t2,gamma),source_mask(batch,'tir',t2),feedback) if self.use_alga else self.alga(None,None,align_input,tm)
        a=g['anchor'].detach()
        # Only the continuous residual head receives scheduled detection-coordinate feedback.
        q=(o[:,None,None]+u*z[:,None,None]) if self.strict_no_align else (g['det_center'][:,None,None]+(u-a[:,None,None])*g['det_scale'][:,None,None])
        def packed_crop(image,coords):
            return sample(image,coords.reshape(b,k*self.size,self.size,2)).reshape(b,image.shape[1],k,self.size,self.size).permute(0,2,1,3,4).reshape(b*k,image.shape[1],self.size,self.size)
        # Keep the existing independent sx/sy correspondence. In the new mode,
        # the TIR backbone receives a real square crop, then its pyramid features
        # are warped internally to the original RGB-aligned coordinate system.
        valid=packed_crop(tm[:,None].float(),q).clamp(0,1)
        # Actual ACRI crop was acquired before ALGA. Keep it when it encloses
        # the ALGA square; otherwise reuse the same global shallow cache.
        tir_patch,so,sz,reuse_accept=resolve_thermal(acquisition,g,p,batch,self.cfg['model'],self.reuse_cfg,self.size//self.tir_stride)
        sq=so[:,None,None]+u*sz[:,None,None]
        square_valid=packed_crop(tm[:,None].float(),sq).clamp(0,1)
        # Raw crop is kept solely for existing preview/loss API; never encoded.
        tir=packed_crop(batch['tir_img'],sq)*square_valid
        tf=tail_forward(d.tir_backbone,self.tir_cut,tir_patch)
        for j in d.fusion_indices:
            fu=grid(*rf[j].shape[-2:],rf[j])[None]
            fq=g['det_center'][:,None,None]+(fu-a[:,None,None])*g['det_scale'][:,None,None]
            internal=(fq-so[:,None,None])/sz[:,None,None]
            tf[j]=sample(tf[j],internal).to(rf[j].dtype)
        # Reliability-conditioned Add with geometric validity mask.
        mode=getattr(self,"_fusion_test_mode","full")
        fused=[torch.zeros_like(v) if torch.is_tensor(v) else v for v in rf] if mode=="tir_only_fusion" else list(rf)
        weights=[];quality=g['quality_logit'].detach().sigmoid();fusion_ramp=min(1.,max(0.,(self.epoch+1-5)/15))
        for i,j in enumerate(d.fusion_indices):
            mask=torch.nn.functional.interpolate(valid,size=rf[j].shape[-2:],mode='area').to(rf[j].dtype)
            # Detached geometry prior; detector learns a bounded feature-dependent residual.
            summary=torch.stack((rf[j].detach().float().abs().mean((1,2,3)),tf[j].detach().float().abs().mean((1,2,3)),quality,mask.float().mean((1,2,3))),-1)
            if self.use_reliability_fusion:
                residual=self.fusion_gate[i](summary).float().squeeze(-1).tanh()*.35
                weight=(1-fusion_ramp)+fusion_ramp*(.1+.9*(quality+residual).clamp(0,1))
            else:
                weight=quality.new_ones(quality.shape)
            weights.append(weight)
            if self.fusion_mode=='concat':
                rgb_part=torch.zeros_like(rf[j]) if mode=='tir_only_fusion' else rf[j]
                tir_part=torch.zeros_like(tf[j]) if mode=='rgb_only_fusion' else tf[j]*mask
                fused[j]=self.concat_reduce[i](torch.cat((rgb_part,tir_part),1))
            elif mode=='rgb_only_fusion':fused[j]=rf[j]
            elif mode=='tir_only_fusion':fused[j]=tf[j]*mask*weight[:,None,None,None].to(rf[j].dtype)
            else:fused[j]=rf[j]+tf[j]*mask*weight[:,None,None,None].to(rf[j].dtype)
        raw=d.forward_head(fused)
        return raw,dict(p=p,g=g,ro=ro,to=to,rgb=rgb,tir=tir,valid=valid,tir_origin=so,tir_extent=sz,tir_square_valid=square_valid,tir_aligned_features=tf,weights=torch.stack(weights,1),shared=rf[self.p3],feedback=feedback,reuse_accept=reuse_accept,acquisition_origin=acquisition['origin'],acquisition_extent=acquisition['extent'])

    def forward(self,batch):
        raw,x=self.encode(batch,True);p,g=x['p'],x['g'];b=len(batch['rgb_img']);k=self.num_rois
        with torch.autocast(device_type=batch['rgb_img'].device.type,enabled=False):
            r=self.acri.supervise(x['ro'],batch['rgb_semantic_bboxes'],batch['rgb_batch_idx'])
            t=self.acri.supervise(x['to'],batch['tir_bboxes'],batch['tir_batch_idx']) if self.use_acri else r.new_zeros(())
            assoc=self.acri.association_loss(x['ro'],x['to'],batch)
            al,diag=self.alga.supervise(g,alignment_view(p) if self.interface_decoupled else p,batch,self.min_visible)
            if self.use_alga and not self.use_acri:
                al['fixed_prior_detection']=self.alga.prior_head.supervise(x['to'],batch['tir_bboxes'],batch['tir_batch_idx'])
            # Coverage / area regularization acts on non-detached proposal ranges, not detection sampling.
            l=self.cfg['loss']; proposal=r+t+l['association']*assoc+sum(l[name]*v for name,v in p['aux'].items()); align=sum((l.get('fixed_prior_detection',1.) if name=='fixed_prior_detection' else l[name])*v for name,v in al.items())
        labels=local_labels(batch,p['origin'],p['extent'],self.min_visible);labels.update(rgb_img=x['rgb'],tir_img=x['tir'])
        det,items=self.detector.loss(labels,preds=raw);det=det.sum()/max(b*k,1)
        ramp=min(1.,(self.epoch+1)/max(self.cfg['train']['align_warmup'],1));total=l['det']*det+l['proposal']*proposal+l['alignment']*ramp*align
        stats=dict(total=total.detach(),det=det.detach(),proposal=proposal.detach(),align=align.detach(),association=assoc.detach(),range_loss=p['range_loss'].detach(),**{f'align_{key}':v.detach() for key,v in al.items()})
        stats.update({(key if key.startswith('candidate_') else f'candidate_{key}'):v.detach() for key,v in p['aux'].items()})
        stats.update(geometry_quality=g['quality_logit'].detach().sigmoid().mean(),geometry_feedback=det.new_tensor(x['feedback']),**{f'tir_weight_p{j+3}':x['weights'][:,j].detach().mean() for j in range(3)})
        # Feature gradient probe (not a parameter-gradient measurement). Sparse monitoring only.
        stats.update(grad_det=det.new_zeros(()),grad_align=det.new_zeros(()),grad_cos=det.new_zeros(()),grad_probes=det.new_zeros(()))
        if self.monitor and self.use_alga:
            gd=torch.autograd.grad(l['det']*det,x['shared'],retain_graph=True,allow_unused=True)[0];ga=torch.autograd.grad(l['alignment']*ramp*align,x['shared'],retain_graph=True,allow_unused=True)[0]
            if gd is not None and ga is not None:
                gd=gd.detach().float().flatten();ga=ga.detach().float().flatten();dn=gd.norm();an=ga.norm();cos=(gd*ga).sum()/(dn*an).clamp_min(1e-12)
                if bool(torch.isfinite(torch.stack((dn,an,cos))).all()):stats.update(grad_det=dn,grad_align=an,grad_cos=cos,grad_probes=det.new_ones(()))
        stats.update(roi_px=(p['extent'][...,0]*batch['rgb_img'].shape[-1]).mean().detach(),tir_roi_w=(x['tir_extent'][:,0]*batch['tir_img'].shape[-1]).mean().detach(),tir_roi_h=(x['tir_extent'][:,1]*batch['tir_img'].shape[-2]).mean().detach(),positive=diag['positive'].float().mean().detach(),gt_assisted=p['assisted'].float().mean().detach(),tir_valid=x['valid'].mean().detach())
        stats.update(agfr_early_accept=x['reuse_accept'].float().mean().detach(),agfr_fallback=(~x['reuse_accept']).float().mean().detach() if self.reuse_cfg['early_crop'] else det.new_zeros(()),agfr_prior_side=(x['acquisition_extent'][...,0]*batch['tir_img'].shape[-1]).mean().detach())
        return total,stats

    @torch.no_grad()
    def predict(self,batch):
        raw,x=self.encode(batch,False);p=x['p'];k=self.num_rois;ev=self.cfg['eval'];s=self.size
        det=postprocess_predictions(raw,self.detector,ev['conf'],ev['iou'],ev['max_det']);hs,ws=batch['rgb_semantic_img'].shape[-2:]
        out=[]
        for i in range(len(batch['rgb_img'])):
            boxes=[];scores=[];classes=[];rq_quality=[];rq_ids=[]
            for j in range(k):
                r=det[i*k+j];bb=r['bboxes'].float().reshape(-1,2,2)/s
                if ev.get('cross_roi_mode','native')!='native':
                    reliability=local_reliability(bb,p['selected_quality'][i,j],ev)
                bb=bb*p['extent'][i,j]+p['origin'][i,j];bb=high_to_sem(batch,bb,i).clamp(0,1)*bb.new_tensor([ws,hs]);bb=bb.reshape(-1,4);ok=(bb[:,2:]>bb[:,:2]).all(1)
                boxes.append(bb[ok]);scores.append(r['conf'][ok].float());classes.append(r['cls'][ok].float())
                if ev.get('cross_roi_mode','native')!='native':
                    rq_quality.append(reliability[ok]);rq_ids.append(torch.full_like(r['cls'][ok],j,dtype=torch.long))
            boxes=torch.cat(boxes);scores=torch.cat(scores);classes=torch.cat(classes)
            if ev.get('cross_roi_mode','native')=='native':
                keep=nms(boxes,scores,ev['crop_nms_iou'])[:ev['max_det']]
                out.append(dict(bboxes=boxes[keep],conf=scores[keep],cls=classes[keep]))
            else:
                out.append(finish_cross_roi(boxes,scores,classes,torch.cat(rq_quality).reshape(-1),torch.cat(rq_ids).reshape(-1),ev))
        return out,x

    @torch.no_grad()
    def diagnostics(self,batch,x):
        p,g=x['p'],x['g'];b,k=p['origin'].shape[:2];o,z=p['origin'],p['extent'];a=g['anchor'].reshape(b,k,2);r,t,ok=pair_gt(batch)
        rr=torch.cat((o,o+z),-1); cov=visible(box_edges(r)[:,None],rr)>=self.min_visible
        # All RGB GT targets (including multi-target) counted separately by coverage.
        counts=dict(rgb_total=0,rgb_top1=0,rgb_topk=0)
        for i in range(b):
            rb=batch['rgb_bboxes'][batch['rgb_batch_idx']==i]; v=visible(box_edges(rb)[:,None],rr[i,None]);counts['rgb_total']+=len(rb);counts['rgb_top1']+=int((v[:,0]>=self.min_visible).sum());counts['rgb_topk']+=int((v.amax(1)>=self.min_visible).sum())
        c=g['center'].reshape(b,k,2); sc=g['scale'].reshape(b,k,2);cc=g['coarse_center'].reshape(b,k,2);cs=g['coarse_scale'].reshape(b,k,2)
        rlocal=(r[:,None,:2]-o)/z;rwh=r[:,None,2:]/z
        # Inverse-warp TIR GT into RGB local coords, equivalent IoU to forward-mapped RGB GT.
        ref=box_edges(torch.cat((rlocal,rwh),-1));pred=box_edges(torch.cat((a+(t[:,None,:2]-c)/sc,t[:,None,2:]/sc),-1));coarse=box_edges(torch.cat((a+(t[:,None,:2]-cc)/cs,t[:,None,2:]/cs),-1));fine=iou(ref,pred);co=iou(ref,coarse)
        # TIR native window origin can differ from target anchor.
        qo=c-a*sc;rect=torch.cat((qo,qo+sc),-1);tcov=visible(box_edges(t)[:,None],rect.clamp(0,1))>=self.min_visible
        eligible=ok[:,None]&cov; joint=eligible&tcov
        prior=p['tir_center']; pe=p['tir_search_extent']; prior_box=torch.cat((prior-pe/2,prior+pe/2),-1); prior_hit=visible(box_edges(t)[:,None],prior_box.clamp(0,1))>=self.min_visible
        prior_err=((prior-t[:,None,:2])*640).norm(dim=-1)
        true_scale=t[:,None,2:]/rwh.clamp_min(1e-6); scale_err=(sc.log()-true_scale.clamp_min(1e-6).log()).abs().mean(-1)
        counts.update(pair_total=int(ok.sum()),prior_covered=int((prior_hit&ok[:,None]).any(1).sum()),eligible=int(eligible.sum()),align_iou_sum=float((fine*eligible).sum()),coarse_iou_sum=float((co*eligible).sum()),align_top1_sum=float((fine[:,0]*eligible[:,0]).sum()),align_topk_best_sum=float((fine*eligible).amax(1).sum()),tir_covered=int((tcov&ok[:,None]).any(1).sum()),joint_covered=int(joint.any(1).sum()),prior_err_sum=float((prior_err*eligible).sum()),scale_err_sum=float((scale_err*eligible).sum()),roi_count=b*k,roi_px_sum=float((z[...,0]*batch['rgb_img'].shape[-1]).sum()),tir_w_sum=float((x['tir_extent'][:,0]*batch['tir_img'].shape[-1]).sum()),tir_h_sum=float((x['tir_extent'][:,1]*batch['tir_img'].shape[-2]).sum()),tir_valid_sum=float(x['valid'].mean((1,2,3)).sum()),roi_min_count=int((z[...,0]*batch['rgb_img'].shape[-1]<=self.cfg['model']['acri']['min_crop']+.01).sum()),roi_max_count=int((z[...,0]*batch['rgb_img'].shape[-1]>=self.cfg['model']['acri']['max_crop']-.01).sum()))
        # Additional validation diagnostics, all GT only after forward.
        a0=g['anchor0'].reshape(b,k,2);px=z*r.new_tensor([batch['rgb_img'].shape[-1],batch['rgb_img'].shape[-2]])
        before=((a0-rlocal)*px).norm(dim=-1);after=((a-rlocal)*px).norm(dim=-1)
        pc=g['p2_center'].reshape(b,k,2);ps=g['p2_scale'].reshape(b,k,2);p2=iou(ref,box_edges(torch.cat((a+(t[:,None,:2]-pc)/ps,t[:,None,2:]/ps),-1)))
        hc=p['hyp_center'];he=p['hyp_extent'];hb=torch.cat((hc-he/2,hc+he/2),-1);hit=(visible(box_edges(t)[:,None,None],hb.clamp(0,1))>=self.min_visible)
        de=(p['selected_center']-r[:,None,:2]).abs();cal=(de<=p['selected_error']).all(-1);qt=fine*visible(box_edges(t)[:,None],rect.clamp(0,1))*eligible;qe=(g['quality_logit'].sigmoid().reshape(b,k)-qt).abs()
        counts.update(anchor_before_sum=float((before*eligible).sum()),anchor_after_sum=float((after*eligible).sum()),p2_iou_sum=float((p2*eligible).sum()),hyp_hit=int((hit&ok[:,None,None]).any((1,2)).sum()),roi2_exclusive=counts['rgb_topk']-counts['rgb_top1'],candidate_center_sum=float((de[:,0]*r.new_tensor([batch['rgb_img'].shape[-1],batch['rgb_img'].shape[-2]])).norm(dim=-1).mul(ok).sum()),error_calibrated=int((cal&eligible).sum()),quality_error_sum=float((qe*ok[:,None]).sum()),quality_count=int(ok.sum())*k,quality_rank_hit=int((((p['selected_quality'][:,0]>=p['selected_quality'][:,1])==(cov[:,0].float()>=cov[:,1].float()))&ok&(cov[:,0]!=cov[:,1])).sum()),quality_rank_count=int((ok&(cov[:,0]!=cov[:,1])).sum()),**{f'weight_p{j+3}_sum':float(x['weights'][:,j].sum()) for j in range(3)})
        side=z[...,0]*batch['rgb_img'].shape[-1];lo=self.cfg['model']['acri']['min_crop'];hi=self.cfg['model']['acri']['max_crop'];counts.update(roi_near_min=int((side<=lo+16).sum()),roi_near_max=int((side>=hi-16).sum()),roi_lt480=int((side<480).sum()),roi_480_640=int(((side>=480)&(side<640)).sum()),roi_ge640=int((side>=640).sum()),error_x_calibrated=int(((de[...,0]<=p['selected_error'][...,0])&eligible).sum()),error_y_calibrated=int(((de[...,1]<=p['selected_error'][...,1])&eligible).sum()))
        # New metrics distinguish true square acquisition windows from the
        # internal aligned footprint (old AlignIoU and joint_coverage unchanged).
        so=x['tir_origin'].reshape(b,k,2);sz=x['tir_extent'].reshape(b,k,2);tr=torch.cat((so,so+sz),-1)
        rc=o+z/2;tc=so+sz/2
        rd=((rc[:,0]-rc[:,1])*r.new_tensor([batch['rgb_img'].shape[-1],batch['rgb_img'].shape[-2]])).norm(dim=-1)
        td=((tc[:,0]-tc[:,1])*r.new_tensor([batch['tir_img'].shape[-1],batch['tir_img'].shape[-2]])).norm(dim=-1)
        ri=iou(rr[:,0],rr[:,1]);ti=iou(tr[:,0],tr[:,1]);sqcov=visible(box_edges(t)[:,None],tr.clamp(0,1))>=self.min_visible
        association= torch.nn.functional.cosine_similarity(p['tir_prob'][:,0].float(),p['tir_prob'][:,1].float(),dim=-1,eps=1e-8)
        counts.update(roi_pair_count=b,rgb_center_distance_sum=float(rd.sum()),tir_center_distance_sum=float(td.sum()),rgb_same_center_count=int((rd<=1.).sum()),tir_same_center_count=int((td<=1.).sum()),rgb_pair_iou_sum=float(ri.sum()),tir_pair_iou_sum=float(ti.sum()),rgb_duplicate_index_count=int((p['selected_index'][:,0]==p['selected_index'][:,1]).sum()),tir_association_similarity_sum=float(association.sum()),tir_square_covered=int((sqcov&ok[:,None]).any(1).sum()),tir_square_valid_sum=float(x['tir_square_valid'].mean((1,2,3)).sum()))
        counts.update(diagnostic_counts(p,batch,self.min_visible,self.size))
        if 'moment_scale' in g:  # FFTD_DMLS_GTGA_CDGR_V1
            ms=g['moment_scale'].reshape(b,k,2)
            moment_iou=iou(ref,box_edges(torch.cat((a+(t[:,None,:2]-pc)/ms,t[:,None,2:]/ms),-1)))
            pre_err=(ps.clamp_min(1e-6).log()-true_scale.clamp_min(1e-6).log()).abs().mean(-1)
            moment_err=(ms.clamp_min(1e-6).log()-true_scale.clamp_min(1e-6).log()).abs().mean(-1)
            counts.update(moment_count=int(eligible.sum()),moment_iou_sum=float((moment_iou*eligible).sum()),moment_pre_scale_err_sum=float((pre_err*eligible).sum()),moment_scale_err_sum=float((moment_err*eligible).sum()))
        counts.update(agfr_accepted=int(x['reuse_accept'].sum()),agfr_total=int(x['reuse_accept'].numel()),agfr_fallback_count=int((~x['reuse_accept']).sum()) if self.reuse_cfg['early_crop'] else 0,agfr_prior_side_sum=float((x['acquisition_extent'][...,0]*batch['tir_img'].shape[-1]).sum()))
        return counts


def grad_scale(x,gamma):
    # Apply gradient attenuation in FP32 BEFORE casting back to the backbone
    # activation dtype in backward; otherwise FP16 may overflow first.
    x=x.float()
    return x.detach()+gamma*(x-x.detach())
