"""jiegou_v2: ACRI acquisition, local ALGA alignment, RF fusion; no recrop."""
from copy import deepcopy
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.ops import nms
from models.rgbt_model import RGBTDetectionModel
from engine.evaluator import postprocess_predictions
from .acri import ACRI
from .alga import ALGA
from .ablation import AlignmentAnchorHead
from .region_interface import RegionGeometry, SemanticField, PriorSettings, alignment_view
from .settings import choices, validate
from .tir_reuse import remove_local_prefix, tail_forward
from .geometry import grid, sample, source_mask, high_to_sem, local_labels, pair_gt, box_edges, visible, iou
from .local_alignment import local_prior, full_prior, global_geometry, supervision_batch
from .acquisition import paired_assist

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


# JIEGOU_V2_FIXED_GLOBAL_REPAIR_V1
class AGLP(nn.Module):
    architecture='jiegou_v2'
    def __init__(self,cfg,pretrained=True,verbose=True):
        super().__init__();validate(cfg);self.cfg=cfg;m=cfg['model'];self.epoch=0;self.nc=1;self.names={0:'UAV'};self.monitor=False
        self.detector=RGBTDetectionModel(model_name=m['name'],nc=1,pretrained=pretrained,fusion='add',align_mode='bilinear',names=self.names,verbose=verbose)
        d=self.detector;self.end2end=d.end2end
        self.p2,self.p3,c2,channels=discover_aglp_pyramid(d);c3=channels[0]
        self.use_acri,self.use_alga,self.fusion_mode,_=choices(m);self.use_reliability_fusion=self.fusion_mode=='reliability'
        self.num_rois=2 if self.use_acri else 1;self.size=m['local_input'];self.min_visible=m['min_visible'];self.reuse_cfg=m['tir_reuse']
        self.match_scope=m['alga'].get('match_scope','local')
        if self.match_scope not in ('local','global_fixed'):raise ValueError('ALGA match_scope must be local or global_fixed')
        self.global_rgb=self.global_tir=self.acri=None;self.removed_tir_params=0
        if self.use_acri:
            self.global_rgb=deepcopy(nn.ModuleList(list(d.model)[:self.p3+1]));self.global_tir=deepcopy(nn.ModuleList(list(d.tir_backbone)[:self.p3+1]))
            self.acri=ACRI(c3,m['acri']);self.tir_raw=self.reuse_cfg['level']=='raw'
            self.tir_cut=-1 if self.tir_raw else (0 if self.reuse_cfg['level']=='p1' else self.p2);self.tir_stride=1 if self.tir_raw else (2 if self.reuse_cfg['level']=='p1' else 4)
            if not self.tir_raw:
                # The discarded TIR prefix may have nontrivial dependencies; validate before removal.
                states=[(mod,mod.training) for mod in self.global_tir.modules()]
                with torch.no_grad():
                    try:
                        self.global_tir.eval();x0=next(self.global_tir.parameters()).new_zeros(1,3,64,64);_,tmp=d._run_layers(self.global_tir,x0)
                        if tuple(tmp[self.tir_cut].shape[-2:])!=(64//self.tir_stride,)*2:raise ValueError('Unexpected shared stem stride')
                    finally:
                        for mod,state in states:mod.training=state
                self.removed_tir_params=remove_local_prefix(d,self.tir_cut)
        self.alga=ALGA(c3,m['alga'],c2) if self.use_alga else None
        # Alignment-only controls: heads observe existing full-frame features, NOT ROI proposal heads.
        if self.use_alga and not self.use_acri:
            self.alga.rgb_anchor_head=AlignmentAnchorHead(c3,m['acri']);self.alga.tir_anchor_head=AlignmentAnchorHead(c3,m['acri'])
        self.fusion_gate=nn.ModuleList([nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,1)) for _ in channels] if self.use_reliability_fusion else [])
        for gate in self.fusion_gate:nn.init.zeros_(gate[-1].weight);nn.init.zeros_(gate[-1].bias)
        for key in ('box','cls','dfl'):setattr(d.args,key,float(cfg['loss'][key]))
        d.args.epochs=int(cfg['train']['epochs'])
        if verbose:print(f"[JIEGOU_V2] ACRI={self.use_acri} ALGA={self.use_alga} RF={self.use_reliability_fusion} ROIs={self.num_rois if self.use_acri else 0} P2={self.p2} P3={self.p3} TIR acquisition={self.reuse_cfg['level'] if self.use_acri else 'full_frame'}; removed TIR params={self.removed_tir_params}; acquisition fixed before ALGA",flush=True)

        if verbose and self.use_acri:print('[ACRI SWITCHES]', {key:m['acri'].get(key,True) for key in ('use_cross_modal_interaction','use_adaptive_scale','use_uncertainty','use_complementary_selection','use_gt_assist')},flush=True)

    def set_epoch(self,e):self.epoch=e

    def encode(self,batch,training):
        b=len(batch['rgb_img']);k=self.num_rois;n=b*k;d=self.detector;m=self.cfg['model'];s=self.size;ro=to=None;obs=None
        if self.use_acri:
            _,r=d._run_layers(self.global_rgb,batch['rgb_semantic_img']);_,t=d._run_layers(self.global_tir,batch['tir_img']);stem=batch['tir_img'] if self.tir_raw else t[self.tir_cut];t2_global=t[self.p2];r=r[self.p3];t=t[self.p3]
            rm=source_mask(batch,'rgb',r);tm=source_mask(batch,'tir',t)
            with torch.autocast(device_type=r.device.type,enabled=False):
                ro,to=self.acri(r,t,rm,tm);regions,query=self.acri.select_regions(ro,to,batch,self.epoch,training)
                field=SemanticField.from_mapping(to)
                prior=self.acri.prepare_tir_prior(RegionGeometry.from_mapping(regions),query,field,PriorSettings.from_legacy(m['acri']))
                p={**regions,**prior}
                p['tir_assisted']=torch.zeros_like(p['assisted'])
                if training and m['acri'].get('use_gt_assist',True) and m['tir_reuse'].get('paired_gt_assist',True):
                    p,p['tir_assisted']=paired_assist(p,query,field,batch)
                # ACRI owns final acquisition. No geometry produced by ALGA enters this call.
            acq=self.acri.acquire_pair(stem,p,batch,m,self.reuse_cfg,s,self.tir_stride)
            so=acq['origin'].reshape(n,2);sz=acq['extent'].reshape(n,2)
            rgb=acq['rgb'];tir=acq['tir'];square_valid=acq['mask']
            rf=d.forward_rgb_backbone(rgb);tf=d.forward_tir_backbone(tir) if self.tir_raw else tail_forward(d.tir_backbone,self.tir_cut,acq['patch'])
        else:
            # Pure detector path: no global encoder, no learned ROI, no crop/resample.
            rgb=batch['rgb_semantic_img'];tir=batch['tir_img'];rf=d.forward_rgb_backbone(rgb);tf=d.forward_tir_backbone(tir)
            o=rgb.new_zeros(b,1,2,dtype=torch.float32);z=torch.ones_like(o);a=z*.5;so=o[:,0];sz=z[:,0]
            p=dict(origin=o,extent=z,anchor=a,selected_center=a,selected_index=torch.zeros(b,1,dtype=torch.long,device=o.device),selected_error=o,selected_quality=z[...,0],assisted=torch.zeros(b,1,dtype=torch.bool,device=o.device),aux={},range_loss=o.new_zeros(()))
            square_valid=source_mask(batch,'tir',tir)[:,None].float()
        # ACRI-only and Full have EXACTLY the same acquisition path above.
        # The final ACRI crop is frozen in BOTH alignment scopes.
        g_local=None;g_match=None;lp=None
        global_fixed=self.use_acri and self.use_alga and self.match_scope=='global_fixed'
        if global_fixed:
            # Restore AGFR's original feature source and coordinate units.
            # Only geometry is returned: no recrop, no access to raw TIR for sampling.
            lp=alignment_view(p);gamma=self.cfg['gradient']['align_to_feature']
            g=self.alga(grad_scale(rf[self.p3],gamma),grad_scale(t,gamma),lp,tm,grad_scale(rf[self.p2],gamma),grad_scale(t2_global,gamma),source_mask(batch,'tir',t2_global),0.)
            g_match=g;a=g['anchor'].detach();c=(g['det_center']-so)/sz;scale=g['det_scale']/sz
            # Convert global geometry into the existing, immutable ACRI crop.
            # Mask anything outside the acquired valid region.
            u=grid(s,s,rgb)[None];q=c[:,None,None]+(u-a[:,None,None])*scale[:,None,None];valid=sample(square_valid,q).clamp(0,1)
            aligned=list(tf)
            for j in d.fusion_indices:
                u=grid(*rf[j].shape[-2:],rf[j])[None];q=c[:,None,None]+(u-a[:,None,None])*scale[:,None,None];aligned[j]=sample(tf[j],q).to(rf[j].dtype)
        elif self.use_alga:
            mt=F.interpolate(square_valid,size=tf[self.p3].shape[-2:],mode='area')[:,0]>.5
            mt2=F.interpolate(square_valid,size=tf[self.p2].shape[-2:],mode='area')[:,0]>.5
            with torch.autocast(device_type=rgb.device.type,enabled=False):
                if self.use_acri:
                    lp=local_prior(p,so,sz,to['hw'],mt)
                else:
                    rmask=source_mask(batch,'rgb',rf[self.p3]);gamma=self.cfg['gradient']['align_to_feature']
                    ar=self.alga.rgb_anchor_head.observe(grad_scale(rf[self.p3],gamma),rmask);at=self.alga.tir_anchor_head.observe(grad_scale(tf[self.p3],gamma),mt)
                    obs=(ar,at);p.update(full_prior(ar,at,RegionGeometry.from_mapping(p)));lp=p
            gamma=self.cfg['gradient']['align_to_feature'];g_local=self.alga(grad_scale(rf[self.p3],gamma),grad_scale(tf[self.p3],gamma),lp,mt,grad_scale(rf[self.p2],gamma),grad_scale(tf[self.p2],gamma),mt2,0.)
            g_match=g_local;g=global_geometry(g_local,so,sz);a=g_local['anchor'].detach();c=g_local['det_center'];scale=g_local['det_scale']
            u=grid(s,s,rgb)[None];q=c[:,None,None]+(u-a[:,None,None])*scale[:,None,None];valid=sample(square_valid,q).clamp(0,1)
            aligned=list(tf)
            for j in d.fusion_indices:
                u=grid(*rf[j].shape[-2:],rf[j])[None];q=c[:,None,None]+(u-a[:,None,None])*scale[:,None,None];aligned[j]=sample(tf[j],q).to(rf[j].dtype)
        else:
            a=p['anchor'].reshape(n,2);c=so+a*sz
            g=dict(anchor=a,anchor0=a,center=c,scale=sz,det_center=c,det_scale=sz,coarse_center=c,coarse_scale=sz,p2_center=c,p2_scale=sz,quality_logit=c.new_zeros(n))
            aligned=tf;valid=square_valid
        fused=list(rf);weights=[];quality=g['quality_logit'].detach().sigmoid();ramp=1. if self.cfg['train'].get('repair_full_rf',False) else min(1.,max(0.,(self.epoch+1-5)/15))
        for i,j in enumerate(d.fusion_indices):
            # Plain Add for Base / ACRI-only. ALGA controls validity of its own warp.
            mask=F.interpolate(valid,size=rf[j].shape[-2:],mode='area').to(rf[j].dtype) if self.use_alga else torch.ones_like(rf[j][:,:1])
            weight=quality.new_ones(n)
            if self.use_reliability_fusion:
                summary=torch.stack((rf[j].detach().float().abs().mean((1,2,3)),aligned[j].detach().float().abs().mean((1,2,3)),quality,mask.float().mean((1,2,3))),-1)
                residual=self.fusion_gate[i](summary).float().squeeze(-1).tanh()*.35;weight=(1-ramp)+ramp*(.1+.9*(quality+residual).clamp(0,1))
            weights.append(weight);fused[j]=rf[j]+aligned[j]*mask*weight[:,None,None,None].to(rf[j].dtype)
        raw=d.forward_head(fused)
        return raw,dict(p=p,g=g,g_local=g_local,g_match=g_match,match_scope='global_fixed' if global_fixed else 'local',lp=lp,obs=obs,ro=ro,to=to,rgb=rgb,tir=tir,valid=valid,tir_origin=so,tir_extent=sz,tir_square_valid=square_valid,weights=torch.stack(weights,1),shared=rf[self.p3])

    def forward(self,batch):
        raw,x=self.encode(batch,True);p=x['p'];l=self.cfg['loss'];b=len(batch['rgb_img']);k=self.num_rois;zero=x['rgb'].new_zeros((),dtype=torch.float32)
        proposal=assoc=align=zero;al={};positive=zero;missed=zero
        with torch.autocast(device_type=x['rgb'].device.type,enabled=False):
            if self.use_acri:
                r=self.acri.supervise(x['ro'],batch['rgb_semantic_bboxes'],batch['rgb_batch_idx']);t=self.acri.supervise(x['to'],batch['tir_bboxes'],batch['tir_batch_idx']);assoc=self.acri.association_loss(x['ro'],x['to'],batch)
                proposal=r+t+l['association']*assoc+sum(l[name]*v for name,v in p['aux'].items())
            if self.use_alga:
                sb,miss=supervision_batch(batch,p,x['tir_origin'],x['tir_extent'],self.min_visible)
                missed=miss.float().mean()
                if x['match_scope']=='global_fixed':
                    # AGFR's original global-coordinate supervision. Do not mix local GT with global logits.
                    al,diag=self.alga.supervise(x['g_match'],x['lp'],batch,self.min_visible)
                else:
                    al,diag=self.alga.supervise(x['g_local'],x['lp'],sb,self.min_visible)
                    q=x['g_local']['quality_logit'];al['geometry_quality']=al['geometry_quality']+(F.softplus(q)*miss).sum()/miss.sum().clamp_min(1)
                positive=diag['positive'].float().mean()
                if not self.use_acri:
                    ar,at=x['obs'];al['fixed_prior_detection']=self.alga.rgb_anchor_head.supervise(ar,batch['rgb_semantic_bboxes'],batch['rgb_batch_idx'])+self.alga.tir_anchor_head.supervise(at,batch['tir_bboxes'],batch['tir_batch_idx'])
                align=sum(l.get(name,1.)*v for name,v in al.items())
        if self.use_acri:labels=local_labels(batch,p['origin'],p['extent'],self.min_visible)
        else:labels=dict(rgb_bboxes=batch['rgb_semantic_bboxes'],rgb_cls=batch['rgb_cls'],rgb_batch_idx=batch['rgb_batch_idx'])
        labels.update(rgb_img=x['rgb'],tir_img=x['tir']);det,_=self.detector.loss(labels,preds=raw);det=det.sum()/max(b*k,1)
        ramp=min(1.,(self.epoch+1)/max(self.cfg['train']['align_warmup'],1));total=l['det']*det+l['proposal']*proposal+l['alignment']*ramp*align
        stats=dict(total=total.detach(),det=det.detach(),proposal=proposal.detach(),align=align.detach(),association=assoc.detach(),range_loss=p['range_loss'].detach(),positive=positive.detach(),missed_pair=missed.detach(),geometry_quality=x['g']['quality_logit'].detach().sigmoid().mean(),geometry_feedback=zero,grad_det=zero,grad_align=zero,grad_cos=zero,grad_probes=zero,roi_px=(p['extent'][...,0]*batch['rgb_img'].shape[-1]).mean().detach(),tir_roi_w=(x['tir_extent'][:,0]*batch['tir_img'].shape[-1]).mean().detach(),tir_roi_h=(x['tir_extent'][:,1]*batch['tir_img'].shape[-2]).mean().detach(),gt_assisted=p['assisted'].float().mean(),tir_gt_assisted=p.get('tir_assisted',torch.zeros_like(p['assisted'])).float().mean(),tir_valid=x['valid'].mean().detach())
        stats.update({f'align_{name}':v.detach() for name,v in al.items()});stats.update({(name if name.startswith('candidate_') else f'candidate_{name}'):v.detach() for name,v in p['aux'].items()});stats.update({f'tir_weight_p{j+3}':x['weights'][:,j].detach().mean() for j in range(3)})
        if self.monitor and self.use_alga:
            gd=torch.autograd.grad(l['det']*det,x['shared'],retain_graph=True,allow_unused=True)[0];ga=torch.autograd.grad(l['alignment']*ramp*align,x['shared'],retain_graph=True,allow_unused=True)[0]
            if gd is not None and ga is not None:
                gd=gd.detach().float().flatten();ga=ga.detach().float().flatten();dn=gd.norm();an=ga.norm();cos=(gd*ga).sum()/(dn*an).clamp_min(1e-12)
                if bool(torch.isfinite(torch.stack((dn,an,cos))).all()):stats.update(grad_det=dn,grad_align=an,grad_cos=cos,grad_probes=zero+1)
        return total,stats

    @torch.no_grad()
    def predict(self,batch):
        raw,x=self.encode(batch,False);p=x['p'];k=self.num_rois;ev=self.cfg['eval'];s=self.size
        det=postprocess_predictions(raw,self.detector,ev['conf'],ev['iou'],ev['max_det']);hs,ws=batch['rgb_semantic_img'].shape[-2:]
        if not self.use_acri:return det,x
        out=[]
        for i in range(len(batch['rgb_img'])):
            boxes=[];scores=[];classes=[]
            for j in range(k):
                r=det[i*k+j];bb=r['bboxes'].float().reshape(-1,2,2)/s;bb=bb*p['extent'][i,j]+p['origin'][i,j];bb=high_to_sem(batch,bb,i).clamp(0,1)*bb.new_tensor([ws,hs]);bb=bb.reshape(-1,4);ok=(bb[:,2:]>bb[:,:2]).all(1);boxes.append(bb[ok]);scores.append(r['conf'][ok].float());classes.append(r['cls'][ok].float())
            boxes=torch.cat(boxes);scores=torch.cat(scores);classes=torch.cat(classes);keep=nms(boxes,scores,ev['crop_nms_iou'])[:ev['max_det']];out.append(dict(bboxes=boxes[keep],conf=scores[keep],cls=classes[keep]))
        return out,x

    @torch.no_grad()
    def diagnostics(self,batch,x):
        p,g=x['p'],x['g'];o,z=p['origin'],p['extent'];b,k=o.shape[:2];so=x['tir_origin'].reshape(b,k,2);sz=x['tir_extent'].reshape(b,k,2);r,t,ok=pair_gt(batch)
        rr=torch.cat((o,o+z),-1);tr=torch.cat((so,so+sz),-1);cov=visible(box_edges(r)[:,None],rr)>=self.min_visible;tcov=visible(box_edges(t)[:,None],tr.clamp(0,1))>=self.min_visible;eligible=ok[:,None]&cov&tcov
        out=dict(pair_total=int(ok.sum()),eligible=int(eligible.sum()),roi_count=b*k,acquired_rois=b*k if self.use_acri else 0,rgb_total=0,rgb_top1=0,rgb_topk=0,tir_square_covered=int((tcov&ok[:,None]).any(1).sum()),joint_covered=int(eligible.any(1).sum()),tir_square_valid_sum=float(x['tir_square_valid'].mean((1,2,3)).sum()),tir_valid_sum=float(x['valid'].mean((1,2,3)).sum()),roi_px_sum=float((z[...,0]*batch['rgb_img'].shape[-1]).sum()),tir_w_sum=float((sz[...,0]*batch['tir_img'].shape[-1]).sum()),tir_h_sum=float((sz[...,1]*batch['tir_img'].shape[-2]).sum()),**{f'weight_p{j+3}_sum':float(x['weights'][:,j].sum()) for j in range(3)})
        for i in range(b):
            rb=batch['rgb_bboxes'][batch['rgb_batch_idx']==i];v=visible(box_edges(rb)[:,None],rr[i,None]);out['rgb_total']+=len(rb);out['rgb_top1']+=int((v[:,0]>=self.min_visible).sum());out['rgb_topk']+=int((v.amax(1)>=self.min_visible).sum())
        out['roi2_exclusive']=out['rgb_topk']-out['rgb_top1']
        a=g['anchor'].reshape(b,k,2);rl=(r[:,None,:2]-o)/z;rw=r[:,None,2:]/z;ref=box_edges(torch.cat((rl,rw),-1));c=g['center'].reshape(b,k,2);sc=g['scale'].reshape(b,k,2)
        def mapped_iou(center,scale):
            center=center.reshape(b,k,2);scale=scale.reshape(b,k,2);return iou(ref,box_edges(torch.cat((a+(t[:,None,:2]-center)/scale,t[:,None,2:]/scale),-1)))
        fine=mapped_iou(c,sc);native=iou(ref,box_edges(torch.cat(((t[:,None,:2]-so)/sz,t[:,None,2:]/sz),-1)));out['native_iou_sum']=float((native*eligible).sum());out['native_top1_sum']=float((native[:,0]*eligible[:,0]).sum())
        if self.use_alga:
            coarse=mapped_iou(g['coarse_center'],g['coarse_scale']);p2=mapped_iou(g['p2_center'],g['p2_scale']);true_scale=t[:,None,2:]/rw.clamp_min(1e-6);err=(sc.log()-true_scale.clamp_min(1e-6).log()).abs().mean(-1);qo=c-a*sc;footprint=torch.cat((torch.maximum(qo,so),torch.minimum(qo+sc,so+sz)),-1).clamp(0,1);tc=visible(box_edges(t)[:,None],footprint);out.update(align_iou_sum=float((fine*eligible).sum()),coarse_iou_sum=float((coarse*eligible).sum()),p2_iou_sum=float((p2*eligible).sum()),align_top1_sum=float((fine[:,0]*eligible[:,0]).sum()),align_topk_best_sum=float((fine*eligible).amax(1).sum()),scale_err_sum=float((err*eligible).sum()),tir_covered=int(((tc>=self.min_visible)&eligible).any(1).sum()),quality_error_sum=float(((g['quality_logit'].sigmoid().reshape(b,k)-fine*tc*eligible).abs()*ok[:,None]).sum()),quality_count=int(ok.sum())*k)
        if self.use_acri:
            prior=p['tir_center'];pe=p['tir_search_extent'];prior_hit=visible(box_edges(t)[:,None],torch.cat((prior-pe/2,prior+pe/2),-1).clamp(0,1))>=self.min_visible
            hc=p['hyp_center'];he=p['hyp_extent'];hit=visible(box_edges(t)[:,None,None],torch.cat((hc-he/2,hc+he/2),-1).clamp(0,1))>=self.min_visible
            side=z[...,0]*batch['rgb_img'].shape[-1];lo=self.cfg['model']['acri']['min_crop'];hi=self.cfg['model']['acri']['max_crop'];out.update(prior_covered=int((prior_hit&ok[:,None]).any(1).sum()),hyp_hit=int((hit&ok[:,None,None]).any((1,2)).sum()),roi_min_count=int((side<=lo+.01).sum()),roi_max_count=int((side>=hi-.01).sum()),roi_near_min=int((side<=lo+16).sum()),roi_near_max=int((side>=hi-16).sum()),roi_lt480=int((side<480).sum()),roi_480_640=int(((side>=480)&(side<640)).sum()),roi_ge640=int((side>=640).sum()))
            rd=((o[:,0]+z[:,0]/2-o[:,1]-z[:,1]/2)*o.new_tensor([batch['rgb_img'].shape[-1],batch['rgb_img'].shape[-2]])).norm(dim=-1);td=((so[:,0]+sz[:,0]/2-so[:,1]-sz[:,1]/2)*o.new_tensor([batch['tir_img'].shape[-1],batch['tir_img'].shape[-2]])).norm(dim=-1)
            out.update(roi_pair_count=b,rgb_center_distance_sum=float(rd.sum()),tir_center_distance_sum=float(td.sum()),rgb_same_center_count=int((rd<=1).sum()),tir_same_center_count=int((td<=1).sum()),rgb_pair_iou_sum=float(iou(rr[:,0],rr[:,1]).sum()),tir_pair_iou_sum=float(iou(tr[:,0],tr[:,1]).sum()),rgb_duplicate_index_count=int((p['selected_index'][:,0]==p['selected_index'][:,1]).sum()),tir_association_similarity_sum=float(F.cosine_similarity(p['tir_prob'][:,0].float(),p['tir_prob'][:,1].float(),dim=-1).sum()))
        return out


def grad_scale(x,gamma):
    x=x.float();return x.detach()+gamma*(x-x.detach())
