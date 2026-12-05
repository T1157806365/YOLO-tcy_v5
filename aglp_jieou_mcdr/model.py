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
from .geometry import grid, sample, source_mask, high_to_sem, local_labels, pair_gt, box_edges, visible, iou, square_context
from . import mcdr
from .alignment_prior import build_prior


class AGLP(nn.Module):
    architecture='aglp_mcdr_v1'
    def __init__(self,cfg,pretrained=True,verbose=True):
        super().__init__(); validate(cfg); self.cfg=cfg; m=cfg['model']; self.epoch=0; self.nc=1; self.names={0:'UAV'}
        self.detector=RGBTDetectionModel(model_name=m['name'],nc=1,pretrained=pretrained,fusion='add',align_mode='bilinear',names=self.names,verbose=verbose)
        self.end2end=self.detector.end2end
        self.global_rgb=deepcopy(nn.ModuleList(list(self.detector.model)[:self.detector.backbone_len]))
        self.global_tir=deepcopy(self.detector.tir_backbone)
        # Exact branch: YOLO26m fusion indices [4,6,10], P3 channels 512.
        if list(self.detector.fusion_indices)!=[4,6,10]: raise ValueError(f'AGLP V2 requires YOLO26m P3/P4/P5, got {self.detector.fusion_indices}')
        self.p3=4;self.p2=2
        self.use_acri,self.use_alga,self.fusion_mode,fixed_side=choices(m)
        self.use_reliability_fusion=self.use_alga and self.fusion_mode=='reliability'
        self.strict_no_align=not self.use_alga
        self.no_alga_geometry='identity'
        self.acri=ACRI(m['p3_channels'],m['acri']) if self.use_acri else FixedCandidates(m['p3_channels'],m['acri'],fixed_side)
        self.alga=ALGA(m['p3_channels'],m['alga'],m['p2_channels']) if self.use_alga else IdentityGeometry()
        if self.use_alga and not self.use_acri:
            self.alga.prior_head=FixedCandidates(m['p3_channels'],m['acri'],fixed_side)
        # No global thermal features are consumed in the strict neither-module baseline.
        if not (self.use_acri or self.use_alga):self.global_tir=None
        self.fusion_gate=nn.ModuleList([nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,1)) for _ in range(3)] if self.use_reliability_fusion else [])
        for gate in self.fusion_gate:nn.init.zeros_(gate[-1].weight);nn.init.zeros_(gate[-1].bias)
        if self.fusion_mode=='concat':
            c=m['p3_channels'];self.concat_reduce=nn.ModuleList([nn.Conv2d(2*c,c,1,bias=False) for _ in range(3)])
            # Initialize as masked Add, then learn the channel mixing.
            with torch.no_grad():
                eye=torch.eye(c)
                for conv in self.concat_reduce:conv.weight.copy_(torch.cat((eye,eye),1)[:,:,None,None])
        self.interface_decoupled=cfg.get('decoupling',{}).get('enabled',True)
        if verbose:
            print(f'[AGLP_JIEOU] ACRI={self.use_acri} ALGA={self.use_alga} fusion={self.fusion_mode} decoupled={self.interface_decoupled}')
            if self.strict_no_align:print('[STRICT NO ALIGN] direct normalized ROI crop; no thermal prior, square context or feature warp')
            if self.fusion_mode=='reliability' and not self.use_alga:print('[FUSION] reliability requires geometry quality; ALGA disabled -> masked Add (weight=1)')
        self.monitor=False
        self.num_rois=mcdr.options(m['acri'])['max_rois'];self.size=m['local_input']; self.min_visible=m['min_visible']
        for key in ('box','cls','dfl'):setattr(self.detector.args,key,float(cfg['loss'][key]))
        self.detector.args.epochs=int(cfg['train']['epochs'])
        if verbose: print(f'[AGLP V2] independent global/local backbones; 1..{self.num_rois} dynamic RGB crops; TIR full-image search; local input {self.size}; official pretrained={pretrained}')
    def set_epoch(self,e):self.epoch=e

    def encode(self,batch,training):
        b=len(batch['rgb_img']);d=self.detector
        _,r=d._run_layers(self.global_rgb,batch['rgb_semantic_img']);r=r[self.p3]
        if self.global_tir is not None:
            _,t=d._run_layers(self.global_tir,batch['tir_img']);t2=t[self.p2];t=t[self.p3]
        else:
            t=t2=None
        rm=source_mask(batch,'rgb',r)
        # Identity geometry still needs a TIR letterbox mask, not a thermal backbone.
        tm=source_mask(batch,'tir',t if t is not None else r)
        with torch.autocast(device_type=r.device.type,enabled=False):
            ro,to=self.acri(r,t,rm,tm)
            regions,query,owner,audits=mcdr.select_regions(ro,to,batch,self.epoch,training,self.acri.cfg)
            geometry=RegionGeometry.from_mapping(regions)
            opt=mcdr.options(self.acri.cfg)
            prior=build_prior(geometry,query,SemanticField.from_mapping(mcdr.select_field(to,owner)),PriorSettings.from_legacy(self.cfg['model']['acri']),regions['thermal_seed'],opt['thermal_prior_bias'])
            align_input={**geometry.as_dict(),**prior,'roi_owner':owner}
            p={**regions,**prior}
        # Pack only real ROIs. Each ROI is one virtual image for unchanged ALGA.
        n=len(owner);k=1
        u=grid(self.size,self.size,batch['rgb_img'])[None];o=flat(p['origin']);z=flat(p['extent']);a=flat(p['anchor'])
        rgb=mcdr.packed_crop(batch['rgb_img'],o[:,None,None]+u*z[:,None,None],owner)
        rf=d.forward_rgb_backbone(rgb)
        gc=self.cfg['gradient'];gamma=gc['align_to_feature'];feedback=gc['det_to_geometry']*min(1.,max(0.,(self.epoch+1-gc['feedback_start'])/max(gc['feedback_ramp'],1))) if training else 0.
        g=self.alga(grad_scale(rf[self.p3],gamma),grad_scale(t,gamma),align_input,tm,grad_scale(rf[self.p2],gamma),grad_scale(t2,gamma),source_mask(batch,'tir',t2),feedback) if self.use_alga else self.alga(None,None,align_input,tm)
        a=g['anchor'].detach()
        # Only the continuous residual head receives scheduled detection-coordinate feedback.
        q=(o[:,None,None]+u*z[:,None,None]) if self.strict_no_align else (g['det_center'][:,None,None]+(u-a[:,None,None])*g['det_scale'][:,None,None])
        square=self.use_alga and bool(self.cfg['model'].get('tir_square_context',False))
        def packed_crop(image,coords):
            return mcdr.packed_crop(image,coords,owner)
        # Keep the existing independent sx/sy correspondence. In the new mode,
        # the TIR backbone receives a real square crop, then its pyramid features
        # are warped internally to the original RGB-aligned coordinate system.
        valid=packed_crop(tm[:,None].float(),q).clamp(0,1)
        if square:
            m=self.cfg['model'];so,sz=mcdr.square_context_packed(g['det_center'],g['det_scale'],a,batch['tir_img'].shape[-2:],flat(p['origin']+p['extent']/2),owner,m)
            sq=so[:,None,None]+u*sz[:,None,None]
            square_valid=packed_crop(tm[:,None].float(),sq).clamp(0,1)
            tir=packed_crop(batch['tir_img'],sq)*square_valid
            tf=list(d.forward_tir_backbone(tir))
            for j in d.fusion_indices:
                fu=grid(*rf[j].shape[-2:],rf[j])[None]
                fq=g['det_center'][:,None,None]+(fu-a[:,None,None])*g['det_scale'][:,None,None]
                internal=(fq-so[:,None,None])/sz[:,None,None]
                tf[j]=sample(tf[j],internal).to(rf[j].dtype)
        else:
            so=g['det_center']-a*g['det_scale'];sz=g['det_scale'];square_valid=valid
            tir=packed_crop(batch['tir_img'],q)*valid
            tf=d.forward_tir_backbone(tir)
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
        return raw,dict(p=p,g=g,ro=ro,to=to,rgb=rgb,tir=tir,valid=valid,tir_origin=so,tir_extent=sz,tir_square_valid=square_valid,tir_aligned_features=tf,weights=torch.stack(weights,1),shared=rf[self.p3],feedback=feedback,owner=owner,audits=audits)

    def forward(self,batch):
        raw,x=self.encode(batch,True);p,g=x['p'],x['g'];b=len(batch['rgb_img']);owner=x['owner'];n=len(owner)
        with torch.autocast(device_type=batch['rgb_img'].device.type,enabled=False):
            r=self.acri.supervise(x['ro'],batch['rgb_semantic_bboxes'],batch['rgb_batch_idx'])
            t=self.acri.supervise(x['to'],batch['tir_bboxes'],batch['tir_batch_idx']) if self.use_acri else r.new_zeros(())
            assoc=mcdr.matched_association_loss(x['ro'],x['to'],batch)
            al,diag=self.alga.supervise(g,alignment_view(p),{'_mcdr_pair_gt':mcdr.roi_pair_gt(batch,owner,p,self.min_visible)},self.min_visible)
            if self.use_alga and not self.use_acri:
                al['fixed_prior_detection']=self.alga.prior_head.supervise(x['to'],batch['tir_bboxes'],batch['tir_batch_idx'])
            # Coverage / area regularization acts on non-detached proposal ranges, not detection sampling.
            l=self.cfg['loss']; proposal=r+t+l['association']*assoc+sum(l[name]*v for name,v in p['aux'].items()); align=sum((l.get('fixed_prior_detection',1.) if name=='fixed_prior_detection' else l[name])*v for name,v in al.items())
        labels=mcdr.packed_labels(batch,owner,p['origin'],p['extent'],self.min_visible);labels.update(rgb_img=x['rgb'],tir_img=x['tir'])
        det,items=self.detector.loss(labels,preds=raw);det=det.sum()/max(n,1)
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
        stats.update(local_positive_rois=det.new_tensor(float(labels['rgb_batch_idx'].unique().numel())/n),mean_roi_count=det.new_tensor(n/b),thermal_seed_fraction=(p['thermal_seed']>=0).float().mean(),budget_hit_fraction=det.new_tensor(sum(v['budget_hit'] for v in x['audits'])/b))
        return total,stats

    @torch.no_grad()
    def predict(self,batch):
        raw,x=self.encode(batch,False);p=x['p'];owner=x['owner'];ev=self.cfg['eval'];s=self.size
        det=postprocess_predictions(raw,self.detector,ev['conf'],ev['iou'],ev['max_det']);hs,ws=batch['rgb_semantic_img'].shape[-2:]
        out=[]
        for i in range(len(batch['rgb_img'])):
            boxes=[];scores=[];classes=[];rq_quality=[];rq_ids=[]
            for j in (owner==i).nonzero().flatten().tolist():
                r=det[j];bb=r['bboxes'].float().reshape(-1,2,2)/s
                if ev.get('cross_roi_mode','native')!='native':reliability=local_reliability(bb,p['selected_quality'][j,0],ev)
                bb=bb*p['extent'][j,0]+p['origin'][j,0];bb=high_to_sem(batch,bb,i).clamp(0,1)*bb.new_tensor([ws,hs]);bb=bb.reshape(-1,4);ok=(bb[:,2:]>bb[:,:2]).all(1)
                boxes.append(bb[ok]);scores.append(r['conf'][ok].float());classes.append(r['cls'][ok].float())
                if ev.get('cross_roi_mode','native')!='native':rq_quality.append(reliability[ok]);rq_ids.append(torch.full_like(r['cls'][ok],j,dtype=torch.long))
            boxes=torch.cat(boxes);scores=torch.cat(scores);classes=torch.cat(classes)
            if ev.get('cross_roi_mode','native')=='native':
                keep=nms(boxes,scores,ev['crop_nms_iou'])[:ev['max_det']];out.append(dict(bboxes=boxes[keep],conf=scores[keep],cls=classes[keep]))
            else:out.append(finish_cross_roi(boxes,scores,classes,torch.cat(rq_quality).reshape(-1),torch.cat(rq_ids).reshape(-1),ev))
        return out,x

    @torch.no_grad()
    def diagnostics(self,batch,x):
        return mcdr.diagnostics(batch,x,self.cfg,self.min_visible)


def grad_scale(x,gamma):
    # Apply gradient attenuation in FP32 BEFORE casting back to the backbone
    # activation dtype in backward; otherwise FP16 may overflow first.
    x=x.float()
    return x.detach()+gamma*(x-x.detach())
