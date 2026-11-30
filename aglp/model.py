"""Standalone AGLP model using only the original base YOLO detector API."""
from copy import deepcopy
import torch
from torch import nn
from torchvision.ops import nms
from models.rgbt_model import RGBTDetectionModel
from engine.evaluator import postprocess_predictions
from .acri import ACRI
from .alga import ALGA, flat
from .geometry import grid, sample, source_mask, high_to_sem, local_labels, pair_gt, box_edges, visible, iou


class AGLP(nn.Module):
    architecture='aglp_acri_alga_v1'
    def __init__(self,cfg,pretrained=True,verbose=True):
        super().__init__(); self.cfg=cfg; m=cfg['model']; self.epoch=0; self.nc=1; self.names={0:'UAV'}
        self.detector=RGBTDetectionModel(model_name=m['name'],nc=1,pretrained=pretrained,fusion='add',align_mode='bilinear',names=self.names,verbose=verbose)
        self.end2end=self.detector.end2end
        self.global_rgb=deepcopy(nn.ModuleList(list(self.detector.model)[:self.detector.backbone_len]))
        self.global_tir=deepcopy(self.detector.tir_backbone)
        # Exact branch: YOLO26m fusion indices [4,6,10], P3 channels 512.
        if list(self.detector.fusion_indices)!=[4,6,10]: raise ValueError(f'AGLP V1 requires YOLO26m P3/P4/P5, got {self.detector.fusion_indices}')
        self.p3=4; self.acri=ACRI(m['p3_channels'],m['acri']);self.alga=ALGA(m['p3_channels'],m['alga'])
        self.num_rois=m['acri']['topk'];self.size=m['local_input']; self.min_visible=m['min_visible']
        for key in ('box','cls','dfl'):setattr(self.detector.args,key,float(cfg['loss'][key]))
        self.detector.args.epochs=int(cfg['train']['epochs'])
        if verbose: print(f'[AGLP V1] independent global/local backbones; {self.num_rois} adaptive RGB crops; TIR full-image search; local input {self.size}; official pretrained={pretrained}')
    def set_epoch(self,e):self.epoch=e

    def encode(self,batch,training):
        b=len(batch['rgb_img']);k=self.num_rois;d=self.detector
        _,r=d._run_layers(self.global_rgb,batch['rgb_semantic_img']);_,t=d._run_layers(self.global_tir,batch['tir_img']);r=r[self.p3];t=t[self.p3]
        rm=source_mask(batch,'rgb',r);tm=source_mask(batch,'tir',t)
        ro,to=self.acri(r,t,rm,tm);p=self.acri.proposals(ro,to,batch,self.epoch,training)
        u=grid(self.size,self.size,batch['rgb_img'])[None];o=flat(p['origin']);z=flat(p['extent']);a=flat(p['anchor']);
        # Use a packed grid per original image to avoid materializing K copies of RGB1920.
        rg=(o[:,None,None]+u*z[:,None,None]).reshape(b,k*self.size,self.size,2)
        rgb=sample(batch['rgb_img'],rg).reshape(b,3,k,self.size,self.size).permute(0,2,1,3,4).reshape(b*k,3,self.size,self.size)
        rf=d.forward_rgb_backbone(rgb)
        g=self.alga(rf[self.p3],t,p,tm)
        # Detach coordinates only; geometry and proposal losses still have feature gradients.
        q=(g['center'].detach()[:,None,None]+(u-a[:,None,None])*g['scale'].detach()[:,None,None])
        tir=sample(batch['tir_img'],q.reshape(b,k*self.size,self.size,2)).reshape(b,3,k,self.size,self.size).permute(0,2,1,3,4).reshape(b*k,3,self.size,self.size)
        # Exclude original TIR padding and out-of-image pixels (not just letterboxed frame bounds).
        valid=sample(tm[:,None].float(),q.reshape(b,k*self.size,self.size,2)).reshape(b,k,self.size,self.size).reshape(b*k,1,self.size,self.size).clamp(0,1)
        tir=tir*valid
        tf=d.forward_tir_backbone(tir)
        # Exact Add on all three scales, masks suppress padded TIR feature contributions.
        fused=list(rf)
        for j in d.fusion_indices:
            mask=torch.nn.functional.interpolate(valid,size=rf[j].shape[-2:],mode='area').to(rf[j].dtype)
            fused[j]=rf[j]+tf[j]*mask
        raw=d.forward_head(fused)
        return raw,dict(p=p,g=g,ro=ro,to=to,rgb=rgb,tir=tir,valid=valid)

    def forward(self,batch):
        raw,x=self.encode(batch,True);p,g=x['p'],x['g'];b=len(batch['rgb_img']);k=self.num_rois
        with torch.autocast(device_type=batch['rgb_img'].device.type,enabled=False):
            r=self.acri.supervise(x['ro'],batch['rgb_semantic_bboxes'],batch['rgb_batch_idx']);t=self.acri.supervise(x['to'],batch['tir_bboxes'],batch['tir_batch_idx']);assoc=self.acri.association_loss(x['ro'],x['to'],batch)
            al,diag=self.alga.supervise(g,p,batch,self.min_visible)
            # Coverage / area regularization acts on non-detached proposal ranges, not detection sampling.
            l=self.cfg['loss']; proposal=r+t+l['association']*assoc+l['range']*p['range_loss']; align=sum(l[name]*v for name,v in al.items())
        labels=local_labels(batch,p['origin'],p['extent'],self.min_visible);labels.update(rgb_img=x['rgb'],tir_img=x['tir'])
        det,items=self.detector.loss(labels,preds=raw);det=det.sum()/max(b*k,1)
        ramp=min(1.,(self.epoch+1)/max(self.cfg['train']['align_warmup'],1));total=l['det']*det+l['proposal']*proposal+l['alignment']*ramp*align
        stats=dict(total=total.detach(),det=det.detach(),proposal=proposal.detach(),align=align.detach(),association=assoc.detach(),range_loss=p['range_loss'].detach(),**{f'align_{key}':v.detach() for key,v in al.items()})
        stats.update(roi_px=(p['extent'][...,0]*batch['rgb_img'].shape[-1]).mean().detach(),tir_roi_w=(g['scale'][:,0]*batch['tir_img'].shape[-1]).mean().detach(),tir_roi_h=(g['scale'][:,1]*batch['tir_img'].shape[-2]).mean().detach(),positive=diag['positive'].float().mean().detach(),gt_assisted=p['assisted'].float().mean().detach(),tir_valid=x['valid'].mean().detach())
        return total,stats

    @torch.no_grad()
    def predict(self,batch):
        raw,x=self.encode(batch,False);p=x['p'];k=self.num_rois;ev=self.cfg['eval'];s=self.size
        det=postprocess_predictions(raw,self.detector,ev['conf'],ev['iou'],ev['max_det']);hs,ws=batch['rgb_semantic_img'].shape[-2:]
        out=[]
        for i in range(len(batch['rgb_img'])):
            boxes=[];scores=[];classes=[]
            for j in range(k):
                r=det[i*k+j];bb=r['bboxes'].float().reshape(-1,2,2)/s
                bb=bb*p['extent'][i,j]+p['origin'][i,j];bb=high_to_sem(batch,bb,i).clamp(0,1)*bb.new_tensor([ws,hs]);bb=bb.reshape(-1,4);ok=(bb[:,2:]>bb[:,:2]).all(1)
                boxes.append(bb[ok]);scores.append(r['conf'][ok].float());classes.append(r['cls'][ok].float())
            boxes=torch.cat(boxes);scores=torch.cat(scores);classes=torch.cat(classes)
            keep=nms(boxes,scores,ev['crop_nms_iou'])[:ev['max_det']]
            out.append(dict(bboxes=boxes[keep],conf=scores[keep],cls=classes[keep]))
        return out,x

    @torch.no_grad()
    def diagnostics(self,batch,x):
        p,g=x['p'],x['g'];b,k=p['origin'].shape[:2];o,z=p['origin'],p['extent'];a=p['anchor'];r,t,ok=pair_gt(batch)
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
        counts.update(pair_total=int(ok.sum()),prior_covered=int((prior_hit&ok[:,None]).any(1).sum()),eligible=int(eligible.sum()),align_iou_sum=float((fine*eligible).sum()),coarse_iou_sum=float((co*eligible).sum()),align_top1_sum=float((fine[:,0]*eligible[:,0]).sum()),align_topk_best_sum=float((fine*eligible).amax(1).sum()),tir_covered=int((tcov&ok[:,None]).any(1).sum()),joint_covered=int(joint.any(1).sum()),prior_err_sum=float((prior_err*eligible).sum()),scale_err_sum=float((scale_err*eligible).sum()),roi_count=b*k,roi_px_sum=float((z[...,0]*batch['rgb_img'].shape[-1]).sum()),tir_w_sum=float((sc[...,0]*batch['tir_img'].shape[-1]).sum()),tir_h_sum=float((sc[...,1]*batch['tir_img'].shape[-2]).sum()),tir_valid_sum=float(x['valid'].mean((1,2,3)).sum()),roi_min_count=int((z[...,0]*batch['rgb_img'].shape[-1]<=self.cfg['model']['acri']['min_crop']+.01).sum()),roi_max_count=int((z[...,0]*batch['rgb_img'].shape[-1]>=self.cfg['model']['acri']['max_crop']-.01).sum()))
        return counts
