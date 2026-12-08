"""Independent whole-frame ALGA and RF controls, using the existing AGLP loop.
Install beside base_runner.py. Original aglp_jieou sources are not modified.
"""
import argparse
import os
import sys
import json
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from base_runner import FullFrameBase, preview, runner
from aglp_jieou.ablation import FixedCandidates
from aglp_jieou.alga import ALGA
from aglp_jieou.model import grad_scale
from aglp_jieou.alignment_prior import build_fixed_prior
from aglp_jieou.region_interface import RegionGeometry
from aglp_jieou.geometry import grid, sample, source_mask, sem_to_high, pair_gt, box_edges, iou, high_to_sem
from engine.evaluator import postprocess_predictions

ALGA_VARIANT = 'aglp_fullframe_alga_only_v1'
RF_VARIANT = 'aglp_fullframe_rf_only_v1'


def load_cfg(path):
    cfg = runner.load_config(path)
    m, d, t = cfg['model'], cfg['data'], cfg['train']
    variant = m['variant']; ab = m['ablation']
    if variant not in (ALGA_VARIANT, RF_VARIANT):
        raise ValueError('Use this entry for the independent ALGA/RF YAML only')
    alga = variant == ALGA_VARIANT
    if m['name'] != 'yolo26s' or m['nc'] != 1:
        raise ValueError('This ablation is YOLO26s single-class only')
    if ab.get('use_roi') is not False or ab.get('use_acri') is not False or ab.get('use_alga') is not alga:
        raise ValueError('Independent modes require no ROI/ACRI and the correct ALGA switch')
    if m['fusion'] != ('add' if alga else 'reliability'):
        raise ValueError('Invalid independent fusion mode')
    if any(d[k] != 640 for k in ('rgb_imgsz', 'rgb_semantic_imgsz', 'tir_imgsz')):
        raise ValueError('Independent modes require 640/640/640')
    if m['local_input'] != 640:
        raise ValueError('Expected local_input=640 (unused)')
    if not alga and float(m.get('rf_neutral_quality', .5)) != .5:
        raise ValueError('RF-only uses a fixed neutral geometry quality 0.5')
    if alga and (m['alga']['estimator'] != 'dmls_gtga_no_cdgr' or m['alga']['use_fft'] is not True or cfg['gradient']['det_to_geometry'] != 0):
        raise ValueError('Requires original FFT-DMLS-GTGA without CDGR')
    if any(int(t[k]) < 1 for k in ('batch', 'accumulate', 'epochs')):
        raise ValueError('Invalid training configuration')
    runner.optimizer_settings(t)
    return cfg


def probe_pyramid(d):
    states = [(m,m.training) for m in d.modules()]
    try:
        d.eval()
        p = next(d.parameters()); x = p.new_zeros(1,3,128,128)
        with torch.no_grad(): r = d.forward_rgb_backbone(x); t = d.forward_tir_backbone(x)
    finally:
        for m, state in states: m.training = state
    ids = list(d.fusion_indices)
    if len(ids) != 3 or [tuple(r[i].shape[-2:]) for i in ids] != [(16,16),(8,8),(4,4)]:
        raise ValueError('Expected P3/P4/P5 strides 8/16/32')
    p3 = ids[0]; p2 = max(i for i in range(p3) if torch.is_tensor(r[i]) and r[i].ndim == 4 and tuple(r[i].shape[-2:]) == (32,32))
    for i in [p2] + ids:
        if r[i].shape != t[i].shape: raise ValueError('RGB/TIR pyramid shape mismatch')
    return p2, p3, r[p2].shape[1], r[p3].shape[1]


def neutral_rf(gate, r, t, mask, epoch):
    # Same original gate inputs, residual, bound, and ramp. Only q is fixed.
    quality = r.new_full((len(r),), .5, dtype=torch.float32)
    summary = torch.stack((r.detach().float().abs().mean((1,2,3)),
                           t.detach().float().abs().mean((1,2,3)),
                           quality, mask.float().mean((1,2,3))), -1)
    residual = gate(summary).float().squeeze(-1).tanh() * .35
    ramp = min(1., max(0., (epoch+1-5)/15))
    return (1-ramp) + ramp*(.1+.9*(quality+residual).clamp(0,1))


class IndependentBase(FullFrameBase):
    def __init__(self, cfg, pretrained=True, verbose=True):
        # Reuse the exact same detector constructor as the whole-frame Add Base.
        super().__init__(cfg, pretrained=pretrained, verbose=False)
        self.p2,self.p3,c2,c3 = probe_pyramid(self.detector)
        self.alga_only = self.architecture == ALGA_VARIANT
        self.rf_only = self.architecture == RF_VARIANT
        if self.alga_only:
            # Target location/size priors ONLY. No select_regions call, no cropping.
            self.rgb_prior = FixedCandidates(c3,cfg['model']['acri'],640)
            self.tir_prior = FixedCandidates(c3,cfg['model']['acri'],640)
            self.alga = ALGA(c3,cfg['model']['alga'],c2)
        else:
            self.fusion_gate = nn.ModuleList([nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,1)) for _ in range(3)])
            for gate in self.fusion_gate:
                nn.init.zeros_(gate[-1].weight);nn.init.zeros_(gate[-1].bias)
        if verbose:
            print(f'[INDEPENDENT] {self.architecture}; whole-frame RGB/TIR640; no ROI, no ACRI, no global/local duplication',flush=True)
            print(f'[PYRAMID] P2={self.p2} C={c2}, P3={self.p3} C={c3}, fusion={self.detector.fusion_indices}',flush=True)
            if self.rf_only: print('[RF ONLY] Original gate, neutral q=0.5, identity mask M=1; no geometry quality or spatial mask',flush=True)
            else: print('[ALGA ONLY] Original FFT-DMLS-GTGA, independent target priors, whole-frame TIR feature warp; Add only',flush=True)

    def encode(self,batch):
        d=self.detector; rf=d.forward_rgb_backbone(batch['rgb_img']); tf=d.forward_tir_backbone(batch['tir_img']); fused=list(rf)
        tm=source_mask(batch,'tir',tf[self.p3]); x={}; weights=[]
        if self.alga_only:
            rm=source_mask(batch,'rgb',rf[self.p3]); tm2=source_mask(batch,'tir',tf[self.p2])
            with torch.autocast(device_type=rf[self.p3].device.type,enabled=False):
                ro=self.rgb_prior.observe(rf[self.p3],rm); to=self.tir_prior.observe(tf[self.p3],tm)
                with torch.no_grad():
                    # Full-frame support is a geometry coordinate system, not an ROI proposal.
                    idx=ro['logit'].masked_fill(~ro['valid'],-1e4).argmax(1)
                    rows=torch.arange(len(idx),device=idx.device)
                    cc=sem_to_high(batch,ro['center'][rows,idx][:,None]).clamp(.01,.99)
                    wh=sem_to_high(batch,ro['center'][rows,idx][:,None],ro['wh'][rows,idx][:,None]).clamp_min(1e-5)
                    region=RegionGeometry(torch.zeros_like(cc),torch.ones_like(cc),cc)
                    p={**region.as_dict(),**build_fixed_prior(region,wh,to)}
                gamma=self.cfg['gradient']['align_to_feature']
                g=self.alga(grad_scale(rf[self.p3],gamma),grad_scale(tf[self.p3],gamma),p,tm,
                            grad_scale(rf[self.p2],gamma),grad_scale(tf[self.p2],gamma),tm2,0.)
            x.update(p=p,g=g,ro=ro,to=to)
        for i,j in enumerate(d.fusion_indices):
            r,t=rf[j],tf[j]
            if self.alga_only:
                mask=source_mask(batch,'tir',t)[:,None].float()
                q=grid(*r.shape[-2:],r)[None]
                q=g['det_center'][:,None,None]+(q-g['anchor'].detach()[:,None,None])*g['det_scale'][:,None,None]
                t=sample(t,q).to(r.dtype); mask=sample(mask,q).clamp(0,1)
                w=r.new_ones(len(r),dtype=torch.float32)
            else:
                # With no geometry, use an identity mask. This ensures ramp=0
                # is exactly ordinary whole-frame Add, even at padded borders.
                mask=r.new_ones((len(r),1,*r.shape[-2:]),dtype=torch.float32)
                w=neutral_rf(self.fusion_gate[i],r,t,mask,self.epoch)
            fused[j]=r+t*mask.to(r.dtype)*w[:,None,None,None].to(r.dtype)
            weights.append(w)
        x['weights']=torch.stack(weights,1)
        return d.forward_head(fused),x

    def forward(self,batch):
        raw,x=self.encode(batch); l=self.cfg['loss']; b=len(batch['rgb_img'])
        det,_=self.detector.loss(batch,preds=raw);det=det.sum()/max(b,1)
        zero=det.new_zeros(()); prior=zero; align=zero; positive=zero; extra={}
        if self.alga_only:
            with torch.autocast(device_type=det.device.type,enabled=False):
                # Same original prior detection supervision; not ACRI proposal loss.
                prior=self.rgb_prior.supervise(x['ro'],batch['rgb_semantic_bboxes'],batch['rgb_batch_idx'])
                losses,diag=self.alga.supervise(x['g'],x['p'],batch,self.cfg['model']['min_visible'])
                losses['fixed_prior_detection']=self.tir_prior.supervise(x['to'],batch['tir_bboxes'],batch['tir_batch_idx'])
                align=sum(l.get('fixed_prior_detection',1.)*v if k=='fixed_prior_detection' else l[k]*v for k,v in losses.items())
                positive=diag['positive'].float().mean();extra={f'align_{k}':v.detach() for k,v in losses.items()}
        ramp=min(1.,(self.epoch+1)/max(self.cfg['train']['align_warmup'],1))
        total=l['det']*det+l['proposal']*prior+l['alignment']*ramp*align
        stats=dict(total=total.detach(),det=det.detach(),proposal=zero,prior=prior.detach(),align=align.detach(),roi_px=zero,positive=positive.detach(),**extra)
        stats.update({f'tir_weight_p{i+3}':x['weights'][:,i].detach().mean() for i in range(3)})
        return total,stats

    @torch.no_grad()
    def predict(self,batch):
        raw,x=self.encode(batch); ev=self.cfg['eval']
        preds=postprocess_predictions(raw,self.detector,ev['conf'],ev['iou'],ev['max_det'])
        h,w=batch['rgb_img'].shape[-2:]; hs,ws=batch['rgb_semantic_img'].shape[-2:]; out=[]
        for i,p in enumerate(preds):
            bb=p['bboxes'].float().reshape(-1,2,2);bb=high_to_sem(batch,bb/bb.new_tensor([w,h]),i).clamp(0,1)*bb.new_tensor([ws,hs]);bb=bb.reshape(-1,4);ok=(bb[:,2:]>bb[:,:2]).all(1)
            out.append(dict(bboxes=bb[ok],conf=p['conf'][ok].float(),cls=p['cls'][ok].float()))
        return out,x

    @torch.no_grad()
    def diagnostics(self,batch,x):
        c=dict(fullframe_count=len(batch['rgb_img']),**{f'fullframe_weight_p{i+3}_sum':float(x['weights'][:,i].sum()) for i in range(3)})
        if self.alga_only:
            g=x['g'];r,t,ok=pair_gt(batch)
            def mapped(center,scale):return torch.cat((center+(r[:,:2]-g['anchor'])*scale,r[:,2:]*scale),-1)
            v=iou(box_edges(mapped(g['center'],g['scale'])),box_edges(t));co=iou(box_edges(mapped(g['coarse_center'],g['coarse_scale'])),box_edges(t))
            c.update(pair_total=int(ok.sum()),eligible=int(ok.sum()),align_iou_sum=float((v*ok).sum()),coarse_iou_sum=float((co*ok).sum()),align_top1_sum=float((v*ok).sum()),align_topk_best_sum=float((v*ok).sum()))
        return c


class FullFrameALGA(IndependentBase): architecture=ALGA_VARIANT
class FullFrameRF(IndependentBase): architecture=RF_VARIANT


def pretty_epoch(e,cfg,sums,report,lr,train_seconds,gpu_mem,val_seconds,skips):
    print(f'\n[INDEPENDENT EPOCH {e+1}/{cfg["train"]["epochs"]}] LR={lr:.9g} train={train_seconds:.1f}s GPU_mem={gpu_mem:.2f}GiB skipped_steps={skips}',flush=True)
    print('[TRAIN] '+ ' '.join(f'{k}={v:.6f}' for k,v in sums.items() if k not in ('roi_px','proposal')),flush=True)
    if report is not None:
        print('[VAL] '+ ' '.join(f'{k}={report[k]:.6f}' for k in ('P','R','AP50','AP75','AP5095')),flush=True)
        print('[VAL DIAGNOSTICS] '+str({k:report.get(k) for k in ('align_iou_top1_all','tir_weight_p3_mean','tir_weight_p4_mean','tir_weight_p5_mean')}),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['train','val','check']);ap.add_argument('--cfg',required=True);ap.add_argument('--device');ap.add_argument('--resume');ap.add_argument('--weights');ap.add_argument('--split',choices=['val','test'],default='test');ap.add_argument('--batch',type=int,default=4);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--warmup',type=int,default=3);ap.add_argument('--plots',action='store_true');a=ap.parse_args()
    a.cfg=str(Path(a.cfg).resolve());cfg=load_cfg(a.cfg);cls=FullFrameALGA if cfg['model']['variant']==ALGA_VARIANT else FullFrameRF
    if a.mode=='train':
        dev=a.device or cfg['train']['device'];ids=runner.parse_device_ids(dev)
        if int(os.environ.get('WORLD_SIZE','1'))==1 and len(ids)>1:
            env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']=','.join(map(str,ids))
            argv=[sys.executable,'-m','torch.distributed.run','--standalone',f'--nproc_per_node={len(ids)}',str(Path(__file__).resolve()),'train','--cfg',a.cfg,'--device',','.join(map(str,ids))]
            if a.resume:argv+=['--resume',str(Path(a.resume).resolve())]
            os.execvpe(sys.executable,argv,env)
    # Process-local adapters. Original runner.py and model.py are left untouched.
    old_summarize=runner.summarize
    def summarize(c):
        out=old_summarize(c);n=c.get('fullframe_count',0)
        if n:
            for j in (3,4,5):out[f'tir_weight_p{j}_mean']=c[f'fullframe_weight_p{j}_sum']/n
        return out
    runner.AGLP=cls;runner.load_cfg=load_cfg;runner.preview=preview;runner._pretty_epoch=pretty_epoch;runner.summarize=summarize
    if a.mode=='check':
        device=runner.select_device(a.device or '0');net=cls(cfg).to(device);net.detector.criterion=net.detector.init_criterion();net.set_epoch(99)
        loader,_=runner.make_loader(cfg,'train',1,0);batch=runner.preprocess_batch(next(iter(loader)),device);net.train()
        with runner.autocast_context(device,cfg['train']['amp']):loss,stats=net(batch)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite check loss')
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in net.parameters()):raise RuntimeError('Nonfinite gradients')
        if cls is FullFrameRF and not any(p.grad is not None and p.grad.abs().sum()>0 for p in net.fusion_gate.parameters()):raise RuntimeError('RF gate receives no detection gradient')
        net.eval();pred,x=net.predict(batch);print('[CHECK PASS] finite loss/backward/prediction',float(loss.detach()),len(pred),net.diagnostics(batch,x));return
    argv=[sys.argv[0],'--cfg',a.cfg]
    if a.mode=='train':
        if a.device:argv+=['--device',a.device]
        if a.resume:argv+=['--resume',a.resume]
        sys.argv=argv;runner.train_main()
    else:
        if not a.weights:ap.error('val requires --weights')
        argv+=['--weights',a.weights,'--split',a.split,'--device',a.device or '0','--batch',str(a.batch),'--workers',str(a.workers),'--warmup',str(a.warmup)]
        if a.plots:argv+=['--plots']
        sys.argv=argv;runner.val_main()
        path=Path(a.weights).resolve().parent.parent/'evaluation'/a.split/('jieou_'+Path(a.weights).stem)/'summary.json'
        if path.is_file():
            report=json.loads(path.read_text());report['FPS_definition']='Synchronized whole-frame predict including postprocessing, excludes preprocessing/data load';report['independent_variant']=cfg['model']['variant'];path.write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=='__main__':main()
