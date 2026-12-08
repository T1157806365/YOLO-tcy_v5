"""Full-frame RGB-T Add baseline, using the existing AGLP training/eval loop.
Run from the YOLO-tcy_v5 root. Does not edit aglp_jieou sources.
"""
import argparse
import os
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
# Expected install: configs/experiments/aglp_jieou/ablation_26s/base_runner.py
if not (ROOT / 'aglp_jieou').is_dir():
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import torch
from torch import nn
from aglp_jieou import runner
from aglp_jieou.geometry import high_to_sem
from models.rgbt_model import RGBTDetectionModel
from engine.evaluator import postprocess_predictions, prepare_semantic_ground_truth, tensor_to_bgr


def load_cfg(path):
    c = runner.load_config(path)
    m, d, t = c['model'], c['data'], c['train']
    if m['variant'] != 'aglp_base_fullframe_add' or m['name'] != 'yolo26s' or m['nc'] != 1:
        raise ValueError('This entry is for the YOLO26s full-frame Base only')
    a = m['ablation']
    if any(a.get(k) is not False for k in ('use_roi','use_acri','use_alga')) or m['fusion'] != 'add':
        raise ValueError('Base requires all ROI/ACRI/ALGA switches false and Add')
    if any(int(d[k]) <= 0 or int(d[k]) % 32 for k in ('rgb_imgsz','rgb_semantic_imgsz','tir_imgsz')):
        raise ValueError('Input sides must be positive multiples of 32')
    if any(int(t[k]) < 1 for k in ('batch','accumulate','epochs')):
        raise ValueError('Invalid training configuration')
    runner.optimizer_settings(t)
    return c


class FullFrameBase(nn.Module):
    architecture = 'aglp_base_fullframe_add'
    def __init__(self, cfg, pretrained=True, verbose=True):
        super().__init__()
        self.cfg = cfg
        self.names = {0:'UAV'}
        self.nc = 1
        self.monitor = False
        self.epoch = 0
        self.detector = RGBTDetectionModel(model_name=cfg['model']['name'], nc=1,
            pretrained=pretrained, fusion='add', align_mode='bilinear', names=self.names, verbose=verbose)
        self.end2end = self.detector.end2end
        for k in ('box','cls','dfl'):
            setattr(self.detector.args,k,float(cfg['loss'][k]))
        self.detector.args.epochs = int(cfg['train']['epochs'])
        if verbose:
            print('[BASE] RGB/TIR full-frame backbones + P3/P4/P5 Add + native neck/head. No ROI, ACRI, ALGA or RF.', flush=True)

    def set_epoch(self, e): self.epoch = e

    def forward(self, batch):
        det, _ = self.detector.loss(batch)
        det = det.sum() / max(len(batch['rgb_img']),1)
        total = self.cfg['loss']['det'] * det
        zero = det.detach().new_zeros(())
        # Compatibility fields for the existing progress bar only; no ROI modules.
        return total, dict(total=total.detach(),det=det.detach(),proposal=zero,align=zero,roi_px=zero,positive=zero)

    @torch.no_grad()
    def predict(self,batch):
        raw = self.detector.predict(batch['rgb_img'],batch['tir_img'])
        ev = self.cfg['eval']
        pred = postprocess_predictions(raw,self.detector,ev['conf'],ev['iou'],ev['max_det'])
        h,w = batch['rgb_img'].shape[-2:]
        hs,ws = batch['rgb_semantic_img'].shape[-2:]
        out=[]
        for i,p in enumerate(pred):
            bb=p['bboxes'].float().reshape(-1,2,2)
            bb=high_to_sem(batch,bb/bb.new_tensor([w,h]),i).clamp(0,1)*bb.new_tensor([ws,hs])
            bb=bb.reshape(-1,4);ok=(bb[:,2:]>bb[:,:2]).all(1)
            out.append(dict(bboxes=bb[ok],conf=p['conf'][ok].float(),cls=p['cls'][ok].float()))
        return out,{}

    def diagnostics(self,batch,x):
        return {}  # ROI/alignment diagnostics are not applicable.


def preview(batch,pred,x,idx,path):
    import cv2
    im=tensor_to_bgr(batch['rgb_semantic_img'][idx])
    gt=prepare_semantic_ground_truth(batch,idx)
    for b in gt['bboxes'].detach().cpu().int().tolist():
        cv2.rectangle(im,tuple(b[:2]),tuple(b[2:]),(0,255,0),2)
    for b,c in zip(pred['bboxes'].detach().cpu().int().tolist(),pred['conf'].detach().cpu().tolist()):
        if c>=.25: cv2.rectangle(im,tuple(b[:2]),tuple(b[2:]),(0,220,255),2)
    path.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(path),im)


def pretty_epoch(e,cfg,sums,report,lr,train_seconds,gpu_mem,val_seconds,skips):
    print(f'\n[BASE EPOCH {e+1}/{cfg["train"]["epochs"]}] LR={lr:.9g} train={train_seconds:.1f}s GPU_mem={gpu_mem:.2f}GiB skipped_steps={skips}',flush=True)
    print(f'[TRAIN BASE] det={sums["det"]:.5f} total={sums["total"]:.5f}',flush=True)
    if report is not None:
        print('[VAL BASE] '+' '.join(f'{k}={report[k]:.6f}' for k in ('P','R','AP50','AP75','AP5095')),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['train','val','check']);p.add_argument('--cfg',required=True);p.add_argument('--device');p.add_argument('--resume');p.add_argument('--weights');p.add_argument('--split',choices=['val','test'],default='test');p.add_argument('--batch',type=int,default=2);p.add_argument('--workers',type=int,default=4);p.add_argument('--warmup',type=int,default=3);p.add_argument('--plots',action='store_true');a=p.parse_args()
    a.cfg=str(Path(a.cfg).resolve());cfg=load_cfg(a.cfg)
    if a.mode=='train':
        dev=a.device or cfg['train']['device'];ids=runner.parse_device_ids(dev)
        if int(os.environ.get('WORLD_SIZE','1'))==1 and len(ids)>1:
            env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']=','.join(map(str,ids))
            argv=[sys.executable,'-m','torch.distributed.run','--standalone',f'--nproc_per_node={len(ids)}',str(Path(__file__).resolve()),'train','--cfg',a.cfg,'--device',','.join(map(str,ids))]
            if a.resume:argv+=['--resume',str(Path(a.resume).resolve())]
            os.execvpe(sys.executable,argv,env)
    # Process-local adapters, no modification of the installed full model.
    runner.AGLP=FullFrameBase;runner.load_cfg=load_cfg;runner.preview=preview;runner._pretty_epoch=pretty_epoch
    if a.mode=='check':
        device=runner.select_device(a.device or '0');net=FullFrameBase(cfg).to(device)
        net.detector.criterion=net.detector.init_criterion()
        loader,_=runner.make_loader(cfg,'train',1,0)
        batch=runner.preprocess_batch(next(iter(loader)),device);net.train()
        with runner.autocast_context(device,cfg['train']['amp']):loss,_=net(batch)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite Base loss')
        loss.backward();net.eval();pred,_=net.predict(batch)
        print('[BASE CHECK] finite loss, backward and prediction:',float(loss.detach()),len(pred));return
    argv=[sys.argv[0],'--cfg',a.cfg]
    if a.mode=='train':
        if a.device:argv+=['--device',a.device]
        if a.resume:argv+=['--resume',a.resume]
        sys.argv=argv;runner.train_main()
    else:
        if not a.weights:p.error('val requires --weights')
        argv+=['--weights',a.weights,'--split',a.split,'--device',a.device or '0','--batch',str(a.batch),'--workers',str(a.workers),'--warmup',str(a.warmup)]
        if a.plots:argv+=['--plots']
        sys.argv=argv;runner.val_main()
        path=Path(a.weights).resolve().parent.parent/'evaluation'/a.split/('jieou_'+Path(a.weights).stem)/'summary.json'
        if path.is_file():
            report=json.loads(path.read_text());report['FPS_definition']='Synchronized full-frame RGB-T Add predict including postprocessing; excludes preprocessing/data load';path.write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=='__main__':main()
