#!/usr/bin/env python3
"""Run the same checkpoint on both implementations with the native evaluator.
No model training, no checkpoint conversion, no source changes at runtime.
"""
import argparse, copy, json, sys, time, types
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch

CFG='configs/experiments/aglp_jieou/uavcb_aglp_jieou_100e.yaml'
WEIGHTS='runs/aglp/yolo26m_UAVCB_AGLP_V2_FFTD_DMLS_GTGA_NoCDGR_100e_seed0/weights/best.pt'
P_KEYS=('origin','extent','anchor','selected_index','selected_center','selected_quality','prior','tir_prob','tir_center','hyp_center','hyp_extent','hyp_scale','hyp_prob')
G_KEYS=('logits','coarse_center','coarse_scale','p2_center','p2_scale','moment_scale','center','scale','det_center','det_scale','quality_logit')
METRICS=('P','R','AP50','AP75','AP5095','rgb_top1_coverage','rgb_topk_coverage','tir_coverage','joint_coverage','coarse_iou_conditional','p2_iou_conditional','moment_iou_conditional','align_iou_conditional','params_M','FLOPs_G_conv_linear')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cfg',default=CFG);p.add_argument('--weights',default=WEIGHTS);p.add_argument('--split',choices=['val','test'],default='test');p.add_argument('--device',default='2');p.add_argument('--batch',type=int,default=4);p.add_argument('--workers',type=int,default=4);p.add_argument('--warmup',type=int,default=3);p.add_argument('--atol',type=float,default=1e-6);p.add_argument('--rtol',type=float,default=1e-5);args=p.parse_args()
    from .settings import model_signature, choices
    from .runner import AGLP,load_cfg,make_loader,select_device,evaluate
    cfg=load_cfg(args.cfg)
    if choices(cfg['model'])[:3] != (True,True,'reliability'):raise ValueError('Equivalence test requires default full reliability model')
    ck=torch.load(args.weights,map_location='cpu',weights_only=False)
    if ck.get('architecture')!=AGLP.architecture:raise ValueError('Not AGLP V2 checkpoint')
    for key in ('model','data','eval','loss','gradient'):
        if (model_signature(ck['config'][key])!=model_signature(cfg[key]) if key=='model' else ck['config'][key]!=cfg[key]):raise ValueError(f'Checkpoint/config mismatch: {key}. Use the original non-mono config.')
    if not cfg.get('decoupling',{}).get('enabled') or cfg['model']['alga'].get('estimator')!='dmls_gtga_no_cdgr':raise ValueError('Expected exact-decoupled NoCDGR config')
    if any(float(cfg['loss'].get(k,0))!=0 for k in ('mono_rgb','mono_tir')):raise ValueError('Mono Loss is not part of this test')
    dev=select_device(args.device);net=AGLP(cfg,pretrained=False).to(dev);net.load_state_dict(ck['model'],strict=True);net.set_epoch(ck['epoch']);epoch=int(ck['epoch'])+1;net.eval();del ck
    print('[STRICT LOADED]',args.weights,'epoch',epoch,flush=True)
    # Use one model and identical batches, original evaluator unchanged. Save only
    # compact predictions/geometry; correlation maps checked in a paired forward.
    old_predict=net.predict;cache={};maxdiff={};exact=True;paired_calls=0
    def compare(name,a,b):
        nonlocal exact
        if a.shape!=b.shape:raise AssertionError(f'{name}: shape mismatch {a.shape} != {b.shape}')
        if a.dtype!=b.dtype:raise AssertionError(f'{name}: dtype mismatch')
        same=torch.equal(a,b);exact=exact and same
        if a.numel():maxdiff[name]=max(maxdiff.get(name,0.),float((a.float()-b.float()).abs().max()))
        if not a.is_floating_point():
            if not same:raise AssertionError(name+' differs')
        else:torch.testing.assert_close(a,b,rtol=args.rtol,atol=args.atol,msg=lambda m:f'{name}: {m}')
    def blind(batch):return {k:v for k,v in batch.items() if not any(s in k for s in ('bboxes','batch_idx','cls'))}
    # First native evaluation old implementation; per-image cache independent of loader batches.
    def original(this,batch):
        this.interface_decoupled=False;pred,x=old_predict(blind(batch))
        if bool(x['p']['assisted'].any()):raise RuntimeError('Unexpected GT assistance')
        # Warmups may repeat the first batch. Cache overwrites identical paths.
        for name,pi in zip(batch['rgb_path'],pred):cache[str(name)]={k:pi[k].detach().cpu().clone() for k in ('bboxes','conf','cls')}
        return pred,x
    net.predict=types.MethodType(original,net)
    loader,_=make_loader(cfg,args.split,args.batch,args.workers)
    print('[MODE] legacy ACRI -> ALGA',flush=True)
    before=evaluate(net,loader,dev,cfg,benchmark=True,warmup=args.warmup)
    if len(cache)!=before['images']:raise RuntimeError('Image paths not unique; cannot establish one-to-one prediction equivalence')
    # Second native evaluation new implementation; compare each final detection.
    def decoupled(this,batch):
        this.interface_decoupled=True;pred,x=old_predict(blind(batch))
        for name,pi in zip(batch['rgb_path'],pred):
            for k in ('bboxes','conf','cls'):compare('prediction.'+k,cache[str(name)][k],pi[k].detach().cpu())
        return pred,x
    net.predict=types.MethodType(decoupled,net)
    print('[MODE] ACRI region -> ALGA prior -> ALGA geometry',flush=True)
    after=evaluate(net,loader,dev,cfg,benchmark=True,warmup=args.warmup)
    # Explicit same-batch comparisons for intermediate maps, outside FPS timing.
    # One full pass, same preprocessing and autocast as native evaluator.
    from .runner import preprocess_batch,autocast_context
    print('[CHECK] paired intermediate tensors on full split',flush=True)
    with torch.no_grad():
        for batch in loader:
            batch=preprocess_batch(batch,dev)
            with autocast_context(dev,cfg['train']['amp']):
                net.interface_decoupled=False;_,x0=old_predict(blind(batch))
                # Store only relevant geometry, not entire activation graph.
                a={f'p.{k}':x0['p'][k].detach().cpu() for k in P_KEYS};a.update({f'g.{k}':x0['g'][k].detach().cpu() for k in G_KEYS});a['weights']=x0['weights'].detach().cpu();del x0
                net.interface_decoupled=True;_,x1=old_predict(blind(batch))
                for name,v in a.items():
                    if '.' in name:section,key=name.split('.',1);out=x1[section][key]
                    else:out=x1[name]
                    compare(name,v,out.detach().cpu())
                del x1
            paired_calls+=1
    net.predict=old_predict;net.interface_decoupled=True
    print('\n========== EXACT DECOUPLING COMPARISON ==========')
    print(f'{"metric":32s} {"before":>15s} {"after":>15s} {"delta":>15s}')
    for k in METRICS:
        a,b=before.get(k),after.get(k)
        if a is None or b is None:continue
        mul=100 if k in METRICS[:5] else 1
        print(f'{k:32s} {a*mul:15.8f} {b*mul:15.8f} {(b-a)*mul:15.8f}')
    metrics_equal=all(abs(before[k]-after[k])<=1e-10 for k in METRICS[:5])
    diagnostics_equal=all(before.get(k)==after.get(k) for k in ('params_M','FLOPs_G_conv_linear'))
    geometry_equal=all((before.get(k) is None and after.get(k) is None) or (before.get(k) is not None and after.get(k) is not None and abs(before[k]-after[k])<=args.atol+args.rtol*abs(before[k])) for k in METRICS[5:-2])
    out=Path(args.weights).resolve().parent.parent/'evaluation'/args.split/'exact_decoupling'/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=False)
    (out/'comparison.json').write_text(json.dumps(dict(checkpoint=args.weights,epoch=epoch,split=args.split,legacy=before,decoupled=after,exact_tensors=exact,ap_equal=metrics_equal,complexity_equal=diagnostics_equal,geometry_equal=geometry_equal,max_abs_difference=maxdiff,paired_batches=paired_calls),indent=2,allow_nan=False))
    print('[TENSOR EXACT]',exact,'[AP EQUAL]',metrics_equal,'[PARAMS/FLOPs EQUAL]',diagnostics_equal,'[PAIRED BATCHES]',paired_calls,'[SAVED]',out,flush=True)
    if not (metrics_equal and diagnostics_equal and geometry_equal):raise RuntimeError('Decoupling changed measured AP or counted complexity; do not adopt.')
    if not exact:print('[NOTE] Tensors within tolerance but not bitwise identical; investigate deterministic settings before claiming exact equality.')
    else:print('[PASS] identical compared tensors and native detection AP')
if __name__=='__main__':main()
