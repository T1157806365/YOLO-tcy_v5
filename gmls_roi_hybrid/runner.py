"""Dual-GPU joint optimization and exact global val statistics for unified-dualhead GMLS ROI.

Evaluation is split across all ranks with non-overlapping examples; raw image
statistics are gathered once and AP is computed on rank0 (NOT averaged AP).
"""
from __future__ import annotations
import contextlib, csv, json, os, time
from datetime import timedelta
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from tqdm import tqdm
from ultralytics.utils.metrics import DetMetrics
from engine.runtime import load_config, set_seed, setup_distributed, preprocess_batch, autocast_context
from engine.trainer import build_optimizer, build_scheduler
from engine.evaluator import prepare_semantic_ground_truth, process_single_image
from datasets.rsdt_dataset import build_rsdt_dataset
from .multi_roi import roi_coverage_union
from .model import build_model as GMLSV2OneHeadHybrid


def build_loader(cfg,split,batch,workers,rank=0,world=1):
    dc=cfg['data'];aug=cfg.get('augment',{});tc=cfg['train']
    dataset=build_rsdt_dataset(
        rgb_yaml=dc['rgb'],tir_yaml=dc['tir'],split=split,
        rgb_high_imgsz=int(dc.get('rgb_imgsz',1920)),
        rgb_semantic_imgsz=int(dc.get('rgb_semantic_imgsz',640)),
        tir_imgsz=int(dc.get('tir_imgsz',640)),
        pair_mode=str(dc.get('pair_mode','relative')),
        augment=(split=='train'),fliplr=float(aug.get('fliplr',.5)),
        flipud=float(aug.get('flipud',0)),photo_cfg=aug,  # ANTI_UAV_PHOTO_AUG_V1
        tir_channels=3,strict_pair=True)
    sampler=None
    if world>1 and split=='train':
        sampler=DistributedSampler(dataset,world,rank,shuffle=True,
                                   drop_last=False,seed=int(tc.get('seed',0)))
    if world>1 and split!='train':
        # Split with NO sampler padding/duplicates: exact AP and ROI coverage.
        dataset=Subset(dataset,list(range(rank,len(dataset),world)))
    loader=DataLoader(dataset,batch_size=int(batch),
                      shuffle=(split=='train' and sampler is None),
                      sampler=sampler,num_workers=int(workers),
                      collate_fn=(dataset.dataset.collate_fn if isinstance(dataset,Subset) else dataset.collate_fn),
                      pin_memory=True,persistent_workers=int(workers)>0,
                      drop_last=False)
    return loader,sampler


def _asfloat(x):
    if torch.is_tensor(x): return float(x.detach().float().mean().item())
    return float(x)




# NAN_GUARD_V1: synchronized loss/gradient checks
# AMP_GRAD_GUARD_V2: AMP-overflow aware gradient guard

def _nan_guard_report(run_dir, epoch, step, rank, batch, parts, reason, *, grad_norm=None, amp_scale=None, grad_params=None):
    """One JSON per offending rank; never serializes full private images."""
    import json
    import math
    from pathlib import Path
    out_dir = Path(run_dir) / 'nan_diagnostics'
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = ('rgb_path', 'tir_path', 'rgb_label_path', 'tir_label_path')
    result = {
        'reason': reason, 'epoch': epoch + 1, 'step': step + 1, 'rank': rank,
        'grad_norm': None if grad_norm is None else float(grad_norm),
        'amp_scale': amp_scale,
        'nonfinite_parameters': grad_params or [],
        'samples': {k: [str(x) for x in batch.get(k, [])] for k in fields},
        'parts': {}, 'tensors': {},
    }
    for k, v in parts.items():
        if torch.is_tensor(v):
            t = v.detach().float()
            if t.numel():
                result['parts'][k] = {
                    'mean': float(t.mean().item()),
                    'all_finite': bool(torch.isfinite(t).all().item())
                }
        else:
            try: result['parts'][k] = float(v)
            except (TypeError, ValueError): result['parts'][k] = repr(v)
    for k in ('rgb_img','rgb_semantic_img','tir_img',
              'rgb_bboxes','rgb_semantic_bboxes','tir_bboxes',
              'rgb_cls','tir_cls'):
        v = batch.get(k)
        if not torch.is_tensor(v):
            continue
        t = v.detach()
        finite = torch.isfinite(t)
        result['tensors'][k] = {
            'shape': list(t.shape),
            'all_finite': bool(finite.all().item()),
            'nonfinite_count': int((~finite).sum().item()),
        }
        if finite.any():
            result['tensors'][k]['min'] = float(t[finite].min().item())
            result['tensors'][k]['max'] = float(t[finite].max().item())
    path = out_dir / f'epoch{epoch+1:03d}_step{step+1:05d}_rank{rank}_{reason}.json'
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=True), encoding='utf-8')
    print(f'[NAN GUARD] rank={rank} epoch={epoch+1} step={step+1} '
          f'reason={reason}, report={path}', flush=True)
    print('[NAN GUARD] loss components:', result['parts'], flush=True)
    print('[NAN GUARD] RGB paths:', result['samples'].get('rgb_path'), flush=True)
    return path


def _any_bad_loss(loss, parts):
    if not bool(torch.isfinite(loss.detach()).all().item()):
        return True
    # Do not confuse missing optional DFL log with NaN actual losses.
    for v in parts.values():
        if torch.is_tensor(v) and not bool(torch.isfinite(v.detach()).all().item()):
            return True
    return False


def _metric_row(metric:DetMetrics):
    metric.process(plot=False)
    pr,re,ap50,ap=metric.mean_results()
    return {'P':float(pr),'R':float(re),'AP50':float(ap50),
            'AP75':float(metric.box.map75),'AP50:95':float(ap)}


@torch.inference_mode()
def evaluate(net,loader,device,cfg,*,rank=0,world=1,smoke=False,preview_dir=None):
    net.eval();ecfg=cfg.get('eval',{}); conf=float(ecfg.get('conf',.001));iou=float(ecfg.get('iou',.7))
    amp=bool(cfg['train'].get('amp',True)) and device.type=='cuda'
    iouv=torch.linspace(.5,.95,10,device=device)
    # CDGR_MCF_MONITOR_V1
    mcf_state=None
    mcf_cfg=cfg.get('model',{}).get('mcf',{})
    if mcf_cfg.get('enabled') and mcf_cfg.get('monitor_mono_val',True) and {'rgb','tir'}.issubset(getattr(net,'mono_heads',{})):
        from cdgr_mcf.monitor import create_state,update,summarize
        mcf_state=create_state()
    records=[];hit=total=0;valid=0.;roi_count=0
    align_iou_sum=align_center_sum=align_num=0.
    guide_err_sum=0.;guide_err_num=0
    val_t0=time.perf_counter()
    preview_count=0
    pbar=tqdm(loader,desc='Validation',disable=(rank!=0),leave=False,ncols=125)
    for batch in pbar:
        batch=preprocess_batch(batch,device)
        with autocast_context(device,amp):
            if mcf_state is not None:
                preds,ex=net.predict(batch,conf=conf,iou=iou,return_mono=True)
            else:
                preds,ex=net.predict(batch,conf=conf,iou=iou)
        if mcf_state is not None:
            update(mcf_state,batch,preds,ex,iouv,float(mcf_cfg.get('recovery_conf',.25)))
        h,n=roi_coverage_union(batch,ex['roi'],ex['rois_per_image'],min_visible=float(cfg['model']['roi_single_head'].get('min_gt_visible',.6)))
        hit+=h;total+=n
        b=len(preds)
        roi_count+=ex['num_rois'];valid+=float(ex['roi'].tir_valid.sum().item())
        sem_hw=batch['rgb_semantic_img'].shape[-2:]
        for k,pred in enumerate(preds):
            gt=prepare_semantic_ground_truth(batch,k)
            target=gt['cls'].detach().float().cpu().numpy()
            tp=process_single_image(pred,gt,iouv)
            records.append({'tp':tp,'conf':pred['conf'].detach().float().cpu().numpy(),
                            'pred_cls':pred['cls'].detach().float().cpu().numpy(),
                            'target_cls':target,'target_img':np.unique(target),
                            'im_name':Path(batch['rgb_path'][k]).name})
            # Metrics ONLY; labels are never accessed by ROI selection.
            mask=batch['rgb_batch_idx']==k
            if bool(mask.any()):
                bb=batch['rgb_semantic_bboxes'][mask]
                gg=bb[bb[:,2:].prod(-1).argmax(),:2]
                e=(ex['center_pred'][k].float()-gg.float()).norm()*max(sem_hw)
                guide_err_sum+=float(e.item()); guide_err_num+=1
            # GTGA q=S*p+t: invert TIR bounding box to RGB-sem and compare IoU.
            tmask=batch['tir_batch_idx']==k
            if int(mask.sum())==1 and int(tmask.sum())==1:
                rb=batch['rgb_semantic_bboxes'][mask][0].float()
                tb=batch['tir_bboxes'][tmask][0].float()
                sc=ex['alignment_info']['sampling_scale'][k].float().reshape(2).clamp_min(1e-6)
                tr=ex['alignment_info']['sampling_translation'][k].float().reshape(2)
                tt=(tb[:2]-tr)/sc;tw=tb[2:]/sc
                l1=rb[:2]-rb[2:]/2;h1=rb[:2]+rb[2:]/2
                l2=tt-tw/2;h2=tt+tw/2
                intersection=(torch.minimum(h1,h2)-torch.maximum(l1,l2)).clamp_min(0).prod()
                union=rb[2:].clamp_min(0).prod()+tw.clamp_min(0).prod()-intersection
                align_iou_sum+=float((intersection/union.clamp_min(1e-7)).item())
                align_center_sum+=float(torch.linalg.norm((tt-rb[:2])*rb.new_tensor([sem_hw[1],sem_hw[0]])).item())
                align_num+=1
        if preview_dir and rank==0 and preview_count<int(ecfg.get('preview_num',8)):
            import cv2
            outdir=Path(preview_dir);outdir.mkdir(parents=True,exist_ok=True)
            for k in range(min(b,int(ecfg.get('preview_num',8))-preview_count)):
                rgb=(ex['rgb_roi'][k].detach().cpu().float().clamp(0,1).permute(1,2,0).numpy()*255).astype(np.uint8)
                tir=(ex['tir_roi'][k].detach().cpu().float().clamp(0,1).permute(1,2,0).numpy()*255).astype(np.uint8)
                guide=(ex['guide_map'][k,0].detach().cpu().float().numpy())
                guide=cv2.resize(guide,(640,640))
                guide=np.uint8(255*(guide-guide.min())/(guide.max()-guide.min()+1e-8))
                guide=cv2.applyColorMap(guide,cv2.COLORMAP_JET)
                tile=np.concatenate([cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),
                                     cv2.cvtColor(tir,cv2.COLOR_RGB2BGR),guide],axis=1)
                cv2.imwrite(str(outdir/f'roi_{preview_count:04d}.jpg'),tile)
                preview_count+=1
        if smoke: break
    pbar.close()
    state={'records':records,'hit':hit,'total':total,'valid':valid,'rois':roi_count,
           'align_iou':align_iou_sum,'align_center':align_center_sum,'align_num':align_num,
           'center_error':guide_err_sum,'center_num':guide_err_num}
    state['mcf_monitor']=mcf_state
    if world>1:
        gathered=[None for _ in range(world)]
        dist.all_gather_object(gathered,state)
    else:
        gathered=[state]
    if rank!=0:return None
    metric=DetMetrics(names={0:'UAV'});n=0
    summed={k:0 for k in ('hit','total','valid','rois','align_iou','align_center',
                           'align_num','center_error','center_num')}
    for item in gathered:
        for key in summed:summed[key]+=item[key]
        for rec in item['records']:
            metric.update_stats(rec)
            n+=1
    result={'images':n,'roi_count':summed['rois'],
            'roi_gt_coverage':summed['hit']/max(summed['total'],1),
            'rois_per_image':float(summed['rois'])/max(n,1),
            'roi_gt_hit':summed['hit'],'roi_gt_total':summed['total'],
            'tir_valid':summed['valid']/max(summed['rois'],1),
            'guide_center_error_sem_px':summed['center_error']/max(summed['center_num'],1),
            'align_iou':summed['align_iou']/max(summed['align_num'],1),
            'align_center_error_sem_px':summed['align_center']/max(summed['align_num'],1),
            'seconds':time.perf_counter()-val_t0,'metrics':_metric_row(metric)}
    if mcf_state is not None:
        result.update(summarize([item.get('mcf_monitor') for item in gathered],_metric_row))
    return result


def _checkpoint(path,net,opt,sched,scaler,epoch,best,best_epoch,cfg):
    # CDGR_SW_COMPACT_CHECKPOINT_V1
    if cfg.get('model',{}).get('shared_dsbn',{}).get('enabled',False):
        from cdgr_sw.sharing import compact_cpu_state_dict
        net._test_head_separation()
        model_state=compact_cpu_state_dict(net)
    else:
        model_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.pt.tmp')
    torch.save({
        'architecture':net.architecture,
        'model_state_dict':model_state,
        'optimizer_state_dict':opt.state_dict(),
        'scheduler_state_dict':sched.state_dict(),
        'scaler_state_dict':scaler.state_dict(),
        'epoch':int(epoch),'best_map5095':float(best),'best_epoch':int(best_epoch),'config':cfg,
        'official_yolo_weights':str(net.official_path),
    },tmp)
    os.replace(tmp,path)


def _load_checkpoint(path,net,*,require_opt=False):
    obj=torch.load(path,map_location='cpu',weights_only=False)
    if obj.get('architecture')!=net.architecture:
        raise ValueError('Checkpoint is NOT the selected unified variant; do not load old GlobalLocal checkpoints')
    state=obj['model_state_dict']
    if state and all(k.startswith('module.') for k in state):
        state={k[7:]:v for k,v in state.items()}
    net.load_state_dict(state,strict=True)
    if require_opt and ('optimizer_state_dict' not in obj or 'scheduler_state_dict' not in obj):
        raise KeyError('Resume requires optimizer and scheduler')
    return obj


def run_train(args):
    cfg=load_config(args.cfg);tc=cfg['train']
    # Unified 01/10: both 100e (historical) and 200e (new) are supported.
    if int(tc.get('epochs',0)) not in (100, 200):
        raise ValueError('Unified 01/10 requires train.epochs to be 100 or 200')
    if tc.get('init_weights') or tc.get('resume'):
        raise ValueError('Refusing old trained checkpoints in scratch comparison')
    if not bool(cfg.get('model',{}).get('pretrained',False)):
        raise ValueError('Must use original official YOLO26m pretrained initialization')
    device_spec=args.device or tc.get('device','5,6')
    if args.smoke:
        device_spec=args.device or '5'
    if int(os.getenv('WORLD_SIZE','1'))>1 and not dist.is_initialized():
        dist.init_process_group(backend='nccl',init_method='env://',timeout=timedelta(hours=3))
    device,rank,_,world=setup_distributed(device_spec)
    set_seed(int(tc.get('seed',0))+rank,bool(tc.get('deterministic',True)))
    batch=int(tc.get('batch',2));accum=int(tc.get('accumulate',16))
    if args.smoke:
        batch=1;accum=1  # one GPU, one image, two crops; do not OOM with batch=8
    if batch % world or accum<1:
        raise ValueError('Batch must be divisible by ranks; accumulate >=1')
    train_loader,sampler=build_loader(cfg,'train',batch//world,
                                      0 if args.smoke else int(tc.get('workers',4)),rank,world)
    val_loader=None if args.smoke else build_loader(
        cfg,'val',int(tc.get('val_batch',1)),int(tc.get('val_workers',2)),rank,world)[0]
    net=GMLSV2OneHeadHybrid(cfg,verbose=rank==0).to(device)
    if hasattr(net, 'prepare_teachers'):
        net.prepare_teachers(device)  # load frozen teachers on each rank, outside DDP
        if args.smoke:
            net._kd_gradient_probe_once=True  # single GPU only, no optimizer change
    run_dir=Path(cfg['output']['project'])/cfg['output']['name']
    resumed=None
    if args.resume:
        resumed=_load_checkpoint(args.resume,net,require_opt=True)
    elif not args.smoke and (run_dir/'weights'/'last.pt').exists():
        raise FileExistsError(f'Existing checkpoint at {run_dir}/weights/last.pt; '
                              'use --resume or change output.name; no overwrite')
    model=DDP(net,device_ids=[device.index],output_device=device.index,
              find_unused_parameters=True) if world>1 else net
    # CDGR_GAGTSR_V2_OPT_IN
    sr_v2=getattr(net,'architecture',None)=='cdgr_geobox_gagtsr_v2'
    if sr_v2:
        from cdgr_gagtsr_v2.optim import build_joint_optimizer
        opt=build_joint_optimizer(net,cfg)
        if rank==0:print('[GA-GTSR V2 OPT] SGD main + AdamW SR; one synchronized AMP step; lr groups='+str([g['lr'] for g in opt.param_groups]),flush=True)
    else:
        opt=build_optimizer(net,cfg)
    epochs=int(tc.get('epochs',100))
    sched=build_scheduler(opt,epochs,lrf=float(tc.get('lrf',.01)))
    amp=bool(tc.get('amp',True)) and device.type=='cuda'
    scaler=torch.amp.GradScaler('cuda',enabled=amp,init_scale=float(tc.get('amp_init_scale',1024.0)))
    first_epoch=0;best=-1.;best_epoch=0
    best_align=-1.0  # GEO_FINAL_CENTER_SCRATCH100_V2
    if resumed is not None:
        opt.load_state_dict(resumed['optimizer_state_dict'])
        sched.load_state_dict(resumed['scheduler_state_dict'])
        if resumed.get('scaler_state_dict'):
            scaler.load_state_dict(resumed['scaler_state_dict'])
        first_epoch=int(resumed['epoch']);best=float(resumed.get('best_map5095',-1))
        best_epoch=int(resumed.get('best_epoch',0))
        # Restore alignment best on resume, from accumulated epoch history.
        history_path=Path(cfg['output']['project'])/cfg['output']['name']/'history.jsonl'
        if history_path.is_file():
            for line in history_path.read_text(encoding='utf-8').splitlines():
                if not line.strip():continue
                try:
                    rec=json.loads(line)
                    val=rec.get('val_align_iou',None)
                    if val is not None:best_align=max(best_align,float(val))
                except (ValueError,TypeError):pass
    if rank==0:
        print(f'[ONE HEAD V2 HYBRID OFFICIAL PT] world={world} microbatch/rank={batch//world} '
              f'accumulate={accum} effective_batch≈{batch*accum} epochs={epochs} '
              f'resume={bool(resumed)} start_epoch={first_epoch}',flush=True)
        print(f'[PRETRAINED] official YOLO26m.pt={net.official_path}',flush=True)
        (run_dir/'weights').mkdir(parents=True,exist_ok=True)
    for epoch in range(first_epoch,epochs):
        start=time.perf_counter();net.set_epoch(25 if (args.smoke and hasattr(net,'prepare_teachers')) else epoch);model.train()
        if sampler is not None:sampler.set_epoch(epoch)
        opt.zero_grad(set_to_none=True)
        count=0;sum_stats={};lr=float(opt.param_groups[0]['lr'])
        # A failed microbatch invalidates the ENTIRE accumulation window on all ranks.
        bad_window=False; skipped_windows=0
        max_skipped=int(tc.get('nan_guard_max_windows',3))
        # AMP scaler overflows are normal early in training; they are not bad batches.
        amp_overflow_streak=0
        max_amp_overflows=int(tc.get('amp_max_consecutive_overflows',16))
        bar=tqdm(train_loader,disable=rank!=0,ncols=154,desc=f'gmls-hybrid {epoch+1}/{epochs}')
        for step,batch_data in enumerate(bar):
            batch_data=preprocess_batch(batch_data,device)
            sync=((step+1)%accum==0 or (step+1)==len(train_loader))
            group_start=(step//accum)*accum
            denom=min(accum,len(train_loader)-group_start)
            ctx=model.no_sync() if world>1 and not sync else contextlib.nullcontext()
            with ctx:
                # All ranks execute the same sequence of collectives, regardless
                # of which rank first encounters invalid values.
                if not bad_window:
                    with autocast_context(device,amp):
                        loss,parts=model(batch_data)
                        scaled=loss/denom
                    local_bad=_any_bad_loss(scaled,parts)
                else:
                    parts={};local_bad=False
                bad_flag=torch.tensor(int(local_bad),device=device,dtype=torch.int32)
                if world>1:dist.all_reduce(bad_flag,op=dist.ReduceOp.MAX)
                if int(bad_flag.item()):
                    if local_bad:
                        _nan_guard_report(run_dir,epoch,step,rank,batch_data,parts,'loss')
                    # A synchronized DDP forward must have a matching backward;
                    # otherwise the next iteration may fail at reducer rebuild.
                    if sync and not bad_window:
                        safe_zero=torch.nan_to_num(scaled,nan=0.0,posinf=0.0,neginf=0.0).mul(0.0)
                        scaler.scale(safe_zero).backward()
                    bad_window=True
                    opt.zero_grad(set_to_none=True)
                elif not bad_window:
                    scaler.scale(scaled).backward()
            if sync:
                if bad_window:
                    skipped_windows+=1
                    opt.zero_grad(set_to_none=True)
                    bad_window=False
                    if rank==0:print(f'[NAN GUARD] discarded accumulation window at step={step+1}; total={skipped_windows}',flush=True)
                else:
                    scaler.unscale_(opt)
                    clip=float(tc.get('grad_clip',10.))
                    # Compute norm WITHOUT clipping to preserve offending values.
                    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),max_norm=float('inf'))
                    bad_norm=not bool(torch.isfinite(norm.detach()).item())
                    norm_flag=torch.tensor(int(bad_norm),device=device,dtype=torch.int32)
                    if world>1:dist.all_reduce(norm_flag,op=dist.ReduceOp.MAX)
                    if int(norm_flag.item()):
                        # Expensive per-parameter scan ONLY on failed windows.
                        bad_grads=[]
                        if bad_norm:
                            for pname, pvalue in net.named_parameters():
                                grad=pvalue.grad
                                if grad is None: continue
                                bad=torch.logical_not(torch.isfinite(grad))
                                if bool(bad.any().item()):
                                    bad_grads.append({'parameter':pname,
                                                      'shape':list(grad.shape),
                                                      'nan':int(torch.isnan(grad).sum().item()),
                                                      'inf':int(torch.isinf(grad).sum().item())})
                        old_scale=float(scaler.get_scale()) if amp else 1.0
                        # AMP may overflow with finite forward loss, especially at start.
                        # GradScaler should reduce scale and skip this update. Do not
                        # mistake its standard backoff for corrupt labels/model weights.
                        if amp and old_scale>1.0 and amp_overflow_streak<max_amp_overflows:
                            amp_overflow_streak+=1
                            new_scale=max(old_scale/2.0,1.0)
                            scaler.update(new_scale=new_scale)
                            if rank==0:
                                print(f'[AMP BACKOFF] step={step+1} scale={old_scale:g}->{new_scale:g} '
                                      f'consecutive={amp_overflow_streak} bad_parameters={len(bad_grads)} '
                                      f'first={[g["parameter"] for g in bad_grads[:5]]}',flush=True)
                        else:
                            if bad_norm:
                                _nan_guard_report(run_dir,epoch,step,rank,batch_data,parts,'gradient',
                                                  grad_norm=float(norm.item()),amp_scale=old_scale,
                                                  grad_params=bad_grads[:150])
                            if amp: scaler.update(new_scale=max(old_scale/2.0,1/1024))
                            skipped_windows+=1
                            if rank==0:
                                print(f'[NAN GUARD] persistent nonfinite gradient step={step+1} '
                                      f'failed_windows={skipped_windows} amp_scale={old_scale:g}',flush=True)
                        opt.zero_grad(set_to_none=True)
                    else:
                        amp_overflow_streak=0
                        if sr_v2:
                            if clip>0:torch.nn.utils.clip_grad_norm_([p for g in opt.main.param_groups for p in g['params']],max_norm=clip)
                            sr_clip=float(cfg['model']['tir_roi_gagtsr'].get('sr_grad_clip',1.))
                            if sr_clip>0:torch.nn.utils.clip_grad_norm_(net.sr.parameters(),max_norm=sr_clip)
                        else:
                            if clip>0: torch.nn.utils.clip_grad_norm_(net.parameters(),max_norm=clip)
                        scaler.step(opt);scaler.update()
                        opt.zero_grad(set_to_none=True)
                if skipped_windows>max_skipped:
                    raise FloatingPointError(
                        f'[NAN GUARD] exceeded {max_skipped} bad windows in epoch {epoch+1}. '
                        f'Inspect {run_dir}/nan_diagnostics; do not silently train through persistent NaNs.'
                    )
            if parts and not local_bad:
                count+=1
                for key,val in parts.items():
                    sum_stats[key]=sum_stats.get(key,0.)+_asfloat(val)
            if rank==0 and ((step+1)%max(1,int(tc.get('progress_interval',15)))==0 or sync):
                bar.set_postfix({
                    'total':f'{sum_stats.get("total",0)/count:.3f}',
                    'local':f'{sum_stats.get("local_det",0)/count:.3f}',
                    'gaux':f'{sum_stats.get("global_aux_weighted",0)/count:.3f}',
                    'align':f'{sum_stats.get("align_weighted",0)/count:.3f}',
                    'roi+':f'{sum_stats.get("roi_positive",0)/count:.2f}',
                    'GTcrop':f'{sum_stats.get("gt_assist",0)/count:.2f}',
                })
            if args.smoke:break
        bar.close()
        if args.smoke:
            if rank==0:print('[SMOKE PASS] official YOLO initialized; joint GMLS ROI forward/backward/optimizer step',flush=True)
            break
        # All-rank correct mean of batch metrics (equal num steps from DistributedSampler).
        keys=sorted(sum_stats)
        stats={}
        for key in keys:
            value=torch.tensor([sum_stats[key],count],dtype=torch.float64,device=device)
            if world>1:dist.all_reduce(value,op=dist.ReduceOp.SUM)
            stats[key]=float((value[0]/value[1].clamp_min(1)).item())
        train_seconds=time.perf_counter()-start
        interval=max(1,int(tc.get('val_interval',1)))
        do_val=(epoch==0 or (epoch+1)%interval==0 or epoch+1==epochs)
        report=evaluate(net,val_loader,device,cfg,rank=rank,world=world) if do_val else None
        if rank==0:
            score=report['metrics']['AP50:95'] if report else best
            # GEO_FINAL_CENTER_SCRATCH100_V2: independent highest-Val-AlignIoU checkpoint.
            align_score=float(report['align_iou']) if report else -1.0
            align_improved=(report is not None and align_score>best_align)
            if align_improved:best_align=align_score
            improved=report is not None and score>best
            if improved:best=score;best_epoch=epoch+1
            print('\n'+'='*104,flush=True)
            print(f'[EPOCH {epoch+1:03d}/{epochs}] LR={lr:.7g} train={train_seconds:.1f}s '
                  f'GPU_mem={torch.cuda.memory_reserved(device)/1024**3:.2f}GiB' if device.type=='cuda' else
                  f'[EPOCH {epoch+1:03d}/{epochs}] LR={lr:.7g} train={train_seconds:.1f}s CPU',flush=True)
            def fmt(*keys):return ' '.join(f'{key}={stats.get(key,float("nan")):.5f}' for key in keys)
            print('[TRAIN LOCAL] '+fmt('local_det','local_box','local_cls','local_dfl'),flush=True)
            print(('[TRAIN GLOBAL AUX (SHARED WEIGHTS, DSBN)] ' if cfg.get('model',{}).get('shared_dsbn',{}).get('head',False) else '[TRAIN GLOBAL AUX (SEPARATE HEAD)] ')+fmt('global_aux_det','global_aux_weighted','global_aux_box','global_aux_cls','global_aux_dfl'),flush=True)
            print('[TRAIN ALIGN] '+fmt('align_weighted','align_anchor','align_coarse','align_scale','align_targetness'),flush=True)
            # CDGR_GCDS_V1_OPT_IN
            if float(cfg.get('loss',{}).get('alignment',{}).get('lambda_corr_distribution',0.0)) > 0:
                print('[GCDS] '+fmt('gcds_raw','gcds_weighted','gcds_ramp','gcds_pairs',
                    'gcds_unique_pairs','gcds_out_of_range','gcds_in_range_fraction','gcds_peak_error_px',
                    'gcds_basin_hit','gcds_target_mass_r2','gcds_entropy'),flush=True)
            print('[GMLS-v2]     '+fmt('align_v2_quality','align_v2_route','align_gmls_gt_quality','align_dmls_gt_quality'),flush=True)
            print('[GEO CENTER]  '+fmt('align_final_center','align_final_center_px','align_final_center_pairs','align_final_center_ramp'),flush=True)
            if bool(cfg.get('model',{}).get('geo_box',{}).get('enabled',False)):
                print('[GEO BOX]     '+fmt('geo_final_size','geo_final_giou','geo_final_box_weighted','geo_final_box_pairs','geo_final_box_iou'),flush=True)
            else:
                print('[GEO BOX]     disabled (01 Full baseline)',flush=True)
            if cfg.get('distillation',{}).get('enabled',False):
                print('[KD MULTISCALE] '+fmt('kd_weight','kd_raw','kd_weighted',
                      'kd_rgb_valid_rate','kd_tir_valid_rate'),flush=True)
                print('[KD RGB]        '+fmt('kd_rgb_p3','kd_rgb_p4','kd_rgb_p5','kd_rgb_quality'),flush=True)
                print('[KD TIR]        '+fmt('kd_tir_p3','kd_tir_p4','kd_tir_p5','kd_tir_quality'),flush=True)
            # CGD10_PER_EPOCH_LOG_V1
            if cfg.get('geometry_distillation', {}).get('enabled', False):
                print('[CGD-10 KD]    '+fmt('cgd_route_weight', 'cgd_warp_weight',
                      'cgd_route_raw', 'cgd_warp_raw', 'cgd_route_weighted',
                      'cgd_warp_weighted', 'cgd_total_weighted'),flush=True)
                print('[CGD-10 TEACH] '+fmt('cgd_teacher_rgb_valid','cgd_teacher_tir_valid',
                      'cgd_pair_valid','cgd_pair_quality',
                      'cgd_teacher_pair_delta_error_px','cgd_teacher_geometry_consistency',
                      'cgd_route_eligible',
                      'cgd_route_teacher_agreement','cgd_route_target_dmls'),flush=True)
                print('[CGD-10 WARP]  '+fmt('cgd_warp_center_px','cgd_warp_soft_overlap',
                      'cgd_warp_size_loss'),flush=True)
            # CGD10_FEATURE_GEOMETRY_V2_METRICS
            if cfg.get('geometry_distillation', {}).get('mode') == 'feature_geometry_v2':
                print('[CGD-10 V2 KD]   '+fmt('cgd_route_raw','cgd_offset_raw','cgd_warp_raw',
                    'cgd_route_weighted','cgd_offset_weighted','cgd_warp_weighted','cgd_total_weighted'),flush=True)
                print('[CGD-10 V2 FEAT] '+fmt('cgd_teacher_rgb_concentration',
                    'cgd_teacher_tir_concentration','cgd_teacher_rgb_center_shift_px',
                    'cgd_teacher_tir_center_shift_px','cgd_teacher_pair_delta_error_px',
                    'cgd_pair_quality'),flush=True)
                print('[CGD-10 V2 GEO]  '+fmt('cgd_offset_error_features','cgd_offset_valid_rate',
                    'cgd_route_eligible','cgd_route_agreement','cgd_warp_center_px',
                    'cgd_warp_size_loss','cgd_warp_response_overlap'),flush=True)
            # CDGR_GEOBOX_CENTER_SCALE_EPOCH_LOG_V1
            if cfg.get('model',{}).get('geometry_refinement',{}).get('enabled',False):
                print('[CDGR GEOMETRY] '+fmt('cdgr_center_shift_px',
                    'cdgr_scale_log_residual','cdgr_scale_saturation_rate'),flush=True)
            # CDGR_GSAR_V1
            if cfg.get('model',{}).get('tir_roi_gsar',{}).get('enabled',False):
                print('[GSAR ROI] '+fmt('gsar_roi_width','gsar_roi_height','gsar_zoom_x',
                    'gsar_zoom_y','gsar_gain','gsar_active_frac','gsar_valid_frac'),flush=True)
                print('[GSAR RECON] '+fmt('gsar_delta_abs','gsar_rec_raw','gsar_rec_weighted',
                    'gsar_syn_l1','gsar_syn_base_l1','gsar_syn_edge','gsar_rec_ramp'),flush=True)
            # CDGR_GAGTSR_V1
            if sr_v2:
                print('[GA-GTSR V2 ROI] '+fmt('sr_delta_abs','sr_t_delta_abs','sr_rt_delta_abs','sr_guide_effect_abs','sr_zoom_x','sr_zoom_y','sr_active_fraction'),flush=True)
                print('[GA-GTSR V2 SYN] '+fmt('sr_rec_raw','sr_rec_weighted','sr_pairs','sr_l1_pred','sr_l1_bilinear','sr_no_guide_l1','sr_fg_gain','sr_psnr_gain','sr_guide_l1_gain','sr_guide_fg_gain','sr_gain_loss','sr_consistency','sr_syn_t_delta','sr_syn_rt_delta','sr_syn_valid_rgb'),flush=True)
                print('[GA-GTSR V2 LR] main='+str(opt.param_groups[0]['lr'])+' sr='+str(opt.param_groups[-1]['lr']),flush=True)
            elif cfg.get('model',{}).get('tir_roi_gagtsr',{}).get('enabled',False):
                print('[GA-GTSR ROI] '+fmt('sr_delta_abs','sr_zoom_x','sr_zoom_y','sr_roi_guide','sr_alpha'),flush=True)
                print('[GA-GTSR SYN] '+fmt('sr_rec_raw','sr_rec_weighted','sr_pairs','sr_l1_pred','sr_l1_bilinear','sr_fg_gain','sr_psnr_gain','sr_edge_loss','sr_consistency','sr_syn_delta_abs','sr_rgb_guide_fg','sr_rgb_guide_bg'),flush=True)
            # CDGR_GARF_LOCAL_FUSION_LOG_V1
            if cfg.get('model',{}).get('garf_local_fusion',{}).get('enabled',False):
                for _s in (3,4,5):
                    print(f'[GARF P{_s}] '+fmt(
                        f'garf_p{_s}_gate_mean',f'garf_p{_s}_gate_std',
                        f'garf_p{_s}_gate_low_frac',f'garf_p{_s}_gate_high_frac',
                        f'garf_p{_s}_tir_delta_over_rgb'),flush=True)
            # CDGR_LCMF_LOCAL_CORRESPONDENCE_LOG_V1
            if cfg.get('model',{}).get('lcmf_local_fusion',{}).get('enabled',False):
                for _s in (3,4,5):
                    print(f'[LCMF P{_s}] '+fmt(
                        f'lcmf_p{_s}_flow_px',f'lcmf_p{_s}_peak_prob',
                        f'lcmf_p{_s}_resample_mix',f'lcmf_p{_s}_tir_resample_delta',
                        f'lcmf_p{_s}_interaction_ratio',f'lcmf_p{_s}_effective_delta_ratio'),flush=True)
            # CDGR_THRF_P2_THREE_STREAM_LOG_V1
            if cfg.get('model',{}).get('tir_guided_hr_fusion',{}).get('enabled',False):
                print('[THRF AUX TIR] '+fmt('thrf_tir_target_loss','thrf_tir_target_weighted','thrf_tir_heat_supervised_roi_frac'),flush=True)
                for _s in ('p3','p4','p5'):
                    print(f'[THRF {_s.upper()}] '+fmt(
                        f'thrf_{_s}_correction_over_add',f'thrf_{_s}_rgb_feature_abs',
                        f'thrf_{_s}_tir_feature_abs',f'thrf_{_s}_detail_feature_abs'),flush=True)
                print('[THRF P2 QUERY] '+fmt('thrf_p3_attention_max','thrf_p3_attention_entropy',
                      'thrf_p3_tir_heat_probability','thrf_p3_detail_abs'),flush=True)
            # CDGR_THRF_V2_PHASE_PRESERVING_LOG
            if cfg.get('model',{}).get('thrf_v2',{}).get('enabled',False):
                print('[THRF-V2 QUERY] '+fmt('thrf2_neighbor_entropy','thrf2_neighbor_peak','thrf2_center_attention','thrf2_phase_peak','thrf2_detail_abs'),flush=True)
                print('[THRF-V2 FUSION] '+fmt('thrf2_delta_over_add','thrf2_rgb_abs','thrf2_tir_abs'),flush=True)
                print('[THRF-V2 TIR] '+fmt('thrf2_tir_heat_loss','thrf2_tir_heat_weighted','thrf2_tir_heat_mean','thrf2_tir_supervised_roi_frac','thrf2_tir_positive_rois'),flush=True)
            # CDGR_SMF_STATS_V1
            if cfg.get('model',{}).get('scale_matched_fusion',{}).get('enabled',False):
                print('[SMF TIR/RGB] '+fmt('smf_p3_tir_over_rgb','smf_p4_tir_over_rgb','smf_p5_tir_over_rgb'),flush=True)
                print('[SMF GRID] '+fmt('smf_p3_tir_grid_ratio','smf_p4_tir_grid_ratio','smf_p5_tir_grid_ratio'),flush=True)
                print('[SMF SOURCE] '+fmt('smf_source_span_x','smf_source_span_y','smf_source_above_local_frac'),flush=True)
            if cfg.get('model',{}).get('mcf',{}).get('enabled'):
                mc=cfg['model']['mcf']
                for mode in ('rgb','tir'):
                    if mc.get('lambda_'+mode,0)>0:
                        print('[MCF MONO '+mode.upper()+'] '+fmt('mcf_'+mode+'_mono','mcf_'+mode+'_weighted','mcf_'+mode+'_valid_frac','mcf_'+mode+'_positive_boxes','mcf_'+mode+'_extra_rois'),flush=True)
                if mc.get('fusion_enabled'):
                    for idx in mc['fusion_indices']:
                        pp='mcf_p'+str({4:3,6:4,10:5}[idx])+'_'
                        print('[MCF FUSION '+pp+'] '+fmt(*(pp+k for k in ('t_to_r_over_add','r_to_t_over_add','delta_over_add','gate_t_to_r','gate_r_to_t','attn_t_to_r_peak','attn_r_to_t_peak'))),flush=True)
                if mc.get('rgb_perturb_p',0)>0:print('[MCF RGB PERTURB] '+fmt('mcf_rgb_perturb_frac'),flush=True)
                if report and 'mcf_rgb_AP50:95' in report:
                    print('[MCF VAL SHARED ROI PAIRED RGB GT] '+str({k:v for k,v in report.items() if k.startswith('mcf_')}),flush=True)
            # CDGR_GPCF_MONITOR_V1
            gc=cfg.get('model',{}).get('gpcf',{})
            if gc.get('enabled'):
                for idx in gc['indices']:
                    pp='gpcf_p'+str({4:3,6:4}[idx])+'_'
                    print('[GPCF '+pp+'] '+fmt(*(pp+k for k in ('t_to_r_ratio','r_to_t_ratio','geo_weight','gate_t_to_r','gate_r_to_t'))),flush=True)
            # CDGR_JCE_MONITOR_V1
            gc=cfg.get('model',{}).get('jce',{})
            if gc.get('enabled'):
                for scale in (3,4,5):
                    pp='jce_p'+str(scale)+'_'
                    print('[JCE '+pp+'] '+fmt(*(pp+k for k in ('delta_over_add','rgb_weight','tir_weight','interaction_weight','fused_abs'))),flush=True)
                    if {3:4,4:6,5:10}[scale] in gc['feedback_indices']:
                        print('[JCE FEEDBACK '+pp+'] '+fmt(*(pp+k for k in ('t_to_r_ratio','r_to_t_ratio'))),flush=True)
                print('[JCE ROBUST] '+fmt('jce_robust_raw','jce_robust_weighted','jce_robust_frac','jce_robust_rois'),flush=True)
            print('[ROI GUIDE]   '+fmt('roi_guide','roi_center','roi_positive','roi_tir_valid','gt_assist','roi_count'),flush=True)
            if report:
                m=report['metrics']
                print(f'[VAL SINGLE] P={m["P"]:.5f} R={m["R"]:.5f} AP50={m["AP50"]:.5f} '
                      f'AP75={m["AP75"]:.5f} AP50:95={m["AP50:95"]:.5f}',flush=True)
                print(f'[VAL ROI Top-{net.num_rois}] GT_coverage={report["roi_gt_coverage"]:.4f} '
                      f'GT_hit={report["roi_gt_hit"]}/{report["roi_gt_total"]} '
                      f'guide_err={report["guide_center_error_sem_px"]:.2f}px '
                      f'TIR_valid={report["tir_valid"]:.3f} RoIs={report["roi_count"]} ROIs/img={report["rois_per_image"]:.2f}',flush=True)
                print(f'[VAL GTGA] AlignIoU={report["align_iou"]:.4f} '
                      f'center_error={report["align_center_error_sem_px"]:.2f}px '
                      f'val_seconds={report["seconds"]:.1f}',flush=True)
            else:
                print(f'[VAL] skipped (interval={interval})',flush=True)
            print(f'[BEST] AP50:95={best:.6f} at epoch={best_epoch}',flush=True)
            print('='*104,flush=True)
        sched.step()  # all ranks
        if rank==0:
            if improved:_checkpoint(run_dir/'weights'/'best.pt',net,opt,sched,scaler,epoch+1,best,best_epoch,cfg)
            if align_improved:
                _checkpoint(run_dir/'weights'/'best_align.pt',net,opt,sched,scaler,epoch+1,best,best_epoch,cfg)
            _checkpoint(run_dir/'weights'/'last.pt',net,opt,sched,scaler,epoch+1,best,best_epoch,cfg)
            row={'epoch':epoch+1,'lr':lr,'train_seconds':train_seconds,'best':best,'best_epoch':best_epoch,**stats}
            if report:
                row.update({f'val_{k}':v for k,v in report['metrics'].items()})
                row.update({f'val_{k}':v for k,v in report.items() if k!='metrics'})
            histfile=run_dir/'history.jsonl'
            with histfile.open('a',encoding='utf-8') as ff:
                ff.write(json.dumps(row,ensure_ascii=False)+'\n')
            # CSV rewritten from JSONL to ensure stable schema and restart support.
            with histfile.open('r',encoding='utf-8') as f:rows=[json.loads(l) for l in f if l.strip()]
            cols=[]
            for r in rows:
                for k in r:
                    if k not in cols:cols.append(k)
            with (run_dir/'epoch_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
                wr=csv.DictWriter(f,fieldnames=cols);wr.writeheader();wr.writerows(rows)
        if world>1:dist.barrier()
    if world>1 and dist.is_initialized():dist.destroy_process_group()


def run_val(args):
    cfg=load_config(args.cfg)
    from engine.runtime import select_device
    device=select_device(args.device)
    net=GMLSV2OneHeadHybrid(cfg,verbose=True).to(device)
    ckpt=args.weights or str(Path(cfg['output']['project'])/cfg['output']['name']/'weights'/'best.pt')
    info=_load_checkpoint(ckpt,net)
    print(f'[LOADED] {ckpt}, epoch={info["epoch"]}, architecture={info["architecture"]}',flush=True)
    loader,_=build_loader(cfg,args.split,int(args.batch),int(args.workers),rank=0,world=1)
    report=evaluate(net,loader,device,cfg,smoke=args.smoke,preview_dir=args.plots)
    m=report['metrics']
    print(f'[TEST HYBRID ONE SHARED HEAD Top-{net.num_rois}] P={m["P"]:.6f} R={m["R"]:.6f} AP50={m["AP50"]:.6f} '
          f'AP75={m["AP75"]:.6f} AP50:95={m["AP50:95"]:.6f}',flush=True)
    print(f'[ROI] GT_coverage={report["roi_gt_coverage"]:.4f} '
          f'TIR_valid={report["tir_valid"]:.4f} guide_error={report["guide_center_error_sem_px"]:.2f}px '
          f'AlignIoU={report["align_iou"]:.4f} images={report["images"]} ',flush=True)
    target=Path(args.save_dir or (Path(cfg['output']['project'])/cfg['output']['name']/'evaluation'))
    target.mkdir(parents=True,exist_ok=True)
    out=target/f'{args.split}_metrics.json'
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'[SAVED] {out}',flush=True)
