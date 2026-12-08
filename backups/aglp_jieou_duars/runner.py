"""Independent training / validation for AGLP. No imports from legacy ROI patches."""
from __future__ import annotations
import argparse, os, sys, json, math, time, random
from pathlib import Path
from datetime import timedelta
from contextlib import nullcontext
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from tqdm import tqdm
import cv2
from ultralytics.utils.metrics import DetMetrics
from datasets.rsdt_dataset import build_rsdt_dataset
from engine.runtime import load_config, set_seed, parse_device_ids, select_device, preprocess_batch, autocast_context, make_grad_scaler, synchronize
from engine.evaluator import prepare_semantic_ground_truth, process_single_image, tensor_to_bgr
from .model import AGLP
from .duars import summarize as summarize_duars
from .optimizer_factory import settings as optimizer_settings, build_optimizer, check_resume_optimizer, describe_optimizer  # AGLP_OPTIMIZER_YAML_V1
from .settings import validate, model_signature
from .acri_refine import summarize_counts as summarize_rq


def ablation_full(cfg):
    from .settings import choices
    a,g,f,_=choices(cfg['model'])
    return a and g and f=='reliability'


def load_cfg(path):
    cfg=load_config(path)
    if cfg['model']['variant']!='aglp_acri_alga_v2':raise ValueError('Not AGLP config')
    if cfg['model']['nc']!=1: raise ValueError('AGLP requires single-class detection')  # AGLP_AUTO_YOLO_NAME_V1
    m=cfg['model'];d=cfg['data'];a=m['acri'];al=m['alga'];t=cfg['train']
    if d['rgb_semantic_imgsz']!=640 or d['tir_imgsz']!=640:
        raise ValueError('RGB semantic and TIR must remain 640')
    if type(d['rgb_imgsz']) is not int or d['rgb_imgsz']%32 or d['rgb_imgsz']<a['max_crop']:
        raise ValueError('RGB high size must be a multiple of 32 and >= max_crop')
    if m['local_input']%32 or a['topk'] not in (1,2) or not 32<=a['min_crop']<=a['max_crop']<=1920:raise ValueError('Invalid ROI settings')
    if a['dim']%8 or a['dim']%a['heads'] or a['tokens']<2 or not al['scale_x'] or not al['scale_y'] or min(al['scale_x']+al['scale_y'])<=0:raise ValueError('Invalid attention/scale settings')
    if t['batch']<1 or t['accumulate']<1 or t['epochs']<1:raise ValueError('Invalid training configuration')
    validate(cfg)
    u=a['duars']
    if not (m['name']=='yolo26s' and ablation_full(cfg) and cfg.get('decoupling',{}).get('enabled',True)):
        raise ValueError('DUARS package requires full YOLO26s / decoupled interface')
    if u['scales']!=sorted(set(u['scales'])) or not u['scales'] or any(not a['min_crop']<=v<=a['max_crop'] for v in u['scales']):raise ValueError('Invalid DUARS scale anchors')
    if any(u[k]<=0 for k in ('hidden','probe_interval','prediction_temperature','utility_temperature','ramp_epochs','coverage_penalty','utility_weight','coverage_weight')) or u['warmup_epochs']<0 or u['probe_start_epoch']<1:raise ValueError('Invalid DUARS hyperparameters')
    optimizer_settings(cfg['train'])
    return cfg


def make_loader(cfg,split,batch,workers,rank=0,world=1):
    d=cfg['data'];a=cfg['augment']; train=split=='train'
    ds=build_rsdt_dataset(rgb_yaml=d['rgb'],tir_yaml=d['tir'],split=split,rgb_high_imgsz=d['rgb_imgsz'],rgb_semantic_imgsz=d['rgb_semantic_imgsz'],tir_imgsz=d['tir_imgsz'],pair_mode=d['pair_mode'],augment=train,fliplr=a.get('fliplr',.5),flipud=a.get('flipud',0.),photo_cfg=a if train else None,strict_pair=True)
    collate=ds.collate_fn;sampler=None
    if world>1:
        if train:sampler=DistributedSampler(ds,num_replicas=world,rank=rank,shuffle=True,seed=cfg['train']['seed'],drop_last=False)
        else:ds=Subset(ds,range(rank,len(ds),world))  # No duplicate validation samples.
    loader=DataLoader(ds,batch_size=batch,num_workers=workers,shuffle=train and sampler is None,sampler=sampler,collate_fn=collate,pin_memory=torch.cuda.is_available(),persistent_workers=workers>0,drop_last=False)
    return loader,sampler


def summarize(c):
    def div(a,b):return c.get(a,0)/c.get(b,1) if c.get(b,0)>0 else None
    return dict(mean_roi_count=div('roi_count','image_count'),rgb_center_distance_px=div('rgb_center_distance_sum','roi_pair_count'),tir_center_distance_px=div('tir_center_distance_sum','roi_pair_count'),rgb_same_center_ratio=div('rgb_same_center_count','roi_pair_count'),tir_same_center_ratio=div('tir_same_center_count','roi_pair_count'),rgb_duplicate_index_ratio=div('rgb_duplicate_index_count','roi_pair_count'),rgb_pair_iou=div('rgb_pair_iou_sum','roi_pair_count'),tir_pair_iou=div('tir_pair_iou_sum','roi_pair_count'),tir_association_similarity=div('tir_association_similarity_sum','roi_pair_count'),tir_square_coverage=div('tir_square_covered','pair_total'),tir_square_valid_ratio=div('tir_square_valid_sum','roi_count'),rgb_top1_coverage=div('rgb_top1','rgb_total'),rgb_top1_coverage95=div('rgb_top1_95','rgb_total'),rgb_topk_coverage95=div('rgb_topk_95','rgb_total'),rgb_topk_coverage100=div('rgb_topk_100','rgb_total'),rgb_best_coverage_mean=div('rgb_best_coverage_sum','rgb_total'),rgb_overlap_rate=div('rgb_overlap_count','roi_pair_count'),rgb_topk_coverage=div('rgb_topk','rgb_total'),tir_prior_coverage=div('prior_covered','pair_total'),tir_coverage=div('tir_covered','pair_total'),joint_coverage=div('joint_covered','pair_total'),align_iou_conditional=div('align_iou_sum','eligible'),coarse_iou_conditional=div('coarse_iou_sum','eligible'),align_iou_top1_all=div('align_top1_sum','pair_total'),align_iou_topk_best_all=div('align_topk_best_sum','pair_total'),prior_center_err_px=div('prior_err_sum','eligible'),scale_log_error=div('scale_err_sum','eligible'),mean_rgb_roi_px=div('roi_px_sum','roi_count'),mean_tir_roi_w=div('tir_w_sum','roi_count'),mean_tir_roi_h=div('tir_h_sum','roi_count'),tir_valid_ratio=div('tir_valid_sum','roi_count'),roi_min_fraction=div('roi_min_count','roi_count'),roi_max_fraction=div('roi_max_count','roi_count'),eligible_rois=c.get('eligible',0),valid_pairs=c.get('pair_total',0),total_rgb_gt=c.get('rgb_total',0),roi2_exclusive_coverage=div('roi2_exclusive','rgb_total') if c.get('roi_pair_count',0)>0 else None,top1_center_error_high_px=div('candidate_center_sum','pair_total'),error_calibration=div('error_calibrated','eligible'),quality_rank_accuracy=div('quality_rank_hit','quality_rank_count'),tir_hypothesis_coverage=div('hyp_hit','pair_total'),hr_anchor_before_px=div('anchor_before_sum','eligible'),hr_anchor_after_px=div('anchor_after_sum','eligible'),p2_iou_conditional=div('p2_iou_sum','eligible'),geometry_quality_mae=div('quality_error_sum','quality_count'),roi_near_min_fraction=div('roi_near_min','roi_count'),roi_near_max_fraction=div('roi_near_max','roi_count'),roi_lt480_fraction=div('roi_lt480','roi_count'),roi_480_640_fraction=div('roi_480_640','roi_count'),roi_ge640_fraction=div('roi_ge640','roi_count'),error_x_calibration=div('error_x_calibrated','eligible'),error_y_calibration=div('error_y_calibrated','eligible'),**{f'tir_weight_p{j}_mean':div(f'weight_p{j}_sum','roi_count') for j in (3,4,5)})


class Meter:
    def __init__(self,model):
        self.model=model;self.handles=[];self.ops=0;self.enabled=False
        def hook(m,inp,out):
            if not self.enabled or not torch.is_tensor(out):return
            if isinstance(m,torch.nn.Conv2d):self.ops+=2*out.numel()*(m.in_channels//m.groups)*math.prod(m.kernel_size)
            elif isinstance(m,torch.nn.Linear):self.ops+=2*out.numel()*m.in_features
        for m in model.modules():
            if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear)):self.handles.append(m.register_forward_hook(hook))
    def close(self):
        for h in self.handles:h.remove()


def preview(batch,pred,x,idx,path):
    # Full-frame RGB/TIR with adaptive actual crops; first ROI pair also saved.
    p=x['p'];g=x['g'];k=p['origin'].shape[1];r=tensor_to_bgr(batch['rgb_img'][idx]);t=tensor_to_bgr(batch['tir_img'][idx]);h,w=r.shape[:2];ht,wt=t.shape[:2];colors=[(255,160,20),(70,210,220),(180,70,230),(40,180,80)]
    for j in range(k):
        color=colors[j];o=p['origin'][idx,j];z=p['extent'][idx,j];a=g['anchor'][idx*k+j];c=g['center'][idx*k+j];s=g['scale'][idx*k+j];qo=c-a*s
        def rect(im,lo,hi,wh):
            lo=(lo*lo.new_tensor(wh)).detach().cpu().int().tolist();hi=(hi*hi.new_tensor(wh)).detach().cpu().int().tolist();cv2.rectangle(im,tuple(lo),tuple(hi),color,2)
        rect(r,o,o+z,(w,h));so=x['tir_origin'][idx*k+j];sz=x['tir_extent'][idx*k+j];rect(t,so,so+sz,(wt,ht))
        if p['tir_prob'].shape[-1]>1:
            pc=p['tir_center'][idx,j];pe=p['tir_search_extent'][idx,j];rect(t,pc-pe/2,pc+pe/2,(wt,ht))
    sem=tensor_to_bgr(batch['rgb_semantic_img'][idx]);gt=prepare_semantic_ground_truth(batch,idx)
    for bb in gt['bboxes'].detach().cpu().int().tolist():cv2.rectangle(sem,tuple(bb[:2]),tuple(bb[2:]),(0,255,0),2)
    for bb,conf in zip(pred['bboxes'].detach().cpu().int().tolist(),pred['conf'].detach().cpu().tolist()):
        if conf>=.25:cv2.rectangle(sem,tuple(bb[:2]),tuple(bb[2:]),(0,220,255),2)
    tiles=[cv2.resize(r,(640,640)),cv2.resize(t,(640,640)),sem]+[tensor_to_bgr(x[key][idx*k+j]) for j in range(k) for key in ('rgb','tir')]
    tiles=[cv2.resize(z,(480,480)) for z in tiles]
    path.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(path),np.concatenate(tiles,axis=1))


@torch.no_grad()
def evaluate(net,loader,device,cfg,rank=0,world=1,plots=None,benchmark=False,warmup=3):
    net.eval();ev=cfg['eval'];records=[];counts={};seen=0;seconds=0.;meter=Meter(net) if benchmark else None
    try:
        for bi,batch in enumerate(tqdm(loader,desc='AGLP val/test',disable=rank!=0)):
            batch=preprocess_batch(batch,device);n=len(batch['rgb_img'])
            if benchmark and bi==0:
                for _ in range(warmup):
                    with autocast_context(device,cfg['train']['amp']): net.predict(batch)
            if meter:meter.enabled=True
            synchronize(device);start=time.perf_counter()
            with autocast_context(device,cfg['train']['amp']):preds,x=net.predict(batch)
            synchronize(device);seconds+=time.perf_counter()-start
            if meter:meter.enabled=False
            c=net.diagnostics(batch,x)
            for key,v in c.items():counts[key]=counts.get(key,0)+v
            counts['image_count']=counts.get('image_count',0)+n
            iouv=torch.linspace(.5,.95,10,device=device)
            for i,p in enumerate(preds):
                gt=prepare_semantic_ground_truth(batch,i);tc=gt['cls'].float().cpu().numpy()
                records.append(dict(tp=process_single_image(p,gt,iouv),conf=p['conf'].float().cpu().numpy(),pred_cls=p['cls'].float().cpu().numpy(),target_cls=tc,target_img=np.unique(tc),im_name=str(batch['rgb_path'][i])))
                if plots is not None and seen+i<ev.get('preview_num',8):preview(batch,p,x,i,Path(plots)/f'{seen+i:04d}.jpg')
            seen+=n
    finally:
        if meter:meter.close()
    pack=(records,counts,seen,seconds,0 if meter is None else meter.ops)
    if world>1:
        gathered=[None]*world if rank==0 else None;dist.gather_object(pack,gathered,dst=0)
        if rank!=0:return None
    else:gathered=[pack]
    records=[];counts={};seen=0;seconds=0.;ops=0
    for rec,c,n,s,f in gathered:
        records+=rec;seen+=n;seconds+=s;ops+=f
        for key,v in c.items():counts[key]=counts.get(key,0)+v
    if not seen:raise RuntimeError('Empty evaluation split')
    metric=DetMetrics(names=net.names)
    for rec in records:metric.update_stats(rec)
    metric.process(plot=False);p,r,a50,ap=map(float,metric.mean_results())
    out=dict(P=p,R=r,AP50=a50,AP75=float(metric.box.map75),AP5095=ap,images=seen,**summarize(counts),counts=counts)
    out.update(summarize_rq(counts))
    out.update(summarize_duars(counts))
    if 'moment_count' in counts:  # FFTD_DMLS_GTGA_CDGR_V1
        den=counts['moment_count']
        for dst,src in (('moment_iou_conditional','moment_iou_sum'),('prior_scale_log_error','moment_pre_scale_err_sum'),('moment_scale_log_error','moment_scale_err_sum')):
            out[dst]=counts[src]/den if den else None
    # Undefined module-specific diagnostic metrics are N/A, not fabricated zeros.
    ab=cfg['model'].get('ablation',{})
    if not ab.get('use_acri',True):
        for key in ('error_calibration','error_x_calibration','error_y_calibration','quality_rank_accuracy','tir_association_similarity'):out[key]=None
    if not ab.get('use_alga',True):
        for key in ('coarse_iou_conditional','p2_iou_conditional','geometry_quality_mae','hr_anchor_before_px','hr_anchor_after_px','tir_prior_coverage','prior_center_err_px','tir_hypothesis_coverage','tir_association_similarity','moment_iou_conditional','prior_scale_log_error','moment_scale_log_error'):out[key]=None
    if benchmark:out.update(params_M=sum(p.numel() for p in net.parameters())/1e6,FLOPs_G_conv_linear=ops/seen/1e9,FPS=seen/max(seconds,1e-8),seconds=seconds)
    return out


def atomic_save(obj,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,path)



# AGLP_PRETTY_LOGS_V1
def _log_num(v, digits=5):
    return 'N/A' if v is None or not math.isfinite(float(v)) else f'{float(v):.{digits}f}'


def _log_fields(obj, keys, digits=5):
    return ' '.join(f'{key}={_log_num(obj.get(key),digits)}' for key in keys)


def _pretty_epoch(e, cfg, sums, report, lr, train_seconds, gpu_mem, val_seconds, skips):
    tc=cfg['train']; lc=cfg['loss']; k=cfg['model']['acri']['topk']
    ramp=min(1.,(e+1)/max(tc['align_warmup'],1))
    print(f'\n[EPOCH {e+1:03d}/{tc["epochs"]}] LR={lr:.9g} train={train_seconds:.1f}s GPU_mem={gpu_mem:.2f}GiB skipped_steps={skips}',flush=True)
    print('[TRAIN LOCAL] '+_log_fields(sums,('det','total')))
    print('[TRAIN ACRI] '+_log_fields(sums,('proposal','association','range_loss'))+f' proposal_weighted={lc["proposal"]*sums["proposal"]:.5f}')
    print('[TRAIN CANDIDATE] '+_log_fields(sums,('candidate_center','candidate_size','candidate_quality','candidate_uncertainty','candidate_coverage','candidate_margin','candidate_compact','candidate_association')))
    if cfg['model']['acri'].get('refine',{}).get('enabled',False):
        print('[TRAIN ACRI RQ] '+_log_fields(sums,('candidate_feedback','candidate_dense_center','candidate_dense_quality')))
    print('[TRAIN ALGA] '+_log_fields(sums,('align','align_corr','align_p2_corr','align_anchor','align_center','align_size','align_giou','align_query','align_geometry_quality')))
    if cfg['model']['alga'].get('estimator') in ('dmls_gtga_cdgr','dmls_gtga_no_cdgr'):  # FFTD_DMLS_GTGA_NO_CDGR_V1
        print(('[TRAIN DMLS GTGA NO CDGR] ' if cfg['model']['alga'].get('estimator')=='dmls_gtga_no_cdgr' else '[TRAIN DMLS GTGA CDGR] ')+_log_fields(sums,('align_moment_heat','align_moment_scale')))
    if not cfg['model'].get('ablation',{}).get('use_acri',True) and cfg['model'].get('ablation',{}).get('use_alga',True):print('[TRAIN FIXED PRIOR] '+_log_fields(sums,('align_fixed_prior_detection',)))
    print('[TRAIN FUSION] '+_log_fields(sums,('geometry_quality','tir_weight_p3','tir_weight_p4','tir_weight_p5','geometry_feedback')))
    probes=sums.get('grad_probes',0.);print('[GRAD FEATURE P3] '+_log_fields({key:sums.get(key,0.)/probes if probes>0 else None for key in ('grad_det','grad_align','grad_cos')},('grad_det','grad_align','grad_cos'))+f' probe_fraction={probes:.4f}')
    print(f'[ALIGN WEIGHT] align_weighted={lc["alignment"]*ramp*sums["align"]:.5f} align_ramp={ramp:.5f}')
    print('[TRAIN ROI] '+_log_fields(sums,('positive','tir_valid','gt_assisted'))+f' RGB_size={sums["roi_px"]:.2f}px TIR_size={sums["tir_roi_w"]:.2f}x{sums["tir_roi_h"]:.2f}px')
    pr=sums.get('duars_probe',0.)
    print('[TRAIN DUARS] '+_log_fields(sums,('duars_alpha','duars_base_px','duars_learned_px','duars_size_px','duars_expand','duars_shrink','duars_coverage'))+f' probe_fraction={pr:.4f} utility={_log_num(sums.get("duars_utility",0.)/pr if pr else None)} alt_win={_log_num(sums.get("duars_probe_win",0.)/pr if pr else None)} cost_gain={_log_num(sums.get("duars_probe_delta",0.)/pr if pr else None)}')
    if report is None: return
    print('[VAL DUARS] '+_log_fields(report,('duars_original_mean_px','duars_mean_px','duars_roi1_mean_px','duars_roi2_mean_px','duars_expand_ratio','duars_shrink_ratio','duars_original_probability')))
    c=report.get('counts',{})
    print('[VAL SINGLE] '+_log_fields(report,('P','R','AP50','AP75','AP5095')).replace('AP5095=','AP50:95='))
    print(f'[VAL ACRI Top-{k}] '+_log_fields(report,('rgb_top1_coverage','rgb_topk_coverage','tir_prior_coverage'),4)+f' RGB_hit={c.get("rgb_topk","N/A")}/{report.get("total_rgb_gt","N/A")} prior_center_err={_log_num(report.get("prior_center_err_px"),2)}px')
    print('[VAL ROI SIZE] '+f'RGB_mean={_log_num(report.get("mean_rgb_roi_px"),2)}px TIR_mean={_log_num(report.get("mean_tir_roi_w"),2)}x{_log_num(report.get("mean_tir_roi_h"),2)}px '+_log_fields(report,('roi_min_fraction','roi_max_fraction'),4))
    print('[VAL ALGA] '+_log_fields(report,('coarse_iou_conditional','align_iou_conditional','align_iou_top1_all','align_iou_topk_best_all'),4))
    print('[VAL ROI DIVERSITY] '+_log_fields(report,('rgb_center_distance_px','tir_center_distance_px','rgb_same_center_ratio','tir_same_center_ratio','rgb_duplicate_index_ratio','rgb_pair_iou','tir_pair_iou','tir_association_similarity','tir_square_coverage','tir_square_valid_ratio'),4))
    print('[VAL ROI COMPACT] '+_log_fields(report,('rgb_top1_coverage95','rgb_topk_coverage95','rgb_topk_coverage100','rgb_best_coverage_mean','rgb_overlap_rate','rgb_pair_iou'),4))
    print('[VAL ROI DISTRIBUTION] '+_log_fields(report,('roi_near_min_fraction','roi_near_max_fraction','roi_lt480_fraction','roi_480_640_fraction','roi_ge640_fraction'),4))
    print('[VAL V2 ACRI] '+_log_fields(report,('roi2_exclusive_coverage','top1_center_error_high_px','error_calibration','error_x_calibration','error_y_calibration','quality_rank_accuracy','tir_hypothesis_coverage'),4))
    if 'rq_raw_top1_coverage' in report:
        print('[VAL ACRI RQ] '+_log_fields(report,('rq_raw_top1_coverage','rq_feedback_top1_coverage','rq_raw_pool_oracle_coverage','rq_pool_oracle_coverage','rq_raw_top1_center_px','rq_feedback_top1_center_px','rq_pool_oracle_center_px','rq_top1_changed_ratio','rq_roi2_fallback_ratio','rq_roi2_relative_score','rq_feedback_strength','rq_local_short_mean_px','rq_small_local_short_mean_px'),4))
    print('[VAL V2 ALGA] '+_log_fields(report,('hr_anchor_before_px','hr_anchor_after_px','p2_iou_conditional','geometry_quality_mae'),4))
    print('[VAL FUSION] '+_log_fields(report,('tir_weight_p3_mean','tir_weight_p4_mean','tir_weight_p5_mean'),4))
    print('[VAL JOINT] '+_log_fields(report,('tir_coverage','joint_coverage','tir_valid_ratio','scale_log_error'),4)+f' joint_hit={c.get("joint_covered","N/A")}/{report.get("valid_pairs","N/A")}')
    print(f'[VAL SUMMARY] images={report["images"]} eligible_rois={report.get("eligible_rois","N/A")} valid_pairs={report.get("valid_pairs","N/A")} RoIs={c.get("roi_count","N/A")} ROIs/img={_log_num(c.get("roi_count")/report["images"] if c.get("roi_count") is not None and report["images"] else None,2)} val_seconds={val_seconds:.1f}',flush=True)


def _best_epoch_from_history(run, best, best_align, last_epoch):
    ap_epoch=align_epoch=None
    path=run/'history.jsonl'
    if not path.is_file():return ap_epoch,align_epoch
    for line in path.read_text().splitlines():
        try:
            row=json.loads(line);v=row.get('val');ep=int(row['epoch'])
            if not v or ep>last_epoch:continue
            if ap_epoch is None and v.get('AP5095')==best:ap_epoch=ep
            if align_epoch is None and v.get('align_iou_top1_all')==best_align:align_epoch=ep
        except (ValueError,TypeError,KeyError):continue
    return ap_epoch,align_epoch


def _report_bad_grads(net,rank,e,bi,scale):
    from collections import Counter
    groups=Counter();examples=[]
    for name,p in net.named_parameters():
        if p.grad is None:continue
        g=p.grad.detach();bad=~torch.isfinite(g)
        n=int(bad.sum().item())
        if n:
            group='.'.join(name.split('.')[:2]);groups[group]+=1
            if len(examples)<16:examples.append(f'{name}:{n}/{g.numel()}')
    print(f'[NONFINITE GRAD] rank={rank} epoch={e+1} batch={bi+1} scale={scale:g} bad_parameter_tensors={sum(groups.values())} groups={dict(groups)} examples={examples}',flush=True)
    if not groups:print('[NONFINITE GRAD] Individual gradients finite but aggregate norm overflowed.',flush=True)


def train_main():
    p=argparse.ArgumentParser();p.add_argument('--cfg',required=True);p.add_argument('--device');p.add_argument('--resume');p.add_argument('--init-weights');p.add_argument('--smoke',action='store_true');p.add_argument('--no-amp',action='store_true',help='FP32 diagnostic; only with --smoke');args=p.parse_args();cfg=load_cfg(args.cfg);tc=cfg['train'];
    if args.resume and args.init_weights:p.error('--resume and --init-weights are mutually exclusive')
    if args.no_amp:
        if not args.smoke:p.error('--no-amp is for --smoke; set train.amp in YAML for full training')
        tc['amp']=False
    dev=args.device if args.device is not None else tc['device'];ids=parse_device_ids(dev)
    world=int(os.environ.get('WORLD_SIZE','1'));rank=int(os.environ.get('RANK','0'));local=int(os.environ.get('LOCAL_RANK','0'))
    if world==1 and len(ids)>1 and not args.smoke:
        env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']=','.join(map(str,ids));argv=[sys.executable,'-m','torch.distributed.run','--standalone',f'--nproc_per_node={len(ids)}','-m','aglp_jieou_duars.train','--cfg',args.cfg,'--device',','.join(map(str,ids))]
        if args.resume:argv+=['--resume',args.resume]
        if args.init_weights:argv+=['--init-weights',args.init_weights]
        os.execvpe(sys.executable,argv,env)
    if world>1:
        idx=local if os.environ.get('CUDA_VISIBLE_DEVICES') else ids[local];torch.cuda.set_device(idx);device=torch.device('cuda',idx);dist.init_process_group('nccl',timeout=timedelta(hours=3))
    else:device=select_device(ids[0] if ids else 'cpu')
    try:
        set_seed(tc['seed']+rank,tc.get('deterministic',False));bs=1 if args.smoke else tc['batch']//world;acc=1 if args.smoke else tc['accumulate']
        if not args.smoke and (tc['batch']%world or bs<1):raise ValueError('Global batch must be divisible by world size')
        net=AGLP(cfg,pretrained=not bool(args.resume or args.init_weights),verbose=rank==0).to(device)
        if args.init_weights:
            ck0=torch.load(args.init_weights,map_location='cpu',weights_only=False)
            if ck0['architecture']!='aglp_acri_alga_v2':raise ValueError('Expected original AGLP checkpoint for --init-weights')
            from copy import deepcopy
            original_model=deepcopy(cfg['model']);original_model['acri'].pop('duars')
            if model_signature(ck0['config']['model'])!=model_signature(original_model) or ck0['config']['data']!=cfg['data']:raise ValueError('Original checkpoint model/data differs from DUARS source config')
            missing,unexpected=net.load_state_dict(ck0['model'],strict=False)
            expected={k for k in net.state_dict() if k.startswith('duars.')}
            if set(missing)!=expected or unexpected:raise RuntimeError(f'Warm-start mismatch: missing={missing}, unexpected={unexpected}')
            print('[DUARS INIT] original weights loaded; new scale head only; fresh optimizer/schedule',flush=True)
            del ck0
        opt=build_optimizer(net,tc)
        if rank==0:print(describe_optimizer(opt),flush=True)
        sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda e:tc['lrf']+(1-tc['lrf'])*(1+math.cos(math.pi*min(e,tc['epochs'])/tc['epochs']))/2)
        scaler=torch.amp.GradScaler('cuda',enabled=bool(tc['amp'] and device.type=='cuda'),init_scale=tc.get('amp_init_scale',32.));run=Path(cfg['output']['project'])/cfg['output']['name'];start=0;best=-1.;best_align=-1.
        best_adaptive=-1.
        if args.resume:
            ck=torch.load(args.resume,map_location='cpu',weights_only=False)
            if ck['architecture']!=net.architecture:raise ValueError('V2 requires V2 checkpoint; restore V1 code to resume V1')
            for key in ('model','data','loss','augment','gradient'):
                if (model_signature(ck['config'][key])!=model_signature(cfg[key]) if key=='model' else ck['config'][key]!=cfg[key]):raise ValueError(f'Resume configuration mismatch: {key}')
            check_resume_optimizer(ck['config']['train'],tc)
            net.load_state_dict(ck['model'],strict=True);opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler']);start=ck['epoch']+1;best=ck['best'];best_align=ck.get('best_align',-1.)
            # Native E2ELoss may maintain internal training schedule; restored below after creation.
            criterion_state=ck.get('criterion_state')
            best_adaptive=ck.get('best_adaptive',-1.)
        else:criterion_state=None
        if not args.smoke and not args.resume and (run/'weights'/'last.pt').exists():raise FileExistsError(f'{run} already exists; use --resume or new output.name')
        if rank==0 and not args.smoke:
            run.mkdir(parents=True,exist_ok=True);(run/'config.json').write_text(json.dumps(cfg,indent=2,ensure_ascii=False))
        tr,sampler=make_loader(cfg,'train',bs,0 if args.smoke else tc['workers'],rank,world)
        va=None if args.smoke else make_loader(cfg,'val',tc['val_batch'],tc['val_workers'],rank,world)[0]
        # Initialize native loss after .to(device), before DDP, so no lazy model state change.
        net.detector.criterion=net.detector.init_criterion()
        if args.smoke:
            net.acri.cfg=dict(net.acri.cfg,assist_prob=1.)
            net.duars.cfg=dict(net.duars.cfg,probe_interval=1,probe_start_epoch=1)
        if criterion_state:
            for key,value in criterion_state.items():setattr(net.detector.criterion,key,value)
        model=DDP(net,device_ids=[device.index],broadcast_buffers=False,find_unused_parameters=True) if world>1 else net
        print(f'[AGLP TRAIN] rank={rank}/{world} device={device} batch/rank={bs} accumulate={acc} epochs={tc["epochs"]} start={start}',flush=True)
        best_epoch,best_align_epoch=_best_epoch_from_history(run,best,best_align,start) if rank==0 and args.resume else (None,None)
        smoke_clean=0;smoke_positive=False
        for e in range(start,tc['epochs']):
            epoch_lr=float(opt.param_groups[0]['lr']);epoch_start=time.perf_counter()
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
            net.set_epoch(e);model.train();opt.zero_grad(set_to_none=True);sums={};steps=0;skips=0
            if sampler:sampler.set_epoch(e)
            bar=tqdm(tr,desc=f'AGLP {e+1}/{tc["epochs"]}',disable=rank!=0)
            for bi,batch in enumerate(bar):
                net.duars_step=e*len(tr)+bi
                interval=int(cfg['gradient'].get('monitor_every',0));net.monitor=bool(interval>0 and bi%interval==0 and not args.smoke)
                batch=preprocess_batch(batch,device);window_start=bi//acc*acc;window=min(acc,len(tr)-window_start);boundary=(bi-window_start+1==window) or args.smoke
                sync=model.no_sync() if world>1 and not boundary else nullcontext()
                with sync:
                    with autocast_context(device,tc['amp']):loss,stats=model(batch)
                    valid=torch.isfinite(loss.detach()).to(torch.int32)
                    if world>1:dist.all_reduce(valid,op=dist.ReduceOp.MIN)
                    if not bool(valid):raise FloatingPointError(f'Non-finite forward loss at epoch {e+1} batch {bi}: {stats}')
                    scaler.scale(loss/window).backward()
                if boundary:
                    scaler.unscale_(opt)
                    # Reject non-finite gradients before clipping can overwrite evidence.
                    local_good=True
                    try:
                        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),tc['grad_clip'],error_if_nonfinite=True)
                    except RuntimeError as exc:
                        if 'non-finite' not in str(exc).lower():raise
                        local_good=False
                        _report_bad_grads(net,rank,e,bi,scaler.get_scale())
                    good=torch.tensor(int(local_good),device=device,dtype=torch.int32)
                    if world>1:dist.all_reduce(good,op=dist.ReduceOp.MIN)
                    if bool(good):
                        scaler.step(opt);scaler.update()
                    else:
                        skips+=1
                        if scaler.is_enabled():
                            prev=scaler.get_scale();next_scale=max(prev/2,1.)
                            scaler.update(new_scale=next_scale)
                            print(f'[AMP BACKOFF] rank={rank} epoch={e+1} batch={bi+1} scale={prev:g}->{next_scale:g} local_finite={local_good}; optimizer step skipped',flush=True)
                        else:raise FloatingPointError('Non-finite gradient with AMP disabled; see [NONFINITE GRAD]')
                    opt.zero_grad(set_to_none=True)
                for key,val in stats.items():sums[key]=sums.get(key,0.)+float(val.detach())
                steps+=1
                if rank==0 and bi%15==0:bar.set_postfix(det=f'{float(stats["det"]):.3f}',proposal=f'{float(stats["proposal"]):.3f}',align=f'{float(stats["align"]):.3f}',roi=f'{float(stats["roi_px"]):.0f}',pos=f'{float(stats["positive"]):.2f}')
                if args.smoke:
                    print('[DUARS SMOKE] '+_log_fields(stats,('duars_probe','duars_utility','duars_coverage','duars_probe_delta')),flush=True)
                    # A skipped update is NOT a pass. Permit bounded AMP backoff,
                    # then require three consecutive actual finite optimizer steps.
                    if bool(good):
                        smoke_clean+=1;smoke_positive=smoke_positive or float(stats['positive'])>0.
                        print(f'[SMOKE STEP] finite_updates={smoke_clean}/3 scale={scaler.get_scale():g} positive={float(stats["positive"]):.3f}',flush=True)
                    else:smoke_clean=0;smoke_positive=False
                    if smoke_clean>=3 and smoke_positive:
                        print('[SMOKE PASS] 3 consecutive finite optimizer steps; positive geometry verified', {key:float(v) for key,v in stats.items()},flush=True);return
                    if bi>=11 or bi+1==len(tr):
                        raise FloatingPointError('Smoke failed: no 3 consecutive finite updates with positive geometry; see [NONFINITE GRAD], try --smoke --no-amp')
                    continue
            if skips and skips>=math.ceil(len(tr)/acc):raise RuntimeError('All optimizer steps skipped')
            sched.step()
            crit=net.detector.criterion
            # Preserve the branch's training convention: native criterion without manual schedule update.
            if world>1:
                keys=sorted(sums);v=torch.tensor([sums[key] for key in keys]+[steps],device=device,dtype=torch.float64);dist.all_reduce(v);sums={key:float(v[i]/v[-1].clamp_min(1)) for i,key in enumerate(keys)}
                # Synchronize BN buffers before disjoint validation. Avoid DDP forward on uneven shards.
                for buf in net.buffers():dist.broadcast(buf,src=0)
            else:sums={key:v/max(steps,1) for key,v in sums.items()}
            train_seconds=time.perf_counter()-epoch_start
            gpu_mem=torch.cuda.max_memory_reserved(device)/1024**3 if device.type=='cuda' else 0.
            val_start=time.perf_counter()
            report=evaluate(net,va,device,cfg,rank,world) if (e+1)%tc['val_interval']==0 else None
            val_seconds=time.perf_counter()-val_start
            if rank==0:
                _pretty_epoch(e,cfg,sums,report,epoch_lr,train_seconds,gpu_mem,val_seconds,skips)
                improve=report is not None and report['AP5095']>best;align=report['align_iou_top1_all'] if report else None;aimprove=align is not None and align>best_align
                if improve:best=report['AP5095'];best_epoch=e+1
                if aimprove:best_align=align;best_align_epoch=e+1
                print(f'[BEST] AP50:95={_log_num(best if best>=0 else None,6)} at epoch={best_epoch if best_epoch is not None else "N/A"} | AlignIoU_top1_all={_log_num(best_align if best_align>=0 else None,6)} at epoch={best_align_epoch if best_align_epoch is not None else "N/A"}',flush=True)
                # The only native loss state we persist is simple schedule values, not criterion tensors/models.
                cs={key:v for key,v in vars(crit).items() if isinstance(v,(int,float,bool)) and key in ('updates','one2many','one2one','o2m','o2o','total_epochs','epochs')}
                u=cfg['model']['acri']['duars']
                adaptive_improve=report is not None and e+1>=u['warmup_epochs']+u['ramp_epochs'] and report['AP5095']>best_adaptive
                if adaptive_improve:best_adaptive=report['AP5095']
                ck=dict(best_adaptive=best_adaptive,architecture=net.architecture,model=net.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),criterion_state=cs,epoch=e,best=best,best_align=best_align,config=cfg)
                atomic_save(ck,run/'weights'/'last.pt')
                if improve:atomic_save(ck,run/'weights'/'best.pt')
                if adaptive_improve:atomic_save(ck,run/'weights'/'best_adaptive.pt')
                if adaptive_improve:print(f'[DUARS BEST ACTIVE] AP50:95={best_adaptive:.6f} epoch={e+1}',flush=True)
                if aimprove:atomic_save(ck,run/'weights'/'best_align.pt')
                with (run/'history.jsonl').open('a') as f:f.write(json.dumps(dict(epoch=e+1,train=sums,val=report,best=best,best_align=best_align),allow_nan=False)+'\n')
            if world>1:dist.barrier()
    finally:
        if dist.is_initialized():dist.destroy_process_group()


def val_main():
    p=argparse.ArgumentParser();p.add_argument('--cfg',required=True);p.add_argument('--weights',required=True);p.add_argument('--split',choices=['val','test'],default='test');p.add_argument('--device',default='0');p.add_argument('--batch',type=int,default=4);p.add_argument('--workers',type=int,default=4);p.add_argument('--warmup',type=int,default=3);p.add_argument('--plots',action='store_true');p.add_argument('--roi-transfer',action='store_true',help='Allow only ROI count/crop settings to differ from checkpoint for validation ablation');p.add_argument('--original-roi', action='store_true', help='Use original ROI sizes with identical checkpoint');args=p.parse_args()
    cfg=load_cfg(args.cfg);ck=torch.load(args.weights,map_location='cpu',weights_only=False)
    if ck['architecture']!=AGLP.architecture:raise ValueError('Not AGLP checkpoint')
    for key in ('model','data'):
        if key=='model' and args.roi_transfer:
            from copy import deepcopy
            old,new=deepcopy(ck['config'][key]),deepcopy(cfg[key])
            # Allow only K and RGB crop geometry changes; all remaining model settings must match.
            for field in ('topk','min_crop','max_crop','margin_px','range_softness'):
                old['acri'].pop(field,None);new['acri'].pop(field,None)
            for field in ('context','uncertainty_margin','overlap_lambda'):
                old['acri'].get('compact_top2',{}).pop(field,None);new['acri'].get('compact_top2',{}).pop(field,None)
            if model_signature(old)!=model_signature(new):raise ValueError('ROI transfer: non-ROI model settings differ')
        elif key == 'data':
            old_data = dict(ck['config'][key])
            new_data = dict(cfg[key])
            old_size = old_data.pop('rgb_imgsz', None)
            new_size = new_data.pop('rgb_imgsz', None)
            if old_data != new_data:
                diff = {k: (old_data.get(k), new_data.get(k))
                        for k in old_data.keys() | new_data.keys()
                        if old_data.get(k) != new_data.get(k)}
                raise ValueError(f'Checkpoint/config mismatch: data: {diff}')
            if old_size != new_size:
                print(f'[RESOLUTION TRANSFER] RGB High: {old_size} -> {new_size}')
        elif (model_signature(ck['config'][key])!=model_signature(cfg[key]) if key=='model' else ck['config'][key]!=cfg[key]):raise ValueError(f'Checkpoint/config mismatch: {key}')
    device=select_device(args.device);net=AGLP(cfg,pretrained=False).to(device);net.load_state_dict(ck['model'],strict=True);net.eval();net.set_epoch(ck['epoch']);net.duars.force_original = args.original_roi;print('[AGLP STRICT LOADED]',args.weights,'epoch',ck['epoch']+1,flush=True)
    loader,_=make_loader(cfg,args.split,args.batch,args.workers);out=Path(args.weights).resolve().parent.parent/'evaluation'/args.split/('jieou_'+Path(args.weights).stem+('_roi_transfer_'+Path(args.cfg).stem if args.roi_transfer else ''));out = out.with_name(out.name + '_original_roi') if args.original_roi else out;out.mkdir(parents=True,exist_ok=True)
    report=evaluate(net,loader,device,cfg,plots=out/'previews' if args.plots else None,benchmark=True,warmup=args.warmup);report['original_roi_control'] = args.original_roi
    for key in ('P','R','AP50','AP75','AP5095'):print(f'{key} (%): {100*report[key]:.4f}')
    print(json.dumps({key:v for key,v in report.items() if key not in ('counts','P','R','AP50','AP75','AP5095')},indent=2));report.update(checkpoint=str(Path(args.weights).resolve()),split=args.split,batch=args.batch,roi_transfer=args.roi_transfer,roi_topk=cfg['model']['acri']['topk'],checkpoint_roi_topk=ck['config']['model']['acri']['topk'],FLOPs_definition='2*MACs for Conv2d and Linear module hooks only; excludes functional grouped correlation, P2 local correlation, attention matmul, grid_sample and NMS',FPS_definition='Synchronized predict with adaptive ROI, all-scale matching and NMS, excludes preprocessing/data load')
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));print('[SAVED]',out)
