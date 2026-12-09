"""Same-weight repair sweep. Validation selects configs; test never selects configs."""
from pathlib import Path
import argparse, copy, csv, json
import torch, yaml
from .runner import load_cfg, make_loader, evaluate, select_device
from .model import AGLP
from .recovery_weights import load_repair_weights

CASES={'L125':('local',1.25),'L110':('local',1.10),'L100':('local',1.00),'G125':('global_fixed',1.25),'G110':('global_fixed',1.10),'G100':('global_fixed',1.00)}

def build_case(cfg,scope,ratio):
    c=copy.deepcopy(cfg);c['model']['alga']['match_scope']=scope;c['model']['tir_reuse']['prior_expand']=ratio
    return c

def main():
    p=argparse.ArgumentParser();p.add_argument('--cfg',default='configs/experiments/jiegou_v2/06_Full.yaml');p.add_argument('--weights',required=True);p.add_argument('--split',choices=['val','test'],default='val');p.add_argument('--device',default='3');p.add_argument('--batch',type=int,default=4);p.add_argument('--workers',type=int,default=4);p.add_argument('--warmup',type=int,default=3);p.add_argument('--cases',nargs='+',choices=list(CASES),default=['L125','L100','G125','G100']);p.add_argument('--save-dir');p.add_argument('--plots',action='store_true');p.add_argument('--finetune-epochs',type=int,default=30);p.add_argument('--finetune-lr',type=float,default=.0005);args=p.parse_args()
    if args.split=='test' and len(args.cases)!=1:p.error('For test, specify exactly one preselected case; use val to compare cases')
    if args.finetune_epochs<1 or args.finetune_lr<=0:p.error('Invalid fine-tune settings')
    base=load_cfg(args.cfg);device=select_device(args.device);weights=Path(args.weights).resolve();out=Path(args.save_dir) if args.save_dir else weights.parent.parent/'repair_sweep'/args.split
    out.mkdir(parents=True,exist_ok=True);loader,_=make_loader(base,args.split,args.batch,args.workers);rows=[];configs={}
    for case in dict.fromkeys(args.cases):
        scope,ratio=CASES[case];c=build_case(base,scope,ratio);net=AGLP(c,pretrained=False).to(device);ck=load_repair_weights(net,weights,c);net.set_epoch(int(ck['epoch']));net.eval()
        print(f'\n[REPAIR] {case}: {scope}, expand={ratio}, checkpoint epoch={net.epoch+1}',flush=True)
        folder=out/case;folder.mkdir(exist_ok=True)
        report=evaluate(net,loader,device,c,plots=folder/'previews' if args.plots else None,benchmark=True,warmup=args.warmup)
        report.update(case=case,match_scope=scope,prior_expand=ratio,checkpoint=str(weights),split=args.split,batch=args.batch,geometry_metrics='jiegou_v2 fixed-crop diagnostic convention; compare only like metrics')
        (folder/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));configs[case]=c
        row={k:report.get(k) for k in ('P','R','AP50','AP75','AP5095','mean_tir_roi_w','tir_square_valid_ratio','tir_square_coverage','joint_coverage','align_iou_top1_all','params_M','FLOPs_G_conv_linear','FPS')};row={'case':case,'scope':scope,'prior_expand':ratio,**row};rows.append(row)
        print('[RESULT]',json.dumps(row,allow_nan=False),flush=True);del net,ck
        if torch.cuda.is_available():torch.cuda.empty_cache()
    with (out/'comparison.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    if args.split=='val':
        best=max(rows,key=lambda x:(x['AP5095'],x['AP75']));case=best['case'];c=configs[case];c.pop('traincc',None);c['train'].update(epochs=args.finetune_epochs,lr0=args.finetune_lr,align_warmup=1,repair_full_rf=True);c['model']['acri']['assist_prob']=0.;c['model']['tir_reuse']['paired_gt_assist']=False
        c['output']['name']=base['output']['name']+f'_repair_{case}_{args.finetune_epochs}e_{weights.parent.parent.name}'
        # Avoid overly long paths but retain distinct source experiment names.
        c['output']['name']=c['output']['name'][:200]
        dest=out/'best_repair.yaml';dest.write_text(yaml.safe_dump(c,sort_keys=False,allow_unicode=True));print('[BEST VAL]',case,'AP5095=',best['AP5095'],'\n[CONFIG]',dest,'\n[INIT WEIGHTS]',weights,flush=True)
    print('[SAVED]',out/'comparison.csv',flush=True)
if __name__=='__main__':main()
