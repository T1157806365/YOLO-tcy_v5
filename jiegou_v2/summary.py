"""Collect already-completed best.pt test/val JSON reports; no fabricated scores."""
import argparse,csv,json
from pathlib import Path
import yaml


def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['test','val'],default='test');p.add_argument('--out',default=None);args=p.parse_args()
    keys=['P','R','AP50','AP75','AP5095','params_M','FLOPs_G_conv_linear','FPS','mean_roi_count','rgb_topk_coverage','tir_square_coverage','joint_coverage','native_iou_top1_all','align_iou_top1_all','align_iou_conditional','tir_weight_p3_mean','tir_weight_p4_mean','tir_weight_p5_mean']
    rows=[]
    for file in sorted(Path('configs/experiments/jiegou_v2').glob('*.yaml')):
        cfg=yaml.safe_load(file.read_text());run=Path(cfg['output']['project'])/cfg['output']['name'];path=run/'evaluation'/args.split/'jiegou_v2_best'/'summary.json';r=json.loads(path.read_text()) if path.exists() else {}
        ab=cfg['model']['ablation'];row=dict(experiment=file.stem,ACRI=ab['use_acri'],ALGA=ab['use_alga'],RF=cfg['model']['fusion']=='reliability',status='complete' if r else 'missing')
        row.update({k:r.get(k) for k in keys});rows.append(row)
    path=Path(args.out or f'runs/jiegou_v2/ablation_{args.split}.csv');path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('AP metrics and coverage are fractions (multiply by 100 for percentages).')
    for r in rows:print(r['experiment'],r['status'],'AP5095=',r['AP5095'],'Params(M)=',r['params_M'],'FLOPs(G)=',r['FLOPs_G_conv_linear'])
    print('[SAVED]',path)

if __name__=='__main__':main()
