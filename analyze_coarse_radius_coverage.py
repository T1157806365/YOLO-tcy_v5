#!/usr/bin/env python3
"""
conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v5
python -u analyze_coarse_radius_coverage.py \
  --split all \
  --radii 4 8 12 16 20 24 28 32 36 40 48 56 64 79 \
  --workers 8 \
  --output runs/LRDD_coarse_radius_coverage
"""
import argparse
import csv
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import yaml


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cfg', help='LRDD experiment YAML (data.rgb / data.tir)')
    p.add_argument('--rgb', help='RGB dataset YAML, overrides cfg')
    p.add_argument('--tir', help='TIR dataset YAML, overrides cfg')
    p.add_argument('--split', nargs='+', choices=['train','val','test','all'], default=['all'])
    p.add_argument('--radii', nargs='+', type=int, default=[4,8,12,16,20,23,24,28,32,36,40,48,56,64,79])
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--output', default='runs/lrdd_coarse_radius_coverage')
    return p.parse_args()


def discover_config():
    groups = {}
    for f in sorted(Path('configs/experiments').rglob('*.yaml')):
        try:
            cfg = yaml.safe_load(f.read_text()) or {}
            d = cfg.get('data', {})
            r, t = str(d['rgb']), str(d['tir'])
            if 'lrdd' not in (str(f)+' '+r+' '+t).lower():
                continue
            key = (r,t,int(d.get('rgb_semantic_imgsz',640)),int(d.get('tir_imgsz',640)),str(d.get('pair_mode','relative')))
            if key[2:4] != (640,640):
                continue
            groups.setdefault(key, []).append(f)
        except (KeyError, TypeError, ValueError, OSError, yaml.YAMLError, AttributeError):
            continue
    if len(groups) != 1:
        print('LRDD data configuration candidates:')
        for k, fs in groups.items():
            print(' ', fs[0], '\n   ', k, f'({len(fs)} configs)')
        raise SystemExit('Specify --cfg <one LRDD experiment YAML> or --rgb <RGB YAML> --tir <TIR YAML>.')
    return str(next(iter(groups.values()))[0])


def data_options(a):
    if bool(a.rgb) != bool(a.tir):
        raise SystemExit('--rgb and --tir must be supplied together')
    if not a.cfg and not a.rgb:
        a.cfg = discover_config()
    cfg = yaml.safe_load(Path(a.cfg).read_text()) if a.cfg else {}
    d = cfg.get('data', {})
    r,t = a.rgb or d['rgb'], a.tir or d['tir']
    sem,tir = int(d.get('rgb_semantic_imgsz',640)),int(d.get('tir_imgsz',640))
    if sem != 640 or tir != 640:
        raise ValueError(f'This P3=80 audit expects 640/640, got {sem}/{tir}')
    radius = int(cfg.get('model',{}).get('rlsfa_gtga_centered',{}).get('coarse_radius',20))
    return r,t,sem,tir,str(d.get('pair_mode','relative')),radius


def sample_row(ds, i, split, h=80, w=80):
    x = ds[i]
    r = np.asarray(x['rgb_semantic_bboxes'], dtype=np.float64).reshape(-1,4)
    t = np.asarray(x['tir_bboxes'], dtype=np.float64).reshape(-1,4)
    row = dict(split=split, index=i, pair_key=str(x['pair_key']), rgb_path=str(x['rgb_path']), tir_path=str(x['tir_path']), rgb_count=len(r), tir_count=len(t), status='', dx_p3='', dy_p3='', required_radius='', min_integer_radius='')
    if len(r) != 1 or len(t) != 1:
        row['status'] = 'missing_target' if len(r)==0 or len(t)==0 else 'ambiguous_multiple'
        return row
    if not (np.isfinite(r).all() and np.isfinite(t).all() and (r[0,2:]>0).all() and (t[0,2:]>0).all()):
        row['status']='invalid_box';return row
    dx,dy=(t[0,:2]-r[0,:2])*np.array([w-1,h-1])
    rr=max(abs(dx),abs(dy))
    row.update(status='valid_1to1', dx_p3=float(dx), dy_p3=float(dy), required_radius=float(rr), min_integer_radius=int(np.ceil(rr)))
    return row


def summary(rows, split, radii):
    n=len(rows)
    a=np.array([r['required_radius'] for r in rows if r['status']=='valid_1to1'],dtype=float)
    valid=len(a)
    print(f'\n[{split.upper()}] total={n} valid_1to1={valid} skipped={n-valid}')
    print('Skipped:', {s:sum(r['status']==s for r in rows) for s in ('missing_target','ambiguous_multiple','invalid_box')})
    if not valid:
        print('No unambiguous one-to-one pairs: coverage undefined.');return [], {'split':split,'total':n,'valid':0}
    print(f'Radius distribution (P3): min={a.min():.4f} mean={a.mean():.4f} max={a.max():.4f}')
    thresholds={}
    for pct in (50,90,95,97,99,99.5,100):
        # Empirical order statistic: smallest integer radius achieving requested coverage.
        k=max(0,int(np.ceil(pct/100*valid))-1)
        v=float(np.sort(a)[k]); thresholds[str(pct)]={'required_p3':v,'integer_radius':int(np.ceil(v))}
        print(f'  {pct:g}% coverage: radius >= {int(np.ceil(v))} (raw {v:.4f})')
    print(f'{"Radius":>7} {"Candidates":>12} {"Covered":>9} {"Outside":>9} {"Coverage(%)":>13}')
    out=[]
    for r in radii:
        count=int(np.count_nonzero(a<=r))
        v=dict(split=split,radius=r,candidates=(2*r+1)**2,total_pairs=n,valid_pairs=valid,covered=count,outside=valid-count,coverage_percent=100*count/valid)
        out.append(v);print(f'{r:7d} {v["candidates"]:12d} {count:9d} {valid-count:9d} {v["coverage_percent"]:13.4f}')
    return out,dict(split=split,total=n,valid=valid,skipped=n-valid,thresholds=thresholds,min=float(a.min()),max=float(a.max()),mean=float(a.mean()))


def write_csv(path, rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    a=parse_args();rgb,tir,sem,ts,pair,radius=data_options(a)
    import cv2
    from datasets.rsdt_dataset import build_rsdt_dataset
    from tqdm import tqdm
    cv2.setNumThreads(1)
    if a.workers<1 or any(r<0 for r in a.radii):raise ValueError('workers >=1; radii >=0 required')
    radii=sorted(set(a.radii+[radius]))
    splits=['train','val','test'] if 'all' in a.split else list(dict.fromkeys(a.split))
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    print('CFG:',a.cfg,'\nRGB:',rgb,'\nTIR:',tir,'\nPair mode:',pair,'\nP3: 80x80; current coarse_radius:',radius,flush=True)
    rows=[];coverage=[];stats=[]
    for split in splits:
        # RGB high set to semantic size solely to avoid unnecessary 1920 image
        # allocation. The independent semantic letterbox and labels are unchanged.
        ds=build_rsdt_dataset(rgb_yaml=rgb,tir_yaml=tir,split=split,rgb_high_imgsz=sem,rgb_semantic_imgsz=sem,tir_imgsz=ts,pair_mode=pair,augment=False,tir_channels=3,strict_pair=True)
        local=[]
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            # Bound submitted tasks and avoid retaining image tensors.
            for i in tqdm(range(0,len(ds),256),desc=split,unit='chunk'):
                local.extend(pool.map(lambda j:sample_row(ds,j,split),range(i,min(i+256,len(ds)))))
        c,s=summary(local,split,radii);rows.extend(local);coverage.extend(c);stats.append(s)
        write_csv(out/f'{split}_per_pair.csv',local)
    if len(splits)>1:
        c,s=summary(rows,'all',radii);coverage.extend(c);stats.append(s)
    write_csv(out/'radius_coverage.csv',coverage)
    write_csv(out/'outside_current_radius.csv',[r for r in rows if r['status']=='valid_1to1' and r['required_radius']>radius])
    (out/'summary.json').write_text(json.dumps({'cfg':a.cfg,'rgb':str(rgb),'tir':str(tir),'radius':radius,'statistics':stats,'coverage':coverage},indent=2),encoding='utf-8')
    print('\n[SAVED]',out.resolve())

if __name__=='__main__':main()
