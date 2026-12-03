#!/usr/bin/env python3
"""MM-UAV MOT -> paired RGB/TIR YOLO + unlabelled EVENT, without resizing."""
import argparse
import csv
import filecmp
import json
import math
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image
from tqdm import tqdm

MODS = {'RGB': 'rgb_frame', 'TIR': 'ir_frame', 'EVENT': 'event_frame'}
EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}

def frame_index(folder):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    out = {}
    for p in folder.iterdir():
        if not p.is_file() or p.suffix.lower() not in EXT:
            continue
        if not p.stem.isdecimal():
            raise ValueError(f'Non-numeric frame name: {p}; explicit frame mapping required')
        i = int(p.stem)
        if i in out:
            raise ValueError(f'Duplicate frame ID {i}: {p} and {out[i]}')
        out[i] = p
    return out

def read_gt(folder):
    path = folder / 'gt.txt'
    if not path.is_file():
        path = folder / 'tg.txt'
    if not path.is_file():
        raise FileNotFoundError(f'No gt.txt/tg.txt in {folder}')
    rows = defaultdict(list)
    stats = Counter()
    with path.open(encoding='utf-8-sig') as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                a = [float(x.strip()) for x in line.strip().split(',')]
                if len(a) < 9 or not all(math.isfinite(x) for x in a):
                    raise ValueError('expected >=9 finite MOT columns')
                fid, tid = int(a[0]), int(a[1])
                if fid != a[0] or fid < 1 or tid != a[1]:
                    raise ValueError('invalid frame/track ID')
                x,y,w,h = a[2:6]
                stats[f'raw_class_{a[7]:g}'] += 1
                if a[6] != 1:
                    stats['ignored_flag'] += 1
                    continue
                if a[7] not in (0,1):
                    raise ValueError(f'unexpected category {a[7]} (expected UAV 0 or 1)')
                if w <= 0 or h <= 0:
                    stats['invalid_box'] += 1
                    continue
                rows[fid].append((tid,x,y,w,h))
            except ValueError as exc:
                raise ValueError(f'{path}:{n}: {exc}') from exc
    return path, rows, stats

def labels(path, boxes, stats):
    with Image.open(path) as im:
        W,H = im.size
    result = []
    for tid,x,y,w,h in boxes:
        # MOT coordinates used as supplied (no 1-pixel shift), as in official COCO converter.
        x1,y1,x2,y2 = max(0,x),max(0,y),min(W,x+w),min(H,y+h)
        if x2 <= x1 or y2 <= y1:
            stats['outside_box'] += 1
            continue
        if (x1,y1,x2,y2) != (x,y,x+w,y+h):
            stats['clipped_box'] += 1
        result.append(f'0 {(x1+x2)/(2*W):.8f} {(y1+y2)/(2*H):.8f} {(x2-x1)/W:.8f} {(y2-y1)/H:.8f}')
    return '\n'.join(result) + ('\n' if result else ''), len(result)

def put(src, dst, mode, dry):
    if dry:
        return
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_file() and (src.samefile(dst) or filecmp.cmp(src,dst,shallow=False)):
            return
        raise FileExistsError(f'Conflicting output: {dst}')
    if mode == 'hardlink':
        try:
            os.link(src,dst)
            return
        except OSError as exc:
            # Never silently replace a concurrent writer.
            if dst.exists():
                raise
            if exc.errno not in (18, 1, 13, 95, 31):
                raise
    elif mode == 'symlink':
        dst.symlink_to(src.resolve())
        return
    tmp = dst.with_name(dst.name + '.partial')
    shutil.copy2(src,tmp)
    os.replace(tmp,dst)

def write_text(path, value, dry=False):
    if dry: return
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.read_text(encoding='utf-8') == value:
        return
    if path.exists():
        raise FileExistsError(f'Conflicting output: {path}')
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(value,encoding='utf-8')
    os.replace(tmp,path)

def sequences(root, name):
    p = root/name
    return sorted(x for x in p.iterdir() if x.is_dir() and not x.name.startswith('.')) if p.is_dir() else []

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--src', default='/mnt/sda/taochangyong/Projects/datasets/MMMUAV-base')
    ap.add_argument('--dst', default='/mnt/sda/taochangyong/Projects/datasets/MMMUAV')
    ap.add_argument('--val-ratio',type=float,default=.1)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--mode',choices=['hardlink','copy','symlink'],default='hardlink')
    ap.add_argument('--keep-other-frames',action='store_true',help='Archive all remaining images outside training images directories')
    ap.add_argument('--dry-run',action='store_true')
    args = ap.parse_args()
    src,dst=Path(args.src).resolve(),Path(args.dst).resolve()
    if src==dst or src in dst.parents or dst in src.parents:
        raise SystemExit('Source/destination must be separate, non-nested directories')
    train,val,test = (sequences(src,s) for s in ('train','val','test'))
    if not train or not test:
        raise SystemExit(f'Expected train/ and test/ sequences under {src}')
    if not val:
        if len(train)<2 or not 0<args.val_ratio<1:
            raise SystemExit('Need >=2 train sequences and 0<val-ratio<1 to create independent val')
        n=max(1,min(len(train)-1,round(len(train)*args.val_ratio)))
        held=set(random.Random(args.seed).sample(train,n))
        val=[p for p in train if p in held]
        train=[p for p in train if p not in held]
    splits={'train':train,'val':val,'test':test}
    plan={'source':str(src),'splits':{s:[str(p.relative_to(src)) for p in seqs] for s,seqs in splits.items()},'keep_other_frames':args.keep_other_frames}
    print('Sequence counts:', {s:len(v) for s,v in splits.items()},flush=True)
    write_text(dst/'split_sequences.json',json.dumps(plan,indent=2)+'\n',args.dry_run)
    totals=defaultdict(Counter)
    reports=[]
    manifest_path=dst/'pairs.tsv'
    manifest_tmp=dst/'pairs.tsv.partial'
    mf=None if args.dry_run else manifest_tmp.open('w',encoding='utf-8',newline='')
    writer=csv.writer(mf,delimiter='\t') if mf else None
    if writer: writer.writerow(['split','source_sequence','frame_id','RGB','TIR','EVENT','rgb_boxes','tir_boxes'])
    try:
        for split,seqs in splits.items():
            bar=tqdm(seqs,desc=f'{split} sequences',unit='seq',dynamic_ncols=True)
            for seq in bar:
                info=Counter(sequences=1)
                idx={m:frame_index(seq/d) for m,d in MODS.items()}
                gt={}
                for m,d in [('RGB','gt_rgb'),('TIR','gt_ir')]:
                    p,gt[m],st=read_gt(seq/d)
                    info.update({f'{m}_{k}':v for k,v in st.items()})
                    info[f'{m}_gt_frames']=len(gt[m])
                    info[f'{m}_gt_missing_image']=len(set(gt[m])-set(idx[m]))
                    put(p,dst/'source_annotations'/seq.parent.name/seq.name/d/p.name,args.mode,args.dry_run)
                for m in MODS: info[f'{m}_source_images']=len(idx[m])
                for ini in seq.glob('seqinfo*.ini'):
                    put(ini,dst/'source_annotations'/seq.parent.name/seq.name/ini.name,args.mode,args.dry_run)
                common=set(gt['RGB']) & set(gt['TIR'])
                info['rgb_only_gt_frames']=len(set(gt['RGB'])-set(gt['TIR']))
                info['tir_only_gt_frames']=len(set(gt['TIR'])-set(gt['RGB']))
                both=common & set(idx['RGB']) & set(idx['TIR'])
                info['annotated_missing_rgb_or_tir']=len(common-both)
                ids=sorted(both & set(idx['EVENT']))
                info['annotated_missing_event']=len(both-set(idx['EVENT']))
                if common and not both:
                    raise ValueError(f'{seq}: no GT frame IDs match RGB/TIR image names; refusing guessed reindexing')
                # Preserve exact original frame IDs and original source split, avoid collisions.
                used=set()
                for fid in tqdm(ids,desc=f'{split}/{seq.name}',unit='frame',leave=False,dynamic_ncols=True):
                    txt={}; counts={}
                    for m in ('RGB','TIR'):
                        txt[m],counts[m]=labels(idx[m][fid],gt[m][fid],info)
                    if not counts['RGB'] or not counts['TIR']:
                        info['skipped_no_valid_box_after_clip']+=1
                        continue
                    stem=f'{seq.parent.name}_{seq.name}_{fid:08d}'
                    paths={m:Path(m)/'images'/split/(stem+idx[m][fid].suffix.lower()) for m in MODS}
                    for m,path in paths.items():
                        put(idx[m][fid],dst/path,args.mode,args.dry_run)
                    for m in ('RGB','TIR'):
                        write_text(dst/m/'labels'/split/(stem+'.txt'),txt[m],args.dry_run)
                        info[f'{m}_boxes']+=counts[m]
                        info[f'{m}_multi_object_frames']+=int(counts[m]>1)
                    used.add(fid)
                    if writer: writer.writerow([split,str(seq.relative_to(src)),fid,*[str(paths[m]) for m in MODS],counts['RGB'],counts['TIR']])
                info['triplets']=len(used)
                for m in MODS:
                    remaining=set(idx[m])-used
                    info[f'{m}_other_frames']=len(remaining)
                    if args.keep_other_frames:
                        for fid in tqdm(sorted(remaining),desc=f'Archive {m}/{seq.name}',unit='frame',leave=False,dynamic_ncols=True):
                            p=idx[m][fid]
                            stem=f'{seq.parent.name}_{seq.name}_{fid:08d}'
                            put(p,dst/'other_frames'/m/'images'/split/(stem+p.suffix.lower()),args.mode,args.dry_run)
                totals[split].update(info)
                reports.append({'split':split,'sequence':str(seq.relative_to(src)),**info})
                bar.set_postfix(triplets=totals[split]['triplets'])
        report={'splits':{s:dict(totals[s]) for s in splits},'sequence_details':reports,'mode':args.mode,'dry_run':args.dry_run}
        print(json.dumps(report['splits'],indent=2),flush=True)
        if any(not totals[s]['triplets'] for s in splits):
            raise RuntimeError('One or more splits have no usable triplets; inspect counts above')
        if not args.dry_run:
            mf.close(); mf=None
            os.replace(manifest_tmp,manifest_path)
            for m in MODS:
                for s in splits:
                    (dst/m/'images'/s).mkdir(parents=True,exist_ok=True)
                    if m!='EVENT': (dst/m/'labels'/s).mkdir(parents=True,exist_ok=True)
            for m in ('RGB','TIR'):
                yaml=f'path: {json.dumps(str(dst/m))}\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames: [uav]\n'
                write_text(dst/f'MMMUAV-{m}.yaml',yaml)
            (dst/'conversion_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print('[DRY RUN COMPLETE]' if args.dry_run else f'[DONE] {dst}',flush=True)
    finally:
        if mf: mf.close()

if __name__=='__main__':
    main()
