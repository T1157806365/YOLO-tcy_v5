#!/usr/bin/env python3
"""Same-checkpoint AGLP V2 fusion intervention, no repo/checkpoint edits.
Full / RGB-only fusion (TIR contribution off) / TIR-only fusion (RGB off).
Both sensor images still guide ACRI, ALGA and reliability gates in all modes.
"""
import argparse
import copy
import csv
import inspect
import json
from pathlib import Path
import textwrap
import time
import types

import torch

CFG = 'configs/experiments/aglp_jieou/uavcb_aglp_jieou_100e.yaml'
WEIGHTS = 'runs/aglp_jieou/yolo26m_UAVCB_AGLP_Jieou_Full_100e_seed0/weights/best.pt'
MODES = ('full', 'rgb_only_fusion', 'tir_only_fusion')
KEYS = ('P', 'R', 'AP50', 'AP75', 'AP5095')
def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cfg', default=CFG)
    p.add_argument('--weights', default=WEIGHTS)
    p.add_argument('--split', choices=['val', 'test'], default='test')
    p.add_argument('--device', default='2')
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--output', type=Path, default=None)
    args = p.parse_args()
    if args.batch < 1 or args.workers < 0 or args.warmup < 0:
        p.error('Invalid batch/workers/warmup')
    from .settings import model_signature
    from .runner import AGLP, load_cfg, make_loader, select_device, evaluate
    cfg = load_cfg(args.cfg)
    ck = torch.load(args.weights, map_location='cpu', weights_only=False)
    if ck.get('architecture') != AGLP.architecture:
        raise ValueError('Not AGLP V2 checkpoint')
    for key in ('model', 'data'):
        if (model_signature(ck['config'][key])!=model_signature(cfg[key]) if key=='model' else ck['config'][key]!=cfg[key]):
            raise ValueError(f'Checkpoint/config mismatch: {key}')
    if ck['config']['eval'] != cfg['eval']:
        raise ValueError('Checkpoint/config mismatch: eval; use original inference settings')
    if cfg['model']['alga'].get('estimator') != 'dmls_gtga_no_cdgr':
        raise ValueError('Expected DMLS-GTGA-NoCDGR checkpoint/config')
    device = select_device(args.device)
    net = AGLP(cfg, pretrained=False).to(device)
    net.load_state_dict(ck['model'], strict=True)
    net.set_epoch(ck['epoch']); net.eval()
    epoch = int(ck['epoch']) + 1
    del ck
    if list(net.detector.fusion_indices) != [4, 6, 10]:
        raise ValueError('Expected P3/P4/P5 fusion indices 4,6,10')
    original_encode = net.encode
    original_predict = net.predict
    # No annotations may enter the prediction path; native evaluator still
    # receives the original labelled batch for metrics/diagnostics.
    def blind_predict(this, batch):
        blind = {k:v for k,v in batch.items() if not any(s in k for s in ('bboxes','batch_idx','cls'))}
        preds, x = original_predict(blind)
        if bool(x['p']['assisted'].any()):
            raise RuntimeError('Unexpected GT assistance during inference')
        return preds, x
    net.predict = types.MethodType(blind_predict, net)
    loader, _ = make_loader(cfg, args.split, args.batch, args.workers)
    out = args.output or Path(args.weights).resolve().parent.parent/'evaluation'/args.split/'modality_fusion'/time.strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=False)
    dump(out/'settings.json', dict(checkpoint=str(Path(args.weights).resolve()), epoch=epoch, split=args.split, batch=args.batch, device=str(device), cfg=cfg, note=__doc__))
    print('[STRICT LOADED]', args.weights, 'epoch', epoch, 'split', args.split, flush=True)
    rows = []
    try:
        for mode in MODES:
            net._fusion_test_mode = mode
            # Full baseline uses unchanged native encode; other modes only patch fusion.
            print('\n==========', mode, '==========', flush=True)
            result = evaluate(net, loader, device, cfg, benchmark=True, warmup=args.warmup)
            if result['images'] != len(loader.dataset):
                raise RuntimeError(f'Incomplete evaluation: {result["images"]}/{len(loader.dataset)}')
            row = dict(mode=mode, images=result['images'], **{k:100*float(result[k]) for k in KEYS})
            if rows:
                row['delta_AP5095_pp'] = row['AP5095'] - rows[0]['AP5095']
            else:
                row['delta_AP5095_pp'] = 0.0
            row.update({k:result.get(k) for k in ('rgb_topk_coverage','joint_coverage','align_iou_conditional','tir_weight_p3_mean','tir_weight_p4_mean','tir_weight_p5_mean')})
            rows.append(row)
            dump(out/(mode+'.json'), result)
            dump(out/'comparison.json', rows)
            print(' '.join(f'{k}={row[k]:.4f}%' for k in KEYS), flush=True)
            if device.type == 'cuda': torch.cuda.empty_cache()
    finally:
        net.encode = original_encode
        net.predict = original_predict
        if hasattr(net, '_fusion_test_mode'): del net._fusion_test_mode
    with (out/'comparison.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('\n========== FUSION COMPARISON (%) ==========')
    print(f'{"mode":22s} {"images":>6s} {"P":>10s} {"R":>10s} {"AP50":>10s} {"AP75":>10s} {"AP5095":>10s} {"delta_pp":>10s}')
    for r in rows:
        print(f'{r["mode"]:22s} {r["images"]:6d} '+ ' '.join(f'{r[k]:10.4f}' for k in (*KEYS,'delta_AP5095_pp')))
    print('[FUSION GAIN vs RGB only]', rows[0]['AP5095']-rows[1]['AP5095'], 'pp')
    print('[FUSION GAIN vs TIR only]', rows[0]['AP5095']-rows[2]['AP5095'], 'pp')
    print('[SAVED]', out)


if __name__ == '__main__':
    main()
