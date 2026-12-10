#!/usr/bin/env python3
"""Read-only stage visualization for jiegou_v2. Run from YOLO-tcy_v5 root.
English labels in PNGs to avoid missing CJK fonts. JSON contains exact coordinates.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import random
import re
import sys
import cv2
import numpy as np
import torch
import torch.nn.functional as F

COLORS=[(255,185,40),(30,155,255),(210,90,220)]  # BGR, ROI ids
GT=(50,240,70); PRED=(0,230,255); WHITE=(245,245,245)

def arr(x):
    return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

def image(x):
    a=arr(x).transpose(1,2,0)
    if a.shape[2]==1:a=np.repeat(a,3,2)
    if a.max()<=1.5:a=a*255
    return np.ascontiguousarray(np.clip(a[:,:,:3],0,255).astype(np.uint8)[:,:,::-1])

def edge(box):
    a=arr(box);return np.concatenate([a[...,:2]-a[...,2:]/2,a[...,:2]+a[...,2:]/2],-1)

def rect(o,z):
    return np.r_[arr(o),arr(o)+arr(z)]

def draw_box(im,bb,color,label='',th=2,norm=True):
    h,w=im.shape[:2];v=np.array(bb,dtype=float)
    if norm:v*=np.array([w,h,w,h])
    if not np.isfinite(v).all():return
    x1,y1,x2,y2=np.round(v).astype(int).tolist()
    cv2.rectangle(im,(x1,y1),(x2,y2),color,th,cv2.LINE_AA)
    if label:
        x=max(0,min(w-5,x1));y=max(15,min(h-5,y1-5))
        cv2.putText(im,label,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)

def point(im,xy,color,label=''):
    h,w=im.shape[:2];x,y=np.round(arr(xy)*[w,h]).astype(int)
    cv2.drawMarker(im,(x,y),color,cv2.MARKER_CROSS,13,2)
    if label:cv2.putText(im,label,(int(x)+5,int(y)-5),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)

def gt_boxes(batch,key,i):
    bk='rgb_semantic_bboxes' if key=='rgb_semantic' else key+'_bboxes'
    ik='rgb_batch_idx' if key.startswith('rgb') else 'tir_batch_idx'
    return edge(batch[bk][batch[ik]==i])

def draw_gt(im,boxes):
    for bb in boxes:draw_box(im,bb,GT,'GT')
    return im

def draw_pred(im,d,conf):
    for bb,sc in zip(arr(d['bboxes']),arr(d['conf'])):
        if sc>=conf:draw_box(im,bb,PRED,f'{sc:.3f}',norm=False)
    return im

def local_gt(boxes,o,z):
    return (boxes-np.tile(arr(o),2))/np.tile(arr(z),2)

def warp_gt(boxes,a,c,s):
    return np.tile(arr(a),2)+(boxes-np.tile(arr(c),2))/np.tile(arr(s),2)

def norm01(a,limits=None):
    a=np.nan_to_num(arr(a),nan=0.,posinf=0.,neginf=0.)
    lo,hi=np.percentile(a,[1,99]) if limits is None else limits
    if hi-lo<1e-10:lo,hi=float(a.min()),float(a.max())
    return np.clip((a-lo)/max(float(hi-lo),1e-10),0,1)

def heat(a,limits=None):
    return cv2.applyColorMap((norm01(a,limits)*255).astype(np.uint8),cv2.COLORMAP_TURBO)

def overlay(im,a,limits=None):
    hm=cv2.resize(heat(a,limits),(im.shape[1],im.shape[0]),interpolation=cv2.INTER_LINEAR)
    return cv2.addWeighted(im,.48,hm,.52,0)

def activation(t):return t.detach().float().abs().mean(0)

def tile(im,title,side):
    im=cv2.resize(im,(side,side),interpolation=cv2.INTER_AREA if max(im.shape[:2])>side else cv2.INTER_LINEAR)
    out=np.full((side+34,side,3),23,np.uint8);out[34:]=im
    cv2.putText(out,title[:85],(7,22),cv2.FONT_HERSHEY_SIMPLEX,.48,WHITE,1,cv2.LINE_AA)
    return out

def panel(path,items,side=320,cols=4):
    if not items:return
    tiles=[tile(im,title,side) for title,im in items];cols=min(cols,len(tiles));blank=np.full_like(tiles[0],23)
    while len(tiles)%cols:tiles.append(blank)
    out=np.concatenate([np.concatenate(tiles[i:i+cols],axis=1) for i in range(0,len(tiles),cols)],axis=0)
    path.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(path),out):raise OSError(f'Cannot write {path}')

def save_img(path,im):
    if not cv2.imwrite(str(path),im):raise OSError(f'Cannot write {path}')

class Capture:
    """Hooks only; actual tensors from original predict. No training/source change."""
    def __init__(self,net):self.net=net;self.cache={};self.stack=ExitStack()
    def __enter__(self):
        import jiegou_v2.model as module
        n=self.net;d=n.detector
        def hook(name,mod):
            h=mod.register_forward_hook(lambda m,i,o:self.cache.__setitem__(name,o.detach()))
            self.stack.callback(h.remove)
        for j in sorted(set([n.p2,*d.fusion_indices])):
            hook(f'r{j}',d.model[j]);hook(f't{j}',d.tir_backbone[j])
        if n.use_acri:
            for j in sorted(set([0 if n.tir_raw else n.tir_cut,n.p2,n.p3])):hook(f'gt{j}',n.global_tir[j])
            hook('gr',n.global_rgb[n.p3])
            original=n.acri.acquire_pair
            def acquire(*a,**kw):
                out=original(*a,**kw);self.cache['patch']=out['patch'].detach();return out
            self.stack.enter_context(patch.object(n.acri,'acquire_pair',acquire))
        head=d.forward_head
        def forward_head(features,*a,**kw):
            self.cache['fused']={j:features[j].detach() for j in d.fusion_indices};return head(features,*a,**kw)
        self.stack.enter_context(patch.object(d,'forward_head',forward_head))
        post=module.postprocess_predictions
        def postprocess(*a,**kw):
            out=post(*a,**kw);self.cache['local_det']=out;return out
        self.stack.enter_context(patch.object(module,'postprocess_predictions',postprocess))
        return self
    def __exit__(self,*args):self.stack.close()


def to_list(x):return arr(x).tolist()
def valid_fraction(mask):return float(mask.detach().float().mean().cpu())
def pair_iou(a,b):
    lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:]);inter=np.maximum(hi-lo,0).prod()
    return float(inter/max(float(np.maximum(a[2:]-a[:2],0).prod()+np.maximum(b[2:]-b[:2],0).prod()-inter),1e-12))
def coverage(boxes,bounds):
    if len(boxes)==0:return []
    inter=np.maximum(np.minimum(boxes[:,2:],bounds[2:])-np.maximum(boxes[:,:2],bounds[:2]),0).prod(1)
    return (inter/np.maximum(np.maximum(boxes[:,2:]-boxes[:,:2],0).prod(1),1e-12)).tolist()

def visualize(net,batch,preds,x,cache,i,folder,side=320,conf=.25,raw_maps=False):
    from jiegou_v2.geometry import grid,sample
    from jiegou_v2.tir_reuse import square
    folder.mkdir(parents=True,exist_ok=True)
    p=x['p'];k=p['origin'].shape[1];m=net.cfg['model'];hr=image(batch['rgb_img'][i]);sem=image(batch['rgb_semantic_img'][i]);tir=image(batch['tir_img'][i]);hs,ws=sem.shape[:2];ht,wt=tir.shape[:2];hh,wh=hr.shape[:2]
    rg=gt_boxes(batch,'rgb',i);sg=gt_boxes(batch,'rgb_semantic',i);tg=gt_boxes(batch,'tir',i)
    rfull=draw_gt(hr.copy(),rg);tfull=draw_gt(tir.copy(),tg);result=draw_pred(draw_gt(sem.copy(),sg),preds[i],conf)
    save_img(folder/'00_rgb_input.png',hr);save_img(folder/'00_rgb_semantic.png',sem);save_img(folder/'00_tir_input.png',tir);save_img(folder/'09_final_detection.png',result)
    ro=x['ro'];to=x['to'];g=x['g_local'];base_o=base_z=None
    global_match=x.get('match_scope')=='global_fixed' and net.use_alga
    match=x.get('g_match')

    if global_match:
        g=dict(match)
        for key in ('coarse_center','p2_center','center','det_center'):
            g[key]=(match[key]-x['tir_origin'])/x['tir_extent']
        for key in ('coarse_scale','p2_scale','scale','det_scale'):
            g[key]=match[key]/x['tir_extent']

    info={'rgb_path':str(batch.get('rgb_path',['unknown']*len(batch['rgb_img']))[i]),'tir_path':str(batch.get('tir_path',['unknown']*len(batch['rgb_img']))[i]),'epoch_zero_based':net.epoch,'tir_acquisition':m['tir_reuse']['level'] if net.use_acri else 'full_frame','match_scope':x.get('match_scope'),'prior_expand':m['tir_reuse']['prior_expand'],'rgb_input_hw':[hh,wh],'tir_input_hw':[ht,wt],'coordinate_system':'normalized pixel edges of model letterboxed input; xyxy_px is on that input, not original file','gt_visualization_only':True,'display_conf':conf,'rois':[],'predictions':[{'xyxy_semantic_px':bb.tolist(),'confidence':float(sc)} for bb,sc in zip(arr(preds[i]['bboxes']),arr(preds[i]['conf'])) if sc>=conf]}
    maps={};overview=[]
    if net.use_acri:
        base_o,base_z=square(p['tir_center'],p['prior'],p['anchor'],batch,p,m)
        items=[]
        for name,obs,im in [('RGB',ro,sem),('TIR',to,tir)]:
            hw=obs['hw'];valid=obs['valid'][i].reshape(hw)
            for key,score in [('initial',obs['initial'][i].sigmoid()),('target',obs['logit'][i].sigmoid()),('quality',obs['quality'][i].sigmoid()),('rank',obs['logit'][i].sigmoid()*obs['quality'][i].sigmoid())]:
                a=score.reshape(hw)*valid;items.append((f'{name} {key} (relative heat)',overlay(im,a)));maps[f'{name}_{key}']=arr(a)
        panel(folder/'01_acri_responses.png',items,side,4)
        panel(folder/'02_global_features.png', [('RGB global P3 |mean abs|',heat(activation(cache['gr'][i]))),('TIR global P1 |mean abs|' if net.tir_raw else 'TIR shared stem |mean abs|',heat(activation(cache[f'gt{0 if net.tir_raw else net.tir_cut}'][i]))),('TIR global P2 |mean abs|',heat(activation(cache[f'gt{net.p2}'][i]))),('TIR global P3 |mean abs|',heat(activation(cache[f'gt{net.p3}'][i])))],side,4)
    for j in range(k):
        n=i*k+j;color=COLORS[j%len(COLORS)];o=p['origin'][i,j];z=p['extent'][i,j];so=x['tir_origin'][n];sz=x['tir_extent'][n];rb=rect(o,z);tb=rect(so,sz);rl=local_gt(rg,o,z);tl=local_gt(tg,so,sz)
        draw_box(rfull,rb,color,f'R{j+1} {float(z[0])*wh:.0f}px');draw_box(tfull,tb,color,f'T{j+1} {float(sz[0])*wt:.0f}px')
        rloc=image(x['rgb'][n]);tloc=image(x['tir'][n]);rview=draw_gt(rloc.copy(),rl);tview=draw_gt(tloc.copy(),tl)
        rr={'id':j+1,'rgb_xyxy_px':(rb*[wh,hh,wh,hh]).tolist(),'tir_xyxy_px':(tb*[wt,ht,wt,ht]).tolist(),'rgb_wh_px':(arr(z)*[wh,hh]).tolist(),'tir_wh_px':(arr(sz)*[wt,ht]).tolist(),'rgb_gt_coverage_fraction':coverage(rg,rb),'tir_gt_coverage_fraction':coverage(tg,np.clip(tb,0,1)),'tir_crop_valid_fraction':valid_fraction(x['tir_square_valid'][n]),'tir_warp_valid_fraction':valid_fraction(x['valid'][n]),'rf_weights_P3_P4_P5':to_list(x['weights'][n])}
        association=[]
        if net.use_acri:
            pc=p['tir_center'][i,j];pe=p['tir_search_extent'][i,j];pa=p['anchor'][i,j];pr=p['prior'][i,j];before=rect(base_o[i,j],base_z[i,j]);foot=rect(pc-pa*pr,pr)
            view=draw_gt(tir.copy(),tg);draw_box(view,rect(pc-pe/2,pe),(180,180,180),'search');draw_box(view,foot,(220,100,230),'affine prior');draw_box(view,before,(220,220,30),'square before expand');draw_box(view,tb,color,'final acquisition');point(view,pc,WHITE,'prior center')
            prob=p['tir_prob'][i,j].reshape(to['hw']);hm=overlay(tir,prob)
            for h,(cen,ext,hp) in enumerate(zip(p['hyp_center'][i,j],p['hyp_extent'][i,j],p['hyp_prob'][i,j])):
                point(hm,cen,COLORS[h%len(COLORS)],f'H{h+1} {float(hp):.2f}')
            rcan=draw_gt(hr.copy(),rg);point(rcan,p['selected_center'][i,j],WHITE,'candidate');draw_box(rcan,rb,color,'RGB crop')
            association=[('RGB selected candidate',rcan),('TIR association heat + hypotheses',hm),('TIR prior / square / final',view),('TIR actual raw-image crop',image(cache['patch'][n])) if net.tir_raw else ('TIR shared feature crop',heat(activation(cache['patch'][n])))]
            rr.update(tir_prior_center_px=(arr(pc)*[wt,ht]).tolist(),tir_affine_prior_xyxy_px=(foot*[wt,ht,wt,ht]).tolist(),tir_square_before_expand_xyxy_px=(before*[wt,ht,wt,ht]).tolist(),tir_square_before_expand_wh_px=(arr(base_z[i,j])*[wt,ht]).tolist(),tir_search_extent_px=(arr(pe)*[wt,ht]).tolist(),rgb_candidate_score=float(p['score'][i,j]),rgb_candidate_index=int(p['selected_index'][i,j]),tir_hypotheses=[{'center_px':(arr(cen)*[wt,ht]).tolist(),'prob':float(hp)} for cen,hp in zip(p['hyp_center'][i,j],p['hyp_prob'][i,j])]);maps[f'roi{j+1}_association']=arr(prob)
        prefix=f'roi{j+1:02d}'
        panel(folder/f'03_{prefix}_acquisition.png',association+[('RGB acquired image + GT',rview),('TIR actual image crop + GT' if net.use_acri and net.tir_raw else 'TIR acquired image (preview) + GT',tview),('TIR acquired validity mask',cv2.cvtColor((arr(x['tir_square_valid'][n,0]).clip(0,1)*255).astype(np.uint8),cv2.COLOR_GRAY2BGR))],side,4)
        save_img(folder/f'{prefix}_rgb_crop.png',rloc);save_img(folder/f'{prefix}_tir_crop.png',tloc)
        # Feature warps reconstructed with the exact geometry and sampling equation in model.encode.
        # Pixel warp is ONLY an illustrative rendering; the detector warps features, not this image.
        if g is not None:
            a=g['anchor'][n];c=g['det_center'][n];s=g['det_scale'][n]
            u=grid(*x['tir'][n].shape[-2:],x['tir']);q=c[None,None]+(u-a[None,None])*s[None,None];warped=image(sample(x['tir'][n:n+1],q[None])[0]);warped_view=draw_gt(warped.copy(),warp_gt(tl,a,c,s))
            stages=[]
            for name,ck,sk in [('P3 coarse','coarse_center','coarse_scale'),('P2 refine','p2_center','p2_scale'),('GTGA final','center','scale')]:
                cc=g[ck][n];ss=g[sk][n];locrect=rect(cc-a*ss,ss);gg=warp_gt(tl,a,cc,ss);canvas=draw_gt(rloc.copy(),rl)
                for bb in gg:draw_box(canvas,bb,(255,160,40),'mapped TIR GT')
                stages.append((name+' mapped GT',canvas));rr[name]={'center_local':to_list(cc),'scale_local':to_list(ss),'sampling_xyxy_tir_px':((np.tile(arr(so),2)+locrect*np.tile(arr(sz),2))*[wt,ht,wt,ht]).tolist(),'gt_iou_if_single_pair':pair_iou(rl[0],gg[0]) if len(rl)==len(gg)==1 else None}
            logits=g['logits'][n,0];valid=g['valid'][n,0].bool();aheat=g['anchor_heat'][n,0].sigmoid();fl=g['fine_logits'][n].flatten();fside=int(math.isqrt(fl.numel()));fm=fl.reshape(fside,fside) if fside*fside==fl.numel() else fl[None];fv=g['fine_valid'][n].reshape(fm.shape);fprob=fl.masked_fill(~fv.flatten(),-1e4).softmax(0).reshape(fm.shape)*fv
            cprob=logits.flatten().masked_fill(~valid.flatten(),-1e4).softmax(0).reshape(logits.shape)*valid
            search_im=tir if global_match else tloc
            search_g=match if global_match else g
            cm=overlay(search_im,cprob);point(cm,search_g['coarse_center'][n],WHITE,'P3');point(cm,search_g['p2_center'][n],GT,'P2')
            panel(folder/f'04_{prefix}_alignment_search.png',[('RGB anchor response',overlay(rloc,aheat)),('P3 global TIR match + centers' if global_match else 'P3 local TIR match + centers',cm),('P2 local search probability',heat(fprob)),('RGB moment response',overlay(rloc,g['moment_rgb'][n,0].sigmoid())),('TIR global moment response' if global_match else 'TIR local moment response',overlay(search_im,g['moment_tir'][n,0].sigmoid()))],side,3)
            panel(folder/f'05_{prefix}_geometry.png',stages+[('Native RGB GT',rview),('Native TIR GT',tview),('TIR pixel warp (illustration)',warped_view),('Actual warp valid mask',cv2.cvtColor((arr(x['valid'][n,0]).clip(0,1)*255).astype(np.uint8),cv2.COLOR_GRAY2BGR))],side,4)
            rr['geometry_quality']=float(g['quality_logit'][n].sigmoid());maps[f'{prefix}_p3_probability']=arr(cprob);maps[f'{prefix}_p2_probability']=arr(fprob)
        else:
            warped_view=tview;rr['geometry_quality']=None
        features=[]
        for l,jj in enumerate(net.detector.fusion_indices,3):
            r=cache[f'r{jj}'][n];t=cache[f't{jj}'][n];fused=cache['fused'][jj][n]
            if g is not None:
                u=grid(*r.shape[-2:],r);q=c[None,None]+(u-a[None,None])*s[None,None];aligned=sample(t[None],q[None])[0].to(r.dtype)
                mask=F.interpolate(x['valid'][n:n+1],size=r.shape[-2:],mode='area')[0].to(r.dtype)
            else:aligned=t;mask=torch.ones_like(r[:1])
            contribution=aligned*mask*x['weights'][n,l-3].to(r.dtype)
            # Shared limits for the five heat maps at each scale, to show relative strengths.
            acts=[activation(v) for v in [r,t,aligned,contribution,fused]];vals=np.concatenate([arr(v).ravel() for v in acts]);limits=(0,float(np.percentile(vals,99)))
            features.extend([(f'P{l} RGB',heat(acts[0],limits)),(f'P{l} TIR native',heat(acts[1],limits)),(f'P{l} TIR aligned',heat(acts[2],limits)),(f'P{l} weighted TIR w={float(x["weights"][n,l-3]):.3f}',heat(acts[3],limits)),(f'P{l} actual fused',heat(acts[4],limits))]);maps.update({f'{prefix}_p{l}_{nm}':arr(v) for nm,v in zip(['rgb','tir','aligned','weighted','fused'],acts)})
        panel(folder/f'06_{prefix}_fusion.png',features,side,5)
        localdet=cache['local_det'][n];local_result=draw_pred(rview.copy(),localdet,conf);save_img(folder/f'07_{prefix}_local_detection.png',local_result)
        rr['local_predictions']=[{'xyxy_roi_px':bb.tolist(),'confidence':float(sc)} for bb,sc in zip(arr(localdet['bboxes']),arr(localdet['conf'])) if sc>=conf]
        if g is not None:rr['native_gt_iou_if_single_pair']=pair_iou(rl[0],tl[0]) if len(rl)==len(tl)==1 else None
        info['rois'].append(rr);overview.extend([(f'ROI {j+1} RGB local detection',local_result),(f'ROI {j+1} TIR acquired',tview),(f'ROI {j+1} TIR warp preview',warped_view)])
    panel(folder/'03_full_acquisition.png',[('RGB full: ROI + GT',rfull),('TIR full: ROI + GT',tfull),('Final cross-ROI NMS + GT',result)],side,3)
    panel(folder/'overview.png',[('RGB full: ROI + GT',rfull),('TIR full: ROI + GT',tfull),('Final prediction + GT',result)]+overview,side,3)
    save_img(folder/'03_rgb_full_boxes.png',rfull);save_img(folder/'03_tir_full_boxes.png',tfull)
    (folder/'geometry.json').write_text(json.dumps(info,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    if raw_maps:np.savez_compressed(folder/'response_maps.npz',**maps)
    return info


def write_roi_csv(out, records):
    fields=['index','folder','rgb_path','tir_path','roi','rgb_w','rgb_h','tir_w','tir_h',
            'tir_w_before_expand','tir_h_before_expand','rgb_gt_max_coverage','tir_gt_max_coverage',
            'tir_crop_valid','tir_warp_valid','native_gt_iou','p3_gt_iou','p2_gt_iou','final_gt_iou',
            'geometry_quality','rf_p3','rf_p4','rf_p5','local_detection_count']
    with (out/'roi_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for rec in records:
            for r in rec['rois']:
                before=r.get('tir_square_before_expand_wh_px',[None,None]);w=r['rf_weights_P3_P4_P5']
                writer.writerow(dict(index=rec['index'],folder=rec['folder'],rgb_path=rec['rgb_path'],tir_path=rec['tir_path'],roi=r['id'],rgb_w=r['rgb_wh_px'][0],rgb_h=r['rgb_wh_px'][1],tir_w=r['tir_wh_px'][0],tir_h=r['tir_wh_px'][1],tir_w_before_expand=before[0],tir_h_before_expand=before[1],rgb_gt_max_coverage=max(r['rgb_gt_coverage_fraction'],default=None),tir_gt_max_coverage=max(r['tir_gt_coverage_fraction'],default=None),tir_crop_valid=r['tir_crop_valid_fraction'],tir_warp_valid=r['tir_warp_valid_fraction'],native_gt_iou=r.get('native_gt_iou_if_single_pair'),p3_gt_iou=r.get('P3 coarse',{}).get('gt_iou_if_single_pair'),p2_gt_iou=r.get('P2 refine',{}).get('gt_iou_if_single_pair'),final_gt_iou=r.get('GTGA final',{}).get('gt_iou_if_single_pair'),geometry_quality=r['geometry_quality'],rf_p3=w[0],rf_p4=w[1],rf_p5=w[2],local_detection_count=len(r['local_predictions'])))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--cfg',default='configs/experiments/jiegou_v2/06_Full.yaml');ap.add_argument('--weights',required=True);ap.add_argument('--split',choices=['val','test'],default='val');ap.add_argument('--device',default='0');ap.add_argument('--workers',type=int,default=2);ap.add_argument('--num','--preview-num',dest='num',type=int,default=12,help='Number of images (0 = all)');ap.add_argument('--start',type=int,default=0);ap.add_argument('--indices',type=int,nargs='+',help='Explicit zero-based dataset indices');ap.add_argument('--random',action='store_true');ap.add_argument('--seed',type=int,default=0);ap.add_argument('--side',type=int,default=320,help='Montage tile size, not model input');ap.add_argument('--conf','--preview-conf',dest='conf',type=float,default=.25,help='Drawing threshold ONLY; model NMS settings unchanged');ap.add_argument('--prior-expand',type=float,help='Optional in-memory sensitivity override, no YAML/checkpoint change');ap.add_argument('--out','--save-dir',dest='out',default=None);ap.add_argument('--raw-maps',action='store_true');ap.add_argument('--fp32','--no-amp',dest='fp32',action='store_true');ap.add_argument('--plots',action='store_true',help='Compatibility flag: plots are always generated');ap.add_argument('--images', nargs='+', help='RGB image filenames or paths');args=ap.parse_args()
    from jiegou_v2.runner import load_cfg,make_loader
    from jiegou_v2.model import AGLP
    from jiegou_v2.settings import model_signature,validate
    from engine.runtime import preprocess_batch,select_device,autocast_context
    from torch.utils.data import DataLoader,Subset
    from copy import deepcopy
    if args.num<0 or args.start<0 or args.workers<0 or args.side<160 or not 0<=args.conf<=1:ap.error('Invalid num/start/workers/side/conf')
    cfg=load_cfg(args.cfg);ck=torch.load(args.weights,map_location='cpu',weights_only=False)
    if ck['architecture']!=AGLP.architecture:raise ValueError('Not a jiegou_v2 checkpoint')
    # Explicit override may differ only at prior_expand; all other model/data settings stay strict.
    compare=deepcopy(cfg['model'])
    if args.prior_expand is not None:compare['tir_reuse']['prior_expand']=ck['config']['model']['tir_reuse']['prior_expand']
    if model_signature(compare)!=model_signature(ck['config']['model']) or cfg['data']!=ck['config']['data']:raise ValueError('Checkpoint/config mismatch. Use the training YAML; --prior-expand is the only permitted model override.')
    if args.prior_expand is not None:
        if not cfg['model']['ablation']['use_acri']:raise ValueError('--prior-expand requires ACRI')
        cfg['model']['tir_reuse']['prior_expand']=args.prior_expand
    validate(cfg);device=select_device(args.device);net=AGLP(cfg,pretrained=False).to(device);net.load_state_dict(ck['model'],strict=True);net.eval();net.set_epoch(ck['epoch'])
    del ck
    loader,_=make_loader(cfg,args.split,1,args.workers);ds=loader.dataset;collate=loader.collate_fn;del loader
    ids=list(range(len(ds)))
    if args.images:
        requested = args.images
        matched = {name: [] for name in requested}

        for i in range(len(ds)):
            sample = ds[i]
            path = Path(str(sample['rgb_path']))

            for name in requested:
                q = Path(name)
                if q.is_absolute():
                    ok = path.resolve() == q.resolve()
                elif q.suffix:
                    ok = path.name == q.name
                else:
                    ok = path.stem == q.name

                if ok:
                    matched[name].append(i)

        ids = []
        for name in requested:
            hits = matched[name]
            if not hits:
                raise ValueError(f'Image not found: {name}')
            if len(hits) > 1:
                raise ValueError(f'Ambiguous image: {name}, indices={hits}')
            ids.append(hits[0])
            print(f'[SELECTED] {name} -> index {hits[0]}')

        ids = list(dict.fromkeys(ids))

    elif args.indices is not None:ids=args.indices
    else:
        if args.random:random.Random(args.seed).shuffle(ids)
        ids=ids[args.start:args.start+args.num if args.num else None]
    if not ids or any(i<0 or i>=len(ds) for i in ids):raise ValueError('Empty or invalid dataset indices')
    out=Path(args.out) if args.out else Path(args.weights).resolve().parent.parent/'visualize_steps'/args.split/f'expand_{cfg["model"]["tir_reuse"]["prior_expand"]:.2f}_{Path(args.weights).stem}'
    out.mkdir(parents=True,exist_ok=True);records=[]
    loader=DataLoader(Subset(ds,ids),batch_size=1,shuffle=False,num_workers=args.workers,collate_fn=collate,pin_memory=device.type=='cuda')
    print(f'[VIS] {len(ids)} images; epoch={net.epoch+1}; expand={cfg["model"]["tir_reuse"]["prior_expand"]}; output={out}',flush=True)
    with torch.no_grad(),Capture(net) as cap:
        for idx,batch in zip(ids,loader):
            batch=preprocess_batch(batch,device);cap.cache.clear()
            # Ground truth is reserved for post-inference overlays and diagnostic statistics.
            blind={key:v for key,v in batch.items() if not any(t in key for t in ('bboxes','batch_idx','cls'))}
            with autocast_context(device,cfg['train']['amp'] and not args.fp32):pred,x=net.predict(blind)
            stem=re.sub(r'[^A-Za-z0-9_.-]+','_',Path(str(batch.get('rgb_path',[idx])[0])).stem)
            folder=out/f'{idx:05d}_{stem}';rec=visualize(net,batch,pred,x,cap.cache,0,folder,args.side,args.conf,args.raw_maps);records.append({'index':idx,'folder':folder.name,**rec});print(f'[SAVED] {folder}',flush=True)
            del pred,x;cap.cache.clear()
    (out/'index.json').write_text(json.dumps(records,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');write_roi_csv(out,records);print('[DONE]',out,flush=True)

if __name__=='__main__':main()
