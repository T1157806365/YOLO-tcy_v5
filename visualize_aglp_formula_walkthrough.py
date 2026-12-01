#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AGLP V2 full-chain visualization. Run at YOLO-tcy_v5 root.
No training source edits. Supports SquareDiverse and FFT-D; GT is used only after inference.
Adds offline Chinese step-by-step HTML with rendered formulas and captured tensors.
Numbered JPEGs, ROI-specific overviews, metadata.json, sample/ROI CSV summaries.
RGB-only / plain Add comparisons are inference interventions, not trained ablations.
"""
from __future__ import annotations
import argparse, csv, json, math, random, re
from pathlib import Path
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import cv2
import numpy as np
import torch
import torch.nn.functional as F

GT=(0,220,0); TGT=(0,165,255); ALIGNED=(255,0,255); DET=(0,0,255)
ROI_COLORS=[(255,200,30),(30,220,255)]; PEAK_COLORS=[(255,200,30),(30,220,255),(255,100,230),(90,220,120),(210,140,80)]
WHITE=(245,245,245); DARK=(22,22,22)

def npf(x):
    return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x,dtype=np.float32)

def scalar(x): return float(npf(x))
def edges(b):
    b=npf(b).reshape(-1,4); return np.concatenate((b[:,:2]-b[:,2:]/2,b[:,:2]+b[:,2:]/2),axis=1)
def rect(o,z): return np.r_[o,o+z]
def box_iou(a,b):
    a=npf(a).reshape(-1,4); b=npf(b).reshape(-1,4)
    inter=np.maximum(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]),0).prod(-1)
    area=lambda q:np.maximum(q[:,2:]-q[:,:2],0).prod(-1)
    return inter/np.maximum(area(a)[:,None]+area(b)[None]-inter,1e-12)
def coverage(b,win):
    b=npf(b).reshape(-1,4); win=npf(win)
    return np.maximum(np.minimum(b[:,2:],win[2:])-np.maximum(b[:,:2],win[:2]),0).prod(-1)/np.maximum(np.maximum(b[:,2:]-b[:,:2],0).prod(-1),1e-12)
def tensor_bgr(t):
    a=npf(t); a=a[0] if a.ndim==4 else a
    if a.max()>1.5:a=a/255.
    if a.shape[0]==1:a=np.repeat(a,3,axis=0)
    return cv2.cvtColor((np.clip(a[:3],0,1).transpose(1,2,0)*255).round().astype(np.uint8),cv2.COLOR_RGB2BGR)
def point(im,xy):
    h,w=im.shape[:2]; return tuple(np.clip(np.rint(npf(xy)*[w,h]),-100000,100000).astype(int))
def txt(im,s,xy,color=WHITE,scale=.48):
    xy=tuple(map(int,xy)); cv2.putText(im,str(s),xy,cv2.FONT_HERSHEY_SIMPLEX,scale,(0,0,0),3,cv2.LINE_AA);cv2.putText(im,str(s),xy,cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
def boxes(im,b,color=GT,label='GT',scores=None):
    out=im.copy(); h,w=out.shape[:2]
    for i,bb in enumerate(npf(b).reshape(-1,4)):
        if not np.isfinite(bb).all() or bb[2]<=0 or bb[3]<=0 or bb[0]>=1 or bb[1]>=1:continue
        x1,y1=point(out,bb[:2]);x2,y2=point(out,bb[2:]);x1,x2=np.clip([x1,x2],0,w-1);y1,y2=np.clip([y1,y2],0,h-1)
        cv2.rectangle(out,(int(x1),int(y1)),(int(x2),int(y2)),(10,10,10),3,cv2.LINE_AA);cv2.rectangle(out,(int(x1),int(y1)),(int(x2),int(y2)),color,2,cv2.LINE_AA)
        if label:
            tag=label if scores is None else f'{label} {float(scores[i]):.2f}'
            txt(out,tag,(max(3,min(int(x1),w-115)),max(17,int(y1)-5)),color)
    return out

def marker(im,c,color,label):
    out=im.copy();h,w=out.shape[:2];x,y=point(out,c)
    if 0<=x<w and 0<=y<h:
        cv2.circle(out,(x,y),6,(0,0,0),3,cv2.LINE_AA);cv2.circle(out,(x,y),6,color,2,cv2.LINE_AA);txt(out,label,(min(w-100,max(2,x+9)),max(16,y-8)),color)
    return out

def error_extent(im,c,e,color):
    # Predicted axis-wise error quantiles shown as a rectangle, not a Gaussian CI.
    return boxes(im,[rect(c-e,2*e)],color,'error bound')

def heat(im,arr,limits=None,alpha=.5):
    a=np.nan_to_num(npf(arr));a=np.squeeze(a)
    if a.ndim!=2:raise ValueError(f'Expected 2D map, got {a.shape}')
    lo,hi=limits if limits is not None else np.percentile(a,[1,99.5]);hi=max(float(hi),float(lo)+1e-12)
    z=np.clip((a-lo)/(hi-lo),0,1);z=cv2.resize((z*255).astype(np.uint8),(im.shape[1],im.shape[0]),interpolation=cv2.INTER_LINEAR)
    hm=cv2.applyColorMap(z,cv2.COLORMAP_TURBO)
    return cv2.addWeighted(im,1-alpha,hm,alpha,0)

def panel(im,title,sub='',canvas=640):
    # Header outside image, never obscures UAV near top border.
    h,w=im.shape[:2];s=canvas/max(h,w); nw,nh=max(1,round(w*s)),max(1,round(h*s));body=np.full((canvas,canvas,3),34,np.uint8); resized=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR);body[(canvas-nh)//2:(canvas-nh)//2+nh,(canvas-nw)//2:(canvas-nw)//2+nw]=resized
    head=np.full((64,canvas,3),DARK,np.uint8);txt(head,title,(12,25),scale=.62);txt(head,sub,(12,50),scale=.44)
    return np.vstack([head,body])
def write(path,im):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(path),im,[cv2.IMWRITE_JPEG_QUALITY,96]):raise IOError(path)
    return path

def overview(paths,path,cols=4,thumb=360):
    images=[]
    for p in paths:
        im=cv2.imread(str(p));
        if im is None:raise IOError(p)
        images.append(cv2.resize(im,(thumb,round(thumb*im.shape[0]/im.shape[1])),interpolation=cv2.INTER_AREA))
    if not images:return
    hh=max(x.shape[0] for x in images);rows=math.ceil(len(images)/cols);out=np.full((hh*rows,thumb*cols,3),32,np.uint8)
    for i,im in enumerate(images):r,c=divmod(i,cols);out[r*hh:r*hh+im.shape[0],c*thumb:(c+1)*thumb]=im
    write(path,out)

def mosaic(ims,cols=3):
    h,w=ims[0].shape[:2];out=np.full((math.ceil(len(ims)/cols)*h,cols*w,3),24,np.uint8)
    for i,im in enumerate(ims):r,c=divmod(i,cols);out[r*h:(r+1)*h,c*w:(c+1)*w]=cv2.resize(im,(w,h))
    return out

def dump(path,obj):
    def clean(x):
        if torch.is_tensor(x):return clean(npf(x).tolist())
        if isinstance(x,np.ndarray):return clean(x.tolist())
        if isinstance(x,(np.floating,float)):return float(x) if math.isfinite(float(x)) else None
        if isinstance(x,np.integer):return int(x)
        if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [clean(v) for v in x]
        return x
    path.write_text(json.dumps(clean(obj),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def csv_out(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row));
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def fmt(v):return 'N/A' if v is None else f'{v:.4f}'
def gt_for(batch,name):return npf(batch[name+'_bboxes'][batch['tir_batch_idx' if name=='tir' else 'rgb_batch_idx']==0])

@contextmanager
def capture_detector(d):
    """Capture actual local backbone outputs and actual head inputs, no disk modifications."""
    cap={}; prev={}; sentinel=object()
    for name,key in [('forward_rgb_backbone','rf'),('forward_tir_backbone','tf'),('forward_head','fused')]:
        old=getattr(d,name);prev[name]=d.__dict__.get(name,sentinel)
        def wrap(*a,_old=old,_key=key,**kw):
            if _key=='fused':cap['fused']=list(a[0])
            out=_old(*a,**kw)
            if _key=='fused':cap['raw']=out
            else:cap[_key]=list(out)
            return out
        setattr(d,name,wrap)
    try:yield cap
    finally:
        for name,value in prev.items():
            if value is sentinel:delattr(d,name)
            else:setattr(d,name,value)

def local_predictions(raw,net):
    from engine.evaluator import postprocess_predictions
    ev=net.cfg['eval'];return postprocess_predictions(raw,net.detector,ev['conf'],ev['iou'],ev['max_det'])

def merge_local(local,batch,p,net):
    from aglp.geometry import high_to_sem
    from torchvision.ops import nms
    ev=net.cfg['eval'];s=net.size;hs,ws=batch['rgb_semantic_img'].shape[-2:];bs=[];cs=[];ls=[]
    for j,item in enumerate(local):
        bb=item['bboxes'].float().reshape(-1,2,2)/s;bb=bb*p['extent'][0,j]+p['origin'][0,j];bb=(high_to_sem(batch,bb,0).clamp(0,1)*bb.new_tensor([ws,hs])).reshape(-1,4);ok=(bb[:,2:]>bb[:,:2]).all(1)
        bs.append(bb[ok]);cs.append(item['conf'][ok].float());ls.append(item['cls'][ok].float())
    bb=torch.cat(bs);conf=torch.cat(cs);cls=torch.cat(ls);keep=nms(bb,conf,ev['crop_nms_iou'])[:ev['max_det']];return dict(bboxes=bb[keep],conf=conf[keep],cls=cls[keep])

def det_info(pred,gt,hw,conf):
    h,w=hw;b=npf(pred['bboxes']).reshape(-1,4)/[w,h,w,h];s=npf(pred['conf']).reshape(-1);keep=s>=conf;b=b[keep];s=s[keep];ov=box_iou(gt,b);best=ov.max(1) if len(b) else np.zeros(len(gt));return b,s,dict(num_det=len(b),best_gt_iou=best.tolist(),gt_hit_iou50=int((best>=.5).sum()),max_conf=float(s.max()) if len(s) else None)

def fmap(x,j):return npf(x[j].float().abs().mean(0))

def geometry_stats(batch,x,min_vis):
    p,g=x['p'],x['g'];rb=gt_for(batch,'rgb');tb=gt_for(batch,'tir');re=edges(rb);te=edges(tb);paired=len(rb)==len(tb)==1 and (rb[:,2:]>0).all() and (tb[:,2:]>0).all();high_wh=np.array(batch['rgb_img'].shape[-2:][::-1]);tir_wh=np.array(batch['tir_img'].shape[-2:][::-1]);result=[]
    for j in range(p['origin'].shape[1]):
        o,z=npf(p['origin'][0,j]),npf(p['extent'][0,j]);a,a0=npf(g['anchor'][j]),npf(g['anchor0'][j]);c,s=npf(g['center'][j]),npf(g['scale'][j]);rl=(re-np.tile(o,2))/np.tile(z,2);cv=coverage(re,rect(o,z));tv=coverage(te,np.clip(rect(c-a*s,s),0,1));sel=npf(p['selected_center'][0,j]);err=npf(p['selected_error'][0,j]);eligible=bool(paired and cv[0]>=min_vis);r=dict(roi=j+1,rgb_side_px=float(z[0]*high_wh[0]),rgb_coverage=float(cv.max()) if len(cv) else None,tir_coverage=float(tv[0]) if paired else None,eligible=eligible,joint=bool(eligible and tv[0]>=min_vis),tir_valid=scalar(x['valid'][j].mean()),quality=scalar(g['quality_logit'][j].sigmoid()),candidate_quality=scalar(p['selected_quality'][0,j]),candidate_score=scalar(p['score'][0,j]),**{f'weight_p{l+3}':scalar(x['weights'][j,l]) for l in range(3)},coarse_iou=None,p2_iou=None,final_iou=None,anchor_before_px=None,anchor_after_px=None,anchor_delta_px=None,center_error_high_px=None,error_calibrated=None,prior_center_error_px=None,geometry_quality_target=None,geometry_quality_abs_error=None)
        if paired:
            gl=(rb[0,:2]-o)/z; delta=np.abs(sel-rb[0,:2]);r.update(center_error_high_px=float(np.linalg.norm(delta*high_wh)),error_calibrated=bool((delta<=err).all()),prior_center_error_px=float(np.linalg.norm((npf(p['tir_center'][0,j])-tb[0,:2])*tir_wh)))
            if eligible:
                for stage,ck,sk in [('coarse','coarse_center','coarse_scale'),('p2','p2_center','p2_scale'),('final','center','scale')]:
                    cc,ss=npf(g[ck][j]),npf(g[sk][j]);inv=(te-np.tile(cc,2))/np.tile(ss,2)+np.tile(a,2);r[stage+'_iou']=float(box_iou(rl,inv)[0,0])
                b0=float(np.linalg.norm((a0-gl)*z*high_wh));b1=float(np.linalg.norm((a-gl)*z*high_wh));r.update(anchor_before_px=b0,anchor_after_px=b1,anchor_delta_px=b1-b0)
            target=(r['final_iou'] or 0.)*float(tv[0]) if eligible and ((gl>=0)&(gl<=1)).all() else 0.
            r.update(geometry_quality_target=target,geometry_quality_abs_error=abs(target-r['quality']))
        if 'tir_origin' in x:
            so,sz=npf(x['tir_origin'][j]),npf(x['tir_extent'][j]);sqcov=coverage(te,np.clip(rect(so,sz),0,1));r.update(tir_crop_width_px=float(sz[0]*tir_wh[0]),tir_crop_height_px=float(sz[1]*tir_wh[1]),tir_square_coverage=float(sqcov[0]) if paired else None,tir_crop_center_x=float(so[0]+sz[0]/2),tir_crop_center_y=float(so[1]+sz[1]/2))
        result.append(r)
    return result

def render_sample(index,batch,pred,x,cap,local,comp,net,out,canvas,conf,save_arrays):
    from aglp.geometry import grid,sample
    p,g=x['p'],x['g'];k=p['origin'].shape[1];rhigh=tensor_bgr(batch['rgb_img'][0]);rsem=tensor_bgr(batch['rgb_semantic_img'][0]);tir=tensor_bgr(batch['tir_img'][0]);rb=gt_for(batch,'rgb');rs=gt_for(batch,'rgb_semantic');tb=gt_for(batch,'tir');re,se,te=edges(rb),edges(rs),edges(tb);paired=len(rb)==len(tb)==1 and (rb[:,2:]>0).all() and (tb[:,2:]>0).all();stats=geometry_stats(batch,x,net.min_visible);out.mkdir(parents=True,exist_ok=True);paths=[];counter=0
    def emit(slug,im,title,sub='',folder=out,collection=paths):
        nonlocal counter;counter+=1;path=write(folder/f'{counter:02d}_{slug}.jpg',panel(im,title,sub,canvas));collection.append(path);return path
    emit('rgb_high_gt',boxes(rhigh,re,GT,'RGB GT'),'RGB high-resolution input','1920 letterbox; green = RGB GT')
    emit('rgb_semantic_gt',boxes(rsem,se,GT,'RGB GT'),'RGB semantic input','640 letterbox')
    emit('tir_gt',boxes(tir,te,TGT,'TIR GT'),'TIR full input','orange = TIR GT')
    for name,base,gt,dbg,col in [('rgb',rsem,se,x['ro'],GT),('tir',tir,te,x['to'],TGT)]:
        for field,title in [('initial','Before cross-modal interaction'),('logit','After cross-modal interaction'),('quality','Predicted candidate quality')]:
            v=dbg[field][0].sigmoid().reshape(dbg['hw']);v=v*dbg['valid'][0].reshape(dbg['hw']);im=boxes(heat(base,v,limits=(0,1)),gt,col,'GT');emit(f'{name}_{field}',im,f'{name.upper()} {title}','fixed probability color scale [0,1]')
        v=(dbg['logit'][0].sigmoid()*dbg['quality'][0].sigmoid()*dbg['valid'][0]).reshape(dbg['hw']);emit(f'{name}_ranking',boxes(heat(base,v,limits=(0,max(scalar(v.max()),1e-6))),gt,col,'GT'),f'{name.upper()} confidence x quality','relative color scale; actual scores in metadata')
    rr=boxes(rhigh,re,GT,'GT');tt=boxes(tir,te,TGT,'GT')
    for j in range(k):
        o,z=npf(p['origin'][0,j]),npf(p['extent'][0,j]);c=npf(p['selected_center'][0,j]);rr=boxes(rr,[rect(o,z)],ROI_COLORS[j],f'ROI{j+1} {stats[j]["rgb_side_px"]:.0f}px');rr=marker(rr,c,ROI_COLORS[j],f'C{j+1}')
        a,sc,tc=npf(g['anchor'][j]),npf(g['scale'][j]),npf(g['center'][j]);so,sz=(npf(x['tir_origin'][j]),npf(x['tir_extent'][j])) if 'tir_origin' in x else (tc-a*sc,sc);tt=boxes(tt,[rect(so,sz)],ROI_COLORS[j],f'ROI{j+1} crop');tt=marker(tt,so+sz/2,ROI_COLORS[j],f'C{j+1}')
    emit('rgb_top2_rois',rr,'ACRI selected RGB windows','fine ROI + compensation ROI; actual native coordinates');emit('tir_final_rois',tt,'ALGA final TIR windows','actual acquisition windows; internal geometric footprints shown separately')
    b,s,di=det_info(pred,se,rsem.shape[:2],conf);emit('prediction_vs_gt',boxes(boxes(rsem,se,GT,'GT'),b,DET,'DET',s),'Final detection on RGB','inverse-mapped local detections + cross-ROI NMS')
    comparisons={'actual':di};compare_panels=[]
    if comp:
        for name,pp in [('rgb_only',comp['rgb_only']),('plain_add',comp['plain_add']),('actual',pred)]:
            bb,ss,info=det_info(pp,se,rsem.shape[:2],conf);comparisons[name]=info;image=boxes(boxes(rsem,se,GT,'GT'),bb,DET,'DET',ss);compare_panels.append(panel(image,name,f'detections={info["num_det"]}; GT hits={info["gt_hit_iou50"]}',canvas=480));emit('det_'+name,image,'Detection: '+name,'same checkpoint; inference intervention only')
        write(out/'98_fusion_detection_compare.jpg',mosaic(compare_panels,3))
    key_paths=paths.copy();roi_meta=[]
    for j in range(k):
        folder=out/f'ROI_{j+1:02d}';rp=[];st=stats[j];o,z=npf(p['origin'][0,j]),npf(p['extent'][0,j]);a0,a=npf(g['anchor0'][j]),npf(g['anchor'][j]);localgt=(re-np.tile(o,2))/np.tile(z,2);rgb=tensor_bgr(x['rgb'][j]);final_tir=tensor_bgr(x['tir'][j]);cb=boxes(rgb,localgt,GT,'RGB GT');
        def E(slug,img,title,sub=''):return emit(slug,img,title,sub,folder,rp)
        crop=boxes(boxes(rhigh,re,GT,'GT'),[rect(o,z)],ROI_COLORS[j],f'ROI{j+1}');crop=marker(crop,npf(p['selected_center'][0,j]),ROI_COLORS[j],'pred center');crop=error_extent(crop,npf(p['selected_center'][0,j]),npf(p['selected_error'][0,j]),(255,100,230));E('rgb_candidate_error',crop,f'ROI {j+1}: center and error bound',f'coverage={fmt(st["rgb_coverage"])}; quality={st["candidate_quality"]:.3f}')
        E('rgb_crop',cb,'Actual RGB local crop',f'side={st["rgb_side_px"]:.1f} px -> {net.size} input')
        hb=boxes(heat(tir,p['tir_prob'][0,j].reshape(x['to']['hw'])),te,TGT,'GT');E('tir_association_probability',hb,'RGB-conditioned TIR association','actual full-image association probability (relative scale)')
        hyp=boxes(tir,te,TGT,'GT');hyp_rows=[]
        for hidx,(hc,he,hp,hs) in enumerate(zip(npf(p['hyp_center'][0,j]),npf(p['hyp_extent'][0,j]),npf(p['hyp_prob'][0,j]),npf(p['hyp_scale'][0,j]))):
            col=PEAK_COLORS[hidx%len(PEAK_COLORS)];hyp=boxes(hyp,[rect(hc-he/2,he)],col,f'H{hidx+1} p={hp:.2f}');hyp=marker(hyp,hc,col,f'H{hidx+1}');hyp_rows.append(dict(center=hc,extent=he,probability=float(hp),scale=hs,gt_coverage=float(coverage(te,np.clip(rect(hc-he/2,he),0,1))[0]) if paired else None))
        E('tir_three_hypotheses',hyp,'ACRI TIR multi-peak hypotheses',f'{len(hyp_rows)} semantic hypotheses; no hard TIR pre-crop')
        anc=marker(marker(cb,a0,(0,220,255),'before'),a,(255,100,230),'after');E('hr_anchor_before_after',anc,'HR local anchor before / after',f'native RGB error px: {fmt(st["anchor_before_px"])} -> {fmt(st["anchor_after_px"])}')
        E('hr_anchor_response',marker(marker(boxes(heat(rgb,g['anchor_heat'][j,0].sigmoid(),limits=(0,1)),localgt,GT,'GT'),a0,(0,220,255),'before'),a,(255,100,230),'after'),'P2 anchor targetness','fixed [0,1]')
        # Zoom the actual rendered local crop around both pivots and visible GT.
        zoom_points=[a0,a]
        if paired and st['eligible']:zoom_points.extend([localgt[0,:2],localgt[0,2:]])
        zz=np.asarray(zoom_points);lo=np.clip(zz.min(0)-.08,0,1);hi=np.clip(zz.max(0)+.08,0,1);h,w=anc.shape[:2];x1,y1=np.floor(lo*[w,h]).astype(int);x2,y2=np.ceil(hi*[w,h]).astype(int)
        if x2>x1 and y2>y1:E('hr_anchor_zoom',anc[y1:y2,x1:x2],'HR anchor detail (zoom)', 'yellow=before; magenta=after; green=RGB GT')
        E('p3_query_targetness',marker(boxes(heat(rgb,g['query_target'][j,0].sigmoid(),limits=(0,1)),localgt,GT,'GT'),a,(255,100,230),'anchor'),'P3 RGB query targetness','fixed [0,1]')
        logits=g['logits'][j].float();prob=logits.flatten().softmax(0).reshape_as(logits);pm=prob.sum(0);c3,s3=npf(g['coarse_center'][j]),npf(g['coarse_scale'][j]);c2,s2=npf(g['p2_center'][j]),npf(g['p2_scale'][j]);cf,sf=npf(g['center'][j]),npf(g['scale'][j]);
        glob=boxes(heat(tir,pm),te,TGT,'GT');glob=marker(glob,c3,WHITE,'P3');glob=marker(glob,c2,(255,200,30),'P2');glob=marker(glob,cf,(255,100,230),'final');E('p3_global_probability',glob,'P3 joint position-scale probability','marginal over all 9 scales; actual decoded positions')
        nine=[];maxprob=max(scalar(prob.max()),1e-12);mult=npf(net.alga.multipliers);scales=npf(g['scales'][j]);scale_mass=npf(prob.sum((1,2)))
        for m in range(len(prob)):
            v=boxes(heat(tir,prob[m],limits=(0,maxprob)),te,TGT,'GT');nine.append(panel(v,f'sx x{mult[m,0]:.2f} / sy x{mult[m,1]:.2f}',f'mass={scale_mass[m]:.4f}',canvas=320))
        write(folder/'90_p3_nine_scale_probability.jpg',mosaic(nine,3))
        fl=g['fine_logits'][j].float();fp=fl.flatten().softmax(0).reshape_as(fl);fc=npf(g['fine_centers'][j]);fsc=npf(g['fine_scales'][j]);fv=npf(g['fine_valid'][j]).astype(bool);l=fl.shape[-1];side=round(math.sqrt(l));fine_tiles=[]
        for m in range(len(fl)):
            # Local hypothesis grid is in TIR P2 position space; invalid cells explicitly black.
            raw=npf(fp[m]).reshape(side,side);norm=max(scalar(fp.max()),1e-12);hm=cv2.applyColorMap(np.clip(raw/norm*255,0,255).astype(np.uint8),cv2.COLORMAP_TURBO);hm[~fv[m].reshape(side,side)]=0;hm=cv2.resize(hm,(320,320),interpolation=cv2.INTER_NEAREST);best=int(np.argmax(raw));iy,ix=divmod(best,side);cv2.rectangle(hm,(ix*320//side,iy*320//side),((ix+1)*320//side-1,(iy+1)*320//side-1),WHITE,2);fine_tiles.append(panel(hm,f'P2 hypothesis {m+1}',f'joint mass={scalar(fp[m].sum()):.4f}',canvas=320))
        write(folder/'91_p2_local_hypotheses.jpg',mosaic(fine_tiles,3))
        fine_global=boxes(tir,te,TGT,'GT')
        for m in range(len(fl)):
            col=PEAK_COLORS[m%len(PEAK_COLORS)];loc=fc[m];lo=loc.min(0);hi=loc.max(0);fine_global=boxes(fine_global,[np.r_[lo,hi]],col,f'P2 H{m+1}');
            if fv[m].any():fine_global=marker(fine_global,loc[int(fl[m].masked_fill(~g['fine_valid'][j,m],-1e4).argmax())],col,f'peak {m+1}')
        fine_global=marker(fine_global,c2,WHITE,'decoded P2');E('p2_search_global',fine_global,'P2 search windows on full TIR',f'{len(fl)} neighborhoods, {side}x{side} grid each')
        stages={};unit=grid(net.size,net.size,batch['tir_img'])[None];
        # Diagnostic stage warps use same q=c+(u-a)*s and final refined RGB anchor.
        for name,c,sc,ioukey in [('P3_coarse',c3,s3,'coarse_iou'),('P2_fine',c2,s2,'p2_iou'),('final',cf,sf,'final_iou')]:
            src=boxes(boxes(tir,te,TGT,'TIR GT'),[rect(c-a*sc,sc)],ROI_COLORS[j],name);src=marker(src,c,WHITE,'pivot');mapped=(te-np.tile(c,2))/np.tile(sc,2)+np.tile(a,2)
            if name=='final' and not net.cfg['model'].get('tir_square_context',False):warped=final_tir
            else:
                ct=torch.as_tensor(c,device=unit.device,dtype=unit.dtype);at=torch.as_tensor(a,device=unit.device,dtype=unit.dtype);sct=torch.as_tensor(sc,device=unit.device,dtype=unit.dtype);q=ct+(unit-at)*sct;warped=tensor_bgr(sample(batch['tir_img'],q)[0])
            E(name.lower()+'_tir_window',src,name+' TIR source window',f'normalized sx={sc[0]:.4f}, sy={sc[1]:.4f}')
            wim=boxes(boxes(warped,localgt,GT,'RGB GT'),mapped,ALIGNED,'TIR mapped GT');E(name.lower()+'_aligned',wim,name+' aligned TIR',f'eligible pair IoU={fmt(st[ioukey])}');blend=cv2.addWeighted(rgb,.5,warped,.5,0);blend=boxes(boxes(blend,localgt,GT,'RGB GT'),mapped,ALIGNED,'TIR mapped GT');E(name.lower()+'_blend',blend,name+' RGB / TIR overlay',f'IoU={fmt(st[ioukey])}; no clipping for IoU');stages[name]=dict(center=c,scale=sc,source_origin=c-a*sc,mapped_tir_gt_local_xyxy=mapped,align_iou=st[ioukey])
        if net.cfg['model'].get('tir_square_context',False):
            so,sz=npf(x['tir_origin'][j]),npf(x['tir_extent'][j]);sgt=(te-np.tile(so,2))/np.tile(sz,2);E('tir_square_backbone_input',boxes(final_tir,sgt,TGT,'TIR GT'),'Actual square TIR backbone input',f'side={sz[0]*tir.shape[1]:.1f}px; final aligned images are pixel previews of feature geometry')
        vm=npf(x['valid'][j,0]);E('valid_sampling_mask',cv2.cvtColor((np.clip(vm,0,1)*255).astype(np.uint8),cv2.COLOR_GRAY2BGR),'Actual TIR valid sampling mask',f'valid ratio={st["tir_valid"]:.4f}')
        # Show actual RGB, TIR, fused and injected contribution, with shared display range.
        for li,layer in enumerate(net.detector.fusion_indices):
            rr,tf,ff=cap['rf'][layer],cap['tf'][layer],cap['fused'][layer];mask=F.interpolate(x['valid'],size=rr.shape[-2:],mode='area').to(rr.dtype);weighted=tf*mask*x['weights'][:,li,None,None,None].to(rr.dtype);maps=[fmap(rr,j),fmap(weighted,j),fmap(ff,j),fmap(ff-rr,j)];hi=max(float(np.percentile(v,99)) for v in maps);hi=max(hi,1e-8);tiles=[]
            for title,m in zip(['RGB input','Weighted TIR','Actual fused','Actual fused - RGB'],maps):tiles.append(panel(boxes(heat(rgb,m,limits=(0,hi)),localgt,GT,'GT'),title,f'shared range [0,{hi:.3g}]',canvas=360))
            E(f'p{li+3}_fusion',mosaic(tiles,2),f'P{li+3} actual feature fusion',f'TIR weight={st[f"weight_p{li+3}"]:.4f}; mean |activation|')
        lb,ls,ldi=det_info(local[j],localgt,rgb.shape[:2],conf);E('local_detection',boxes(cb,lb,DET,'DET',ls),'Local detector before inverse mapping',f'detections={ldi["num_det"]}; display conf={conf:.2f}')
        overview(rp,folder/'99_key_overview.jpg',cols=4,thumb=320);key_paths.extend([v for v in rp if any(s in v.stem for s in ('rgb_crop','tir_three_hypotheses','hr_anchor_before_after','p3_global_probability','p3_coarse_blend','p2_fine_blend','final_blend','local_detection','p3_fusion'))]);roi_meta.append(dict(**st,origin=o,extent=z,anchor_before=a0,anchor_after=a,predicted_error=npf(p['selected_error'][0,j]),selected_center=npf(p['selected_center'][0,j]),tir_hypotheses=hyp_rows,scale_hypotheses=scales,scale_probability_mass=scale_mass,p2_hypothesis_centers=fc,p2_hypothesis_scales=fsc,p2_hypothesis_joint_mass=npf(fp.sum(1)),stages=stages,local_detection=ldi))
        if save_arrays:np.savez_compressed(folder/'maps.npz',p3_joint_prob=npf(prob),p2_joint_prob=npf(fp),p2_valid=fv,p2_centers=fc,association_prob=npf(p['tir_prob'][0,j]),anchor_prob=npf(g['anchor_heat'][j,0].sigmoid()),query_prob=npf(g['query_target'][j,0].sigmoid()),valid=vm)
    overview(key_paths,out/'99_key_overview.jpg',cols=4,thumb=320)
    gt_hit=di['gt_hit_iou50'];meta=dict(index=index,paired_geometry=bool(paired),rgb_path=str(batch.get('rgb_path',[''])[0]),tir_path=str(batch.get('tir_path',[''])[0]),gt_count=len(re),actual_detection=di,fusion_comparisons=comparisons,rois=roi_meta,diagnostics=net.diagnostics(batch,x),display_conf=conf,notes='Geometry IoU uses one-to-one pairs with RGB visibility >= min_visible; GT not used to select or align. Heatmaps are feature/response visualizations, not causal attributions. Intermediate warps are diagnostic; with square context, aligned images are pixel previews, actual TIR backbone input is separately saved. Fusion uses actual warped feature tensors.')
    dump(out/'metadata.json',meta);return meta

@torch.inference_mode()
def infer(net,batch,amp,compare):
    from engine.runtime import autocast_context
    # Strip GT to guarantee labels cannot enter the forward pass.
    blind={k:v for k,v in batch.items() if not any(s in k for s in ('bboxes','batch_idx','cls'))}
    dev=batch['rgb_img'].device
    with autocast_context(dev,amp):
        with capture_walk(net) as walk, capture_detector(net.detector) as cap:pred,x=net.predict(blind)
        cap['walk']=walk
        if 'tf' in cap:cap['tf_raw']=list(cap['tf'])
        if bool(x['p']['assisted'].any()):raise RuntimeError('Unexpected GT-assisted inference')
        if 'tir_aligned_features' in x:cap['tf']=x['tir_aligned_features']
        local=local_predictions(cap['raw'],net);comp={}
        if compare:
            rf,tf=cap['rf'],cap['tf'];plain=list(rf)
            for j in net.detector.fusion_indices:
                mask=F.interpolate(x['valid'],size=rf[j].shape[-2:],mode='area').to(rf[j].dtype);plain[j]=rf[j]+tf[j]*mask
            for name,feat in [('rgb_only',list(rf)),('plain_add',plain)]:
                alt=net.detector.forward_head(feat);comp[name]=merge_local(local_predictions(alt,net),batch,x['p'],net)
    return pred[0],x,cap,local,comp

def run(args):
    from aglp.runner import load_cfg
    from aglp.model import AGLP
    from datasets.rsdt_dataset import build_rsdt_dataset
    from engine.runtime import preprocess_batch,select_device,autocast_context
    # Only load trusted local training checkpoints (weights_only=False, as native runner).
    ck=torch.load(args.weights,map_location='cpu',weights_only=False)
    if ck.get('architecture')!='aglp_acri_alga_v2' or AGLP.architecture!='aglp_acri_alga_v2':raise ValueError('Requires installed AGLP V2 and V2 checkpoint')
    cfg=deepcopy(ck['config'])
    if args.cfg:
        given=load_cfg(args.cfg)
        for key in ('model','data','gradient'):
            if cfg.get(key)!=given.get(key):raise ValueError(f'Checkpoint/config mismatch: {key}')
    cfg['eval']['iou']=args.iou if args.iou is not None else cfg['eval']['iou'];cfg['eval']['max_det']=args.max_det if args.max_det is not None else cfg['eval']['max_det'];
    if args.conf<cfg['eval']['conf']:raise ValueError('Display confidence cannot be below checkpoint eval.conf')
    device=select_device(args.device);net=AGLP(cfg,pretrained=False).to(device);net.load_state_dict(ck['model'],strict=True);epoch=int(ck['epoch']);del ck;net.eval();net.set_epoch(epoch);print(f'[STRICT LOAD] epoch={epoch+1}; device={device}; checkpoint fusion schedule preserved',flush=True)
    d=cfg['data'];ds=build_rsdt_dataset(rgb_yaml=args.rgb or d['rgb'],tir_yaml=args.tir or d['tir'],split=args.split,rgb_high_imgsz=d['rgb_imgsz'],rgb_semantic_imgsz=d['rgb_semantic_imgsz'],tir_imgsz=d['tir_imgsz'],pair_mode=d['pair_mode'],augment=False,strict_pair=True)
    ids=[]
    if args.index is not None:ids.append(args.index)
    if args.indices:ids.extend(int(x) for tok in args.indices for x in tok.split(',') if x.strip())
    if not ids:
        if args.all:ids=list(range(len(ds)))
        elif args.random_n is not None:ids=random.Random(args.seed).sample(range(len(ds)),min(len(ds),args.random_n))
        elif args.only_problems:ids=list(range(min(len(ds),args.max_scan)))
        else:ids=list(range(min(len(ds),args.first_n)))
    ids=list(dict.fromkeys(ids));
    if any(i<0 or i>=len(ds) for i in ids):raise IndexError(f'Valid sample index range: 0..{len(ds)-1}')
    out=Path(args.output) if args.output else Path(args.weights).resolve().parent.parent/'formula_walkthrough_aglp'/args.split/(Path(args.weights).stem+f'_e{epoch+1:03d}');out.mkdir(parents=True,exist_ok=True)
    amp=bool(cfg['train']['amp']) if args.amp is None else args.amp;amp=amp and device.type=='cuda';rows=[];roi_rows=[];records=[];scanned=0
    for idx in ids:
        sample_data=ds[idx];batch=preprocess_batch(ds.collate_fn([sample_data]),device);scanned+=1
        with torch.inference_mode():
            pred,x,cap,local,comp=infer(net,batch,amp,not args.no_compare);st=geometry_stats(batch,x,net.min_visible);sg=edges(gt_for(batch,'rgb_semantic'));_,_,di=det_info(pred,sg,batch['rgb_semantic_img'].shape[-2:],args.conf)
            missed=di['gt_hit_iou50']<len(sg);uncovered=not any(s['eligible'] for s in st) if len(sg)==1 and len(gt_for(batch,'tir'))==1 else False;low_align=any(s['eligible'] and s['final_iou'] is not None and s['final_iou']<args.align_threshold for s in st);anchor_worse=any(s['anchor_delta_px'] is not None and s['anchor_delta_px']>0 for s in st)
            flags=[name for name,v in [('miss',missed),('uncovered',uncovered),('low-align',low_align),('anchor-worse',anchor_worse)] if v];
            if args.only_problems and (args.only_problems!='any' and args.only_problems not in flags or args.only_problems=='any' and not flags):continue
            stem=Path(str(sample_data.get('rgb_path',idx))).stem;stem=re.sub(r'[^\w.-]+','_',stem);folder=out/f'{idx:05d}_{stem}'
            meta=render_sample(idx,batch,pred,x,cap,local,comp,net,folder,args.canvas,args.conf,args.save_arrays);meta['flags']=flags;dump(folder/'metadata.json',meta);records.append(meta)
            make_walk_report(folder,batch,x,cap,meta,net,args.conf)
            rows.append(dict(index=idx,rgb_path=meta['rgb_path'],tir_path=meta['tir_path'],flags=';'.join(flags),gt_count=len(sg),det_count=di['num_det'],gt_hit_iou50=di['gt_hit_iou50'],best_gt_iou=max(di['best_gt_iou'],default=None),**{f'roi{j+1}_final_iou':s['final_iou'] for j,s in enumerate(st)},**{f'{name}_gt_hit_iou50':v['gt_hit_iou50'] for name,v in meta['fusion_comparisons'].items()}));roi_rows.extend(dict(index=idx,**s) for s in st)
            print(f'[OK] {idx}: flags={flags or ["none"]} | IoU={[fmt(s["final_iou"]) for s in st]} | {folder}',flush=True)
        del batch,pred,x,cap,local,comp
        if args.only_problems and len(records)>=args.first_n:break
    links=[]
    for fp in sorted(out.glob('*/00_逐步公式与图片.html')):
        links.append('<li><a href="'+html.escape(fp.relative_to(out).as_posix(),quote=True)+'">'+html.escape(fp.parent.name)+'</a></li>')
    (out/'00_样本导航.html').write_text('<!doctype html><meta charset="utf-8"><title>AGLP样本导航</title><style>body{font-family:sans-serif;max-width:900px;margin:40px auto;line-height:2}a{color:#245b85}</style><h1>AGLP逐步运行解析 · 样本导航</h1><p>点击进入每个样本的公式、图像及实际数值。</p><ul>'+''.join(links)+'</ul>',encoding='utf-8')
    dump(out/'summary.json',dict(weights=str(Path(args.weights).resolve()),epoch=epoch+1,split=args.split,amp=amp,scanned=scanned,saved=len(records),samples=records));csv_out(out/'samples.csv',rows);csv_out(out/'roi_metrics.csv',roi_rows);print(f'[DONE] scanned={scanned}, saved={len(records)} -> {out}',flush=True)

def parser():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--weights',required=True);p.add_argument('--cfg');p.add_argument('--split',choices=['train','val','test'],default='val');p.add_argument('--device',default='2');p.add_argument('--rgb');p.add_argument('--tir');p.add_argument('--index',type=int);p.add_argument('--indices',nargs='+');p.add_argument('--first-n',type=int,default=5);p.add_argument('--random-n',type=int);p.add_argument('--seed',type=int,default=0);p.add_argument('--all',action='store_true');p.add_argument('--canvas',type=int,default=640);p.add_argument('--conf',type=float,default=.25);p.add_argument('--iou',type=float);p.add_argument('--max-det',type=int);p.add_argument('--output');p.add_argument('--no-compare',action='store_true');p.add_argument('--save-arrays',action='store_true');p.add_argument('--only-problems',choices=['any','miss','uncovered','low-align','anchor-worse']);p.add_argument('--max-scan',type=int,default=100);p.add_argument('--align-threshold',type=float,default=.4);a=p.add_mutually_exclusive_group();a.add_argument('--amp',dest='amp',action='store_true');a.add_argument('--fp32',dest='amp',action='store_false');p.set_defaults(amp=None);return p
# ===== Formula-by-formula walkthrough additions =====
import html
import sys
import inspect
from collections import defaultdict

@contextmanager
def capture_walk(net):
    """Capture real Python locals from known AGLP functions, without changing
    any forward values. Only target functions are traced; no tensor replay.
    """
    cap={'acri':{},'proposal':{},'alga':{},'kernels':[], 'exchanges':[], 'layer_shapes':{}, 'layer_maps':{}}
    code_map={}
    specs=[(net.acri.forward,'acri',('keys','z','init')),
           (net.acri.proposals,'proposal',('raw','L','c','wh','err','ids','chosen','sel','score','centers','sides','orig','ext','base_s','extra','alt','allowed','cd','pd','sep','n_pool','match','mass_c','mass','inside')),
           (getattr(net.alga,'_forward_fp32',net.alga.forward),'alga',('rr','tt','rr2','tt2','corr','prior','centers','bases','scores','fine','pick','fprob','delta','rp','tp','mp','ref_input','features','scale','valid_ratio','use_fft','t_fft'))]
    # All Exchange instances share the same method code; append each real call.
    for layer in net.acri.exchange:
        for block in layer:
            specs.append((block.forward,'exchange',('q','delta','z')))
    append_line=None; alga_code=None
    for fn,name,fields in specs:
        code=fn.__func__.__code__ if hasattr(fn,'__func__') else fn.__code__
        code_map[code]=(name,fields)
        if name=='alga':
            alga_code=code
            try:
                lines,start=inspect.getsourcelines(fn)
                hits=[start+i for i,s in enumerate(lines) if 'L.append(sim)' in s]
                if len(hits)==1:append_line=hits[0]
            except (OSError,TypeError):pass
    def grab(obj):
        if torch.is_tensor(obj):return obj.detach()
        if isinstance(obj,(list,tuple)):return [grab(v) for v in obj]
        if isinstance(obj,(int,float,bool,str)):return obj
        return None
    def tracer(frame,event,arg):
        if event=='call':
            return tracer if frame.f_code in code_map else None
        if frame.f_code not in code_map:return None
        name,fields=code_map[frame.f_code];loc=frame.f_locals
        if frame.f_code==alga_code and event=='line' and frame.f_lineno==append_line:
            cap['kernels'].append({k:grab(loc[k]) for k in ('i','ker','weights','dot','norm','ratio','sim','q','support') if k in loc})
        if event=='return':
            captured={k:grab(loc[k]) for k in fields if k in loc}
            if name=='exchange':cap['exchanges'].append(captured)
            else:cap[name]=captured
        return tracer
    hooks=[]
    def shape(v):
        if torch.is_tensor(v):return list(v.shape)
        if isinstance(v,(list,tuple)):return [shape(z) for z in v]
        if isinstance(v,dict):return {str(k):shape(z) for k,z in v.items()}
        return type(v).__name__
    def layer_hook(name):
        def hook(m,args,out):
            cap['layer_shapes'][name]={'type':type(m).__name__,'input':shape(args),'output':shape(out)}
            if name.startswith(('global_rgb.','global_tir.','local_rgb.','local_tir.','local_neck.')) and torch.is_tensor(out) and out.ndim==4 and min(out.shape[-2:])>1:
                cap['layer_maps'][name]=out.detach().float().abs().mean(1)

        return hook
    # Capture actual backbone and ACRI/ALGA head shapes (no fabricated YOLO layers).
    for branch in ('global_rgb','global_tir'):
        for i,m in enumerate(getattr(net,branch,[])):hooks.append(m.register_forward_hook(layer_hook(f'{branch}.{i}')))
    for prefix,mod in [('acri',net.acri),('alga',net.alga)]:
        for name,m in mod.named_modules():
            if name and (not list(m.children()) or type(m).__name__=='Exchange'):
                hooks.append(m.register_forward_hook(layer_hook(prefix+'.'+name)))
    d=net.detector
    for i,m in enumerate(getattr(d,'model',[])):
        prefix='local_rgb' if i<getattr(d,'backbone_len',11) else 'local_neck'
        hooks.append(m.register_forward_hook(layer_hook(f'{prefix}.{i}')))
    for i,m in enumerate(getattr(d,'tir_backbone',[])):
        hooks.append(m.register_forward_hook(layer_hook(f'local_tir.{i}')))
    old=sys.gettrace()
    if old is not None:
        print('[WALK] Python trace already installed; skipping locals capture, report uses public outputs',flush=True)
    else:sys.settrace(tracer)
    try:yield cap
    finally:
        if old is None:sys.settrace(None)
        for h in hooks:h.remove()


def make_walk_report(out,batch,x,cap,meta,net,conf):
    """Offline HTML: equations rendered as SVG by local matplotlib mathtext;
    all image panels and metrics come from this sample's actual inference.
    """
    from matplotlib.mathtext import math_to_image
    from matplotlib.font_manager import FontProperties
    from matplotlib.colors import Normalize
    p,g=x['p'],x['g'];walk=cap.get('walk',{});ac=walk.get('acri',{});pr=walk.get('proposal',{});al=walk.get('alga',{});kernels=walk.get('kernels',[])
    cfg=net.cfg['model'];cc=cfg['acri'];gc=cfg['alga'];hw=batch['tir_img'].shape[-2:];td=np.asarray(hw[::-1]);rd=np.asarray(batch['rgb_img'].shape[-2:][::-1]);rs=tensor_bgr(batch['rgb_semantic_img'][0]);tir=tensor_bgr(batch['tir_img'][0]);rh=tensor_bgr(batch['rgb_img'][0]);k=p['origin'].shape[1]
    d=out/'walkthrough';d.mkdir(exist_ok=True);steps=[];formula_id=0
    def path_for(folder,slug):
        hits=sorted(folder.glob(f'[0-9]*_{slug}.jpg'));return hits[0] if hits else None
    def save(name,img):return write(d/(name+'.jpg'),img)
    def imset(folder,*pairs):return [(path_for(folder,slug),label) for slug,label in pairs]
    def equation(expr):
        nonlocal formula_id
        formula_id+=1;file=d/f'eq_{formula_id:03d}.svg'
        try:
            math_to_image('$'+expr+'$',str(file),prop=FontProperties(size=18),format='svg',dpi=180,color='#142e46')
            return '<img class="eq" src="'+file.relative_to(out).as_posix()+'" alt="'+html.escape(expr,quote=True)+'">'
        except Exception as exc:
            print('[WALK] equation fallback:',expr,type(exc).__name__)
            return '<pre class="eqtext">'+html.escape(expr)+'</pre>'
    def step(title,explain,eqs,imgs=(),values=(),note=''):
        steps.append((title,explain,eqs,[(path,label) for path,label in imgs if path is not None and Path(path).exists()],values,note))
    def vstr(v):
        if v is None:return '不适用 / 未捕获'
        if torch.is_tensor(v):v=npf(v)
        if isinstance(v,np.ndarray):return np.array2string(v,precision=4,separator=', ',suppress_small=True,max_line_width=1000)
        if isinstance(v,(float,np.floating)):return f'{float(v):.5f}'
        return str(v)
    def heat_panel(base,arr,title,sub='',lim=None,canvas=400):
        return panel(heat(base,arr,limits=lim),title,sub,canvas=canvas)
    def maponly(a,title,sub='',lim=None,canvas=400):
        z=npf(a).squeeze();lo,hi=lim if lim is not None else (float(np.nanmin(z)),float(np.nanmax(z)))
        z=np.nan_to_num(z);im=cv2.applyColorMap((np.clip((z-lo)/max(hi-lo,1e-12),0,1)*255).astype(np.uint8),cv2.COLORMAP_TURBO)
        im=cv2.resize(im,(canvas,canvas),interpolation=cv2.INTER_NEAREST)
        return panel(im,title,sub,canvas=canvas)
    def layer_montage(prefix,j=0):
        tiles=[]
        for name,value in walk.get('layer_maps',{}).items():
            if not name.startswith(prefix+'.') or j>=len(value):continue
            v=npf(value[j]);typ=walk['layer_shapes'][name]['type'];shape0=walk['layer_shapes'][name]['output']
            tiles.append(maponly(v,f'{name} {typ}',str(shape0),canvas=240))
        return save(f'layer_{prefix}_{j}',mosaic(tiles,4)) if tiles else None
    step('01 输入与独立全局骨干','高分辨率可见光保留给局部裁剪；全局语义分支只使用640输入。下面是本次推理真实输入（含letterbox填充）。',
         [r'F_R^g=B_R^g(I_R^{640}),\quad F_T^g=B_T^g(I_T^{640})'],
         imset(out,('rgb_high_gt','原生高分辨率RGB输入'),('rgb_semantic_gt','全局RGB语义输入'),('tir_gt','整幅TIR输入'))+[(layer_montage('global_rgb'),'全局RGB骨干逐层实际激活'),(layer_montage('global_tir'),'全局TIR骨干逐层实际激活')],
         [('RGB高分辨率张量',list(batch['rgb_img'].shape)),('RGB语义张量',list(batch['rgb_semantic_img'].shape)),('TIR张量',list(batch['tir_img'].shape))], 'GT仅用于推理后的评估与绘图，不参与候选选择。')
    key_imgs=[]
    if 'keys' in ac:
        for m,base,dbg in [(0,rs,x['ro']),(1,tir,x['to'])]:
            a=base.copy();keyids=npf(ac['keys'][m][0]).astype(int);coords=npf(dbg['grid'][0])[keyids];half=min(int(cc['tokens']),len(coords))//2
            for i,c in enumerate(coords):
                pos=point(a,c);cv2.circle(a,pos,4,(255,200,30) if i<half else (30,220,255),-1,cv2.LINE_AA)
            key_imgs.append((save(f'02_keys_{m}',panel(a,('RGB' if m==0 else 'TIR')+' actual sparse keys',f'{len(coords)} slots; cyan=peak, yellow=stratified',canvas=640)),('RGB' if m==0 else 'TIR')+'实际稀疏键位置'))
    step('02 ACRI：通道投影与稀疏令牌选择','先用1×1卷积、分组归一化和SiLU得到令牌；初始目标响应选择对侧键值位置。保留所有有效空间查询，而不是只查询Top-2。',
         [r'Z_m=\mathrm{Flatten}(\phi_m(F_m^g))+\mathrm{PE}(x,y)',r'A_m^0=\sigma(\mathrm{Conv}_{1\times1}(\phi_m(F_m^g)))'],
         imset(out,('rgb_initial','RGB初始目标响应'),('tir_initial','TIR初始目标响应'))+key_imgs,
         [('令牌维度',cc['dim']),('每模态键值槽位',cc['tokens']),('RGB P3空间网格',x['ro']['hw'])], '键值槽位可能重复；点图显示实际索引，不是人为挑选的热点。')
    exchange_imgs=[]
    for i,rec in enumerate(walk.get('exchanges',[])):
        if not all(key in rec for key in ('q','delta','z')):continue
        base=rs if i%2==0 else tir;dbg=x['ro'] if i%2==0 else x['to'];hh,ww=dbg['hw']
        a=npf(rec['delta'][0].abs().mean(-1)).reshape(hh,ww);b=npf((rec['z'][0]-rec['q'][0]).abs().mean(-1)).reshape(hh,ww);hi=max(float(a.max()),float(b.max()),1e-8)
        im=mosaic([heat_panel(base,a,'Attention output delta',lim=(0,hi),canvas=300),heat_panel(base,b,'Gated residual z - q',lim=(0,hi),canvas=300)],2)
        exchange_imgs.append((save(f'03_exchange_{i}',im),f'第{i//2+1}层'+('RGB' if i%2==0 else 'TIR')+'实际注意力输出与门控残差（同一色阶）'))
    step('03 ACRI：双向语义交互与密集预测','RGB查询TIR的稀疏令牌，TIR查询RGB的稀疏令牌；门控残差和前馈网络增强各自语义特征。预测头为每个位置输出8维参数。',
         [r'\Delta Z_R=\mathrm{MHA}(\mathrm{LN}(Z_R),K_T,V_T)',r'\widetilde Z_R=Z_R+\sigma(W[Z_R,\Delta Z_R])\odot\Delta Z_R',r'Z_R^+=\widetilde Z_R+\mathrm{FFN}(\widetilde Z_R)',r'\theta_i=(\ell_i,\delta x_i,\delta y_i,\ell_{w,i},\ell_{h,i},e_{x,i},e_{y,i},\ell_{q,i})',r'c_i=\mathrm{clip}(g_i+1.5\tanh(\delta_i)/[W,H],0,1)',r'(w_i,h_i)=\mathrm{clip}(\exp(\mathrm{clip}(\ell_{wh,i},-8,1)),1/640,0.95)',r'\sigma_i=0.30\,\mathrm{sigmoid}(e_i)+0.001'],
         imset(out,('rgb_initial','RGB交互前'),('rgb_logit','RGB交互后'),('tir_initial','TIR交互前'),('tir_logit','TIR交互后'),('rgb_quality','RGB质量预测'),('tir_quality','TIR质量预测'))+exchange_imgs,
         [('注意力头数',cc['heads']),('交互层数',cc['layers']),('RGB响应峰值（交互前）',scalar(x['ro']['initial'].sigmoid().max())),('RGB响应峰值（交互后）',scalar(x['ro']['logit'].sigmoid().max()))], '热力图显示实际预测概率；注意力输出图为通道平均绝对值，不是注意力权重或因果归因。')
    dense=[]
    if 'wh' in pr and 'err' in pr and 'L' in pr:
        for name,arr,label in [('wh',(pr['wh'][0]*torch.as_tensor(rd,device=pr['wh'].device)).amax(-1),'预测目标最大边长（高分辨率像素）'),('err',(pr['err'][0]*torch.as_tensor(rd,device=pr['err'].device)).amax(-1),'预测最大定位误差（高分辨率像素）'),('range',pr['L'][0],'基础裁剪边长（像素）')]:
            aa=npf(arr).reshape(x['ro']['hw']);dense.append((save('04_'+name,heat_panel(rs,aa,name,f'min={aa.min():.2f}; max={aa.max():.2f}')),label))
    vals=[]
    for j in range(k):
        idx=int(p['selected_index'][0,j]) if 'selected_index' in p else None
        if idx is not None and 'raw' in pr:vals.extend([(f'ROI{j+1} 原始范围 Lraw (px)',scalar(pr['raw'][0,idx])),(f'ROI{j+1} 平滑基础范围 (px)',scalar(pr['L'][0,idx]))])
        vals.extend([(f'ROI{j+1} 实际边长 (px)',meta['rois'][j]['rgb_side_px']),(f'ROI{j+1} GT面积覆盖比例',meta['rois'][j]['rgb_coverage'])])
    step('04 ACRI：不确定性驱动的自适应裁剪范围','将语义图上的宽高、误差预测转换到高分辨率letterbox坐标。目标越大或定位不确定性越高，基础范围越大；平滑限幅约束最小和最大边长。最终第二候选还可能使用恢复型扩大范围。',
         [r'S_i=\sigma(\ell_i)\sigma(\ell_{q,i})',r'L_{raw}=c\max(w,h)+2m\max(e_x,e_y)+2b',r'L=L_{min}+T[\mathrm{softplus}((L_{raw}-L_{min})/T)-\mathrm{softplus}((L_{raw}-L_{max})/T)]'],
         imset(out,('rgb_ranking','目标响应×质量评分'))+dense, [('context / uncertainty_margin / margin_px',[cc['context'],cc['uncertainty_margin'],cc['margin_px']]),('边长范围',[cc['min_crop'],cc['max_crop']]),('平滑温度',cc['range_softness'])]+vals)
    cand=[];cvals=[]
    if all(key in pr for key in ('orig','ext','sel','alt','extra','base_s','n_pool')):
        im=rh.copy();sel=npf(pr['sel'][0]).astype(int);orig=npf(pr['orig'][0]);ext=npf(pr['ext'][0]);scores=npf(pr['alt'][0]);ids=np.argsort(scores)[-8:][::-1]
        for j in ids:
            if scores[j]>-9999:im=boxes(im,[rect(orig[j],ext[j])],(160,160,160),'')
        for j,i in enumerate(sel):im=boxes(im,[rect(orig[i],ext[i])],ROI_COLORS[j],f'ROI{j+1}')
        cand.append((save('05_candidate_pool',panel(im,'Actual candidate windows','gray: top allowed alternatives; colored: selected',canvas=640)),'实际候选池与最终选框'))
        for j,i in enumerate(sel):
            cvals.extend([(f'ROI{j+1} 候选池索引',int(i)),(f'ROI{j+1} 是否恢复型扩大区域',bool(i>=pr['n_pool'])),(f'ROI{j+1} 基础候选分',scalar(pr['base_s'][0,i%pr['n_pool']])),(f'ROI{j+1} 新增响应质量 ΔM',scalar(pr['extra'][0,i]))])
            if j==1:cvals.append(('ROI2 最终互补评分',scalar(pr['alt'][0,i])))
        if 'sep' in pr:cvals.append(('中心分离阈值(px)',npf(pr['sep'][0])))
    deq=[r'i_1=\arg\max_i S_i',r'S_2(i)=S_i+\lambda_c\Delta M_i+\lambda_d(1-e^{-d_i^2/(2d_{min}^2)})+b_i',r'd_{min}=\max(d_0,\rho L_1)',r'I_{R,k}(u)=I_R^{HR}(o_k+z_k\odot u)'] if cc.get('center_diversity') else [r'i_1=\arg\max_i S_i',r'S_2(i)=S_i+\lambda_c\Delta M_i+b_i',r'I_{R,k}(u)=I_R^{HR}(o_k+z_k\odot u)']
    step('05 ACRI：互补Top-2与高分辨率局部采样','第一候选取基础评分最高的区域，第二候选考虑新增目标响应质量和恢复型候选奖励；SquareDiverse还检查候选索引、预测中心与实际裁剪中心。实际ROI坐标再用于高分辨率采样。',deq,imset(out,('rgb_top2_rois','实际RGB Top-2'))+cand+[(path_for(out/f'ROI_{j+1:02d}','rgb_crop'),f'ROI{j+1} 实际局部网络输入') for j in range(k)],cvals,'第二候选的互补分不等于最终检测置信度。')
    for j in range(k):
        folder=out/f'ROI_{j+1:02d}';st=meta['rois'][j];rgb=tensor_bgr(x['rgb'][j]);a=npf(g['anchor'][j]);c3=npf(g['coarse_center'][j]);c2=npf(g['p2_center'][j]);cf=npf(g['center'][j]);sf=npf(g['scale'][j]);coarse=npf(g['coarse_scale'][j]);fine=npf(g['p2_scale'][j]);pre=f'ROI{j+1}'
        step(f'06.{j+1} {pre}：跨模态关联先验','选中RGB候选的描述子与全图TIR描述子匹配，结合TIR目标响应与质量得到概率；三个空间峰值提供中心及尺度先验。此时尚未进行TIR硬裁剪。',
             [r'A_{ij}=D_R(i)^TD_T(j)/0.15+\log p_T(j)+0.5\log q_T(j)',r'P_T(j\mid i)=\mathrm{softmax}_j(A_{ij})',r's_j^0=z_R\odot w_{T,j}/w_R'],
             imset(folder,('rgb_candidate_error','RGB中心、不确定性、裁剪框'),('tir_association_probability','TIR关联概率'),('tir_three_hypotheses','ACRI语义关联假设')),
             [('关联中心 (TIR像素)',npf(p['tir_center'][0,j])*td),('三个关联概率',p['hyp_prob'][0,j]),('各关联尺度',p['hyp_scale'][0,j]),('融合后的初始尺度先验',p['prior'][0,j])])
        # Show actual weighted kernels, not hypothetical rectangular crops.
        ker_imgs=[]
        for m,dct in enumerate(kernels):
            if 'ker' not in dct or 'weights' not in dct:continue
            ww=npf(dct['weights'][j,0]);kk=npf(dct['ker'][j].abs().mean(0));ker_imgs.append(panel(mosaic([maponly(ww,'Weight',f'max={ww.max():.3g}',canvas=180),maponly(kk,'|Query| mean',f'max={kk.max():.3g}',canvas=180)],2),f'Scale {m+1}',f'kernel {ww.shape[0]}x{ww.shape[1]}',canvas=360))
        kim=[]
        if ker_imgs:kim=[(save(f'07_{j}_kernels',mosaic(ker_imgs,3)),'实际九尺度查询核及加权掩码')]
        step(f'07.{j+1} {pre}：ALGA参考锚点与目标加权模板','用ACRI参考锚点在RGB局部特征上按不同横纵尺度采样。模板以TIR特征单元为偏移单位。HR锚点热力图仍用于P2模板加权；是否使用其坐标修正取决于当前源码。',
             [r'a_R=\mathrm{clip}((c_R-o_R)/z_R,0.01,0.99)',r'q_s(v)=a_R+v/([W_T,H_T]\odot s)',r'W_s(v)=G(v)M_s(v)[0.15+0.85p_R(q_s(v))]',r'Q_s(v)=W_s(v)\mathrm{Norm}(F_R(q_s(v)))'],
             imset(folder,('hr_anchor_before_after','实际参考锚点'),('hr_anchor_response','HR锚点响应'),('p3_query_targetness','P3模板目标响应'))+kim,
             [('a_R (局部归一化)',a),('锚点变化量',npf(g['anchor'][j]-g['anchor0'][j])),('P3模板边长',2*gc['kernel_radius']+1),('九尺度实际数值',g['scales'][j])], '锚点前后相等说明本次前向没有使用坐标精修；不能仅凭热力图判断实际锚点。')
        match_imgs=[]
        if all(key in al for key in ('corr','prior')):
            # Select actual P3 winning scale, show same scale for raw / prior / final.
            lg=g['logits'][j].float();m=int(lg.flatten().argmax())//(lg.shape[-2]*lg.shape[-1]);valid=npf(g['valid'][j,0]).astype(bool);raw=npf(al['corr'][j,m]);prior=npf(al['prior'][j,m]);log=npf(lg[m]);
            # Distinct maps have distinct units; annotate min/max, no shared colorbar.
            ims=[]
            for name,arr in [('Raw correlation',raw),('Log prior',np.log(np.maximum(prior,1e-12))*gc['prior_weight']),('Final logit',log)]:
                good=arr[valid];lo=float(good.min()) if len(good) else 0.;hi=float(good.max()) if len(good) else 1.;mapi=np.where(valid,arr,lo);im=heat(tir,mapi,limits=(lo,hi));im=marker(im,c3,WHITE,'decoded P3');ims.append(panel(im,name,f'valid range {lo:.3g}..{hi:.3g}',canvas=400))
            match_imgs=[(save(f'08_{j}_raw_prior_final',mosaic(ims,3)),'同一实际胜出尺度：原始相关性、先验项、最终匹配logit')]
            if m<len(kernels):
                rec=kernels[m]
                if 'dot' in rec and 'norm' in rec:
                    match_imgs.append((save(f'08_{j}_dot_norm',mosaic([maponly(rec['dot'][j],'Correlation numerator D',canvas=350),maponly(rec['norm'][j],'Valid weight sum N',canvas=350)],2)),'实际相关性分子及有效权重分母（独立色阶）'))
                if gc.get('use_fft') and al.get('t_fft') and 'ker' in rec:
                    spec,fftshape,_,_=al['t_fft'];fftshape=tuple(int(a) for a in fftshape)
                    qspec=torch.fft.rfft2(rec['ker'][j].float(),s=fftshape)
                    # Magnitudes of actual cached TIR FFT and recomputed kernel FFT;
                    # log magnitude visualization only, not phase correlation.
                    fm=[torch.log1p(spec[j].abs().mean(0)),torch.log1p(qspec.abs().mean(0)),torch.log1p((spec[j]*qspec.conj()).sum(0).abs())]
                    match_imgs.append((save(f'08_{j}_fft_spectra',mosaic([maponly(v,t,canvas=280) for v,t in zip(fm,['TIR spectrum','Query spectrum','Conjugate product sum'])],3)),'实际FFT频谱与共轭乘积幅度（对数显示，非相位相关）'))
        step(f'08.{j+1} {pre}：P3全图位置—尺度粗匹配','FFT计算与空间域分组卷积具有相同的线性相关含义；对有效区域归一化后加入边界惩罚和ACRI先验。保留空间分离的匹配假设，在各自邻域进行概率解码。',
             [r'D_s=\mathcal{F}^{-1}(\sum_c\overline{\mathcal{F}(Q_{s,c})}\mathcal{F}(T_c))' if gc.get('use_fft') else r'D_s(x)=\sum_{c,v}Q_{s,c}(v)T_c(x+v)',r'N_s=W_s\star M_T',r'C_s=D_s/\max(N_s,10^{-4})-\beta[1-N_s/\sum_vW_s(v)]_+',r'\ell_s=C_s/\tau+\lambda_p\log P_s',r'P(s,x,y)=\mathrm{softmax}_{s,x,y}(\ell_s)',r'a_h=\sum_{s,x,y}P_h(s,x,y)g(x,y)',r's_h=\exp(\sum_{s,x,y}P_h(s,x,y)\log s)'],
             match_imgs+[(folder/'90_p3_nine_scale_probability.jpg','九尺度联合概率图')]+imset(folder,('p3_global_probability','边缘化全局概率与实际解码中心'),('p3_coarse_tir_window','粗匹配几何范围'),('p3_coarse_blend','粗匹配对齐预览')),
             [('FFT开关',gc.get('use_fft',False)),('相关性体积',list(g['logits'][j].shape)),('实际粗匹配中心(px)',c3*td),('粗匹配尺度',coarse),('条件对齐IoU',st['coarse_iou'])], '不同图的颜色量纲不同；九尺度概率图共享色阶；P3热图是尺度边缘化结果，最亮点不一定是最终选择的中心。')
        more=[]
        if 'pick' in al and 'fprob' in al:
            pick=int(al['pick'][j]);pv=npf(al['fprob'][j]);s=round(math.sqrt(len(pv)));more=[(save(f'09_{j}_conditional_p2',maponly(pv.reshape(s,s),'Selected P2 mode: conditional probability',f'mode={pick+1}; sum={pv.sum():.4f}',lim=(0,float(pv.max())))), '真正用于坐标Softmax解码的被选假设条件概率')]
        else:pick=int(g['fine_logits'][j].flatten().argmax())//g['fine_logits'].shape[-1]
        step(f'09.{j+1} {pre}：P2局部细匹配与假设重排序','对每个P3假设进行P2局部网格搜索；联合粗匹配评分与细匹配相关性，选择一个假设，再仅在该假设内部进行概率加权坐标解码。',
             [r'C_{h,l}^{P2}=\frac{\sum_{c,v}Q_{h,c}(v)T_c(x_{h,l}+v)W_h(v)}{\max(\sum_v M_T(x_{h,l}+v)W_h(v),10^{-4})}',r'\ell_{h,l}^{P2}=\ell_h^{P3}+\lambda_f C_{h,l}^{P2}/\tau',r'h^*=\lfloor\arg\max_{h,l}\ell_{h,l}^{P2}/L\rfloor',r'\bar a_T=\sum_l\mathrm{softmax}_l(\ell_{h^*,l}^{P2})x_{h^*,l}',r'\bar s=s_{h^*}'],
             [(folder/'91_p2_local_hypotheses.jpg','各假设联合概率（共享色阶）')]+imset(folder,('p2_search_global','真实搜索网格在TIR中的位置'),('p2_fine_blend','P2细匹配对齐预览'))+more,
             [('P3假设数量',int(g['fine_logits'].shape[1])),('每假设位置数',int(g['fine_logits'].shape[-1])),('实际选中假设',pick+1),('P2中心(px)',c2*td),('P2尺度',fine),('P2条件IoU',st['p2_iou'])], 'L为每个假设的离散位置数。P2的搜索窗口和查询核是不同参数。')
        refimgs=[]
        if 'rp' in al and 'tp' in al and 'mp' in al:
            rp=npf(al['rp'][j].abs().mean(0));tp=npf(al['tp'][j].abs().mean(0));diff=npf((al['rp'][j]-al['tp'][j]).abs().mean(0));mp=npf(al['mp'][j,0]);hi=max(rp.max(),tp.max(),diff.max(),1e-8)
            refimgs=[(save(f'10_{j}_refine_input',mosaic([maponly(v,t,lim=(0,hi) if ii<3 else (0,1),canvas=260) for ii,(v,t) in enumerate([(rp,'RGB patch'),(tp,'TIR patch'),(diff,'Absolute difference'),(mp,'Targetness')])],2)),'残差精修网络实际输入特征的通道聚合')]
        step(f'10.{j+1} {pre}：连续中心与尺度残差精修','拼接同一几何局部支持域内RGB、TIR、绝对差值和目标响应。回归四个残差，中心经tanh限幅、尺度在对数空间修正。',
             [r'X=[F_R,F_T,|F_R-F_T|,M_R]',r'(\delta_c,\delta_s)=\mathrm{MLP}(\mathrm{Pool}(\mathrm{Conv}(X)))',r'a_T=\mathrm{clip}(\bar a_T+\Delta_{max}\tanh(\delta_c)/640,0,1)',r's=\mathrm{clip}(\bar s\odot\exp(\gamma_s\tanh(\delta_s)),0.015,1.8)'],
             refimgs+imset(folder,('p2_fine_blend','残差前'),('final_blend','残差后'),('final_tir_window','最终几何足迹')),
             [('实际4维回归输出',al['delta'][j] if 'delta' in al else None),('单轴最大残差(px)',gc['max_center_px']),('实际中心位移(px)',(cf-c2)*td),('尺度倍率',sf/fine),('最终锚点(px)',cf*td),('最终尺度',sf),('最终条件IoU',st['final_iou'])], '图像叠加只是几何诊断预览；实际模型在正方形TIR采集之后对特征重采样。')
        step(f'11.{j+1} {pre}：TIR正方形采集与多尺度特征重采样','最终几何足迹与真实采集框并不等价。正方形采集包含原足迹，再在其局部特征坐标中计算内部采样网格；实际融合使用重采样后的特征。',
             [r'q(u)=a_T+s\odot(u-a_R)',r'o_{geo}=a_T-s\odot a_R',r'L_T=\max(s_xW_T,s_yH_T)',r'v(u)=(q(u)-o_T)/z_T',r'\widehat F_T^l(u)=\mathrm{Sample}(F_T^l,v(u))'],
             imset(out,('tir_final_rois','整图实际TIR采集区域'))+imset(folder,('final_tir_window','最终几何足迹（可能是矩形）'),('tir_square_backbone_input','实际TIR骨干输入'),('final_aligned','像素级几何预览'),('valid_sampling_mask','实际有效采样掩码')),
             [('几何足迹起点(px)',(cf-a*sf)*td),('几何足迹宽高(px)',sf*td),('采集起点(px)',npf(x['tir_origin'][j])*td if 'tir_origin' in x else None),('采集宽高(px)',npf(x['tir_extent'][j])*td if 'tir_extent' in x else None),('有效采样比例',st['tir_valid'])], 'ROI2若满足去重复触发条件，正方形会额外扩大并偏移；上述L_T是补偿前最小包围正方形边长。')
        fusion=[]
        if 'tf_raw' in cap:
            for li,idx in enumerate(net.detector.fusion_indices):
                before=fmap(cap['tf_raw'][idx],j);after=fmap(cap['tf'][idx],j);hi=max(float(np.percentile(before,99)),float(np.percentile(after,99)),1e-8)
                fusion.append((save(f'12_{j}_p{li+3}_warp',mosaic([maponly(before,'Before feature warp',lim=(0,hi),canvas=280),maponly(after,'After feature warp',lim=(0,hi),canvas=280)],2)),f'P{li+3} 实际TIR特征重采样前后'))
        step(f'12.{j+1} {pre}：几何可靠性控制的多尺度融合','几何质量与特征统计进入轻量门控，每个ROI在P3/P4/P5分别获得标量TIR权重；有效采样掩码抑制越界及无效区域。',
             [r'Q_g=\sigma(\mathrm{MLP}_{8\to32\to1}(v_g))',r'\epsilon_l=0.35\tanh(\mathrm{MLP}_l(v_l))',r'w_l=1-r+r[0.1+0.9\mathrm{clip}(Q_g+\epsilon_l,0,1)]',r'F_l=F_R^l+w_lM_l\odot\widehat F_T^l'],
             [(layer_montage('local_rgb',j),'局部RGB骨干逐层实际激活'),(layer_montage('local_tir',j),'局部TIR骨干逐层实际激活'),(layer_montage('local_neck',j),'共享检测颈部逐层实际激活')]+fusion+imset(folder,('p3_fusion','P3实际融合'),('p4_fusion','P4实际融合'),('p5_fusion','P5实际融合'),('local_detection','局部检测结果')),
             [('几何质量预测',st['quality']),('8维质量输入',al['features'][j] if 'features' in al else None),('P3 / P4 / P5实际权重',x['weights'][j]),('局部检测',st['local_detection'])], '激活图为通道平均绝对值，不是目标概率。融合图中同一尺度共享色阶。')
    step('13 局部检测框反映射与跨ROI去重','两个ROI使用同一局部检测网络；将局部框映射回高分辨率坐标，再转换到RGB语义letterbox坐标，最终跨ROI执行NMS。',
         [r'b^{HR}=o_R+z_R\odot b^{local}/L_{in}',r'b^{sem}=\mathrm{HighToSem}(b^{HR})',r'\mathcal{D}=\mathrm{NMS}(\mathcal{D}_1\cup\mathcal{D}_2)'],
         [(path_for(out/f'ROI_{j+1:02d}','local_detection'),f'ROI{j+1} 局部检测') for j in range(k)]+imset(out,('prediction_vs_gt','最终检测与GT'))+([(out/'98_fusion_detection_compare.jpg','同一权重下RGB-only / 普通Add / 实际融合的推理干预')] if (out/'98_fusion_detection_compare.jpg').exists() else []),
         [('显示置信度',conf),('跨ROI NMS阈值',net.cfg['eval']['crop_nms_iou']),('最终检测结果',meta['actual_detection'])], '单张图片的置信度不是AP；消融式推理干预不能替代重新训练后的正式消融。')
    step('14 训练目标与实际配置','以下是checkpoint配置对应的总体联合优化目标。当前报告在eval模式下执行，不计算训练损失，不使用GT辅助候选。',
         [r'\mathcal{L}=\lambda_d\mathcal{L}_{det}+\lambda_p\mathcal{L}_{ACRI}+\lambda_a\eta\mathcal{L}_{ALGA}',r'\eta=\min(1,(e+1)/E_{warmup})',r'\mathrm{GS}(x,\gamma)=\mathrm{sg}(x)+\gamma(x-\mathrm{sg}(x))'],[],[('实际loss配置',net.cfg['loss']),('实际gradient配置',net.cfg['gradient']),('对齐预热轮数',net.cfg['train']['align_warmup']),('本次GT辅助',bool(p['assisted'].any()))])
    dump(d/'layer_shapes.json',walk.get('layer_shapes',{}));dump(d/'trace_keys.json',{name:list(walk.get(name,{})) for name in ('acri','proposal','alga')});dump(d/'effective_config.json',net.cfg)
    # Save intermediate numerical evidence, including actual FFT numerator and denominator.
    arrays={}
    for name,obj in [('acri',ac),('proposal',pr),('alga',al)]:
        for key,value in obj.items():
            if torch.is_tensor(value) and key not in ('rr','tt','rr2','tt2'):arrays[f'{name}_{key}']=npf(value)
    for i,rec in enumerate(kernels):
        for key,value in rec.items():
            if torch.is_tensor(value):arrays[f'kernel_{i}_{key}']=npf(value)
    np.savez_compressed(d/'actual_intermediates.npz',**arrays)
    # Source-level layer table uses actual hook output shapes, not assumed modules.
    rows=''.join('<tr><td>'+html.escape(n)+'</td><td>'+html.escape(str(v['type']))+'</td><td>'+html.escape(str(v['output']))+'</td></tr>' for n,v in walk.get('layer_shapes',{}).items())
    nav=''.join(f'<a href="#s{i}">{html.escape(s[0])}</a>' for i,s in enumerate(steps,1))
    content=[]
    for i,(title,desc,eqs,images,values,note) in enumerate(steps,1):
        pictures=''.join('<figure><a href="'+Path(path).relative_to(out).as_posix()+'"><img loading="lazy" src="'+Path(path).relative_to(out).as_posix()+'"></a><figcaption>'+html.escape(label)+'</figcaption></figure>' for path,label in images)
        table=''.join('<tr><th>'+html.escape(str(name))+'</th><td>'+html.escape(vstr(value))+'</td></tr>' for name,value in values)
        content.append(f'<section id="s{i}"><h2>{html.escape(title)}</h2><p>{html.escape(desc)}</p><div class="equations">'+''.join(equation(e) for e in eqs)+f'</div><div class="pictures">{pictures}</div><table>{table}</table><p class="note">{html.escape(note)}</p></section>')
    css='''body{font-family:"Microsoft YaHei","Noto Sans CJK SC",Arial,sans-serif;color:#142e46;background:#f1f5f8;margin:0}main{max-width:1320px;margin:auto;padding:28px}h1{font-size:30px;margin-bottom:8px}h2{font-size:22px;border-bottom:1px solid #d6e0e9;padding-bottom:10px}p{line-height:1.75}nav{display:flex;flex-wrap:wrap;gap:8px}nav a{padding:7px 10px;background:#e4edf4;color:#244a68;text-decoration:none;border-radius:4px}section{background:white;border:1px solid #d8e2eb;border-radius:8px;padding:22px;margin:18px 0;break-inside:avoid}.equations{background:#f6f9fc;padding:12px;display:flex;flex-direction:column;align-items:flex-start;gap:10px;overflow:auto}.eq{max-width:100%;height:auto}.eqtext{white-space:pre-wrap}.pictures{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px;margin:16px 0}figure{margin:0}figure img{width:100%;object-fit:contain;max-height:900px;background:#f0f3f5}figcaption{font-size:14px;padding:7px 0;color:#3c566c}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:8px;border-bottom:1px solid #e1e8ee;overflow-wrap:anywhere;white-space:pre-wrap}th{width:32%;color:#385771}.note{font-size:13px;color:#516779}a{color:#24619b}details{background:white;padding:18px} @media print{body{background:white}nav{display:none}main{padding:0}section{break-inside:auto}}'''
    banner=f"样本 {meta['index']} · {meta['rgb_path']} · FFT={gc.get('use_fft',False)} · P3核={2*gc['kernel_radius']+1} · P2窗口={2*gc['p2_radius']+1} · P3假设={gc['hypotheses']}"
    (out/'00_逐步公式与图片.html').write_text('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>AGLP逐步运行解析</title><style>'+css+'</style></head><body><main><h1>AGLP · 逐步运行解析</h1><p>'+html.escape(banner)+'</p><p>所有图像来自当前样本真实前向或明确标注的几何诊断预览。可点击图像查看原图。公式为对应源码计算，具体参数见各步骤及配置。</p><nav>'+nav+'</nav>'+''.join(content)+'<details><summary>实际网络层类型及输出张量尺寸</summary><table><tr><th>模块</th><th>类型</th><th>输出</th></tr>'+rows+'</table></details><p><a href="metadata.json">样本数值</a> · <a href="walkthrough/layer_shapes.json">层尺寸JSON</a> · <a href="walkthrough/effective_config.json">实际配置</a> · <a href="walkthrough/actual_intermediates.npz">实际中间数组</a></p></main></body></html>',encoding='utf-8')
    md=['# AGLP逐步运行解析',banner,'公式可直接复制；图片均为当前样本输出。']
    for title,desc,eqs,images,values,note in steps:
        md.extend(['\n## '+title,desc])
        for expr in eqs:md.extend(['$$',expr,'$$'])
        for path,label in images:md.append(f'![{label}]({Path(path).relative_to(out).as_posix()})')
        for name,value in values:md.append(f'- {name}: {vstr(value)}')
        if note:md.append(note)
    (out/'01_公式讲解与图片索引.md').write_text('\n\n'.join(md),encoding='utf-8')
    print('[WALKTHROUGH]',out/'00_逐步公式与图片.html',flush=True)

if __name__=='__main__':
    a=parser().parse_args()
    if a.first_n<1 or a.max_scan<1 or a.canvas<256 or (a.random_n is not None and a.random_n<1) or not 0<=a.conf<=1:raise ValueError('Invalid sample count, canvas or confidence')
    run(a)
