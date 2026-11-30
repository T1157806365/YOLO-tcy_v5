#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AGLP V2 full-chain visualization. Run at YOLO-tcy_v5 root.
No training source edits, no legacy ROI patch, no FFT. GT is used only after inference.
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
ROI_COLORS=[(255,200,30),(30,220,255)]; PEAK_COLORS=[(255,200,30),(30,220,255),(255,100,230)]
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
        E('tir_three_hypotheses',hyp,'ACRI TIR multi-peak hypotheses','3 independent soft priors; no hard TIR pre-crop')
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
        fine_global=marker(fine_global,c2,WHITE,'decoded P2');E('p2_search_global',fine_global,'P2 search windows on full TIR','3 bounded neighborhoods, not full-frame P2 search')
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
        with capture_detector(net.detector) as cap:pred,x=net.predict(blind)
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
    out=Path(args.output) if args.output else Path(args.weights).resolve().parent.parent/'internal_visualization_aglp_v2'/args.split/(Path(args.weights).stem+f'_e{epoch+1:03d}');out.mkdir(parents=True,exist_ok=True)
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
            rows.append(dict(index=idx,rgb_path=meta['rgb_path'],tir_path=meta['tir_path'],flags=';'.join(flags),gt_count=len(sg),det_count=di['num_det'],gt_hit_iou50=di['gt_hit_iou50'],best_gt_iou=max(di['best_gt_iou'],default=None),**{f'roi{j+1}_final_iou':s['final_iou'] for j,s in enumerate(st)},**{f'{name}_gt_hit_iou50':v['gt_hit_iou50'] for name,v in meta['fusion_comparisons'].items()}));roi_rows.extend(dict(index=idx,**s) for s in st)
            print(f'[OK] {idx}: flags={flags or ["none"]} | IoU={[fmt(s["final_iou"]) for s in st]} | {folder}',flush=True)
        del batch,pred,x,cap,local,comp
        if args.only_problems and len(records)>=args.first_n:break
    dump(out/'summary.json',dict(weights=str(Path(args.weights).resolve()),epoch=epoch+1,split=args.split,amp=amp,scanned=scanned,saved=len(records),samples=records));csv_out(out/'samples.csv',rows);csv_out(out/'roi_metrics.csv',roi_rows);print(f'[DONE] scanned={scanned}, saved={len(records)} -> {out}',flush=True)

def parser():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--weights',required=True);p.add_argument('--cfg');p.add_argument('--split',choices=['train','val','test'],default='val');p.add_argument('--device',default='2');p.add_argument('--rgb');p.add_argument('--tir');p.add_argument('--index',type=int);p.add_argument('--indices',nargs='+');p.add_argument('--first-n',type=int,default=5);p.add_argument('--random-n',type=int);p.add_argument('--seed',type=int,default=0);p.add_argument('--all',action='store_true');p.add_argument('--canvas',type=int,default=640);p.add_argument('--conf',type=float,default=.25);p.add_argument('--iou',type=float);p.add_argument('--max-det',type=int);p.add_argument('--output');p.add_argument('--no-compare',action='store_true');p.add_argument('--save-arrays',action='store_true');p.add_argument('--only-problems',choices=['any','miss','uncovered','low-align','anchor-worse']);p.add_argument('--max-scan',type=int,default=100);p.add_argument('--align-threshold',type=float,default=.4);a=p.add_mutually_exclusive_group();a.add_argument('--amp',dest='amp',action='store_true');a.add_argument('--fp32',dest='amp',action='store_false');p.set_defaults(amp=None);return p
if __name__=='__main__':
    a=parser().parse_args()
    if a.first_n<1 or a.max_scan<1 or a.canvas<256 or (a.random_n is not None and a.random_n<1) or not 0<=a.conf<=1:raise ValueError('Invalid sample count, canvas or confidence')
    run(a)
