#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CDGR GA-GTSR V2: exact geometry, explicit residual branches, three-way SR/detection comparison and synthetic reconstruction diagnostics.
Place in YOLO-tcy_v5 root. No training source/weights are changed.
GT is used after ROI selection for display and diagnostic measurements; synthetic SR uses a separate GT-centered reference patch, never detector input.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import math
from pathlib import Path
import cv2
import numpy as np
import torch

GT=(40,220,40); TGT=(0,160,255); AGT=(255,0,255); DET=(0,0,255)
ROI_COLORS=[(0,230,255),(255,180,30)]


def arr(x):
    return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def bgr(x):
    a=arr(x)
    if a.ndim==4:a=a[0]
    if a.shape[0]==1:a=np.repeat(a,3,axis=0)
    return cv2.cvtColor(np.uint8(np.round(np.clip(a[:3].transpose(1,2,0),0,1)*255)),cv2.COLOR_RGB2BGR)


def boxes(x,w,h):
    a=arr(x).reshape(-1,4)*np.array([w,h,w,h],np.float32)
    return np.concatenate([a[:,:2]-a[:,2:]/2,a[:,:2]+a[:,2:]/2],1)


def clip_boxes(b,w,h):
    b=np.asarray(b,np.float32).reshape(-1,4).copy()
    b[:,[0,2]]=np.clip(b[:,[0,2]],0,w-1);b[:,[1,3]]=np.clip(b[:,[1,3]],0,h-1)
    return b,(b[:,2]>b[:,0])&(b[:,3]>b[:,1])


def text(im,s,xy,color=(255,255,255),scale=.52):
    cv2.putText(im,s,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,(0,0,0),3,cv2.LINE_AA)
    cv2.putText(im,s,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)


def draw(im,b,color,label,scores=None):
    im=im.copy();h,w=im.shape[:2];bb,ok=clip_boxes(b,w,h)
    for i,box in enumerate(bb):
        if not ok[i]:continue
        x,y,x2,y2=np.round(box).astype(int);t=max(1,round(max(w,h)/650))
        cv2.rectangle(im,(x,y),(x2,y2),(0,0,0),t+2,cv2.LINE_AA)
        cv2.rectangle(im,(x,y),(x2,y2),color,t,cv2.LINE_AA)
        s=label if scores is None else f'{label} {float(scores[i]):.3f}'
        text(im,s,(max(1,min(w-95,x)),max(13,y-4)),color,.45 if w<=640 else .65)
    return im


def pred_boxes(p,conf):
    b=arr(p['bboxes']).reshape(-1,4);s=arr(p['conf']).reshape(-1);ok=s>=conf
    return b[ok],s[ok]


def detections(im,gt,p,conf):
    b,s=pred_boxes(p,conf);return draw(draw(im,gt,GT,'RGB GT'),b,DET,'DET',s)


def save(path,im):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(path),im):raise IOError(f'Cannot write {path}')


def panel(im,title,sub='',size=640,nearest=False):
    h,w=im.shape[:2];ratio=min(size/w,size/h);nh,nw=max(1,round(h*ratio)),max(1,round(w*ratio))
    out=np.full((size+62,size,3),18,np.uint8)
    out[62+(size-nh)//2:62+(size-nh)//2+nh,(size-nw)//2:(size-nw)//2+nw]=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_NEAREST if nearest else (cv2.INTER_AREA if ratio<1 else cv2.INTER_LINEAR))
    text(out,title,(10,24),scale=min(.60,(size-20)/max(cv2.getTextSize(title,cv2.FONT_HERSHEY_SIMPLEX,1,1)[0][0],1)));text(out,sub,(10,47),scale=min(.44,(size-20)/max(cv2.getTextSize(sub,cv2.FONT_HERSHEY_SIMPLEX,1,1)[0][0],1)))
    return out


def grid(panels,cols):
    n=len(panels);a=list(panels);a += [np.full_like(a[0],18)]*((-n)%cols)
    return np.vstack([np.hstack(a[i:i+cols]) for i in range(0,len(a),cols)])


def heat(a,lo=0.,hi=None,hw=None):
    a=np.nan_to_num(np.asarray(a,np.float32));hi=float(np.percentile(a,99)) if hi is None else hi
    v=np.uint8(np.clip((a-lo)/max(hi-lo,1e-12),0,1)*255)
    if hw is not None:v=cv2.resize(v,(hw[1],hw[0]),interpolation=cv2.INTER_LINEAR)
    return cv2.applyColorMap(v,cv2.COLORMAP_TURBO)


def fmap(x):return np.abs(arr(x)).mean(0)


def iou_max(a,b):
    if not len(a) or not len(b):return None
    a=np.asarray(a).reshape(-1,4);b=np.asarray(b).reshape(-1,4)
    inter=np.maximum(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]),0).prod(-1)
    ua=np.maximum(a[:,2:]-a[:,:2],0).prod(-1)[:,None]+np.maximum(b[:,2:]-b[:,:2],0).prod(-1)[None,:]-inter
    return float(np.clip((inter/np.maximum(ua,1e-12)).max(),0,1))


def transform_tir_boxes(tboxes,scale,trans,th,tw,sh,sw):
    # Box pixels -> normalized source grid -> inverse CDGR -> semantic pixels.
    v=tboxes.reshape(-1,2,2)/np.array([tw-1,th-1])
    v=(v-trans)/scale*np.array([sw-1,sh-1])
    return v.reshape(-1,4)


def tir_local_boxes(tboxes,q,th,tw):
    # The actual axis-aligned continuous query grid, not a guessed integer crop.
    h,w=q.shape[:2];lo=q[0,0]*[tw-1,th-1];hi=q[-1,-1]*[tw-1,th-1]
    return ((tboxes.reshape(-1,2,2)-lo)/np.maximum(hi-lo,1e-9)*[w-1,h-1]).reshape(-1,4)


def fg_stats(delta,tboxes,valid=None):
    h,w=delta.shape;mask=np.zeros((h,w),bool)
    for b in tboxes:
        x,y=np.floor(b[:2]).astype(int);x2,y2=np.ceil(b[2:]).astype(int)
        x,y=max(0,x),max(0,y);x2,y2=min(w,x2),min(h,y2)
        if x2>x and y2>y:mask[y:y2,x:x2]=True
    valid=np.ones_like(mask) if valid is None else valid.astype(bool)
    fg=mask & valid;bg=(~mask) & valid
    return {'fg_pixels':int(fg.sum()),'fg_delta':float(delta[fg].mean()) if fg.any() else None,
            'bg_delta':float(delta[bg].mean()) if bg.any() else None}


def zoom_patch(im,bb,pad=24):
    x,y=np.floor(bb[:2]).astype(int)-pad;x2,y2=np.ceil(bb[2:]).astype(int)+pad
    h,w=im.shape[:2];x,y=max(0,x),max(0,y);x2,y2=min(w,x2),min(h,y2)
    return im[y:y2,x:x2] if x2>x and y2>y else None


def correlation_panel(info,batch,net,root,size):
    dbg=info.get('scale_debug',{}); ref=net.global_encoder.gtga_reference_scale
    dbg=dbg.get(ref,dbg.get(str(ref),{})); logits=dbg.get('coarse_score_logits')
    if logits is None:
        print('[WARN] No coarse score logits in alignment debug; skipping correlation panel',flush=True);return
    z=arr(logits)[0].reshape(-1);side=math.isqrt(len(z))
    if side*side!=len(z) or side%2!=1:raise RuntimeError('Unexpected correlation shape')
    r=side//2;z=z.reshape(side,side);prob=dbg.get('coarse_probability_global',info.get('coarse_probability_global'))
    prob=arr(prob)[0].reshape(side,side) if prob is not None else None
    h,w=dbg['rgb_target_logits'].shape[-2:];tb=arr(batch['tir_bboxes']);rb=arr(batch['rgb_semantic_bboxes'])
    gt=(tb[0,:2]-rb[0,:2])*[w-1,h-1] if len(tb)==len(rb)==1 else None
    peak=np.array(np.unravel_index(z.argmax(),z.shape))[::-1]-r
    basin=dbg.get('coarse_basin_mask',info.get('coarse_basin_mask'));basin=arr(basin)[0].reshape(side,side).astype(bool) if basin is not None else None
    off=dbg.get('coarse_offset_initial',info.get('coarse_offset_initial'));off=arr(off).reshape(-1,2)[0] if off is not None else None
    # Draw markers on a nearest-neighbor grid to preserve integer displacement cells.
    def make(a,lo,hi):
        im=cv2.resize(heat(a,lo,hi),(size,size),interpolation=cv2.INTER_NEAREST)
        def coord(d):return tuple(np.round((np.asarray(d)+r+.5)*size/side).astype(int))
        if basin is not None and basin.any():
            yy,xx=np.where(basin);cv2.rectangle(im,coord([xx.min()-r-.5,yy.min()-r-.5]),coord([xx.max()-r+.5,yy.max()-r+.5]),(255,255,255),2)
        cv2.drawMarker(im,coord(peak),(0,0,255),cv2.MARKER_CROSS,18,2)
        if off is not None:cv2.circle(im,coord(off),6,(255,255,0),2)
        if gt is not None and np.max(np.abs(gt))<=r:cv2.drawMarker(im,coord(gt),(0,255,0),cv2.MARKER_TILTED_CROSS,18,2)
        return im
    panels=[panel(make(z,float(z.min()),float(z.max())),'FFT correlation logits',f'R={r}; red peak / green GT / cyan DMLS',size)]
    if prob is not None:panels.append(panel(make(prob,0,float(prob.max())),'Global correlation probability','White box: DMLS basin; auto contrast',size))
    save(root/'06_correlation_dmls.png',grid(panels,len(panels)))
    metrics={'radius':r,'peak_xy':peak.tolist(),'dmls_xy':off.tolist() if off is not None else None,'gt_xy':gt.tolist() if gt is not None else None,'peak_error_p3_px':float(np.linalg.norm(peak-gt)) if gt is not None else None,'gt_in_range':bool(np.max(np.abs(gt))<=r) if gt is not None else None,'gt_in_basin':bool(np.max(np.abs(peak-gt))<=net.global_encoder.alignment.unit.coarse_local_radius) if gt is not None else None}
    (root/'correlation.json').write_text(json.dumps(metrics,indent=2,allow_nan=False))
    np.savez_compressed(root/'correlation_arrays.npz',logits=z,**({'probability':prob} if prob is not None else {}),**({'basin':basin} if basin is not None else {}))
    return metrics


def synthetic_panel(net,batch,root,args,device):
    # Exactly the deterministic synthetic setup used by sr.synthetic_loss(randomize=False).
    # GT is only used for this separate diagnostic, not for actual detection ROI selection.
    from cdgr_gagtsr_v2.sr import gray,grid as qgrid,sample,degradation
    from engine.runtime import autocast_context
    tir=batch['tir_img'];rgb=batch['rgb_img'];h,w=tir.shape[-2:];patch=int(net.sr_cfg['patch_size'])
    tb=batch['tir_bboxes'];rb=batch['rgb_bboxes']
    if len(tb)!=1 or len(rb)!=1 or patch>min(h,w):return
    t=tb[0].float();r=rb[0].float()
    if bool((t[2:]<=0).any() or (r[2:]<=0).any()):return
    center=t[:2]*t.new_tensor([w-1,h-1]);origin=torch.minimum((center-(patch-1)/2).clamp_min(0),center.new_tensor([w-patch,h-patch])).round()
    qt=(qgrid(patch,patch,device)*(patch-1)+origin)/t.new_tensor([w-1,h-1]);qr=(qt-t[:2])*(r[2:]/t[2:].clamp_min(1e-6))+r[:2]
    rgbp=sample(rgb,qr)*((qr>=0)&(qr<=1)).all(-1)[:,None]
    target=gray(sample(tir,qt));fg=((qt-t[:2]).abs()<=t[2:]*.75).all(-1)[:,None]
    lr=degradation(target,tuple(max(8,round(patch/z)) for z in args.synthetic_scale));q=qgrid(patch,patch,device);base=sample(lr,q)
    with autocast_context(device,args.amp):
        pred,ng,dt,dr,_,_=net.sr(lr,rgbp,q,base,guide_on=True)
    def score(p):
        err=(p.float()-target).abs();mse=(p.float()-target).square().mean().item()
        return {'l1':float(err.mean()),'fg_l1':float(err[fg].mean()) if bool(fg.any()) else None,'psnr':float(-10*math.log10(max(mse,1e-10))),'consistency':float((degradation(p.float(),lr.shape[-2:])-lr).abs().mean())}
    scores={name:score(p) for name,p in [('bilinear',base),('no_rgb_guide',ng),('guided',pred)]}
    scores['guided_psnr_gain']=scores['guided']['psnr']-scores['bilinear']['psnr'];scores['guided_l1_gain']=scores['bilinear']['l1']-scores['guided']['l1']
    scores['guide_l1_gain']=scores['no_rgb_guide']['l1']-scores['guided']['l1']
    scores['guide_fg_gain']=scores['no_rgb_guide']['fg_l1']-scores['guided']['fg_l1'] if scores['guided']['fg_l1'] is not None else None
    scores['t_delta_abs']=float(dt.abs().mean());scores['rt_delta_abs']=float(dr.abs().mean());scores['scale_yx']=list(args.synthetic_scale)
    scores['guided_fg_gain']=scores['bilinear']['fg_l1']-scores['guided']['fg_l1'] if scores['guided']['fg_l1'] is not None else None
    folder=root/'synthetic_sr';folder.mkdir(exist_ok=True)
    sz=args.canvas
    panels=[panel(bgr(rgbp),'RGB guide','GT-box local proxy, not detector input',sz,True),panel(bgr(target),'Original TIR reference',f'Synthetic scale Y/X={args.synthetic_scale}',sz,True),panel(bgr(lr),'Degraded TIR','Actual LR patch',sz,True)]
    for name,p in [('bilinear',base),('no_rgb_guide',ng),('guided',pred)]:
        a=scores[name];panels.append(panel(bgr(p),name,f"L1={a['l1']:.6f}; PSNR={a['psnr']:.2f} dB",sz,True))
    errors=[arr((p-target).abs())[0,0] for p in (base,ng,pred)];lim=max(max(float(e.max()) for e in errors),1e-8)
    for name,e in zip(('bilinear','no guide','guided'),errors):panels.append(panel(heat(e,0,lim),name+' absolute error',f'common range [0,{lim:.5f}]',sz,True))
    save(folder/'comparison.png',grid(panels,3))
    residual_panels=[]
    for name,d in [('TIR residual',arr(dt)[0,0]),('RGB compensation',arr(dr)[0,0]),('Actual RGB effect',arr((pred-ng).abs())[0,0])]:
        residual_panels.append(panel(heat(np.abs(d),0,args.delta_max),name,f'mean abs={np.abs(d).mean():.3e}',sz,True))
    save(folder/'residual_branches.png',grid(residual_panels,3))
    if args.save_arrays:np.savez_compressed(folder/'synthetic_arrays.npz',reference=arr(target),rgb=arr(rgbp),lr=arr(lr),base=arr(base),unguided=arr(ng),guided=arr(pred),dt=arr(dt),dr=arr(dr),foreground=arr(fg))
    for name,p in [('reference',target),('low_resolution',lr),('bilinear',base),('no_rgb_guide',ng),('guided',pred)]:save(folder/(name+'.png'),bgr(p))
    (folder/'metrics.json').write_text(json.dumps(scores,indent=2,allow_nan=False))
    return scores


@torch.inference_mode()
def visualize(net,ds,idx,device,cfg,args,root):
    from engine.runtime import preprocess_batch,autocast_context
    from engine.evaluator import postprocess_predictions
    from gmls_roi_hybrid.multi_roi import per_image_merge,roi_coverage_union
    from models.modules.alignment.rlsfa_gtga_centered import warp_with_geometry
    batch=preprocess_batch(ds.collate_fn([ds[idx]]),device)
    captured=[]
    def capture(mod,inputs,output):
        # V2: (guided, unguided, thermal residual, RGB residual, rx, ry)
        source,rgb,q,base=inputs
        out,ung,dt,dr,rx,ry=output
        captured.append(tuple(x.detach() for x in (source,rgb,q,base,out,ung,dt,dr,rx,ry)))
    h=net.sr.register_forward_hook(capture)
    try:
        net.disable_sr=False
        net.disable_rgb_guide=False
        with autocast_context(device,args.amp):
            ex=net.encode_and_crop(batch,return_debug=True,train_rois=False)
    finally:h.remove()
    if len(captured)!=1:raise RuntimeError(f'Expected exactly one GA-GTSR call, got {len(captured)}')
    source,rgb_crop,q,base,sr,ung,dt,dr,rx,ry=captured[0];k=int(ex['rois_per_image'])
    if q.shape[0]!=k or sr.shape!=ex['tir_roi'].shape:raise RuntimeError('ROI capture shape mismatch')
    with autocast_context(device,args.amp):
        noguide,_,_,_,_,_=net.sr(source,rgb_crop,q,base,guide_on=False)
    # Compare true guide-off call with internal unguided reconstruction.
    guide_off_parity=float((noguide.float()-ung.float()).abs().max())
    # Exact same geometry and RGB crops for all three interventions. Same postprocess as predict().
    eval_conf=float(cfg.get('eval',{}).get('conf',.001))
    def detect(tir):
        with autocast_context(device,args.amp):
            raw=net.detector.predict(ex['rgb_roi'],tir,return_features=not args.no_features)
            pred=raw['pred'] if not args.no_features else raw
            loc=postprocess_predictions(pred,net.detector,conf_thres=eval_conf,iou_thres=args.iou)
            final=per_image_merge(loc,ex['roi'],batch,k,conf=eval_conf,nms_iou=net.crop_nms_iou,max_det=net.max_det)
        f={}
        if not args.no_features:
            for p,lid in zip((3,4,5),net.detector.fusion_indices):
                for name,key in [('rgb','rgb_backbone'),('tir','tir_backbone'),('add','fused_backbone')]:
                    for j in range(k):f[j,p,name]=fmap(raw[key][lid][j])
        return loc,final[0],f
    loc_on,on,fon=detect(ex['tir_roi']);loc_off,off,foff=detect(base.to(ex['tir_roi'].dtype))
    loc_ng,ng,fng=detect(noguide.to(ex['tir_roi'].dtype))
    zero=None
    if args.zero_tir:
        _,zero,_=detect(torch.zeros_like(ex['tir_roi']))
    rgb=bgr(batch['rgb_img']);sem=bgr(batch['rgb_semantic_img']);tir=bgr(batch['tir_img'])
    hh,hw=rgb.shape[:2];sh,sw=sem.shape[:2];th,tw=tir.shape[:2]
    rgt=boxes(batch['rgb_bboxes'],hw,hh);sgt=boxes(batch['rgb_semantic_bboxes'],sw,sh);tgt=boxes(batch['tir_bboxes'],tw,th)
    info=ex['alignment_info'];s=arr(info['sampling_scale']).reshape(-1,2)[0];t=arr(info['sampling_translation']).reshape(-1,2)[0]
    target=root/f'index_{idx:06d}_{Path(batch["rgb_path"][0]).stem}';target.mkdir(parents=True,exist_ok=True)
    size=args.canvas
    save(target/'00_inputs.png',grid([panel(draw(rgb,rgt,GT,'RGB GT'),'RGB high input',f'{hw} x {hh}',size),panel(draw(sem,sgt,GT,'RGB GT'),'RGB semantic input',f'{sw} x {sh}',size),panel(draw(tir,tgt,TGT,'TIR GT'),'TIR input',f'{tw} x {th}',size)],3))
    def emit(name,im,title,sub=''):save(target/name,panel(im,title,sub,size))
    # Global alignment: raw, original GTGA, refined CDGR (actual transforms).
    stage_panels=[];alignment={};aligner=net.global_encoder.alignment
    for name,ss,tt in [('Raw',np.ones(2),np.zeros(2)),('GTGA',arr(info['sampling_scale_raw_gtga']).reshape(-1,2)[0],arr(info['sampling_translation_raw_gtga']).reshape(-1,2)[0]),('CDGR',s,t)]:
        geo={'sampling_scale':torch.as_tensor(ss,device=device,dtype=torch.float32).reshape(1,2),'sampling_translation':torch.as_tensor(tt,device=device,dtype=torch.float32).reshape(1,2)}
        warped=bgr(warp_with_geometry(batch['tir_img'],geo['sampling_scale'],geo['sampling_translation'],output_hw=(sh,sw),padding_mode=aligner.base.padding_mode,align_corners=aligner.base.align_corners))
        atgt=transform_tir_boxes(tgt,ss,tt,th,tw,sh,sw);val=iou_max(sgt,atgt)
        alignment[name]={'scale':ss.tolist(),'translation':tt.tolist(),'max_box_iou':val}
        vis=draw(draw(warped,sgt,GT,'RGB GT'),atgt,AGT,'TIR GT')
        stage_panels.append(panel(vis,name+' alignment',f'max GT IoU={val:.4f}' if val is not None else 'No paired GT',size))
    save(target/'01_alignment_stages.png',grid(stage_panels,3))
    guide=arr(ex['guide_map'])[0,0];gvis=draw(cv2.addWeighted(sem,.5,heat(guide,hw=(sh,sw)),.5,0),sgt,GT,'GT')
    for j,c in enumerate(arr(ex['center_used']).reshape(k,2)):
        xy=tuple(np.round(c*[sw-1,sh-1]).astype(int));cv2.circle(gvis,xy,6,ROI_COLORS[j%2],2);text(gvis,f'ROI{j+1}',xy,ROI_COLORS[j%2])
    emit('02_roi_guide.png',gvis,'ROI guide + predicted centers','GT is display only')
    support=arr(info['multi_target_guidance'])[0];save(target/'03_target_support.png',grid([panel(draw(cv2.addWeighted(sem,.5,heat(m,0,1,(sh,sw)),.5,0),sgt,GT,'GT'),name,'fixed [0,1]',size) for m,name in zip(support,['RGB support','Aligned TIR support','Joint support'])],3))
    correlation=correlation_panel(info,batch,net,target,size)
    qa=arr(q);ba=arr(base);sa=arr(ex['tir_roi']);na=arr(noguide.to(ex['tir_roi'].dtype));dta=arr(dt);dra=arr(dr);origins=arr(ex['roi'].xy0)
    synthetic=None if args.no_synthetic else synthetic_panel(net,batch,target,args,device)

    rgb_windows=draw(rgb,rgt,GT,'RGB GT');tir_windows=draw(tir,tgt,TGT,'TIR GT');records=[]
    for j in range(k):
        folder=target/f'roi_{j+1:02d}';folder.mkdir(exist_ok=True)
        o=origins[j];n=int(ex['roi'].size);qq=qa[j];lo=qq[0,0]*[tw-1,th-1];hi=qq[-1,-1]*[tw-1,th-1]
        wh=hi-lo+1;dx=(hi[0]-lo[0])/(qq.shape[1]-1);dy=(hi[1]-lo[1])/(qq.shape[0]-1);gain=float(np.clip((max(float(arr(rx)[j]),float(arr(ry)[j]))-1)/.25,0,1))
        valid=((qq>=0)&(qq<=1)).all(-1);color=ROI_COLORS[j%2]
        rgb_windows=draw(rgb_windows,[np.r_[o,o+n-1]],color,f'ROI {j+1}')
        tir_windows=draw(tir_windows,[np.r_[lo,hi]],color,f'ROI {j+1}')
        ri=bgr(ex['rgb_roi'][j]);bi=bgr(base[j]);si=bgr(ex['tir_roi'][j]);rg=rgt-np.tile(o,2);tg=tir_local_boxes(tgt,qq,th,tw)
        delta=(sa[j]-ba[j]);d=np.abs(delta).mean(0);stats=fg_stats(d,tg,valid)
        thermal=dta[j,0];rgb_res=dra[j,0];guide_delta=np.abs(sa[j]-na[j]).mean(0);ngim=bgr(noguide[j]); guide_stats=fg_stats(np.abs(rgb_res),tg,valid);gd_stats=fg_stats(guide_delta,tg,valid)
        t_effect=np.abs(na[j]-ba[j]).mean(0);ts=fg_stats(t_effect,tg,valid)
        t_vis=heat(np.abs(thermal),0,args.delta_max);rt_vis=heat(np.abs(rgb_res),0,args.delta_max)
        # A fixed color scale is shared by all images; auto contrast is diagnostic only.
        guide_vis=rt_vis;gd_vis=heat(guide_delta,0,args.delta_max)
        signed=delta.mean(0);signed_vis=cv2.applyColorMap(np.uint8(np.clip(.5+signed/(2*args.delta_max),0,1)*255),cv2.COLORMAP_TWILIGHT_SHIFTED)
        # Mean absolute grayscale gradient, a sharpness descriptor, not a reconstruction-quality metric.
        def sharp(x):
            z=x.mean(0);return float(np.abs(np.diff(z,axis=0)).mean()+np.abs(np.diff(z,axis=1)).mean())
        meta={'roi':j+1,'rgb_origin':o.tolist(),'tir_query_xyxy':np.r_[lo,hi].tolist(),'tir_window_wh':wh.tolist(),'zoom_xy':[1/max(dx,1e-9),1/max(dy,1e-9)],'gain':gain,'valid_fraction':float(valid.mean()),'delta_abs':float(d.mean()),'delta_max':float(np.abs(delta).max()),'t_delta_abs':float(np.abs(thermal).mean()),'rt_delta_abs':float(np.abs(rgb_res).mean()),'rt_delta_fg':guide_stats['fg_delta'],'rt_delta_bg':guide_stats['bg_delta'],'t_effect_abs':float(t_effect.mean()),'t_effect_fg':ts['fg_delta'],'t_effect_bg':ts['bg_delta'],'guide_effect_max':float(guide_delta.max()),'guide_effect_nonzero_fraction':float((guide_delta>0).mean()),'guide_off_parity_max':guide_off_parity,'guide_effect_abs':float(guide_delta.mean()),'guide_effect_fg':gd_stats['fg_delta'],'guide_effect_bg':gd_stats['bg_delta'],'alpha_t':float(net.sr.alpha_t),'alpha_rt':float(net.sr.alpha_rt),'gradient_bilinear':sharp(ba[j]),'gradient_no_guide':sharp(na[j]),'gradient_sr':sharp(sa[j]),**stats}
        records.append(meta)
        for name,im in [('00_rgb_native.png',ri),('01_tir_bilinear.png',bi),('02_tir_gagtsr.png',si),('02b_tir_sr_no_rgb_guide.png',ngim)]:save(folder/name,im)
        # Native integer bounding crop is illustrative; exact q is saved separately on request.
        x,y=np.floor(lo).astype(int);x2,y2=np.ceil(hi).astype(int)+1
        x,y=max(0,x),max(0,y);x2,y2=min(tw,x2),min(th,y2)
        if x2>x and y2>y:save(folder/'03_tir_native_intersection.png',tir[y:y2,x:x2])
        diff=heat(d,0,args.delta_max);auto_hi=max(float(np.percentile(d,99.9)),1e-8)
        save(folder/'04_delta_fixed_scale.png',panel(diff,'Absolute SR residual',f'fixed 0..{args.delta_max:g}; mean={d.mean():.3e}',size))
        save(folder/'05_delta_auto_scale.png',panel(heat(d,0,auto_hi),'Absolute SR residual (auto contrast)',f'0..{auto_hi:.7f}; NOT same scale across samples',size))
        save(folder/'06_valid_sampling.png',np.uint8(valid)*255)
        save(folder/'06b_rgb_compensation.png',panel(rt_vis,'|RGB compensation| before clip',f'fixed [0,{args.delta_max:g}]; mean={np.abs(rgb_res).mean():.3e}',size))
        save(folder/'06f_tir_residual.png',panel(t_vis,'|TIR residual| before clip',f'fixed [0,{args.delta_max:g}]; mean={np.abs(thermal).mean():.3e}',size))
        save(folder/'06g_tir_effect.png',panel(heat(t_effect,0,args.delta_max),'|No guide - bilinear| after clip',f'mean={t_effect.mean():.3e}',size))
        guide_hi=max(float(np.percentile(guide_delta,99.9)),1e-12)
        save(folder/'06h_rgb_guide_effect_auto.png',panel(heat(guide_delta,0,guide_hi),'Actual RGB effect (auto contrast)',f'0..{guide_hi:.3e}; mean={guide_delta.mean():.3e}',size))
        # Distinguish signed corrections from their absolute magnitudes.
        for name,z in [('tir',thermal),('rgb',rgb_res)]:
            col=cv2.applyColorMap(np.uint8(np.clip(.5+z/(2*args.delta_max),0,1)*255),cv2.COLORMAP_TWILIGHT_SHIFTED)
            save(folder/f'06i_signed_{name}_residual.png',panel(col,f'Signed {name} residual',f'fixed +/- {args.delta_max:g}',size))
        save(folder/'06c_rgb_guide_effect.png',panel(gd_vis,'|SR guided - SR no guide|',f'fixed [0,{args.delta_max:g}]; mean={guide_delta.mean():.3e}',size))
        save(folder/'06d_signed_residual.png',panel(signed_vis,'Signed SR residual',f'fixed +/- {args.delta_max:g}',size))
        with torch.no_grad():
            from cdgr_gagtsr.sr import gray
            rg_t=gray(ex['rgb_roi'][j:j+1]);sob=torch.nn.functional.conv2d(torch.nn.functional.pad(rg_t,(1,1,1,1),mode='replicate'),net.sr.sobel)
            edge=arr(sob.square().sum(1).sqrt())[0]
        save(folder/'06e_rgb_structure.png',panel(heat(edge,0,hw=(n,n)),'RGB Sobel magnitude','auto contrast',size))
        rows=[panel(draw(ri,rg,GT,'RGB GT'),'RGB native ROI',size=size),panel(draw(bi,tg,AGT,'TIR GT'),'Bilinear TIR ROI',f'window {wh[0]:.1f} x {wh[1]:.1f}',size),panel(draw(si,tg,AGT,'TIR GT'),'GA-GTSR TIR ROI',f'gain={gain:.3f}; |delta|={d.mean():.7f}',size),panel(detections(ri,rg,loc_off[j],args.conf),'SR OFF detection',size=size),panel(detections(ri,rg,loc_on[j],args.conf),'SR ON detection',size=size),panel(detections(ri,rg,loc_ng[j],args.conf),'SR no RGB guide detection',size=size),panel(draw(ngim,tg,AGT,'TIR GT'),'SR without RGB guide',size=size),panel(diff,'SR absolute difference',f'fixed max={args.delta_max:g}',size),panel(rt_vis,'RGB compensation (preclip)',f'mean={np.abs(rgb_res).mean():.3e}',size)]
        save(folder/'07_roi_comparison.png',grid(rows,3))
        save(folder/'07b_branch_comparison.png',grid([panel(bi,'Bilinear base','Same q grid',size),panel(ngim,'TIR only','No RGB compensation',size),panel(si,'Full V2','TIR + RGB compensation',size),panel(t_vis,'|TIR residual|','Before clip',size),panel(rt_vis,'|RGB residual|','Before clip',size),panel(gd_vis,'|Actual RGB effect|','After clip',size),panel(heat(t_effect,0,args.delta_max),'|TIR effect|','After clip',size),panel(diff,'|Total SR effect|','After clip',size),panel(heat(guide_delta,0,guide_hi),'RGB effect auto contrast',f'max scale={guide_hi:.3e}',size)],3))
        # Zoom identical real TIR GT locations, never regenerate detail. Nearest display only.
        clipped,ok=clip_boxes(tg,bi.shape[1],bi.shape[0])
        for z,bb in enumerate(clipped[ok]):
            z1,z2,z3,z4,z5,z6=[zoom_patch(im,bb,args.zoom_pad) for im in (bi,si,diff,ngim,guide_vis,gd_vis)]
            if z1 is not None:save(folder/f'08_target_zoom_{z:02d}.png',grid([panel(z1,'Bilinear','nearest display',size,True),panel(z4,'SR no RGB guide','same target region',size,True),panel(z2,'GA-GTSR','same target region',size,True),panel(z3,'Absolute residual','fixed scale',size,True),panel(z5,'RGB compensation','fixed scale, preclip',size,True),panel(z6,'RGB guidance effect','fixed scale',size,True)],3))
        if not args.no_features:
            for p in (3,4,5):
                maps=[fon[j,p,'rgb'],foff[j,p,'tir'],fng[j,p,'tir'],fon[j,p,'tir'],foff[j,p,'add'],fng[j,p,'add'],fon[j,p,'add']]
                # RGB/TIR/Add magnitude is descriptive only, not modality contribution.
                lim=max(float(np.percentile(np.concatenate([m.ravel() for m in maps]),99)),1e-8)
                names=['RGB ON','TIR bilinear','TIR no guide','TIR guided','Add bilinear','Add no guide','Add guided'];fs=[panel(heat(m,0,lim,(640,640)),f'P{p} {name}',f'shared scale 0..{lim:.3g}',size) for m,name in zip(maps,names)]
                dd=np.abs(fon[j,p,'tir']-foff[j,p,'tir']);fs.append(panel(heat(dd,0,hw=(640,640)),f'P{p} TIR activation magnitude change','auto contrast',size))
                save(folder/f'09_P{p}_features.png',grid(fs,3))
        if args.save_arrays:np.savez_compressed(folder/'roi_float_arrays.npz',query=qq,base=ba[j],sr=sa[j],sr_no_guide=na[j],tir_residual=thermal,rgb_residual=rgb_res,tir_effect=t_effect,guide_effect=guide_delta,delta=delta,valid=valid)
        (folder/'metadata.json').write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf8')
    save(target/'04_dynamic_windows.png',grid([panel(rgb_windows,'RGB high / Top-2 windows','Green GT; colored predicted windows',size),panel(tir_windows,'TIR source / actual query windows','Drawn intersection; coordinates in JSON',size)],2))
    b_on,sc_on=pred_boxes(on,args.conf);b_off,sc_off=pred_boxes(off,args.conf);b_ng,sc_ng=pred_boxes(ng,args.conf)
    panels=[panel(detections(sem,sgt,off,args.conf),'SR OFF / final Top-2 merged',f'{len(b_off)} displayed predictions',size),panel(detections(sem,sgt,ng,args.conf),'No RGB guide / Top-2 merged',f'{len(b_ng)} displayed predictions',size),panel(detections(sem,sgt,on,args.conf),'SR ON / final Top-2 merged',f'{len(b_on)} displayed predictions',size)]
    if zero is not None:panels.append(panel(detections(sem,sgt,zero,args.conf),'Zero local TIR / merged','Global ROI unchanged',size))
    save(target/'05_final_detection_comparison.png',grid(panels,2 if zero is not None else 3))
    hit,total=roi_coverage_union(batch,ex['roi'],k,min_visible=net.min_visible)
    meta={'index':idx,'rgb_path':str(batch['rgb_path'][0]),'tir_path':str(batch['tir_path'][0]),'alignment':alignment,'correlation':correlation,'synthetic_sr':synthetic,'rois':records,'rgb_roi_gt_hit':int(hit),'rgb_roi_gt_total':int(total),'display_conf':args.conf,'inference_conf':eval_conf,'amp':args.amp,'final_on':{'boxes':b_on.tolist(),'scores':sc_on.tolist(),'max_gt_iou':iou_max(sgt,b_on)},'final_no_guide':{'boxes':b_ng.tolist(),'scores':sc_ng.tolist(),'max_gt_iou':iou_max(sgt,b_ng)},'final_off':{'boxes':b_off.tolist(),'scores':sc_off.tolist(),'max_gt_iou':iou_max(sgt,b_off)}}
    # Metrics use the real inference confidence; display threshold is only for drawings.
    for name,pred in [('on',on),('no_guide',ng),('off',off)]+([('zero_tir',zero)] if zero is not None else []):
        bb,ss=pred_boxes(pred,eval_conf)
        meta['final_'+name]={'boxes':bb.tolist(),'scores':ss.tolist(),'count':len(bb),'max_conf':float(ss.max()) if len(ss) else 0.,'max_gt_iou':(iou_max(sgt,bb) if len(bb) else (0. if len(sgt) else None))}
    (target/'metadata.json').write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf8')
    print(f'[VIS] index={idx} CDGR IoU={alignment["CDGR"]["max_box_iou"]} SR ON/OFF={len(b_on)}/{len(b_off)} -> {target}',flush=True)
    return meta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cfg',default='configs/experiments/cdgr_gsar/uavcb_center_decoupled_geometry_refinement_geobox_100e_A_only_dmls_fft_gcds_gagtsr_v2.yaml');p.add_argument('--weights',default='runs/cdgr_gsar/yolo26m_UAVCB_CenterDecoupled_GeoRefine_GeoBox_100e_seed0_A_only_dmls_fft_gcds_56_gagtsr_v2/weights/best.pt');p.add_argument('--split',choices=['val','test'],default='test');p.add_argument('--device',default='6')
    p.add_argument('--indices',nargs='+');p.add_argument('--index',type=int);p.add_argument('--first-n',type=int,default=5);p.add_argument('--conf',type=float,default=.25);p.add_argument('--iou',type=float,default=.70);p.add_argument('--canvas',type=int,default=640,help='Per-panel square image size');p.add_argument('--delta-max',type=float,default=.003,help='Fixed absolute residual color scale in [0,1]');p.add_argument('--zoom-pad',type=int,default=24);p.add_argument('--output');p.add_argument('--no-features',action='store_true');p.add_argument('--save-arrays',action='store_true');p.add_argument('--fp32',action='store_true',help='FP32 (default)');p.add_argument('--amp',action='store_true',help='Opt in to CUDA autocast');p.add_argument('--zero-tir',action='store_true');p.add_argument('--synthetic-scale',nargs=2,type=float,default=[2.,2.],metavar=('Y','X'));p.add_argument('--use-cli-cfg',action='store_true',help='Use YAML instead of saved checkpoint config');p.add_argument('--no-synthetic',action='store_true');p.add_argument('--random-n',type=int);p.add_argument('--seed',type=int,default=0);p.add_argument('--all',action='store_true');args=p.parse_args()
    if args.canvas<256 or args.delta_max<=0 or args.first_n<1 or args.zoom_pad<0 or not 0<=args.conf<=1 or not 0<args.iou<=1:p.error('Invalid display arguments')
    from engine.runtime import load_config,select_device
    from gmls_roi_hybrid.model import build_model
    from gmls_roi_hybrid.runner import build_loader
    os.environ.setdefault('CDGR_ALIGN_BACKEND','fft');os.environ.setdefault('GMLS_V2_EVAL_MODE','auto')
    if min(args.synthetic_scale)<1 or not all(math.isfinite(x) for x in args.synthetic_scale):p.error('Synthetic scales must be finite >=1')
    cfg=load_config(args.cfg)
    ck=Path(args.weights).expanduser().resolve();obj=torch.load(ck,map_location='cpu',weights_only=False)
    if obj.get('architecture')!='cdgr_geobox_gagtsr_v2':raise ValueError(f'Expected GA-GTSR V2, got {obj.get("architecture")}')
    saved=next((obj[k] for k in ('config','cfg') if isinstance(obj.get(k),dict) and all(j in obj[k] for j in ('model','train','data','output','loss'))),None)
    if saved is not None and not args.use_cli_cfg:
        cfg=saved;print('[CONFIG] using checkpoint configuration',flush=True)
    else:print('[CONFIG] using command-line YAML',flush=True)
    cfg['model']['tir_roi_gagtsr']['load_sr_pretrained']=False;device=select_device(args.device);args.amp=args.amp and device.type=='cuda' and not args.fp32
    if device.type=='cuda' and not args.amp:
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    net=build_model(cfg,verbose=True).to(device)
    if net.architecture!=obj['architecture'] or not hasattr(net,'sr'):raise ValueError('GA-GTSR YAML/model mismatch')
    state=obj['model_state_dict'];state={k[7:]:v for k,v in state.items()} if state and all(k.startswith('module.') for k in state) else state
    net.load_state_dict(state,strict=True);epoch=obj.get('epoch');del obj,state;net.eval()
    print(f'[STRICT LOADED] epoch={epoch}, arch={net.architecture}, AMP={args.amp}',flush=True)
    loader,_=build_loader(cfg,args.split,1,0);ds=loader.dataset
    ids=[int(y) for x in args.indices for y in x.split(',') if y.strip()] if args.indices else ([args.index] if args.index is not None else list(range(min(len(ds),args.first_n))))
    if args.all:ids=list(range(len(ds)))
    elif args.random_n is not None:
        if args.random_n<1:p.error('--random-n must be positive')
        ids=np.random.default_rng(args.seed).choice(len(ds),min(args.random_n,len(ds)),replace=False).tolist()
    ids=list(dict.fromkeys(ids))
    if any(not 0<=i<len(ds) for i in ids):raise IndexError(f'Index out of range; dataset length={len(ds)}')
    root=Path(args.output) if args.output else ck.parent.parent/'visualization_gagtsr_v2'/args.split/f'{ck.stem}_epoch{epoch}'
    root.mkdir(parents=True,exist_ok=True);summary=[]
    for idx in ids:
        summary.append(visualize(net,ds,idx,device,cfg,args,root))
        (root/'summary_partial.json').write_text(json.dumps({'checkpoint':str(ck),'epoch':epoch,'samples':summary},indent=2,allow_nan=False),encoding='utf8')
    (root/'summary.json').write_text(json.dumps({'checkpoint':str(ck),'epoch':epoch,'split':args.split,'samples':summary},indent=2,allow_nan=False),encoding='utf8')
    with (root/'summary.csv').open('w',newline='',encoding='utf8') as f:
        keys=['index','roi','tir_w','tir_h','zoom_x','zoom_y','gain','valid_fraction','delta_abs','fg_delta','bg_delta','fg_pixels','t_delta_abs','rt_delta_abs','rt_delta_fg','rt_delta_bg','t_effect_abs','t_effect_fg','t_effect_bg','guide_effect_max','guide_effect_nonzero_fraction','guide_off_parity_max','guide_effect_abs','guide_effect_fg','guide_effect_bg','alpha_t','alpha_rt','gradient_bilinear','gradient_no_guide','gradient_sr','cdgr_iou','on_max_gt_iou','no_guide_max_gt_iou','off_max_gt_iou','syn_l1_bilinear','syn_l1_guided','syn_l1_no_guide','syn_psnr_gain','syn_fg_gain','syn_guide_l1_gain','syn_guide_fg_gain','zero_tir_max_gt_iou','on_max_conf','off_max_conf','no_guide_max_conf'];wr=csv.DictWriter(f,fieldnames=keys);wr.writeheader()
        for m in summary:
            for r in m['rois']:wr.writerow(dict(index=m['index'],roi=r['roi'],tir_w=r['tir_window_wh'][0],tir_h=r['tir_window_wh'][1],zoom_x=r['zoom_xy'][0],zoom_y=r['zoom_xy'][1],gain=r['gain'],valid_fraction=r['valid_fraction'],delta_abs=r['delta_abs'],fg_delta=r['fg_delta'],bg_delta=r['bg_delta'],fg_pixels=r['fg_pixels'],**{key:r[key] for key in ('t_delta_abs','rt_delta_abs','rt_delta_fg','rt_delta_bg','t_effect_abs','t_effect_fg','t_effect_bg','guide_effect_max','guide_effect_nonzero_fraction','guide_off_parity_max','guide_effect_abs','guide_effect_fg','guide_effect_bg','alpha_t','alpha_rt','gradient_bilinear','gradient_no_guide','gradient_sr')},no_guide_max_gt_iou=m['final_no_guide']['max_gt_iou'],cdgr_iou=m['alignment']['CDGR']['max_box_iou'],on_max_gt_iou=m['final_on']['max_gt_iou'],off_max_gt_iou=m['final_off']['max_gt_iou'],syn_l1_bilinear=(m['synthetic_sr'] or {}).get('bilinear',{}).get('l1'),syn_l1_guided=(m['synthetic_sr'] or {}).get('guided',{}).get('l1'),syn_l1_no_guide=(m['synthetic_sr'] or {}).get('no_rgb_guide',{}).get('l1'),syn_psnr_gain=(m['synthetic_sr'] or {}).get('guided_psnr_gain'),syn_fg_gain=(m['synthetic_sr'] or {}).get('guided_fg_gain'),syn_guide_l1_gain=(m['synthetic_sr'] or {}).get('guide_l1_gain'),syn_guide_fg_gain=(m['synthetic_sr'] or {}).get('guide_fg_gain'),zero_tir_max_gt_iou=m.get('final_zero_tir',{}).get('max_gt_iou'),on_max_conf=m['final_on']['max_conf'],off_max_conf=m['final_off']['max_conf'],no_guide_max_conf=m['final_no_guide']['max_conf']))
    print(f'[DONE] {len(summary)} samples -> {root}',flush=True)

if __name__=='__main__':main()
