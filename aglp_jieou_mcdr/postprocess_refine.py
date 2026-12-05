"""Optional cross-ROI ranking and two-ROI weighted box fusion. No GT."""
import torch
from torchvision.ops import nms, box_iou


def local_reliability(bb, quality, ev):
    # bbox in normalized local coordinates, prior quality is NOT a learned IoU score.
    margin=float(ev.get('rq_edge_margin',.10))
    distance=torch.cat((bb[:,0],1-bb[:,1]),-1).amin(-1)
    edge=(distance/max(margin,1e-6)).clamp(0,1)
    return (.65*edge+.35*quality.float().clamp(0,1)).clamp(0,1)


def finish(boxes,scores,classes,quality,rois,ev):
    mode=ev.get('cross_roi_mode','native')
    if mode=='native' or not len(boxes):
        keep=nms(boxes,scores,ev['crop_nms_iou'])[:ev['max_det']]
        return dict(bboxes=boxes[keep],conf=scores[keep],cls=classes[keep])
    beta=float(ev.get('rq_rank_beta',.20));rank=scores*(1-beta+beta*quality)
    if mode=='quality_nms':
        keep=nms(boxes,rank,ev['crop_nms_iou'])[:ev['max_det']]
        # Only suppression order changed, AP scores stay original.
        return dict(bboxes=boxes[keep],conf=scores[keep],cls=classes[keep])
    if mode!='wbf':raise ValueError('unknown cross_roi_mode: '+str(mode))
    # Greedy merge only a corresponding detection from the OTHER ROI. Keep
    # original maximum confidence and use a final native NMS on merged boxes.
    threshold=float(ev.get('rq_wbf_iou',.65)); order=rank.argsort(descending=True)
    # Limit optional expensive postprocess to high scoring candidates (default 100/ROI).
    limit=int(ev.get('rq_wbf_max_per_roi',100)); allowed=torch.zeros_like(scores,dtype=torch.bool)
    for rid in rois.unique():
        ix=order[rois[order]==rid][:limit];allowed[ix]=True
    order=order[allowed[order]];used=torch.zeros_like(allowed);bb=[];ss=[];cc=[]
    for idx in order:
        if bool(used[idx]):continue
        cand=order[(~used[order])&(rois[order]!=rois[idx])&(classes[order]==classes[idx])]
        if len(cand):
            ov=box_iou(boxes[idx].unsqueeze(0),boxes[cand]).squeeze(0)
            cand=cand[ov>=threshold]
        ix=torch.cat((idx.reshape(1),cand[:1]));used[ix]=True
        weight=rank[ix].clamp_min(1e-8);bb.append((boxes[ix]*weight[:,None]).sum(0)/weight.sum());ss.append(scores[ix].amax());cc.append(classes[idx])
    # Preserve lower scoring boxes not included in the merge budget.
    tail=(~allowed).nonzero().flatten();b=torch.cat((torch.stack(bb),boxes[tail]));s=torch.cat((torch.stack(ss),scores[tail]));c=torch.cat((torch.stack(cc),classes[tail]))
    keep=nms(b,s,ev['crop_nms_iou'])[:ev['max_det']]
    return dict(bboxes=b[keep],conf=s[keep],cls=c[keep])
