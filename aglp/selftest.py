"""CPU tensor tests, no model weights, no Ultralytics or legacy ROI modules.
Run: python -m aglp.selftest
"""
from pathlib import Path
import torch
import yaml
from .acri import ACRI
from .alga import ALGA
from .geometry import (grid, sample, sem_to_high, high_to_sem, local_labels,
                       pair_gt, source_mask, box_edges, iou)


def fake_batch(b=2):
    # Deliberately unequal letterbox metadata, as in paired datasets.
    high=[dict(ratio=3.,pad=(0,240)) for _ in range(b)]
    sem=[dict(ratio=1.,pad=(0,80)) for _ in range(b)]
    tir=[dict(ratio=1.,pad=(0,0)) for _ in range(b)]
    rb=torch.tensor([[.4,.4,.03,.02],[.7,.6,.05,.04]])[:b]
    tb=torch.tensor([[.8,.6,.04,.03],[.3,.5,.07,.03]])[:b]
    return dict(rgb_img=torch.zeros(b,3,1920,1920,dtype=torch.uint8),rgb_semantic_img=torch.zeros(b,3,640,640,dtype=torch.uint8),tir_img=torch.zeros(b,3,640,640,dtype=torch.uint8),rgb_ratio_pad=high,rgb_semantic_ratio_pad=sem,tir_ratio_pad=tir,rgb_ori_shape=[(480,640)]*b,tir_ori_shape=[(640,640)]*b,rgb_bboxes=rb.clone(),rgb_semantic_bboxes=rb.clone(),tir_bboxes=tb,rgb_batch_idx=torch.arange(b),tir_batch_idx=torch.arange(b),rgb_cls=torch.zeros(b,1),tir_cls=torch.zeros(b,1))


def core_test():
    torch.manual_seed(7);torch.set_num_threads(2)
    config=Path(__file__).resolve().parents[1]/'configs/experiments/aglp/uavcb_aglp_v2_100e.yaml'
    cfg=yaml.safe_load(config.read_text())['model'];cfg['acri']['assist_prob']=1.
    b=2;k=cfg['acri']['topk'];c=16;h=20
    r=torch.randn(b,c,h,h,requires_grad=True);t=torch.randn(b,c,h,h,requires_grad=True);batch=fake_batch(b)
    rm=source_mask(batch,'rgb',r);tm=source_mask(batch,'tir',t)
    acri=ACRI(c,cfg['acri']);alga=ALGA(c,cfg['alga']);ro,to=acri(r,t,rm,tm)
    p=acri.proposals(ro,to,batch,0,True);assert p['assisted'][:,k-1].all()
    assert not p['origin'].requires_grad and not p['prior'].requires_grad
    assert p['range_loss'].requires_grad
    q=torch.randn(b*k,c,h,h,requires_grad=True);q2=torch.randn(b*k,c,h*2,h*2,requires_grad=True);t2=torch.randn(b,c,h*2,h*2,requires_grad=True);tm2=source_mask(batch,'tir',t2)
    g=alga(q,t,p,tm,q2,t2,tm2,feedback=.01);assert g['scales'].shape==(b*k,9,2) and g['fine_logits'].shape==(b*k,3,25)
    assert torch.equal(g['center'].detach(),g['det_center'].detach()) and torch.equal(g['scale'].detach(),g['det_scale'].detach())
    grads=torch.autograd.grad(g['det_center'].sum()+g['det_scale'].sum(),[alga.refine[-1].weight,alga.rproj.weight,acri.pred[0].weight],allow_unused=True,retain_graph=True)
    assert grads[0] is not None and grads[0].abs().sum()>0 and grads[1] is None and grads[2] is None
    ls,diag=alga.supervise(g,p,batch,.6)
    lp=acri.supervise(ro,batch['rgb_semantic_bboxes'],batch['rgb_batch_idx'])+acri.supervise(to,batch['tir_bboxes'],batch['tir_batch_idx'])+acri.association_loss(ro,to,batch)+sum(p["aux"].values())
    loss=lp+sum(ls.values());loss.backward()
    assert torch.isfinite(loss) and diag['positive'].reshape(b,k)[:,-1].all()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in list(acri.parameters())+list(alga.parameters()))
    assert all(x.grad.abs().sum()>0 for x in (r,t,q,q2,t2))
    lab=local_labels(batch,p['origin'],p['extent']);assert all(i in lab['rgb_batch_idx'].tolist() for i in [k-1,2*k-1]);assert ((lab['rgb_bboxes']>=0)&(lab['rgb_bboxes']<=1)).all()
    # Identity sampling should reproduce pixels; letterbox forward/inverse must be consistent.
    im=torch.randn(1,3,9,13);assert torch.allclose(sample(im,grid(9,13,im)[None]),im,atol=2e-6)
    xy=torch.rand(b,4,2);high=sem_to_high(batch,xy)
    for i in range(b):assert torch.allclose(high_to_sem(batch,high[i],i),xy[i],atol=1e-6)
    # Inference proposals do not access annotations; delete all label fields.
    blind={key:val for key,val in batch.items() if not any(x in key for x in ('bboxes','cls','batch_idx'))}
    acri.eval();p2=acri.proposals(ro,to,blind,0,False);assert not p2['assisted'].any();assert torch.allclose(p2['extent'][...,0],p2['extent'][...,1]);assert p2['hyp_center'].shape==(b,k,3,2)
    p3=acri.proposals(ro,to,batch,0,False);assert torch.equal(p2['origin'],p3['origin']) and torch.equal(p2['hyp_center'],p3['hyp_center'])
    # A batch with ambiguous/missing pair is masked, no NaNs or stale gradients.
    amb=dict(batch,tir_bboxes=batch['tir_bboxes'][:0],tir_batch_idx=batch['tir_batch_idx'][:0]);la,di=alga.supervise(g,p,amb,.6)
    assert not di['positive'].any() and all(torch.isfinite(v) and abs(float(v.detach()))<1e-6 for v in la.values())
    print('[PASS] ACRI dense queries / three-mode TIR prior / square ROI / P3 9-scale + P2 3x25 local search / finite gradients')
    print('[PASS] feedback forward invariance / residual-only detection-coordinate gradient')
    print('[PASS] ROI labels / letterbox round trip / no label dependence at inference / empty-pair safety')

if __name__=='__main__':core_test()
