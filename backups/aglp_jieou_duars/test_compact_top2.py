"""CPU synthetic geometry and full mock-detector smoke test (not real AP)."""
from pathlib import Path
import copy
import torch
import yaml
from .compact_top2 import select, quality_target
from .geometry import iou
from .selftest import install_mock, fake_batch, same


def main():
    torch.set_num_threads(2)
    dims=torch.tensor([1920.,1920.]); c=torch.tensor([[[.5,.5],[.55,.5],[.2,.2],[.8,.8]]]); L=torch.full((1,4),320.,requires_grad=True)
    valid=torch.ones(1,4,dtype=torch.bool); score=torch.tensor([[.95,.90,.80,.70]])
    chosen,o,z=select(c,L,dims,score,valid)
    assert chosen.tolist()==[[0,2]],chosen
    assert iou(torch.cat((o[:,0],o[:,0]+z[:,0]),-1),torch.cat((o[:,1],o[:,1]+z[:,1]),-1)).item()==0
    z.sum().backward(); assert L.grad[0,0]>0 and L.grad[0,2]>0
    # Fallback: no disjoint windows; choose least intersection, even if lower score.
    c=torch.tensor([[[.5,.5],[.51,.5],[.6,.5]]]); L=torch.full((1,3),640.);score=torch.tensor([[.9,.8,.7]])
    chosen,_,_=select(c,L,dims,score,torch.ones_like(score,dtype=torch.bool));assert chosen.tolist()==[[0,2]]
    # Padding mask: reject invalid high score disjoint candidate.
    score=torch.tensor([[.95,.9,.8,.7]]); c=torch.tensor([[[.5,.5],[.55,.5],[.2,.2],[.8,.8]]]); L=torch.full((1,4),320.)
    valid=torch.tensor([[True,True,False,True]]); chosen,_,_=select(c,L,dims,score.masked_fill(~valid,-1),valid);assert chosen.tolist()==[[0,3]]
    # Actual boundary-adjusted geometry and batch/degenerate masks.
    c=torch.tensor([[[.01,.01],[.02,.02],[.95,.95]],[[.01,.01],[.02,.02],[.95,.95]]]); L=torch.full((2,3),320.); score=torch.tensor([[.95,.9,.8],[.9,-1.,-1.]])
    chosen,o,z=select(c,L,dims,score,torch.tensor([[True,True,True],[True,False,False]]));assert chosen[0].tolist()==[0,2];assert (o>=0).all() and (o+z<=1+1e-6).all();assert chosen[1].tolist()==[0,0]
    gt=torch.tensor([[.5,.5,.04,.04],[.5,.5,.04,.04]])
    q=quality_target(torch.tensor([[.5,.5],[.51,.5]]),torch.tensor([[.04,.04],[.1,.1]]),gt,.0125);assert q[0]==1 and q[1]<q[0]
    print('[PASS] compact selection: disjoint, fallback, valid mask, boundary, batch and gradients; box quality ranking')
    install_mock(); from .model import AGLP
    root=Path(__file__).resolve().parent.parent
    cfg=yaml.safe_load((root/'configs/experiments/aglp_jieou/uavcb_aglp_jieou_compact_top2_100e.yaml').read_text());m=cfg['model'];m.update(p3_channels=16,p2_channels=16,local_input=64);m['acri'].update(min_crop=32,max_crop=64,margin_px=3,range_softness=3,assist_prob=1.);m['alga'].update(channels=8,p2_channels=4)
    legacy=copy.deepcopy(cfg);legacy['decoupling']['enabled']=False
    torch.manual_seed(7); a=AGLP(legacy,pretrained=False,verbose=False)
    torch.manual_seed(7); b=AGLP(cfg,pretrained=False,verbose=False);same(a.state_dict(),b.state_dict())
    original=copy.deepcopy(cfg);original['model']['acri'].pop('compact_top2');old=AGLP(original,pretrained=False,verbose=False);b.load_state_dict(old.state_dict(),strict=True);a.load_state_dict(old.state_dict(),strict=True)
    batch=fake_batch(); blind={k:v for k,v in batch.items() if not any(x in k for x in ('bboxes','batch_idx','cls'))}
    for model in (a,b):model.eval();model.set_epoch(61)
    with torch.no_grad():
        pa,xa=a.predict(blind);pb,xb=b.predict(blind);same(pa,pb);same(xa,xb)
        p=xb['p'];assert p['origin'].shape==(2,2,2);assert p['extent'].shape==(2,2,2);assert not p['assisted'].any()
        assert ((p['extent'][...,0]*192>=32-1e-4)&(p['extent'][...,0]*192<=64+1e-4)).all()
        d=b.diagnostics(batch,xb);assert d['rgb_overlap_count']==0,d;assert d['roi_count']==4; assert 'rgb_topk_95' in d
    print('[PASS] strict state_dict compatibility; blind legacy/interface compact inference equal, fixed K=2, zero overlap on synthetic batch')
    for ep in (0,61):
        for model in (a,b):model.train();model.set_epoch(ep);model.zero_grad(set_to_none=True)
        torch.manual_seed(123);la,sa=a(batch);la.backward()
        torch.manual_seed(123);lb,sb=b(batch);lb.backward()
        same(la,lb);same(sa,sb)
        for (na,pa),(nb,pb) in zip(a.named_parameters(),b.named_parameters()):
            assert na==nb
            if pa.grad is not None:assert torch.isfinite(pa.grad).all(),na;same(pa.grad,pb.grad)
        print(f'[PASS] epoch {ep}: compact training loss and gradients finite, interface/legacy equal, assistance fraction={float(sa["gt_assisted"]):.3f}')
    # Force GT assistance with far-away predictions and confirm reselection.
    b.train(); b.set_epoch(0); p=b.acri
    with torch.no_grad():
        h,w=8,8; f=torch.rand(2,16,h,w); valid=torch.ones(2,h,w,dtype=torch.bool)
        r,t=p(f,f,valid,valid);r['logit'].fill_(-8);r['logit'][:,0]=8;r['quality'].fill_(8)
    p0,_=p.select_regions(r,t,batch,0,True);assert p0['assisted'][:,0].all(),p0['assisted']
    o,z=p0['origin'],p0['extent']; assert (iou(torch.cat((o[:,0],o[:,0]+z[:,0]),-1),torch.cat((o[:,1],o[:,1]+z[:,1]),-1))<=1e-6).all()
    print('[PASS] forced GT assistance then ROI2 reselection: no overlap on synthetic batch')

if __name__=='__main__':main()
