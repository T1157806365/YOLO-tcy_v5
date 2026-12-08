"""Synthetic CPU integration test; no real YOLO or dataset accuracy claims."""
from pathlib import Path
import copy
import torch
import yaml
from .selftest import install_mock, fake_batch, same

def main():
    torch.set_num_threads(2);install_mock();from .model import AGLP
    root=Path(__file__).resolve().parent.parent
    cfg=yaml.safe_load((root/'configs/experiments/aglp_jieou/uavcb_aglp_jieou_compact_top1_100e.yaml').read_text())
    m=cfg['model'];m.update(p3_channels=16,p2_channels=16,local_input=64);m['acri'].update(min_crop=32,max_crop=64,margin_px=3,range_softness=3,assist_prob=1.);m['alga'].update(channels=8,p2_channels=4)
    old=copy.deepcopy(cfg);old['model']['acri']['topk']=2
    a=AGLP(old,pretrained=False,verbose=False);b=AGLP(cfg,pretrained=False,verbose=False);b.load_state_dict(a.state_dict(),strict=True)
    legacy=copy.deepcopy(cfg);legacy['decoupling']['enabled']=False;c=AGLP(legacy,pretrained=False,verbose=False);c.load_state_dict(b.state_dict(),strict=True)
    batch=fake_batch();blind={k:v for k,v in batch.items() if not any(x in k for x in ('bboxes','batch_idx','cls'))}
    for net in (b,c):net.eval();net.set_epoch(61)
    with torch.no_grad():
        pb,xb=b.predict(blind);pc,xc=c.predict(blind);same(pb,pc);same(xb,xc)
        assert xb['p']['origin'].shape==(2,1,2)
        assert xb['rgb'].shape==xb['tir'].shape==(2,3,64,64)
        assert not xb['p']['assisted'].any()
        assert b.diagnostics(batch,xb)['roi_count']==2
        d=b.diagnostics(batch,xb);assert d['rgb_top1']==d['rgb_topk'] and 'roi_pair_count' not in d
    print('[PASS] Top-1 strict weight loading, blind inference, actual one RGB/TIR crop per image, diagnostics, legacy/interface equality')
    for epoch in (0,61):
        for net in (b,c):net.train();net.set_epoch(epoch);net.zero_grad(set_to_none=True)
        torch.manual_seed(123);lb,sb=b(batch);lb.backward()
        torch.manual_seed(123);lc,sc=c(batch);lc.backward();same(lb,lc);same(sb,sc)
        assert torch.isfinite(lb)
        for (nb,pb),(nc,pc) in zip(b.named_parameters(),c.named_parameters()):
            assert nb==nc
            if pb.grad is not None:assert torch.isfinite(pb.grad).all(),nb;same(pb.grad,pc.grad)
        print(f'[PASS] epoch {epoch}: finite training/backward, legacy/interface equal')
    b.train();p=b.acri
    f=torch.rand(2,16,8,8);valid=torch.ones(2,8,8,dtype=torch.bool)
    with torch.no_grad():
        r,t=p(f,f,valid,valid);r['logit'].fill_(-8);r['logit'][:,0]=8;r['quality'].fill_(8);r['center'][:,0]=.01
    p0,_=p.select_regions(r,t,batch,0,True);assert p0['assisted'].all()
    p1,_=p.select_regions(r,t,batch,61,True);assert not p1['assisted'].any()
    print('[PASS] missed sole ROI GT assistance in warmup, off after warmup')
    for aa in (True,False):
        for gg in (True,False):
            for ff in ('reliability','add','concat'):
                cfg2=copy.deepcopy(cfg);cfg2['model']['ablation'].update(use_acri=aa,use_alga=gg,fixed_roi_size=64);cfg2['model']['fusion']=ff
                net=AGLP(cfg2,pretrained=False,verbose=False);net.train();net.set_epoch(0);loss,_=net(batch);assert torch.isfinite(loss);loss.backward()
                for name,param in net.named_parameters():
                    if param.grad is not None:assert torch.isfinite(param.grad).all(),name
                net.eval()
                with torch.no_grad():
                    _,xx=net.predict(blind);assert xx['rgb'].shape[0]==2;assert net.diagnostics(batch,xx)['roi_count']==2
    print('[PASS] 12 Top-1 ACRI/ALGA/fusion ablation combinations, training and inference')
if __name__=='__main__':main()
