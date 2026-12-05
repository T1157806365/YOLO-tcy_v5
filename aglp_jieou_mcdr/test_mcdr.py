"""CPU synthetic regression with real ACRI/ALGA, mock YOLO. No dataset/GPU/AP claim."""
import copy
from pathlib import Path
import torch
import yaml
from .mock_utils import fake_batch, install_mock
from .geometry import grid
from .mcdr import select_regions, packed_labels, explicit_pairs, roi_pair_gt, diagnostics, summary

def cfg():
    p=Path(__file__).resolve().parent.parent/'configs/experiments/aglp_jieou/uavcb_aglp_jieou_mcdr_100e.yaml'
    c=yaml.safe_load(p.read_text());m=c['model'];m.update(p3_channels=16,p2_channels=16,local_input=64);m['acri'].update(min_crop=32,max_crop=96,margin_px=4,range_softness=4,center_sep_px=5,assist_prob=1.);m['alga'].update(channels=8,p2_channels=4);m['acri']['mcdr'].update(duplicate_center_px=5.,match_cosine=.6,match_margin=.01);return c

def field(b=2,h=8,w=8):
    g=grid(h,w,torch.zeros(1)).reshape(1,-1,2).repeat(b,1,1);n=h*w
    return dict(logit=torch.full((b,n),-10.),initial=torch.full((b,n),-10.),center=g.clone(),wh=torch.full((b,n,2),.035),sigma=torch.full((b,n,2),.005),quality=torch.full((b,n),6.),desc=torch.nn.functional.normalize(torch.randn(b,n,32),dim=-1),valid=torch.ones(b,n,dtype=torch.bool),grid=g,hw=(h,w))

def peak(f,i,j):f['logit'][i,j]=8.;f['initial'][i,j]=8.

def main():
    torch.set_num_threads(2);torch.manual_seed(7);install_mock();from .model import AGLP
    c=cfg();batch=fake_batch();a=c['model']['acri'];r=field();t=field();peak(r,0,18);peak(r,1,9);peak(r,1,54);peak(t,0,18);peak(t,1,9);peak(t,1,54)
    t['desc'][0,18]=r['desc'][0,18];t['desc'][1,9]=r['desc'][1,9];t['desc'][1,54]=r['desc'][1,54]
    blind={k:v for k,v in batch.items() if not any(z in k for z in ('bboxes','batch_idx','cls'))}
    p,_,own,_=select_regions(r,t,blind,99,False,a);assert own.bincount().tolist()==[1,2],own
    print('[PASS] one target and two distant targets produce 1/2 actual ROIs; blind inference')
    peak(t,0,55);t['desc'][0,55]=r['desc'][0,55]
    p,_,own,_=select_regions(r,t,blind,99,False,a);assert own.bincount().tolist()==[2,2],own;assert (p['thermal_seed']>=0).any()
    print('[PASS] TIR-only candidate rescue adds distinct RGB ROI through descriptor retrieval')
    peak(r,1,14);peak(t,1,14);t['desc'][1,14]=r['desc'][1,14]
    p,_,own,_=select_regions(r,t,blind,99,False,a);assert own.bincount().tolist()==[2,3],own
    print('[PASS] three distinct targets produce three actual ROIs; mixed 2/3 batch')
    b=copy.deepcopy(batch);b['rgb_bboxes']=torch.cat((b['rgb_bboxes'],torch.tensor([[.15,.85,.02,.02]])));b['rgb_semantic_bboxes']=b['rgb_bboxes'].clone();b['rgb_batch_idx']=torch.tensor([0,1,1]);b['rgb_cls']=torch.zeros(3,1);b['tir_bboxes']=torch.cat((b['tir_bboxes'],torch.tensor([[.1,.8,.03,.02]])));b['tir_batch_idx']=torch.tensor([0,1,1]);b['tir_cls']=torch.zeros(3,1)
    assert len(explicit_pairs(b,1)[0])==0;b['rgb_instance_id']=torch.tensor([1,2,3]);b['tir_instance_id']=torch.tensor([1,2,3]);assert len(explicit_pairs(b,1)[0])==2
    print('[PASS] multi-instance labels; explicit IDs required for ambiguous geometry pairs')
    model=AGLP(c,pretrained=False,verbose=False);model.eval();model.set_epoch(99)
    with torch.no_grad():
        preds,x=model.predict(blind);assert len(preds)==2;assert x['rgb'].shape[0]==len(x['owner']);assert x['tir'].shape[0]==len(x['owner']);assert not x['p']['assisted'].any();assert all(torch.isfinite(v).all() for p in preds for v in p.values());cnt=model.diagnostics(batch,x);assert summary(cnt)['mean_roi_count']>=1
        # No GT available in actual predict; diagnostics receives GT only afterward.
        assert len(model.predict({k:v for k,v in b.items() if not any(z in k for z in ('bboxes','batch_idx','cls','instance_id'))})[0])==2
    print('[PASS] complete real ACRI/ALGA + mock detector inference, packed crops, prediction merge and diagnostics')
    for epoch,data in [(0,b),(99,b)]:
        model.train();model.set_epoch(epoch);model.zero_grad(set_to_none=True);loss,stats=model(data);assert torch.isfinite(loss),stats;loss.backward()
        for name,param in model.named_parameters():
            if param.grad is not None:assert torch.isfinite(param.grad).all(),name
        assert 1<=float(stats['mean_roi_count'])<=a['mcdr']['max_rois'];torch.optim.SGD(model.parameters(),lr=.001).step()
        print('[PASS] finite training loss/gradients and optimizer step at epoch',epoch)
    # Empty labels / unknown multi pairs must not crash or fabricate pairs.
    b.pop('rgb_instance_id');b.pop('tir_instance_id');model.train();model.zero_grad(set_to_none=True);loss,_=model(b);assert torch.isfinite(loss);loss.backward()
    print('[PASS] mixed batch with unknown multi-target pairs: training without fabricated pair supervision')
    for key in ('rgb_bboxes','rgb_semantic_bboxes','tir_bboxes','rgb_batch_idx','tir_batch_idx','rgb_cls','tir_cls'):b[key]=b[key][:0]
    model.zero_grad(set_to_none=True);loss,_=model(b);assert torch.isfinite(loss);loss.backward()
    print('[PASS] empty-GT batch finite training loss and backward')
    from .mcdr import packed_crop
    from .geometry import sample
    image=torch.rand(3,3,20,20);own=torch.tensor([0,1,1,1,2,2]);coords=torch.rand(6,8,8,2)
    torch.testing.assert_close(packed_crop(image,coords,own),sample(image.index_select(0,own),coords))
    print('[PASS] grouped packed crop preserves owner order and matches repeated-image reference')
    from .alga_dmls import whole_roi_correlation
    rr=torch.rand(4,8,8,8);tt=torch.rand(2,8,8,8);prob=torch.rand(4,1,8,8);anc=torch.rand(4,2);scale=torch.full((4,2),.5);tm=torch.ones(2,8,8,dtype=torch.bool);ac=c['model']['alga']
    old=whole_roi_correlation(rr,tt,prob,anc,scale,tm,2,ac);new=whole_roi_correlation(rr,tt,prob,anc,scale,tm,1,ac,owner=torch.tensor([0,0,1,1]));torch.testing.assert_close(old,new)
    print('[PASS] owner-aware FFT correlation equals fixed-K reference for identical crops')
if __name__=='__main__':main()
