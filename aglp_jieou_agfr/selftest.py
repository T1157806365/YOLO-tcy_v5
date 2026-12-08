"""CPU synthetic test: actual ACRI/ALGA/RF, mocked YOLO. Run from project root."""
from pathlib import Path
import copy
import torch
import yaml
from ._mock import install_mock, fake_batch
from .tir_reuse import acquire, resolve, crop_packed


def main():
    torch.set_num_threads(2);install_mock()
    from .model import AGLP
    cfg=yaml.safe_load(Path('configs/experiments/aglp_jieou/agfr/uavcb_aglp_jieou_agfr_p1_26s_100e.yaml').read_text())
    m=cfg['model'];m.update(local_input=64);m['acri'].update(min_crop=32,max_crop=96,margin_px=4,range_softness=4,center_sep_px=5,assist_prob=1.)
    m['alga'].update(channels=8,p2_channels=4)
    batch=fake_batch();blind={k:v for k,v in batch.items() if not any(x in k for x in ('bboxes','batch_idx','cls'))}
    for level,early in [('p1',True),('p2',True),('p1',False)]:
        c=copy.deepcopy(cfg);c['model']['tir_reuse'].update(level=level,early_crop=early)
        n=AGLP(c,pretrained=False,verbose=False);n.train();n.set_epoch(60)
        calls=[];h=n.global_tir[n.tir_cut].register_forward_hook(lambda *args:calls.append(1))
        loss,stats=n(batch);assert torch.isfinite(loss);loss.backward();assert len(calls)==1
        assert n.removed_tir_params>0 and all(not list(x.parameters()) for x in n.detector.tir_backbone[:n.tir_cut+1])
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in n.global_tir[n.tir_cut].parameters())
        for k,p in n.named_parameters():
            if p.grad is not None:assert torch.isfinite(p.grad).all(),k
        h.remove();n.eval();n.set_epoch(60)
        with torch.no_grad():
            preds,x=n.predict(blind);diag=n.diagnostics(batch,x)
            assert len(preds)==2 and len(x['reuse_accept'])==4 and diag['agfr_total']==4
            assert all(torch.isfinite(q['bboxes']).all() for q in preds)
            assert torch.isfinite(x['g']['scale']).all() and not x['p']['assisted'].any()
            assert all(torch.isfinite(x['tir_aligned_features'][i]).all() for i in n.detector.fusion_indices)
        print(f'[PASS] {level} early={early}: real ACRI/ALGA/RF + mock YOLO forward/backward, one stem call, deleted prefix, blind inference/diagnostics')
    # Deterministic accepted + rejected windows, including mixed fallback gradient.
    feat=torch.rand(2,3,32,32,requires_grad=True);b=2;k=2
    centers=torch.tensor([[[.35,.35],[.75,.75]],[[.35,.35],[.75,.75]]]);ext=torch.full_like(centers,.2);anchor=torch.full_like(centers,.5)
    p=dict(origin=centers-ext/2,extent=ext,anchor=anchor,tir_center=centers,prior=ext)
    opts=dict(early_crop=True,prior_expand=1.25,max_side_ratio=1.5,guard_px=0.)
    a=acquire(feat,p,batch,m,opts,16);shift=centers.clone();shift[0,1,0]-=.3
    g=dict(det_center=shift.flatten(0,1),det_scale=ext.flatten(0,1),anchor=anchor.flatten(0,1))
    patch,o,z,accepted=resolve(a,g,p,batch,m,opts,16)
    assert accepted.tolist()==[True,False,True,True],accepted
    reference=crop_packed(a['source'],o.reshape(2,2,2),z.reshape(2,2,2),16)
    torch.testing.assert_close(patch,reference,atol=1e-6,rtol=1e-5)
    patch.sum().backward();assert torch.isfinite(feat.grad).all() and feat.grad.abs().sum()>0
    print('[PASS] mixed early crop / rejected ROI fallback exact feature sampling and gradient')
    print('[PASS] CPU synthetic checks only. Real YOLO/CUDA/DDP/AP not tested.')

if __name__=='__main__':main()
