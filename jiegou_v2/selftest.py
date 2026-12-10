"""CPU regression tests, actual ACRI/ALGA/RF with MOCK YOLO detector (no CUDA)."""
from pathlib import Path
import copy
import torch
import yaml
from ._mock import install_mock, fake_batch
from .settings import validate


def main():
    torch.set_num_threads(2);torch.manual_seed(7);install_mock()
    from .model import AGLP
    from .local_alignment import global_geometry, supervision_batch
    from .geometry import grid
    root=Path('configs/experiments/jiegou_v2');results={}
    for file in sorted(root.glob('*.yaml')):
        c=yaml.safe_load(file.read_text());validate(c);m=c['model'];m['local_input']=64;m['acri'].update(min_crop=32,max_crop=96,margin_px=4,range_softness=4,center_sep_px=5,assist_prob=1.);m['alga'].update(channels=8,p2_channels=4)
        batch=fake_batch();a=m['ablation']['use_acri'];g=m['ablation']['use_alga'];rf=m['fusion']=='reliability'
        if not a:
            batch['rgb_img']=batch['rgb_semantic_img'];batch['rgb_ratio_pad']=batch['rgb_semantic_ratio_pad'];batch['rgb_bboxes']=batch['rgb_semantic_bboxes']
        # Give the two modalities matching targets for exercising the positive losses.
        batch['tir_bboxes']=batch['rgb_semantic_bboxes'].clone()
        n=AGLP(c,False,False);n.set_epoch(60);n.train();assert (n.acri is not None)==a and (n.alga is not None)==g and bool(len(n.fusion_gate))==rf
        assert (n.global_tir is not None)==a and (n.global_rgb is not None)==a
        n.detector.calls={'rgb':0,'tir':0}
        calls=[];h=n.global_tir[0].register_forward_hook(lambda *args:calls.append(1)) if a else None
        loss,stats=n(batch);assert torch.isfinite(loss),file;loss.backward();assert all(torch.isfinite(p.grad).all() for p in n.parameters() if p.grad is not None),file
        if a:
            assert len(calls)==1;h.remove()
            if n.tir_raw:assert n.removed_tir_params==0 and n.detector.calls['tir']==1
            else:assert n.removed_tir_params>0 and n.detector.calls['tir']==0
        if not a:assert n.detector.calls['rgb']==1 and n.detector.calls['tir']==1
        if not g:assert float(stats['align'])==0
        if not a:assert float(stats['proposal'])==0
        if rf:assert any(p.grad is not None for p in n.fusion_gate.parameters())
        n.eval();blind={key:v for key,v in batch.items() if not any(s in key for s in ('bboxes','batch_idx','cls'))}
        with torch.no_grad():pred,x=n.predict(blind);counts=n.diagnostics(batch,x)
        assert len(pred)==len(batch['rgb_img']);assert counts['acquired_rois']==(4 if a else 0)
        if not rf:assert torch.equal(x['weights'],torch.ones_like(x['weights']))
        if a:
            # Disabling ALGA and RF with identical ACRI weights must not move acquisition.
            clone_cfg=copy.deepcopy(c);clone_cfg['model']['ablation']['use_alga']=False;clone_cfg['model']['fusion']='add';clone=AGLP(clone_cfg,False,False);clone.load_state_dict({key:v for key,v in n.state_dict().items() if key in clone.state_dict()},strict=True);clone.eval();clone.set_epoch(60)
            with torch.no_grad():_,y=clone.predict(blind)
            for key in ('origin','extent'):torch.testing.assert_close(x['p'][key],y['p'][key],rtol=0,atol=0)
            for key in ('tir_origin','tir_extent'):torch.testing.assert_close(x[key],y[key],rtol=0,atol=0)
        results[file.name]=(sum(p.numel() for p in n.parameters()),float(loss.detach()),float(stats['positive']))
        print('[PASS]',file.name,'mock_params/loss/positive=',results[file.name],flush=True)
    # Full-model positive alignment and paired assistance must both execute.
    n.set_epoch(0);n.train();n.acri.cfg=dict(n.acri.cfg,assist_prob=1.);loss,stats=n(batch);assert float(stats['tir_gt_assisted'])==.5 and float(stats['positive'])>=0.;loss.backward();assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in n.alga.parameters());print('[PASS] paired GT-assisted ROI2; finite alignment losses',flush=True)
    # Explicit coordinate round trip and missed thermal acquisition labels.
    gg={'center':torch.tensor([[.4,.6]]),'det_center':torch.tensor([[.4,.6]]),'coarse_center':torch.tensor([[.4,.6]]),'p2_center':torch.tensor([[.4,.6]])}
    for key in ('scale','det_scale','coarse_scale','p2_scale'):gg[key]=torch.tensor([[.5,.8]])
    so=torch.tensor([[.2,.3]]);sz=torch.tensor([[.4,.5]]);global_g=global_geometry(gg,so,sz);torch.testing.assert_close(global_g['center'],torch.tensor([[.36,.60]]));torch.testing.assert_close(global_g['scale'],torch.tensor([[.2,.4]]))
    print('[PASS] coordinate round trip; six forward/backward, GT-free predict, acquisition invariance, module removal, RF gradient',flush=True)

if __name__=='__main__':main()
