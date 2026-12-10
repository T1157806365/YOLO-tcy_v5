"""CPU smoke: real ACRI/ALGA/RF, mocked YOLO. No claim about actual AP."""
from pathlib import Path
import copy
import torch,yaml
from ._mock import install_mock,fake_batch

def main():
    torch.set_num_threads(2);torch.manual_seed(7);install_mock()
    from .model import AGLP
    c=yaml.safe_load(Path('configs/experiments/jiegou_v2/06_Full.yaml').read_text());m=c['model'];m['local_input']=64;m['acri'].update(min_crop=32,max_crop=96,margin_px=4,range_softness=4,center_sep_px=5,assist_prob=0.);m['alga'].update(channels=8,p2_channels=4);m['tir_reuse']['paired_gt_assist']=False
    batch=fake_batch();batch['tir_bboxes']=batch['rgb_semantic_bboxes'].clone();n=AGLP(c,False,False);n.set_epoch(60);n.eval();blind={k:v for k,v in batch.items() if not any(s in k for s in ('bboxes','batch_idx','cls'))}
    # Reference is the current configured route, not the historical p1 model.
    with torch.no_grad():raw0,x0=n.encode(blind,False)
    for ratio in (1.25,1.):
        reference=None
        for scope in ('local','global_fixed'):
            cc=copy.deepcopy(c);cc['model']['alga']['match_scope']=scope;cc['model']['tir_reuse']['prior_expand']=ratio;model=AGLP(cc,False,False);model.load_state_dict(n.state_dict(),strict=True);model.set_epoch(60);model.eval()
            calls=[];h=model.alga.tproj.register_forward_pre_hook(lambda module,args:calls.append(args[0].shape[0]))
            with torch.no_grad():raw,x=model.encode(blind,False);pred,xx=model.predict(blind);diag=model.diagnostics(batch,xx)
            h.remove();assert calls==([2,2] if scope=='global_fixed' else [4,4]),calls
            if scope=='local':reference=x
            else:
                for key in ('tir_origin','tir_extent','rgb','tir','tir_square_valid'):torch.testing.assert_close(x[key],reference[key],rtol=0,atol=0)
                for key in ('origin','extent','anchor'):torch.testing.assert_close(x['p'][key],reference['p'][key],rtol=0,atol=0)
            if scope==m['alga']['match_scope'] and ratio==m['tir_reuse']['prior_expand']:torch.testing.assert_close(raw,raw0,rtol=0,atol=0)
            assert raw.isfinite().all() and len(pred)==2 and diag['acquired_rois']==4
            model.train();loss,stats=model(batch);assert loss.isfinite();loss.backward();assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
            assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.alga.parameters())
            print('[PASS]',scope,ratio,'TIR match batch=',calls[0],'params=',sum(p.numel() for p in model.parameters()),'loss=',float(loss.detach()),flush=True)
    print('[PASS] configured route reproducible; same-architecture strict weight compatibility; same frozen crop across matching scopes; finite gradients; GT-free prediction')
if __name__=='__main__':main()
