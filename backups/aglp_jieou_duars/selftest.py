#!/usr/bin/env python3
"""CPU equivalence check with real ACRI/ALGA, mock YOLO backbone/head. No real training."""
import copy,sys,types
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path.cwd()))
import torch
from torch import nn
import torch.nn.functional as F
import yaml

class MockDetector(nn.Module):
    def __init__(self,**kwargs):
        super().__init__();self.end2end=True;self.fusion_indices=[4,6,10];self.backbone_len=11;self.args=SimpleNamespace();self.calls={'rgb':0,'tir':0}
        def layers():
            mods=[]
            for i in range(11):
                cin=3 if i==0 else 16;s=2 if i in (0,1,3,5,7) else 1
                mods.append(nn.Sequential(nn.Conv2d(cin,16,3,padding=1,stride=s,bias=False),nn.BatchNorm2d(16),nn.SiLU()))
            return mods
        self.model=nn.ModuleList(layers()+[nn.Conv2d(16,1,1)]);self.tir_backbone=nn.ModuleList(layers())
    @staticmethod
    def _run_layers(layers,x):
        out=[]
        for m in layers:x=m(x);out.append(x)
        return x,out
    def forward_rgb_backbone(self,x):self.calls['rgb']+=1;return self._run_layers(list(self.model)[:11],x)[1]
    def forward_tir_backbone(self,x):self.calls['tir']+=1;return self._run_layers(self.tir_backbone,x)[1]
    def forward_head(self,features):return self.model[-1](features[4]+F.interpolate(features[6],size=features[4].shape[-2:])+F.interpolate(features[10],size=features[4].shape[-2:]))
    def loss(self,batch,preds):return preds.square().mean(),None


def mock_postprocess(raw,detector,conf,iou,max_det):
    return [dict(bboxes=raw.new_tensor([[12.,12.,32.,32.],[20.,20.,42.,42.]]),conf=raw.new_tensor([.8,.7]),cls=raw.new_zeros(2)) for _ in raw]


def install_mock():
    models=types.ModuleType('models');models.__path__=[];mod=types.ModuleType('models.rgbt_model');mod.RGBTDetectionModel=MockDetector
    eng=types.ModuleType('engine');eng.__path__=[];ev=types.ModuleType('engine.evaluator');ev.postprocess_predictions=mock_postprocess
    sys.modules.update({'models':models,'models.rgbt_model':mod,'engine':eng,'engine.evaluator':ev})



def fake_batch():
    b=2;return dict(rgb_img=torch.rand(b,3,192,192),rgb_semantic_img=torch.rand(b,3,64,64),tir_img=torch.rand(b,3,64,64),rgb_ratio_pad=[dict(ratio=3.,pad=(0,24))]*b,rgb_semantic_ratio_pad=[dict(ratio=1.,pad=(0,8))]*b,tir_ratio_pad=[dict(ratio=1.,pad=(0,0))]*b,rgb_ori_shape=[(48,64)]*b,tir_ori_shape=[(64,64)]*b,rgb_bboxes=torch.tensor([[.4,.4,.03,.02],[.7,.6,.05,.04]]),rgb_semantic_bboxes=torch.tensor([[.4,.4,.03,.02],[.7,.6,.05,.04]]),tir_bboxes=torch.tensor([[.8,.6,.04,.03],[.3,.5,.07,.03]]),rgb_batch_idx=torch.arange(b),tir_batch_idx=torch.arange(b),rgb_cls=torch.zeros(b,1),tir_cls=torch.zeros(b,1))


def same(a,b,path='root'):
    if torch.is_tensor(a):
        assert torch.equal(a,b), f'{path}: max diff {float((a.float()-b.float()).abs().max()) if a.numel() else 0}'
    elif isinstance(a,dict):
        assert a.keys()==b.keys(),path
        for k in a:same(a[k],b[k],path+'.'+str(k))
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):same(x,y,path+'.'+str(i))
    else:assert a==b,path

def main():
    torch.set_num_threads(2);install_mock();from .model import AGLP
    cfg=yaml.safe_load(next((Path(__file__).resolve().parent.parent/'configs/experiments/aglp_jieou').glob('*.yaml')).read_text());m=cfg['model'];m.update(p3_channels=16,p2_channels=16,local_input=64);m['acri'].update(min_crop=32,max_crop=96,margin_px=4,range_softness=4,center_sep_px=5,assist_prob=1.)
    m['alga'].update(channels=8,p2_channels=4)
    old_cfg=copy.deepcopy(cfg);old_cfg['decoupling']['enabled']=False
    torch.manual_seed(7);old=AGLP(old_cfg,pretrained=False,verbose=False)
    torch.manual_seed(7);new=AGLP(cfg,pretrained=False,verbose=False)
    same(old.state_dict(),new.state_dict(),'initial weights');new.load_state_dict(old.state_dict(),strict=True)
    print('[PASS] identical state_dict keys, initial values and parameter count; strict legacy loading')
    batch=fake_batch();old.eval();new.eval();old.set_epoch(61);new.set_epoch(61)
    blind={k:v for k,v in batch.items() if not any(x in k for x in ('bboxes','batch_idx','cls'))}
    with torch.no_grad():
        p0,x0=old.predict(blind);p1,x1=new.predict(blind);same(p0,p1,'pred');same(x0,x1,'intermediates');same(old.diagnostics(batch,x0),new.diagnostics(batch,x1),'diagnostics')
        r0,_=old.encode(blind,False);r1,_=new.encode(blind,False);same(r0,r1,'raw head')
    print('[PASS] bitwise identical blind inference: all intermediate tensors, raw head, final detections, diagnostics')
    for epoch in (0,61):
        old.train();new.train();old.set_epoch(epoch);new.set_epoch(epoch)
        old.zero_grad(set_to_none=True);new.zero_grad(set_to_none=True)
        torch.manual_seed(123);l0,s0=old(batch);rng0=torch.random.get_rng_state();l0.backward()
        torch.manual_seed(123);l1,s1=new(batch);rng1=torch.random.get_rng_state();l1.backward()
        same(l0,l1,'loss');same(s0,s1,'loss stats');same(rng0,rng1,'RNG')
        for (n0,p0),(n1,p1) in zip(old.named_parameters(),new.named_parameters()):
            assert n0==n1
            if p0.grad is None:assert p1.grad is None,n0
            else:
                assert torch.isfinite(p0.grad).all(),n0;same(p0.grad,p1.grad,n0+'.grad')
        same(old.state_dict(),new.state_dict(),'buffers and parameters')
        print(f'[PASS] epoch {epoch}: bitwise identical training loss, gradients, BN buffers and RNG (GT assist {epoch==0})')
        # Exact same SGD update on both paths.
        torch.optim.SGD(old.parameters(),lr=.005,momentum=.937,weight_decay=.0005,nesterov=True).step();torch.optim.SGD(new.parameters(),lr=.005,momentum=.937,weight_decay=.0005,nesterov=True).step();same(old.state_dict(),new.state_dict(),'updated parameters')
    print('[PASS] exact SGD updates; CPU synthetic mock detector, no real YOLO/CUDA/AP verified')
    from .optimizer_factory import build_optimizer,check_resume_optimizer
    from .settings import model_signature
    legacy=copy.deepcopy(cfg['model']);legacy.pop('ablation');legacy.pop('fusion');assert model_signature(legacy)==model_signature(cfg['model'])
    for a in (True,False):
        for g in (True,False):
            for f in ('reliability','add','concat'):
                c=copy.deepcopy(cfg);c['model']['ablation'].update(use_acri=a,use_alga=g,fixed_roi_size=64);c['model']['fusion']=f
                n=AGLP(c,pretrained=False,verbose=False);n.train();n.set_epoch(0);torch.manual_seed(123)
                loss,stats=n(batch);assert torch.isfinite(loss);loss.backward()
                for name,param in n.named_parameters():
                    if param.grad is not None:assert torch.isfinite(param.grad).all(),name
                assert not hasattr(n.alga,'refine')
                assert isinstance(n.acri, __import__(__package__+'.acri',fromlist=['ACRI']).ACRI)==a
                assert isinstance(n.alga, __import__(__package__+'.alga',fromlist=['ALGA']).ALGA)==g
                if not g:assert not len(n.fusion_gate)
                for opt_name in ('SGD','AdamW'):
                    tc=copy.deepcopy(c['train']);tc['optimizer']=opt_name;opt=build_optimizer(n,tc);opt.step();check_resume_optimizer(tc,tc)
                n.eval();n.set_epoch(61)
                with torch.no_grad():
                    for mode in ('full','rgb_only_fusion','tir_only_fusion'):
                        n._fusion_test_mode=mode;pred,x=n.predict(blind);assert not x['p']['assisted'].any();assert torch.isfinite(x['g']['scale']).all();assert len(pred)==len(batch['rgb_img']);assert all(torch.isfinite(q['bboxes']).all() for q in pred)
                        if not g:
                            torch.testing.assert_close(x['g']['center'],(x['p']['origin']+x['p']['anchor']*x['p']['extent']).reshape(-1,2));torch.testing.assert_close(x['g']['scale'],x['p']['extent'].reshape(-1,2))
                        else:same(x['g']['center'],x['g']['p2_center']);same(x['g']['scale'],x['g']['moment_scale'])
                    diag=n.diagnostics(batch,x);assert all(__import__('math').isfinite(v) for v in diag.values())
                print(f'[PASS] ACRI={a} ALGA={g} fusion={f}: finite losses/gradients, SGD+AdamW, 3 inference modes, diagnostics')
    tc=copy.deepcopy(cfg['train']);tc['optimizer']='AdamW'
    try:check_resume_optimizer(cfg['train'],tc)
    except ValueError:pass
    else:raise AssertionError('cross optimizer resume not blocked')
    print('[PASS] legacy default model signature; incompatible optimizer resume blocked')
if __name__=='__main__':main()
