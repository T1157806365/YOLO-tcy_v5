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

