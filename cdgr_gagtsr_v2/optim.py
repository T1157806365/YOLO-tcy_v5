"""Single facade for existing AMP/DDP runner: SGD detector + AdamW SR.
Both child groups are exposed to GradScaler and LambdaLR, so overflow handling,
accumulation and scheduler semantics remain those of the original runner.
"""
import torch

class JointOptimizer(torch.optim.Optimizer):
    def __init__(self,main,sr):
        self.main=main;self.sr=sr
        super().__init__([{'params':g['params'],'lr':g['lr']} for opt in (main,sr) for g in opt.param_groups],{})
        self.param_groups=self.main.param_groups+self.sr.param_groups
    def step(self,closure=None):
        if closure is not None:raise ValueError('JointOptimizer does not support closures')
        self.main.step();self.sr.step()
    def zero_grad(self,set_to_none=True):
        self.main.zero_grad(set_to_none=set_to_none);self.sr.zero_grad(set_to_none=set_to_none)
    def state_dict(self):
        return {'format':'gagtsr_v2_joint_optim','main':self.main.state_dict(),'sr':self.sr.state_dict()}
    def load_state_dict(self,state_dict):
        if state_dict.get('format')!='gagtsr_v2_joint_optim':raise ValueError('Cannot resume V2 from old optimizer state')
        self.main.load_state_dict(state_dict['main']);self.sr.load_state_dict(state_dict['sr']);self.param_groups=self.main.param_groups+self.sr.param_groups

def build_joint_optimizer(net,cfg):
    tc=cfg['train']; c=cfg['model']['tir_roi_gagtsr']
    if str(tc.get('optimizer','SGD')).lower()!='sgd':raise ValueError('V2 requires SGD for detector')
    sr=[p for p in net.sr.parameters() if p.requires_grad];ids={id(p) for p in sr}
    main=[p for p in net.parameters() if p.requires_grad and id(p) not in ids]
    assert main and sr and not (ids & {id(p) for p in main})
    a=torch.optim.SGD(main,lr=float(tc['lr0']),momentum=float(tc.get('momentum',.937)),weight_decay=float(tc.get('weight_decay',.0005)),nesterov=True)
    b=torch.optim.AdamW(sr,lr=float(c['sr_lr']),weight_decay=float(c['sr_weight_decay']),eps=1e-8)
    return JointOptimizer(a,b)
