"""Optional stage-wise optimization for original AGLP; no architecture changes."""
from copy import deepcopy
import math
import torch
from .optimizer_factory import settings

DEFAULT = dict(enabled=True, stage1_epochs=20, stage2_epochs=20,
               stage2_lr=0.001, stage3_global_lr=0.0001,
               stage3_align_lr=0.0003, stage3_local_lr=0.001,
               stage3_lrf=0.1, restore_stage1_best=True)

def config(cfg):
    s=cfg.get('stage_training', {})
    if not isinstance(s,dict): raise ValueError('stage_training must be mapping')
    if not isinstance(s.get('enabled',False),bool): raise ValueError('stage_training.enabled must be bool')
    if not s.get('enabled',False): return None
    if set(s)-set(DEFAULT): raise ValueError(f'Unknown stage_training fields: {set(s)-set(DEFAULT)}')
    s={**DEFAULT,**s}; t=cfg['train']
    for key in ('stage1_epochs','stage2_epochs'):
        if type(s[key]) is not int or s[key]<1: raise ValueError(key+' must be positive int')
    if s['stage1_epochs']+s['stage2_epochs']>=t['epochs']: raise ValueError('Need a nonempty stage3')
    for key in ('stage2_lr','stage3_global_lr','stage3_align_lr','stage3_local_lr','stage3_lrf'):
        v=s[key]
        if isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) or v<=0: raise ValueError('Invalid '+key)
    if s['stage3_lrf']>1: raise ValueError('stage3_lrf must be <=1')
    if not isinstance(s['restore_stage1_best'],bool): raise ValueError('restore_stage1_best must be bool')
    if not cfg['model'].get('ablation',{}).get('use_acri',True): raise ValueError('stage_training requires ACRI; disable for ablations without ACRI')
    return s

def role(name):
    if name.startswith(('global_rgb.','global_tir.','acri.')): return 'region'
    if name.startswith('alga.'): return 'align'
    return 'local'

def build(net,tc):
    s=settings(tc); buckets={}
    for name,p in net.named_parameters():
        if not p.requires_grad: continue
        decay=s['weight_decay'] if s['name']=='sgd' or (p.ndim>1 and not name.endswith('.bias')) else 0.
        buckets.setdefault((role(name),decay),[]).append(p)
    groups=[dict(params=ps,weight_decay=d,stage_role=r) for (r,d),ps in sorted(buckets.items())]
    if not any(g['stage_role']=='region' for g in groups): raise ValueError('No region parameters found')
    if s['name']=='sgd': return torch.optim.SGD(groups,lr=s['lr'],momentum=s['momentum'],nesterov=True)
    return torch.optim.AdamW(groups,lr=s['lr'],betas=s['betas'],eps=s['eps'])

class Schedule:
    def __init__(self,opt,tc,s):
        self.opt=opt; self.tc=tc; self.s=s; self.base=settings(tc)['lr']; self.last_epoch=0; self.set_epoch(0)
    def phase(self,e):
        a=self.s['stage1_epochs']; b=a+self.s['stage2_epochs']
        return 1 if e<a else (2 if e<b else 3)
    def set_epoch(self,e):
        self.last_epoch=e; s=self.s; t=self.tc; phase=self.phase(e)
        if phase==1:
            rate=self.base*(t['lrf']+(1-t['lrf'])*(1+math.cos(math.pi*e/t['epochs']))/2)
            rates=dict(region=rate,align=rate,local=rate)
        elif phase==2: rates=dict(region=0.,align=s['stage2_lr'],local=s['stage2_lr'])
        else:
            start=s['stage1_epochs']+s['stage2_epochs']; progress=min(1.,max(0.,(e-start)/max(1,t['epochs']-start-1)))
            f=s['stage3_lrf']+(1-s['stage3_lrf'])*(1+math.cos(math.pi*progress))/2
            rates=dict(region=s['stage3_global_lr']*f,align=s['stage3_align_lr']*f,local=s['stage3_local_lr']*f)
        for g in self.opt.param_groups: g['lr']=rates[g['stage_role']]
        return rates
    def step(self): self.set_epoch(self.last_epoch+1)
    def state_dict(self): return dict(last_epoch=self.last_epoch)
    def load_state_dict(self,state): self.set_epoch(int(state['last_epoch']))

def prepare(net,opt,sched,e,smoke=False):
    rates=sched.set_epoch(e); phase=sched.phase(e)
    # ACRI owns a reference to model.acri in the saved config. Copy before any runtime changes.
    net.acri.cfg=dict(net.cfg['model']['acri'])
    if smoke and phase==1: net.acri.cfg['assist_prob']=1.
    if phase>=2: net.acri.cfg['assist_prob']=0.
    if phase==2:
        # Keep requires_grad unchanged across DDP lifetime; discard region gradients
        # before unscale/clip/step, including momentum and weight decay updates.
        for name in ('global_rgb','global_tir','acri'):
            m=getattr(net,name,None)
            if m is not None: m.eval()
    return phase,rates

def discard_frozen(opt,phase):
    if phase!=2: return
    for g in opt.param_groups:
        if g['stage_role']=='region':
            for p in g['params']: p.grad=None

def restore_best(net,opt,path):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    if ck['architecture']!=net.architecture: raise ValueError('Stage1 checkpoint architecture mismatch')
    net.load_state_dict(ck['model'],strict=True)
    opt.state.clear()  # new momentum/Adam moments after rollback
    return ck['epoch']+1
