"""Strict full-model weight transfer between AGFR-P1 and jiegou_v2.
Never import the optimizer/scheduler and never silently skip mismatched weights.
"""
import torch

ARCHS={'jiegou_v2','aglp_acri_alga_agfr_v1','aglp_acri_alga_agfr_lite_v2'}
def load_repair_weights(net,weights,cfg):
    ck=torch.load(weights,map_location='cpu',weights_only=False)
    if ck.get('architecture') not in ARCHS:raise ValueError('Expected jiegou_v2 / AGFR full checkpoint; got '+str(ck.get('architecture')))
    old=ck['config'];m=cfg['model'];om=old['model']
    for c in (m,om):
        if not(c.get('ablation',{}).get('use_acri',True) and c.get('ablation',{}).get('use_alga',True) and c.get('fusion')=='reliability'):
            raise ValueError('Repair transfer is only for full ACRI+ALGA+RF models')
    if old['data']!=cfg['data']:raise ValueError('Data configuration mismatch')
    for key in ('name','nc','local_input','min_visible'):
        if om.get(key)!=m.get(key):raise ValueError('Model configuration mismatch: '+key)
    if om['tir_reuse']['level']!=m['tir_reuse']['level']:raise ValueError('TIR reuse depth mismatch')
    for section,allowed in [('acri',{'assist_prob','assist_epochs'}),('alga',{'match_scope','moment_blend'})]:
        a={k:v for k,v in om[section].items() if k not in allowed};b={k:v for k,v in m[section].items() if k not in allowed}
        if a!=b:raise ValueError('Unexpected '+section+' config mismatch: '+str(sorted(k for k in a.keys()|b.keys() if a.get(k)!=b.get(k))))
    state=ck['model'];target=net.state_dict();extra=set(state)-set(target)
    # The original AGFR checkpoint can contain discarded, unused global tails.
    def unused(k):
        p=k.split('.');return len(p)>2 and p[0] in ('global_rgb','global_tir') and p[1].isdigit() and int(p[1])>net.p3
    if any(not unused(k) for k in extra):raise ValueError('Unexpected checkpoint entries: '+str(sorted(k for k in extra if not unused(k))[:20]))
    net.load_state_dict({k:v for k,v in state.items() if k not in extra},strict=True)
    return ck
