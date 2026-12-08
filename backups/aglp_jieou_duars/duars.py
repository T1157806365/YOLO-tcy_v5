"""Detection-utility-guided adaptive ROI size, training-only paired probes."""
from contextlib import contextmanager
import torch
from torch import nn
import torch.nn.functional as F
from .geometry import box_edges, visible, local_labels
from .region_interface import RegionGeometry, ReferenceQuery, SemanticField, PriorSettings


class ScaleUtility(nn.Module):
    def __init__(self, dim, cfg):
        super().__init__()
        self.cfg = cfg
        self.head = nn.Sequential(nn.LayerNorm(dim + 8), nn.Linear(dim + 8, cfg['hidden']), nn.SiLU(), nn.Linear(cfg['hidden'], len(cfg['scales']) + 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.head[-1].bias.data[0] = 2.0  # original-size option initially preferred

    def forward(self, ro, p, query, batch, epoch):
        h,w = batch['rgb_img'].shape[-2:]
        dims = p['extent'].new_tensor([w,h])
        ids = p['selected_index']
        z = ro['duars_query'].gather(1, ids[...,None].expand(-1,-1,ro['duars_query'].shape[-1])).detach().float()
        base = p['extent'][...,0].detach()*w
        wh = query.target_wh.detach().float()
        extras = torch.cat((wh, p['selected_error'].detach(), p['selected_center'].detach(), (base/w)[...,None], p['selected_quality'][...,None].detach()),-1)
        logits = self.head(torch.cat((z,extras),-1).float()).float()
        refs = base.new_tensor(self.cfg['scales']).view(1,1,-1).expand(*base.shape,-1)
        sizes = torch.cat((base[...,None],refs),-1)
        probs = (logits / self.cfg['prediction_temperature']).softmax(-1)
        learned = (probs * sizes).sum(-1)
        alpha = 0. if getattr(self,'force_original',False) else min(1., max(0., (epoch+1-self.cfg['warmup_epochs'])/max(1,self.cfg['ramp_epochs'])))
        side = torch.where(p['assisted'],base,base + alpha*(learned-base))
        # Preserve EXACT original geometry until the learned policy is enabled.
        selected = replace_sizes(p, side.detach(), dims) if alpha > 0 else dict(p)
        return selected, dict(logits=logits,sizes=sizes,base=base,learned=learned,side=side,alpha=alpha,original=p,dims=dims,probs=probs)


def replace_sizes(p, side, dims):
    q = dict(p)
    ext = side[...,None]/dims
    origin = torch.minimum((p['selected_center']-ext/2).clamp_min(0),1-ext)
    # Preserve unchanged crops, including original GT-assist jitter and boundary behavior.
    same = (side == p['extent'][...,0]*dims[0]) | p['assisted']
    ext = torch.where(same[...,None],p['extent'],ext)
    origin = torch.where(same[...,None],p['origin'],origin)
    anchor = ((p['selected_center']-origin)/ext.clamp_min(1e-8)).clamp(.01,.99)
    q.update(origin=origin,extent=ext,anchor=torch.where(same[...,None],p['anchor'],anchor),pred_extent=ext)
    return q


def coverage_loss(info,batch,min_visible):
    # Backpropagates into the size predictor, not into original ACRI.
    p=info['original']; dims=info['dims']; side=info['learned']; q=replace_sizes(p,side,dims)
    losses=[]
    for i in range(len(side)):
        gt=box_edges(batch['rgb_bboxes'][batch['rgb_batch_idx']==i])
        if not len(gt): continue
        old=visible(gt[:,None],torch.cat((p['origin'][i],p['origin'][i]+p['extent'][i]),-1)[None])
        new=visible(gt[:,None],torch.cat((q['origin'][i],q['origin'][i]+q['extent'][i]),-1)[None])
        mask=(old>=min_visible)&~p['assisted'][i][None]
        if mask.any(): losses.append(F.relu(old.detach()-new)[mask].mean()+(1-new[mask]).mean()*.25)
    return torch.stack(losses).mean() if losses else info['logits'].sum()*0.


def single_batch(batch,i):
    # Only fields consumed by local encode / masks / native detector labels.
    q={key:batch[key][i:i+1] for key in ('rgb_img','tir_img','rgb_semantic_img','tir_ratio_pad','tir_ori_shape','rgb_ratio_pad','rgb_semantic_ratio_pad','rgb_ori_shape')}
    for mod in ('rgb','tir'):
        mask=batch[mod+'_batch_idx']==i
        q[mod+'_batch_idx']=torch.zeros_like(batch[mod+'_batch_idx'][mask])
        for suffix in ('bboxes','cls'):
            key=mod+'_'+suffix
            if key in batch:q[key]=batch[key][mask]
    if 'rgb_semantic_bboxes' in batch:q['rgb_semantic_bboxes']=batch['rgb_semantic_bboxes'][batch['rgb_batch_idx']==i]
    return q


def one_regions(p,i,b):
    return {key:(value[i:i+1] if torch.is_tensor(value) and value.ndim and value.shape[0]==b else value) for key,value in p.items() if key not in ('aux','rq_info')}


def one_field(t,i):
    return SemanticField(**{key:(value[i:i+1].detach() if torch.is_tensor(value) else value) for key,value in vars(t).items()})


@contextmanager
def probe_mode(net):
    # Eval backbone/BN/dropout; native Detect returns training-format raw outputs.
    states=[(m,m.training) for m in net.modules()]
    try:
        net.eval()
        net.detector.model[-1].training=True
        yield
    finally:
        for m,flag in states:m.training=flag


@torch.no_grad()
def measure(net,batch,p,query,tfield,t,t2,tm):
    # Exact original TIR prior recalculated from changed RGB ROI coordinates.
    geo=RegionGeometry.from_mapping(p)
    with torch.autocast(device_type=t.device.type,enabled=False):
        prior=net.alga.prepare_prior(geo,query,tfield,PriorSettings.from_legacy(net.cfg['model']['acri']))
    raw,x=net._encode_local(batch,False,t,t2,tm,{**p,**prior},{**geo.as_dict(),**prior})
    labels=local_labels(batch,p['origin'],p['extent'],net.min_visible)
    labels.update(rgb_img=x['rgb'],tir_img=x['tir'])
    det,_=net.detector.loss(labels,preds=raw)
    det=det.float().sum()/net.num_rois
    gt=box_edges(batch['rgb_bboxes'])
    rect=torch.cat((p['origin'][0],p['origin'][0]+p['extent'][0]),-1)
    cov=visible(gt[:,None],rect[None])
    return det, cov


def probe(net,batch,info,query,to,t,t2,tm):
    cfg=net.duars.cfg; logits=info['logits']; zero=logits.sum()*0.; scalar=logits.new_zeros(())
    stats=dict(duars_probe=scalar,duars_probe_win=scalar,duars_probe_delta=scalar,duars_utility=zero.detach())
    step=getattr(net,'duars_step',0); net.duars_step=step+1
    if step % cfg['probe_interval'] or net.epoch+1<cfg['probe_start_epoch']:return zero,stats
    p=info['original']; b=len(batch['rgb_img']); k=net.num_rois
    # Cycle through eligible, non-assisted candidates and absolute scale anchors.
    rank=int(__import__('os').environ.get('RANK','0')); turn=step//cfg['probe_interval']+net.epoch+rank
    possible=[]
    for i in range(b):
        gt=batch['rgb_bboxes'][batch['rgb_batch_idx']==i]
        if not len(gt):continue
        # Ignore arbitrary background-only centers; keep candidates near a GT.
        distance=(p['selected_center'][i,:,None]-gt[None,:,:2]).abs().amax(-1).amin(-1)
        for j in range(k):
            if not bool(p['assisted'][i,j]) and float(distance[j])<=net.cfg['model']['acri']['positive_radius']:possible.append((i,j))
    if not possible:return zero,stats
    i,j=possible[turn%len(possible)]; n=len(cfg['scales']); option=1+(turn//2)%n
    if abs(float(info['sizes'][i,j,option]-info['base'][i,j]))<1.:option=1+option%n
    sub=single_batch(batch,i); original=one_regions(p,i,b)
    query1=ReferenceQuery(query.descriptor[i:i+1].detach(),query.target_wh[i:i+1].detach())
    field=one_field(SemanticField.from_mapping(to),i)
    alt_side=info['base'][i:i+1].detach().clone();alt_side[0,j]=info['sizes'][i,j,option].detach()
    alt=replace_sizes(original,alt_side,info['dims'])
    with torch.no_grad(),probe_mode(net):
        da,ca=measure(net,sub,original,query1,field,t[i:i+1].detach(),t2[i:i+1].detach(),tm[i:i+1])
        db,cb=measure(net,sub,alt,query1,field,t[i:i+1].detach(),t2[i:i+1].detach(),tm[i:i+1])
        # Joint coverage + penalty for losing a GT that the changed ROI originally covered.
        def cost(d,c):return d+cfg['coverage_penalty']*((1-c.amax(1)).mean()+.5*F.relu(ca[:,j]-c[:,j]).mean())
        costs=torch.stack((cost(da,ca),cost(db,cb))).float()
        if not torch.isfinite(costs).all():return zero,stats
        target=(-costs/cfg['utility_temperature']).softmax(0)
    # Sparse KL on two evaluated options, no pretend labels for unobserved scales.
    pair=logits[i,j,[0,option]]/cfg['prediction_temperature']
    loss=F.kl_div(pair.log_softmax(0),target,reduction='sum')
    stats.update(duars_probe=scalar+1,duars_probe_win=(costs[1]<costs[0]).float(),duars_probe_delta=(costs[0]-costs[1]).detach(),duars_utility=loss.detach())
    return loss,stats


def train_terms(net,batch,x):
    info=x['duars'];cfg=net.duars.cfg
    cov=coverage_loss(info,batch,net.min_visible)
    util=info['utility']; stats=dict(info['probe_stats'])
    active=~info['original']['assisted']; den=active.sum().clamp_min(1)
    def avg(v):return (v.detach()*active).sum()/den
    stats.update(duars_coverage=cov.detach(),duars_alpha=info['base'].new_tensor(info['alpha']),duars_base_px=avg(info['base']),duars_learned_px=avg(info['learned']),duars_size_px=avg(info['side']),duars_expand=avg((info['side']>info['base']+1).float()),duars_shrink=avg((info['side']<info['base']-1).float()))
    return cfg['utility_weight']*util+cfg['coverage_weight']*cov,stats


def diagnostic_counts(info):
    b=info['base'];s=info['side'];p=info['probs']
    return dict(duars_n=b.numel(),duars_base_sum=float(b.sum()),duars_size_sum=float(s.sum()),duars_learned_sum=float(info['learned'].sum()),duars_expand_n=int((s>b+1).sum()),duars_shrink_n=int((s<b-1).sum()),duars_roi1_sum=float(s[:,0].sum()),duars_roi2_sum=float(s[:,1].sum()),duars_original_prob_sum=float(p[...,0].sum()),duars_alpha_sum=float(info['alpha'])*b.numel())


def summarize(c):
    n=c.get('duars_n',0)
    if not n:return {}
    return {key:c[src]/n*factor for key,src,factor in [('duars_original_mean_px','duars_base_sum',1),('duars_mean_px','duars_size_sum',1),('duars_learned_mean_px','duars_learned_sum',1),('duars_expand_ratio','duars_expand_n',1),('duars_shrink_ratio','duars_shrink_n',1),('duars_roi1_mean_px','duars_roi1_sum',2),('duars_roi2_mean_px','duars_roi2_sum',2),('duars_original_probability','duars_original_prob_sum',1),('duars_alpha','duars_alpha_sum',1)]}
