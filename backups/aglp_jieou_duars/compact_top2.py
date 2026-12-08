"""Compact RGB-only Top-2 selection. No learned parameters or extra backbone calls."""
import torch
from .geometry import box_edges, iou


def enabled(cfg):
    return bool(cfg.get('compact_top2', {}).get('enabled', False))


def quality_target(center, wh, gt, floor):
    """Box quality combines size/overlap and scale-aware center accuracy.
    Soft center term remains informative when tiny boxes do not overlap.
    All coordinates must be in the same normalized frame.
    """
    with torch.no_grad():
        overlap = iou(box_edges(torch.cat((center, wh), -1)), box_edges(gt))
        scale = gt[..., 2:].amax(-1).clamp_min(floor)
        center_score = torch.exp(-(center-gt[..., :2]).norm(dim=-1)/scale)
        return (.5*overlap+.5*center_score).clamp(0, 1)


def windows(c, L, dims):
    z = L[..., None]/dims
    o = torch.minimum((c-z/2).clamp_min(0), 1-z)
    return o, z


@torch.no_grad()
def second_index(o, z, score, valid, first, fo, fz):
    """Select highest quality disjoint actual crop, not just distinct centers.
    If geometrically infeasible, minimize overlap area among distinct valid
    candidates, with score as tie-breaker. No fake GT or forced window shift.
    """
    ids = torch.arange(score.shape[1], device=score.device)[None]
    distinct = ids != first[:, None]
    valid_distinct = valid & distinct
    # Keep fixed K even for a degenerate mask; expose overlap via diagnostics.
    allowed = torch.where(valid_distinct.any(1, keepdim=True), valid_distinct, valid)
    # If only one valid site exists, repeat it rather than selecting letterbox padding.
    allowed = torch.where(allowed.any(1, keepdim=True), allowed, distinct.expand_as(valid))
    allowed = torch.where(allowed.any(1, keepdim=True), allowed, torch.ones_like(valid))
    inter = (torch.minimum(o+z, (fo+fz)[:, None])-torch.maximum(o, fo[:, None])).clamp_min(0).prod(-1)
    # Normalized area <= 1e-10 is a numerical boundary-touch tolerance.
    disjoint = allowed & (inter <= 1e-10)
    min_area = inter.masked_fill(~allowed, float('inf')).amin(1, keepdim=True)
    least_overlap = allowed & (inter <= min_area+1e-10)
    candidates = torch.where(disjoint.any(1, keepdim=True), disjoint, least_overlap)
    return score.masked_fill(~candidates, -float('inf')).argmax(1)


def select(c, L, dims, score, valid):
    o, z = windows(c, L, dims)
    first = score.argmax(1)
    b = torch.arange(len(c), device=c.device)
    second = second_index(o.detach(), z.detach(), score.detach(), valid, first, o[b, first].detach(), z[b, first].detach())
    chosen = torch.stack((first, second), 1)
    return chosen, o[b[:, None], chosen], z[b[:, None], chosen]


@torch.no_grad()
def soft_overlap_score(score, origin, extent, overlap_lambda=1.0):
    """Downweight overlap with ROI1; preserve masked negative scores exactly.
    Candidate 0 is the first crop. Use actual boundary-adjusted windows.
    Applies only to original bounded candidate pool, not the full feature map.
    """
    o=origin.detach().float(); z=extent.detach().float()
    inter=(torch.minimum(o+z,(o+z)[:,:1])-torch.maximum(o,o[:,:1])).clamp_min(0).prod(-1)
    area=z.prod(-1); union=area+area[:,:1]-inter
    overlap=(inter/union.clamp_min(1e-12)).clamp(0,1)
    return torch.where(score>=0,score*torch.exp(-overlap_lambda*overlap),score)
