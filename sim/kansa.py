"""Bit-exact KAN-SAs datapath for int8 KAN models, with persistent PE faults and FortifiKAN clipping"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_BASIS_SUM = 192


@dataclass
class Fault:
    target: str
    row:    int
    col:    int
    bit:    int
    lane:   int = 0

def infer(model, images, batch_size=256):
    with torch.no_grad():
        return torch.cat([model(images[i:i + batch_size]).cpu() for i in range(0, len(images), batch_size)]).numpy()

def matmul(a, b):
    if not a.is_cuda:
        return a.to(torch.int32) @ b.to(torch.int32)
    if a.shape[0] > 32768:
        return torch.cat([matmul(a[i:i + 32768], b) for i in range(0, a.shape[0], 32768)])
    m, k = a.shape
    n = b.shape[1]
    if not hasattr(b, "padded"):
        b.padded = F.pad(b, (0, (-n) % 8, 0, (-k) % 32)).T.contiguous().T
    try:
        return torch._int_mm(F.pad(a, (0, (-k) % 32, 0, max(0, 32 - m))).contiguous(), b.padded)[:m, :n]
    except RuntimeError as error:
        if "CUBLAS" not in str(error):
            raise
        return (a.double() @ b.double()).to(torch.int32)

def einsum(equation, a, b):
    if a.is_cuda:
        return torch.einsum(equation, a.double(), b.double()).to(torch.int32)
    return torch.einsum(equation, a, b)

def flip(value, bit, width):
    flipped = (value.to(torch.int64) ^ (1 << bit)).to(torch.int32)
    sign = 1 << (width - 1)
    return (((flipped & ((1 << width) - 1)) ^ sign) - sign).to(torch.int32)

def clamp(value, lo, hi):
    return torch.where(value < lo, lo, torch.where(value > hi, hi, value))

def basis(q, codes):
    return q.table[codes.long()] if q.table.dim() == 2 else q.table[q.group, codes.long()]

def region_bounds(phi, starts):
    region = (torch.arange(len(phi), device=phi.device)[:, None, None] >= starts).sum(-1)[:, :, None].expand_as(phi)
    lo = torch.stack([torch.where(region == r, phi, phi.max()).amin(0) for r in range(starts.shape[-1] + 1)])
    hi = torch.stack([torch.where(region == r, phi, phi.min()).amax(0) for r in range(starts.shape[-1] + 1)])
    return lo.gather(0, region), hi.gather(0, region)

def clip_bounds(q, clip, fault, codes, rows, weights):
    if clip == "layer_phi":
        return q.layer_bounds
    if clip == "constant":
        dev = weights.device
        return (torch.tensor(MAX_BASIS_SUM * -128, dtype=torch.int32, device=dev),
                torch.tensor(MAX_BASIS_SUM * 127, dtype=torch.int32, device=dev))
    if clip == "coeff":
        return MAX_BASIS_SUM * weights.min(dim=1).values.clamp(max=0), MAX_BASIS_SUM * weights.max(dim=1).values.clamp(min=0)
    starts = getattr(q, "region_starts", None)
    if getattr(q, "bounds_pe", None) != (fault.row, fault.col):
        every_code = torch.arange(256, device=rows.device)[:, None].expand(-1, codes.shape[1])
        phi = einsum("xkg,kgn->xkn", basis(q, every_code)[:, rows].to(torch.int32), weights)
        q.bounds = (phi.min(dim=0).values, phi.max(dim=0).values) if starts is None else region_bounds(phi, starts[rows])
        q.bounds_pe = fault.row, fault.col
    if starts is None:
        return q.bounds
    index = codes[:, rows].long(), torch.arange(len(rows), device=rows.device)
    return q.bounds[0][index], q.bounds[1][index]

def kan_layer(codes, q, model):
    x = basis(q, codes).reshape(len(codes), -1)
    acc = matmul(x, q.w) + q.b.to(torch.int32)
    f = model.fault
    k, n = codes.shape[1], q.w.shape[1]
    if f is None or f.row >= k or f.col >= n:
        return acc
    rows = torch.arange(f.row, k, model.dim, device=x.device)
    cols = torch.arange(f.col, n, model.dim, device=x.device)
    weights = q.w.to(torch.int32).reshape(k, q.gp, n)[rows][:, :, cols]
    phi = einsum("mkg,kgn->mkn", x.reshape(len(x), k, q.gp)[:, rows].to(torch.int32), weights)
    if f.target == "phi":
        faulty = flip(phi, f.bit, 19)
    elif f.target == "multiplier":
        c = codes[:, rows].long()
        coefficient = weights.unsqueeze(0).expand(len(c), -1, -1, -1).gather(
            2, q.lane_index[c, f.lane][:, :, None, None].expand(-1, -1, 1, len(cols))).squeeze(2)
        product = q.lane_basis[c, f.lane][:, :, None] * coefficient
        changed = flip(product, f.bit, 16)
        if model.clip == "layer_multiplier":
            changed = clamp(changed, *q.layer_bounds)
        faulty = phi + changed - product
    else:
        faulty = phi
    if model.clip not in ("unprotected", "layer_multiplier"):
        lo, hi = clip_bounds(q, model.clip, f, codes, rows, weights)
        if f.target == "bound_min":
            lo = flip(lo, f.bit, 16)
        if f.target == "bound_max":
            hi = flip(hi, f.bit, 16)
        faulty = clamp(faulty, lo, hi)
    acc[:, cols] += (faulty - phi).sum(dim=1)
    return acc

def mac_layer(a, q, model):
    acc = matmul(a, q.w)
    f = model.fault
    if f is None:
        return acc
    row, step = (f.row + 1) * 4 - 1, model.dim * 4
    rows = torch.arange(row, max(row, len(q.w)), step, device=a.device)
    cols = torch.arange(f.col, max(f.col, q.w.shape[1]), step, device=a.device)
    if len(rows) and len(cols):
        k = rows[:, None] - row + torch.arange(row + 1, device=a.device)
        partial = einsum("mtr,trn->mtn", a.to(torch.int32)[:, k], q.w.to(torch.int32)[k][:, :, cols])
        acc[:, cols] += (flip(partial, f.bit, 19) - partial).sum(1)
    return acc

def ranger(model, site, x):
    if model.ranger is not None and site in model.ranger:
        return torch.clamp(x, min=model.ranger[site][0], max=model.ranger[site][1])
    return x
