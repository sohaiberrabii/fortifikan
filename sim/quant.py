import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import kansa
from kan import KANConv2d, KANLinear


def calibrate(model, images, batch_size=128):
    names, stats = {}, {}
    for name, module in model.named_modules():
        if isinstance(module, (KANLinear, KANConv2d, nn.Linear, nn.BatchNorm2d, nn.MaxPool2d, nn.AdaptiveAvgPool2d)) \
                and not any(name.startswith(n + ".") for n in names.values()):
            names[module] = name

    def observe(module, inputs, output):
        ranges = stats.setdefault(names[module], {"input": (np.inf, -np.inf), "output": (np.inf, -np.inf)})
        for key, x in (("input", inputs[0]), ("output", output)):
            ranges[key] = (min(ranges[key][0], x.min().item()), max(ranges[key][1], x.max().item()))

    hooks = [module.register_forward_hook(observe) for module in names]
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            model(images[i:i + batch_size])
    for hook in hooks:
        hook.remove()
    return stats

def qparams(float_range, signed):
    qmin, qmax = (-128, 127) if signed else (0, 255)
    lo, hi = float_range
    scale = (hi - lo) / (qmax - qmin)
    return np.float32(scale), max(min(qmin - round(lo / scale), qmax), qmin)

def quantize(x, scale, zp, signed):
    lo, hi = (-128, 127) if signed else (0, 255)
    return (x / scale + zp).round().clamp(lo, hi).to(torch.int8 if signed else torch.uint8)

def requantize(acc, q):
    out = ((acc.to(torch.int64) * q.mul) >> q.shift).to(torch.int32) + q.zp
    return out.clamp(0, 255).to(torch.uint8) if q.unsigned else out.clamp(-128, 127).to(torch.int8)

def dequantize(x, params):
    if x.dtype in (torch.int8, torch.uint8):
        return (x.float() - params[1]) * params[0]
    return x if x.is_floating_point() else x.float()

def quantize_matmul(fc, sa, za, sd):
    w = fc.weight.T.detach().cpu().numpy()
    b = np.zeros(fc.out_features, np.float32) if fc.bias is None else fc.bias.detach().cpu().numpy()
    sb = np.float32(np.abs(w).max().item() / 127)
    wq = np.round(w / sb).astype(np.int8)
    bq = np.round(b / (sa * sb)).astype(np.int32)
    bq -= za * wq.sum(0)
    m, e = np.frexp(sa * sb / sd)
    return wq, bq, int(np.round(m * (1 << 31))), 31 - int(e)

def basis_lut(p, depth=256):
    width = (p + 1) // 2
    delta = 1 / depth
    x = np.array([0] + [3 * delta / 2 + k * delta for k in range(depth * width - 2)] + [(p + 1) / 2])[:, None]
    knots = np.arange(p + 2)
    bases = (x >= knots[:-1]) & (x < knots[1:])
    for k in range(1, p + 1):
        bases = ((x - knots[:-(k + 1)]) / (knots[k:-1] - knots[:-(k + 1)]) * bases[..., :-1]) + (
            (knots[k + 1:] - x) / (knots[k + 1:] - knots[1:-k]) * bases[..., 1:])
    s = float(bases.max() / 127)
    return np.round(1 / s * bases).astype(np.int8).reshape(width, depth).T, s

def basis_lanes(lut, knots, p, g):
    depth = len(lut)
    basis = np.zeros((256, p + 1), dtype=np.int32)
    index = np.zeros((256, p + 1), dtype=np.int64)
    for v in range(256):
        k = int((v >= knots).sum() - 1)
        row = max(0, min((g + 2 * p) * max(v - int(knots[0]), 0) - k * (depth - 1), depth - 1))
        values = np.concatenate([lut[row], lut[depth - 1 - row][::-1]])
        for lane in range(p + 1):
            masked = k > g + p - 1 if lane == 0 else k < p if lane == p else k < lane or k > g + p + lane - 1
            index[v, lane] = max(0, min(k - lane, g + p - 1))
            basis[v, lane] = 0 if masked else int(values[lane])
    return basis, index

def _next_module(model, name):
    seen = False
    for other, module in model.named_modules():
        if other == name:
            seen = True
        elif seen and not other.startswith(name + "."):
            return module

def convert(model, stats, grid_range, overrides=None):
    model.eval()
    kan = next(m for m in model.modules() if isinstance(m, KANLinear))
    p, g = kan.spline_degree, kan.grid_size
    h = (grid_range[1] - grid_range[0]) / g
    grid = np.linspace(grid_range[0] - p * h, grid_range[1] + p * h, g + 2 * p + 1)
    in_scale, in_zp = qparams((float(grid[0]), float(grid[-1])), signed=False)
    lut, sa = basis_lut(p)
    knots = np.clip(np.round(grid[:-1] / in_scale) + in_zp, 0, 255).astype(np.int32)
    basis, index = basis_lanes(lut, knots, p, g)
    table = np.zeros((256, g + p), dtype=np.int32)
    for lane in range(p + 1):
        table[np.arange(256), index[:, lane]] += basis[:, lane]
    table = table.astype(np.int8)
    for name, module in model.named_modules():
        if name not in stats:
            continue
        st = stats[name]
        if isinstance(module, (KANLinear, KANConv2d)):
            following = _next_module(model, name)
            if isinstance(following, KANConv2d):
                following = following.kan_layer
            q = module.q = nn.Module()
            q.unsigned = isinstance(following, KANLinear)
            out_range = following.grid[[0, -1]].tolist() if q.unsigned else st["output"]
            sd, q.zp = qparams(out_range, signed=not q.unsigned)
            fc = (module.kan_layer if isinstance(module, KANConv2d) else module).fc
            wq, bq, q.mul, q.shift = quantize_matmul(fc, sa, 0, sd)
            for key, value in dict(w=wq, b=bq, table=table, lane_basis=basis, lane_index=index).items():
                q.register_buffer(key, torch.from_numpy(value))
            q.gp, q.in_scale, q.in_zp = g + p, float(in_scale), in_zp
        elif isinstance(module, nn.Linear):
            q = module.q = nn.Module()
            sa_l, q.in_zp = qparams(st["input"], signed=True)
            sd, q.zp = qparams(st["output"], signed=True)
            wq, bq, q.mul, q.shift = quantize_matmul(module, sa_l, q.in_zp, sd)
            for key, value in dict(w=wq, b=bq).items():
                q.register_buffer(key, torch.from_numpy(value))
            q.in_scale, q.unsigned = float(sa_l), False
        elif isinstance(module, (nn.BatchNorm2d, nn.MaxPool2d, nn.AdaptiveAvgPool2d)):
            s, z = qparams(st["input"], signed=True)
            module.dq = float(s), float(z)
            unsigned = isinstance(_next_module(model, name), (KANLinear, KANConv2d))
            s, z = (in_scale, in_zp) if unsigned else qparams(st["output"], signed=True)
            module.rq = float(s), float(z), unsigned
    for name, values in (overrides or {}).items():
        q = model.get_submodule(name).q
        q.mul, q.shift, q.zp = values["qmul"], values["shamt"], values["zp"]
    replace_forwards(model)
    return model

def replace_forwards(model):
    model.fault, model.clip, model.dim, model.ranger = None, "unprotected", 16, None
    names = {m: n for n, m in model.named_modules()}

    def kan_linear(m, x):
        codes = x if x.dtype == torch.uint8 else quantize(x, m.q.in_scale, m.q.in_zp, signed=False)
        out = requantize(kansa.kan_layer(codes.reshape(len(codes), -1), m.q, model), m.q)
        return kansa.ranger(model, names[m], out)

    def kan_conv(m, x):
        u = m.unfold
        if x.is_floating_point():
            codes = quantize(u(x).transpose(1, 2).flatten(end_dim=-2), m.q.in_scale, m.q.in_zp, signed=False)
        else:
            pad = (u.padding, u.padding) if isinstance(u.padding, int) else u.padding
            padded = F.pad(x.float(), (pad[1], pad[1], pad[0], pad[0]), value=float(m.q.in_zp))
            codes = F.unfold(padded, u.kernel_size, u.dilation, 0, u.stride).to(torch.uint8).transpose(1, 2).flatten(end_dim=-2)
        out = requantize(kansa.kan_layer(codes, m.q, model), m.q)
        out = out.reshape(x.shape[0], -1, out.shape[-1]).transpose(1, 2).reshape(x.shape[0], -1, *m.output_shape(x.shape[-2:]))
        return kansa.ranger(model, names[m], out)

    def linear(m, x):
        codes = x if x.dtype in (torch.int8, torch.uint8) else quantize(x, m.q.in_scale, m.q.in_zp, signed=True)
        return requantize(kansa.matmul(codes, m.q.w) + m.q.b.to(torch.int32), m.q)

    def float_op(m, forward, x):
        if x.dtype not in (torch.int8, torch.uint8):
            return kansa.ranger(model, names[m], forward(x))
        scale, zp, unsigned = m.rq
        return kansa.ranger(model, names[m], quantize(forward(dequantize(x, m.dq)), scale, zp, signed=not unsigned))

    for m in model.modules():
        if isinstance(m, KANConv2d) and hasattr(m, "q"):
            m.forward = lambda x, m=m: kan_conv(m, x)
        elif isinstance(m, KANLinear) and hasattr(m, "q"):
            m.forward = lambda x, m=m: kan_linear(m, x)
        elif isinstance(m, nn.Linear) and hasattr(m, "q"):
            m.forward = lambda x, m=m: linear(m, x)
        elif isinstance(m, (nn.BatchNorm2d, nn.MaxPool2d, nn.AdaptiveAvgPool2d, nn.ReLU)):
            m.eval()
            m.forward = lambda x, m=m, forward=m.forward: float_op(m, forward, x)
        elif hasattr(m, "int_forward"):
            m.forward = m.int_forward
