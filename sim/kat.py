"""KAT-T, a ViT-Tiny whose MLPs are two KAN layers, with int8 B-spline KAN layers on KAN-SAs and float attention"""
from types import SimpleNamespace

import torch
import torch.nn as nn
from timm.models.vision_transformer import VisionTransformer

import kansa
import quant

HEALTHY_ARRAY = SimpleNamespace(fault=None)


class KANLayer(nn.Module):
    def __init__(self, k, n, groups=8, gp=27, regions=4):
        super().__init__()
        self.gp, self.unsigned = gp, False
        buffers = dict(table=((groups, 256, gp), torch.int8), in_scale=((groups,), torch.float32),
                       in_zp=((groups,), torch.int32), w=((k * gp, n), torch.int8), b=((n,), torch.int32),
                       mul=((), torch.int64), shift=((), torch.int64), zp=((), torch.int64),
                       out_scale=((), torch.float32), region_starts=((k, regions - 1), torch.int16))
        for name, (shape, dtype) in buffers.items():
            self.register_buffer(name, torch.zeros(shape, dtype=dtype))
        self.register_buffer("group", torch.arange(k) // (k // groups), persistent=False)

class KANLayers(nn.Module):
    def __init__(self, in_features, hidden_features, **_):
        super().__init__()
        self.fc1, self.fc2 = KANLayer(in_features, hidden_features), KANLayer(hidden_features, in_features)

    def forward(self, x):
        return self.fc2(self.fc1(x))

def kan_forward(q, x, array):
    codes = (torch.round(x / q.in_scale[q.group]) + q.in_zp[q.group]).clamp(0, 255).to(torch.uint8)
    acc = kansa.kan_layer(codes.reshape(-1, len(q.group)), q, array)
    return quant.dequantize(quant.requantize(acc, q), (q.out_scale, q.zp)).reshape(*x.shape[:-1], -1)

def load(path, faulty_layers, bound_pairs):
    torch.backends.cudnn.allow_tf32 = False
    model = VisionTransformer(embed_dim=192, num_heads=3, mlp_layer=KANLayers)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.fault, model.clip = None, "unprotected"
    for name, m in model.named_modules():
        if isinstance(m, KANLayer):
            if bound_pairs == 1:
                m.region_starts = None
            array = model if name.endswith(faulty_layers) else HEALTHY_ARRAY
            m.forward = lambda x, m=m, array=array: kan_forward(m, x, array)
    return model.eval()
