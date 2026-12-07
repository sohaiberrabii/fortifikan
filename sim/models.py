import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import kansa
import kat
import quant
from kan import KANConv2d, KANLinear

CHECKPOINTS = Path(__file__).resolve().parent / "checkpoints"
INPUTS = Path(__file__).resolve().parents[1] / "inputs"

MODELS = {
    "kanmlp": dict(checkpoint="kanmlp_regular.pth", fat="kanmlp_mfat_scratch_p50.pth", dataset="mnist",
        test_images=10000, array_dim=15, grid_range=(0, 1), normalize=lambda x: x),
    "lekan": dict(checkpoint="lekan_p3g3_9913.pth", fat="lekan_mfat_scratch_p50.pth", dataset="mnist",
        test_images=2000, array_dim=15, grid_range=(-1, 1), normalize=lambda x: 2 * x - 1),
    "cnn3": dict(checkpoint="cnn3_p3g3_7309.pth", fat="cnn3_mfat_scratch_p50_lr1e-3.pth", dataset="cifar10",
        test_images=2000, array_dim=16, grid_range=(-1, 1), normalize=lambda x: 2 * x - 1),
    "cnn4": dict(checkpoint="cnn4_p3g3_7405.pth", fat="cnn4_mfat_scratch_p50_lr1e-3_ep30.pth", dataset="cifar10",
        test_images=2000, array_dim=16, grid_range=(-1, 1), normalize=lambda x: 2 * x - 1),
    "reskan18": dict(checkpoint="reskan18_p3g3_autonorm.pth", fat="reskan18_mfat_scratch_p50_same_ep145.pth",
        dataset="cifar10", test_images=2000, array_dim=16, grid_range=(0, 2), normalize=lambda x: 2 * x),
    "slenet": dict(dataset="mnist", test_images=2000, array_dim=15,
        normalize=lambda x: np.clip(np.round(resize(x[:, 0]) / np.float32(1 / 255)) - 128, -128, 127).astype(np.int8)[:, None]),
    "kat_tiny": dict(checkpoint="kat_tiny_int8.pth", dataset="imagenet", array_dim=16, faulty_layers=("fc1", "fc2"),
        bound_pairs=4),
    "kat_tiny_fc1": dict(checkpoint="kat_tiny_int8.pth", dataset="imagenet", array_dim=16, faulty_layers=("fc1",),
        bound_pairs=1),
    "kat_tiny_fc2": dict(checkpoint="kat_tiny_int8.pth", dataset="imagenet", array_dim=16, faulty_layers=("fc2",),
        bound_pairs=1),
}

def max_pool(x):
    return F.max_pool2d(x.float(), (2, 2)).to(x.dtype)

class LeKan(nn.Module):
    def __init__(self, nc1=6, nc2=16, **kan):
        super().__init__()
        self.conv1 = KANConv2d(1, nc1, 5, padding=2, **kan)
        self.conv2 = KANConv2d(nc1, nc2, 5, **kan)
        self.fc1 = KANLinear(nc2 * 5 * 5, 10, **kan)

    def forward(self, x):
        x = max_pool(self.conv2(max_pool(self.conv1(x))))
        return self.fc1(x.reshape(x.shape[0], -1))

class SimpleCNN(nn.Module):
    def __init__(self, channels, strides, num_classes=10, **kan):
        super().__init__()
        layers = []
        for in_ch, out_ch, s in zip(channels, channels[1:], strides):
            layers.extend([KANConv2d(in_ch, out_ch, kernel_size=3, padding=1, stride=s, **kan), nn.BatchNorm2d(out_ch)])
        layers.append(nn.AdaptiveAvgPool2d((1, 1)))
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(channels[-1], num_classes)

    def forward(self, x):
        return self.fc(torch.flatten(self.layers(x), 1))

class BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1, **kan):
        super().__init__()
        self.conv1 = KANConv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, **kan)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = KANConv2d(planes, planes, kernel_size=3, stride=1, padding=1, **kan)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu2 = nn.ReLU(inplace=True)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(KANConv2d(in_planes, planes, kernel_size=1, stride=stride, **kan),
                nn.BatchNorm2d(planes))

    def forward(self, x):
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu2(out + self.shortcut(x))

    def int_forward(self, x):
        out = self.relu1(self.bn1(quant.dequantize(self.conv1(x), self.bn1.dq)))
        out = self.bn2(quant.dequantize(self.conv2(out), self.bn2.dq))
        shortcut = self.shortcut(x)
        if shortcut.dtype in (torch.int8, torch.uint8):
            shortcut = quant.dequantize(shortcut, self.shortcut[1].rq)
        return self.relu2(out + shortcut)

class ResKAN(nn.Module):
    def __init__(self, num_blocks=(2, 2, 2, 2), num_classes=10, **kan):
        super().__init__()
        self.in_planes = 64
        self.conv1 = KANConv2d(3, 64, kernel_size=7, stride=2, padding=3, **kan)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, num_blocks[0], 1, **kan)
        self.layer2 = self._make_layer(128, num_blocks[1], 2, **kan)
        self.layer3 = self._make_layer(256, num_blocks[2], 2, **kan)
        self.layer4 = self._make_layer(512, num_blocks[3], 2, **kan)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, planes, blocks, stride, **kan):
        layers = []
        for s in [stride] + [1] * (blocks - 1):
            layers.append(BasicBlock(self.in_planes, planes, s, **kan))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(torch.flatten(self.avgpool(x), 1))

    def int_forward(self, x):
        x = self.maxpool(self.relu(self.bn1(quant.dequantize(self.conv1(x), self.bn1.dq))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(torch.flatten(self.avgpool(x), 1))

def resize(x, size=12):
    def axis(n):
        pos = (np.arange(size) * n / size).astype(np.float32)
        low = np.floor(pos)
        return low.astype(int), np.minimum(low.astype(int) + 1, n - 1), pos - low
    left, right, wx = axis(x.shape[2])
    top, bottom, wy = axis(x.shape[1])
    upper = x[:, top[:, None], left] + (x[:, top[:, None], right] - x[:, top[:, None], left]) * wx
    lower = x[:, bottom[:, None], left] + (x[:, bottom[:, None], right] - x[:, bottom[:, None], left]) * wx
    return upper + (lower - upper) * wy[:, None]

class SLeNet(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.layers, self.fault = nn.ModuleList(), None
        for i in range(3):
            q = nn.Module()
            q.register_buffer("w", torch.from_numpy(params[f"w{i}"]))
            q.register_buffer("b", torch.from_numpy(params[f"b{i}"]))
            q.mul, q.shift, q.zp, q.unsigned = int(params[f"qmul{i}"][0]), int(params[f"shamt{i}"][0]), int(params[f"zp{i}"][0]), False
            self.layers.append(q)

    def forward(self, x):
        for i, q in enumerate(self.layers):
            n, side = len(x), x.shape[-1] - 2
            a = F.unfold(x.float(), 3).transpose(1, 2).reshape(-1, len(q.w)) if i < 2 else x.reshape(n, -1)
            acc = kansa.mac_layer(a.to(torch.int8), q, self) + q.b
            x = quant.requantize(acc.clamp_min(0) if i < 2 else acc, q)
            if i < 2:
                x = x.reshape(n, side * side, -1).transpose(1, 2).reshape(n, -1, side, side)
        return x

def build(name, checkpoint):
    state = torch.load(CHECKPOINTS / checkpoint, map_location="cpu", weights_only=True)
    state = state.get("net", state)
    grid = next(v for k, v in state.items() if k.endswith("grid"))
    kan = dict(grid_size=len(grid) - 7, spline_degree=3, grid_range=MODELS[name]["grid_range"])
    if name == "kanmlp":
        model = nn.Sequential(KANLinear(784, 64, **kan), KANLinear(64, 10, **kan))
    elif name == "lekan":
        model = LeKan(**kan)
    elif name == "cnn3":
        model = SimpleCNN([3, 32, 64, 128], [1, 2, 2], **kan)
    elif name == "cnn4":
        model = SimpleCNN([3, 32, 64, 128, 512], [1, 2, 2, 1], **kan)
    else:
        model = ResKAN(**kan)
    model.load_state_dict(state)
    return model.eval()

def load(name, checkpoint=None, calibration=None, device=kansa.DEVICE):
    spec = MODELS[name]
    if name == "slenet":
        model = SLeNet(np.load(INPUTS / "slenet_int8.npz"))
    elif spec["dataset"] == "imagenet":
        model = kat.load(CHECKPOINTS / spec["checkpoint"], spec["faulty_layers"], spec["bound_pairs"])
    else:
        ranges = json.loads(Path(calibration or INPUTS / "calibration" / f"{name}.json").read_text())
        model = quant.convert(build(name, checkpoint or spec["checkpoint"]), ranges["stats"], spec["grid_range"],
            ranges.get("overrides"))
    model.dim = spec["array_dim"]
    return model.to(device)
