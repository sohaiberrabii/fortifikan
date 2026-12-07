import gzip
import os
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torchvision
import torchvision.transforms as T
from PIL import Image

from models import INPUTS, MODELS

DATA = Path(__file__).resolve().parent / "data"
CIFAR10 = "https://github.com/sohaiberrabii/fortifikan/releases/download/v0.1/cifar-10-python.tar.gz"
IMAGENET_VAL = Path(os.environ.get("IMAGENET_VAL", DATA / "imagenet_val"))


def mnist():
    DATA.mkdir(exist_ok=True)

    def read(name, offset):
        path = DATA / name
        if not path.exists():
            urllib.request.urlretrieve("https://storage.googleapis.com/cvdf-datasets/mnist/" + name, path)
        return np.frombuffer(gzip.open(path).read(), dtype=np.uint8)[offset:]

    arrays = []
    for split in ("train", "t10k"):
        arrays += [read(f"{split}-images-idx3-ubyte.gz", 16).reshape(-1, 1, 28, 28).astype(np.float32) / 255.0,
                   read(f"{split}-labels-idx1-ubyte.gz", 8)]
    return arrays

def cifar10():
    archive = DATA / "cifar-10-python.tar.gz"
    if not archive.exists():
        DATA.mkdir(exist_ok=True)
        urllib.request.urlretrieve(CIFAR10, archive)
    arrays = []
    for train in (True, False):
        split = torchvision.datasets.CIFAR10(DATA, train=train, download=True)
        arrays += [np.asarray(split.data).transpose(0, 3, 1, 2).astype(np.float32) / 255.0, np.asarray(split.targets)]
    return arrays

def imagenet():
    transform = T.Compose([T.Resize(256, T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(),
                           T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    images, labels = [], []
    for line in (INPUTS / "kat_tiny_images.txt").read_text().splitlines():
        path, label = line.split()
        file = IMAGENET_VAL / path if (IMAGENET_VAL / path).exists() else IMAGENET_VAL / Path(path).name
        images.append(transform(Image.open(file).convert("RGB")))
        labels.append(int(label))
    return torch.stack(images), np.array(labels)

def _dataset(name):
    return mnist() if MODELS[name]["dataset"] == "mnist" else cifar10()

def _normalize(name, x):
    return torch.from_numpy(MODELS[name]["normalize"](x))

def test_set(name, images=None):
    if MODELS[name]["dataset"] == "imagenet":
        return imagenet()
    _, _, x, y = _dataset(name)
    n = images or MODELS[name]["test_images"]
    if n < len(y):
        rng = np.random.default_rng(42)
        index = np.concatenate([rng.choice(np.where(y == c)[0], n // 10, replace=False) for c in range(10)])
        rng.shuffle(index)
        x, y = x[index], y[index]
    return _normalize(name, x), y

def train_set(name, fraction):
    x = _dataset(name)[0]
    index = np.random.default_rng(42).choice(len(x), size=round(fraction * len(x)), replace=False)
    return _normalize(name, x[index])
