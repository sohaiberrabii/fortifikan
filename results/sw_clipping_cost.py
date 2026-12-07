"""Table I: GPU inference time of ResKAN18 with Phi summed inside the GEMM, exposed as a tensor, and clipped in software"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
import data
import models
from kan import KANLinear, bsplines


def phi_forward(layer, clip):
    coeff = layer.fc.weight.reshape(layer.out_features, layer.in_features, -1)
    if clip:
        x = torch.linspace(layer.grid[0].item(), layer.grid[-1].item(), 4096, device=coeff.device)
        basis = bsplines(x, layer.grid, layer.spline_degree)
        lo, hi = torch.zeros(2, layer.in_features, layer.out_features, device=coeff.device)
        for k in range(0, layer.in_features, 8):
            phi = torch.einsum("sg,oig->sio", basis, coeff[:, k:k + 8])
            lo[k:k + 8], hi[k:k + 8] = phi.amin(0).clamp(max=0), phi.amax(0).clamp(min=0)

    def forward(x):
        phi = torch.einsum("big,oig->bio", bsplines(x, layer.grid, layer.spline_degree), coeff)
        return (phi.clamp(lo, hi) if clip else phi).sum(1)
    return forward

def timed(model, images, batch=256, passes=7):
    def run():
        return torch.cat([model(images[i:i + batch]).argmax(1) for i in range(0, len(images), batch)])
    predictions, times = run(), []
    for _ in range(passes):
        torch.cuda.synchronize()
        start = time.perf_counter()
        run()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return 1000 * sum(times) / passes, predictions


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    images = torch.from_numpy(models.MODELS["reskan18"]["normalize"](data.cifar10()[2])).cuda()
    for label, clip in [("Optimized GEMM (Phi not exposed)", None), ("Phi exposed as SW tensor", False),
                        ("Phi exposed as SW tensor + clipping", True)]:
        model = models.build("reskan18", models.MODELS["reskan18"]["checkpoint"]).cuda()
        if clip is not None:
            for layer in model.modules():
                if isinstance(layer, KANLinear):
                    layer.forward = phi_forward(layer, clip)
        ms, predictions = timed(torch.compile(model), images)
        if clip is None:
            reference, base = predictions, ms
        print(f"{label}: {ms:.2f} ms, {ms / base:.2f}x, same predictions: {torch.equal(predictions, reference)}")
