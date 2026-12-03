from functools import partial

import torch
import torch.nn as nn


def bsplines(x, grid, spline_degree):
    x = x[..., None]
    bases = ((x >= grid[:-1]) & (x < grid[1:])).float()
    for k in range(1, spline_degree + 1):
        bases = ((x - grid[:-(k + 1)]) / (grid[k:-1] - grid[:-(k + 1)]) * bases[..., :-1]) + (
            (grid[k + 1:] - x) / (grid[k + 1:] - grid[1:-k]) * bases[..., 1:])
    return bases

def grid_for_spline(grid_range, grid_size, spline_degree):
    h = (grid_range[1] - grid_range[0]) / grid_size
    return torch.linspace(grid_range[0] - spline_degree * h, grid_range[1] + spline_degree * h, grid_size + 2 * spline_degree + 1)

def conv2d_output_size(size, kernel_size, stride=1, padding=0, dilation=1):
    return ((sz + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1 for sz in size)

class KANLinear(nn.Module):
    def __init__(self, in_features, out_features, spline_degree=3, grid_size=5, grid_range=(0, 1)):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.spline_degree = spline_degree
        self.grid_size = grid_size
        self.grid_range = grid_range
        self.register_buffer("grid", grid_for_spline(grid_range, grid_size, spline_degree))
        self.fc = nn.Linear(in_features * (grid_size + spline_degree), out_features, bias=False)

    def forward(self, x):
        return self.fc(bsplines(x, self.grid, self.spline_degree).reshape(x.shape[0], -1))

class KANConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1,
                 bias=False, grid_size=5, spline_degree=3, grid_range=(0, 1)):
        assert not bias
        super().__init__()
        self.output_shape = partial(conv2d_output_size, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation)
        self.unfold = nn.Unfold(kernel_size, dilation=dilation, padding=padding, stride=stride)
        self.kan_layer = KANLinear(in_channels * kernel_size * kernel_size, out_channels, grid_size=grid_size,
            spline_degree=spline_degree, grid_range=grid_range)

    def forward(self, x):
        out = self.kan_layer(self.unfold(x).transpose(1, 2).flatten(end_dim=-2))
        return out.reshape(x.shape[0], -1, out.shape[-1]).transpose(1, 2).reshape( x.shape[0], -1, *self.output_shape(x.shape[-2:]))
