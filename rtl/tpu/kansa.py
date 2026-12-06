import amaranth as am
import numpy as np
from amaranth.lib import data
from amaranth.lib.wiring import Component, In, Out
from amaranth.utils import ceil_log2, exact_log2

from tpu.pe import PE, ExecuteIO, PreloadIO, SystolicDelay
from tpu.pe_bounded import B_SUM_MAX, BoundedPE, coeff_bounds


def clip(x, lo, hi):
    return am.Mux(x < lo, lo, am.Mux(x > hi, hi, x))

def basis_lut(p, depth, bmax):
    width = (p + 1) // 2
    delta = 1 / depth
    x = np.array([0] + [3 * delta / 2 + k * delta for k in range(depth * width - 2)] + [(p + 1) / 2])[:, None]
    knots = np.arange(p + 2)
    bases = (x >= knots[:-1]) & (x < knots[1:])
    for k in range(1, p + 1):
        bases = ((x - knots[:-(k + 1)]) / (knots[k:-1] - knots[:-(k + 1)]) * bases[..., :-1]) + (
                (knots[k + 1:] - x) / (knots[k + 1:] - knots[1:-k]) * bases[..., 1:])
    s = float(bases.max() / bmax)
    return np.round(1 / s * bases).astype(np.int8).reshape(width, depth).T

class BoundReducer(Component):
    def __init__(self, coeff_shape, buffer_width, b_sum_max, bound_width):
        self.b_sum_max, self.bound_width = b_sum_max, bound_width
        super().__init__({
            "b":         In(data.ArrayLayout(coeff_shape, buffer_width)),
            "bound_min": Out(am.signed(bound_width)),
            "bound_max": Out(am.signed(bound_width)),
        })

    def elaborate(self, _):
        m = am.Module()
        lower, upper = coeff_bounds(m, [c.as_signed() for c in self.b], self.b_sum_max, self.bound_width)
        m.d.comb += [self.bound_min.eq(lower), self.bound_max.eq(upper)]
        return m

class KANSA(Component):
    def __init__(self, rows, cols, g, p, a_shape, bsp_shape, b_shape, c_shape, depth=256, shared_bounds=False, pipelined=False):
        self.shared_bounds = shared_bounds
        self.g, self.p, self.b_shape = g, p, b_shape
        if shared_bounds:
            pe = BoundedPE(bsp_shape, b_shape, c_shape, p + 1, g + p, "shared", mac_pipeline=pipelined, spline_degree=p)
            self.bound_reducers = [BoundReducer(b_shape, g + p, B_SUM_MAX[p], pe.bound_width) for _ in range(cols)]
        else:
            pe = PE(bsp_shape, b_shape, c_shape, p + 1, g + p, phi_pipeline=pipelined)
        self.sa = SystolicDelay(
                SystolicDelay(SystolicDelay(pe.tile(rows, cols), "a", start=1), "idx", start=1), "cout", reverse=True)
        self.bspunits = [BSPUnit(g, p, am.unsigned(a_shape.width), bsp_shape, depth) for _ in range(rows)]
        h = 1 / g
        grid = np.linspace(-p * h, 1 + p * h, g + 2 * p + 1)
        qmax = (1 << a_shape.width) - 1
        scale = float((grid[-1] - grid[0]) / qmax)
        zero = max(min(-round(grid[0] / scale), qmax), 0)
        knots = np.clip(np.round(grid / scale) + zero, 0, qmax).astype(int)
        self.knots = data.ArrayLayout(am.unsigned(a_shape.width), g + 2 * p).const(knots[:-1].tolist())
        members = {
            "execute": In(ExecuteIO(data.ArrayLayout(a_shape, rows), self.sa.c.shape())),
            "preload": In(PreloadIO(b_shape.width * (g + p), cols)),
        }
        if shared_bounds:
            members["clipped"] = Out(rows * cols)
        super().__init__(members)

    def elaborate(self, _):
        m = am.Module()
        m.submodules.sa = self.sa
        m.d.comb += self.execute.cout.eq(self.sa.cout)
        if self.shared_bounds:
            width = self.b_shape.width * (self.g + self.p)
            for c, red in enumerate(self.bound_reducers):
                m.submodules[f"bound_reducer_{c}"] = red
                m.d.comb += [
                    red.b.eq(self.preload.b.word_select(c, width)),
                    self.sa.bound_min[c].eq(red.bound_min),
                    self.sa.bound_max[c].eq(red.bound_max),
                ]
        m.d.comb += [self.sa.b.eq(self.preload.b), self.sa.load.eq(self.preload.load)]
        if self.shared_bounds:
            m.d.comb += [self.sa.fault_inject.eq(0), self.clipped.eq(am.Cat(*self.sa.phi_clipped))]
        pipe_dense_a = am.Signal.like(self.execute.a)
        for i, bspunit in enumerate(self.bspunits):
            m.submodules[f"bspunit_{i}"] = bspunit
            m.d.sync += pipe_dense_a[i].eq(self.execute.a[i])
            m.d.comb += [
                bspunit.x.eq(self.execute.a[i]),
                bspunit.t.eq(self.knots),
                self.sa.a[i].eq(am.Mux(self.execute.dense, pipe_dense_a[i].as_unsigned(), bspunit.b)),
                self.sa.idx[i].eq(am.Mux(self.execute.dense, 0, bspunit.k)),
            ]
        return m

class IntervalSearch(Component):
    def __init__(self, width, num_thresholds):
        self.cmps = am.Signal(num_thresholds)
        super().__init__({"t": In(data.ArrayLayout(width, num_thresholds)), "x": In(width), "y": In(ceil_log2(num_thresholds))})

    def elaborate(self, _):
        m = am.Module()
        m.d.comb += [self.cmps[i].eq(self.x >= t) for i, t in enumerate(self.t)]
        for i in range(len(self.cmps)):
            with m.If(self.cmps[i]):
                m.d.comb += self.y.eq(i)
        return m

class BSPLUT(Component):
    def __init__(self, p, bsp_shape, depth):
        self.depth = depth
        table = basis_lut(p, depth, (1 << bsp_shape.width - 1) - 1)
        self.lut = data.ArrayLayout(data.ArrayLayout(bsp_shape, (p + 1) // 2), depth).const([row.tolist() for row in table])
        super().__init__({"addr": In(exact_log2(depth)), "bsp": Out(data.ArrayLayout(bsp_shape, p + 1))})

    def elaborate(self, _):
        m = am.Module()
        m.d.comb += self.bsp.eq(am.Cat(self.lut[self.addr], self.lut[(self.depth - 1 - self.addr).as_unsigned()][::-1]))
        return m

class BSPUnit(Component):
    def __init__(self, g, p, a_shape, bsp_shape, depth):
        self.g, self.p, self.depth = g, p, depth
        self.interval_search = IntervalSearch(a_shape, g + 2 * p)
        self.lut = BSPLUT(p, bsp_shape, depth)
        self.q = am.Signal(exact_log2(depth))
        super().__init__({
            "t": In(data.ArrayLayout(a_shape, g + 2 * p)),
            "x": In(a_shape),
            "b": Out(data.ArrayLayout(bsp_shape, p + 1)),
            "k": Out(data.ArrayLayout(exact_log2(g + p), p + 1)),
        })

    def elaborate(self, _):
        m = am.Module()
        m.submodules.bsplut = self.lut
        m.submodules.interval_search = self.interval_search
        m.d.comb += [self.interval_search.t.eq(self.t), self.interval_search.x.eq(self.x)]
        k = self.interval_search.y
        regk = am.Signal.like(self.interval_search.y)
        m.d.sync += regk.eq(k)
        xdiff = clip(self.x - self.t[0], 0, (1 << self.x.shape().width) - 1)
        m.d.sync += self.q.eq(clip((self.g + self.p * 2) * xdiff - k * (self.depth - 1), 0, self.depth - 1))
        unbounded_bnz = am.Signal(data.ArrayLayout(self.b.shape().elem_shape, self.p + 1))
        m.d.comb += [self.lut.addr.eq(self.q), unbounded_bnz.eq(self.lut.bsp)]
        nonzerob = am.Signal(data.ArrayLayout(self.b.shape().elem_shape, self.p + 1))
        for i, b in enumerate(unbounded_bnz):
            if i == 0:
                cond = regk > self.g + self.p - 1
            elif i == self.p:
                cond = regk < self.p
            else:
                cond = (regk > self.g + self.p + i - 1) | (regk < i)
            m.d.comb += [nonzerob[i].eq(am.Mux(cond, 0, b)), self.k[i].eq(am.Mux(cond, 0, regk - i))]
        m.d.comb += self.b.eq(nonzerob)
        return m
