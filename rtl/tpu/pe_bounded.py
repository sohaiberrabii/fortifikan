import operator

import amaranth as am
from amaranth.lib import data
from amaranth.lib.wiring import Component, In, Out
from amaranth.utils import ceil_log2, exact_log2

from tpu.pe import Tile, idx_ports, pe_ports

B_SUM_MAX = {1: 127, 3: 192, 5: 232, 7: 266}


def mux_tree(m, signals, name, keep_left):
    if len(signals) == 1:
        return signals[0]
    left = mux_tree(m, signals[:len(signals) // 2], f"{name}_l", keep_left)
    right = mux_tree(m, signals[len(signals) // 2:], f"{name}_r", keep_left)
    result = am.Signal(left.shape(), name=name)
    m.d.comb += result.eq(am.Mux(keep_left(left.as_signed(), right.as_signed()), left, right))
    return result

def coeff_bounds(m, coeffs, b_sum_max, width, names=("lower", "upper")):
    c_min = mux_tree(m, coeffs, "c_min", operator.lt)
    c_max = mux_tree(m, coeffs, "c_max", operator.gt)
    lower = am.Signal(am.signed(width), name=names[0])
    upper = am.Signal(am.signed(width), name=names[1])
    m.d.comb += [lower.eq(am.Mux(c_min < 0, b_sum_max * c_min, 0)), upper.eq(am.Mux(c_max > 0, b_sum_max * c_max, 0))]
    return lower, upper

def clip(m, phi, lower, upper, fault_inject, phi_out, clipped):
    phi_check = am.Signal(phi.shape())
    with m.If(fault_inject):
        m.d.comb += phi_check.eq(upper + 1000)
    with m.Else():
        m.d.comb += phi_check.eq(phi)
    with m.If(phi_check < lower):
        m.d.comb += [phi_out.eq(lower), clipped.eq(1)]
    with m.Elif(phi_check > upper):
        m.d.comb += [phi_out.eq(upper), clipped.eq(1)]
    with m.Else():
        m.d.comb += [phi_out.eq(phi_check), clipped.eq(0)]

class BoundChecker(Component):
    def __init__(self, coeff_shape, phi_width, buffer_width, b_sum_max):
        self.b_sum_max = b_sum_max
        super().__init__({"coeff_in": In(data.ArrayLayout(coeff_shape, buffer_width)), "phi_in": In(am.signed(phi_width)),
                "phi_out": Out(am.signed(phi_width)), "clipped": Out(1), "fault_inject": In(1)})

    def elaborate(self, _):
        m = am.Module()
        lower, upper = coeff_bounds(m, list(self.coeff_in), self.b_sum_max, len(self.phi_in),
                ("phi_min_bound", "phi_max_bound"))
        clip(m, self.phi_in, lower, upper, self.fault_inject, self.phi_out, self.clipped)
        return m

class BoundedPE(Component):
    def __init__(self, a_shape, b_shape, c_shape, simd_width, buffer_width, bounds, mac_pipeline=False, spline_degree=3,
                 regions=1):
        assert bounds in ("constant", "coeff", "spline", "shared") and (regions == 1 or bounds == "spline")
        self.a_shape, self.b_shape, self.c_shape = a_shape, b_shape, c_shape
        self.simd_width, self.buffer_width = simd_width, buffer_width
        self.bounds, self.mac_pipeline, self.spline_degree, self.regions = bounds, mac_pipeline, spline_degree, regions
        self.b_sum_max = B_SUM_MAX[spline_degree]
        self.phi_width = a_shape.width + b_shape.width + exact_log2(simd_width) + 1
        self.bound_width = (self.b_sum_max * 128).bit_length() + 1 if bounds == "spline" else self.phi_width
        members = pe_ports(a_shape, b_shape, c_shape, simd_width, buffer_width) \
                | {"phi_clipped": Out(1), "fault_inject": In(1)} | idx_ports(simd_width, buffer_width)
        if bounds in ("spline", "shared"):
            bound = am.signed(self.bound_width) if regions == 1 else data.ArrayLayout(am.signed(self.bound_width), regions)
            members |= {"bound_min": In(bound), "bound_max": In(bound), "bound_min_out": Out(bound), "bound_max_out": Out(bound)}
        if regions > 1:
            members |= {"region": In(ceil_log2(regions)), "region_out": Out(ceil_log2(regions))}
        super().__init__(members)

    def elaborate(self, _):
        m = am.Module()
        bregs = am.Signal(self.b.shape())
        m.d.comb += self.loadout.eq(self.load)
        with m.If(self.load):
            m.d.sync += bregs.eq(self.b)
        mul_b = am.Signal(data.ArrayLayout(self.b_shape, self.simd_width))
        m.d.comb += [self.bout.eq(bregs), mul_b.eq(am.Cat(bregs[i] for i in self.idx))]
        names = ("phi_raw", "phi_mac_reg") if self.bounds == "coeff" else ("phi", "phi_reg")
        phi = am.Signal(am.signed(self.phi_width), name=names[0])
        m.d.comb += phi.eq(sum(a.as_signed() * b.as_signed() for a, b in zip(self.a, mul_b)))
        if self.mac_pipeline:
            phi_reg = am.Signal(am.signed(self.phi_width), name=names[1])
            m.d.sync += phi_reg.eq(phi)
            phi = phi_reg

        if self.bounds == "coeff" and not self.mac_pipeline:
            m.submodules.bound_checker = checker = BoundChecker(self.b_shape, self.phi_width, self.buffer_width,
                    self.b_sum_max)
            m.d.comb += [checker.coeff_in.eq(bregs), checker.phi_in.eq(phi), checker.fault_inject.eq(self.fault_inject),
                    self.phi_clipped.eq(checker.clipped)]
            phi_clipped = checker.phi_out
        elif self.bounds == "coeff":
            phi_min_comb, phi_max_comb = coeff_bounds(m, list(bregs), self.b_sum_max, self.phi_width,
                    ("phi_min_comb", "phi_max_comb"))
            phi_min_reg = am.Signal.like(phi_min_comb)
            phi_max_reg = am.Signal.like(phi_max_comb)
            m.d.sync += [phi_min_reg.eq(phi_min_comb), phi_max_reg.eq(phi_max_comb)]
            phi_clipped = am.Signal(am.signed(self.phi_width))
            clip(m, phi, phi_min_reg, phi_max_reg, self.fault_inject, phi_clipped, self.phi_clipped)
        else:
            if self.bounds == "constant":
                lower, upper = self.b_sum_max * -128, self.b_sum_max * 127
            else:
                lower = am.Signal(self.bound_min.shape())
                upper = am.Signal(self.bound_max.shape())
                with m.If(self.load):
                    m.d.sync += [lower.eq(self.bound_min), upper.eq(self.bound_max)]
                m.d.comb += [self.bound_min_out.eq(lower), self.bound_max_out.eq(upper)]
                if self.regions > 1:
                    region = self.region_out if self.mac_pipeline else self.region
                    lower, upper = lower[region], upper[region]
                phi_check = am.Signal(am.signed(self.phi_width))
                m.d.comb += phi_check.eq(am.Mux(self.fault_inject, upper + 1000, phi))
                phi = phi_check
            phi_clipped = am.Signal(am.signed(self.phi_width))
            with m.If(phi < lower):
                m.d.comb += [phi_clipped.eq(lower), self.phi_clipped.eq(1)]
            with m.Elif(phi > upper):
                m.d.comb += [phi_clipped.eq(upper), self.phi_clipped.eq(1)]
            with m.Else():
                m.d.comb += [phi_clipped.eq(phi), self.phi_clipped.eq(0)]
        m.d.sync += [self.cout.eq(self.c.as_signed() + phi_clipped), self.aout.eq(self.a), self.idxout.eq(self.idx)]
        if self.regions > 1:
            m.d.sync += self.region_out.eq(self.region)
        return m

    def copy(self):
        return BoundedPE(self.a_shape, self.b_shape, self.c_shape, self.simd_width, self.buffer_width, self.bounds,
                self.mac_pipeline, self.spline_degree, self.regions)

    def tile(self, rows, cols):
        horizontal = [("a", "aout"), ("idx", "idxout")]
        vertical = [("b", "bout"), ("c", "cout"), ("load", "loadout")]
        columns = ["b", "bout", "c", "cout", "load", "loadout", "phi_clipped", "fault_inject"]
        if self.bounds in ("spline", "shared"):
            vertical += [("bound_min", "bound_min_out"), ("bound_max", "bound_max_out")]
            columns += ["bound_min", "bound_min_out", "bound_max", "bound_max_out"]
        if self.regions > 1:
            horizontal.append(("region", "region_out"))
        row = Tile(self, cols, horizontal, columns)
        return Tile(row, rows, vertical, ["phi_clipped", "fault_inject"] + [port for pair in horizontal for port in pair])
