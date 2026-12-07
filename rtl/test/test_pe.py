import random

import amaranth as am
import pytest
from amaranth.hdl import Period
from amaranth.sim import Simulator

from tpu.pe import PE
from tpu.pe_bounded import BoundedPE

SHAPES = am.signed(8), am.signed(8), am.signed(32)
BOUND_PAIRS = [(-32768, -30000), (30000, 32767), (-7, 9), (0, 0), (-1, 1), (-3000, 2500)]


def wrap32(value):
    return (value + (1 << 31)) % (1 << 32) - (1 << 31)

def simulate(dut, testbench):
    sim = Simulator(dut)
    sim.add_clock(Period(MHz=1))
    sim.add_testbench(testbench)
    sim.run()

def expected_bounds(bounds, weights, pair):
    if bounds == "constant":
        return 192 * -128, 192 * 127
    if bounds == "coeff":
        return 192 * min(min(weights), 0), 192 * max(max(weights), 0)
    return pair

@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("bounds", [None, "constant", "coeff", "spline"])
def test_pe(bounds, pipeline):
    dut = PE(*SHAPES, 4, 8, phi_pipeline=pipeline) if bounds is None else BoundedPE(*SHAPES, 4, 8, bounds, mac_pipeline=pipeline)
    rng = random.Random(0)

    async def testbench(ctx):
        for pair in BOUND_PAIRS * 3:
            weights = [rng.choice([-128, 127, 0, rng.randint(-128, 127)]) for _ in range(8)]
            ctx.set(dut.load, 1)
            for i, w in enumerate(weights):
                ctx.set(dut.b[i], w)
            if bounds == "spline":
                ctx.set(dut.bound_min, pair[0])
                ctx.set(dut.bound_max, pair[1])
            await ctx.tick()
            ctx.set(dut.load, 0)
            assert [ctx.get(dut.bout[i]) for i in range(8)] == weights
            lower, upper = expected_bounds(bounds, weights, pair)
            previous_phi = 0
            for step in range(60):
                a = [rng.randint(-128, 127) for _ in range(4)]
                idx = [rng.randrange(8) for _ in range(4)]
                c = rng.choice([-(1 << 31), (1 << 31) - 1, rng.randint(-100000, 100000)])
                inject = bounds in ("coeff", "spline") and rng.random() < 0.1
                for i in range(4):
                    ctx.set(dut.a[i], a[i])
                    ctx.set(dut.idx[i], idx[i])
                ctx.set(dut.c, c)
                if bounds is not None:
                    ctx.set(dut.fault_inject, inject)
                phi = sum(x * weights[j] for x, j in zip(a, idx))
                checked = None if pipeline and step == 0 else upper + 1000 if inject else previous_phi if pipeline else phi
                if checked is not None:
                    clipped = checked if bounds is None else lower if checked < lower else upper if checked > upper else checked
                    if bounds is not None:
                        assert ctx.get(dut.phi_clipped) == (clipped != checked)
                await ctx.tick()
                if checked is not None:
                    assert ctx.get(dut.cout) == wrap32(c + clipped)
                    assert [ctx.get(dut.aout[i]) for i in range(4)] == a
                    assert [ctx.get(dut.idxout[i]) for i in range(4)] == idx
                previous_phi = phi

    simulate(dut, testbench)

def test_spline_bounds_move_down_a_column_with_the_weights():
    dut = BoundedPE(*SHAPES, 4, 8, "spline").tile(2, 1)

    async def testbench(ctx):
        for weight, lower, upper in [(1, -100, 100), (2, -200, 200)]:
            ctx.set(dut.load[0], 1)
            for i in range(8):
                ctx.set(dut.b[0][i], weight)
            ctx.set(dut.bound_min[0], lower)
            ctx.set(dut.bound_max[0], upper)
            await ctx.tick()
        ctx.set(dut.load[0], 0)
        for row, (weight, lower, upper) in enumerate([(2, -200, 200), (1, -100, 100)]):
            pe = dut.elements[row].elements[0]
            assert [ctx.get(pe.bout[i]) for i in range(8)] == [weight] * 8
            assert (ctx.get(pe.bound_min_out), ctx.get(pe.bound_max_out)) == (lower, upper)

    simulate(dut, testbench)

@pytest.mark.parametrize("pipeline", [False, True])
def test_region_selects_the_spline_bound_pair(pipeline):
    dut = BoundedPE(*SHAPES, 4, 8, "spline", mac_pipeline=pipeline, regions=4)
    pairs = BOUND_PAIRS[2:]
    rng = random.Random(0)

    async def testbench(ctx):
        weights = [rng.randint(-128, 127) for _ in range(8)]
        ctx.set(dut.load, 1)
        for i, w in enumerate(weights):
            ctx.set(dut.b[i], w)
        for r, (lower, upper) in enumerate(pairs):
            ctx.set(dut.bound_min[r], lower)
            ctx.set(dut.bound_max[r], upper)
        await ctx.tick()
        ctx.set(dut.load, 0)
        previous = None
        for _ in range(200):
            a = [rng.randint(-128, 127) for _ in range(4)]
            idx = [rng.randrange(8) for _ in range(4)]
            region, c = rng.randrange(4), rng.randint(-100000, 100000)
            for i in range(4):
                ctx.set(dut.a[i], a[i])
                ctx.set(dut.idx[i], idx[i])
            ctx.set(dut.region, region)
            ctx.set(dut.c, c)
            current = sum(x * weights[j] for x, j in zip(a, idx)), region
            checked = previous if pipeline else current
            await ctx.tick()
            if checked is not None:
                lower, upper = pairs[checked[1]]
                assert ctx.get(dut.cout) == c + min(max(checked[0], lower), upper)
            assert ctx.get(dut.region_out) == region
            previous = current

    simulate(dut, testbench)
