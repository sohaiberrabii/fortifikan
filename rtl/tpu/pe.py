import amaranth as am
from amaranth.lib import data
from amaranth.lib.wiring import Component, In, Out, Signature
from amaranth.utils import ceil_log2, exact_log2


class ExecuteIO(Signature):
    def __init__(self, input_width, output_width):
        super().__init__({"dense": Out(1), "a": Out(input_width), "cout": In(output_width)})

class PreloadIO(Signature):
    def __init__(self, elem_width, cols):
        super().__init__({"load": Out(cols), "b": Out(elem_width * cols)})

class SimdMac(Component):
    def __init__(self, a_shape, b_shape, c_shape, simd_width):
        super().__init__({
            "a":    In(data.ArrayLayout(a_shape, simd_width)),
            "b":    In(data.ArrayLayout(b_shape, simd_width)),
            "cout": Out(c_shape),
        })

    def elaborate(self, _):
        m = am.Module()
        m.d.comb += self.cout.eq(sum(a * b for a, b in zip(self.a, self.b)))
        return m

class IdxMux(Component):
    def __init__(self, elem_shape, buffer_width, simd_width):
        super().__init__({
            "buf": In(data.ArrayLayout(elem_shape, buffer_width)),
            "idx": In(data.ArrayLayout(ceil_log2(buffer_width), simd_width)),
            "out": Out(data.ArrayLayout(elem_shape, simd_width)),
        })

    def elaborate(self, _):
        m = am.Module()
        m.d.comb += self.out.eq(am.Cat(self.buf[i] for i in self.idx))
        return m

class Adder(Component):
    def __init__(self, a_shape, b_shape, c_shape):
        super().__init__({"a": In(a_shape), "b": In(b_shape), "c": Out(c_shape)})

    def elaborate(self, _):
        m = am.Module()
        m.d.comb += self.c.eq(self.a + self.b)
        return m

def pe_ports(a_shape, b_shape, c_shape, simd_width, buffer_width):
    a, b = data.ArrayLayout(a_shape, simd_width), data.ArrayLayout(b_shape, buffer_width)
    return {"a": In(a), "b": In(b), "c": In(c_shape), "load": In(1),
            "aout": Out(a), "bout": Out(b), "loadout": Out(1), "cout": Out(c_shape)}

def idx_ports(simd_width, buffer_width):
    idx = data.ArrayLayout(ceil_log2(buffer_width), simd_width)
    return {"idx": In(idx), "idxout": Out(idx)}

class PE(Component):
    def __init__(self, a_shape, b_shape, c_shape, simd_width, buffer_width, phi_pipeline=False):
        self.a_shape, self.b_shape, self.c_shape = a_shape, b_shape, c_shape
        self.simd_width, self.buffer_width, self.phi_pipeline = simd_width, buffer_width, phi_pipeline
        self.phi_width = a_shape.width + b_shape.width + exact_log2(simd_width) + 1
        self.simd_mac = SimdMac(a_shape, b_shape, am.signed(self.phi_width), simd_width)
        self.adder = Adder(am.signed(self.phi_width), c_shape, c_shape)
        self.idx_mux = IdxMux(b_shape, buffer_width, simd_width)
        super().__init__(pe_ports(a_shape, b_shape, c_shape, simd_width, buffer_width)
                | idx_ports(simd_width, buffer_width))

    def elaborate(self, _):
        m = am.Module()
        bregs = am.Signal(self.b.shape())
        m.d.comb += self.loadout.eq(self.load)
        with m.If(self.load):
            m.d.sync += bregs.eq(self.b)
        mul_b = am.Signal(data.ArrayLayout(self.b_shape, self.simd_width))
        m.submodules.idx_mux = self.idx_mux
        m.d.comb += [self.idx_mux.buf.eq(bregs), self.idx_mux.idx.eq(self.idx), mul_b.eq(self.idx_mux.out)]
        m.d.comb += self.bout.eq(bregs)
        m.submodules.simd_mac = self.simd_mac
        m.d.comb += [self.simd_mac.a.eq(self.a), self.simd_mac.b.eq(mul_b)]
        phi = am.Signal(am.signed(self.phi_width))
        if self.phi_pipeline:
            m.d.sync += phi.eq(self.simd_mac.cout)
        else:
            m.d.comb += phi.eq(self.simd_mac.cout)
        mac = am.Signal(self.c_shape)
        m.submodules.adder = self.adder
        m.d.comb += [self.adder.a.eq(phi), self.adder.b.eq(self.c), mac.eq(self.adder.c)]
        m.d.sync += [self.cout.eq(mac), self.aout.eq(self.a), self.idxout.eq(self.idx)]
        return m

    def copy(self):
        return PE(self.a_shape, self.b_shape, self.c_shape, self.simd_width, self.buffer_width, self.phi_pipeline)

    def tile(self, rows, cols):
        row = Tile(self, cols, [("a", "aout"), ("idx", "idxout")], ["b", "bout", "c", "cout", "load", "loadout"])
        return Tile(row, rows, [("b", "bout"), ("c", "cout"), ("load", "loadout")], ["a", "aout", "idx", "idxout"])

class Tile(Component):
    def __init__(self, element, n, conn_ports, gather_ports):
        self.conn_ports, self.gather_ports = conn_ports, gather_ports
        self.elem_name = element.__class__.__name__
        self.elements = [element] + [element.copy() for _ in range(n - 1)]
        super().__init__({
            k: v.flow(data.ArrayLayout(v.shape, n) if k in gather_ports else v.shape)
            for k, v in element.signature.members.items()
        })

    def elaborate(self, _):
        m = am.Module()
        for i, elem in enumerate(self.elements):
            m.submodules[f"{self.elem_name}_{i}"] = elem
        for pin, pout in self.conn_ports:
            m.d.comb += [getattr(eout, pin).eq(getattr(ein, pout)) for ein, eout in zip(self.elements[:-1], self.elements[1:])]
            m.d.comb += [getattr(self.elements[0], pin).eq(getattr(self, pin)),
                    getattr(self, pout).eq(getattr(self.elements[-1], pout))]
        for p in self.gather_ports:
            packed = am.Cat(getattr(e, p) for e in self.elements)
            m.d.comb += packed.eq(getattr(self, p)) if self.signature.members[p].flow == In else getattr(self, p).eq(packed)
        return m

    def copy(self):
        return Tile(self.elements[0].copy(), len(self.elements), self.conn_ports, self.gather_ports)

class Shifter(Component):
    def __init__(self, shape, length):
        self.length = length
        self.regs = am.Signal(data.ArrayLayout(shape, length))
        super().__init__({"en": In(1, init=1), "d": In(shape), "q": Out(shape)})

    def elaborate(self, _):
        m = am.Module()
        if self.length == 0:
            m.d.comb += self.q.eq(self.d)
        else:
            m.d.comb += self.q.eq(self.regs[-1])
            with m.If(self.en):
                m.d.sync += self.regs.eq(am.Cat(self.d, self.regs[:-1]))
        return m

class SystolicDelay(Component):
    def __init__(self, component, port, start=0, reverse=False):
        self.port, self.component = port, component
        port_shape = component.signature.members[port].shape
        shifters = [Shifter(port_shape.elem_shape, start + i) for i in range(port_shape.length)]
        self.shifters = shifters[::-1] if reverse else shifters
        super().__init__(component.signature)

    def elaborate(self, _):
        m = am.Module()
        m.submodules[f"{self.component.__class__.__name__}"] = self.component
        if self.signature.members[self.port].flow == In:
            inv, outv = getattr(self, self.port), getattr(self.component, self.port)
        else:
            outv, inv = getattr(self, self.port), getattr(self.component, self.port)
        for i, shifter in enumerate(self.shifters):
            m.submodules[f"Shifter{i}"] = shifter
            m.d.comb += [shifter.d.eq(inv[i]), outv[i].eq(shifter.q)]
        m.d.comb += [
            getattr(self.component, k).eq(getattr(self, k)) if v.flow == In else getattr(self, k).eq(getattr(self.component, k))
            for k, v in self.signature.members.items() if k != self.port]
        return m
