"""Model of libdevice's log1pf (the kit's LLVM IR) and _exp_rr + _sqrt_softplus, in IEEE fp32, to compare against the
correctly rounded value (float64) and against Triton's own output on the GPU. Local analysis only."""

import math
import numpy as np

F = np.float32


def f32(x):
    return np.float32(x)


def fma(a, b, c):
    return np.float32(math.fma(float(a), float(b), float(c)))


def bits(x):
    return int(np.float32(x).view(np.uint32))


def from_bits(u):
    return np.uint32(u).view(np.float32)


def ulps(a, b):
    """signed ulp distance a - b (same sign, similar magnitude)."""
    ia, ib = bits(a), bits(b)
    return ia - ib


LOG2E = from_bits(0x3FB8AA3B)
LN2HI = from_bits(0xBF317200)
LN2LO = from_bits(0xB5BFBE8E)
I5040 = from_bits(0x39500D01)
I720 = from_bits(0x3AB60B61)
I120 = from_bits(0x3C088889)
I24 = from_bits(0x3D2AAAAB)
I6 = from_bits(0x3E2AAAAB)
C666 = from_bits(0x3F2AAAAB)
L2HI = from_bits(0x3F317218)
L2LO = from_bits(0xB102E308)
C0 = from_bits(0x3E9B6DAC)
C1 = from_bits(0x3ECC95A3)
C2 = from_bits(0x3F2AAADA)
QS = [np.float32(1.0 / 5040.0), np.float32(1.0 / 720.0), np.float32(1.0 / 120.0), np.float32(1.0 / 24.0),
      np.float32(1.0 / 6.0), np.float32(0.5), np.float32(1.0), np.float32(1.0)]


def exp_rr(x):
    x = F(x)
    if x == x:
        if x < -150.0:
            x = F(-150.0)
        elif x > 100.0:
            x = F(100.0)
    n = F(np.floor(fma(x, LOG2E, F(0.5))))
    r = fma(n, LN2HI, x)
    r = fma(n, LN2LO, r)
    p = fma(r, QS[0], QS[1])
    p = fma(p, r, QS[2])
    p = fma(p, r, QS[3])
    p = fma(p, r, QS[4])
    p = fma(p, r, QS[5])
    p = fma(p, r, QS[6])
    p = fma(p, r, QS[7])
    return np.float32(math.ldexp(float(p), int(n)))


def frexp32(x):
    m, e = math.frexp(float(x))
    return F(m), e


def log1p_model(x):
    """libdevice __nv_log1pf, op for op from the kit's LLVM IR (the fmul %1191 feeding fadd %1192 fused)."""
    x = F(x)
    s = F(x + F(1.0))
    b = F(s - F(1.0))
    c0 = F(b - s)
    c1 = F(c0 + F(1.0))
    d0 = F(x - b)
    d1 = F(d0 + c1)
    dm, de = math.frexp(float(s))          # exponent from the double widening
    m, _ = frexp32(s)                      # mantissa in f32
    # The kit's LLVM IR has "e = frexp_exp + (m < 2/3)", but the code the backend emits is v_frexp_exp_i32_f64 then
    # "sub (m < 2/3)", i.e. minus one below 2/3 in C's frexp convention -- the sign that puts the reduced argument in
    # [2/3, 4/3), the polynomial's fit range. Verified against the correctly rounded log1p below.
    e = de - (1 if m < C666 else 0)
    ef = F(e)
    h = F(ef * L2HI)
    l0 = fma(ef, L2HI, F(-h))
    l1 = fma(ef, L2LO, l0)
    y = np.float32(math.ldexp(float(s), -e))
    t1 = F(y - F(1.0))
    dy = np.float32(math.ldexp(float(d1), -e))
    t2 = F(t1 + F(1.0))
    t3 = F(y - t2)
    t4 = F(dy + t3)
    t5 = F(t1 + t4)
    u0 = F(y + F(1.0))
    u1 = F(u0 - F(1.0))
    u2 = F(y - u1)
    u3 = F(dy + u2)
    dn = F(u0 + u3)
    d2 = F(dn - u0)
    d3 = F(u3 - d2)
    rc = np.float32(1.0 / float(dn))        # hardware reciprocal (approximate!) -- see note
    q0 = F(t5 * rc)
    p0 = F(dn * q0)
    e1 = fma(q0, dn, F(-p0))
    e2 = fma(q0, d3, e1)
    p1 = F(p0 + e2)
    f0 = F(t5 - p1)
    f1 = F(t5 - t1)
    f2 = F(t4 - f1)
    f3 = F(t5 - f0)
    f4 = F(f3 - p1)
    f5 = F(f2 + f4)
    f6 = F(p1 - p0)
    f7 = F(f6 - e2)
    f8 = F(f7 + f5)
    f9 = F(f0 + f8)
    q1 = F(rc * f9)
    g0 = F(q0 + q1)
    g1 = F(g0 - q0)
    g2 = F(q1 - g1)
    p2 = F(dn * q1)
    e3 = fma(q1, dn, F(-p2))
    e4 = fma(q1, d3, e3)
    p3 = F(p2 + e4)
    h0 = F(f9 - p3)
    h1 = F(f0 - f9)
    h2 = F(f8 + h1)
    h3 = F(f9 - h0)
    h4 = F(h3 - p3)
    h5 = F(h2 + h4)
    h6 = F(p3 - p2)
    h7 = F(h6 - e4)
    h8 = F(h7 + h5)
    r20 = F(h0 + h8)
    w1 = fma(rc, r20, g2)
    r21 = F(g0 + w1)
    r2 = F(r21 * r21)
    pa = fma(r2, C0, C1)
    pb = fma(r2, pa, C2)
    r22 = F(r21 - g0)
    r23 = F(w1 - r22)
    m1 = F(h + l1)
    m2 = F(m1 - h)
    m3 = F(l1 - m2)
    tw = F(r21 * F(2.0))
    tw2 = F(r23 * F(2.0))
    r3 = F(r21 * r2)
    q3 = F(r3 * pb)
    a0 = fma(F(2.0), r21, q3)
    a1 = F(a0 - tw)
    a2 = F(q3 - a1)
    a3 = fma(F(2.0), r23, a2)
    a4 = F(a0 + a3)
    a5 = F(a4 - a0)
    a6 = F(a3 - a5)
    b0 = F(m1 + a4)
    b1 = F(b0 - m1)
    b2 = F(b0 - b1)
    b3 = F(m1 - b2)
    b4 = F(a4 - b1)
    b5 = F(b4 + b3)
    b6 = F(m3 + a6)
    b7 = F(b6 - m3)
    b8 = F(b6 - b7)
    b9 = F(m3 - b8)
    b10 = F(a6 - b7)
    b11 = F(b10 + b9)
    b12 = F(b6 + b5)
    b13 = F(b0 + b12)
    b14 = F(b13 - b0)
    b15 = F(b12 - b14)
    b16 = F(b11 + b15)
    return F(b13 + b16)


def score_model(lg):
    lg = F(lg)
    if lg < F(-16.0):
        return exp_rr(F(0.5) * lg)
    if lg > F(20.0):
        return np.float32(math.sqrt(float(lg)))
    return np.float32(math.sqrt(float(log1p_model(exp_rr(lg)))))


def score_cr(lg):
    f = float(F(lg))
    if f > 20.0:
        v = math.sqrt(f)
    elif f < -16.0:
        v = math.exp(0.5 * f)
    else:
        v = math.sqrt(math.log1p(math.exp(f)))
    return np.float32(v)


if __name__ == "__main__":
    print("lg          model      CR         ulps")
    worst = 0
    for lg in [19.9, 15.0, 12.0, 8.0, 5.0, 3.2763803, 3.1261365, 2.0, 1.0, 0.5, 0.0, -1.0, -5.0, -10.0, -15.9]:
        m = score_model(F(lg))
        c = score_cr(F(lg))
        d = ulps(m, c)
        worst = max(worst, abs(d))
        print(f"{lg:10.6f}  {float(m):.9e} {float(c):.9e} {d:+5d}")
    print("worst", worst)
