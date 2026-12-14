#!/usr/bin/env python3
# spectrum_test.py -- Group-character spectrum of the plain box F(1) = {P affine : x(P) < X},
# X = floor(sqrt(p)) (m = 2), computed via double-precision (complex128) FFT and verified
# against Parseval, exact integer pair-counting E_2, discrete-log injectivity, and f^4/n <= E_2 <= f^3.
#
# Identities:
#   E2 = sum_R r(R)^2 = (1/n) sum_j |Shat_j|^4,   Shat_j = sum_{P in F(1)} psi_j(P),
#   psi_j -- characters of G = E(F_p) ~ Z/d1 x Z/d2, j = (j1,j2).
#
# Inversion symmetry A = -A forces Shat_j real => real-Gaussian / chi^2_1 heuristic (f = o(n)):
#   R          = sum_{j!=0}|Shat|^4 / ((n-1) f^2)   [exact random-sym E[R] = 3 - 3/f - 6f/n + O(f^2/n^2)]
#   M/sqrt(f)  = max_{j!=0}|Shat| / sqrt(f)         [max of (n-n2)/2 real |N(0,1)| ~ sqrt(2 ln p)]
#   q99        = 99th percentile of |Shat_j|^2 / f over nontrivial characters j != 0  [chi^2_1: 6.6349]
#   t2         = (#{|Shat_j|^2 >= 2f, j != 0}/(n-1)) / e^{-2}                         [chi^2_1: 1.1623]
#   Ttw/sqrt(X)= max_{j!=0} |sum_{x<X} chi(f(x)) e(jx)| / sqrt(X)
#
# PART 1 (SEED1=20261214, 12 curves) + PART 2 (SEED2=31415926, 32 curves) = 44 nonsingular curves.
# Writes full-precision data_spectrum.json and UTF-8 summary log wyniki_spectrum.txt.
import json, sys, random
import numpy as np
from math import isqrt, log, exp

sys.stdout.reconfigure(encoding="utf-8")
SEED1 = 20261214
SEED2 = 31415926


class _Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.o = sys.stdout

    def write(self, s):
        self.o.write(s)
        self.f.write(s)
        return len(s)

    def flush(self):
        self.o.flush()
        self.f.flush()

    def close(self):
        self.f.close()

# ---------------------------------------------------------------- helpers
def is_prime(m):
    if m < 2: return False
    for sp in (2,3,5,7,11,13,17,19,23,29,31,37):
        if m % sp == 0: return m == sp
    d, r = m-1, 0
    while d % 2 == 0: d //= 2; r += 1
    for bb in (2,3,5,7,11,13,17,19,23,29,31,37):
        x = pow(bb, d, m)
        if x == 1 or x == m-1: continue
        for _ in range(r-1):
            x = x*x % m
            if x == m-1: break
        else: return False
    return True

def sqrt_gen(f, p):
    f %= p
    if f == 0: return 0
    if pow(f, (p-1)//2, p) != 1: return None
    if p % 4 == 3:
        r = pow(f, (p+1)//4, p)
        return r if r*r % p == f else None
    q = p-1; s = 0
    while q % 2 == 0: q //= 2; s += 1
    z = 2
    while pow(z, (p-1)//2, p) != p-1: z += 1
    m = s; c = pow(z,q,p); t = pow(f,q,p); r = pow(f,(q+1)//2,p)
    while True:
        if t == 1: return r
        i = 0; tt = t
        while tt != 1:
            tt = tt*tt % p; i += 1
            if i == m: return None
        b = pow(c, 1 << (m-i-1), p)
        m = i; c = b*b % p; t = t*c % p; r = r*b % p

def add(P1, P2, p, a):
    if P1 is None: return P2
    if P2 is None: return P1
    x1,y1 = P1; x2,y2 = P2
    if x1 == x2:
        if (y1+y2) % p == 0: return None
        l = (3*x1*x1 + a) * pow(2*y1, p-2, p) % p
    else:
        l = (y2-y1) * pow(x2-x1, p-2, p) % p
    x3 = (l*l - x1 - x2) % p
    y3 = (l*(x1-x3) - y1) % p
    return (x3, y3)

def mul(P, c, p, a):
    R = None
    while c:
        if c & 1: R = add(R, P, p, a)
        P = add(P, P, p, a)
        c >>= 1
    return R

def neg(P, p):
    return None if P is None else (P[0], (-P[1]) % p)

def legendre(f, p):
    f %= p
    if f == 0: return 0
    return 1 if pow(f, (p-1)//2, p) == 1 else -1

def affine_points(p, a, b):
    pts = []
    for x in range(p):
        f = (x*x*x + a*x + b) % p
        if f == 0:
            pts.append((x, 0))
        elif pow(f, (p-1)//2, p) == 1:
            y = sqrt_gen(f, p)
            if y is not None:
                pts.append((x, y)); pts.append((x, (-y) % p))
    return pts

def prime_factors(m):
    fs = {}; d = 2; mm = m
    while d*d <= mm:
        while mm % d == 0:
            fs[d] = fs.get(d, 0) + 1; mm //= d
        d += 1 if d == 2 else 2
    if mm > 1: fs[mm] = fs.get(mm, 0) + 1
    return fs

def order_of(P, n, p, a):
    o = n
    for q in prime_factors(n):
        while o % q == 0 and mul(P, o//q, p, a) is None:
            o //= q
    return o

def rand_point(p, a, b, rng):
    for _ in range(200):
        x = rng.randrange(p)
        f = (x*x*x + a*x + b) % p
        if pow(f, (p-1)//2, p) == 1:
            y = sqrt_gen(f, p)
            if y is not None: return (x, y)
    return None

def E2_direct(F, p, a):
    tally = {}
    for P1 in F:
        for P2 in F:
            R = add(P1, P2, p, a)
            tally[R] = tally.get(R, 0) + 1
    return sum(v*v for v in tally.values())

def next_prime_odd(rng, bits):
    p = rng.randrange(2**(bits-1), 2**bits) | 1   # force odd starting value
    while not is_prime(p): p += 2
    return p

# ---------------------------------------------------------------- group structure + dlog
def dlog_G2(Q, baby2, m2, nG2, p, a):
    """Return t >= 0 with Q = t*G2 (t < m2^2), or None."""
    t = Q
    for s in range(m2):
        if t in baby2:
            return s*m2 + baby2[t]
        t = add(t, nG2, p, a)
    return None

def find_G2(p, a, b, n, srng, tries):
    best_o, best_Q = 0, None
    for _ in range(tries):
        Q = rand_point(p, a, b, srng)
        if Q is None: continue
        o = order_of(Q, n, p, a)
        if o > best_o: best_o, best_Q = o, Q
        if o == n: return o, Q, True
    return best_o, best_Q, False

def find_G1(p, a, b, n, d1, srng, baby2, m2, nG2, tries):
    """Find G1 of exact order d1 whose coset generates E/<G2>
    (so (k1, k2) -> k1*G1 + k2*G2 is a group isomorphism Z/d1 x Z/d2 -> E;
    merely generating the quotient is insufficient without ord(G1) = d1).
    When d1 | ord(R), multiplying by ord(R)//d1 yields an element of exact order d1."""
    for _ in range(tries):
        R = rand_point(p, a, b, srng)
        if R is None: continue
        m = order_of(R, n, p, a)
        if m % d1 != 0: continue
        G1 = mul(R, m // d1, p, a)
        if order_of(G1, n, p, a) != d1: continue
        # coset of G1 must generate E/<G2>: smallest k >= 1 with k*G1 in <G2> must equal d1
        Gk = G1; c = None
        for k in range(1, d1+1):
            if dlog_G2(Gk, baby2, m2, nG2, p, a) is not None:
                c = k; break
            Gk = add(Gk, G1, p, a)
        if c == d1:
            return G1
    return None

# ---------------------------------------------------------------- main per-curve analysis
def curve_stats(p, aa, b):
    srng = random.Random(987654321 + p*7919 + aa*104729 + b)
    pts = affine_points(p, aa, b)
    n = len(pts) + 1
    X = isqrt(p)
    while (X+1)**2 <= p: X += 1
    while X**2 > p: X -= 1
    F = [P for P in pts if P[0] < X]
    f = len(F)

    e2 = E2_direct(F, p, aa)

    # --- group structure G ~ Z/d1 x Z/d2, d1 | d2, d1*d2 = n; G2 has exponent order d2
    cyc = False; d2 = G2 = None; d1 = G1 = None; chk = "?"
    for tries in (90, 250, 600):
        o, Q, cyc = find_G2(p, aa, b, n, srng, tries)
        if o is None: continue
        d2, G2 = o, Q
        if cyc:
            d1, G1 = 1, None
            chk = "cyc"
            break
        d1 = n // d2
        if d2 % d1 != 0: continue
        # baby-step table for <G2>
        m2 = isqrt(d2) + 1
        baby2 = {None: 0}
        T = None
        for k in range(1, m2):
            T = add(T, G2, p, aa)
            baby2[T] = k
        m2G2 = mul(G2, m2, p, aa)
        nG2 = neg(m2G2, p)
        G1 = find_G1(p, aa, b, n, d1, srng, baby2, m2, nG2, 400)
        if G1 is not None:
            chk = f"{d1}x{d2}"
            break
    if G1 is None and not cyc:
        chk = "FAIL-struct"
    if cyc:
        m2 = isqrt(n) + 1
        baby2 = {None: 0}
        T = None
        for k in range(1, m2):
            T = add(T, G2, p, aa)
            baby2[T] = k
        m2G2 = mul(G2, m2, p, aa)
        nG2 = neg(m2G2, p)
    baby2 = {None: 0}
    m2 = isqrt(d2) + 1
    T = None
    for k in range(1, m2):
        T = add(T, G2, p, aa)
        baby2[T] = k
    nG2 = neg(mul(G2, m2, p, aa), p)

    # --- box point discrete logs + indicator + FFT
    if d1 == 1:
        carr = np.zeros(n, dtype=np.complex128)
        bad = 0
        for P in F:
            t = dlog_G2(P, baby2, m2, nG2, p, aa)
            if t is None: bad += 1; continue
            carr[t] += 1
        Shat = np.fft.fft(carr)
        ok_inj = int((carr != 0).sum()) == f and bad == 0
    else:
        carr = np.zeros((d1, d2), dtype=np.complex128)
        multsG1 = [None]*d1
        T = None
        for t in range(d1):
            multsG1[t] = T
            T = add(T, G1, p, aa)
        bad = 0
        for P in F:
            for t in range(d1):
                Qt = P if t == 0 else add(P, neg(multsG1[t], p), p, aa)
                kk = dlog_G2(Qt, baby2, m2, nG2, p, aa)
                if kk is not None:
                    carr[t, kk] += 1
                    break
            else:
                bad += 1
        Shat = np.fft.fftn(carr)
        ok_inj = int((carr != 0).sum()) == f and bad == 0

    pw2 = Shat.real**2 + Shat.imag**2          # |Shat_j|^2, n elements
    S0 = Shat.flat[0]                          # = f (trivial character)
    max_imag_err = float(np.abs(Shat.imag).max())
    tot = float(pw2.sum())
    parseval_rel_err = abs(tot - n * f) / max(1.0, float(n * f))
    parseval_ok = parseval_rel_err <= 1e-6
    S4_all = float((pw2**2).sum())             # sum_j |Shat|^4 (including j=0)
    e2_fft = S4_all / n
    e2_abs_err = abs(e2_fft - e2)
    e2_rel_err = e2_abs_err / max(1.0, float(e2))
    e2_ok = e2_abs_err <= max(2.0, 1e-8 * e2)
    # Exact integer Cauchy-Schwarz & trivial bounds: f^4 / n <= E_2 <= f^3
    cs_ok = (e2 * n >= f**4) and (e2 <= f**3)
    struct_ok = (chk != "FAIL-struct") and (d1 * d2 == n)

    pw2nz = pw2.copy()
    triv_val = float(pw2[0]) if d1 == 1 else float(pw2[0, 0])
    assert float(pw2.ravel()[0]) == triv_val
    if d1 == 1: pw2nz[0] = 0.0
    else: pw2nz[0, 0] = 0.0
    S4 = float((pw2nz**2).sum())               # sum_{j!=0} |Shat|^4
    R = S4 / ((n-1)*f*f)
    M2 = float(pw2nz.max()); M = M2**0.5
    Mf = M / f**0.5
    M2flnp = M2 / (f*log(p))
    q = pw2.ravel()[1:] / f
    q99 = float(np.percentile(q, 99))
    tails = {}
    for lam in (1.0, 2.0, 4.0):
        cnt = int((pw2nz >= lam*f).sum())
        tails[lam] = (cnt/(n-1)) / exp(-lam)
    tail2 = tails[2.0]
    Ctail2 = tail2 * (n - 1) * exp(-2.0) * 8.0 / n
    loss_sup = (R * (n - 1) * f * f) / (M2 * (n * f - f * f)) if (M2 > 0 and n * f > f * f) else float("nan")

    main = (f**4) / n
    fluct = e2 - main

    # --- twisted Legendre (x-side object): Ttw(j) = sum_{x<X} chi(f(x)) e(jx)
    v = np.zeros(p, dtype=np.complex128)
    for x in range(X):
        v[x] = legendre(x*x*x + aa*x + b, p)
    Ttw = np.fft.fft(v)
    aT = np.abs(Ttw)
    maxTtw = float(aT[1:].max())               # j = 1..p-1
    TtwX = maxTtw / X**0.5
    R_ttw = float((aT[1:]**4).sum()) / ((p - 1) * X * X)

    n2 = (2 if d1 % 2 == 0 else 1) * (2 if d2 % 2 == 0 else 1)
    a0 = sum(1 for P in F if P[1] == 0)
    chi3 = 1 if p % 3 == 1 else -1             # = ((-3)/p)
    return dict(
        p=int(p), bits=int(p.bit_length()), a=int(aa), b=int(b),
        n=int(n), d1=int(d1), d2=int(d2), n2=int(n2), a0=int(a0),
        X=int(X), f=int(f), cyc=chk,
        e2=int(e2), e2_fft=float(e2_fft),
        main=float(main), fluct=float(fluct),
        f_X=float(f / X), E2_X2=float(e2 / (X * X)),
        main_X2=float(main / (X * X)), fl_X2=float(fluct / (X * X)),
        R=float(R), M=float(M), Mf=float(Mf), M2=float(M2), M2flnp=float(M2flnp),
        q99=float(q99), tail2=float(tail2), Ctail2=float(Ctail2),
        loss_sup=float(loss_sup), TtwX=float(TtwX), maxTtwX=float(TtwX), R_ttw=float(R_ttw),
        chi3=int(chi3),
        parseval_rel_err=float(parseval_rel_err),
        e2_abs_err=float(e2_abs_err),
        e2_rel_err=float(e2_rel_err),
        max_imag_err=float(max_imag_err),
        ok_inj=bool(ok_inj), parseval_ok=bool(parseval_ok),
        e2_ok=bool(e2_ok), cs_ok=bool(cs_ok), struct_ok=bool(struct_ok),
        diag=(f"inj={int((carr != 0).sum())}/{f},bad={bad},"
              f"par={'T' if parseval_ok else 'F'}({parseval_rel_err:.2e}),"
              f"e2={'T' if e2_ok else 'F'}({e2_abs_err:.2e}),"
              f"cs={'T' if cs_ok else 'F'},S0={S0.real:.2f}"),
        ok=bool(ok_inj and parseval_ok and e2_ok and cs_ok and struct_ok),
    )

def fmt_row(tag, st):
    X2 = st["X"]**2
    bits = st["p"].bit_length()
    return (f"{tag} 2^{bits:2d}|{st['p']:6d}|n={st['n']:6d}|{st['cyc']:>7s}| X={st['X']:4d} f={st['f']:4d}"
            f" f/X={st['f']/st['X']:.3f} chi3={st['chi3']:+d}"
            f" | E2={st['e2']:8d} E2/X2={st['e2']/X2:6.3f}"
            f" main/X2={st['main']/X2:6.3f} fl/X2={st['fluct']/X2:6.3f}"
            f" | R={st['R']:5.2f} M/√f={st['Mf']:5.2f} M2/(flnp)={st['M2flnp']:5.2f}"
            f" q99={st['q99']:5.2f} t2={st['tail2']:5.2f} Ttw/√X={st['TtwX']:5.2f}"
            f" | {'ok' if st['ok'] else 'CHK!'}")

def agg(label, rows, keys):
    if not rows: return
    N = len(rows)
    out = [f"  {label:28s} N={N:3d}"]
    for name, fn in keys:
        vals = [fn(st) for st in rows]
        mean = sum(vals)/N
        mx = max(vals); mn = min(vals)
        out.append(f" {name}={mean:.3f}[{mn:.2f},{mx:.2f}]")
    print("".join(out), flush=True)

KEYS = [("f/X", lambda s: s["f"]/s["X"]),
        ("E2/X2", lambda s: s["e2"]/s["X"]**2),
        ("main/X2", lambda s: s["main"]/s["X"]**2),
        ("fl/X2", lambda s: s["fluct"]/s["X"]**2),
        ("R", lambda s: s["R"]),
        ("M/√f", lambda s: s["Mf"]),
        ("M2/(flnp)", lambda s: s["M2flnp"]),
        ("q99", lambda s: s["q99"]),
        ("t2", lambda s: s["tail2"]),
        ("Ttw/√X", lambda s: s["TtwX"])]

def main():
    tee = _Tee("wyniki_spectrum.txt")
    sys.stdout = tee
    try:
        all_rows = []
        # ---------------- PART 1 (SEED1=20261214, 12 curves)
        print("=== PART 1 (SEED1=20261214; 12 nonsingular curves) ===", flush=True)
        print("tag 2^bits|     p|       n|  struct|    X    f  f/X chi3 |     E2 E2/X2  main/X2  fl/X2 |    R  M/√f M2/(flnp)   q99    t2  Ttw/√X | chk", flush=True)
        rng = random.Random(SEED1)
        for bits in (12, 14, 16):
            for typ, afix in (("a=-3", -3), ("rand", None)):
                got = 0; tries = 0
                while got < 2 and tries < 60:
                    tries += 1
                    p = rng.randrange(2**(bits-1), 2**bits) | 1
                    while not is_prime(p): p += 2
                    aa = -3 if afix == -3 else rng.randrange(1, p)
                    b = rng.randrange(2, p)
                    while (4 * aa * aa * aa + 27 * b * b) % p == 0:
                        b = rng.randrange(2, p)
                    st = curve_stats(p, aa, b)
                    st["typ"] = typ
                    st["src"] = "P1"
                    if st["f"] < 8: continue
                    all_rows.append(st)
                    print(fmt_row(f"P1 {typ:5s}", st), flush=True)
                    got += 1

        # ---------------- PART 2 (SEED2=31415926, 32 curves)
        print("\n=== PART 2 (SEED2=31415926; 32 nonsingular curves) ===", flush=True)
        print("tag 2^bits|     p|       n|  struct|    X    f  f/X chi3 |     E2 E2/X2  main/X2  fl/X2 |    R  M/√f M2/(flnp)   q99    t2  Ttw/√X | chk", flush=True)
        rng2 = random.Random(SEED2)
        plan = [(12, 4, 4), (13, 4, 4), (14, 4, 4), (16, 2, 2), (18, 2, 2)]
        for bits, na, nr in plan:
            for typ in ("a=-3", "rand"):
                k = na if typ == "a=-3" else nr
                for _ in range(k):
                    p = next_prime_odd(rng2, bits)
                    aa = -3 if typ == "a=-3" else rng2.randrange(1, p)
                    b = rng2.randrange(2, p)
                    while (4 * aa * aa * aa + 27 * b * b) % p == 0:
                        b = rng2.randrange(2, p)
                    st = curve_stats(p, aa, b)
                    st["typ"] = typ
                    st["src"] = "P2"
                    if st["f"] < 8: continue
                    all_rows.append(st)
                    print(fmt_row(f"P2 {typ:5s}", st), flush=True)

        # ---------------- aggregation
        print("\n=== AGGREGATION (PART1+PART2) ===", flush=True)
        labels = sorted({s["p"].bit_length() for s in all_rows})
        print(" references: random-symmetric M/√f ~ sqrt(2 ln p): "
              + "  ".join(f"2^{bb}: {exp(0.5*log(2*bb*log(2))):.2f}" for bb in labels), flush=True)
        print("             flat spectrum: M/√f = O(1), q99 ~ 1, R ~ 1;  chi^2_1 heuristic (f=o(n)): R -> 3, q99 = 6.6349, t2 = 1.1623", flush=True)
        for bits in labels:
            for typ in ("a=-3", "rand"):
                rows = [s for s in all_rows if s["p"].bit_length() == bits and s["typ"] == typ]
                agg(f"2^{bits} {typ}", rows, KEYS)
        print(flush=True)
        for typ in ("a=-3", "rand"):
            rows = [s for s in all_rows if s["typ"] == typ and s["p"].bit_length() <= 14]
            agg(f"POOLED p<2^15 {typ}", rows, KEYS)
        print(flush=True)
        for c3 in (1, -1):
            rows = [s for s in all_rows if s["typ"] == "a=-3" and s["chi3"] == c3]
            agg(f"a=-3, chi_p(-3)={c3:+d}", rows, KEYS)
        print(flush=True)
        nchk = sum(1 for s in all_rows if s["ok"])
        max_par = max(s["parseval_rel_err"] for s in all_rows)
        max_e2a = max(s["e2_abs_err"] for s in all_rows)
        max_e2r = max(s["e2_rel_err"] for s in all_rows)
        max_im = max(s["max_imag_err"] for s in all_rows)
        print(f" checksums (dlog_inj + Parseval + E2_FFT==E2_direct + f^4/n<=E2<=f^3): {nchk}/{len(all_rows)} ok", flush=True)
        print(f" max residuals: parseval_rel={max_par:.3e}, e2_abs={max_e2a:.3e}, e2_rel={max_e2r:.3e}, max_imag={max_im:.3e}", flush=True)
        bad = [s for s in all_rows if not s["ok"]]
        for s in bad[:8]:
            print(f"  CHK!: p={s['p']} struct={s['cyc']} f={s['f']} | {s['diag']}", flush=True)
        assert nchk == len(all_rows), f"Checksum failure on {len(all_rows) - nchk} curves"

        with open("data_spectrum.json", "w", encoding="utf-8") as jf:
            json.dump({"seeds": {"SEED1": SEED1, "SEED2": SEED2}, "rows": all_rows}, jf, indent=2)
        print(f" saved full-precision dataset to data_spectrum.json ({len(all_rows)} curves)", flush=True)
    finally:
        sys.stdout = tee.o
        tee.close()

if __name__ == "__main__":
    main()
