#!/usr/bin/env python3
# deficit_test.py -- Controlled test of T_0(a, b) = sum_{x<X} chi(x^3+ax+b) for a = -3 vs generic a.
#
# Setup: X = floor(sqrt(p)); f = X + T_0(a, b), all sampled curves strictly nonsingular (4a^3 + 27b^2 != 0 mod p).
#
# PART A0: replica of the 44-curve spectral sample (SEED1=20261214 + SEED2=31415926).
# PART A:  fresh unpaired sample: 5 bit-lengths (12..16 bits) x {a=-3, rand} x 18 nonsingular curves (90/type)
#          + paired (p, b) design (160 primes x 6 b = 960 pairs): d = T_0(-3, b) - T_0(a_rand, b),
#            reporting both d/X (= Delta(f/X)) and d/sqrt(X).
# PART B:  Chebyshev-Dickson identities: U_X = {u: u+u^-1 < X} and twist chi(u)*chi(v^2+bv+1), v=u^3.
# PART C:  Quadratic-character / Galois conditioning on 480 nonsingular a = -3 curves + degenerate pair count D.
# PART D:  2x2 breakdown (curve type x chi_p(-3)).
#
# Pure Python (stdlib only). Output: stdout + wyniki_deficit.txt + data_deficit.json.
import json, sys, random
from math import isqrt

sys.stdout.reconfigure(encoding="utf-8")

class _Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8"); self.o = sys.stdout
    def write(self, s): self.o.write(s); self.f.write(s); return len(s)
    def flush(self): self.o.flush(); self.f.flush()
    def close(self): self.f.close()

SEED_FR = 14122026   # fresh unpaired sample (Part A)
SEED_PR = 26042026   # paired design (Part A')
SEED_B  = 43212026   # Chebyshev-Dickson identities (Part B)
SEED_C  = 27182026   # quadratic character conditioning (Part C)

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

def next_prime_odd(rng, bits):
    p = rng.randrange(2**(bits-1), 2**bits) | 1
    while not is_prime(p): p += 2
    return p

def is_nonsingular(p, a, b):
    return (4 * a * a * a + 27 * b * b) % p != 0

def chi_val(m, p):
    m %= p
    if m == 0: return 0
    return 1 if pow(m, (p-1)//2, p) == 1 else -1

def box_sum(p, a, b, X):
    """Ttw(0) = sum_{x<X} chi(x^3+ax+b)."""
    s = 0; e = (p-1)//2; aa = a % p
    for x in range(X):
        f = (x*x*x + aa*x + b) % p
        if f: s += 1 if pow(f, e, p) == 1 else -1
    return s

_TAB = {}
def legendre_tab(p):
    t = _TAB.get(p)
    if t is None:
        t = [0]*p; e = (p-1)//2
        for m in range(1, p): t[m] = 1 if pow(m, e, p) == 1 else -1
        _TAB[p] = t
    return t

def full_sum(p, a, b):
    """Ttw_full = sum_{x in F_p} chi(x^3+ax+b) = n - p - 1."""
    t = legendre_tab(p); s = 0; aa = a % p
    for x in range(p): s += t[(x*x*x + aa*x + b) % p]
    return s

def inv_table(p):
    inv = [0]*p
    if p > 1: inv[1] = 1
    for u in range(2, p): inv[u] = (p - (p//u)*inv[p % u] % p) % p
    return inv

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

def X_of(p):
    X = isqrt(p)
    while (X+1)*(X+1) <= p: X += 1
    while X*X > p: X -= 1
    return X

def add(P1, P2, p, a):
    if P1 is None: return P2
    if P2 is None: return P1
    x1, y1 = P1; x2, y2 = P2
    if x1 == x2:
        if (y1+y2) % p == 0: return None
        l = (3*x1*x1 + a) * pow(2*y1, p-2, p) % p
    else:
        l = (y2-y1) * pow(x2-x1, p-2, p) % p
    x3 = (l*l - x1 - x2) % p
    y3 = (l*(x1-x3) - y1) % p
    return (x3, y3)

def E2_of(F, p, a):
    tally = {}
    for P1 in F:
        for P2 in F:
            R = add(P1, P2, p, a)
            tally[R] = tally.get(R, 0) + 1
    return sum(v*v for v in tally.values())

def sym_m3(p, b):
    d = {}
    d["chi_m3"] = chi_val(-3, p)
    d["chi_3"]  = chi_val(3, p)
    d["chi_m1"] = chi_val(-1, p)
    d["chi_b"]    = chi_val(b, p)
    d["chi_bm2"]  = chi_val(b-2, p)
    d["chi_bp2"]  = chi_val(b+2, p)
    d["chi_b2m4"] = chi_val(b*b-4, p)      # w in F_p?  (w + w^-1 = -b)
    d["chi_4mb2"] = chi_val(4-b*b, p)
    d["chi_disc"] = chi_val(3*(4-b*b), p)  # disc(x^3-3x+b) = 27(4-b^2); square?
    return d

def cubic_roots(p, b):
    c = 0
    for x in range(p):
        if (x*x*x - 3*x + b) % p == 0: c += 1
    return c

def mean(v): return sum(v)/len(v)
def sd(v):
    if len(v) < 2: return 0.0
    m = mean(v)
    return (sum((t-m)**2 for t in v)/(len(v)-1))**0.5
def welch(v1, v2):
    n1, n2 = len(v1), len(v2)
    se = (sd(v1)**2/n1 + sd(v2)**2/n2)**0.5
    return (mean(v1)-mean(v2))/se if se > 0 else 0.0
def corr(v1, v2):
    s1, s2 = sd(v1), sd(v2)
    if s1 == 0 or s2 == 0: return 0.0
    m1, m2 = mean(v1), mean(v2)
    return sum((a-m1)*(b-m2) for a, b in zip(v1, v2))/((len(v1)-1)*s1*s2)

def desc(vals, label):
    N = len(vals); m = mean(vals); s = sd(vals)
    print(f"   {label:30s} N={N:3d}  mean={m:+.4f}  sd={s:.4f}  min={min(vals):+.4f}  max={max(vals):+.4f}", flush=True)
    return m, s

def curve_row(p, a, b, typ, src):
    X = X_of(p)
    T0 = box_sum(p, a, b, X)
    Tf = full_sum(p, a, b)
    aa = a % p
    F = []
    for x in range(X):
        f = (x*x*x + aa*x + b) % p
        if f == 0:
            F.append((x, 0))
        else:
            y = sqrt_gen(f, p)
            if y is not None:
                F.append((x, y)); F.append((x, (-y) % p))
    e2 = E2_of(F, p, aa)
    return dict(p=p, a=a, b=b, X=X, f=X+T0, T0=T0, Tf=Tf, n=p+1+Tf, typ=typ, src=src,
                fx=T0/X, sx=T0/X**0.5, e2=e2, e2x2=e2/X**2, chi_m3=chi_val(-3, p))

# ---------------------------------------------------------------- PART A0 (replica)
def partA0():
    print("="*100)
    print("PART A0 -- REPLICA OF ORIGINAL SAMPLE (SEED1=20261214 + SEED2=31415926; 44 curves from data_spectrum.json)")
    print("="*100, flush=True)
    rows = []
    rng = random.Random(20261214)
    for bits in (12, 14, 16):
        for typ, afix in (("a=-3", -3), ("rand", None)):
            got = 0; tries = 0
            while got < 2 and tries < 60:
                tries += 1
                p = rng.randrange(2**(bits-1), 2**bits) | 1
                while not is_prime(p): p += 2
                aa = -3 if afix == -3 else rng.randrange(1, p)
                b = rng.randrange(2, p)
                while not is_nonsingular(p, aa, b):
                    b = rng.randrange(2, p)
                r = curve_row(p, aa, b, typ, "SEED1")
                if r["f"] < 8: continue
                rows.append(r); got += 1
    rng2 = random.Random(31415926)
    for bits, na, nr in [(12,4,4), (13,4,4), (14,4,4), (16,2,2), (18,2,2)]:
        for typ in ("a=-3", "rand"):
            for _ in range(na if typ == "a=-3" else nr):
                p = next_prime_odd(rng2, bits)
                aa = -3 if typ == "a=-3" else rng2.randrange(1, p)
                b = rng2.randrange(2, p)
                while not is_nonsingular(p, aa, b):
                    b = rng2.randrange(2, p)
                r = curve_row(p, aa, b, typ, "SEED2")
                if r["f"] < 8: continue
                rows.append(r)
    print("  src   typ   bits |     p |    X |   f | Ttw(0)/X   Ttw(0)/sqrt(X) | chi(-3) | E2/X^2", flush=True)
    for r in rows:
        print(f"  {r['src']:5s} {r['typ']:5s} 2^{r['p'].bit_length():2d} | {r['p']:6d} | {r['X']:4d} | {r['f']:4d} |"
              f" {r['fx']:+.4f}    {r['sx']:+.3f}      | {r['chi_m3']:+d} | {r['e2x2']:7.3f}", flush=True)
    # aggregation: per bit-length bin and pooled (Ttw(0)/X, Ttw(0)/sqrt(X), E2/X^2)
    for norm in ("fx", "sx", "e2x2"):
        print(f"\n  --- aggregation {norm} (= Ttw(0)/X for fx; Ttw(0)/sqrt(X) for sx) ---", flush=True)
        for bits in sorted({r["p"].bit_length() for r in rows}):
            for typ in ("a=-3", "rand"):
                v = [r[norm] for r in rows if r["p"].bit_length() == bits and r["typ"] == typ]
                if v: desc(v, f"2^{bits} {typ}")
        for typ in ("a=-3", "rand"):
            v = [r[norm] for r in rows if r["typ"] == typ]
            m, s = desc(v, f"POOLED ALL {typ}")
        v3 = [r[norm] for r in rows if r["typ"] == "a=-3"]
        vr = [r[norm] for r in rows if r["typ"] == "rand"]
        z = welch(v3, vr)
        print(f"   Welch z (a=-3 minus rand) = {z:+.2f}   [mean diff: {mean(v3)-mean(vr):+.4f}]", flush=True)
        v3 = [r[norm] for r in rows if r["typ"] == "a=-3" and r["p"].bit_length() <= 14]
        vr = [r[norm] for r in rows if r["typ"] == "rand" and r["p"].bit_length() <= 14]
        print(f"   POOLED p<2^15: a=-3 mean={mean(v3):+.4f} (N={len(v3)})   rand mean={mean(vr):+.4f} (N={len(vr)})"
              f"   gap={mean(v3)-mean(vr):+.4f}  z={welch(v3, vr):+.2f}", flush=True)
        v3 = [r[norm] for r in rows if r["typ"] == "a=-3" and r["src"] == "SEED1"]
        vr = [r[norm] for r in rows if r["typ"] == "rand" and r["src"] == "SEED1"]
        print(f"   SEED1-only (Part-1, 6+6): a=-3 mean={mean(v3):+.4f}   rand mean={mean(vr):+.4f}"
              f"   gap={mean(v3)-mean(vr):+.4f}", flush=True)
    known = {2437: 6326, 3449: 14502, 2203: 11498, 2381: 6932, 9199: 29064, 8609: 39552,
             10061: 54918, 8737: 35924, 44843: 150746, 43933: 165582, 45053: 159174, 36821: 161660}
    okc = sum(1 for r in rows if r["src"] == "SEED1" and r["e2"] == known.get(r["p"], -1))
    ns1 = sum(1 for r in rows if r["src"] == "SEED1")
    print(f"   checksum E2 (SEED1 exact match): {okc}/{ns1}", flush=True)
    return rows

# ---------------------------------------------------------------- PART A (fresh + paired)
def partA_fresh():
    print("\n" + "="*100)
    print(f"PART A -- FRESH UNPAIRED SAMPLE (SEED={SEED_FR}): 5 bit-lengths (12..16b) x 2 types x 18 nonsingular curves (N=90/type)")
    print("="*100, flush=True)
    rng = random.Random(SEED_FR)
    rows = []
    for bits in (12, 13, 14, 15, 16):
        for typ in ("a=-3", "rand"):
            for _ in range(18):
                p = next_prime_odd(rng, bits)
                aa = -3 if typ == "a=-3" else rng.randrange(1, p)
                b = rng.randrange(2, p)
                while not is_nonsingular(p, aa, b):
                    b = rng.randrange(2, p)
                rows.append(curve_row(p, aa, b, typ, "fresh"))
    for norm in ("fx", "sx", "e2x2"):
        print(f"\n  --- aggregation {norm} ---", flush=True)
        for bits in (12, 13, 14, 15, 16):
            line = f"  2^{bits}: "
            for typ in ("a=-3", "rand"):
                v = [r[norm] for r in rows if r["p"].bit_length() == bits and r["typ"] == typ]
                m, s = mean(v), sd(v)
                line += f"{typ}: mean={m:+.4f} sd={s:.4f} [{min(v):+.2f},{max(v):+.2f}]   "
            m3 = mean([r[norm] for r in rows if r["p"].bit_length() == bits and r["typ"] == "a=-3"])
            mr = mean([r[norm] for r in rows if r["p"].bit_length() == bits and r["typ"] == "rand"])
            line += f" gap={m3-mr:+.4f}"
            print(line, flush=True)
        for typ in ("a=-3", "rand"):
            v = [r[norm] for r in rows if r["typ"] == typ]
            desc(v, f"POOLED 2^12-2^16 {typ}")
        v3 = [r[norm] for r in rows if r["typ"] == "a=-3"]
        vr = [r[norm] for r in rows if r["typ"] == "rand"]
        z = welch(v3, vr)
        tr3 = sorted(v3)[3:-3]; trr = sorted(vr)[3:-3]   # trimmed (drop 3 from each tail)
        zt = welch(tr3, trr)
        print(f"   Welch z = {z:+.2f}  (mean diff {mean(v3)-mean(vr):+.4f});  trimmed(+-3): z = {zt:+.2f}", flush=True)
    # sign consistency across bit-length bins
    cons = []
    for bits in (12, 13, 14, 15, 16):
        m3 = mean([r["sx"] for r in rows if r["p"].bit_length() == bits and r["typ"] == "a=-3"])
        mr = mean([r["sx"] for r in rows if r["p"].bit_length() == bits and r["typ"] == "rand"])
        cons.append(m3 < mr)
    print(f"   sign consistency (a=-3 lower in Ttw/sqrtX): {sum(cons)}/5 bins  {cons}", flush=True)
    # correlations Ttw(0) vs Ttw_full (n)
    for typ in ("a=-3", "rand"):
        v = [r for r in rows if r["typ"] == typ]
        print(f"   corr(Ttw(0)/sqrtX, Ttw_full/sqrt(p)) [{typ}] = "
              f"{corr([r['sx'] for r in v], [r['Tf']/r['p']**0.5 for r in v]):+.3f}", flush=True)
    return rows

def partA_paired():
    print("\n" + "="*100)
    print(f"PART A' -- PAIRED DESIGN (SEED={SEED_PR}): same (p,b), a=-3 vs a=rand; 160 prime draws x 6 b (all nonsingular)")
    print("="*100, flush=True)
    rng = random.Random(SEED_PR)
    records = []
    draw_idx = 0
    for bits in (12, 13, 14, 15, 16):
        row_sx = []
        row_fx = []
        for _ in range(32):
            p = next_prime_odd(rng, bits)
            X = X_of(p)
            for _ in range(6):
                b = rng.randrange(2, p)
                ap = rng.randrange(1, p)
                while not (is_nonsingular(p, -3, b) and is_nonsingular(p, ap, b)):
                    b = rng.randrange(2, p)
                    ap = rng.randrange(1, p)
                raw_d = box_sum(p, -3, b, X) - box_sum(p, ap, b, X)
                d_sx = raw_d / X**0.5
                d_fx = raw_d / X
                records.append(dict(
                    bits=int(bits), draw_idx=int(draw_idx), p=int(p),
                    b=int(b), ap=int(ap), X=int(X), raw_d=int(raw_d),
                    d_sx=float(d_sx), d_fx=float(d_fx),
                ))
                row_sx.append(d_sx)
                row_fx.append(d_fx)
            draw_idx += 1
        print(f"  {bits}b: mean(d/sqrtX) = {mean(row_sx):+.3f}  mean(d/X) = {mean(row_fx):+.4f}  (N={len(row_sx)})", flush=True)

    # Pair-level (N = 960)
    v_sx = [r["d_sx"] for r in records]
    v_fx = [r["d_fx"] for r in records]
    N = len(records)
    m_sx = mean(v_sx); s_sx = sd(v_sx); se_sx = s_sx / N**0.5
    z_sx = m_sx / se_sx if se_sx > 0 else 0.0
    m_fx = mean(v_fx); s_fx = sd(v_fx); se_fx = s_fx / N**0.5
    z_fx = m_fx / se_fx if se_fx > 0 else 0.0

    # Prime-draw clustered (160 draws, averaging 6 pairs per draw)
    by_draw = {}
    for r in records:
        by_draw.setdefault(r["draw_idx"], []).append(r)
    dr_sx = [mean([r["d_sx"] for r in rs]) for rs in by_draw.values()]
    dr_fx = [mean([r["d_fx"] for r in rs]) for rs in by_draw.values()]
    n_dr = len(dr_sx)
    mdr_sx = mean(dr_sx); sedr_sx = sd(dr_sx) / n_dr**0.5; zdr_sx = mdr_sx / sedr_sx
    mdr_fx = mean(dr_fx); sedr_fx = sd(dr_fx) / n_dr**0.5; zdr_fx = mdr_fx / sedr_fx

    # Distinct-prime clustered (averaging all pairs sharing the exact same prime p)
    by_p = {}
    for r in records:
        by_p.setdefault(r["p"], []).append(r)
    pr_sx = [mean([r["d_sx"] for r in rs]) for rs in by_p.values()]
    pr_fx = [mean([r["d_fx"] for r in rs]) for rs in by_p.values()]
    n_pr = len(pr_sx)
    mpr_sx = mean(pr_sx); sepr_sx = sd(pr_sx) / n_pr**0.5; zpr_sx = mpr_sx / sepr_sx
    mpr_fx = mean(pr_fx); sepr_fx = sd(pr_fx) / n_pr**0.5; zpr_fx = mpr_fx / sepr_fx

    print(f"   PAIRED (pair-level, N={N}):  mean(d/sqrtX) = {m_sx:+.4f}  sd = {s_sx:.4f}  se = {se_sx:.4f}  z = {z_sx:+.2f}", flush=True)
    print(f"   PAIRED (pair-level, N={N}):  mean(d/X)     = {m_fx:+.4f}  sd = {s_fx:.4f}  se = {se_fx:.4f}  z = {z_fx:+.2f}", flush=True)
    print(f"   PAIRED (160 prime draws):   mean(d/sqrtX) = {mdr_sx:+.4f}  se = {sedr_sx:.4f}  z = {zdr_sx:+.2f}", flush=True)
    print(f"   PAIRED (160 prime draws):   mean(d/X)     = {mdr_fx:+.4f}  se = {sedr_fx:.4f}  z = {zdr_fx:+.2f}", flush=True)
    print(f"   PAIRED ({n_pr} distinct primes): mean(d/sqrtX) = {mpr_sx:+.4f}  se = {sepr_sx:.4f}  z = {zpr_sx:+.2f}", flush=True)
    print(f"   PAIRED ({n_pr} distinct primes): mean(d/X)     = {mpr_fx:+.4f}  se = {sepr_fx:.4f}  z = {zpr_fx:+.2f}", flush=True)
    print(f"   (H0: E[d]=0 -- mean T_0 = 0 both for a=-3 over b and for generic a)", flush=True)
    return records

# ---------------------------------------------------------------- PART B (Chebyshev-Dickson)
def partB():
    print("\n" + "="*100)
    print(f"PART B -- CHEBYSHEV-DICKSON (SEED={SEED_B}): x = u+u^-1, x^3-3x = u^3+u^-3; identities + twist")
    print("="*100, flush=True)
    rng = random.Random(SEED_B)
    ok = dict(U=0, Q=0, tw=0, full=0, w=0, v2=0); N = 10; n2 = 0; nw = 0
    for _ in range(N):
        bits = rng.choice([12, 13, 14])
        p = next_prime_odd(rng, bits)
        b = rng.randrange(2, p)
        while not is_nonsingular(p, -3, b):
            b = rng.randrange(2, p)
        X = X_of(p)
        T0 = box_sum(p, -3, b, X)
        Tf = full_sum(p, -3, b)
        inv = inv_table(p)
        # Usum = sum_{u in U_X} chi(u^3+u^-3+b);  U_X = {u: (u+u^-1) mod p < X}
        Us = 0; Qx = 0; Ucnt = 0; us_list = []
        for u in range(1, p):
            iu = inv[u]
            x = (u + iu) % p
            if x < X:
                u3 = u*u % p * u % p
                v3 = iu*iu % p * iu % p
                val = chi_val((u3 + v3 + b) % p, p)
                Us += val; Ucnt += 1
                if len(us_list) < 400: us_list.append((u, u3, v3))
            # Q_X = sum_{x<X} chi((x^2-4)(x^3-3x+b))
        for x in range(X):
            Qx += chi_val((x*x-4) * (x*x*x - 3*x + b), p)
        ok["U"]  += (Us == T0 + Qx)                       # Usum = T0 + Q_X  (m(x)=1+chi(x^2-4))
        ok["Q"]  += (Ucnt == X + sum(chi_val(x*x-4, p) for x in range(X)))  # |U_X| = X + sum chi(x^2-4)
        # pointwise twist: chi(u^3+u^-3+b) == chi(u)*chi(v^2+bv+1), v=u^3
        nt = 0; oktw = 0
        for (u, u3, v3) in us_list[::max(1, len(us_list)//20)]:
            v = u3
            lhs = chi_val((v + v3 + b) % p, p)
            rhs = chi_val(u, p) * chi_val((v*v + b*v + 1) % p, p)
            nt += 1; oktw += (lhs == rhs)
        ok["tw"] += (nt > 0 and oktw == nt)
        # full line: sum_{u!=0} chi(u^3+u^-3+b) == (n-p-1) + Q_full
        Uf = 0
        for u in range(1, p):
            iu = inv[u]
            Uf += chi_val((pow(u, 3, p) + pow(iu, 3, p) + b) % p, p)
        Qf = sum(chi_val((x*x-4)*(x*x*x-3*x+b), p) for x in range(p))
        ok["full"] += (Uf == Tf + Qf)
        # Eisenstein: when chi(b^2-4)=1 we have w in F_p, w+w^-1 = -b and
        # chi(u^3+u^-3+b) = chi(u)*chi(u^3-w)*chi(u^3-w^-1)   (splitting v^2+bv+1 = (v-w)(v-w^-1))
        disc = (b*b - 4) % p
        if disc != 0 and chi_val(disc, p) == 1:
            s = sqrt_gen(disc, p)
            w = (-b + s) * pow(2, p-2, p) % p
            wi = pow(w, p-2, p)
            okw = True
            for (u, u3, v3) in us_list[::max(1, len(us_list)//20)]:
                lhs = chi_val((u3 + v3 + b) % p, p)
                rhs = chi_val(u, p) * chi_val((u3 - w) % p, p) * chi_val((u3 - wi) % p, p)
                okw &= (lhs == rhs)
            nw += 1; ok["w"] += okw
        if p % 3 == 2:
            n2 += 1
            Lv = sum(chi_val(v*v*v + b*v*v + v, p) for v in range(1, p))
            ok["v2"] += (Uf == Lv)   # p==2 mod 3: cubing bijection => sum_u = sum_v chi(v^3+bv^2+v)
    print(f"  identities (N={N} curves): Usum=T0+Q_X: {ok['U']}/{N} | |U_X|=X+sum chi(x^2-4): {ok['Q']}/{N} |"
          f" twist chi(u)chi(v^2+bv+1): {ok['tw']}/{N} | sum_u = Ttw_full+Q_full: {ok['full']}/{N} |"
          f" Eisenstein w-split (chi(b^2-4)=1): {ok['w']}/{nw} | p==2mod3: sum_u=sum_v: {ok['v2']}/{n2}", flush=True)
    print("  CONCLUSIONS: (1) summand chi(u^3+u^-3+b) is invariant on the fiber {u, u^-1} (x = u+u^-1);", flush=True)
    print("               fiber multiplicity m(x) = 1+chi(x^2-4) => Usum = T0 + Q_X (Q_X is a degree-5 sum),", flush=True)
    print("               so substitution does not isolate T0; (2) twist chi(u)*chi(v^2+bv+1) is multiplicative in u,", flush=True)
    print("               with palindromic v^2+bv+1 (roots w, w^-1; w+w^-1 = -b; disc b^2-4),", flush=True)
    print("               but the preimage U_X = {u+u^-1 < X} is additively defined, so Burgess does not apply.", flush=True)
    return dict(N=N, nw=nw, n2=n2, ok=ok)

# ---------------------------------------------------------------- PART C (Eisenstein/disc)
def partC():
    print("\n" + "="*100)
    print(f"PART C -- QUADRATIC CHARACTERS / DISCRIMINANT (SEED={SEED_C}): a=-3, 60 primes x 8 b; conditional means of Ttw(0)/sqrt(X)")
    print("="*100, flush=True)
    rng = random.Random(SEED_C)
    rows = []
    for _ in range(60):
        bits = rng.choice([12, 13, 14, 15])
        p = next_prime_odd(rng, bits)
        for _ in range(8):
            b = rng.randrange(2, p)
            while not is_nonsingular(p, -3, b):
                b = rng.randrange(2, p)
            X = X_of(p)
            T0 = box_sum(p, -3, b, X)
            r = dict(p=p, b=b, X=X, T0=T0, sx=T0/X**0.5, chi_m3=chi_val(-3, p))
            r.update(sym_m3(p, b))
            r["nroots"] = cubic_roots(p, b) if r["chi_disc"] >= 0 else 1
            rows.append(r)
    # conditional means
    def cond(key, vals, plevel=False):
        print(f"\n  --- condition: {key} ---", flush=True)
        if plevel:
            byp = {}
            for r in rows: byp.setdefault(r["p"], []).append(r)
            groups = {}
            for p, rs in byp.items():
                groups.setdefault(rs[0][key], []).append(mean([r["sx"] for r in rs]))
            for val in sorted(groups):
                v = groups[val]
                if len(v) < 2: continue
                m = mean(v); s = sd(v); z = m/(s/len(v)**0.5) if s > 0 else 0.0
                print(f"   {key}={val:+d}: N_primes={len(v):2d}  mean(Ttw/sqrtX)={m:+.3f}  sd={s:.3f}  z={z:+.2f}", flush=True)
        else:
            groups = {}
            for r in rows: groups.setdefault(r[key], []).append(r["sx"])
            for val in sorted(groups):
                v = groups[val]
                if len(v) < 3: continue
                m = mean(v); s = sd(v); z = m/(s/len(v)**0.5) if s > 0 else 0.0
                print(f"   {key}={val:+d}: N={len(v):3d}  mean(Ttw/sqrtX)={m:+.3f}  sd={s:.3f}  z={z:+.2f}", flush=True)
    for key in ("chi_m3", "chi_3", "chi_m1"):
        cond(key, None, plevel=True)
    for key in ("chi_disc", "chi_b2m4", "chi_4mb2", "chi_b", "chi_bm2", "chi_bp2"):
        cond(key, None)
    # Galois: number of F_p roots of the cubic
    print("\n  --- Galois (number of F_p roots of x^3-3x+b) ---", flush=True)
    groups = {}
    for r in rows: groups.setdefault(r["nroots"], []).append(r["sx"])
    for val in sorted(groups):
        v = groups[val]
        m = mean(v); s = sd(v); z = m/(s/len(v)**0.5) if s > 0 else 0.0
        print(f"   nroots={val}: N={len(v):3d}  mean(Ttw/sqrtX)={m:+.3f}  sd={s:.3f}  z={z:+.2f}", flush=True)
    # joint: (chi_disc, chi_b)
    print("\n  --- joint (chi_disc, chi_b): mean(Ttw/sqrtX) ---", flush=True)
    for cd in (1, -1):
        line = f"   chi_disc={cd:+d}: "
        for cb in (1, -1):
            v = [r["sx"] for r in rows if r["chi_disc"] == cd and r["chi_b"] == cb]
            line += f"[chi_b={cb:+d}: N={len(v):3d} mean={mean(v):+.3f}]" if v else f"[chi_b={cb:+d}: N=0]"
            line += "  "
        print(line, flush=True)
    # point-biserial correlations
    print("\n  --- correlation corr(Ttw(0)/sqrtX, symbol) ---", flush=True)
    for key in ("chi_m3", "chi_3", "chi_m1", "chi_disc", "chi_b2m4", "chi_b", "chi_bm2", "chi_bp2", "chi_4mb2"):
        pairs = [(r[key], r["sx"]) for r in rows if r[key] != 0]
        xs = [t[0] for t in pairs]; ys = [t[1] for t in pairs]
        print(f"   corr({key:10s}, Ttw/sqrtX) = {corr(xs, ys):+.3f}  (N={len(pairs)})", flush=True)
    # mean-variance lemma: average count of degenerate pairs D (x!=y, x^3-3x == y^3-3y mod p)
    print("\n  --- D = #{(x,y) in box, x!=y, x^3-3x == y^3-3y mod p} (mean-variance lemma check) ---", flush=True)
    Ds = []
    for r in rows[::24]:
        p, X, b = r["p"], r["X"], r["b"]
        D = 0
        for x in range(X):
            for y in range(x+1, X):
                if (x*x*x-3*x - (y*y*y-3*y)) % p == 0: D += 1
        Ds.append((p, 2*D))
    print("   sample (every 24th row): " + ", ".join(f"p={p}: D={d}" for p, d in Ds[:6]), flush=True)
    print(f"   mean D = {mean([d for _, d in Ds]):.2f}  (X ~ {X_of(rows[0]['p'])}..{X_of(max(rows, key=lambda r: r['p'])['p'])};"
          f"  Var(Ttw0) = X + D - X^2/p)", flush=True)
    return rows, Ds

# ---------------------------------------------------------------- PART D (2x2 stratification)
def partD(a0rows, frrows):
    print("\n" + "="*100)
    print("PART D -- 2x2 STRATIFICATION (type x chi_p(-3)) on A0 and fresh unpaired samples (Ttw(0)/X)")
    print("="*100, flush=True)
    for src, rows in (("A0 (original 44)", a0rows), ("fresh (180)", frrows)):
        print(f"  [{src}]", flush=True)
        for typ in ("a=-3", "rand"):
            for c3 in (1, -1):
                v = [r["fx"] for r in rows if r["typ"] == typ and r["chi_m3"] == c3]
                if v:
                    m = mean(v); s = sd(v) if len(v) > 1 else 0.0
                    print(f"   {typ:5s} chi(-3)={c3:+d}: N={len(v):2d}  mean(Ttw/X)={m:+.4f}  sd={s:.4f}"
                          f"   [mean f/X = {1+m:.4f}]", flush=True)

# ---------------------------------------------------------------- main
def main():
    tee = _Tee("wyniki_deficit.txt")
    sys.stdout = tee
    try:
        print("deficit_test.py -- controlled test of T_0(a, b) for a = -3 vs generic a", flush=True)
        a0 = partA0()
        fr = partA_fresh()
        paired = partA_paired()
        pb = partB()
        crows, Ds = partC()
        partD(a0, fr)
        print("\n" + "="*100)
        print("SUMMARY VERDICT")
        print("="*100, flush=True)
        def cell(rows, typ, key):
            v = [r[key] for r in rows if r["typ"] == typ]
            return mean(v), sd(v), len(v)
        for key in ("fx", "sx", "e2x2"):
            for src, rows in (("A0  ", a0), ("fresh", fr)):
                m3, s3, n3 = cell(rows, "a=-3", key)
                mr, sr, nr = cell(rows, "rand", key)
                z = welch([r[key] for r in rows if r["typ"] == "a=-3"],
                          [r[key] for r in rows if r["typ"] == "rand"])
                print(f"  {key:5s} [{src}] a=-3: {m3:+.4f} (se {s3/n3**0.5:.4f}, N={n3})   "
                      f"rand: {mr:+.4f} (se {sr/nr**0.5:.4f}, N={nr})   gap={m3-mr:+.4f}  z={z:+.2f}", flush=True)
        pv_sx = [r["d_sx"] for r in paired]
        pv_fx = [r["d_fx"] for r in paired]
        m = mean(pv_sx); s = sd(pv_sx)
        print(f"  paired d/sqrtX (N={len(pv_sx)}): {m:+.4f} (se {s/len(pv_sx)**0.5:.4f})  z={m/(s/len(pv_sx)**0.5):+.2f}", flush=True)
        mf = mean(pv_fx); sf = sd(pv_fx)
        print(f"  paired d/X     (N={len(pv_fx)}): {mf:+.4f} (se {sf/len(pv_fx)**0.5:.4f})  z={mf/(sf/len(pv_fx)**0.5):+.2f}", flush=True)

        by_draw = {}
        by_p = {}
        for r in paired:
            by_draw.setdefault(r["draw_idx"], []).append(r)
            by_p.setdefault(r["p"], []).append(r)
        dr_sx = [mean([r["d_sx"] for r in rs]) for rs in by_draw.values()]
        dr_fx = [mean([r["d_fx"] for r in rs]) for rs in by_draw.values()]
        pr_sx = [mean([r["d_sx"] for r in rs]) for rs in by_p.values()]
        pr_fx = [mean([r["d_fx"] for r in rs]) for rs in by_p.values()]
        print(f"  clustered (160 draws)   d/sqrtX: {mean(dr_sx):+.4f} (se {sd(dr_sx)/len(dr_sx)**0.5:.4f})  z={mean(dr_sx)/(sd(dr_sx)/len(dr_sx)**0.5):+.2f}", flush=True)
        print(f"  clustered (160 draws)   d/X    : {mean(dr_fx):+.4f} (se {sd(dr_fx)/len(dr_fx)**0.5:.4f})  z={mean(dr_fx)/(sd(dr_fx)/len(dr_fx)**0.5):+.2f}", flush=True)
        print(f"  clustered ({len(pr_sx)} primes) d/sqrtX: {mean(pr_sx):+.4f} (se {sd(pr_sx)/len(pr_sx)**0.5:.4f})  z={mean(pr_sx)/(sd(pr_sx)/len(pr_sx)**0.5):+.2f}", flush=True)
        print(f"  clustered ({len(pr_fx)} primes) d/X    : {mean(pr_fx):+.4f} (se {sd(pr_fx)/len(pr_fx)**0.5:.4f})  z={mean(pr_fx)/(sd(pr_fx)/len(pr_fx)**0.5):+.2f}", flush=True)

        with open("data_deficit.json", "w", encoding="utf-8") as jf:
            json.dump({
                "seeds": {"SEED_FR": SEED_FR, "SEED_PR": SEED_PR, "SEED_B": SEED_B, "SEED_C": SEED_C},
                "a0": a0,
                "fresh": fr,
                "paired": paired,
                "partB": pb,
                "partC": crows,
                "partC_D": [{"p": int(p), "D": int(d)} for p, d in Ds],
            }, jf, indent=2)
        print(f"\nSaved full-precision dataset to data_deficit.json.", flush=True)
    finally:
        sys.stdout = tee.o
        tee.close()

if __name__ == "__main__":
    main()
