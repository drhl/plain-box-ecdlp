#!/usr/bin/env python3
"""
verify_all.py -- Standalone verification of NIST P-256 arithmetic parameters,
Velu 3-isogeny algebraic checks, 6-curve matched-range 3-isogeny hybrid control,
and inversion-symmetric chi^2_1 spectral baseline.

NOTE ON PRIMALITY: The `is_prime` helper in this script is a fast 25-base
probabilistic Miller-Rabin sanity check. Deterministic primality certificates
(Pocklington-Lehmer N-1 and Lucas U-sequence N+1) for P, N, and all prime factors
of |Delta_pi|, P+-1, N+-1, and N' are computed and verified in `factor_cm_disc.py`.

Verifies in a single pass:
  1. NIST P-256 parameters, quadratic twist N' = P + 1 + T (256-bit), complete
     factorizations of N+-1, P+-1, |Delta_pi|, and exact embedding degree ord_N(P).
  2. Velu 3-isogeny E -> E'_3, homomorphism check on G, order check #E'(F_P) = N
     (using certified primality of N from factor_cm_disc.py + Hasse bound),
     and v_3(Delta_pi) = 1 (height-0, 2-vertex volcano E <-> E'_3).
  3. Auxiliary Eisenstein norm check: N = x^2 + xy + y^2.
  4. Matched and nearly-matched coordinate-range 3-isogeny hybrid control across
     6 curves (p up to 2^20), with per-curve breakdowns.
  5. Finite-sample chi^2_1 baseline R_sym(f, n) = 3(1 - 1/f - 2f/n) and extreme-value medians.
"""
import json
import math
import sys
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")


# ------------------------------------------------------------------ helpers
def is_prime(n):
    """Fast 25-base probabilistic Miller-Rabin sanity check (not a proof; see factor_cm_disc.py for deterministic certificates)."""
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97)
    for p in small:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in small:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def thresh_m(q, m):
    t = int(q ** (1.0 / m)) + 2
    while t ** m >= q:
        t -= 1
    while (t + 1) ** m < q:
        t += 1
    return t


# ------------------------------------------------------------------ 1. P-256 & QUADRATIC TWIST
print("=" * 92)
print("1. NIST P-256 (SECP256R1) PARAMETERS AND QUADRATIC TWIST N' = P + 1 + T")
print("=" * 92)
P = 2**256 - 2**224 + 2**192 + 2**96 - 1
N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
A = -3
B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
GX = 0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296
GY = 0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5

T = P + 1 - N
disc = T * T - 4 * P
Nt_true = P + 1 + T
assert Nt_true == 2 * (P + 1) - N
assert abs(Nt_true - (P + 1)) <= 2 * math.isqrt(P)

q241 = Nt_true // (3 * 5 * 13 * 179)
assert q241 * (3 * 5 * 13 * 179) == Nt_true
assert is_prime(q241)

print(f"P MR25: {is_prime(P)}   N MR25: {is_prime(N)}   G on E: {(GY*GY - (GX**3 + A*GX + B)) % P == 0}")
print(f"T = {T} ({T.bit_length()} bits, T mod 3 = {T % 3}, P mod 3 = {P % 3}, N mod 3 = {N % 3})")
print(f"disc = {disc} ({abs(disc).bit_length()} bits, disc mod 4 = {disc % 4})")
rest2 = abs(disc) // (3 * 5 * 456597257999)
p4_disc = 1428624589419343516204097
p5_disc = 46523541035814968339936406074986559003387
assert p4_disc * p5_disc == rest2
assert 3 * 5 * 456597257999 * p4_disc * p5_disc == abs(disc)
assert is_prime(456597257999) and is_prime(p4_disc) and is_prime(p5_disc)
assert len({3, 5, 456597257999, p4_disc, p5_disc}) == 5
print(f"|disc| = 3 * 5 * 456597257999 * {p4_disc} * {p5_disc}  (5 distinct primes => squarefree, f_cm = 1, End(E) = Z[pi] = O_K)")

# Complete factorization of P - 1
pm1_facs = [2, 3, 5, 5, 17, 257, 641, 1531, 65537, 490463, 6700417, 835945042244614951780389953367877943453916927241]
assert math.prod(pm1_facs) == P - 1 and all(is_prime(q) for q in set(pm1_facs))
print("P - 1 exact prime product (including F_5 = 641 * 6700417 and q160): OK")
print(f"N' = P + 1 + T = {Nt_true} ({Nt_true.bit_length()} bits)")
print(f"N' hex = {hex(Nt_true)}")
print(f"N' = 3 * 5 * 13 * 179 * {q241}")
print(f"  q241 bits = {q241.bit_length()}, MR25 = {is_prime(q241)}, rho(twist) ~ 2^{math.log2(math.sqrt(math.pi*q241/2)):.2f}")

# Check complete factorizations of N-1, N+1, P+1 and exact ord_N(P)
nm1_facs = [2, 2, 2, 2, 3, 71, 131, 373, 3407, 17449, 38189, 187019741, 622491383, 1002328039319, 2624747550333869278416773953]
assert math.prod(nm1_facs) == N - 1 and all(is_prime(f) for f in nm1_facs)
np1_facs = [2, 5, 1879, 176337611, 34946779280882916835155272231706129710560967816144871596921775673]
assert math.prod(np1_facs) == N + 1 and all(is_prime(f) for f in np1_facs)
pp1_facs = [2]*96 + [7, 274177, 67280421310721, 11318308927973941931404914103]
assert math.prod(pp1_facs) == P + 1 and all(is_prime(f) for f in set(pp1_facs))
k_emb = (N - 1) // 3
assert pow(P, k_emb, N) == 1 and all(pow(P, k_emb // q, N) != 1 for q in set(nm1_facs) if k_emb % q == 0)
print("N - 1, N + 1, P + 1 exact prime products: OK (deterministic proofs in factor_cm_disc.py)")
print(f"Exact embedding degree k = ord_N(P) = (N - 1)/3 ({k_emb.bit_length()} bits): OK")

# ------------------------------------------------------------------ 2. 3-ISOGENY & AUXILIARY EISENSTEIN NORM
print("\n" + "=" * 92)
print("2. VELU 3-ISOGENY (HOMOMORPHISM + #E' = N) AND AUXILIARY EISENSTEIN NORM CHECK")
print("=" * 92)
x0 = 108494815539227526261591756460669585469668810667962802221946703900438636945563
fx0 = (x0**3 + A * x0 + B) % P
assert (3 * x0**4 + 6 * A * x0**2 + 12 * B * x0 - A**2) % P == 0
assert pow(fx0, (P - 1) // 2, P) == P - 1
vQ = (6 * x0**2 - 6) % P
uQ = (4 * fx0) % P
ap = (A - 5 * vQ) % P
bp = (B - 7 * (uQ + x0 * vQ)) % P


def ec_add(P1, P2, a_c):
    if P1 is None:
        return P2
    if P2 is None:
        return P1
    x1, y1 = P1
    x2, y2 = P2
    if x1 == x2:
        if (y1 + y2) % P == 0:
            return None
        lam = (3 * x1 * x1 + a_c) * pow(2 * y1, -1, P) % P
    else:
        lam = (y2 - y1) * pow((x2 - x1) % P, -1, P) % P
    x3 = (lam * lam - x1 - x2) % P
    y3 = (lam * (x1 - x3) - y1) % P
    return (x3, y3)


def ec_mul(Pt, k, a_c):
    R = None
    while k:
        if k & 1:
            R = ec_add(R, Pt, a_c)
        Pt = ec_add(Pt, Pt, a_c)
        k >>= 1
    return R


def phi(Pt):
    x, y = Pt
    d = (x - x0) % P
    di = pow(d, -1, P)
    di2 = di * di % P
    di3 = di2 * di % P
    return ((x + vQ * di + uQ * di2) % P, (y - (8 * y * fx0 * di3 + vQ * y * di2)) % P)


G = (GX, GY)
pG = phi(G)
assert pG is not None
assert (pG[1]**2 - (pG[0]**3 + ap * pG[0] + bp)) % P == 0
assert phi(ec_add(G, G, A)) == ec_add(pG, pG, ap)
assert ec_mul(pG, N, ap) is None
assert 2 * N > P + 1 + 2 * math.isqrt(P)  # N certified prime in factor_cm_disc.py => N | #E'(F_P) => #E'(F_P) == N by Hasse
print("3-isogeny phi: E -> E'_3 verified: pG != O, phi(2G)=2phi(G), N*pG=O (N certified prime in factor_cm_disc.py), 2N > P+1+2*sqrt(P) => #E'(F_P)=N")
print("3-isogeny volcano: v_3(disc) = 1 => height 0, 2-vertex crater (E <-> E'_3)")

ex = 153433896969800772971799568845780507695
ey = 236549102430055397597399613502140162177
ez = ex + ey
assert ex**2 + ex * ey + ey**2 == N
print(f"Auxiliary Eisenstein norm check: N = x^2 + xy + y^2 verified (x={ex}, y={ey}, x+y={ez})")

# ------------------------------------------------------------------ 3. MATCHED-RANGE HYBRID CONTROL
print("\n" + "=" * 92)
print("3. MATCHED / NEARLY-MATCHED COORDINATE-RANGE 3-ISOGENY HYBRID CONTROL (6 curves, 18-20 bits)")
print("=" * 92)
curves = [
    (929011, 712934, 464999, 446405, 445825, 341933),
    (136691, 13504,  45737,  69707,  118462, 82443),
    (182009, 137088, 60763,  93070,  25471,  113640),
    (748541, 442020, 249517, 183034, 710577, 306026),
    (840241, 346899, 841297, 517570, 427724, 97687),
    (974971, 836449, 976513, 4870,   930599, 941528),
]
totals = {
    m: dict(xT=0, igT=0, hyT=0, x2T=0, hyHalf=0, aff=0, rng_xT=0, rng_hyHalf=0, per_curve=[])
    for m in (2, 3, 4)
}
for p, b, q, x0_c, vQ_c, uQ_c in curves:
    xs = np.arange(p, dtype=np.int64)
    sq = np.zeros(p, dtype=np.int8)
    ys = np.arange(p, dtype=np.int64)
    sq[(ys * ys) % p] = 2
    sq[0] = 1
    fx = (xs * xs * xs - 3 * xs + b) % p
    mult = sq[fx]
    valid_x = xs[mult > 0]
    valid_m = mult[mult > 0]
    d = (valid_x - x0_c) % p
    ax = np.array([(int(x) + vQ_c * pow(int(di), -1, p) + uQ_c * pow(int(di), -2, p)) % p
                   for x, di in zip(valid_x, d)], dtype=np.int64)
    aff = int(valid_m.sum())
    for m in (2, 3, 4):
        Tm = thresh_m(q, m)
        T2 = 2 * Tm + 1        # exact 2*(Tm+1) coordinate range [0..T2]
        Th = (Tm - 1) // 2     # nearly matched: 2*(Th+1) = Tm (even Tm) or Tm+1 (odd Tm)
        c_xT = int(valid_m[valid_x <= Tm].sum())
        c_igT = int(valid_m[ax <= Tm].sum())
        c_hyT = int(valid_m[(valid_x <= Tm) | (ax <= Tm)].sum())
        c_x2T = int(valid_m[valid_x <= T2].sum())
        c_hyH = int(valid_m[(valid_x <= Th) | (ax <= Th)].sum())
        totals[m]["xT"] += c_xT
        totals[m]["igT"] += c_igT
        totals[m]["hyT"] += c_hyT
        totals[m]["x2T"] += c_x2T
        totals[m]["hyHalf"] += c_hyH
        totals[m]["aff"] += aff
        totals[m]["rng_xT"] += (Tm + 1)
        totals[m]["rng_hyHalf"] += 2 * (Th + 1)
        totals[m]["per_curve"].append((p, Tm, c_xT, c_igT, c_hyT, c_x2T, c_hyH))

hybrid_export = {"n_curves": len(curves), "p_min": min(c[0] for c in curves), "p_max": max(c[0] for c in curves), "by_m": {}}
for m in (2, 3, 4):
    d = totals[m]
    # Heuristic binomial-pair scaling comparing |isog(T)| vs |x(T)| (each x gives a +-y pair)
    nx_pairs = d["xT"] / 2.0
    nig_pairs = d["igT"] / 2.0
    z_pair = (nig_pairs - nx_pairs) / math.sqrt(nx_pairs + nig_pairs)
    ratio_hy_xT = d["hyT"] / d["xT"]
    ratio_hy_x2T = d["hyT"] / d["x2T"]
    ratio_hyH_xT = d["hyHalf"] / d["xT"]
    print(f"\nm = {m}: pooled |x(T)|={d['xT']:5d}  |isog(T)|={d['igT']:5d} (heuristic z_pairs={z_pair:+.2f})  "
          f"|hy(T)|={d['hyT']:5d}  |x(2T+1)|={d['x2T']:5d}  |hy(T_h)|={d['hyHalf']:5d}")
    print(f"  Per-curve breakdown (p, T, |x(T)|, |isog(T)|, |hy(T)|, |x(2T+1)|, |hy(T_h)|, hy(T)/x(2T+1), hy(T_h)/x(T)):")
    per_curve_json = []
    for p_c, Tm_c, cx, cig, chy, cx2, chyh in d["per_curve"]:
        print(f"    p={p_c:6d} T={Tm_c:3d}: xT={cx:4d} isogT={cig:4d} hyT={chy:4d} x2T={cx2:4d} hyH={chyh:4d} "
              f" | r2B={chy/cx2:.4f} rB={chyh/cx:.4f}")
        per_curve_json.append({
            "p": p_c, "T": Tm_c, "xT": cx, "isogT": cig, "hyT": chy, "x2T": cx2, "hyHalf": chyh,
            "ratio_hyT_x2T": chy / cx2, "ratio_hyHalf_xT": chyh / cx,
        })
    print(f"  hy(T)/x(T)          = {ratio_hy_xT:.4f}   (apparent ~2x from doubling coordinate range)")
    print(f"  hy(T)/x(2T+1)       = {ratio_hy_x2T:.4f}   (matched coordinate-range budget 2(T+1) = {2*d['rng_xT']})")
    print(f"  hy((T-1)//2)/x(T)   = {ratio_hyH_xT:.4f}   (nearly matched range sums: {d['rng_hyHalf']} vs {d['rng_xT']})")
    hybrid_export["by_m"][str(m)] = {
        "xT": d["xT"],
        "isogT": d["igT"],
        "z_pairs": z_pair,
        "hyT": d["hyT"],
        "x2T": d["x2T"],
        "hyHalf": d["hyHalf"],
        "ratio_hyT_xT": ratio_hy_xT,
        "ratio_hyT_x2T": ratio_hy_x2T,
        "ratio_hyHalf_xT": ratio_hyH_xT,
        "rng_xT": d["rng_xT"],
        "rng_hyHalf": d["rng_hyHalf"],
        "per_curve": per_curve_json,
    }

out_hybrid_path = Path(__file__).resolve().parent / "data_hybrid.json"
out_hybrid_path.write_text(json.dumps(hybrid_export, indent=2), encoding="utf-8")
print(f"\nExported deterministic 6-curve hybrid summary to {out_hybrid_path.name}.")

# ------------------------------------------------------------------ 4. CHI^2_1 REAL GAUSSIAN FIT
print("\n" + "=" * 92)
print("4. INVERSION-SYMMETRIC BASELINE (A = -A, REAL GAUSSIAN / chi^2_1) VS REFERENCE SAMPLES")
print("=" * 92)
print(f"chi^2_1 heuristic: R -> 3.000,  q99 = {2.5758293035489004**2:.4f},  t2 = erfc(1)/e^-2 = {math.erfc(1.0)/math.exp(-2.0):.4f}")
print("Finite-sample approximation R_sym(f, n) = 3 * (1 - 1/f - 2f/n) using exact curve orders n from data_e2gap.json:")
e2gap_rows = json.loads((Path(__file__).resolve().parent / "data_e2gap.json").read_text(encoding="utf-8"))["rows"]
e2gap_by_p = {r["p"]: r for r in e2gap_rows}
for p_ref in (587, 3109, 14923, 52249, 143489):
    row = e2gap_by_p[p_ref]
    f_ex, n_ex, r_obs = row["f"], row["n"], row["R"]
    r_pred = 3.0 * (1.0 - 1.0 / f_ex - 2.0 * f_ex / n_ex)
    lbl = f"{p_ref.bit_length()}b (p={p_ref}, n={n_ex})"
    print(f"  {lbl:28s}: R_pred = {r_pred:.3f}   R_obs = {r_obs:.3f}")

print("Exact median of max_{1<=k<=N} |Z_k| at powers of two p = 2^b (N = (p-1)//2) & Salem-Zygmund sqrt(0.5 ln p):")
for bits in (10, 12, 14, 16, 18):
    n = 2**bits
    N_ind = (n - 1) // 2
    lo, hi = 1.0, 10.0
    target = -math.expm1(-math.log(2.0) / N_ind)
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if math.erfc(mid / math.sqrt(2.0)) > target:
            lo = mid
        else:
            hi = mid
    ref = math.sqrt(2.0 * math.log(n))
    sz = math.sqrt(0.5 * math.log(n))
    print(f"  2^{bits:2d}: med max|Z| = {lo:.4f} ({lo/ref:.6f} * sqrt(2 ln p)={ref:.3f})   |  Ttw ref sqrt(0.5 ln p) = {sz:.3f}")

print("\nALL VERIFICATION ASSERTIONS PASSED.")
