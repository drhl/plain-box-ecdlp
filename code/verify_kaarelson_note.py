#!/usr/bin/env python3
"""
verify_kaarelson_note.py
Independent verification of every theoretical constant, exact finite-sample
combinatorial formula, direct 68-curve group-addition coverage audit, and
full-precision empirical statistic reported in `main.tex`.

Reads full-precision JSON datasets directly (never re-averaging rounded text logs
and never estimating group order `n`):
  - data_spectrum.json (44 nonsingular curves, 12- to 18-bit primes, p in [2203, 255413])
  - data_e2gap.json    (24 nonsingular curves, 10- to 18-bit primes, p in [587, 143489])
  - data_deficit.json  (A0 22+22 + fresh nonsingular 90+90 + paired 960 + Part B/C)

Deterministically regenerates `table_summary.json` and `data_coverage.json`
(byte-identical across repeated runs under Python 3.13.14) for structured table verification.
"""
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from statistics import NormalDist

sys.stdout.reconfigure(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Exact chi^2_1 / real-Gaussian theoretical constants & extreme-value stats
# ---------------------------------------------------------------------------

def exact_chi2_constants():
    nd = NormalDist(0.0, 1.0)
    z995 = nd.inv_cdf(0.995)
    q99 = z995 ** 2
    p_ge_2 = math.erfc(1.0)
    t2 = p_ge_2 / math.exp(-2.0)
    ctail2 = p_ge_2 * 8.0
    best_lam, best_val = 1.0, 0.0
    for i in range(1000, 15000):
        lam = i / 1000.0
        val = math.erfc(math.sqrt(lam / 2.0)) * (lam ** 3)
        if val > best_val:
            best_val, best_lam = val, lam
    return {
        "z995": z995,
        "q99": q99,
        "erfc1": p_ge_2,
        "t2": t2,
        "ctail2": ctail2,
        "sup_ctail_val": best_val,
        "sup_ctail_lam": best_lam,
        "complex_q99": math.log(100.0),
        "coverage_poisson": 1.0 - math.exp(-0.5),
    }


def max_abs_gaussian_stats(N: int):
    """Exact median (via stable -expm1) and numerical mean of M_N = max_{1 <= k <= N} |Z_k|."""
    # Solve erfc(m / sqrt(2)) = 1 - 2^(-1/N) = -expm1(-ln(2)/N) by bisection to full float64 precision
    target = -math.expm1(-math.log(2.0) / N)
    lo, hi = 0.0, 12.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if math.erfc(mid / math.sqrt(2.0)) > target:
            lo = mid
        else:
            hi = mid
    med = 0.5 * (lo + hi)
    # Numerical mean = int_0^infty (1 - (erf(t/sqrt(2)))^N) dt via Simpson's rule
    a, b, steps = 0.0, 12.0, 2400
    h = (b - a) / steps
    s = 0.0
    for i in range(steps + 1):
        t = a + i * h
        cdf = math.erf(t / math.sqrt(2.0))
        if cdf <= 0.0:
            val = 1.0
        elif cdf >= 1.0:
            val = 0.0
        else:
            val = 1.0 - math.exp(N * math.log(cdf))
        w = 1.0 if (i == 0 or i == steps) else (4.0 if i % 2 == 1 else 2.0)
        s += w * val
    mean_val = s * h / 3.0
    return med, mean_val


def exact_R_random_symmetric(n: int, f: int) -> float:
    """
    Exact closed-form E_sym[R] = (3f(n-f)^2 - 3n(n-f) + n) / (f(n-1)(n-3))
    for a uniformly random inversion-symmetric subset A = -A of even size f in Z/nZ
    (n prime >= 5).
    """
    if n < 5 or f < 2:
        return float("nan")
    num = 3 * f * (n - f) ** 2 - 3 * n * (n - f) + n
    den = f * (n - 1) * (n - 3)
    return num / den


def verify_R_formula_exact_fraction():
    """Verify the closed-form rational identity against the Newton power-sum expansion."""
    for n, f in [(101, 10), (257, 16), (509, 22)]:
        N = Fraction(n - 1, 2)
        k = Fraction(f, 2)
        p1 = k / N
        p2 = k * (k - 1) / (N * (N - 1))
        p3 = k * (k - 1) * (k - 2) / (N * (N - 1) * (N - 2))
        p4 = k * (k - 1) * (k - 2) * (k - 3) / (N * (N - 1) * (N - 2) * (N - 3))
        S1, S2, S3, S4 = Fraction(-1), Fraction(n - 2), Fraction(-4), Fraction(3 * n - 8)
        sum_4 = S4
        sum_31 = S3 * S1 - S4
        sum_22 = S2 * S2 - S4
        sum_211 = S2 * S1 * S1 - sum_22 - 2 * sum_31 - sum_4
        sum_1111 = S1**4 - 6 * sum_211 - 4 * sum_31 - 3 * sum_22 - sum_4
        E_S4 = p1 * sum_4 + 4 * p2 * sum_31 + 3 * p2 * sum_22 + 6 * p3 * sum_211 + p4 * sum_1111
        lhs = E_S4 / (f * f)
        rhs = Fraction(3 * f * (n - f) ** 2 - 3 * n * (n - f) + n, f * (n - 1) * (n - 3))
        assert lhs == rhs, f"R closed-form mismatch at n={n}, f={f}: {lhs} != {rhs}"
        # Also verify Remark 4.2 exact marginals
        E1 = p1 * S1
        E2 = p1 * S2 + p2 * (S1 * S1 - S2)
        V = E2 - E1 * E1
        assert E1 == Fraction(-f, n - 1)
        assert E2 == Fraction(f * (n - f), n - 1)
        assert V == Fraction(n * f * (n - 1 - f), (n - 1) ** 2)


def is_prime_simple(m: int) -> bool:
    if m < 2:
        return False
    if m % 2 == 0:
        return m == 2
    d = 3
    while d * d <= m:
        if m % d == 0:
            return False
        d += 2
    return True


def mean_sd_range(vals):
    n = len(vals)
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
    return m, sd, min(vals), max(vals)


def welch_z(v1, v2):
    m1, s1, _, _ = mean_sd_range(v1)
    m2, s2, _, _ = mean_sd_range(v2)
    se = math.sqrt(s1 * s1 / len(v1) + s2 * s2 / len(v2))
    return (m1 - m2) / se if se > 0 else 0.0, m1 - m2, se


def corr(v1, v2):
    m1, s1, _, _ = mean_sd_range(v1)
    m2, s2, _, _ = mean_sd_range(v2)
    if s1 == 0 or s2 == 0:
        return 0.0
    return sum((a - m1) * (b - m2) for a, b in zip(v1, v2)) / ((len(v1) - 1) * s1 * s2)


# ---------------------------------------------------------------------------
# 2. Direct verification of Diem / Semaev non-rational-lift example (§6)
# ---------------------------------------------------------------------------

def verify_diem_semaev_example():
    """
    Verify p = 31, E: y^2 = x^3 + x + 16, I = [1, 5]:
      - Nonsingular: 4*1^3 + 27*16^2 == 3 != 0 (mod 31).
      - x = 1 lifts to (1, +-7) in E(F_31).
      - x in {2, 3, 4, 5} yield non-squares {26, 15, 22, 22} mod 31.
      - Over F_{31^2} = F_31[i]/(i^2 + 1), (2, 6i) + (3, 4i) == (4, -3i) + (5, -3i) == (-9, 3i),
        so f_4(2, 3, 4, 5) == 0 (mod 31) with all x_k distinct, yet contributing 0 to E_2(F).
    """
    p, A, B = 31, 1, 16
    assert (4 * A**3 + 27 * B**2) % p == 3
    assert (1**3 + A * 1 + B) % p == (7 * 7) % p
    rhs = {x: (x**3 + A * x + B) % p for x in (2, 3, 4, 5)}
    assert rhs == {2: 26, 3: 15, 4: 22, 5: 22}
    for x, val in rhs.items():
        assert pow(val, (p - 1) // 2, p) == p - 1  # quadratic non-residue mod 31

    # Arithmetic in F_{31^2} = F_31[i] / (i^2 + 1), represented as (re, im)
    def f2_add(u, v):
        return ((u[0] + v[0]) % p, (u[1] + v[1]) % p)

    def f2_sub(u, v):
        return ((u[0] - v[0]) % p, (u[1] - v[1]) % p)

    def f2_mul(u, v):
        return ((u[0] * v[0] - u[1] * v[1]) % p, (u[0] * v[1] + u[1] * v[0]) % p)

    def f2_inv(u):
        norm = (u[0] * u[0] + u[1] * u[1]) % p
        inorm = pow(norm, -1, p)
        return (u[0] * inorm % p, (-u[1]) * inorm % p)

    def on_curve(P):
        x, y = P
        y2 = f2_mul(y, y)
        x3 = f2_mul(f2_mul(x, x), x)
        return y2 == f2_add(f2_add(x3, f2_mul((A, 0), x)), (B, 0))

    def ec_add_f2(P1, P2):
        x1, y1 = P1
        x2, y2 = P2
        assert x1 != x2
        lam = f2_mul(f2_sub(y2, y1), f2_inv(f2_sub(x2, x1)))
        x3 = f2_sub(f2_sub(f2_mul(lam, lam), x1), x2)
        y3 = f2_sub(f2_mul(lam, f2_sub(x1, x3)), y1)
        return (x3, y3)

    P2 = ((2, 0), (0, 6))
    P3 = ((3, 0), (0, 4))
    P4 = ((4, 0), (0, (-3) % p))
    P5 = ((5, 0), (0, (-3) % p))
    target = (((-9) % p, 0), (0, 3))
    for Pt in (P2, P3, P4, P5, target):
        assert on_curve(Pt)
    assert ec_add_f2(P2, P3) == target
    assert ec_add_f2(P4, P5) == target
    return True


# ---------------------------------------------------------------------------
# 3. Direct 68-curve group-addition coverage audit (for [0, X-1] and [1, X])
# ---------------------------------------------------------------------------

def _sqrt_mod_p(val: int, p: int):
    val %= p
    if val == 0:
        return 0
    if pow(val, (p - 1) // 2, p) != 1:
        return None
    if p % 4 == 3:
        r = pow(val, (p + 1) // 4, p)
        return r if (r * r) % p == val else None
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m = s
    c = pow(z, q, p)
    t = pow(val, q, p)
    r = pow(val, (q + 1) // 2, p)
    while t != 1:
        i, tt = 0, t
        while tt != 1:
            tt = (tt * tt) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m = i
        c = (b * b) % p
        t = (t * c) % p
        r = (r * b) % p
    return r


def _box_points(p: int, a: int, b: int, x_min: int, x_max: int):
    aa = a % p
    pts = []
    for x in range(x_min, x_max + 1):
        rhs = (x * x * x + aa * x + b) % p
        if rhs == 0:
            pts.append((x, 0))
        elif pow(rhs, (p - 1) // 2, p) == 1:
            y = _sqrt_mod_p(rhs, p)
            assert y is not None and (y * y) % p == rhs
            pts.append((x, y))
            pts.append((x, p - y))
    return pts


def _ec_add_affine(P1, P2, p: int, a_mod: int):
    x1, y1 = P1
    x2, y2 = P2
    if x1 == x2:
        if (y1 + y2) % p == 0:
            return None
        lam = ((3 * x1 * x1 + a_mod) * pow(2 * y1, -1, p)) % p
    else:
        lam = ((y2 - y1) * pow((x2 - x1) % p, -1, p)) % p
    x3 = (lam * lam - x1 - x2) % p
    y3 = (lam * (x1 - x3) - y1) % p
    return (x3, y3)


def verify_direct_coverage_68(comb):
    """
    Independently enumerate F(1) and compute exact group-addition coverage and E_2
    across all 68 curves for both I_0 = [0, X-1] and I = [1, X].
    """
    rows_out = []
    by_interval = {"[0,X-1]": [], "[1,X]": []}
    c_const = 1.0 - math.exp(-0.5)

    for r in comb:
        p, a, b, n, X = r["p"], r["a"], r["b"], r["n"], r["X"]
        a_mod = a % p
        for label, x_min, x_max in [("[0,X-1]", 0, X - 1), ("[1,X]", 1, X)]:
            F = _box_points(p, a, b, x_min, x_max)
            f = len(F)
            a0 = sum(1 for P in F if P[1] == 0)
            if label == "[0,X-1]":
                assert f == r["f"] and a0 == r["a0"], f"Point count mismatch at p={p}"

            tally_all = {}
            tally_gen_pairs = {}
            tally_doub = {}
            gen_targets = set()
            gen_ordered = 0
            # Exploit commutativity P_i + P_j == P_j + P_i to cut group additions in half
            for i in range(f):
                Pi = F[i]
                # Diagonal i == j (doubling; non-generic)
                S_diag = _ec_add_affine(Pi, Pi, p, a_mod)
                tally_all[S_diag] = tally_all.get(S_diag, 0) + 1
                if S_diag is not None:
                    tally_doub[S_diag] = tally_doub.get(S_diag, 0) + 1
                xi = Pi[0]
                for j in range(i + 1, f):
                    Pj = F[j]
                    S = _ec_add_affine(Pi, Pj, p, a_mod)
                    tally_all[S] = tally_all.get(S, 0) + 2
                    if xi != Pj[0]:
                        gen_targets.add(S)
                        tally_gen_pairs[S] = tally_gen_pairs.get(S, 0) + 1
                        gen_ordered += 2

            e2_exact = sum(v * v for v in tally_all.values())
            if label == "[0,X-1]":
                assert e2_exact == r["e2"], f"Exact E2 mismatch at p={p}: {e2_exact} != {r['e2']}"
            assert tally_all.get(None, 0) == f
            assert None not in gen_targets
            assert gen_ordered == f * f - 2 * f + a0
            assert gen_ordered % 2 == 0
            K_int = gen_ordered // 2
            assert sum(tally_gen_pairs.values()) == K_int
            assert sum(tally_doub.values()) == f - a0

            # Exact integer-multiplicity check: E_2 - f^2 >= 4 sum k_R^2 + (f - a0)
            sum_kR2 = sum(k * k for k in tally_gen_pairs.values())
            assert e2_exact - f * f >= 4 * sum_kR2 + (f - a0)
            # 1_{k > 0} >= (3k - k^2)/2 for every integer k >= 0
            assert 2 * len(gen_targets) >= 3 * K_int - sum_kR2

            all_cov = len(tally_all) / n
            gen_cov = len(gen_targets) / n
            cs_all = (f**4) / (n * e2_exact)
            cs_gen_std = cs_all / 4.0
            cs_gen_strong = (gen_ordered**2) / (n * (e2_exact - f * f))
            int_bound_no_corr = (12 * K_int - e2_exact + f * f) / (8.0 * n)
            int_bound = (12 * K_int - e2_exact + f * f + f - a0) / (8.0 * n)
            assert all_cov >= cs_all - 1e-12
            assert gen_cov >= cs_gen_strong - 1e-12
            assert cs_gen_strong < int_bound <= gen_cov + 1e-12

            K = gen_ordered / 2.0
            poisson_gen = ((n - 1) / n) * (1.0 - math.exp(-K / (n - 1)))
            err_poisson = abs(gen_cov - poisson_gen)
            err_const = abs(gen_cov - c_const)

            rec = {
                "interval": label,
                "p": p,
                "a": a,
                "b": b,
                "n": n,
                "X": X,
                "f": f,
                "a0": a0,
                "e2": e2_exact,
                "E2_X2": e2_exact / (X * X),
                "all_targets": len(tally_all),
                "generic_targets": len(gen_targets),
                "all_cov": all_cov,
                "generic_cov": gen_cov,
                "cs_all": cs_all,
                "cs_gen_std": cs_gen_std,
                "cs_gen_strong": cs_gen_strong,
                "int_bound_no_corr": int_bound_no_corr,
                "int_bound": int_bound,
                "poisson_generic": poisson_gen,
                "poisson_abs_err": err_poisson,
                "const_poisson_abs_err": err_const,
            }
            rows_out.append(rec)
            by_interval[label].append(rec)

    summary = {}
    for label, lst in by_interval.items():
        n_c = len(lst)
        summary[label] = {
            "count": n_c,
            "mean_E2_X2": sum(x["E2_X2"] for x in lst) / n_c,
            "mean_all_cov": sum(x["all_cov"] for x in lst) / n_c,
            "mean_generic_cov": sum(x["generic_cov"] for x in lst) / n_c,
            "min_generic_cov": min(x["generic_cov"] for x in lst),
            "max_generic_cov": max(x["generic_cov"] for x in lst),
            "mean_poisson_generic": sum(x["poisson_generic"] for x in lst) / n_c,
            "mae_poisson_generic": sum(x["poisson_abs_err"] for x in lst) / n_c,
            "mae_const_poisson": sum(x["const_poisson_abs_err"] for x in lst) / n_c,
            "mean_cs_all": sum(x["cs_all"] for x in lst) / n_c,
            "mean_cs_gen_strong": sum(x["cs_gen_strong"] for x in lst) / n_c,
            "mean_int_bound_no_corr": sum(x["int_bound_no_corr"] for x in lst) / n_c,
            "mean_int_bound": sum(x["int_bound"] for x in lst) / n_c,
            "mean_gap_int_bound": sum(x["generic_cov"] - x["int_bound"] for x in lst) / n_c,
            "max_gap_int_bound": max(x["generic_cov"] - x["int_bound"] for x in lst),
            "max_gap_int_bound_p": max(lst, key=lambda x: x["generic_cov"] - x["int_bound"])["p"],
            "count_generic_lt_three_eighths": sum(1 for x in lst if x["generic_cov"] < 0.375),
            "count_cs_all_lt_quarter": sum(1 for x in lst if x["cs_all"] < 0.25),
        }
    return rows_out, summary


# ---------------------------------------------------------------------------
# 4. Direct brute-force check of Lemma 5.1 (mean & variance over all b in F_p)
# ---------------------------------------------------------------------------

def verify_lemma1_exact():
    def chi(v, p):
        v %= p
        if v == 0:
            return 0
        return 1 if pow(v, (p - 1) // 2, p) == 1 else -1

    results = []
    for p in (101, 257, 509):
        X = math.isqrt(p)
        for a in (-3 % p, 7 % p):
            vals = []
            vals_ns = []
            for b in range(p):
                t0 = sum(chi(x * x * x + a * x + b, p) for x in range(X))
                vals.append(t0)
                if (4 * a * a * a + 27 * b * b) % p != 0:
                    vals_ns.append(t0)
            D = sum(
                1
                for x in range(X)
                for y in range(X)
                if x != y and (x * x * x + a * x - (y * y * y + a * y)) % p == 0
            )
            mean_all = Fraction(sum(vals), p)
            var_all = Fraction(sum(v * v for v in vals), p)
            var_pred = Fraction(X + D, 1) - Fraction(X * X, p)
            mean_ns = sum(vals_ns) / len(vals_ns)
            assert mean_all == 0, f"Mean nonzero: {mean_all}"
            assert var_all == var_pred, f"Var mismatch: {var_all} vs {var_pred}"
            assert abs(mean_ns) <= 2.0 * X / (p - 2) + 1e-12
            results.append((p, a if a != p - 3 else -3, X, D, float(var_all), mean_ns))
    return results


# ---------------------------------------------------------------------------
# 5. Verify Burgess exponents
# ---------------------------------------------------------------------------

def verify_exponents():
    out = {}
    for m in (2, 3, 4, 5):
        best_r, best_exp = 1, 1.0 / m
        for r in range(1, 25):
            e = (1.0 / m) * (1.0 - 1.0 / r) + (r + 1.0) / (4.0 * r * r)
            if e < best_exp:
                best_exp, best_r = e, r
        out[m] = {
            "trivial": 1.0 / m,
            "printed_kaarelson": 1.0 / (2 * m - 2),
            "corrected": 1.0 / (2 * m),
            "burgess_r": best_r,
            "burgess_exp": best_exp,
        }
    assert out[2]["burgess_r"] == 2 and abs(out[2]["burgess_exp"] - 7 / 16) < 1e-15
    assert out[3]["burgess_r"] == 6 and abs(out[3]["burgess_exp"] - 47 / 144) < 1e-15
    return out


# ---------------------------------------------------------------------------
# 6. Main verification report + deterministic JSON export
# ---------------------------------------------------------------------------

def main():
    print("=" * 98)
    print("FULL-PRECISION VERIFICATION REPORT FOR main.tex (68-CURVE SPECTRUM, COVERAGE & DEFICIT AUDITS)")
    print("=" * 98)

    verify_R_formula_exact_fraction()
    assert verify_diem_semaev_example()
    print("\n[0] EXACT ALGEBRAIC IDENTITIES: Prop 4.1(iii), Remark 4.2 marginals, Diem/Semaev p=31 example: OK")

    # 1. Theoretical chi^2_1 constants & exact power-of-two median ratios
    th = exact_chi2_constants()
    assert abs(th["q99"] - 6.6348966) < 1e-6
    assert abs(th["t2"] - 1.1622927) < 1e-6
    assert abs(th["ctail2"] - 1.2583937) < 1e-6
    assert abs(th["sup_ctail_val"] - 3.1759) < 1e-4
    assert abs(th["coverage_poisson"] - 0.3934693) < 1e-6

    pow2_ratios = {}
    for bits in (10, 12, 14, 16, 18):
        p2 = 2 ** bits
        med, mn = max_abs_gaussian_stats((p2 - 1) // 2)
        s2 = math.sqrt(2.0 * math.log(p2))
        pow2_ratios[f"2^{bits}"] = {"med": med, "mean": mn, "med_over_sqrt2lnp": med / s2}
    assert f"{pow2_ratios['2^10']['med_over_sqrt2lnp']:.3f}" == "0.861"
    assert f"{pow2_ratios['2^18']['med_over_sqrt2lnp']:.3f}" == "0.911"

    print("\n[1] EXACT REAL-GAUSSIAN (chi^2_1) BASELINE CONSTANTS & POWER-OF-TWO MEDIAN RATIOS")
    print(f"  q99 = {th['q99']:.6f}  t2 = {th['t2']:.6f}  C_tail(2) = {th['ctail2']:.6f}  "
          f"sup = {th['sup_ctail_val']:.6f} (lam={th['sup_ctail_lam']:.3f})  1-e^(-1/2) = {th['coverage_poisson']:.6f}")
    print("  m_med((2^b-1)//2) / sqrt(2 ln 2^b): " + ", ".join(
        f"{k}: {v['med_over_sqrt2lnp']:.6f}" for k, v in pow2_ratios.items()
    ))

    # 2. Exponents table
    print("\n[2] SECTION 10 EXPONENT TABLE (m = 2, 3, 4, 5)")
    exps = verify_exponents()
    for m, d in exps.items():
        bstr = f"{d['burgess_exp']:.5f} (r={d['burgess_r']})" if d["burgess_exp"] < d["trivial"] else "trivial (H<=p^1/4)"
        print(f"  m={m}: trivial={d['trivial']:.5f}  printed={d['printed_kaarelson']:.5f}  corrected={d['corrected']:.5f}  Burgess={bstr}")

    # 3. Load full-precision JSON datasets & enforce hard asserts on all 68 curves
    spec = json.load(open("data_spectrum.json", encoding="utf-8"))["rows"]
    e2g = json.load(open("data_e2gap.json", encoding="utf-8"))["rows"]
    comb = spec + e2g

    assert len(spec) == 44 and len(e2g) == 24 and len(comb) == 68
    assert sum(r["typ"] == "a=-3" for r in spec) == 22
    assert sum(r["typ"] == "a=-3" for r in e2g) == 12

    for r in comb:
        p, a, b, n, d1, d2, X, f, e2 = r["p"], r["a"], r["b"], r["n"], r["d1"], r["d2"], r["X"], r["f"], r["e2"]
        assert (4 * a**3 + 27 * b**2) % p != 0
        assert d1 * d2 == n and d2 % d1 == 0
        assert abs(n - (p + 1)) <= 2 * math.isqrt(p)
        assert X == math.isqrt(p)
        assert r["ok_inj"] and r["parseval_ok"] and r["e2_ok"] and r["cs_ok"] and r["struct_ok"] and r["ok"]
        assert e2 * n >= f**4 and e2 <= f**3
        assert r["parseval_rel_err"] <= 1e-6
        assert r["e2_abs_err"] <= max(2.0, 1e-8 * e2)
        assert r["max_imag_err"] <= 1e-10
        assert abs(r["E2_X2"] - (r["main_X2"] + r["fl_X2"])) <= 1e-12
        assert abs(r["M2flnp"] - (r["Mf"] ** 2) / math.log(p)) <= 1e-12
        R_exact_from_e2 = (e2 - (f**4) / n) * n / ((n - 1) * f * f)
        assert abs(r["R"] - R_exact_from_e2) <= 1e-9
        # Deterministic Parseval + Prop 4.1(ii) lower bound on M^2
        det_lb = (3 * f * f - 3 * f + r["a0"] - (f**4) / n) / (f * (1.0 - f / n))
        assert r["M2"] >= det_lb - 1e-9

    # Check exact R < 3.02 threshold count, A_2 = ((n-1)/n) R > 3 count, p = 773 tail peak, and p = 137443 |A_0| = 1
    r_ge_302 = sorted([(r["p"], r["R"]) for r in comb if r["R"] >= 3.02])
    count_lt_302 = len(comb) - len(r_ge_302)
    assert count_lt_302 == 66, f"Expected 66 curves with R < 3.02, got {count_lt_302}"
    assert [p for p, _ in r_ge_302] == [3449, 12497]

    a2_gt_3_rows = sorted(
        [(r["p"], (r["n"] * r["e2"] - r["f"] ** 4) / (r["n"] * r["f"] ** 2), r["R"])
         for r in comb
         if (r["n"] * r["e2"] - r["f"] ** 4) > 3 * r["n"] * r["f"] ** 2],
        key=lambda t: -t[1],
    )
    assert len(a2_gt_3_rows) == 6, f"Expected 6 curves with A_2 > 3, got {len(a2_gt_3_rows)}"
    assert a2_gt_3_rows[0][0] == 3449 and abs(a2_gt_3_rows[0][1] - 3.312127) < 1e-5

    r_773 = next(r for r in comb if r["p"] == 773)
    lam_773 = r_773["M2"] / r_773["f"]
    # n = 745 is odd, so non-real conjugate pairs ensure multiplicity >= 2 at max
    assert r_773["n"] == 745 and r_773["n"] % 2 == 1
    tail_peak_773_lb = (lam_773 ** 3) * 2.0 / r_773["n"]
    assert tail_peak_773_lb > 4.199 and tail_peak_773_lb > th["sup_ctail_val"]

    r_137443 = next(r for r in comb if r["p"] == 137443)
    assert r_137443["f"] == 345 and r_137443["a0"] == 1

    max_hasse = max(abs(r["n"] - (r["p"] + 1)) / (2.0 * math.sqrt(r["p"])) for r in comb)
    max_par_rel = max(r["parseval_rel_err"] for r in comb)
    max_e2_abs = max(r["e2_abs_err"] for r in comb)
    max_e2_rel = max(r["e2_rel_err"] for r in comb)
    max_imag = max(r["max_imag_err"] for r in comb)
    n_cyc = sum(r["d1"] == 1 for r in comb)
    n_noncyc = sum(r["d1"] > 1 for r in comb)
    n_prime_ord = sum(is_prime_simple(r["n"]) for r in comb)
    n_even_ord = sum(r["n"] % 2 == 0 for r in comb)
    assert (n_cyc, n_noncyc, n_prime_ord, n_even_ord) == (53, 15, 3, 48)

    print("\n[3] 68-CURVE SPECTRUM INTEGRITY, THRESHOLD & TAIL-PEAK AUDITS")
    print(f"  Combined: 68/68 OK (cyc={n_cyc}, non-cyc={n_noncyc}, prime={n_prime_ord}, even={n_even_ord})")
    print(f"  Max residuals: parseval_rel={max_par_rel:.3e}, e2_abs={max_e2_abs:.3e}, e2_rel={max_e2_rel:.3e}, max_imag={max_imag:.3e}")
    print(f"  Curves with R < 3.02: {count_lt_302}/68 (exceptions: "
          + ", ".join(f"p={p} (R={rv:.3f})" for p, rv in r_ge_302) + ")")
    print(f"  Curves with A_2 = ((n-1)/n) R > 3: {len(a2_gt_3_rows)}/68 "
          f"(max A_2={a2_gt_3_rows[0][1]:.4f} at p={a2_gt_3_rows[0][0]})")
    print(f"  Tail peak at p=773: lambda=M^2/f={lam_773:.5f}, lambda^3*N(lambda)/n >= {tail_peak_773_lb:.4f} > {th['sup_ctail_val']:.4f}")
    print(f"  2-torsion check at p=137443: f={r_137443['f']}, |A_0|={r_137443['a0']} (odd f confirmed)")

    # 3b. Direct 68-curve group-addition coverage audit (both [0, X-1] and [1, X])
    cov_rows, cov_summary = verify_direct_coverage_68(comb)
    c0 = cov_summary["[0,X-1]"]
    c1 = cov_summary["[1,X]"]
    assert c0["count_cs_all_lt_quarter"] == 38
    assert c0["count_generic_lt_three_eighths"] == 32
    assert c1["count_generic_lt_three_eighths"] == 35
    assert abs(c0["max_gap_int_bound"] - 0.087150) < 1e-4 and c0["max_gap_int_bound_p"] == 3109
    print("\n[3b] DIRECT 68-CURVE GROUP-ADDITION COVERAGE AUDIT (NO FFT)")
    print(f"  [0, X-1]: E2/X^2={c0['mean_E2_X2']:.5f} (68/68 exact match), all_cov={c0['mean_all_cov']*100:.2f}%, "
          f"generic_cov={c0['mean_generic_cov']*100:.2f}% [{c0['min_generic_cov']*100:.2f}%, {c0['max_generic_cov']*100:.2f}%] "
          f"(<3/8 on {c0['count_generic_lt_three_eighths']}/68), "
          f"Poisson={c0['mean_poisson_generic']*100:.2f}% (MAE={c0['mae_poisson_generic']*100:.2f} p.p. vs const MAE={c0['mae_const_poisson']*100:.2f} p.p.)")
    print(f"            f^4/(n E2) < 1/4 on {c0['count_cs_all_lt_quarter']}/68 curves; "
          f"mean strong CS = {c0['mean_cs_gen_strong']*100:.2f}%, "
          f"mean int-mult bound = {c0['mean_int_bound']*100:.2f}% (no-corr {c0['mean_int_bound_no_corr']*100:.2f}%, "
          f"mean gap={c0['mean_gap_int_bound']*100:.2f} p.p., max gap={c0['max_gap_int_bound']*100:.2f} p.p. at p={c0['max_gap_int_bound_p']})")
    print(f"  [1, X]  : E2/X^2={c1['mean_E2_X2']:.5f}, all_cov={c1['mean_all_cov']*100:.2f}%, "
          f"generic_cov={c1['mean_generic_cov']*100:.2f}% (<3/8 on {c1['count_generic_lt_three_eighths']}/68), "
          f"Poisson={c1['mean_poisson_generic']*100:.2f}% (MAE={c1['mae_poisson_generic']*100:.2f} p.p.), "
          f"mean CS = {c1['mean_cs_gen_strong']*100:.2f}%, mean int-mult = {c1['mean_int_bound']*100:.2f}% (no-corr {c1['mean_int_bound_no_corr']*100:.2f}%)")

    a3_vs_rand_68 = {}
    for typ in ("a=-3", "rand"):
        sub = [r for r in comb if r["typ"] == typ]
        a3_vs_rand_68[typ] = {
            "count": len(sub),
            "f_X": sum(r["f_X"] for r in sub) / len(sub),
            "E2_X2": sum(r["E2_X2"] for r in sub) / len(sub),
            "R": sum(r["R"] for r in sub) / len(sub),
            "q99": sum(r["q99"] for r in sub) / len(sub),
            "t2": sum(r["tail2"] for r in sub) / len(sub),
            "Mf_over_sqrt2lnp": sum(r["Mf"] / math.sqrt(2.0 * math.log(r["p"])) for r in sub) / len(sub),
        }

    # 4. Per-scale breakdown (Table 3)
    print("\n[4] COMBINED 68-CURVE SUMMARY BY BIT-LENGTH BIN (EXACT n, FULL FLOAT64 PRECISION)")
    table3_bins = {}
    for bits in sorted({r["bits"] for r in comb}):
        sub = [r for r in comb if r["bits"] == bits]
        N_c = len(sub)
        mR = sum(r["R"] for r in sub) / N_c
        mR_ex = sum(exact_R_random_symmetric(r["n"], r["f"]) for r in sub) / N_c
        mq99 = sum(r["q99"] for r in sub) / N_c
        mt2 = sum(r["tail2"] for r in sub) / N_c
        mMf = sum(r["Mf"] for r in sub) / N_c
        mM2 = sum(r["M2flnp"] for r in sub) / N_c
        mE2 = sum(r["E2_X2"] for r in sub) / N_c
        mTtw = sum(r["TtwX"] for r in sub) / N_c
        mLs = sum(r["loss_sup"] for r in sub) / N_c
        mCt = sum(r["Ctail2"] for r in sub) / N_c
        mRt = sum(r["R_ttw"] for r in sub) / N_c

        meds, means, ratios_emp, ratios_med = [], [], [], []
        for r in sub:
            N_ind = (r["n"] - r["n2"]) // 2
            med, mn = max_abs_gaussian_stats(N_ind)
            s2 = math.sqrt(2.0 * math.log(r["p"]))
            meds.append(med)
            means.append(mn)
            ratios_emp.append(r["Mf"] / s2)
            ratios_med.append(med / s2)

        entry = {
            "bits": bits,
            "count": N_c,
            "R_emp": mR,
            "R_exact_sym": mR_ex,
            "abs_dR": abs(mR - mR_ex),
            "q99": mq99,
            "q99_rel_err": abs(mq99 - th["q99"]) / th["q99"],
            "t2": mt2,
            "Mf": mMf,
            "E_MN": sum(means) / N_c,
            "med_MN": sum(meds) / N_c,
            "Mf_over_sqrt2lnp": sum(ratios_emp) / N_c,
            "med_over_sqrt2lnp": sum(ratios_med) / N_c,
            "M2_flnp": mM2,
            "E2_X2": mE2,
            "TtwX": mTtw,
            "loss_sup": mLs,
            "Ctail2": mCt,
            "R_ttw": mRt,
        }
        table3_bins[f"{bits}b"] = entry
        print(
            f"  {bits:2d}b {N_c:3d} | R={mR:.3f} (ref {mR_ex:.3f}) | q99={mq99:.3f} t2={mt2:.3f} | "
            f"M/√f={mMf:.3f} E={entry['E_MN']:.3f} med={entry['med_MN']:.3f} "
            f"emp/√2ln={entry['Mf_over_sqrt2lnp']:.3f} med/√2ln={entry['med_over_sqrt2lnp']:.3f} | "
            f"M2/flnp={mM2:.3f} E2/X2={mE2:.3f}"
        )

    # 5. Dataset-level summaries (Table 4)
    table4_datasets = {}
    for key, ds in [("spectrum", spec), ("e2gap", e2g), ("combined", comb)]:
        mR, sdR, mnR, mxR = mean_sd_range([r["R"] for r in ds])
        mq, sdq, mnq, mxq = mean_sd_range([r["q99"] for r in ds])
        mt, sdt, mnt, mxt = mean_sd_range([r["tail2"] for r in ds])
        me2, sde2, mne2, mxe2 = mean_sd_range([r["E2_X2"] for r in ds])
        mfx, sdfx, mnfx, mxfx = mean_sd_range([r["f_X"] for r in ds])
        mm2, sdm2, mnm2, mxm2 = mean_sd_range([r["M2flnp"] for r in ds])
        mrat = [r["Mf"] / math.sqrt(2.0 * math.log(r["p"])) for r in ds]
        mr_m, mr_sd, mr_mn, mr_mx = mean_sd_range(mrat)
        mttw, sdttw, mnttw, mxttw = mean_sd_range([r["TtwX"] for r in ds])
        mls, sdls, mnls, mxls = mean_sd_range([r["loss_sup"] for r in ds])
        mct, sdct, mnct, mxct = mean_sd_range([r["Ctail2"] for r in ds])
        mrt, sdrt, mnrt, mxrt = mean_sd_range([r["R_ttw"] for r in ds])
        table4_datasets[key] = {
            "count": len(ds),
            "p_min": min(r["p"] for r in ds),
            "p_max": max(r["p"] for r in ds),
            "f_X": mfx, "f_X_sd": sdfx,
            "E2_X2": me2, "E2_X2_sd": sde2,
            "R": mR, "R_sd": sdR, "R_min": mnR, "R_max": mxR,
            "q99": mq, "q99_sd": sdq,
            "t2": mt, "t2_sd": sdt,
            "Mf_over_sqrt2lnp": mr_m, "Mf_over_sqrt2lnp_sd": mr_sd,
            "M2_flnp": mm2, "M2_flnp_sd": sdm2,
            "TtwX": mttw, "TtwX_min": mnttw, "TtwX_max": mxttw,
            "loss_sup": mls, "loss_sup_min": mnls, "loss_sup_max": mxls,
            "Ctail2": mct, "Ctail2_sd": sdct,
            "R_ttw": mrt, "R_ttw_sd": sdrt,
            "R_ttw_16_18b": sum(r["R_ttw"] for r in ds if r["bits"] >= 16) / sum(1 for r in ds if r["bits"] >= 16),
        }

    # 6. Exact brute-force check of Lemma 5.1
    print("\n[5] EXACT BRUTE-FORCE VERIFICATION OF LEMMA 5.1 (ALL b IN F_p)")
    for p, a, X, D, v_ex, m_ns in verify_lemma1_exact():
        print(f"  p={p:3d}, a={a:3d}, X={X:2d}: E_b[T0]=0 (EXACT), D={D}, Var_b(T0)={v_ex:.6f}, E_ns={m_ns:+.5f}")

    # 7. Deficit JSON (A0, fresh, paired pair-level & prime-clustered, 95% CI)
    ddata = json.load(open("data_deficit.json", encoding="utf-8"))
    a0, fr, paired, partB, partC, partC_D = (
        ddata["a0"], ddata["fresh"], ddata["paired"], ddata["partB"], ddata["partC"], ddata["partC_D"]
    )
    assert len(a0) == 44 and len(fr) == 180 and len(paired) == 960 and len(partC) == 480
    for r_s, r_a in zip(spec, a0):
        assert (r_s["p"], r_s["a"], r_s["b"], r_s["X"], r_s["f"], r_s["n"], r_s["e2"]) == (
            r_a["p"], r_a["a"], r_a["b"], r_a["X"], r_a["f"], r_a["n"], r_a["e2"]
        )
    for r in a0 + fr:
        assert (4 * r["a"]**3 + 27 * r["b"]**2) % r["p"] != 0
    for r in paired:
        p, b, ap = r["p"], r["b"], r["ap"]
        assert (4 * (-3)**3 + 27 * b**2) % p != 0 and (4 * ap**3 + 27 * b**2) % p != 0
    for r in partC:
        assert (4 * (-3)**3 + 27 * r["b"]**2) % r["p"] != 0
    assert partB["ok"]["U"] == partB["N"] == 10
    assert partB["ok"]["Q"] == 10 and partB["ok"]["tw"] == 10 and partB["ok"]["full"] == 10
    assert partB["ok"]["w"] == partB["nw"] and partB["ok"]["v2"] == partB["n2"]

    def summarize_two_group(rows, r_mean_for_amp):
        out = {}
        for k in ("fx", "sx", "e2x2"):
            v3 = [r[k] for r in rows if r["typ"] == "a=-3"]
            vr = [r[k] for r in rows if r["typ"] == "rand"]
            z, gap, se = welch_z(v3, vr)
            out[k] = {
                "mean_a3": sum(v3) / len(v3),
                "sd_a3": mean_sd_range(v3)[1],
                "mean_rand": sum(vr) / len(vr),
                "sd_rand": mean_sd_range(vr)[1],
                "gap": gap,
                "se": se,
                "z": z,
            }
        out["pred_lem52"] = (4.0 + 2.0 * r_mean_for_amp) * out["fx"]["gap"]
        return out

    a0_sub = [r for r in a0 if r["p"].bit_length() <= 14]
    r_p14 = sum(r["R"] for r in spec if r["bits"] <= 14) / sum(1 for r in spec if r["bits"] <= 14)
    r_all44 = sum(r["R"] for r in spec) / len(spec)
    s_a0_sub = summarize_two_group(a0_sub, r_p14)
    s_a0_all = summarize_two_group(a0, r_all44)
    s_fresh = summarize_two_group(fr, r_all44)

    by_draw, by_p, by_bits = {}, {}, {}
    for r in paired:
        by_draw.setdefault(r["draw_idx"], []).append(r)
        by_p.setdefault(r["p"], []).append(r)
        by_bits.setdefault(r["bits"], []).append(r)

    def one_sample(vals):
        m, s, _, _ = mean_sd_range(vals)
        se = s / math.sqrt(len(vals))
        return {"n": len(vals), "mean": m, "sd": s, "se": se, "z": m / se}

    pr_fx_stats = one_sample([sum(x["d_fx"] for x in rs) / len(rs) for rs in by_p.values()])
    z975 = NormalDist(0.0, 1.0).inv_cdf(0.975)
    ci95_lo = pr_fx_stats["mean"] - z975 * pr_fx_stats["se"]
    ci95_hi = pr_fx_stats["mean"] + z975 * pr_fx_stats["se"]

    paired_summary = {
        "pair_level_sx": one_sample([r["d_sx"] for r in paired]),
        "pair_level_fx": one_sample([r["d_fx"] for r in paired]),
        "draw_clustered_sx": one_sample([sum(x["d_sx"] for x in rs) / len(rs) for rs in by_draw.values()]),
        "draw_clustered_fx": one_sample([sum(x["d_fx"] for x in rs) / len(rs) for rs in by_draw.values()]),
        "prime_clustered_sx": one_sample([sum(x["d_sx"] for x in rs) / len(rs) for rs in by_p.values()]),
        "prime_clustered_fx": pr_fx_stats,
        "prime_clustered_fx_ci95": [ci95_lo, ci95_hi],
        "per_bin_sx": {f"{b}b": sum(x["d_sx"] for x in rs) / len(rs) for b, rs in sorted(by_bits.items())},
    }

    partC_corrs = {}
    for key in ("chi_m3", "chi_3", "chi_m1", "chi_disc", "chi_b2m4", "chi_b", "chi_bm2", "chi_bp2", "chi_4mb2"):
        pairs = [(r[key], r["sx"]) for r in partC if r[key] != 0]
        partC_corrs[key] = corr([t[0] for t in pairs], [t[1] for t in pairs])
    max_abs_r = max(abs(v) for v in partC_corrs.values())

    partC_zs = []
    for key in ("chi_m3", "chi_3", "chi_m1"):
        byp = {}
        for r in partC:
            byp.setdefault(r["p"], []).append(r)
        groups = {}
        for p, rs in byp.items():
            groups.setdefault(rs[0][key], []).append(sum(x["sx"] for x in rs) / len(rs))
        for v in groups.values():
            if len(v) >= 2:
                partC_zs.append(one_sample(v)["z"])
    for key in ("chi_disc", "chi_b2m4", "chi_4mb2", "chi_b", "chi_bm2", "chi_bp2", "nroots"):
        groups = {}
        for r in partC:
            groups.setdefault(r[key], []).append(r["sx"])
        for v in groups.values():
            if len(v) >= 3:
                partC_zs.append(one_sample(v)["z"])
    max_abs_z = max(abs(z) for z in partC_zs)
    mean_D = sum(d["D"] for d in partC_D) / len(partC_D)

    # Exact D_{-3} across all 480 Part C curves and all 58 distinct primes
    by_p_D = {}
    for r in partC:
        pp = r["p"]
        if pp not in by_p_D:
            Xp = r["X"]
            cnt_d = 0
            for x in range(Xp):
                gx = (x * x * x - 3 * x) % pp
                for y in range(x + 1, Xp):
                    if (y * y * y - 3 * y) % pp == gx:
                        cnt_d += 1
            by_p_D[pp] = 2 * cnt_d
    mean_D_all480 = sum(by_p_D[r["p"]] for r in partC) / len(partC)
    mean_D_distinct_primes = sum(by_p_D.values()) / len(by_p_D)
    assert len(by_p_D) == 58 and abs(mean_D_all480 - 0.6) < 1e-12
    assert abs(mean_D_distinct_primes - 36.0 / 58.0) < 1e-12 and abs(mean_D - 0.4) < 1e-12

    print("\n[6] DEFICIT REGRESSION & CONSISTENCY CHECKS (data_deficit.json)")
    print(f"  154-prime Delta(f/X) = {pr_fx_stats['mean']:+.6f} +/- {pr_fx_stats['se']:.6f} "
          f"(z={pr_fx_stats['z']:+.3f}, 95% normal CI=[{ci95_lo:+.4f}, {ci95_hi:+.4f}])")
    print(f"  Part C D_-3 means: all 480 curves = {mean_D_all480:.4f}, {len(by_p_D)} distinct primes = {mean_D_distinct_primes:.4f}, "
          f"20-curve stride = {mean_D:.4f}; max|z| = {max_abs_z:.5f}")

    summary = {
        "chi2_constants": th,
        "power_of_two_med_ratios": pow2_ratios,
        "exponents": exps,
        "counts": {
            "spectrum": len(spec),
            "e2gap": len(e2g),
            "combined": len(comb),
            "cyclic": n_cyc,
            "non_cyclic": n_noncyc,
            "prime_order": n_prime_ord,
            "even_order": n_even_ord,
            "p_min_combined": min(r["p"] for r in comb),
            "p_max_combined": max(r["p"] for r in comb),
            "p_min_spectrum": min(r["p"] for r in spec),
            "p_max_spectrum": max(r["p"] for r in spec),
            "p_min_e2gap": min(r["p"] for r in e2g),
            "p_max_e2gap": max(r["p"] for r in e2g),
        },
        "residuals": {
            "max_hasse_ratio": max_hasse,
            "max_parseval_rel_err": max_par_rel,
            "max_e2_abs_err": max_e2_abs,
            "max_e2_rel_err": max_e2_rel,
            "max_imag_err": max_imag,
        },
        "r_threshold_302": {
            "count_lt_302": count_lt_302,
            "exceptions": [{"p": p, "R": rv} for p, rv in r_ge_302],
        },
        "a2_gt_3": {
            "count": len(a2_gt_3_rows),
            "max_p": a2_gt_3_rows[0][0],
            "max_A2": a2_gt_3_rows[0][1],
            "curves": [{"p": p, "A2": a2, "R": rv} for p, a2, rv in a2_gt_3_rows],
        },
        "tail_peak_773": {
            "p": 773,
            "n": 745,
            "f": 22,
            "lambda_max": lam_773,
            "lower_bound_lam3_N_over_n": tail_peak_773_lb,
        },
        "coverage_68": cov_summary,
        "table3_bins": table3_bins,
        "table4_datasets": table4_datasets,
        "a3_vs_rand_68": a3_vs_rand_68,
        "table5_deficit": {
            "a0_12_14b": s_a0_sub,
            "a0_full": s_a0_all,
            "fresh": s_fresh,
            "paired": paired_summary,
            "partC_max_abs_r": max_abs_r,
            "partC_max_abs_z": max_abs_z,
            "partC_mean_D": mean_D,
            "partC_mean_D_all480": mean_D_all480,
            "partC_mean_D_distinct_primes": mean_D_distinct_primes,
            "partC_n_distinct_primes": len(by_p_D),
        },
    }
    with open("data_coverage.json", "w", encoding="utf-8") as cf:
        json.dump({"rows": cov_rows}, cf, indent=2)
    with open("table_summary.json", "w", encoding="utf-8") as jf:
        json.dump(summary, jf, indent=2)
    print("\nExported deterministic full-precision summaries to data_coverage.json and table_summary.json.")
    print("ALL HARD ASSERTIONS AND VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
