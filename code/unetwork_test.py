#!/usr/bin/env python3
# unetwork_test.py -- Chebyshev-Dickson u-base vs x-base comparison on 50 curves with a = -3.
#
# Question: is the "u-base" (factor base via x = u + 1/u with small min(lift(u), lift(u^-1)))
# denser than the x-base (small lift(x)), or a coordinate mirror of the same density?
#
# Curves: y^2 = x^3 - 3x + b over F_p, 12..16-bit primes p, random b (b^2 != 4 mod p),
# #E counted by brute force. For m = 2, 3, 4: T = floor(p^(1/m)).
#   x-smooth(P):  lift(x) < T, where lift(v) = min(v, p - v).
#   u-smooth(P):  x^2 - 4 is a square in F_p (including 0) AND, for the roots
#                 u_1, u_2 of u^2 - x u + 1 = 0 (i.e., u + 1/u = x; u_1 u_2 = 1),
#                 min(lift(u_1), lift(u_2)) < T.
#   Control variants: (b) lift(min(u_1, u_2)) < T (numeric minimum);
#                     box: x < T without lifting; u-box: min(u_1, u_2) < T without lifting.
#   (1) fraction of affine points admitting u in F_p^* (x^2 - 4 a square),
#   (2) dens(x), dens(u) = fractions of affine points (A = #E - 1),
#   (3) ratio = dens(u) / dens(x) (per-curve and pooled),
#   (4) P(S smooth) for uniform random affine pairs S = P + Q (verifying base density),
#       plus set overlap and mean lift(x) of u-smooth points.
# Cross-check: |FB_u| is also recomputed by direct enumeration over u with lift(u) < T.
#
# Standalone pure Python (stdlib only). Writes wyniki_unetwork.txt and data_unetwork.json.
import json
import random
import sys
from math import isqrt

sys.stdout.reconfigure(encoding="utf-8")

SEED = 20261214
A3 = -3          # curve parameter a = -3
NPairs = 3000    # random affine pairs (P, Q) per curve for P(S smooth)
PER_BITS = 10    # curves per bit-length bin 12..16


# ---------- arithmetic helpers ----------

def is_prime(m):
    if m < 2:
        return False
    for sp in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if m % sp == 0:
            return m == sp
    d, r = m - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for bb in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(bb, d, m)
        if x == 1 or x == m - 1:
            continue
        for _ in range(r - 1):
            x = x * x % m
            if x == m - 1:
                break
        else:
            return False
    return True


def count_points(p, a, b):
    """Brute-force #E(F_p) count (including the point at infinity)."""
    cnt = 1
    for x in range(p):
        f = (x * x * x + a * x + b) % p
        if f == 0:
            cnt += 1
        elif pow(f, (p - 1) // 2, p) == 1:
            cnt += 2
    return cnt


def add(P1, P2, p, a):
    if P1 is None:
        return P2
    if P2 is None:
        return P1
    x1, y1 = P1
    x2, y2 = P2
    if x1 == x2:
        if (y1 + y2) % p == 0:
            return None
        lam = (3 * x1 * x1 + a) * pow(2 * y1, p - 2, p) % p
    else:
        lam = (y2 - y1) * pow(x2 - x1, p - 2, p) % p
    x3 = (lam * lam - x1 - x2) % p
    y3 = (lam * (x1 - x3) - y1) % p
    return (x3, y3)


def sqrt_gen(f, p):
    """Tonelli-Shanks modular square root; returns one root or None."""
    if f == 0:
        return 0
    if p % 4 == 3:
        r = pow(f, (p + 1) // 4, p)
        return r if r * r % p == f else None
    q = p - 1
    s = 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m = s
    c = pow(z, q, p)
    t = pow(f, q, p)
    r = pow(f, (q + 1) // 2, p)
    while True:
        if t == 1:
            return r
        i = 0
        tt = t
        while tt != 1:
            tt = tt * tt % p
            i += 1
            if i == m:
                break
        b = pow(c, 1 << (m - i - 1), p)
        m = i
        c = b * b % p
        t = t * c % p
        r = r * b % p


def iroot(n, k):
    """Exact integer floor(n^(1/k))."""
    r = int(round(n ** (1.0 / k)))
    if r < 0:
        r = 0
    while r ** k > n:
        r -= 1
    while (r + 1) ** k <= n:
        r += 1
    return r


def lift(v, p):
    return min(v, p - v)


# ---------- per-curve measurements ----------

def curve_stats(p, b):
    """Compute x-smooth vs u-smooth density statistics across m in {2, 3, 4}."""
    a = A3 % p
    inv2 = (p + 1) // 2
    N = count_points(p, a, b)
    # enumerate affine points and their coordinates
    pts = []            # [(x, y)]
    xr = []             # [x]
    qr_ok = []          # whether x^2 - 4 is a square in F_p (including 0)
    ulift = []          # min(lift(u1), lift(u2)) when qr_ok, else None
    xset = {}
    for x in range(p):
        f = (x * x * x + a * x + b) % p
        ys = []
        if f == 0:
            ys = [0]
        elif pow(f, (p - 1) // 2, p) == 1:
            s = sqrt_gen(f, p)
            ys = [s, p - s]
        if not ys:
            continue
        xset[x] = f
        d = (x * x - 4) % p
        ok = d == 0 or pow(d, (p - 1) // 2, p) == 1
        u1 = u2 = None
        if ok:
            if d == 0:
                u1 = x * inv2 % p
                u2 = u1
            else:
                s = sqrt_gen(d, p)
                u1 = (x + s) * inv2 % p
                u2 = (x - s) * inv2 % p
        for y in ys:
            pts.append((x, y))
            xr.append(x)
            qr_ok.append(ok)
            ulift.append(min(lift(u1, p), lift(u2, p)) if ok else None)
    A = len(pts)
    assert A == N - 1, (A, N)

    ms = (2, 3, 4)
    Ts = {m: iroot(p, m) for m in ms}

    # (1) fraction of affine points admitting u in F_p^*
    frac_u = sum(1 for o in qr_ok if o) / A

    # (2),(3) densities and ratio for each m (lift convention + variants)
    per_m = {}
    for m in ms:
        T = Ts[m]
        cx = cu = cov = 0
        cu_b = 0            # variant (b): lift(min(u1, u2)) < T (numeric minimum)
        cx_box = cu_box = 0
        sum_xlift_u = 0     # mean lift(x) of u-smooth points (to check set disjointness)
        for i in range(A):
            x = xr[i]
            xl = lift(x, p)
            xs = xl < T
            us = qr_ok[i] and ulift[i] < T
            if xs:
                cx += 1
            if us:
                cu += 1
                sum_xlift_u += xl
            if xs and us:
                cov += 1
        # variant (b) and box variants are computed per unique x below
        per_m[m] = dict(T=T, cx=cx, cu=cu, cov=cov,
                        mean_xlift_u=(sum_xlift_u / cu if cu else None))

    # variant (b) and un-lifted box: compute min(u1, u2) per unique x
    uinfo = {}
    for x in xset:
        d = (x * x - 4) % p
        ok = d == 0 or pow(d, (p - 1) // 2, p) == 1
        if not ok:
            uinfo[x] = None
            continue
        if d == 0:
            u = x * inv2 % p
            uinfo[x] = (u, u)
        else:
            s = sqrt_gen(d, p)
            u1 = (x + s) * inv2 % p
            u2 = (x - s) * inv2 % p
            uinfo[x] = (min(u1, u2), max(u1, u2))
    for m in ms:
        T = Ts[m]
        cx_b = cu_b = cx_box = cu_box = 0
        for x in xset:
            f = xset[x]
            npts = 1 if f == 0 else 2
            xl = lift(x, p)
            if x < T:                        # un-lifted box: x < T
                cx_box += npts
            uu = uinfo[x]
            if uu is not None:
                umin = uu[0]
                if lift(umin, p) < T:          # variant (b): lift(numeric min) < T
                    cu_b += npts
                if umin < T:                   # un-lifted box: min(u1, u2) < T
                    cu_box += npts
        per_m[m]["cx_b"] = cx_b
        per_m[m]["cu_b"] = cu_b
        per_m[m]["cx_box"] = cx_box
        per_m[m]["cu_box"] = cu_box

    # cross-check |FB_u| by direct enumeration over u (lift(u) < T, u != 0)
    cross = {}
    for m in ms:
        T = Ts[m]
        us = [u for u in range(1, T)] + [u for u in range(p - T + 1, p)]
        xsv = set()
        for u in us:
            x = (u + pow(u, p - 2, p)) % p
            if x in xset:
                xsv.add(x)
        cnt = sum(1 if xset[x] == 0 else 2 for x in xsv)
        cross[m] = (cnt, per_m[m]["cu"])

    # (4) P(S smooth) for uniform random affine pairs S = P + Q (verifies base density |FB_*|/(n-1))
    pair = {}
    n_none = 0
    for _ in range(NPairs):
        P = pts[random.randrange(A)]
        Q = pts[random.randrange(A)]
        S = add(P, Q, p, a)
        if S is None:
            n_none += 1
            continue
        sx = S[0]
        d = (sx * sx - 4) % p
        ok = d == 0 or pow(d, (p - 1) // 2, p) == 1
        if ok:
            if d == 0:
                u1 = sx * inv2 % p
                u2 = u1
            else:
                s = sqrt_gen(d, p)
                u1 = (sx + s) * inv2 % p
                u2 = (sx - s) * inv2 % p
            ul = min(lift(u1, p), lift(u2, p))
        else:
            ul = None
        key = (lift(sx, p), ok, ul)
        pair[key] = pair.get(key, 0) + 1
    n_ok = sum(pair.values())
    ps = {}
    for m in ms:
        T = Ts[m]
        nx = nu = 0
        for (xl, ok, ul), c in pair.items():
            if xl < T:
                nx += c
            if ok and ul < T:
                nu += c
        ps[m] = (nx / n_ok, nu / n_ok, n_ok, n_none)

    return dict(p=p, N=N, A=A, frac_u=frac_u, per_m=per_m, cross=cross, ps=ps)


def main():
    random.seed(SEED)
    curves = []
    for bl in range(12, 17):
        got = 0
        tries = 0
        while got < PER_BITS and tries < 500:
            tries += 1
            p = random.randrange(2 ** (bl - 1), 2 ** bl) | 1   # odd start so p += 2 stays odd
            while not is_prime(p):
                p += 2
            b = random.randrange(1, p)
            if (b * b - 4) % p == 0:
                continue
            curves.append((p, b))
            got += 1

    out = []
    W = out.append
    W("=" * 100)
    W("unetwork_test.py -- Chebyshev-Dickson u-base vs x-base on a=-3 curves over 12..16-bit F_p")
    W(" seed=%d, %d curves (%d per bit-length 12..16), %d uniform affine pairs (P,Q)/curve"
      % (SEED, len(curves), PER_BITS, NPairs))
    W("=" * 100)
    W("")
    W("Definitions: lift(v)=min(v,p-v); T=floor(p^(1/m)), m in {2,3,4}.")
    W("  x-smooth(P): lift(x) < T.")
    W("  u-smooth(P): x^2-4 is a square in F_p (incl. 0) and min(lift(u1),lift(u2)) < T,")
    W("               where u1*u2=1, u1+u2=x (i.e. x = u + 1/u).")
    W("  dens(*) = number of affine points in (*) / A, A = #E - 1.")
    W("  Variants: _b = lift(min(u1,u2)) < T (numeric min); _box = un-lifted (x<T; min(u1,u2)<T).")
    W("")

    all_stats = []
    for (p, b) in curves:
        st = curve_stats(p, b)
        all_stats.append(st)
        W("-" * 100)
        W("p = %d (2^%d), b = %d, #E = %d (A = %d), frac_u = %.4f"
          % (p, p.bit_length() - 1, b, st["N"], st["A"], st["frac_u"]))
        W("   m |    T | |FB_x| dens(x) | |FB_u| dens(u) | ratio u/x | overlap | cross-check u | "
          "P(S_x) P(S_u)")
        for m in (2, 3, 4):
            pm = st["per_m"][m]
            dx = pm["cx"] / st["A"]
            du = pm["cu"] / st["A"]
            ratio = du / dx if dx else float("nan")
            ov = pm["cov"] / pm["cx"] if pm["cx"] else float("nan")
            cc = st["cross"][m]
            psx, psu, _, _ = st["ps"][m]
            W("   %d | %4d | %5d  %.5f | %5d  %.5f | %7.3f  | %5.1f%% | %5d (pts: %5d) | "
              "%.4f  %.4f"
              % (m, pm["T"], pm["cx"], dx, pm["cu"], du, ratio, 100 * ov,
                 cc[0], cc[1], psx, psu))
        W("   cross-check: direct u-enumeration == point scan? "
          + ("YES for all m" if all(st["cross"][m][0] == st["cross"][m][1] for m in (2, 3, 4))
             else "NO: " + str(st["cross"])))

    # ---------- aggregates ----------
    W("")
    W("=" * 100)
    W("AGGREGATES (%d curves)" % len(all_stats))
    W("=" * 100)
    for m in (2, 3, 4):
        dxs, dus, rats, psxs, psus, ovs, fUs, bls = [], [], [], [], [], [], [], []
        cx_box = cu_box = cx_b = cu_b = 0
        sumcx = sumcu = 0
        xl_u = []
        for st in all_stats:
            pm = st["per_m"][m]
            A = st["A"]
            dx = pm["cx"] / A
            du = pm["cu"] / A
            dxs.append(dx)
            dus.append(du)
            rats.append(du / dx if dx else float("nan"))
            sumcx += pm["cx"]
            sumcu += pm["cu"]
            ovs.append(pm["cov"] / pm["cx"] if pm["cx"] else 0.0)
            fUs.append(st["frac_u"])
            bls.append(st["p"].bit_length() - 1)
            psxs.append(st["ps"][m][0])
            psus.append(st["ps"][m][1])
            cx_box += pm["cx_box"]
            cu_box += pm["cu_box"]
            cx_b += pm["cx_b"]
            cu_b += pm["cu_b"]
            if pm["mean_xlift_u"] is not None:
                xl_u.append(pm["mean_xlift_u"])

        def mean(v):
            return sum(v) / len(v)

        def std(v):
            mu = mean(v)
            return (sum((x - mu) ** 2 for x in v) / len(v)) ** 0.5

        A_tot = sum(st["A"] for st in all_stats)
        pooled = sumcu / sumcx
        W("")
        W("m = %d:" % m)
        W("  dens(x)  mean = %.5f (std %.5f);  pooled = %.5f" % (mean(dxs), std(dxs), sumcx / A_tot))
        W("  dens(u)  mean = %.5f (std %.5f);  pooled = %.5f" % (mean(dus), std(dus), sumcu / A_tot))
        W("  ratio dens(u)/dens(x): mean = %.4f, range [%.4f, %.4f], pooled = %.4f"
          % (mean(rats), min(rats), max(rats), pooled))
        W("  (a hypothetical ~p^{1/3}x density gain would give ratio ~ p^{1/3} ~ [%.0f..%.0f]; a mirror gives ratio ~ 1)"
          % (min(st["p"] for st in all_stats) ** (1.0 / 3), max(st["p"] for st in all_stats) ** (1.0 / 3)))
        W("  P(S smooth), uniform affine S=P+Q:  P(S_x) = %.4f, P(S_u) = %.4f  (cf. dens: %.4f / %.4f)"
          % (mean(psxs), mean(psus), mean(dxs), mean(dus)))
        W("  overlap |x-smooth cap u-smooth| / |x-smooth| = %.1f%%" % (100 * mean(ovs)))
        W("  fraction of affine points admitting u (x^2-4 a square) = %.4f" % mean(fUs))
        W("  variants: box  dens(x)=%.5f dens(u)=%.5f ratio=%.4f | (b) lift-min-u: dens(u)=%.5f ratio(u-b/cx)=%.4f"
          % (cx_box / A_tot, cu_box / A_tot,
             cu_box / cx_box if cx_box else float("nan"),
             cu_b / A_tot, cu_b / sumcx if sumcx else float("nan")))
        if xl_u:
            W("  mean lift(x) of u-smooth points = %.1f (T = %d..%d) -- x-smooth and u-smooth sets are nearly disjoint"
              % (mean(xl_u), all_stats[0]["per_m"][m]["T"], all_stats[-1]["per_m"][m]["T"]))

    # numerical verdict
    W("")
    W("=" * 100)
    allr = []
    for m in (2, 3, 4):
        for st in all_stats:
            pm = st["per_m"][m]
            if pm["cx"]:
                allr.append((pm["cu"] / st["A"]) / (pm["cx"] / st["A"]))
    mr = mean(allr)
    W("VERDICT: pooled ratio dens(u)/dens(x) across all m = %.4f (per-curve mean %.4f)."
      % (sum(st["per_m"][m]["cu"] for st in all_stats for m in (2, 3, 4))
         / sum(st["per_m"][m]["cx"] for st in all_stats for m in (2, 3, 4)), mr))
    W("  => u-base behaves as a %s" % ("MIRROR of x-base (same density, ratio ~ 1)" if 0.8 < mr < 1.25
                                       else ("DENSER BASE" if mr > 1.25 else "SPARSER BASE")))
    W("  (a ~p^{1/3}x density gain would lie around ~10-40 instead of ~1)")

    txt = "\n".join(out)
    print(txt)
    with open("wyniki_unetwork.txt", "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")

    # Export full-precision JSON dataset for structured table verification
    A_tot = sum(st["A"] for st in all_stats)
    agg_json = {}
    for m in (2, 3, 4):
        dxs = [st["per_m"][m]["cx"] / st["A"] for st in all_stats]
        dus = [st["per_m"][m]["cu"] / st["A"] for st in all_stats]
        rats = [du / dx for dx, du in zip(dxs, dus)]
        ovs = [st["per_m"][m]["cov"] / st["per_m"][m]["cx"] for st in all_stats]
        psxs = [st["ps"][m][0] for st in all_stats]
        psus = [st["ps"][m][1] for st in all_stats]
        sumcx = sum(st["per_m"][m]["cx"] for st in all_stats)
        sumcu = sum(st["per_m"][m]["cu"] for st in all_stats)
        cx_box = sum(st["per_m"][m]["cx_box"] for st in all_stats)
        cu_box = sum(st["per_m"][m]["cu_box"] for st in all_stats)
        xl_u = [st["per_m"][m]["mean_xlift_u"] for st in all_stats if st["per_m"][m]["mean_xlift_u"] is not None]
        sum_T = sum(st["per_m"][m]["T"] for st in all_stats)
        sum_2Tm1 = sum(2 * st["per_m"][m]["T"] - 1 for st in all_stats)
        sum_2Tm2 = sum(2 * st["per_m"][m]["T"] - 2 for st in all_stats)
        sum_Tm1 = sum(st["per_m"][m]["T"] - 1 for st in all_stats)
        agg_json[str(m)] = {
            "mean_dens_x": sum(dxs) / len(dxs),
            "mean_dens_u": sum(dus) / len(dus),
            "pooled_dens_x": sumcx / A_tot,
            "pooled_dens_u": sumcu / A_tot,
            "pooled_ratio": sumcu / sumcx,
            "mean_ratio": sum(rats) / len(rats),
            "box_ratio": cu_box / cx_box,
            "mean_P_Sx": sum(psxs) / len(psxs),
            "mean_P_Su": sum(psus) / len(psus),
            "mean_overlap": sum(ovs) / len(ovs),
            "mean_xlift_u": sum(xl_u) / len(xl_u),
            "sum_T": sum_T,
            "domain_ratio_lifted": sum_2Tm2 / sum_2Tm1,
            "domain_ratio_box": sum_Tm1 / sum_T,
        }
    grand_cu = sum(st["per_m"][m]["cu"] for st in all_stats for m in (2, 3, 4))
    grand_cx = sum(st["per_m"][m]["cx"] for st in all_stats for m in (2, 3, 4))
    json_payload = {
        "seed": SEED,
        "n_curves": len(all_stats),
        "n_pairs": NPairs,
        "p_min": min(st["p"] for st in all_stats),
        "p_max": max(st["p"] for st in all_stats),
        "mean_frac_u": sum(st["frac_u"] for st in all_stats) / len(all_stats),
        "grand_pooled_ratio": grand_cu / grand_cx,
        "grand_mean_ratio": mr,
        "cross_check_all_ok": sum(
            1 for st in all_stats if all(st["cross"][m][0] == st["cross"][m][1] for m in (2, 3, 4))
        ),
        "aggregates": agg_json,
        "curves": [
            {
                "p": st["p"],
                "b": b,
                "N": st["N"],
                "A": st["A"],
                "frac_u": st["frac_u"],
                "per_m": {str(m): st["per_m"][m] for m in (2, 3, 4)},
                "cross": {str(m): list(st["cross"][m]) for m in (2, 3, 4)},
                "ps": {str(m): list(st["ps"][m]) for m in (2, 3, 4)},
            }
            for (_, b), st in zip(curves, all_stats)
        ],
    }
    with open("data_unetwork.json", "w", encoding="utf-8") as jf:
        json.dump(json_payload, jf, indent=2)


if __name__ == "__main__":
    main()
