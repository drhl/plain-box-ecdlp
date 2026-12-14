#!/usr/bin/env python3
# e2gap_test.py -- Fresh 24-curve spectral sample (SEED3=26122026) checking (H-L^4),
# Parseval sup-norm slack (loss_sup), tail constant Ctail2, and x-side fourth moment R_ttw.
#
# Writes full-precision data_e2gap.json and UTF-8 summary log wyniki_e2gap.txt.
import json
import random
import sys
from math import log
import spectrum_test as ST

sys.stdout.reconfigure(encoding="utf-8")
SEED3 = 26122026


def fmt_row2(tag, st):
    return (
        ST.fmt_row(tag, st)
        + f" R_ttw={st['R_ttw']:5.2f} mxTtw/√X={st['maxTtwX']:5.2f}"
        + f" loss_sup={st['loss_sup']:5.3f} Ctail2={st['Ctail2']:5.2f}"
        + f" {'ok' if st['cs_ok'] else 'CHK!'}"
    )


KEYS2 = ST.KEYS + [
    ("R_ttw", lambda s: s["R_ttw"]),
    ("mxTtw/√X", lambda s: s["maxTtwX"]),
    ("loss_sup", lambda s: s["loss_sup"]),
    ("Ctail2", lambda s: s["Ctail2"]),
]


def mean(rows, key):
    vals = [key(s) for s in rows]
    return sum(vals) / len(vals), min(vals), max(vals)


def main():
    tee = ST._Tee("wyniki_e2gap.txt")
    sys.stdout = tee
    try:
        rows = []
        rng = random.Random(SEED3)
        plan = [(10, 3, 3), (12, 3, 3), (14, 3, 3), (16, 2, 2), (18, 1, 1)]
        print(f"=== E2GAP -- fresh 24-curve sample (SEED3={SEED3}): (H-L^4) + sup-route slack ===", flush=True)
        print(
            "tag 2^bits|     p|       n|  struct|    X    f  f/X chi3 |     E2 E2/X2  main/X2  fl/X2"
            " |    R  M/√f M2/(flnp)   q99    t2  Ttw/√X | chk"
            " R_ttw mxTtw/√X loss_sup Ctail2 cs",
            flush=True,
        )
        for bits, na, nr in plan:
            for typ in ("a=-3", "rand"):
                k = na if typ == "a=-3" else nr
                for _ in range(k):
                    p = ST.next_prime_odd(rng, bits)
                    aa = -3 if typ == "a=-3" else rng.randrange(1, p)
                    b = rng.randrange(2, p)
                    while (4 * aa * aa * aa + 27 * b * b) % p == 0:
                        b = rng.randrange(2, p)
                    st = ST.curve_stats(p, aa, b)
                    st["typ"] = typ
                    st["src"] = "E2G"
                    if st["f"] < 8:
                        continue
                    rows.append(st)
                    print(fmt_row2(f"E2G {typ:5s}", st), flush=True)

        print("\n=== AGGREGATION (fresh 24-curve sample) ===", flush=True)
        labels = sorted({s["p"].bit_length() for s in rows})
        for bits in labels:
            for typ in ("a=-3", "rand"):
                sub = [s for s in rows if s["p"].bit_length() == bits and s["typ"] == typ]
                if sub:
                    ST.agg(f"2^{bits} {typ}", sub, KEYS2)
        ST.agg("POOLED all", rows, KEYS2)

        print("\n=== TREND: R across bit-length bins ===", flush=True)
        small = [s for s in rows if s["p"].bit_length() <= 12]
        large = [s for s in rows if s["p"].bit_length() >= 16]
        for nm, sub in (("10-12b", small), ("16-18b", large)):
            if sub:
                m, mn, mx = mean(sub, lambda s: s["R"])
                print(f"  {nm:9s} N={len(sub):2d}  R = {m:.3f} [{mn:.2f},{mx:.2f}]", flush=True)
        if small and large:
            ms = mean(small, lambda s: s["R"])[0]
            ml = mean(large, lambda s: s["R"])[0]
            print(
                f"  Delta R = R(16-18b) - R(10-12b) = {ml - ms:+.3f}"
                f"   (ln p ratio ~ {(log(2**17)/log(2**11)):.2f}x)",
                flush=True,
            )

        print("\n=== SUMMARY ===", flush=True)
        mR, mnR, mxR = mean(rows, lambda s: s["R"])
        mct, mnct, mxct = mean(rows, lambda s: s["Ctail2"])
        mls = mean(rows, lambda s: s["loss_sup"])
        msp = mean(rows, lambda s: s["M2flnp"])
        mmf = mean(rows, lambda s: s["Mf"])
        mtt = mean(rows, lambda s: s["maxTtwX"])
        mrt = mean(rows, lambda s: s["R_ttw"])
        print(f"  R        = {mR:.3f} [{mnR:.2f},{mxR:.2f}] (N={len(rows)})", flush=True)
        print(f"  Ctail2   = {mct:.3f} [{mnct:.2f},{mxct:.2f}]  (chi^2_1: 1.2584)", flush=True)
        print(
            f"  sup-route: M^2/(f ln p) = {msp[0]:.3f} [{msp[1]:.2f},{msp[2]:.2f}],"
            f" M/√f = {mmf[0]:.3f}, loss_sup = {mls[0]:.3f} [{mls[1]:.3f},{mls[2]:.3f}]"
            f" (1/loss_sup = {1/mls[0]:.2f}x)",
            flush=True,
        )
        print(
            f"  x-side   : max|Ttw|/√X = {mtt[0]:.3f} [{mtt[1]:.2f},{mtt[2]:.2f}],"
            f" R_ttw = {mrt[0]:.3f} [{mrt[1]:.2f},{mrt[2]:.2f}]",
            flush=True,
        )
        nchk = sum(1 for s in rows if s["ok"] and s["cs_ok"])
        max_par = max(s["parseval_rel_err"] for s in rows)
        max_e2a = max(s["e2_abs_err"] for s in rows)
        max_e2r = max(s["e2_rel_err"] for s in rows)
        max_im = max(s["max_imag_err"] for s in rows)
        print(
            f"  checksums (dlog_inj + Parseval + E2_FFT==E2_direct + f^4/n<=E2<=f^3): {nchk}/{len(rows)} ok",
            flush=True,
        )
        print(
            f"  max residuals: parseval_rel={max_par:.3e}, e2_abs={max_e2a:.3e}, e2_rel={max_e2r:.3e}, max_imag={max_im:.3e}",
            flush=True,
        )
        assert nchk == len(rows), f"Checksum failure on {len(rows) - nchk} curves"

        with open("data_e2gap.json", "w", encoding="utf-8") as jf:
            json.dump({"seeds": {"SEED3": SEED3}, "rows": rows}, jf, indent=2)
        print(f"  saved full-precision dataset to data_e2gap.json ({len(rows)} curves)", flush=True)
    finally:
        sys.stdout = tee.o
        tee.close()


if __name__ == "__main__":
    main()
