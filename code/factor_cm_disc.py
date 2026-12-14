#!/usr/bin/env python3
"""
factor_cm_disc.py -- Complete factorizations and deterministic primality certificates
for NIST P-256 (secp256r1): Frobenius discriminant |Delta_pi|, P+-1, N+-1, quadratic
twist N' = P + 1 + T, P, and N, together with height-0 l-isogeny volcano checks.

Prior-art attribution:
  The 5-prime factorization of |Delta_pi| (hence squarefreeness and conductor 1) and
  Pocklington certificates for p3, p4, p5, q160 | (P-1), q92 | (N-1), q241 | N', P,
  and N are published in SafeCurves (Bernstein-Lange, disc.html v2013.10.29 and
  primeproofs.html v2013.10.04). This script independently re-certifies those primes
  offline and adds deterministic certificates for P+1 and N+1 (including the Lucas
  U-sequence N+1 certificate for q215 via r117) plus direct l in {2,3,5} division-
  polynomial and Velu round-trip checks over F_P.

Usage:
  python factor_cm_disc.py               # live ECM + Pollard p-1 search + verification (~20 s)
  python factor_cm_disc.py --verify-only # deterministic verification of certificates & isogenies (~8 s)
"""
import argparse
import math
import sys
import time
from sympy.functions.combinatorial.numbers import jacobi_symbol
from sympy.ntheory import ecm, factorint, isprime, pollard_pm1, primerange

sys.stdout.reconfigure(encoding="utf-8")

# ------------------------------------------------------------------ 0. NIST P-256 PARAMETERS
P = 2**256 - 2**224 + 2**192 + 2**96 - 1
N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
A = -3 % P
B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
GX = 0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296
GY = 0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5

T = P + 1 - N
DISC = T * T - 4 * P
NT_TRUE = P + 1 + T
Q241 = NT_TRUE // (3 * 5 * 13 * 179)

REST2_EXPECTED = 66464674710625138708913906318899119369902626458851292221606276539
PM1_REM_EXPECTED = 5601180372121536181363505110175336626243663695873359497

# Verified factor values (discovered live by ECM / Pollard p-1 unless --verify-only is passed)
P3 = 456597257999
P4 = 1428624589419343516204097
P5 = 46523541035814968339936406074986559003387
Q160 = 835945042244614951780389953367877943453916927241
Q94_PP1 = 11318308927973941931404914103
Q92_NM1 = 2624747550333869278416773953
Q215_NP1 = 34946779280882916835155272231706129710560967816144871596921775673
R117_Q215P1 = 83981599196343109782848410764522043  # 117-bit prime factor of Q215_NP1 + 1 with (r-1)^2 > Q215_NP1


# ------------------------------------------------------------------ 1. PRIMALITY TESTS & CERTIFICATES
MR_BASES_64 = list(primerange(2, 312))  # first 64 primes: 2..311
assert len(MR_BASES_64) == 64


def miller_rabin_64(n: int) -> bool:
    """Strong Miller-Rabin check on the first 64 prime bases (2..311); returns early for n in bases."""
    if n < 2:
        return False
    for p in MR_BASES_64:
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in MR_BASES_64:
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


def is_prime_trial_small(n: int) -> bool:
    """Deterministic trial-division primality check (used for leaf nodes n < 10^6)."""
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    limit = math.isqrt(n)
    d = 3
    while d <= limit:
        if n % d == 0:
            return False
        d += 2
    return True


def _factor_partial(m: int, depth: int = 0):
    facs = factorint(m, limit=10**6)
    primes_known = {}
    rem = 1
    for q, e in facs.items():
        if isprime(q):
            primes_known[q] = e
        else:
            rem *= q**e
    if rem > 1:
        for B1 in (2000, 10000, 50000):
            if rem == 1:
                break
            try:
                ef = ecm(rem, B1=B1, B2=B1 * 50, max_curve=60, seed=42 + depth)
                for q in ef:
                    if isprime(q):
                        e = 0
                        while rem % q == 0:
                            rem //= q
                            e += 1
                        if e:
                            primes_known[q] = primes_known.get(q, 0) + e
            except ValueError:
                pass
            if rem > 1 and isprime(rem):
                primes_known[rem] = primes_known.get(rem, 0) + 1
                rem = 1
    return primes_known, rem


def build_pocklington_cert(n: int, depth: int = 0, cache=None):
    """Build a recursive Pocklington-Lehmer N-1 primality certificate down to trial-division leaves < 10^6."""
    if cache is None:
        cache = {}
    if n in cache:
        return cache[n]
    if n < 10**6:
        assert is_prime_trial_small(n), f"Leaf integer {n} is not prime!"
        cache[n] = ("TRIAL", n)
        return cache[n]
    primes_known, _ = _factor_partial(n - 1, depth)
    items = sorted(primes_known.items(), key=lambda kv: kv[0])
    chosen = []
    prod_F = 1
    for q, e in items:
        chosen.append((q, e))
        prod_F *= q**e
        if prod_F * prod_F > n:
            break
    assert prod_F * prod_F > n, f"Failed to collect F > sqrt({n})"
    witnesses = {}
    for q, _ in chosen:
        a = 2
        while True:
            if pow(a, n - 1, n) == 1 and math.gcd(pow(a, (n - 1) // q, n) - 1, n) == 1:
                witnesses[q] = a
                break
            a += 1
    subcerts = {q: build_pocklington_cert(q, depth + 1, cache) for q, _ in chosen}
    cert = ("POCKLINGTON", n, chosen, witnesses, subcerts)
    cache[n] = cert
    return cert


def verify_pocklington_cert(cert, verified=None) -> int:
    """
    Independent, 100% deterministic verifier for a recursive Pocklington-Lehmer certificate.
    Returns the number of unique verified prime nodes; raises AssertionError on any failure.
    """
    if verified is None:
        verified = set()
    kind = cert[0]
    n = cert[1]
    if n in verified:
        return len(verified)
    if kind == "TRIAL":
        assert n < 10**6 and is_prime_trial_small(n), f"Trial division failed for {n}"
        verified.add(n)
        return len(verified)
    assert kind == "POCKLINGTON" and n > 2
    _, _, chosen, witnesses, subcerts = cert
    seen_q = set()
    F = 1
    for q, e in chosen:
        assert q >= 2 and e >= 1 and q not in seen_q
        seen_q.add(q)
        assert subcerts[q][1] == q
        verify_pocklington_cert(subcerts[q], verified)
        F *= q**e
    assert (n - 1) % F == 0, f"F does not divide n-1 for {n}"
    assert math.gcd(F, (n - 1) // F) == 1, f"gcd(F, R) != 1 for {n}"
    assert F * F > n, f"Pocklington bound F^2 > n failed for {n}"
    for q, _ in chosen:
        a = witnesses[q]
        assert 2 <= a < n
        assert pow(a, n - 1, n) == 1, f"Fermat test failed for n={n}, a={a}"
        assert math.gcd(pow(a, (n - 1) // q, n) - 1, n) == 1, f"GCD check failed for n={n}, q={q}, a={a}"
    verified.add(n)
    return len(verified)


def lucas_uv_mod(P_l: int, Q_l: int, k: int, n: int):
    """Compute (U_k mod n, V_k mod n) for the Lucas sequence (P_l, Q_l) in O(log k) steps."""
    U, V, Qk = 0, 2 % n, 1
    inv2 = (n + 1) // 2
    D = (P_l * P_l - 4 * Q_l) % n
    for bit in bin(k)[2:]:
        U, V = (U * V) % n, (V * V - 2 * Qk) % n
        Qk = (Qk * Qk) % n
        if bit == "1":
            U, V = ((P_l * U + V) * inv2) % n, ((D * U + P_l * V) * inv2) % n
            Qk = (Qk * Q_l) % n
    return U, V


def verify_bls_nplus1_cert(n: int, r_prime: int, P_l: int, Q_l: int, cert_cache=None) -> int:
    """
    Deterministic Lucas U-sequence N+1 primality verifier (following the Frobenius
    rank-of-apparition argument of Brillhart-Lehmer-Selfridge 1975, Thm. 16 / Cor. 8,
    applied directly to an odd prime divisor r_prime | (n + 1)):

    Given odd n > 2, a prime divisor r_prime | (n + 1) with gcd(r_prime, (n+1)/r_prime) == 1
    and (r_prime - 1)^2 > n, and Lucas parameters (P_l, Q_l) with D = P_l^2 - 4 Q_l
    satisfying gcd(n, 2 Q_l D) == 1 and Jacobi(D / n) == -1:
      - Recursively verify primality of r_prime via Pocklington-Lehmer.
      - Verify U_{n+1} == 0 (mod n) and gcd(U_{(n+1)/r_prime}, n) == 1.
    Proof: For every prime s | n, gcd(n, 2 Q_l D) = 1 implies the roots alpha, beta of
    z^2 - P_l z + Q_l in F_{s^2} are distinct and nonzero. Since U_k = (alpha^k - beta^k)/(alpha - beta),
    the multiplicative order d of alpha/beta in F_{s^2}^* divides n + 1 and does not divide
    (n + 1)/r_prime, so r_prime | d. Because the s-Frobenius either fixes alpha, beta
    (when (D/s) = +1, giving (alpha/beta)^{s-1} = 1) or swaps them (when (D/s) = -1, giving
    (alpha/beta)^{s+1} = 1), we have d | (s - (D/s)), hence r_prime | (s - (D/s)) and
    s >= r_prime - 1 > sqrt(n), proving n is prime.
    """
    assert n > 2 and n % 2 == 1
    assert (n + 1) % r_prime == 0
    assert math.gcd(r_prime, (n + 1) // r_prime) == 1
    assert (r_prime - 1) * (r_prime - 1) > n
    r_cert = build_pocklington_cert(r_prime, cache=cert_cache)
    r_nodes = verify_pocklington_cert(r_cert)
    D = P_l * P_l - 4 * Q_l
    assert math.gcd(n, 2 * Q_l * D) == 1
    assert int(jacobi_symbol(D, n)) == -1
    u_full, _ = lucas_uv_mod(P_l, Q_l, n + 1, n)
    u_part, _ = lucas_uv_mod(P_l, Q_l, (n + 1) // r_prime, n)
    assert u_full == 0, f"Lucas N+1 U_{{n+1}} != 0 for {n}"
    assert math.gcd(u_part, n) == 1, f"Lucas N+1 gcd(U_{{(n+1)/r}}, n) != 1 for {n}"
    return r_nodes + 1


# ------------------------------------------------------------------ 2. ELLIPTIC CURVE & POLYNOMIAL ARITHMETIC OVER F_P
def j_invariant(a: int, b: int, p: int) -> int:
    num = (1728 * 4 * pow(a, 3, p)) % p
    den = (4 * pow(a, 3, p) + 27 * pow(b, 2, p)) % p
    return (num * pow(den, -1, p)) % p


def ec_add(P1, P2, a: int, p: int):
    if P1 is None:
        return P2
    if P2 is None:
        return P1
    x1, y1 = P1
    x2, y2 = P2
    if x1 == x2:
        if (y1 + y2) % p == 0:
            return None
        lam = (3 * x1 * x1 + a) * pow(2 * y1, -1, p) % p
    else:
        lam = (y2 - y1) * pow((x2 - x1) % p, -1, p) % p
    x3 = (lam * lam - x1 - x2) % p
    y3 = (lam * (x1 - x3) - y1) % p
    return (x3, y3)


def ec_mul(Pt, k: int, a: int, p: int):
    R = None
    while k:
        if k & 1:
            R = ec_add(R, Pt, a, p)
        Pt = ec_add(Pt, Pt, a, p)
        k >>= 1
    return R


def _poly_trim(a):
    while a and a[-1] == 0:
        a.pop()
    return a


def _poly_mul(a, b, p):
    if not a or not b:
        return []
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                res[i + j] = (res[i + j] + ai * bj) % p
    return _poly_trim(res)


def _poly_divmod(a, b, p):
    rem = _poly_trim(list(a))
    b = _poly_trim(list(b))
    inv_lc = pow(b[-1], -1, p)
    db = len(b) - 1
    if len(rem) - 1 < db:
        return [], rem
    q = [0] * (len(rem) - db)
    while len(rem) - 1 >= db:
        coeff = rem[-1] * inv_lc % p
        shift = len(rem) - 1 - db
        q[shift] = coeff
        for i in range(db + 1):
            rem[shift + i] = (rem[shift + i] - coeff * b[i]) % p
        _poly_trim(rem)
    return _poly_trim(q), rem


def _poly_gcd(a, b, p):
    a, b = _poly_trim(list(a)), _poly_trim(list(b))
    while b:
        _, r = _poly_divmod(a, b, p)
        a, b = b, r
    if a:
        inv = pow(a[-1], -1, p)
        a = [(c * inv) % p for c in a]
    return a


def _poly_powmod(base, exp, modp, p):
    res = [1]
    _, b = _poly_divmod(base, modp, p)
    while exp:
        if exp & 1:
            _, res = _poly_divmod(_poly_mul(res, b, p), modp, p)
        _, b = _poly_divmod(_poly_mul(b, b, p), modp, p)
        exp >>= 1
    return res


def poly_roots_fp(f, p):
    """Find all roots of f(x) in the prime field F_p via Cantor-Zassenhaus."""
    xp = _poly_powmod([0, 1], p, f, p)
    xp_minus_x = [(xp[i] if i < len(xp) else 0) - (1 if i == 1 else 0) for i in range(max(len(xp), 2))]
    xp_minus_x = [c % p for c in xp_minus_x]
    g = _poly_gcd(f, xp_minus_x, p)
    roots = []

    def split(h):
        deg = len(h) - 1
        if deg <= 0:
            return
        if deg == 1:
            roots.append((-h[0] * pow(h[1], -1, p)) % p)
            return
        c = 1
        while True:
            t = _poly_powmod([c, 1], (p - 1) // 2, h, p)
            t = [((t[i] if i < len(t) else 0) - (1 if i == 0 else 0)) % p for i in range(max(len(t), 1))]
            d = _poly_gcd(h, t, p)
            if 0 < len(d) - 1 < deg:
                q, rem = _poly_divmod(h, d, p)
                assert not rem
                split(d)
                split(q)
                return
            c += 1

    split(g)
    return sorted(roots)


def div_poly_3(a: int, b: int, p: int):
    """3-division polynomial psi_3(x) = 3x^4 + 6ax^2 + 12bx - a^2 mod p."""
    return [(-a * a) % p, (12 * b) % p, (6 * a) % p, 0, 3]


def div_poly_5(a: int, b: int, p: int):
    """5-division polynomial psi_5(x) of degree 12 mod p."""
    return [
        (pow(a, 6, p) - 32 * pow(a, 3, p) * pow(b, 2, p) - 256 * pow(b, 4, p)) % p,
        (-100 * pow(a, 4, p) * b - 640 * a * pow(b, 3, p)) % p,
        (-50 * pow(a, 5, p) - 240 * pow(a, 2, p) * pow(b, 2, p)) % p,
        (-80 * pow(a, 3, p) * b - 1600 * pow(b, 3, p)) % p,
        (-125 * pow(a, 4, p) - 1920 * a * pow(b, 2, p)) % p,
        (-696 * pow(a, 2, p) * b) % p,
        (-300 * pow(a, 3, p) - 240 * pow(b, 2, p)) % p,
        (240 * a * b) % p,
        (-105 * pow(a, 2, p)) % p,
        (380 * b) % p,
        (62 * a) % p,
        0,
        5,
    ]


def velu_odd_isogeny(a: int, b: int, kernel_xs, p: int):
    """Velu formulas for an odd-degree isogeny given the x-coordinates of kernel pairs +-Q."""
    v_list, u_list = [], []
    for rx in kernel_xs:
        fx = (pow(rx, 3, p) + a * rx + b) % p
        v_list.append((6 * rx * rx + 2 * a) % p)
        u_list.append((4 * fx) % p)
    v_tot = sum(v_list) % p
    w_tot = sum((u_list[i] + kernel_xs[i] * v_list[i]) % p for i in range(len(kernel_xs))) % p
    a_new = (a - 5 * v_tot) % p
    b_new = (b - 7 * w_tot) % p

    def phi(Pt):
        x, y = Pt
        nx, ny = x, y
        for rx, vq, uq in zip(kernel_xs, v_list, u_list):
            d = (x - rx) % p
            di = pow(d, -1, p)
            di2 = di * di % p
            di3 = di2 * di % p
            nx = (nx + vq * di + uq * di2) % p
            ny = (ny - (2 * uq * y * di3 + vq * y * di2)) % p
        return (nx, ny)

    return a_new, b_new, phi


def kronecker_symbol(D: int, l: int) -> int:
    """Kronecker symbol (D / l) for a prime l."""
    if l == 2:
        if D % 2 == 0:
            return 0
        r = D % 8
        return 1 if r in (1, 7) else -1
    return int(jacobi_symbol(D, l))


# ------------------------------------------------------------------ 3. MAIN PROCEDURE
def main():
    parser = argparse.ArgumentParser(description="Factorization and deterministic verification of NIST P-256 CM structure")
    parser.add_argument("--verify-only", action="store_true", help="Skip live ECM search; run deterministic verification only")
    args = parser.parse_args()

    t_start = time.perf_counter()

    print("=" * 94)
    print("1. INPUT PARAMETERS FOR NIST P-256 (SECP256R1)")
    print("=" * 94)
    assert 0 < T < P  # confirms P does not divide T, hence E / F_P is ordinary
    rest2 = abs(DISC) // (3 * 5 * P3)
    assert rest2 == REST2_EXPECTED
    assert rest2 * 3 * 5 * P3 == abs(DISC)

    pm1_small_prod = 2 * 3 * (5**2) * 17 * 257 * 641 * 1531 * 65537 * 490463
    pm1_rem = (P - 1) // pm1_small_prod
    assert pm1_rem == PM1_REM_EXPECTED
    assert pm1_rem * pm1_small_prod == P - 1

    print(f"P       = {P} ({P.bit_length()} bits)")
    print(f"N       = {N} ({N.bit_length()} bits)")
    print(f"T       = {T} ({T.bit_length()} bits; 0 < T < P => ordinary)")
    print(f"disc    = {DISC} ({abs(DISC).bit_length()} bits, disc mod 8 = {DISC % 8})")
    print(f"rest2   = {rest2} ({rest2.bit_length()} bits, {len(str(rest2))} digits)")
    print(f"pm1_rem = {pm1_rem} ({pm1_rem.bit_length()} bits, {len(str(pm1_rem))} digits)")

    print("\n" + "=" * 94)
    print("2. FACTORIZATION OF rest2 (CM DISCRIMINANT) AND pm1_rem (P - 1)")
    print("=" * 94)
    if args.verify_only:
        rest2_factors = [P4, P5]
        pm1_rem_factors = [6700417, Q160]
        print("[--verify-only] Loaded known factors for deterministic verification.")
    else:
        t0 = time.perf_counter()
        pm1_hit = pollard_pm1(pm1_rem, B=100000)
        t_pm1 = time.perf_counter() - t0
        assert pm1_hit == 6700417
        cof_pm1 = pm1_rem // pm1_hit
        pm1_rem_factors = sorted([pm1_hit, cof_pm1])
        print(f"pm1_rem: Pollard p-1 (B=10^5) found {pm1_hit} in {t_pm1:.3f} s; cofactor {cof_pm1} ({cof_pm1.bit_length()} bits)")

        t0 = time.perf_counter()
        pm1_rest2 = pollard_pm1(rest2, B=200000)
        t_r2_pm1 = time.perf_counter() - t0
        print(f"rest2:   Pollard p-1 (B=2e5) -> {pm1_rest2} ({t_r2_pm1:.3f} s)")

        t0 = time.perf_counter()
        ecm_set = ecm(rest2, B1=20000, B2=1000000, max_curve=100, seed=1234)
        t_ecm = time.perf_counter() - t0
        rest2_factors = sorted(ecm_set)
        print(f"rest2:   SymPy ECM (B1=20000, B2=10^6, seed=1234) split in {t_ecm:.2f} s:")
        for f in rest2_factors:
            print(f"         -> {f} ({f.bit_length()} bits, {len(str(f))} digits)")

    assert rest2_factors == [P4, P5]
    assert pm1_rem_factors == [6700417, Q160]
    assert math.prod(rest2_factors) == rest2
    assert math.prod(pm1_rem_factors) == pm1_rem

    disc_factors = [3, 5, P3, P4, P5]
    pm1_factors = [2, 3, 5, 5, 17, 257, 641, 1531, 65537, 490463, 6700417, Q160]
    assert math.prod(disc_factors) == abs(DISC)
    assert math.prod(pm1_factors) == P - 1

    # Algebraic identity for P - 1 with x = 2^32
    x32 = 2**32
    poly_rem = x32**6 - x32**5 + 2 * x32**4 - x32**3 + 2 * x32**2 + 2
    assert (x32 - 1) * (x32 + 1) * poly_rem == P - 1
    assert (x32 - 1) == 3 * 5 * 17 * 257 * 65537
    assert (x32 + 1) == 641 * 6700417
    assert poly_rem == 2 * 5 * 1531 * 490463 * Q160
    print("\nAlgebraic structure of P - 1 (with x = 2^32):")
    print("  P - 1 = (x - 1)(x + 1)(x^6 - x^5 + 2x^4 - x^3 + 2x^2 + 2)")
    print("  2^32 - 1 = 3 * 5 * 17 * 257 * 65537")
    print("  2^32 + 1 = 641 * 6700417  (fifth Fermat number F_5)")
    print(f"  x^6 - x^5 + 2x^4 - x^3 + 2x^2 + 2 = 2 * 5 * 1531 * 490463 * {Q160}")

    print("\n" + "=" * 94)
    print("3. DETERMINISTIC PRIMALITY CERTIFICATES (POCKLINGTON-LEHMER N-1 & LUCAS U-SEQUENCE N+1)")
    print("=" * 94)
    cert_cache = {}
    all_check_primes = [
        ("disc: p1", 3),
        ("disc: p2", 5),
        ("disc: p3", P3),
        ("disc: p4", P4),
        ("disc: p5", P5),
        ("P-1:  F5_hi", 6700417),
        ("P-1:  q160", Q160),
        ("P+1:  m46", 67280421310721),
        ("P+1:  q94", Q94_PP1),
        ("N-1:  m28", 187019741),
        ("N-1:  m30", 622491383),
        ("N-1:  m40", 1002328039319),
        ("N-1:  q92", Q92_NM1),
        ("N+1:  m28", 176337611),
        ("N':   q241", Q241),
        ("field: P", P),
        ("order: N", N),
    ]
    for label, q in all_check_primes:
        mr_ok = miller_rabin_64(q)
        sympy_ok = isprime(q)
        cert = build_pocklington_cert(q, cache=cert_cache)
        n_nodes = verify_pocklington_cert(cert)
        assert mr_ok and sympy_ok
        print(
            f"  {label:11s} = {str(q):>48s}  "
            f"({q.bit_length():3d}b, {len(str(q)):2d}d)  MR64={mr_ok}  sympy={sympy_ok}  "
            f"Pocklington=OK ({n_nodes} nodes)"
        )

    # Deterministic Lucas U-sequence N+1 primality certificate for Q215_NP1 | (N + 1)
    assert miller_rabin_64(Q215_NP1) and isprime(Q215_NP1)
    bls_nodes = verify_bls_nplus1_cert(Q215_NP1, R117_Q215P1, P_l=3, Q_l=1, cert_cache=cert_cache)
    print(
        f"  {'N+1:  q215':11s} = {str(Q215_NP1):>48s}  "
        f"({Q215_NP1.bit_length():3d}b, {len(str(Q215_NP1)):2d}d)  MR64=True  sympy=True  "
        f"Lucas(N+1, P=3,Q=1)=OK ({bls_nodes} nodes)"
    )

    # Verify exact products and deterministic trial-division primality of all small prime factors
    pp1_small = [2] * 96 + [7, 274177]
    nm1_small = [2] * 4 + [3, 71, 131, 373, 3407, 17449, 38189]
    np1_small = [2, 5, 1879]
    nt_small = [3, 5, 13, 179]
    assert math.prod(pp1_small) * 67280421310721 * Q94_PP1 == P + 1
    assert math.prod(nm1_small) * 187019741 * 622491383 * 1002328039319 * Q92_NM1 == N - 1
    assert math.prod(np1_small) * 176337611 * Q215_NP1 == N + 1
    assert math.prod(nt_small) * Q241 == NT_TRUE
    for q in {2, 3, 5, 7, 13, 17, 71, 131, 179, 257, 373, 641, 1531, 1879, 3407, 17449, 38189, 65537, 274177, 490463}:
        assert is_prime_trial_small(q)
    print("  All small prime factors (< 10^6) of P+-1, N+-1, N' deterministically verified by trial division: OK")

    print("\n" + "=" * 94)
    print("4. EXACT CM STRUCTURE (D_K, CONDUCTOR f_cm, End(E), GAUSS GENUS THEORY)")
    print("=" * 94)
    is_squarefree = len(set(disc_factors)) == len(disc_factors)
    assert is_squarefree
    assert DISC % 4 == 1 and DISC % 8 == 5
    D_fund = DISC
    conductor_f = 1
    assert D_fund * conductor_f * conductor_f == DISC

    min_end_deg = (1 + abs(D_fund)) // 4
    assert 4 * min_end_deg == 1 + abs(D_fund)
    assert min_end_deg == P - (T * T - 1) // 4

    # Gauss genus theory + heuristic truncated Euler product for h(D_K) (l < 200,000)
    r_primes = len(disc_factors)
    two_rank = r_primes - 1
    L_est = 1.0
    for l in primerange(2, 200000):
        L_est /= 1.0 - kronecker_symbol(D_fund, l) / l
    h_est = (math.isqrt(abs(D_fund)) / math.pi) * L_est

    print(f"|disc| squarefree    : {is_squarefree} (5 distinct odd primes)")
    print(f"disc mod 4           : {DISC % 4} (disc mod 8 = {DISC % 8})")
    print(f"D_fund = D_K         : {D_fund} (= disc)")
    print(f"CM conductor f_cm    : {conductor_f}  (unconditional)")
    print(f"End(E)               : Z[pi] = O_K = Z[(1 + sqrt(D_K))/2]  (maximal order)")
    print(f"Aut(E) = O_K^*       : {{+-1}}")
    print(f"min deg(alpha in End(E)\\Z) = (1 + |D_K|)/4 = {min_end_deg}")
    print(f"                       ({min_end_deg.bit_length()} bits, {min_end_deg / P:.6f} * P)")
    print(f"Gauss genus theory   : Cl(O_K)[2] ~= (Z/2Z)^{two_rank} (order {2**two_rank} => {2**two_rank} | h(D_K))")
    print(f"Heuristic h(D_K)     : L(1, chi_D) ~ {L_est:.5f} (l < 2e5) => h(D_K) ~ {h_est:.3e} (~ 2^{math.log2(h_est):.2f})")

    print("\n" + "=" * 94)
    print("5. HEIGHT-0 F_P-ISOGENY VOLCANOES AND DIRECT VERIFICATION FOR l = 2, 3, 5")
    print("=" * 94)
    print("Since CM conductor f_cm = 1, for EVERY prime l != P:")
    print("  height of the F_P-rational l-isogeny volcano is h_l = v_l(f_cm) = 0 (horizontal crater only).")

    print("\nRamified primes (exact 5 primes, each yielding a height-0, 2-vertex crater E <-> E'_l):")
    for idx, l in enumerate(disc_factors, 1):
        assert l < abs(D_fund) // 4  # ideal above l cannot be principal (norm >= |D_K|/4)
        lam = (T * pow(2, -1, l)) % l
        assert (lam * lam - T * lam + P) % l == 0
        on_twist = lam == l - 1
        note = (
            "(= -1 mod l; F_P-rational kernel subgroup, x in F_P, y in F_{P^2}\\F_P)"
            if on_twist
            else "(!= +-1 mod l; F_P-rational kernel subgroup, non-F_P points)"
        )
        print(f"  p_{idx} = {l} ({l.bit_length()}b):  lambda = T/2 mod p_{idx} = {lam}  {note}")

    ram_100, split_100, inert_100 = [], [], []
    for l in primerange(2, 101):
        sym = kronecker_symbol(D_fund, l)
        if sym == 0:
            ram_100.append(l)
        elif sym == 1:
            split_100.append(l)
        else:
            inert_100.append(l)
    print(f"\nKronecker classification for l <= 100:")
    print(f"  Ramified (1 rational isogeny, 2-vertex crater): {ram_100}")
    print(f"  Split    (2 rational isogenies, crater cycle):  {split_100}")
    print(f"  Inert    (0 rational isogenies, isolated):      {inert_100}")

    for lbl, q in [("N", N), ("13", 13), ("179", 179), ("q241", Q241)]:
        assert kronecker_symbol(D_fund, q) == 1
    print("  Additionally, N, 13, 179, q241 have Kronecker symbol (D_K / l) = +1 (split).")

    # Direct geometric verification on E / F_P for l = 2, 3, 5
    jE = j_invariant(A, B, P)
    G = (GX, GY)
    assert (GY * GY - (GX**3 + A * GX + B)) % P == 0

    # l = 2 (inert)
    r2 = poly_roots_fp([B, A, 0, 1], P)
    assert r2 == []
    print(f"\n[l = 2, inert]    Roots of x^3 - 3x + B in F_P: {r2} => 0 rational 2-isogenies (OK)")

    # l = 3 (ramified): E -> E'_3 -> E''_3 with j(E''_3) == j(E)
    r3 = poly_roots_fp(div_poly_3(A, B, P), P)
    assert len(r3) == 1
    assert pow((pow(r3[0], 3, P) + A * r3[0] + B) % P, (P - 1) // 2, P) == P - 1
    A3, B3, phi3 = velu_odd_isogeny(A, B, r3, P)
    jE3 = j_invariant(A3, B3, P)
    p3G = phi3(G)
    assert p3G is not None
    assert (p3G[1] ** 2 - (p3G[0] ** 3 + A3 * p3G[0] + B3)) % P == 0
    assert phi3(ec_add(G, G, A, P)) == ec_add(p3G, p3G, A3, P)
    assert ec_mul(p3G, N, A3, P) is None
    assert 2 * N > P + 1 + 2 * math.isqrt(P)  # N certified prime => N | #E'_3(F_P) => #E'_3(F_P) == N by Hasse
    assert jE3 != jE
    r3_back = poly_roots_fp(div_poly_3(A3, B3, P), P)
    assert len(r3_back) == 1
    A3b, B3b, _ = velu_odd_isogeny(A3, B3, r3_back, P)
    assert j_invariant(A3b, B3b, P) == jE
    print("[l = 3, ramified] 1 root of psi_3 in F_P; E -> E'_3 -> E''_3: #E'_3 = N, j(E'_3) != j(E), j(E''_3) == j(E) (OK)")

    # l = 5 (ramified): E -> E'_5 -> E''_5 with j(E''_5) == j(E)
    r5 = poly_roots_fp(div_poly_5(A, B, P), P)
    assert len(r5) == 2
    for rx in r5:
        assert pow((pow(rx, 3, P) + A * rx + B) % P, (P - 1) // 2, P) == P - 1
    A5, B5, phi5 = velu_odd_isogeny(A, B, r5, P)
    jE5 = j_invariant(A5, B5, P)
    p5G = phi5(G)
    assert p5G is not None
    assert (p5G[1] ** 2 - (p5G[0] ** 3 + A5 * p5G[0] + B5)) % P == 0
    assert phi5(ec_add(G, G, A, P)) == ec_add(p5G, p5G, A5, P)
    assert ec_mul(p5G, N, A5, P) is None
    assert 2 * N > P + 1 + 2 * math.isqrt(P)  # N certified prime => N | #E'_5(F_P) => #E'_5(F_P) == N by Hasse
    assert jE5 != jE and jE5 != jE3
    r5_back = poly_roots_fp(div_poly_5(A5, B5, P), P)
    assert len(r5_back) == 2
    A5b, B5b, _ = velu_odd_isogeny(A5, B5, r5_back, P)
    assert j_invariant(A5b, B5b, P) == jE
    assert NT_TRUE % 5 == 0 and NT_TRUE % 25 != 0
    print("[l = 5, ramified] 2 roots of psi_5 in F_P (unique twist 5-torsion subgroup, v_5(N') = 1);")
    print("                  E -> E'_5 -> E''_5: #E'_5 = N, j(E'_5) != j(E), j(E''_5) == j(E) (OK)")
    print(f"  j(E)    = {jE}")
    print(f"  j(E'_3) = {jE3}")
    print(f"  j(E'_5) = {jE5}")

    elapsed = time.perf_counter() - t_start
    print("\n" + "=" * 94)
    print(f"ALL FACTORIZATION, CERTIFICATE, AND VOLCANO ASSERTIONS PASSED ({elapsed:.2f} s).")
    print("=" * 94)


if __name__ == "__main__":
    main()
