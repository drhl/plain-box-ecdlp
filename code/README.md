# Reproducibility Package

This directory contains the standalone Python scripts, full-precision JSON datasets, and human-readable experiment logs accompanying the paper:

> *Plain-Box Additive Energy in Elliptic-Curve Index Calculus: Parseval Erratum, Symmetric Fourth Moments, and Certified NIST P-256 Arithmetic*

All verification commands below run directly from this directory (`code/`) with zero external data downloads or network access, and all three verification scripts emit English console output.

## Software Requirements

- **Script syntax compatibility:** Python 3.10 or newer (all 7 scripts are audited via AST to have zero Python 3.12+ f-string syntax features, and work with any compatible `numpy`/`sympy` versions)
- **Pinned reproduction environment (`requirements.txt`):** requires **Python 3.12+** (`numpy==2.5.1`, `sympy==1.14.0`, verified on **Python 3.13.14**; install via `pip install -r requirements.txt`)
  - `numpy` is used by `spectrum_test.py`, `e2gap_test.py`, and `verify_all.py`
  - `sympy` is used by `factor_cm_disc.py`
  - Standard library only for `verify_kaarelson_note.py`, `deficit_test.py`, and `unetwork_test.py`

## Quick Verification (~15 seconds total)

Run the three primary verification scripts directly from inside `code/`:

```bash
python verify_kaarelson_note.py
python verify_all.py
python factor_cm_disc.py --verify-only
```

Measured combined wall-clock runtime on a desktop workstation (Python 3.13.14): **~15 seconds** (`~3.1 s` + `~3.7 s` + `~8.2 s`).

> **Note on idempotent output regeneration & Python floating-point summation:**
> Running `verify_kaarelson_note.py` deterministically regenerates `table_summary.json` and `data_coverage.json` in place, and running `verify_all.py` deterministically regenerates `data_hybrid.json` in place — byte-identically (SHA-256 stable across runs) under **Python 3.13.14**. Because Python 3.12 changed floating-point `sum()` summation order (compensated summation), runs on Python 3.11 vs. 3.13 can differ by at most `~1e-14` in floating-point JSON fields with zero effect on integer counts or rounded table entries. To also regenerate Table 6 (`data_unetwork.json` / `wyniki_unetwork.txt`) from scratch, run `python unetwork_test.py` (~5 s).

> **Note on deterministic primality certificates vs. fast sanity checks and ECM search:**
> All **deterministic** primality certificates (recursive Pocklington–Lehmer $N-1$ proofs and the self-contained Lucas $U$-sequence $N+1$ proof for $q_{215}$ via the odd prime $r_{117} \mid (q_{215}+1)$) reside in `factor_cm_disc.py` (`--verify-only`). The helper `is_prime` inside `verify_all.py` is a fast 25-base probabilistic Miller–Rabin sanity check accompanying its exact algebraic, embedding-degree, 3-isogeny, and 6-curve hybrid verifications. In full mode (without `--verify-only`), `factor_cm_disc.py` also re-runs the live SymPy ECM split of $\mathrm{rest}_2$; exact ECM timing and internal curve choices depend on the SymPy version (verified under **SymPy 1.14.0**), whereas the mathematical proof rests strictly on the deterministic product check and primality certificates in `--verify-only` mode.

To also re-execute the live integer factorizations (Pollard $p-1$ and SymPy ECM) of the 216-bit CM discriminant cofactor $\mathrm{rest}_2$ and the 182-bit $P-1$ cofactor from scratch (~20 seconds):

```bash
python factor_cm_disc.py
```

## File Inventory and Paper Mapping

### Verification Scripts

| File | Measured Runtime | Paper Sections / Tables Verified |
| :--- | ---: | :--- |
| `verify_kaarelson_note.py` | ~3.1 s | Sections 2–6, Tables 1–5: Burgess exponents, exact $\chi^2_1$ constants, exact `Fraction` checks of closed-form $R_{\mathrm{exact}}^{\mathrm{sym}}$ and Remark 4.2 marginals, extreme-value $M_N$ statistics at exact $N = (n - n_2)/2$ and exact powers of two $2^{10}\dots 2^{18}$, full-precision 68-curve spectrum aggregations from JSON (with hard assertions on all 4 checksums, deterministic Parseval lower bound on $M^2$, exact $R < 3.02$ count `66/68`, $p = 773$ tail peak, exact integer $n$, Hasse bounds, and FFT residuals), independent direct group-addition 68-curve coverage audit on both $[0, X-1]$ and $[1, X]$, Diem/Semaev $p = 31$ non-rational-lift example, brute-force check of Lemma 5.1, pair-level (960) and prime-clustered (154 distinct primes + 95% normal CI) regression checks, and Lemma 5.2 amplification. Deterministically regenerates `data_coverage.json` and `table_summary.json`. |
| `verify_all.py` | ~3.7 s | Section 5.2 (Table 7) & Appendix A: NIST P-256 algebraic parameter identities, exact products for $N \pm 1$, $P \pm 1$, $|\Delta_\pi|$, and quadratic twist $N' = P + 1 + T$, exact embedding degree $\operatorname{ord}_N(P) = (N-1)/3$, Vélu 3-isogeny homomorphism and order check (via certified primality of $N$ from `factor_cm_disc.py` + Hasse bound $2N > P + 1 + 2\sqrt{P}$), 6-curve matched/nearly-matched-range 3-isogeny hybrid control (18- to 20-bit primes, with per-curve breakdowns and coordinate-range sums, exporting `data_hybrid.json`), exact-$n$ finite-sample $R_{\mathrm{sym}}$ checks against `data_e2gap.json`, plus an auxiliary Eisenstein norm check $N = x^2 + xy + y^2$. Uses a 25-base probabilistic Miller–Rabin sanity check. |
| `factor_cm_disc.py` | ~8.2 s (`--verify-only`) / ~20 s (full) | Appendix A (Tables 8–9): Complete factorizations of $|\Delta_\pi|$, $P \pm 1$, $N \pm 1$, and $N'$, **deterministic** recursive Pocklington–Lehmer ($N-1$) and self-contained Lucas $U$-sequence ($N+1$, via odd $r_{117} \mid (q_{215}+1)$) primality certificates (alongside auxiliary `miller_rabin_64` and `sympy.isprime` checks) for every prime factor as well as $P$ and $N$, $0 < T < P$ ordinariness, $\operatorname{End}(E) = \mathbb{Z}[\pi] = \mathcal{O}_K$, Gauss genus theory, class-number Euler product, height-0 $\mathbb{F}_P$-rational $\ell$-isogeny volcanoes, and explicit division-polynomial / Vélu + Hasse order verification over $\mathbb{F}_P$ for $\ell \in \{2, 3, 5\}$. |

### Experiment Generators, Full-Precision JSON Datasets, and Archived Text Logs

All experiments use fixed deterministic PRNG seeds and store both full double-precision + exact-integer JSON datasets (consumed by `verify_kaarelson_note.py`) and UTF-8 human-readable logs:

| Generator Script | Full-Precision JSON | Human-Readable Log | Scope / Seed |
| :--- | :--- | :--- | :--- |
| `spectrum_test.py` | `data_spectrum.json` | `wyniki_spectrum.txt` | 44 nonsingular curves ($22$ with $a=-3$, $22$ generic), 12- to 18-bit primes ($p \in [2203, 255413]$), `SEED1=20261214`, `SEED2=31415926`; all 4 checksums (`ok_inj`, `parseval_ok`, `e2_ok`, exact integer `cs_ok`) + `R_ttw`, `loss_sup`, `Ctail2` + FFT residuals (Section 4, Tables 3–4). |
| `e2gap_test.py` | `data_e2gap.json` | `wyniki_e2gap.txt` | 24 fresh nonsingular curves ($12$ with $a=-3$, $12$ generic), 10- to 18-bit primes ($p \in [587, 143489]$), `SEED3=26122026`; all 4 checksums + `R_ttw`, `loss_sup`, `Ctail2` + FFT residuals (Sections 3–4, Tables 3–4). |
| `deficit_test.py` | `data_deficit.json` | `wyniki_deficit.txt` | Controlled $a=-3$ vs. generic study (all curves strictly nonsingular): A0 replica ($22+22$), fresh unpaired ($90+90$, `SEED_FR=14122026`), paired $(p, b)$ consistency check ($960$ pairs across 160 draws / 154 distinct primes logging both $d/\sqrt{X}$ and $d/X$ with pair-level and prime-clustered stats, `SEED_PR=26042026`), Chebyshev–Dickson identities (`SEED_B=43212026`), and 9 quadratic-character / Galois tests ($480$ curves, `SEED_C=27182026`) (Section 5.1, Table 5). |
| `unetwork_test.py` | `data_unetwork.json` | `wyniki_unetwork.txt` | 50 curves with $a=-3$ (10 per bit-length $12\dots 16$, $p \in [2153, 60913]$, `SEED=20261214`), $x$-base vs. Chebyshev–Dickson $u$-base density, overlap, domain ratios, and $3000$ uniform affine-point sum trials per curve (Section 5.2, Table 6). |
| *(generated)* | `data_coverage.json`, `data_hybrid.json`, `table_summary.json` | — | Direct 68-curve group-addition coverage rows (136 entries on $[0, X-1]$ and $[1, X]$, including Cauchy–Schwarz and integer-multiplicity bounds), 6-curve hybrid control summary (`verify_all.py`), and full-precision aggregate table/prose values deterministically regenerated by `verify_kaarelson_note.py`. |
