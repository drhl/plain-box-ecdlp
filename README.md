# Reproducibility Package — Plain-Box Additive Energy in Elliptic-Curve Index Calculus

Standalone Python verification scripts, fixed-seed experiment generators, full-precision JSON datasets, archived experiment logs, and deterministic NIST P-256 arithmetic certification code accompanying the paper:

> *Plain-Box Additive Energy in Elliptic-Curve Index Calculus: Parseval Erratum, Symmetric Fourth Moments, and Certified NIST P-256 Arithmetic*  
> Michał Glet and Kamil Kaczyński (Military University of Technology)

## Repository Contents

All research artifacts reside in [`code/`](code/) (see [`code/README.md`](code/README.md) for the full file-to-table mapping, deterministic PRNG seeds, and idempotency notes):

- **Environment specification:**
  - `code/requirements.txt` — Pinned reproduction environment (`numpy==2.5.1`, `sympy==1.14.0`, requiring Python 3.12+; verified on Python 3.13.14). All 7 scripts are syntax-compatible with Python 3.10+ using compatible NumPy/SymPy releases.
- **Verification & certification scripts (all English output, zero network access):**
  - `code/verify_kaarelson_note.py` — Verifies Sections 2–6 and Tables 1–5 from full-precision JSON datasets (68/68 curves, exact group orders, all 4 checksums, FFT residuals, exact `Fraction` checks, Lemma 5.1 brute force, pair-level and 154-prime clustered statistics with 95% CI, $p=31$ Semaev/Diem non-rational-lift example, and direct group-addition coverage audit on both $[0, X-1]$ and $[1, X]$, including the $1/3$ Cauchy–Schwarz and $3/8$ integer-multiplicity bounds). Deterministically regenerates `code/table_summary.json` and `code/data_coverage.json` byte-for-byte identically under Python 3.13.14.
  - `code/verify_all.py` — Cross-checks NIST P-256 algebraic identities, embedding degree $\operatorname{ord}_N(P) = (N-1)/3$, Vélu 3-isogeny homomorphism and Hasse order proof, auxiliary Eisenstein norm check, exact-order $R_{\mathrm{pred}}$ baselines, and the 6-curve matched/nearly-matched coordinate-range 3-isogeny hybrid control (Table 7, exporting `code/data_hybrid.json`).
  - `code/factor_cm_disc.py` — Independently re-certifies SafeCurves Pocklington–Lehmer ($N-1$) certificates for $|\Delta_\pi|$, $P-1$, $N-1$, $N'$, $P$, and $N$, and provides independently verifiable deterministic certificates for the complete factorizations of $P+1$ (factorization recorded by Costello) and $N+1$ (including a self-contained Lucas $U$-sequence / Frobenius proof for $q_{215} \mid (N+1)$ via odd $r_{117}$), together with $\operatorname{End}(E) = \mathbb{Z}[\pi] = \mathcal{O}_K$, minimum non-scalar endomorphism degree $\approx 0.982826\,P$, $\operatorname{Cl}(\mathcal{O}_K)[2] \cong (\mathbb{Z}/2\mathbb{Z})^4$, and explicit $\ell \in \{2, 3, 5\}$ height-0 $\mathbb{F}_P$-isogeny volcano checks (Appendix A, Tables 8–9).
- **Fixed-seed experiment generators:**
  - `code/spectrum_test.py` — Generates `code/data_spectrum.json` and `code/wyniki_spectrum.txt` (44 curves, 12–18-bit primes).
  - `code/e2gap_test.py` — Generates `code/data_e2gap.json` and `code/wyniki_e2gap.txt` (24 curves, 10–18-bit primes).
  - `code/deficit_test.py` — Generates `code/data_deficit.json` and `code/wyniki_deficit.txt` (controlled $a=-3$ consistency study, 960 pairs across 154 distinct primes / 160 draws, plus Part C character tests).
  - `code/unetwork_test.py` — Generates `code/data_unetwork.json` and `code/wyniki_unetwork.txt` (50 curves comparing $x$-bases against Chebyshev–Dickson $u$-bases, Table 6).
- **Archived full-precision datasets and logs:**
  - `code/data_spectrum.json`, `code/data_e2gap.json`, `code/data_deficit.json`, `code/data_unetwork.json`, `code/data_coverage.json`, `code/data_hybrid.json`, `code/table_summary.json`
  - `code/wyniki_spectrum.txt`, `code/wyniki_e2gap.txt`, `code/wyniki_deficit.txt`, `code/wyniki_unetwork.txt`

## Quick Verification (~15 seconds total)

Requirements: Python 3.10+ with `numpy` and `sympy` (pinned `pip install -r code/requirements.txt` requires Python 3.12+; verified on Python 3.13.14). No network access is required.

```bash
cd code
python verify_kaarelson_note.py
python verify_all.py
python factor_cm_disc.py --verify-only
```

To also re-execute the live factorizations (Pollard $p-1$ and SymPy ECM) of the 216-bit CM discriminant remainder and 182-bit $P-1$ remainder from scratch (~20 seconds; note that all proofs rest strictly on the deterministic certificates, not on search reproducibility across SymPy versions):

```bash
cd code
python factor_cm_disc.py
```

## Regenerating All Datasets from Scratch

To regenerate all raw experimental datasets and logs from scratch using the fixed deterministic PRNG seeds (including `unetwork_test.py` for Table 6):

```bash
cd code
python spectrum_test.py
python e2gap_test.py
python deficit_test.py
python unetwork_test.py
python verify_kaarelson_note.py
python verify_all.py
```

## License

Released under the [MIT License](LICENSE).
