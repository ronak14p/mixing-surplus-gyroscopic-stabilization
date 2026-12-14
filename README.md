# Mixing Surplus and Gyroscopic Stabilization

**Exact Thresholds for Budget-Balanced Evolutionary Control**  
Ronak Patel, Avon Labs

[Read the preprint](Manuscript.pdf) or inspect the [LaTeX source](manuscript.tex).

The paper studies linear pairwise transfers in continuous-time replicator dynamics. The planner fixes an interior target and must preserve aggregate payoff at every state.

1. Skew transfers preserve welfare, the quadratic ESS test at a placed target, log-ratio divergence and equilibrium trace.
2. Positive mixing surplus characterizes exponential stabilizability. The trace bound is attained with a finite transfer.
3. For three strategies the same criterion characterizes interior global asymptotic stabilizability. The paper gives two sufficient gain thresholds and resolves the critical center case including a vanishing row.
4. Pure cyclic orbits have an exact time covariance and first-return drift coefficient.
5. Component balances determine graph feasibility. A path and a square demonstrate distinct obstructions to stabilization.

## Reproduce the checks

From the directory containing these files, with Python 3.8 or later and no extra packages, run

```sh
python3 verify_primary.py
python3 verify_independent.py
```

The primary suite (`verify_primary.py`) runs 266 checks (230 exact rational, 24 adverse controls, 12 numerical diagnostics; reference output in [primary.log](primary.log)). The independent verification suite (`verify_independent.py`) uses distinct computational paths (exact dual-number automatic differentiation, Bareiss determinants, $LDL^T$ certificates, exact polynomial arithmetic in $\mathbb{Q}[\tau]$, Faddeev–LeVerrier characteristic polynomials, Routh–Hurwitz tables, Sturm root isolation, and 2-stage implicit Gauss–Legendre 4th-order symplectic integration with direct finite-$\eta$ Melnikov checks) and runs 375 checks (345 exact rational, 21 adversarial controls, 9 numerical diagnostics; reference output in [independent.log](independent.log)). Both programs exit non-zero on any failure. Floating-point errors can vary slightly between systems. The rational certificates cover finite instances. The general results rely on the proofs.

To rebuild the paper using Tectonic 0.15.0 with its standard bundle, run

```sh
tectonic --keep-logs manuscript.tex
mv manuscript.pdf Manuscript.pdf
```

The release build used cached resources and isolated system font configuration. On systems with incompatible Fontconfig rules, use a clean build environment. PDF timestamps may differ. Verify the distributed files before rebuilding with

```sh
sha256sum -c SHA256SUMS.txt
```

[Deposit metadata](zenodo-metadata.json) describes the manuscript. The manuscript and figures are licensed under CC BY 4.0. The verification code and data are under the MIT License. See [LICENSE](LICENSE).
