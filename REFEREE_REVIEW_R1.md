# Independent Cross-Family Adversarial Referee Review (Round 1)

- **Paper Title:** *Mixing Surplus and Gyroscopic Stabilization: Exact Thresholds for Budget-Balanced Evolutionary Control*
- **Author:** Ronak Patel (Avon Labs)
- **Audit Date (ET):** 2026-12-14 10:32 EST
- **Verdict: APPROVE**
- **Blockers: 0** (0 blockers)

---

## 1. Executive Summary

Every definition, quantifier, algebraic identity, theorem proof, worked example, citation, verification script, and compiled PDF page of the manuscript package was subjected to an adversarial line-by-line mathematical audit and an independent from-scratch verification suite (`verify_independent.py`).

- **Mathematical Soundness (5/5 Theorems Airtight):** All five main theorems (Theorem 1 Invariance Laws; Theorem 2 Mixing-Surplus Phase Boundary, Finite Triangular Spectral Optimizer, and Commutator Lyapunov Certificate; Theorem 3 Complete Three-Strategy Local-to-Global Classification and Critical-Surface Converse including the vanishing-row branch; Theorem 4 Exact Shahshahani Orbital Covariance Isotropy and First-Return Melnikov Law; Theorem 5 Networked Transfer Feasibility, Kirchhoff Cycle Space, Tree Rigidity, and Four-Cycle Obstruction) are rigorously proved with zero gaps, zero sign errors, and sharp converses.
- **Independent Verification Integrity:** `verify_primary.py` reproduced byte-for-byte against `primary.log` (`266` checks: `230` exact rational, `24` adverse controls, `12` numerical diagnostics). An independent pure-stdlib verifier (`verify_independent.py`) built from scratch via distinct computational methods (exact dual-number automatic differentiation over $\mathbb{Q}$, Bareiss fraction-free determinants, exact $LDL^{\mathsf T}$ positive-definiteness certificates, exact polynomial arithmetic in $\mathbb{Q}[\tau]$, Faddeev–LeVerrier characteristic polynomials, exact Routh–Hurwitz tables, Sturm real-root isolation, and 2-stage implicit Gauss–Legendre 4th-order symplectic integration with direct perturbed first-return checks) passed **375/375 checks** (`345` exact rational, `21` adversarial negative controls, `9` numerical/symplectic checks), extending coverage to $n = 6$ ($d = 5$), all three zero-row relabelings on the critical surface, and direct finite-$\eta$ Melnikov first-return convergence.
- **Literature & Citation Integrity:** All 19 bibliography entries were verified as real, accurately cited works with exact volumes, page ranges, and preprint identifiers (including Crauel–Damm–Ilchmann 2007, Lelièvre–Nier–Pavliotis 2013, Hofbauer–Sorin–Viossat 2009, Bomze 1995, Hofbauer 1981, Akin 1980, Shahshahani 1979, and Hao 2026 arXiv:2612.08600). Prior-art attribution in Section 2 and Scope/Limitations in Section 7 are transparent and appropriately bounded.
- **Typesetting & Public Hygiene:** All 10 pages of `Manuscript.pdf` were visually inspected via `pdftoppm` renders: zero overfull boxes, zero clipped equations or TikZ diagrams, crisp tables, and clean typography. Both `pdftotext Manuscript.pdf -` and full-text scans across all source and metadata files confirm zero internal operational markers, zero private paths, zero hostnames, zero IP addresses, and zero tool/model attribution strings.

---

## 2. Theorem-by-Theorem Mathematical Audit

### Theorem 1 (Invariance Laws, all $n \ge 2$)
- Verified equivalence between statewise strong budget balance $x^{\mathsf T} B x = 0$ on $\Delta$ and $B \in \mathfrak{so}(n)$ via vertices and edge midpoints.
- Verified exact preservation of welfare $W_M(x)$ and invasion quadratic forms $(y - p)^{\mathsf T} M (y - p)$, plus the careful qualification that ESS status is preserved among games placing $p$ (since an arbitrary skew transfer can move the rest point).
- Verified line-by-line the affine-chart calculation of $\operatorname{div}_\Omega F_M(x) = \sum_i x_i M_{ii} - w = -g(x)$ on $\mathcal X$ and $\operatorname{tr} J_M(p) = -g$ at rest; independently cross-checked for $n = 2, 3, 4, 5, 6$ via exact dual-number automatic differentiation over $\mathbb{Q}$.

### Theorem 2 (Phase Boundary and Spectral Optimum, all $n \ge 2$)
- Verified unique minimum-Frobenius-norm placement $B_0 = (v p^{\mathsf T} - p v^{\mathsf T})/(p^{\mathsf T} p)$ via orthogonality $\langle B_0, K \rangle_F = 2 v^{\mathsf T} K p / (p^{\mathsf T} p) = 0$ for every $K \in \mathfrak{so}(n)$ with $K p = 0$, and verified exhaustiveness of the tangent lift $K = D^{-1/2} U Z U^{\mathsf T} D^{-1/2}$.
- Verified the finite Givens equal-diagonalization formula $t = (-r + \sqrt{r^2 + (b-\mu)(\mu-a)})/(b-\mu)$ and the finite-gain triangular optimizer $Z_{ij} = R_{ij}$ ($i < j$), which makes $S + Z$ upper triangular with diagonal $\mu = -g/d$ and attains the exact spectral abscissa minimum in finite gain in every dimension $d \ge 1$.
- Verified all three block formulas of the commutator solution $Q K_0 - K_0 Q = -2R$ ($2\times 2$ diagonal blocks, $1\times 2$ odd-$d$ singleton blocks, and $2\times 2$ off-diagonal distinct-frequency blocks) and the non-asymptotic Lyapunov identity $P N + N^{\mathsf T} P - 2\mu P = (Q R + R Q)/\tau$ with strict margin $\alpha(N) < \mu + \varepsilon$ for $|\tau| \ge 1 + \|Q\| + \|Q R + R Q\|/(2\varepsilon)$. Independently certified via exact $LDL^{\mathsf T}$ and exact Routh–Hurwitz on the lifted full replicator Jacobian for $n = 2, 3, 4, 5, 6$ (including $n = 6, d = 5$, exercising all block interaction types simultaneously).
- Verified the $n = 2$ vs. $n \ge 3$ open-cone non-ESS dichotomy and the Liouville volume-monotonicity compactness argument excluding asymptotic stability whenever $g(x) \le 0$ on a neighborhood of $p$ (while correctly permitting Lyapunov-stable centers).

### Theorem 3 (Planar Classification, $n = 3$)
- Verified orientation $\det[U, q] = 1$, identity $u^{\mathsf T} K(q) v = \det[u, v, q]$, and the exact three-line proof of $\det M' = \frac{g}{r}\det J = g[\frac{\det S}{r} + (\frac{k_0}{\sqrt r} + \tau)^2]$. Independently verified identically as polynomials in $\mathbb{Q}[\tau]$ for both uniform and asymmetric non-symmetric games.
- Verified the two explicit global thresholds $\tau_{\rm glob}^\pm$ for both cyclic orientations, positive leading coefficients of $\det M'$ ($g > 0$) and $N_i$ ($p_1 p_2 + p_2 p_3 + p_3 p_1 > 0$), and Sturm real-root isolation in the tails.
- Verified the projective diffeomorphism $y_i = (x_i/c_i)/Z(x)$, transformed payoff $\widetilde M = M' D_c$ with $\widetilde M + \widetilde M^{\mathsf T} = \mathbf{1}\mathbf{1}^{\mathsf T} - I$, direct original-time multiplier $\dot y = Z(x) F_{\widetilde M}(y)$, and exact Lyapunov descent $\dot V = -\frac{1}{2} Z(x) \|y - y^*\|^2 < 0$ on $\mathcal X \setminus \{p\}$ via exact dual-number differentiation.
- Verified the complete critical surface ($g = 0$) classification $M' = D_\alpha K(p)$ with $\det J = r \sum_i p_i \prod_{j \ne i} \alpha_j$:
  - Saddle ($\det J < 0$), equilibrium line segment ($\det J = 0$), and nonlinear center ($\det J > 0$).
  - Confirmed both positive-determinant branches: all $\alpha_i \ne 0$ (via $H_\alpha = \sum_i p_i b_i \log x_i - s \log |\ell|$ with $s \ne 0$, covering both $s > 0$ and $s < 0$) AND the vanishing-row branch $\alpha_k = 0$ with the other two entries sharing a nonzero sign (via $H_0 = \sum_{j \ne k} b_j [p_j \log(x_j/x_k) - p_k x_j/x_k]$).
  - Independently confirmed $\dot H = 0$, vanishing gradient at $p$, and exact affine Hessian determinant $\det(\operatorname{Hess}_{\rm aff} H) \cdot \det J = 1$ across all cases and all three zero-row relabelings $k \in \{1, 2, 3\}$.

### Theorem 4 (Orbit Averages and First Return, $n = 3$)
- Verified strict convexity and boundary divergence of $h(x) = \sum_i p_i \log(p_i/x_i)$, finite period $T(h)$, mean identity $\langle x \rangle = p$, second-moment stationarity $p_3 m_{12} = p_2 m_{13} = p_1 m_{23}$, exact Shahshahani covariance isotropy $\langle (x - p)(x - p)^{\mathsf T} \rangle = c(h)(D - p p^{\mathsf T})$ with $0 < c(h) < 1$, and perturbed first-return variation $\Delta h = -\eta T(h) c(h) g + O(\eta^2)$.
- Independently verified via 2-stage implicit Gauss–Legendre 4th-order symplectic integration across three targets (including extreme asymmetric $p = (0.08, 0.19, 0.73)$) with orbit/covariance errors $1.47\times 10^{-15}$ to $6.54\times 10^{-13}$ and direct finite-$\eta$ centered first-return relative errors $2.97\times 10^{-8}$ to $1.41\times 10^{-6}$.

### Theorem 5 (Restricted Trading Networks, all $n \ge 2$)
- Verified component balance feasibility $\sum_{i \in C} p_i v_i = 0$ and Kirchhoff circulation isomorphism $\{B \in \mathfrak{so}(G) : B p = 0\} \cong Z_1(G; \mathbb{R})$ of dimension $|E(G)| - n + c(G)$ via exact $\mathbb{Q}$-rank/nullity across 8 graph topologies.
- Cross-checked every rational entry of the $n = 3$ path-vs-triangle table ($\tau \in \{0, 6, 9, 24, -24\}$), including the boundary edge rest point $(3/8, 0, 5/8)$ coexisting with interior global asymptotic stability at $\tau = 9$ and the negative-surplus interior region near $(1/2, 1/2, 0)$.
- Verified the $n = 4$ square ($C_4$) counterexample: constant expanding eigenvalue $\lambda = +1$ along $u = (1, -1, 1, -1)^{\mathsf T}$ for all gains $\tau$, and exact Hurwitz stabilization upon adding chord $13$ with $B = 8 C_{123}$ yielding characteristic polynomial $\lambda^3 + 3\lambda^2 + 12\lambda + 8$.

---

## 3. Verification Summary

| Suite | Exact Checks | Adversarial Controls | Numerical Diagnostics | Total | Status |
|---|---:|---:|---:|---:|---|
| `verify_primary.py` (reproduced) | 230 | 24 | 12 | 266 | PASS |
| `verify_independent.py` (from scratch) | 345 | 21 | 9 | 375 | PASS |
| **Combined** | **575** | **45** | **21** | **641** | **PASS** |

---

## 4. Non-Blocking Packaging Notes

1. Exclude temporary workspace artifacts (`.build/`, `.referee_pages/`, `CHARTER.md`) when staging the clean public release bundle.
2. Include `verify_independent.py` and `independent.log` alongside `verify_primary.py` and `primary.log` in the sealed release bundle, note `verify_independent.py` in `README.md`, and regenerate `SHA256SUMS.txt` covering all staged files.

---

## 5. Final Verdict

**Verdict: APPROVE** — **0 blockers**. The proofs, independent algebraic/symplectic certificates, prior-art comparison, scope limitations, visual presentation, and public hygiene are all publication-ready.
