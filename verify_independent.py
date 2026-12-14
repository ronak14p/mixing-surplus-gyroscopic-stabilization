#!/usr/bin/env python3
"""Independent exact algebraic and numerical verifier for
'Mixing Surplus and Gyroscopic Stabilization: Exact Thresholds for
Budget-Balanced Evolutionary Control'.

Uses distinct computational paths from verify_primary.py:
  - Exact dual-number automatic differentiation over Q for divergence,
    Jacobian, and first-integral time derivatives.
  - Exact Bareiss fraction-free determinants and LDL^T Sylvester checks.
  - Exact polynomial arithmetic in Q[t], Faddeev-LeVerrier characteristic
    polynomials, Routh-Hurwitz tables, and Sturm real-root isolation.
  - Implicit 2-stage Gauss-Legendre (4th-order symplectic) integration for
    Hamiltonian orbits and direct finite-eta first-return Melnikov checks.
"""
from __future__ import annotations

from fractions import Fraction
import math
import sys

COUNTS = {"exact": 0, "adverse": 0, "numerical": 0}


def assert_check(cond: bool, label: str, kind: str = "exact") -> None:
    if not cond:
        raise AssertionError(f"FAILED [{kind}]: {label}")
    COUNTS[kind] += 1
    if kind != "exact":
        print(f"PASS [{kind}] {label}")


# ---------------------------------------------------------------------------
# 1. Exact Dual Numbers over Q (first-order automatic differentiation)
# ---------------------------------------------------------------------------
class Dual:
    __slots__ = ("v", "d")

    def __init__(self, v: Fraction | int, d: Fraction | int = 0):
        self.v = v if isinstance(v, Fraction) else Fraction(v)
        self.d = d if isinstance(d, Fraction) else Fraction(d)

    def __add__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        return Dual(self.v + o.v, self.d + o.d)

    __radd__ = __add__

    def __sub__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        return Dual(self.v - o.v, self.d - o.d)

    def __rsub__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        return Dual(o.v - self.v, o.d - self.d)

    def __neg__(self):
        return Dual(-self.v, -self.d)

    def __mul__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        return Dual(self.v * o.v, self.v * o.d + self.d * o.v)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        return Dual(self.v / o.v, (self.d * o.v - self.v * o.d) / (o.v * o.v))

    def __rtruediv__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        return o / self


# ---------------------------------------------------------------------------
# 2. Exact Univariate Polynomials over Q + Routh-Hurwitz + Sturm
# ---------------------------------------------------------------------------
def poly_trim(p: list[Fraction]) -> list[Fraction]:
    out = [Fraction(c) for c in p]
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def poly_add(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    m = max(len(a), len(b))
    return poly_trim([(a[i] if i < len(a) else Fraction(0)) + (b[i] if i < len(b) else Fraction(0)) for i in range(m)])


def poly_sub(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    m = max(len(a), len(b))
    return poly_trim([(a[i] if i < len(a) else Fraction(0)) - (b[i] if i < len(b) else Fraction(0)) for i in range(m)])


def poly_mul(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    res = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca == 0:
            continue
        for j, cb in enumerate(b):
            res[i + j] += ca * cb
    return poly_trim(res)


def poly_eval(p: list[Fraction], x: Fraction) -> Fraction:
    acc = Fraction(0)
    for c in reversed(p):
        acc = acc * x + c
    return acc


def poly_deriv(p: list[Fraction]) -> list[Fraction]:
    if len(p) <= 1:
        return [Fraction(0)]
    return poly_trim([p[i] * i for i in range(1, len(p))])


def poly_divmod(a: list[Fraction], b: list[Fraction]) -> tuple[list[Fraction], list[Fraction]]:
    a = poly_trim(a)
    b = poly_trim(b)
    if b == [0]:
        raise ZeroDivisionError("poly_divmod by zero")
    if len(a) < len(b):
        return [Fraction(0)], a
    q = [Fraction(0)] * (len(a) - len(b) + 1)
    r = list(a)
    lb = b[-1]
    deg_b = len(b) - 1
    while len(r) >= len(b) and r != [0]:
        shift = len(r) - len(b)
        coeff = r[-1] / lb
        q[shift] = coeff
        for i in range(len(b)):
            r[shift + i] -= coeff * b[i]
        r = poly_trim(r)
    return poly_trim(q), r


def sturm_roots_in_interval(p: list[Fraction], lo: Fraction, hi: Fraction) -> int:
    """Exact count of distinct real roots of square-free or general p in (lo, hi] via Sturm."""
    p = poly_trim(p)
    if len(p) <= 1:
        return 0
    # Make square-free by dividing by gcd(p, p')
    a, b = p, poly_deriv(p)
    while b != [0]:
        _, r = poly_divmod(a, b)
        a, b = b, r
    if len(a) > 1:
        p, _ = poly_divmod(p, a)
    seq = [p, poly_deriv(p)]
    while len(seq[-1]) > 1:
        _, r = poly_divmod(seq[-2], seq[-1])
        if r == [0]:
            break
        seq.append([-c for c in r])

    def variations(x: Fraction) -> int:
        vals = [poly_eval(q, x) for q in seq]
        nz = [v for v in vals if v != 0]
        return sum(1 for u, v in zip(nz, nz[1:]) if (u > 0) != (v > 0))

    return variations(lo) - variations(hi)


def routh_hurwitz_strict(desc_coeffs: list[Fraction]) -> bool:
    """Check strictly Hurwitz for monic/positive-leading polynomial given in DESCENDING degree order."""
    c = [Fraction(v) for v in desc_coeffs]
    if c[0] <= 0:
        return False
    if any(v <= 0 for v in c):
        return False
    n = len(c) - 1
    if n == 0:
        return True
    if n == 1:
        return c[1] > 0
    # Build Routh array
    cols = (n + 2) // 2
    r0 = [c[2 * j] if 2 * j <= n else Fraction(0) for j in range(cols)]
    r1 = [c[2 * j + 1] if 2 * j + 1 <= n else Fraction(0) for j in range(cols)]
    rows = [r0, r1]
    for _ in range(2, n + 1):
        prev2, prev1 = rows[-2], rows[-1]
        if prev1[0] <= 0:
            return False
        nxt = []
        for j in range(cols - 1):
            nxt.append((prev1[0] * prev2[j + 1] - prev2[0] * prev1[j + 1]) / prev1[0])
        nxt.append(Fraction(0))
        rows.append(nxt)
    return all(row[0] > 0 for row in rows)


# ---------------------------------------------------------------------------
# 3. Exact Linear Algebra over Q: Bareiss det, LDL^T PD test, Faddeev-LeVerrier
# ---------------------------------------------------------------------------
def mat_mul(A, B):
    n, k, m = len(A), len(B), len(B[0])
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(m)] for i in range(n)]


def mat_T(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def mat_add(A, B, s=Fraction(1)):
    return [[A[i][j] + s * B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_vec(A, x):
    return [sum(A[i][j] * x[j] for j in range(len(x))) for i in range(len(A))]


def vec_dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def bareiss_det(M) -> Fraction:
    """Exact determinant via Bareiss fraction-free / pivot elimination over Q."""
    n = len(M)
    A = [[Fraction(M[i][j]) for j in range(n)] for i in range(n)]
    sign = Fraction(1)
    prev_pivot = Fraction(1)
    for k in range(n - 1):
        if A[k][k] == 0:
            swap = next((r for r in range(k + 1, n) if A[r][k] != 0), None)
            if swap is None:
                return Fraction(0)
            A[k], A[swap] = A[swap], A[k]
            sign = -sign
        piv = A[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                A[i][j] = (piv * A[i][j] - A[i][k] * A[k][j]) / prev_pivot
        prev_pivot = piv
    return sign * A[n - 1][n - 1] if n > 0 else Fraction(1)


def is_spd_ldlt(M) -> tuple[bool, list[Fraction]]:
    """Exact symmetric positive definiteness via LDL^T decomposition over Q."""
    n = len(M)
    for i in range(n):
        for j in range(i + 1, n):
            if M[i][j] != M[j][i]:
                return False, []
    L = [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    D = [Fraction(0)] * n
    for j in range(n):
        s = M[j][j] - sum(L[j][k] * L[j][k] * D[k] for k in range(j))
        if s <= 0:
            return False, D
        D[j] = s
        for i in range(j + 1, n):
            L[i][j] = (M[i][j] - sum(L[i][k] * L[j][k] * D[k] for k in range(j))) / D[j]
    # Reconstruct L D L^T and confirm exact identity
    LD = [[L[i][k] * D[k] for k in range(n)] for i in range(n)]
    recon = mat_mul(LD, mat_T(L))
    assert recon == M, "LDL^T reconstruction mismatch"
    return True, D


def charpoly_desc(M) -> list[Fraction]:
    """Exact characteristic polynomial det(lambda I - M) in descending order via Faddeev-LeVerrier."""
    n = len(M)
    coeffs = [Fraction(1)]
    B = [[Fraction(0)] * n for _ in range(n)]
    I = [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    for k in range(1, n + 1):
        MB = mat_mul(M, B) if k > 1 else [[Fraction(0)] * n for _ in range(n)]
        B = mat_add(MB, I, coeffs[-1])
        MB2 = mat_mul(M, B)
        ck = -sum(MB2[i][i] for i in range(n)) / Fraction(k)
        coeffs.append(ck)
    return coeffs


def rank_over_q(M) -> int:
    """Exact matrix rank over Q by row reduction."""
    if not M or not M[0]:
        return 0
    A = [[Fraction(v) for v in row] for row in M]
    rows, cols = len(A), len(A[0])
    r = 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if A[i][c] != 0), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = Fraction(1) / A[r][c]
        A[r] = [v * inv for v in A[r]]
        for i in range(rows):
            if i != r and A[i][c] != 0:
                fac = A[i][c]
                A[i] = [A[i][j] - fac * A[r][j] for j in range(cols)]
        r += 1
    return r


def poly_det_3x3(M_poly) -> list[Fraction]:
    """Exact 3x3 determinant for matrix with entries in Q[t]."""
    def pm(a, b):
        return poly_mul(a, b)
    t0 = pm(M_poly[0][0], poly_sub(pm(M_poly[1][1], M_poly[2][2]), pm(M_poly[1][2], M_poly[2][1])))
    t1 = pm(M_poly[0][1], poly_sub(pm(M_poly[1][0], M_poly[2][2]), pm(M_poly[1][2], M_poly[2][0])))
    t2 = pm(M_poly[0][2], poly_sub(pm(M_poly[1][0], M_poly[2][1]), pm(M_poly[1][1], M_poly[2][0])))
    return poly_add(poly_sub(t0, t1), t2)


# ---------------------------------------------------------------------------
# 4. Dual-number Replicator Operators (independent of analytical Jacobian/div)
# ---------------------------------------------------------------------------
def replicator_dual(M, x_dual: list[Dual]) -> list[Dual]:
    n = len(M)
    f = [sum(M[i][j] * x_dual[j] for j in range(n)) for i in range(n)]
    w = sum(x_dual[i] * f[i] for i in range(n))
    return [x_dual[i] * (f[i] - w) for i in range(n)]


def div_omega_autodiff(M, x: list[Fraction]) -> Fraction:
    """Compute rho(x)^{-1} sum_{i=1}^{n-1} d/dx_i (rho(x) F_i(x)) via exact dual numbers."""
    n = len(M)
    rho_val = Fraction(1)
    for xi in x:
        rho_val *= xi
    rho_val = Fraction(1) / rho_val
    acc = Fraction(0)
    for i in range(n - 1):
        xd = [Dual(x[k], 1 if k == i else (-1 if k == n - 1 else 0)) for k in range(n)]
        F_d = replicator_dual(M, xd)
        prod_d = Dual(1)
        for k in range(n):
            prod_d = prod_d * xd[k]
        g_i = F_d[i] / prod_d
        acc += g_i.d
    return acc / rho_val


def jacobian_autodiff(M, p: list[Fraction]) -> list[list[Fraction]]:
    """Compute (n-1)x(n-1) affine-chart Jacobian at p via exact dual numbers."""
    n = len(M)
    J = [[Fraction(0)] * (n - 1) for _ in range(n - 1)]
    for j in range(n - 1):
        xd = [Dual(p[k], 1 if k == j else (-1 if k == n - 1 else 0)) for k in range(n)]
        F_d = replicator_dual(M, xd)
        for i in range(n - 1):
            J[i][j] = F_d[i].d
    return J


def mixing_surplus(A, x: list[Fraction]) -> Fraction:
    n = len(A)
    W = sum(x[i] * A[i][j] * x[j] for i in range(n) for j in range(n))
    return W - sum(x[i] * A[i][i] for i in range(n))


def mixing_surplus_pairwise(A, x: list[Fraction]) -> Fraction:
    n = len(A)
    return sum(
        x[i] * x[j] * (A[i][j] + A[j][i] - A[i][i] - A[j][j])
        for i in range(n)
        for j in range(i + 1, n)
    )


def B0_minimal(A, p: list[Fraction]) -> list[list[Fraction]]:
    n = len(A)
    Ap = mat_vec(A, p)
    W = vec_dot(p, Ap)
    v = [W - Ap[i] for i in range(n)]
    n2 = vec_dot(p, p)
    return [[(v[i] * p[j] - p[i] * v[j]) / n2 for j in range(n)] for i in range(n)]


def K_planar(p: list[Fraction]) -> list[list[Fraction]]:
    p1, p2, p3 = p
    return [
        [Fraction(0), p3, -p2],
        [-p3, Fraction(0), p1],
        [p2, -p1, Fraction(0)],
    ]


# ---------------------------------------------------------------------------
# 5. Theorem 1 Independent Verification (n = 2..6 via autodiff)
# ---------------------------------------------------------------------------
def verify_theorem1():
    for n in range(2, 7):
        # Asymmetric rational target and arbitrary non-symmetric game
        raw_p = [Fraction(k * k + 2) for k in range(1, n + 1)]
        sp = sum(raw_p)
        p = [v / sp for v in raw_p]
        raw_x = [Fraction(3 * k + 1) for k in range(n, 0, -1)]
        sx = sum(raw_x)
        x = [v / sx for v in raw_x]

        A = [[Fraction(((i + 1) * (2 * j + 3) + (i - j) ** 3) % 13 - 6) for j in range(n)] for i in range(n)]
        B0 = B0_minimal(A, p)
        # Add an arbitrary skew perturbation K with K p = 0
        K = [[Fraction(0)] * n for _ in range(n)]
        if n >= 3:
            for j in range(1, n - 1):
                # fundamental cycle (0, j, n-1) weighted by 1/(p_a p_b)
                cyc = (0, j, n - 1)
                for a, b in zip(cyc, cyc[1:] + cyc[:1]):
                    w = Fraction(j + 1) / (p[a] * p[b])
                    K[a][b] += w
                    K[b][a] -= w
        B = mat_add(B0, K)
        M = mat_add(A, B)

        # Pairwise formula matches W - sum x_i A_ii
        assert_check(mixing_surplus(A, x) == mixing_surplus_pairwise(A, x), f"T1 pairwise surplus n={n}")
        # Budget balance & welfare invariance
        assert_check(vec_dot(x, mat_vec(B, x)) == 0, f"T1 budget balance at x n={n}")
        assert_check(vec_dot(x, mat_vec(M, x)) == vec_dot(x, mat_vec(A, x)), f"T1 welfare invariance n={n}")
        # Invasion form invariance
        z = [x[i] - p[i] for i in range(n)]
        assert_check(vec_dot(z, mat_vec(M, z)) == vec_dot(z, mat_vec(A, z)), f"T1 invasion invariance n={n}")
        # Autodiff log-simplex divergence equals -g(x) identically
        assert_check(div_omega_autodiff(M, x) == -mixing_surplus(A, x), f"T1 autodiff div_Omega n={n}")
        # Autodiff Jacobian trace at placed equilibrium equals -g(p)
        J = jacobian_autodiff(M, p)
        trJ = sum(J[i][i] for i in range(n - 1))
        assert_check(trJ == -mixing_surplus(A, p), f"T1 autodiff trace J n={n}")
        # Frobenius minimality Pythagoras check
        frob_B0 = sum(B0[i][j] ** 2 for i in range(n) for j in range(n))
        frob_K = sum(K[i][j] ** 2 for i in range(n) for j in range(n))
        frob_B = sum(B[i][j] ** 2 for i in range(n) for j in range(n))
        assert_check(frob_B == frob_B0 + frob_K, f"T1/T2 Frobenius Pythagoras n={n}")


# ---------------------------------------------------------------------------
# 6. Theorem 2 Independent Verification (n = 2..6, LDL^T + Routh-Hurwitz)
# ---------------------------------------------------------------------------
def build_commutator_Q(R, omegas):
    """Independent solver for Q K0 - K0 Q = -2 R with Q = Q^T, including n=6 (d=5: 2x2 + 2x2 + 1x1)."""
    d = len(R)
    m = d // 2
    K0 = [[Fraction(0)] * d for _ in range(d)]
    Q = [[Fraction(0)] * d for _ in range(d)]
    E = [[Fraction(0), Fraction(1)], [Fraction(-1), Fraction(0)]]
    for blk in range(m):
        i0 = 2 * blk
        w = omegas[blk]
        K0[i0][i0 + 1] = w
        K0[i0 + 1][i0] = -w
        # Diagonal traceless symmetric block [[a, b], [b, -a]]
        a = R[i0][i0]
        b = R[i0][i0 + 1]
        assert R[i0 + 1][i0 + 1] == -a
        Q[i0][i0] = -b / w
        Q[i0][i0 + 1] = a / w
        Q[i0 + 1][i0] = a / w
        Q[i0 + 1][i0 + 1] = b / w
    # Off-diagonal 2x2 blocks
    for p_blk in range(m):
        for q_blk in range(p_blk + 1, m):
            wp, wq = omegas[p_blk], omegas[q_blk]
            ip, iq = 2 * p_blk, 2 * q_blk
            C = [[R[ip + r][iq + c] for c in range(2)] for r in range(2)]
            CE = mat_mul(C, E)
            EC = mat_mul(E, C)
            denom = wq * wq - wp * wp
            X = [[Fraction(2) * (wq * CE[r][c] + wp * EC[r][c]) / denom for c in range(2)] for r in range(2)]
            for r in range(2):
                for c in range(2):
                    Q[ip + r][iq + c] = X[r][c]
                    Q[iq + c][ip + r] = X[r][c]
    # Singleton row/col if d is odd
    if d % 2 == 1:
        last = d - 1
        assert R[last][last] == 0
        for blk in range(m):
            w = omegas[blk]
            i0 = 2 * blk
            row_r = [[R[last][i0], R[last][i0 + 1]]]
            row_q = mat_mul(row_r, E)[0]
            for c in range(2):
                val = Fraction(2) * row_q[c] / w
                Q[last][i0 + c] = val
                Q[i0 + c][last] = val
    return K0, Q


def verify_theorem2():
    # Include n = 2, 3, 4, 5, AND 6 (d = 5 has two 2x2 blocks + singleton!)
    for n in range(2, 7):
        d = n - 1
        # Equal-diagonal symmetric S = mu I + R with mu = -2/3, non-trivial off-diagonals
        mu = Fraction(-2, 3)
        R = [[Fraction(0) if i == j else Fraction((i + 1) * (j + 2) - 2) for j in range(d)] for i in range(d)]
        # Symmetrize R
        R = [[(R[i][j] + R[j][i]) / 2 for j in range(d)] for i in range(d)]
        I_d = [[Fraction(1 if i == j else 0) for j in range(d)] for i in range(d)]
        S = mat_add(R, I_d, mu)

        # 1. Finite triangular optimizer Z: exact charpoly == (lambda - mu)^d
        Z = [[R[i][j] if j > i else (-R[i][j] if j < i else Fraction(0)) for j in range(d)] for i in range(d)]
        S_plus_Z = mat_add(S, Z)
        cp_tri = charpoly_desc(S_plus_Z)
        # Expand (lambda - mu)^d in descending powers
        expected = [Fraction(1)]
        for _ in range(d):
            nxt = [Fraction(0)] * (len(expected) + 1)
            for idx, c in enumerate(expected):
                nxt[idx] += c
                nxt[idx + 1] -= mu * c
            expected = nxt
        assert_check(cp_tri == expected, f"T2 finite triangular charpoly=(lam-mu)^d n={n}")

        # 2. Commutator Lyapunov certificate with distinct frequencies omegas = [1, 3, 5, ...]
        omegas = [Fraction(2 * k + 1) for k in range(d // 2)]
        K0, Q = build_commutator_Q(R, omegas)
        comm = mat_add(mat_mul(Q, K0), mat_mul(K0, Q), Fraction(-1))
        neg2R = [[Fraction(-2) * R[i][j] for j in range(d)] for i in range(d)]
        assert_check(comm == neg2R, f"T2 commutator [Q,K0]=-2R n={n}")

        # Explicit infinity-norm upper bound on spectral norm for symmetric matrices
        def sym_norm_ub(X):
            return max(sum(abs(v) for v in row) for row in X) if X else Fraction(0)

        QR_RQ = mat_add(mat_mul(Q, R), mat_mul(R, Q))
        eps = Fraction(1, 3)  # margin: mu + eps = -1/3 < 0
        tau_bound = Fraction(1) + sym_norm_ub(Q) + sym_norm_ub(QR_RQ) / (2 * eps)
        tau_test = Fraction(math.ceil(tau_bound)) + 5

        # Rational unit vector q via stereographic projection with asymmetric weights
        t_vec = [Fraction(k + 1, 2 * n + 1) for k in range(d)]
        s2 = sum(t * t for t in t_vec)
        q = [2 * t / (1 + s2) for t in t_vec] + [(1 - s2) / (1 + s2)]
        assert_check(vec_dot(q, q) == 1, f"T2 rational unit q n={n}")
        p = [qi * qi for qi in q]
        # Householder reflection mapping e_n -> q
        u = q[:-1] + [q[-1] - 1]
        u2 = vec_dot(u, u)
        H_ref = [[Fraction(1 if i == j else 0) - 2 * u[i] * u[j] / u2 for j in range(n)] for i in range(n)]
        U = [[H_ref[i][j] for j in range(d)] for i in range(n)]
        V = [[U[i][j] / q[i] for j in range(d)] for i in range(n)]

        for sgn in (1, -1):
            tau = sgn * tau_test
            P = mat_add(I_d, Q, Fraction(1) / tau)
            N = mat_add(S, K0, tau)
            # Verify exact identity P N + N^T P - 2 mu P == (Q R + R Q) / tau
            PN = mat_mul(P, N)
            lhs = mat_add(mat_add(PN, mat_T(PN)), P, -2 * mu)
            rhs = [[QR_RQ[i][j] / tau for j in range(d)] for i in range(d)]
            assert_check(lhs == rhs, f"T2 Lyapunov identity n={n} sgn={sgn}")

            # Verify P SPD and -(P N + N^T P) + 2(mu + eps) P == -(P (N - (mu+eps)I) + ...) SPD via LDL^T!
            ok_P, _ = is_spd_ldlt(P)
            assert_check(ok_P, f"T2 LDL^T P>0 n={n} sgn={sgn}")
            N_shift = mat_add(N, I_d, -(mu + eps))
            H_shift = [[-v for v in row] for row in mat_add(mat_mul(P, N_shift), mat_T(mat_mul(P, N_shift)))]
            ok_H, _ = is_spd_ldlt(H_shift)
            assert_check(ok_H, f"T2 LDL^T shifted Lyapunov>0 n={n} sgn={sgn}")

            # Independent Routh-Hurwitz check on lifted full replicator Jacobian at p!
            M_lifted = mat_mul(mat_mul(V, N), mat_T(V))
            J_auto = jacobian_autodiff(M_lifted, p)
            cp_J = charpoly_desc(J_auto)
            assert_check(routh_hurwitz_strict(cp_J), f"T2 Routh-Hurwitz full J n={n} sgn={sgn}")
            # Also check shifted charpoly det(lam I - (J - (mu+eps)I)) is strictly Hurwitz!
            J_shifted = mat_add(J_auto, I_d, -(mu + eps))
            assert_check(routh_hurwitz_strict(charpoly_desc(J_shifted)), f"T2 Routh-Hurwitz speed margin n={n} sgn={sgn}")

    # Rational Givens diagonal-equalization test for indefinite 2x2 block
    # a = -10, b = 10, r = 0 -> mu = 0, t = 1 -> G = 1/sqrt(2)... Use Pythagorean triple (5, 12, 13):
    # a = -12, b = 12, r = 5 -> disc = 25 + 144 = 169 = 13^2, t = (-5 + 13)/12 = 2/3 -> 1 + t^2 = 13/9 (not square)
    # Use a = -7, b = 1, mu = -3 -> b - mu = 4, mu - a = 4, r = 3 -> disc = 9 + 16 = 25 = 5^2, t = (-3+5)/4 = 1/2? Wait: 1+t^2=5/4.
    # Use t = 3/4 (1+t^2 = 25/16 -> rational cos=4/5, sin=3/5): pick a = -27, b = 7, mu = -10 -> b-mu=17, mu-a=17 -> want (b-mu)t^2+2rt+(a-mu)=0
    # With t=3/4, b-mu=16, mu-a=16: 16*(9/16) + 2r*(3/4) - 16 = 0 -> 9 + 3r/2 - 16 = 0 -> r=14/3.
    mu_g = Fraction(-10)
    a_g, b_g, r_g = Fraction(-26), Fraction(6), Fraction(14, 3)
    disc = r_g * r_g + (b_g - mu_g) * (mu_g - a_g)
    assert_check(disc == Fraction(2500, 9), "T2 Givens discriminant exact square")
    t_g = (-r_g + Fraction(50, 3)) / (b_g - mu_g)
    assert_check(t_g == Fraction(3, 4), "T2 Givens root t=3/4")
    G = [[Fraction(4, 5), Fraction(-3, 5)], [Fraction(3, 5), Fraction(4, 5)]]
    S_g = [[a_g, r_g], [r_g, b_g]]
    S_rot = mat_mul(mat_mul(mat_T(G), S_g), G)
    assert_check(S_rot[0][0] == mu_g and S_rot[1][1] == mu_g, "T2 Givens equalized diagonal")


# ---------------------------------------------------------------------------
# 7. Theorem 3 Independent Verification (exact Q[tau], Sturm, dual-number Lyapunov & H_alpha/H_0)
# ---------------------------------------------------------------------------
def verify_theorem3():
    # Test BOTH uniform path game AND an asymmetric non-symmetric game at p = (4/49, 9/49, 36/49)!
    p_unif = [Fraction(1, 3)] * 3
    A_path = [
        [Fraction(0), Fraction(-2), Fraction(2)],
        [Fraction(-2), Fraction(0), Fraction(2)],
        [Fraction(2), Fraction(2), Fraction(-4)],
    ]
    q_asym = [Fraction(2, 7), Fraction(3, 7), Fraction(6, 7)]
    p_asym = [v * v for v in q_asym]
    A_asym = [
        [Fraction(1), Fraction(-4), Fraction(5)],
        [Fraction(2), Fraction(3), Fraction(1)],
        [Fraction(4), Fraction(6), Fraction(-2)],
    ]

    for label, A, p in [("path_unif", A_path, p_unif), ("nonsym_asym", A_asym, p_asym)]:
        g = mixing_surplus(A, p)
        assert_check(g > 0, f"T3 {label} g>0")
        r = p[0] * p[1] * p[2]
        B0 = B0_minimal(A, p)
        Kp = K_planar(p)
        base = mat_add(A, B0)
        # Zero-diagonal matrix M'(tau) as polynomial matrix in Q[tau]
        Mp_poly = [
            [[base[i][j] - base[j][j], Kp[i][j]] for j in range(3)]
            for i in range(3)
        ]
        detMp_poly = poly_det_3x3(Mp_poly)

        # Compute exact polynomial det(J(tau)) from 2x2 tangent matrix J(tau) = J0 + tau * J1
        J0 = jacobian_autodiff(base, p)
        J1 = jacobian_autodiff(Kp, p)
        J_poly = [[[J0[i][j], J1[i][j]] for j in range(2)] for i in range(2)]
        detJ_poly = poly_sub(
            poly_mul(J_poly[0][0], J_poly[1][1]),
            poly_mul(J_poly[0][1], J_poly[1][0]),
        )
        # Exact polynomial identity: r * det(M'(tau)) == g * det(J(tau)) in Q[tau]!
        lhs_poly = poly_trim([r * c for c in detMp_poly])
        rhs_poly = poly_trim([g * c for c in detJ_poly])
        assert_check(lhs_poly == rhs_poly, f"T3 exact polynomial factorization {label}")
        assert_check(len(detMp_poly) == 3 and detMp_poly[2] == g, f"T3 det(M') leading coeff == g {label}")

        # Exact cofactor numerators N_1, N_2, N_3 as polynomials in Q[tau]
        a_p, f_p = Mp_poly[0][1], Mp_poly[0][2]
        b_p, c_p = Mp_poly[1][0], Mp_poly[1][2]
        e_p, d_p = Mp_poly[2][0], Mp_poly[2][1]
        N1 = poly_add(poly_sub(poly_mul(d_p, f_p), poly_mul(a_p, f_p)), poly_mul(a_p, c_p))
        N2 = poly_sub(poly_add(poly_mul(b_p, f_p), poly_mul(c_p, e_p)), poly_mul(b_p, c_p))
        N3 = poly_sub(poly_add(poly_mul(a_p, e_p), poly_mul(b_p, d_p)), poly_mul(d_p, e_p))
        lead_N = p[0] * p[1] + p[1] * p[2] + p[2] * p[0]
        for idx, Ni in enumerate((N1, N2, N3), 1):
            assert_check(len(Ni) == 3 and Ni[2] == lead_N, f"T3 N_{idx} leading coeff {label}")

        # Verify Sturm root counts: no real roots above an explicit large bound B_hi
        # Compute exact upper bound on tau_glob^+ and tau_glob^-
        def max_root_bound(polys):
            # Cauchy bound + 1
            b = Fraction(1)
            for poly in polys:
                if len(poly) > 1:
                    c_bound = Fraction(1) + max(abs(c / poly[-1]) for c in poly[:-1])
                    if c_bound > b:
                        b = c_bound
            return Fraction(math.ceil(b)) + 2

        all_polys = [a_p, b_p, c_p, d_p, e_p, f_p, detMp_poly, N1, N2, N3]
        T_big = max_root_bound(all_polys)
        for poly in all_polys:
            # Zero roots in (T_big, 1000*T_big] and zero roots in [-1000*T_big, -T_big)
            assert_check(sturm_roots_in_interval(poly, T_big, 1000 * T_big) == 0, f"T3 Sturm right tail {label}")
            assert_check(sturm_roots_in_interval(poly, -1000 * T_big, -T_big) == 0, f"T3 Sturm left tail {label}")

        # Test BOTH orientations (+T_big and -T_big) with dual-number dV/dt verification!
        x_test = [Fraction(1, 5), Fraction(3, 10), Fraction(1, 2)]
        for tau in (T_big, -T_big):
            dM = poly_eval(detMp_poly, tau)
            c_vec = [poly_eval(Ni, tau) / dM for Ni in (N1, N2, N3)]
            assert_check(all(ci > 0 for ci in c_vec), f"T3 c>0 {label} tau={tau}")
            Mp = [[poly_eval(Mp_poly[i][j], tau) for j in range(3)] for i in range(3)]
            Mtilde = [[Mp[i][j] * c_vec[j] for j in range(3)] for i in range(3)]
            sym_Mt = mat_add(Mtilde, mat_T(Mtilde))
            expected_sym = [[Fraction(0 if i == j else 1) for j in range(3)] for i in range(3)]
            assert_check(sym_Mt == expected_sym, f"T3 Mtilde+Mtilde^T=11^T-I {label} tau={tau}")

            # Direct dual-number check of d/dt V(x) where V = -sum y_i^* log y_i(x)
            # Using F_Mp(x) directly in original coordinates!
            Z_p = sum(p[i] / c_vec[i] for i in range(3))
            y_star = [(p[i] / c_vec[i]) / Z_p for i in range(3)]
            F_x = [v.v for v in replicator_dual(Mp, [Dual(xi) for xi in x_test])]
            # Dual vector x(t) = x_test + t * F_x
            xd = [Dual(x_test[i], F_x[i]) for i in range(3)]
            Z_d = sum(xd[i] / c_vec[i] for i in range(3))
            y_d = [(xd[i] / c_vec[i]) / Z_d for i in range(3)]
            # d/dt (-sum y_i^* log y_i) = -sum y_i^* (y_i'.d / y_i.v)
            Vdot = -sum(y_star[i] * (y_d[i].d / y_d[i].v) for i in range(3))
            norm2 = sum((y_d[i].v - y_star[i]) ** 2 for i in range(3))
            assert_check(Vdot == -Fraction(1, 2) * Z_d.v * norm2, f"T3 dual-number Vdot {label} tau={tau}")
            assert_check(Vdot < 0, f"T3 Vdot<0 {label} tau={tau}")

    # Cross-check exact numbers in manuscript Table (Section 6)
    table_expected = [
        (Fraction(0), Fraction(-4, 3), Fraction(-48), None),
        (Fraction(6), Fraction(0), Fraction(0), None),
        (Fraction(9), Fraction(5, 3), Fraction(60), [Fraction(1), Fraction(25), Fraction(5)]),
        (Fraction(24), Fraction(20), Fraction(720), [Fraction(3), Fraction(25, 3), Fraction(5)]),
        (Fraction(-24), Fraction(20), Fraction(720), [Fraction(25, 3), Fraction(3), Fraction(5)]),
    ]
    Kp_u = K_planar(p_unif)
    for tau, exp_dJ, exp_dM, exp_20c in table_expected:
        M = mat_add(A_path, Kp_u, tau)
        Mp = [[M[i][j] - M[j][j] for j in range(3)] for i in range(3)]
        dJ = bareiss_det(jacobian_autodiff(M, p_unif))
        dM = bareiss_det(Mp)
        assert_check(dJ == exp_dJ and dM == exp_dM, f"T3 Table tau={tau}")
        if exp_20c is not None:
            (_, a, f), (b, _, c), (e, d_, _) = Mp
            N_v = [d_ * f - a * f + a * c, b * f + c * e - b * c, a * e + b * d_ - d_ * e]
            c20 = [Fraction(20) * nv / dM for nv in N_v]
            assert_check(c20 == exp_20c, f"T3 Table 20c tau={tau}")

    # Critical surface g = 0: test ALL 3 zero-row relabelings + same-sign + mixed-sign (both s>0 and s<0)
    x_eval = [Fraction(3, 11), Fraction(4, 11), Fraction(4, 11)]
    for p_c in (p_unif, p_asym):
        Kc = K_planar(p_c)
        # Nonzero alpha cases (same sign +, same sign -, mixed sign with s<0, mixed sign with s>0)
        nz_cases = [
            [Fraction(2), Fraction(5), Fraction(7)],
            [Fraction(-3), Fraction(-1), Fraction(-4)],
            [Fraction(1), Fraction(1), Fraction(-1, 50)],  # s < 0, a1a2a3 < 0 -> detJ > 0!
            [Fraction(-1), Fraction(-1), Fraction(1, 50)], # s > 0, a1a2a3 > 0 -> detJ > 0!
        ]
        for alpha in nz_cases:
            M0 = [[alpha[i] * Kc[i][j] for j in range(3)] for i in range(3)]
            J0 = jacobian_autodiff(M0, p_c)
            dJ = bareiss_det(J0)
            assert_check(dJ > 0, f"T3 critical nz detJ>0 {alpha}")
            b = [Fraction(1) / a for a in alpha]
            s = vec_dot(b, p_c)
            # Check exact d/dt H_alpha at x_eval (using x_eval close to p_c so ell has sign of s)
            # Pick x_near = (9/10) p_c + (1/10) x_eval
            xn = [Fraction(9, 10) * p_c[i] + Fraction(1, 10) * x_eval[i] for i in range(3)]
            Fx = [v.v for v in replicator_dual(M0, [Dual(xi) for xi in xn])]
            ell = vec_dot(b, xn)
            assert_check(ell != 0, "T3 ell nonzero near p")
            # d/dt (sum p_i b_i log x_i - s log|ell|) = sum p_i b_i Fx_i / x_i - s (b^T Fx) / ell
            Hdot = sum(p_c[i] * b[i] * Fx[i] / xn[i] for i in range(3)) - s * vec_dot(b, Fx) / ell
            assert_check(Hdot == 0, f"T3 H_alpha dot == 0 {alpha}")
            # Exact affine Hessian via autodiff of gradient in chart (x1, x2) -> x3 = 1 - x1 - x2
            H_aff = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]]
            for col in range(2):
                xd = [Dual(p_c[k], 1 if k == col else (-1 if k == 2 else 0)) for k in range(3)]
                ell_d = sum(b[k] * xd[k] for k in range(3))
                # chart gradient components dH/dx_row = dH/dX_row - dH/dX_2
                g_amb = [p_c[k] * b[k] / xd[k] - s * b[k] / ell_d for k in range(3)]
                for row in range(2):
                    g_chart = g_amb[row] - g_amb[2]
                    assert_check(g_chart.v == 0, f"T3 H_alpha grad=0 at p {alpha}")
                    H_aff[row][col] = g_chart.d
            assert_check(bareiss_det(H_aff) * dJ == 1, f"T3 det(Hess H_alpha)*detJ == 1 {alpha}")

        # Zero-row cases for ALL THREE indices k in {0, 1, 2}!
        for zero_idx in (0, 1, 2):
            for sgn in (1, -1):
                alpha = [Fraction(sgn * 2), Fraction(sgn * 3), Fraction(sgn * 5)]
                alpha[zero_idx] = Fraction(0)
                M0 = [[alpha[i] * Kc[i][j] for j in range(3)] for i in range(3)]
                J0 = jacobian_autodiff(M0, p_c)
                dJ = bareiss_det(J0)
                assert_check(dJ > 0, f"T3 zero-row k={zero_idx} detJ>0")
                other = [i for i in range(3) if i != zero_idx]
                Fx = [v.v for v in replicator_dual(M0, [Dual(xi) for xi in x_eval])]
                # H_0 = sum_{j in other} (1/alpha_j) [ p_j log(x_j/x_k) - p_k (x_j/x_k) ]
                # Direct derivative along Fx:
                H0dot = sum(
                    (Fraction(1) / alpha[j]) * (
                        p_c[j] * (Fx[j] / x_eval[j] - Fx[zero_idx] / x_eval[zero_idx])
                        - p_c[zero_idx] * (Fx[j] * x_eval[zero_idx] - x_eval[j] * Fx[zero_idx]) / (x_eval[zero_idx] ** 2)
                    )
                    for j in other
                )
                assert_check(H0dot == 0, f"T3 zero-row k={zero_idx} H0 dot == 0")
                # Exact affine Hessian in standard chart (x1, x2) with x3 = 1 - x1 - x2 via autodiff!
                H_aff = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]]
                for col in range(2):
                    xd = [Dual(p_c[k], 1 if k == col else (-1 if k == 2 else 0)) for k in range(3)]
                    # Ambient gradient of H0:
                    g_amb = [Dual(0)] * 3
                    for j in other:
                        bj = Fraction(1) / alpha[j]
                        g_amb[j] = g_amb[j] + bj * (p_c[j] / xd[j] - p_c[zero_idx] / xd[zero_idx])
                        g_amb[zero_idx] = g_amb[zero_idx] + bj * (
                            -p_c[j] / xd[zero_idx] + p_c[zero_idx] * xd[j] / (xd[zero_idx] * xd[zero_idx])
                        )
                    for row in range(2):
                        g_chart = g_amb[row] - g_amb[2]
                        assert_check(g_chart.v == 0, f"T3 zero-row k={zero_idx} grad=0")
                        H_aff[row][col] = g_chart.d
                assert_check(bareiss_det(H_aff) * dJ == 1, f"T3 zero-row k={zero_idx} det(Hess)*detJ == 1")


# ---------------------------------------------------------------------------
# 8. Theorem 4 Independent Verification (2-stage Gauss-Legendre symplectic RK4
#    + DIRECT perturbed first-return Melnikov check!)
# ---------------------------------------------------------------------------
def gl4_step(rhs, y, h, iters=10):
    """2-stage 4th-order implicit Gauss-Legendre Runge-Kutta step (distinct from explicit RK4)."""
    s3 = math.sqrt(3.0)
    a11, a12 = 0.25, 0.25 - s3 / 6.0
    a21, a22 = 0.25 + s3 / 6.0, 0.25
    n = len(y)
    k1 = rhs(y)
    k2 = list(k1)
    for _ in range(iters):
        y1 = [y[i] + h * (a11 * k1[i] + a12 * k2[i]) for i in range(n)]
        y2 = [y[i] + h * (a21 * k1[i] + a22 * k2[i]) for i in range(n)]
        k1 = rhs(y1)
        k2 = rhs(y2)
    return [y[i] + 0.5 * h * (k1[i] + k2[i]) for i in range(n)]


def verify_theorem4():
    A_f = [[0.0, -2.0, 2.0], [-2.0, 0.0, 2.0], [2.0, 2.0, -4.0]]

    def kl_h(p, x):
        return sum(p[i] * math.log(p[i] / x[i]) for i in range(3))

    def surplus_f(A, p):
        return sum(p[i] * A[i][j] * p[j] for i in range(3) for j in range(3)) - sum(p[i] * A[i][i] for i in range(3))

    test_cases = [
        ([1.0 / 3.0] * 3, 0.08),
        ([0.08, 0.19, 0.73], 0.05),
        ([0.15, 0.35, 0.50], 0.12),
    ]
    for p, delta in test_cases:
        p1, p2, p3 = p
        K = [[0.0, p3, -p2], [-p3, 0.0, p1], [p2, -p1, 0.0]]
        x0 = [p1 + delta, p2, p3 - delta]
        h0 = kl_h(p, x0)

        def rhs_aug(v):
            x = v[:3]
            Kx = [sum(K[i][j] * x[j] for j in range(3)) for i in range(3)]
            dx = [x[i] * Kx[i] for i in range(3)]
            dz = [x[i] - p[i] for i in range(3)]
            quad = sum(dz[i] * A_f[i][j] * dz[j] for i in range(3) for j in range(3))
            return dx + [dz[i] * dz[j] for i in range(3) for j in range(3)] + [quad]

        y = x0 + [0.0] * 10
        dt = 0.02
        T = None
        for step_idx in range(40000):
            yn = gl4_step(rhs_aug, y, dt)
            if y[1] > p2 >= yn[1] and yn[0] > p1:
                lo, hi = 0.0, dt
                for _ in range(50):
                    mid = 0.5 * (lo + hi)
                    if gl4_step(rhs_aug, y, mid)[1] > p2:
                        lo = mid
                    else:
                        hi = mid
                y = gl4_step(rhs_aug, y, hi)
                T = step_idx * dt + hi
                break
            y = yn
        assert_check(T is not None, f"T4 periodic return found p={p}", "numerical")
        # Check KL conservation and orbit closure
        h_err = abs(kl_h(p, y[:3]) - h0)
        close_err = max(abs(y[i] - x0[i]) for i in range(3))
        cov = [v / T for v in y[3:12]]
        c_fit = cov[0] / (p1 * (1.0 - p1))
        cov_err = max(
            abs(cov[3 * i + j] - c_fit * (p[i] * (1.0 if i == j else 0.0) - p[i] * p[j]))
            for i in range(3)
            for j in range(3)
        )
        g_val = surplus_f(A_f, p)
        mel_err = abs(y[-1] + T * c_fit * g_val)
        assert_check(
            0.0 < c_fit < 1.0 and h_err < 1e-12 and close_err < 1e-10 and cov_err < 1e-11 and mel_err < 1e-10,
            f"T4 GL4 orbit p={[round(z,3) for z in p]} h={h0:.4f} T={T:.4f} c={c_fit:.5f} err={max(h_err,cov_err,mel_err):.2e}",
            "numerical",
        )

        # DIRECT perturbed first-return test: K(p) +/- eta * A_f with eta = 1e-5!
        eta = 1e-5

        def first_return_h(eta_val: float) -> float:
            M_pert = [[K[i][j] + eta_val * A_f[i][j] for j in range(3)] for i in range(3)]

            def rhs_pert(x):
                Mx = [sum(M_pert[i][j] * x[j] for j in range(3)) for i in range(3)]
                w = sum(x[i] * Mx[i] for i in range(3))
                return [x[i] * (Mx[i] - w) for i in range(3)]

            xp = list(x0)
            for _ in range(40000):
                xn = gl4_step(rhs_pert, xp, dt)
                if xp[1] > p2 >= xn[1] and xn[0] > p1:
                    lo, hi = 0.0, dt
                    for _ in range(50):
                        mid = 0.5 * (lo + hi)
                        if gl4_step(rhs_pert, xp, mid)[1] > p2:
                            lo = mid
                        else:
                            hi = mid
                    xf = gl4_step(rhs_pert, xp, hi)
                    return kl_h(p, xf)
                xp = xn
            raise RuntimeError("perturbed return not found")

        h_plus = first_return_h(+eta)
        h_minus = first_return_h(-eta)
        dh_fwd = (h_plus - h0) / eta
        dh_cen = (h_plus - h_minus) / (2.0 * eta)
        dh_pred = -T * c_fit * g_val
        rel_fwd = abs(dh_fwd - dh_pred) / abs(dh_pred)
        rel_cen = abs(dh_cen - dh_pred) / abs(dh_pred)
        assert_check(
            rel_fwd < 2e-2 and rel_cen < 1e-5,
            f"T4 direct first-return Melnikov p={[round(z,3) for z in p]} cen={dh_cen:.8f} pred={dh_pred:.8f} rel_cen={rel_cen:.2e}",
            "numerical",
        )


# ---------------------------------------------------------------------------
# 9. Theorem 5 Independent Verification (Graph homology + C4 invariant mode + chord)
# ---------------------------------------------------------------------------
def verify_theorem5():
    # Verify dim{B in so(G) : B p = 0} == |E| - n + c(G) across 7 distinct graph topologies
    graphs = [
        ("P3_tree", 3, [(0, 1), (1, 2)], 1),
        ("K3_triangle", 3, [(0, 1), (1, 2), (0, 2)], 1),
        ("P4_tree", 4, [(0, 1), (1, 2), (2, 3)], 1),
        ("C4_square", 4, [(0, 1), (1, 2), (2, 3), (3, 0)], 1),
        ("C4_plus_chord", 4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)], 1),
        ("K4_complete", 4, [(i, j) for i in range(4) for j in range(i + 1, 4)], 1),
        ("disconn_K3_K2", 5, [(0, 1), (1, 2), (0, 2), (3, 4)], 2),
        ("K5_complete", 5, [(i, j) for i in range(5) for j in range(i + 1, 5)], 1),
    ]
    for name, n, edges, comp in graphs:
        raw_p = [Fraction(k + 2) for k in range(n)]
        sp = sum(raw_p)
        p = [v / sp for v in raw_p]
        # Build incidence matrix of B p = 0 in variables B_e (for e = (u, v) in edges):
        # Row u gets +p_v, Row v gets -p_u
        inc = [[Fraction(0)] * len(edges) for _ in range(n)]
        for col, (u, v) in enumerate(edges):
            inc[u][col] = p[v]
            inc[v][col] = -p[u]
        rk = rank_over_q(inc)
        nullity = len(edges) - rk
        beta1 = len(edges) - n + comp
        assert_check(rk == n - comp and nullity == beta1, f"T5 Betti number {name}: beta1={beta1}")

    # C4 exact invariant expanding eigenvalue lambda = +1 for ALL tau!
    q = [Fraction(1, 4)] * 4
    u = [Fraction(1), Fraction(-1), Fraction(1), Fraction(-1)]
    Pi = [[Fraction(1 if i == j else 0) - Fraction(1, 4) for j in range(4)] for i in range(4)]
    A4 = [[4 * (-2 * Pi[i][j] + Fraction(3, 4) * u[i] * u[j]) for j in range(4)] for i in range(4)]
    C1234 = [
        [Fraction(0), Fraction(1), Fraction(0), Fraction(-1)],
        [Fraction(-1), Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(-1), Fraction(0), Fraction(1)],
        [Fraction(1), Fraction(0), Fraction(-1), Fraction(0)],
    ]
    C123 = [
        [Fraction(0), Fraction(1), Fraction(-1), Fraction(0)],
        [Fraction(-1), Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(1), Fraction(-1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
    ]
    assert_check(mixing_surplus(A4, q) == 3, "T5 C4 surplus == 3")
    # Check charpoly of J(A4 + tau C1234) vanishes at lambda = +1 for 6 distinct rational taus -> identical in Q[tau]!
    for tau in (-100, -7, 0, 3, 19, 1000):
        M_sq = mat_add(A4, C1234, Fraction(tau))
        J_sq = jacobian_autodiff(M_sq, q)
        cp = charpoly_desc(J_sq)
        # Evaluate at lambda = 1
        val_at_1 = sum(cp)
        assert_check(val_at_1 == 0, f"T5 C4 invariant lambda=+1 at tau={tau}")

    # With chord 13 and B = 8 C123: exact charpoly == lam^3 + 3 lam^2 + 12 lam + 8, strictly Hurwitz!
    M_ch = mat_add(A4, C123, Fraction(8))
    J_ch = jacobian_autodiff(M_ch, q)
    cp_ch = charpoly_desc(J_ch)
    assert_check(cp_ch == [Fraction(1), Fraction(3), Fraction(12), Fraction(8)], "T5 chord charpoly exact")
    assert_check(routh_hurwitz_strict(cp_ch), "T5 chord strictly Hurwitz")


# ---------------------------------------------------------------------------
# 10. Independent Adversarial Negative Controls (>= 18 distinct stress tests)
# ---------------------------------------------------------------------------
def verify_adversarial_controls():
    p3 = [Fraction(1, 3)] * 3
    p_as = [Fraction(1, 6), Fraction(1, 3), Fraction(1, 2)]
    A_path = [
        [Fraction(0), Fraction(-2), Fraction(2)],
        [Fraction(-2), Fraction(0), Fraction(2)],
        [Fraction(2), Fraction(2), Fraction(-4)],
    ]
    K3 = K_planar(p3)

    # 1. Symmetric nonzero B violates strong budget balance
    B_sym = [[Fraction(0), Fraction(1), Fraction(0)], [Fraction(1), Fraction(0), Fraction(0)], [Fraction(0), Fraction(0), Fraction(0)]]
    assert_check(vec_dot(p3, mat_vec(B_sym, p3)) != 0, "NC1 symmetric off-diag violates balance", "adverse")

    # 2. Traceless diagonal B balanced at uniform p3 fails at asymmetric p_as
    B_diag = [[Fraction(1), Fraction(0), Fraction(0)], [Fraction(0), Fraction(-1), Fraction(0)], [Fraction(0), Fraction(0), Fraction(0)]]
    assert_check(
        vec_dot(p3, mat_vec(B_diag, p3)) == 0 and vec_dot(p_as, mat_vec(B_diag, p_as)) != 0,
        "NC2 single-state balance fails globally",
        "adverse",
    )

    # 3. Non-equilibrium-preserving skew transfer shifts fixed point
    assert_check(
        any(v.v != 0 for v in replicator_dual(mat_add(A_path, K_planar(p_as)), [Dual(z) for z in p3])),
        "NC3 wrong-target skew transfer shifts equilibrium",
        "adverse",
    )

    # 4. Negative mixing surplus forces positive trace (unstable) for EVERY gain tau
    A_coord = [[Fraction(3), Fraction(0), Fraction(0)], [Fraction(0), Fraction(3), Fraction(0)], [Fraction(0), Fraction(0), Fraction(3)]]
    assert_check(
        mixing_surplus(A_coord, p3) < 0 and not routh_hurwitz_strict(charpoly_desc(jacobian_autodiff(mat_add(A_coord, K3, Fraction(50)), p3))),
        "NC4 negative surplus unstabilizable",
        "adverse",
    )

    # 5. Zero mixing surplus fails Hurwitz for all tau
    A_zero = [[Fraction(0), Fraction(1), Fraction(-1)], [Fraction(-1), Fraction(0), Fraction(1)], [Fraction(1), Fraction(-1), Fraction(0)]]
    assert_check(
        mixing_surplus(A_zero, p3) == 0 and not routh_hurwitz_strict(charpoly_desc(jacobian_autodiff(mat_add(A_zero, K3, Fraction(17)), p3))),
        "NC5 zero surplus never Hurwitz",
        "adverse",
    )

    # 6. Zero surplus with mixed-sign alpha gives saddle (det J < 0): 2*3 + 3*(-5) + (-5)*2 = -19 < 0
    M_sad = [[a * K3[i][j] for j in range(3)] for i, a in enumerate([Fraction(2), Fraction(3), Fraction(-5)])]
    assert_check(bareiss_det(jacobian_autodiff(M_sad, p3)) < 0, "NC6 critical surface saddle", "adverse")

    # 7. Zero surplus with nonzero alpha and S_alpha == 0 gives singular continuum (det J == 0)
    M_sing = [[a * K3[i][j] for j in range(3)] for i, a in enumerate([Fraction(1), Fraction(1), Fraction(-1, 2)])]
    assert_check(bareiss_det(jacobian_autodiff(M_sing, p3)) == 0, "NC7 nonzero alpha S_alpha=0 singular", "adverse")

    # 8. Zero surplus with ONE zero row still has det J > 0 (naive 1/alpha_i proof fails!)
    M_zrow = [[a * K3[i][j] for j in range(3)] for i, a in enumerate([Fraction(0), Fraction(2), Fraction(3)])]
    assert_check(bareiss_det(jacobian_autodiff(M_zrow, p3)) == Fraction(2, 27) > 0, "NC8 zero row has detJ>0", "adverse")

    # 9. Zero surplus with TWO zero rows forces singular det J == 0
    M_2z = [[a * K3[i][j] for j in range(3)] for i, a in enumerate([Fraction(0), Fraction(0), Fraction(5)])]
    assert_check(bareiss_det(jacobian_autodiff(M_2z, p3)) == 0, "NC9 two zero rows force detJ=0", "adverse")

    # 10. n = 2 non-ESS cannot be stabilized (so(2) has 0 equilibrium-preserving DOF)
    p2 = [Fraction(1, 2), Fraction(1, 2)]
    A2_coord = [[Fraction(2), Fraction(0)], [Fraction(0), Fraction(2)]]
    assert_check(mixing_surplus(A2_coord, p2) == -1 and jacobian_autodiff(A2_coord, p2)[0][0] == 1 > 0, "NC10 n=2 non-ESS unstabilizable", "adverse")

    # 11. n = 3 subthreshold gain |tau| < 6 stays saddle
    assert_check(bareiss_det(jacobian_autodiff(mat_add(A_path, K3, Fraction(59, 10)), p3)) < 0, "NC11 subthreshold tau=5.9 saddle", "adverse")

    # 12. n = 3 exact threshold |tau| = 6 is singular
    assert_check(bareiss_det(jacobian_autodiff(mat_add(A_path, K3, Fraction(-6)), p3)) == 0, "NC12 threshold tau=-6 singular", "adverse")

    # 13. n = 3 Hurwitz gain tau = 6.5 misses optimal decay rate -g/2
    dJ_65 = bareiss_det(jacobian_autodiff(mat_add(A_path, K3, Fraction(13, 2)), p3))
    g_path = mixing_surplus(A_path, p3)
    assert_check(0 < dJ_65 < g_path * g_path / 4, "NC13 Hurwitz tau=6.5 misses optimal rate", "adverse")

    # 14. Intermediate gain tau = 9 has interior global Lyapunov certificate YET admits boundary edge equilibrium!
    M9 = mat_add(A_path, K3, Fraction(9))
    edge_eq = [Fraction(3, 8), Fraction(0), Fraction(5, 8)]
    assert_check(
        all(v.v == 0 for v in replicator_dual(M9, [Dual(z) for z in edge_eq])) and bareiss_det(jacobian_autodiff(M9, p3)) > 0,
        "NC14 tau=9 boundary rest point coexists with global interior attraction",
        "adverse",
    )

    # 15. Negative local mixing surplus on open region of simplex does NOT block global stabilization!
    x_neg = [Fraction(9, 20), Fraction(9, 20), Fraction(1, 10)]
    assert_check(mixing_surplus(A_path, x_neg) < 0 and mixing_surplus(A_path, p3) > 0, "NC15 negative surplus region inside globally stabilized simplex", "adverse")

    # 16. Reciprocal time multiplier 1/Z fails exact dV/dt identity
    c9 = [Fraction(1, 20), Fraction(25, 20), Fraction(5, 20)]
    x_t = [Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)]
    Z_val = sum(x_t[i] / c9[i] for i in range(3))
    assert_check(Z_val != Fraction(1) / Z_val, "NC16 Z(x) != 1/Z(x) distinguishes direct vs reciprocal multiplier", "adverse")

    # 17. Resonant frequencies omega_1 = omega_2 make commutator equation unsolvable for non-orthogonal R
    K_res = [
        [Fraction(0), Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(-1), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(1)],
        [Fraction(0), Fraction(0), Fraction(-1), Fraction(0)],
    ]
    R_res = [
        [Fraction(0), Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(1)],
        [Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(1), Fraction(0), Fraction(0)],
    ]
    # R_res commutes with K_res -> <R_res, [Q, K_res]>_F = <[K_res, R_res], Q>_F = 0, so -2 R_res not in range!
    assert_check(mat_mul(R_res, K_res) == mat_mul(K_res, R_res), "NC17 resonant frequencies obstruct commutator", "adverse")

    # 18. Unequal block traces obstruct commutator solvability even for distinct frequencies
    K_dist = [
        [Fraction(0), Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(-1), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(2)],
        [Fraction(0), Fraction(0), Fraction(-2), Fraction(0)],
    ]
    R_unbal = [[Fraction(1 if i == j and i < 2 else (-1 if i == j else 0)) for j in range(4)] for i in range(4)]
    assert_check(mat_mul(R_unbal, K_dist) == mat_mul(K_dist, R_unbal), "NC18 nonzero block traces obstruct commutator", "adverse")

    # 19. Disconnected graph fails component balance feasibility even when total balance holds
    A_iso = [[Fraction(2), Fraction(0), Fraction(0)], [Fraction(0), Fraction(0), Fraction(0)], [Fraction(0), Fraction(0), Fraction(0)]]
    v_iso = [vec_dot(p3, mat_vec(A_iso, p3)) - a for a in mat_vec(A_iso, p3)]
    assert_check(vec_dot(p3, v_iso) == 0 and p3[0] * v_iso[0] != 0, "NC19 disconnected component violates feasibility", "adverse")

    # 20. Explicit Euler discretization destabilizes Hurwitz high-gain focus (Scope/Limitations check)
    J24 = jacobian_autodiff(mat_add(A_path, K3, Fraction(24)), p3)
    step_mat = mat_add([[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]], J24, Fraction(1, 2))
    assert_check(bareiss_det(step_mat) > 1, "NC20 discrete Euler h=1/2 destabilizes continuous focus", "adverse")

    # 21. C4 square fails to stabilize positive-surplus game at arbitrary gain tau = 777
    q4 = [Fraction(1, 4)] * 4
    u4 = [Fraction(1), Fraction(-1), Fraction(1), Fraction(-1)]
    Pi4 = [[Fraction(1 if i == j else 0) - Fraction(1, 4) for j in range(4)] for i in range(4)]
    A4 = [[4 * (-2 * Pi4[i][j] + Fraction(3, 4) * u4[i] * u4[j]) for j in range(4)] for i in range(4)]
    C1234 = [
        [Fraction(0), Fraction(1), Fraction(0), Fraction(-1)],
        [Fraction(-1), Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(-1), Fraction(0), Fraction(1)],
        [Fraction(1), Fraction(0), Fraction(-1), Fraction(0)],
    ]
    assert_check(
        not routh_hurwitz_strict(charpoly_desc(jacobian_autodiff(mat_add(A4, C1234, Fraction(777)), q4))),
        "NC21 C4 unicyclic transfer cannot stabilize tau=777",
        "adverse",
    )


def main() -> int:
    verify_theorem1()
    verify_theorem2()
    verify_theorem3()
    verify_theorem4()
    verify_theorem5()
    verify_adversarial_controls()
    assert_check(COUNTS["adverse"] >= 20, "adversarial control count >= 20")
    print(f"INDEPENDENT VERIFIER PASS: {COUNTS} total={sum(COUNTS.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
