"""Exact finite certificates and deterministic floating-point diagnostics."""
from fractions import Fraction as F
from math import log, prod, isqrt

counts = dict(exact=0, adverse=0, numerical=0)


def check(condition, label, kind="exact"):
    if not condition:
        raise ArithmeticError(label)
    counts[kind] += 1
    if kind != "exact":
        print("PASS", kind, label)


def adverse(condition, label):
    check(condition, label, "adverse")


def mat(n, f):
    return [[F(f(i, j)) for j in range(n)] for i in range(n)]


def eye(n):
    return mat(n, lambda i, j: i == j)


def diag(x):
    return mat(len(x), lambda i, j: x[i] if i == j else 0)


def tr(A):
    return sum(row[i] for i, row in enumerate(A))


def tp(A):
    return [list(r) for r in zip(*A)]


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def mv(A, x):
    return [dot(row, x) for row in A]


def mul(A, B):
    return [mv(tp(B), row) for row in A]


def scale(k, A):
    return [[k*x for x in row] for row in A]


def add(A, B, k=1):
    return [[a+k*b for a, b in zip(x, y)] for x, y in zip(A, B)]


def outer(x, y):
    return [[a*b for b in y] for a in x]


def det(A):
    if not A:
        return F(1)
    return sum((-1)**j*x*det([r[:j]+r[j+1:] for r in A[1:]])
               for j, x in enumerate(A[0]) if x)


def minors(A):
    return [det([r[:k] for r in A[:k]]) for k in range(1, len(A)+1)]


def chart(n):
    return eye(n-1) + [[F(-1)]*(n-1)]


def jac(A, p):
    return mul(mul(add(diag(p), outer(p, p), -1), A), chart(len(p)))[:-1]


def welfare(A, p):
    return dot(p, mv(A, p))


def gap(A, p):
    return welfare(A, p)-sum(x*A[i][i] for i, x in enumerate(p))


def placement(A, p):
    v = [welfare(A, p)-a for a in mv(A, p)]
    X = outer(v, p)
    return scale(1/dot(p, p), add(X, tp(X), -1))


def divergence(A, x):
    # Differentiate the density and each field component separately.
    w, f, h = welfare(A, x), mv(A, x), mv(tp(A), x)
    value = F(0)
    for i, a in enumerate(x[:-1]):
        dw = f[i]-f[-1]+h[i]-h[-1]
        value += f[i]-w+a*(A[i][i]-A[i][-1]-dw)
        value += a*(f[i]-w)*(1/x[-1]-1/a)
    return value


def cyclic(p):
    a, b, c = p
    return [[0, c, -b], [-c, 0, a], [b, -a, 0]]


def flow(A, x):
    f = mv(A, x)
    w = dot(x, f)
    return [xi*(fi-w) for xi, fi in zip(x, f)]


def rotation_checks():
    a, b, r = -24, 24, 7
    disc = r*r-a*b
    t = F(-r+isqrt(disc), b)
    G = scale(F(4, 5), [[1, -t], [t, 1]])
    S = [[a, r], [r, b]]
    check(mul(tp(G), G) == eye(2), "rational Givens frame")
    check(mul(mul(tp(G), S), G) == [[0, 25], [25, 0]], "equal diagonal")
    E = [[0, 1], [-1, 0]]
    Q = scale(F(1, 3), [[-r, a], [a, r]])
    check(add(mul(Q, scale(3, E)), mul(scale(3, E), Q), -1) == scale(-2, S),
          "general traceless block")


def certificates(n):
    d = n-1
    p = [F(2*i, n*(n+1)) for i in range(1, n+1)]
    x = p[::-1]
    A = mat(n, lambda i, j: (i*7+j*j-3*i*j+2) % 11-4)
    B = placement(A, p)
    M = add(A, B)
    check(tp(B) == scale(-1, B), "balance")
    check(mv(M, p) == [welfare(A, p)]*n, "placement")
    check(welfare(A, x) == welfare(M, x), "welfare")
    z = [a-b for a, b in zip(x, p)]
    check(welfare(A, z) == welfare(M, z), "invasion")
    check(divergence(M, x) == -gap(A, x), "density divergence")
    check(tr(jac(M, p)) == -gap(A, p), "chart trace")
    for i in range(1, n):
        for j in range(i+1, n):
            H = cycle(n, [0, i, j], p)
            check(mv(H, p) == [0]*n and tr(mul(tp(B), H)) == 0,
                  "orthogonality on fundamental cycles")

    # Tangent certificate with zero residual diagonal and nontrivial coupling.
    I = eye(d)
    R = mat(d, lambda i, j: 0 if i == j else (i+j+3))
    S = add(R, I, -1)
    K = scale(0, I)
    Q = scale(0, I)
    E = [[0, 1], [-1, 0]]
    for i in range(0, d-1, 2):
        a = F(i//2+1)
        K[i][i+1], K[i+1][i] = a, -a
        Q[i][i], Q[i+1][i+1] = -R[i][i+1]/a, R[i][i+1]/a
        if d % 2:
            row = mul([R[-1][i:i+2]], E)[0]
            for k in range(2):
                Q[-1][i+k] = Q[i+k][-1] = 2*row[k]/a
        for j in range(i+2, d-1, 2):
            b = F(j//2+1)
            C = [r[j:j+2] for r in R[i:i+2]]
            X = scale(2/(b*b-a*a), add(scale(b, mul(C, E)), mul(E, C), a))
            for k in range(2):
                for l in range(2):
                    Q[i+k][j+l] = Q[j+l][i+k] = X[k][l]
    check(add(mul(Q, K), mul(K, Q), -1) == scale(-2, R), "commutator")
    Z = mat(d, lambda i, j: R[i][j] if j > i else -R[i][j])
    check(all(row[j] == -(i == j) for i, row in enumerate(add(S, Z))
              for j in range(i+1)), "finite triangular optimum")
    # Unit rational q and a rational orthogonal reflection taking e_n to q.
    t = F(1, n)
    q = [2*t/(1+d*t*t)]*d+[(1-d*t*t)/(1+d*t*t)]
    u = q[:-1]+[q[-1]-1]
    U = [r[:-1] for r in add(eye(n), outer(u, u), -2/dot(u, u))]
    V = mul(diag([1/a for a in q]), U)
    L = mul(diag(q), U)
    target = [a*a for a in q]
    # Maximum absolute row sum bounds the spectral norm for symmetric matrices.
    def bound(X):
        return max(sum(map(abs, row)) for row in X)
    check(1+bound(Q)+bound(add(mul(Q, R), mul(R, Q))) <= 1000, "gain bound")
    for tau in (-1000, 1000):
        P = add(I, Q, F(1, tau))
        N = add(S, K, tau)
        lifted = mul(mul(V, N), tp(V))
        check(mv(lifted, target) == [0]*n and mul(mul(tp(L), lifted), L) == N,
              "lift and compression")
        check(gap(lifted, target) == d, "lift surplus")
        PN = mul(P, N)
        H = scale(-1, add(PN, tp(PN)))
        check(tp(P) == P and min(minors(P)) > 0, "positive metric")
        check(min(minors(H)) > 0, "strict decay")
        check(min(minors(add(H, P, -1))) > 0, "epsilon one half")
        print("PASS n", n, "gain", tau, "Sylvester P / decay",
              *[",".join(map(str, minors(X))) for X in (P, H)])


def cycle(n, vertices, p=None):
    A = scale(0, eye(n))
    for i, j in zip(vertices, vertices[1:]+vertices[:1]):
        w = 1/(p[i]*p[j]) if p else F(1)
        A[i][j], A[j][i] = w, -w
    return A


def zero_diag(A):
    return add(A, [[row[i] for i, row in enumerate(A)]]*len(A), -1)


def cofactors(M):
    (_, a, f), (b, _, c), (e, d, _) = M
    return [d*f-a*f+a*c, b*f+c*e-b*c, a*e+b*d-d*e]


p = [F(1, 3)]*3
x = [F(1, 2), F(1, 3), F(1, 6)]
A = [[0, -2, 2], [-2, 0, 2], [2, 2, -4]]
K = cyclic(p)


def planar():
    for target in (p, x):
        for game in (A, scale(-1, A), [[1, 5, -3], [2, -1, 0], [7, 2, 1]]):
            M = zero_diag(add(game, placement(game, target)))
            for tau in (-24, -6, 0, 5, 6, 9, 24):
                Y = add(M, cyclic(target), tau)
                check(det(Y)*prod(target) == gap(game, target)*det(jac(Y, target)),
                      "determinant factorization")
    check(gap(A, p) == F(4, 3) and gap(A, [F(1, 2)]*2+[0]) == -1,
          "path surplus")
    roots = [-zero_diag(A)[i][j]/K[i][j] for i in range(3) for j in range(3) if i != j]
    check((min(roots), max(roots)) == (-18, 18), "both cyclic sign thresholds")
    check(36+27*gap(A, p)**2/4 == 48, "squared speed threshold")
    for tau in (-6, 6):
        Y = zero_diag(add(A, K, tau))
        check(det(Y) == 0 and min(cofactors(Y)) == 0, "cofactor threshold")
    # Rational square roots at an asymmetric target allow direct skew comparison.
    q = [F(2, 7), F(3, 7), F(6, 7)]
    target = [a*a for a in q]
    u = q[:-1]+[q[-1]-1]
    U = [row[:2] for row in add(eye(3), outer(u, u), -2/dot(u, u))]
    U = [row[::-1] for row in U]
    check(det([row+[a] for row, a in zip(U, q)]) == 1, "oriented frame")
    L = mul(diag(q), U)
    base = add(A, placement(A, target))
    block = mul(mul(tp(L), base), L)
    S = scale(F(1, 2), add(block, tp(block)))
    k0 = (block[0][1]-block[1][0])/2
    check(k0 != 0, "offset skew part")
    for tau in (-17, 0, 19):
        Y = add(base, cyclic(target), tau)
        check(det(jac(Y, target)) == det(S)+(k0+tau*prod(q))**2,
              "signed gain shift")
    cases = {0: None, 6: None, 9: [1, 25, 5], 24: [3, F(25, 3), 5],
             -24: [F(25, 3), 3, 5]}
    for tau, expected in cases.items():
        M = zero_diag(add(A, K, tau))
        z = F(tau, 3)
        check(det(jac(M, p)) == F(tau*tau-36, 27), "local threshold")
        check(det(M) == 12*(z*z-4), "planar determinant")
        check(cofactors(M) == [3*(z-2)**2, 3*(z+2)**2, 3*(z*z-4)], "numerators")
        if expected is None:
            continue
        c = [a/det(M) for a in cofactors(M)]
        check(min(c) > 0 and [20*a for a in c] == expected, "positive column weights")
        Y = mul(M, diag(c))
        check(add(Y, tp(Y)) == mat(3, lambda i, j: i != j), "symmetric certificate")

        def project(v):
            w = [a/b for a, b in zip(v, c)]
            return [a/sum(w) for a in w], sum(w)

        y, Z = project(x)
        star, _ = project(p)
        dx = flow(M, x)
        dZ = sum(a/b for a, b in zip(dx, c))
        dy = [(a/b-u*dZ)/Z for a, b, u in zip(dx, c, y)]
        check(dy == [Z*a for a in flow(Y, y)], "time conversion")
        derivative = -sum(a*b/u for a, b, u in zip(star, dy, y))
        norm = sum((a-b)**2 for a, b in zip(y, star))
        check(derivative == -Z*norm/2 < 0, "entropy descent")
        if tau == 24:
            adverse(derivative != -norm/(2*Z), "reciprocal time multiplier")


def centers():
    for target in (p, x):
        for alpha in ([1, 2, 3], [-1, -2, -3], [1, 1, -F(1, 10)],
                      [-1, -1, F(1, 10)], [1, 1, 0], [-2, -3, 0]):
            M = mul(diag(alpha), cyclic(target))
            J = det(jac(M, target))
            check(J == prod(target)*sum(target[i]*alpha[i-2]*alpha[i-1]
                                         for i in range(3)) > 0, "critical determinant")
            dx = flow(M, x[::-1])
            y = x[::-1]
            if alpha[-1]:
                b = [F(1)/a for a in alpha]
                s = dot(b, target)
                G = add(diag([-a/u for a, u in zip(b, target)]), outer(b, b), 1/s)
                H = mul(mul(tp(chart(3)), G), chart(3))
                grad = [u*a/v-s*a/dot(b, y) for u, a, v in zip(target, b, y)]
                check(dot(grad, dx) == 0, "log integral derivative")
            else:
                a, b, c = target
                R = [[(c+a)/c**2, a/c**2], [b/c**2, (c+b)/c**2]]
                G = diag([-c*c/(a*alpha[0]), -c*c/(b*alpha[1])])
                H = mul(mul(tp(R), G), R)
                check(sum((target[i]-c*y[i]/y[2])*(dx[i]/y[i]-dx[2]/y[2])/alpha[i]
                          for i in range(2)) == 0, "zero-row integral derivative")
            check(det(H)*J == 1, "affine Hessian determinant")


def networks():
    q = [F(1, 4)]*4
    u = [1, -1, 1, -1]
    Pi = add(eye(4), outer([1]*4, q), -1)
    game = add(scale(-8, Pi), outer(u, u), 3)
    square = cycle(4, [0, 1, 2, 3])
    triangle = cycle(4, [0, 1, 2])
    check(gap(game, q) == 3 and mv(game, q) == [0]*4, "square placement")
    check(mv(square, u) == [0]*4 and mv(game, u) == [4*a for a in u],
          "fixed expanding direction")
    check(mv(square, q) == mv(triangle, q) == [0]*4, "circulations")
    check(det([[square[2][3], triangle[2][3]], [square[2][0], triangle[2][0]]]) != 0,
          "independent cycles after chord")
    J = jac(add(game, triangle, 8), q)
    # Four values determine the cubic.
    for a in range(4):
        check(det(add(scale(a, eye(3)), J, -1)) == a**3+3*a*a+12*a+8, "chord cubic")
    check(min(3, 12, 8, 3*12-8) > 0, "Routh-Hurwitz")
    # On a path the demands force both scaled edge entries in sequence.
    for demands in ([2, -1, -1], [0, 0, 0]):
        a, b = demands[0], -demands[2]
        H = [[0, a, 0], [-a, 0, b], [0, -b, 0]]
        B = mat(3, lambda i, j: H[i][j]/(x[i]*x[j]))
        check([u*v for u, v in zip(x, mv(B, x))] == demands, "tree routing")
    adverse(mv(square, u) == [0]*4 and mv(jac(game, q), u[:3]) == u[:3],
            "one cycle does not suffice on the square")
    adverse(det(jac(A, p)) < 0 and mv(A, p) == [0]*3,
            "path has unique unstable placement")
    v = [welfare(diag([1, 0, 0]), p)-a for a in mv(diag([1, 0, 0]), p)]
    adverse(dot(v, p) == 0 and p[0]*v[0] != 0, "isolated type violates component balance")


def controls():
    adverse(welfare(eye(3), p) > 0, "non-skew diagonal leaks welfare")
    H = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    adverse(tr(H) == 0 and welfare(H, p) != 0, "pure states alone miss leakage")
    adverse(welfare(diag([1, -1, 0]), p) == 0 and welfare(diag([1, -1, 0]), x) != 0,
            "target-only balance fails elsewhere")
    adverse(flow(cyclic(x), p) != [0]*3, "skew transfer can move a rest point")
    adverse(gap(eye(3), p) < 0 and tr(jac(eye(3), p)) > 0, "negative surplus expansion")
    adverse(gap(K, p) == 0 and det(jac(K, p)) > 0, "zero surplus permits centers")
    adverse(det(jac(mul(diag([1, 1, 0]), K), p)) == F(1, 81),
            "positive determinant allows a zero row")
    adverse(det(jac(mul(diag([1, 1, -1]), K), p)) < 0, "critical saddle")
    adverse(det(jac(mul(diag([1, 1, -F(1, 2)]), K), p)) == 0,
            "nonzero row factors can have zero reciprocal mean")
    adverse(det(jac(add(A, K, 5), p)) < 0, "subthreshold saddle")
    adverse(det(jac(add(A, K, 6), p)) == 0, "threshold equality is singular")
    M = add(A, K, 9)
    adverse(flow(M, [F(3, 8), 0, F(5, 8)]) == [0]*3 and det(jac(M, p)) > 0,
            "intermediate gain admits boundary equilibrium")
    adverse(gap(A, [F(49, 100)]*2+[F(1, 50)]) < 0 and gap(A, p) > 0,
            "global certificate allows negative surplus elsewhere")
    adverse(welfare(A, [1, -1, 0]) > 0 and det(jac(M, p)) > 0,
            "interior stabilization need not imply ESS")
    adverse(jac(eye(2), [F(1, 2)]*2)[0][0] > 0, "two-type non-ESS expands")
    adverse(det(jac(add(A, K, F(13, 2)), p)) < gap(A, p)**2/4,
            "Hurwitz gain can miss optimal rate")
    # A Frobenius witness commuting with K annihilates the commutator range.
    E = cycle(4, [0, 1, 2, 3])
    E = mat(4, lambda i, j: E[i][j] if i//2 == j//2 else 0)
    for R, label in [(mat(4, lambda i, j: abs(i-j) == 2), "resonant frequencies"),
                     (diag([1, 1, -1, -1]), "nonzero block traces")]:
        rotation = E if label.startswith("resonant") else mul(diag([1, 1, 2, 2]), E)
        adverse(mul(R, rotation) == mul(rotation, R) and tr(mul(R, R)) > 0, label)
    adverse(det(add(eye(2), jac(add(A, K, 24), p))) > 1,
            "Euler step can expand a stable focus")
    adverse(flow(K, [1, 0, 0]) == [0]*3, "vertices prevent closed-simplex attraction")


def moments():
    # Invert the two independent stationarity constraints plus m12 fixed.
    for target in (p, x):
        a, b, c = target
        check(det([[c, -b, 0], [c, 0, -a], [1, 0, 0]]) != 0, "moment uniqueness")
        for k in (F(1, 7), F(3, 5)):
            cov = scale(k, add(diag(target), outer(target, target), -1))
            second = add(cov, outer(target, target))
            check(mv(second, [1]*3) == target, "moment row sums")
            check(all(dot(r, s) == 0 for r, s in zip(second, cyclic(target))),
                  "stationary pair moments")
            check(tr(mul(A, cov)) == -k*gap(A, target), "drift contraction")


def step(f, y, h):
    def shift(v, a):
        return [x+a*z for x, z in zip(y, v)]
    k1 = f(y)
    k2 = f(shift(k1, h/2))
    k3 = f(shift(k2, h/2))
    k4 = f(shift(k3, h))
    return [x+h*(a+2*b+2*c+d)/6 for x, a, b, c, d in zip(y, k1, k2, k3, k4)]


def numerics():
    for tau in (24, -24, 9):
        M = [list(map(float, r)) for r in add(A, K, tau)]
        for seed in ([.85, .10, .05], [.03, .45, .52]):
            y = seed
            for _ in range(8000):
                y = step(lambda v: flow(M, v), y, .005)
                y = [a/sum(y) for a in y]
            error = max(abs(a-1/3) for a in y)
            check(min(y) > 0 and error < 1e-8, f"gain {tau} seed {seed} error {error:.2e}",
                  "numerical")

    for target in ([1/3]*3, [.5, .3, .2], [.17, .22, .61]):
        a, b, c = target
        C = cyclic(target)
        for delta in (.04, .12):
            seed = [a+delta, b, c-delta]
            y = seed+[0.]*10

            def rhs(v):
                z = [s-t for s, t in zip(v, target)]
                return ([s*w for s, w in zip(v, mv(C, v))] +
                        [s*t for s in z for t in z] + [welfare(A, z)])

            h = .01
            for i in range(30000):
                w = step(rhs, y, h)
                if y[1] > b >= w[1] and w[0] > a:
                    lo, hi = 0., h
                    for _ in range(40):
                        mid = (lo+hi)/2
                        if step(rhs, y, mid)[1] > b:
                            lo = mid
                        else:
                            hi = mid
                    y = step(rhs, y, hi)
                    period = i*h+hi
                    break
                y = w
            else:
                raise ArithmeticError("no return")
            cov = [v/period for v in y[3:12]]
            k = cov[0]/(a*(1-a))
            errors = [abs(cov[3*i+j]-k*u*((i == j)-v))
                      for i, u in enumerate(target) for j, v in enumerate(target)]
            errors += [abs(y[-1]/period+k*gap(A, target))]
            errors += [abs(u-v) for u, v in zip(y, seed)]
            level = sum(u*log(u/v) for u, v in zip(target, seed))
            check(0 < k < 1 and max(errors) < 1e-9,
                  f"orbit {target} h={level:.5f} period={period:.5f} max error={max(errors):.2e}",
                  "numerical")


if __name__ == "__main__":
    rotation_checks()
    for n in range(2, 6):
        certificates(n)
    planar()
    centers()
    networks()
    controls()
    moments()
    numerics()
    check(counts["adverse"] >= 18, "negative control coverage")
    print("PASS", counts, "total", sum(counts.values()))

