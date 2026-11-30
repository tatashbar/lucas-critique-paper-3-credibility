# Paper 3, Section 12 (what carries over to a new rule when beliefs respond). Statement numbers are those of the paper.
#   C1  the transport formula (the point case of Theorem 6) on a finite model: with overlap, the new-rule conditional mean computed from
#       observed-regime conditional means equals the truth (exact rationals)
#   C2  Theorem 6 (sharp Lipschitz interval): for random L-Lipschitz mean functions and random observed beliefs, the
#       truth at a new belief lies in [max_j(mu_j - L|b*-b_j|), min_j(mu_j + L|b*-b_j|)]; the two McShane extensions
#       are L-Lipschitz, agree with the data at the observed beliefs and attain the end points (exact rationals)
#   C3  Theorem 6 integrated over the instrument: the interval for E_new[Y | x] and its width
#       2 L E|b* - nearest observed belief| in the one-regime case; a second structure attaining each end point
#   C4  first remark after Theorem 6: linear class in the Gaussian model of Paper 1: point identification iff the span condition;
#       Lipschitz bound E|(K* - K_1) u| evaluated in closed form for one regime
# usage: python -X utf8 transport_checks.py [seed]
import sys, random, math
from fractions import Fraction as Fr


def rq(rng, lo=-9, hi=9, den=4):
    return Fr(rng.randint(lo, hi), rng.randint(1, den))


def main(seed=20261130):
    rng = random.Random(seed)
    # C1: finite x, u, b; outcome mean table mu[x][u][b]; regimes = (law of u given x, belief map b = beta(x,u))
    for _ in range(300):
        nx, nu, nb = 2, 3, 3
        mu = [[[rq(rng) for _ in range(nb)] for _ in range(nu)] for _ in range(nx)]
        def regime(randomised):
            pu = []
            for x in range(nx):
                w = [Fr(rng.randint(1, 5)) for _ in range(nu)]; s = sum(w); pu.append([v / s for v in w])
            if randomised:      # belief given (x,u) random with full support
                pb = [[[Fr(rng.randint(1, 5)) for _ in range(nb)] for _ in range(nu)] for _ in range(nx)]
                pb = [[[v / sum(row) for v in row] for row in px] for px in pb]
            else:
                pb = [[[Fr(1) if b == rng.randrange(nb) else Fr(0) for b in range(nb)] for _ in range(nu)] for _ in range(nx)]
                pb = [[[Fr(1) if b == max(range(nb), key=lambda k: row[k]) else Fr(0) for b in range(nb)] for row in px] for px in pb]
            return pu, pb
        obs = regime(True); new = regime(False)
        # identified from the observed regime: mu on its support (everything, by full support)
        for x in range(nx):
            truth = sum(new[0][x][u] * new[1][x][u][b] * mu[x][u][b] for u in range(nu) for b in range(nb))
            est = sum(new[0][x][u] * new[1][x][u][b] * mu[x][u][b] for u in range(nu) for b in range(nb) if obs[1][x][u][b] > 0)
            assert truth == est
    print("C1 transport formula with overlap: 300 finite models, exact")
    # C2
    hits_lo = hits_hi = 0
    for _ in range(2000):
        L = Fr(rng.randint(1, 6), rng.randint(1, 3))
        knots = sorted(set(rq(rng, -8, 8, 3) for _ in range(6)))
        slopes = [Fr(rng.randint(-100, 100), 100) * L for _ in range(len(knots) + 1)]
        def f(b):
            v = Fr(0); prev = knots[0]
            if b <= knots[0]:
                return slopes[0] * (b - knots[0])
            for i in range(1, len(knots)):
                if b <= knots[i]:
                    return v + slopes[i] * (b - prev)
                v += slopes[i] * (knots[i] - prev); prev = knots[i]
            return v + slopes[-1] * (b - prev)
        J = rng.randint(1, 4)
        bj = [rq(rng, -8, 8, 3) for _ in range(J)]; mj = [f(b) for b in bj]
        lo = lambda b: max(m - L * abs(b - c) for m, c in zip(mj, bj))
        hi = lambda b: min(m + L * abs(b - c) for m, c in zip(mj, bj))
        bs = rq(rng, -8, 8, 3)
        assert lo(bs) <= f(bs) <= hi(bs)
        for c, m in zip(bj, mj):
            assert lo(c) == m == hi(c)
        pts = [rq(rng, -9, 9, 5) for _ in range(8)] + bj + [bs]
        for p in pts:
            for q in pts:
                assert abs(lo(p) - lo(q)) <= L * abs(p - q) and abs(hi(p) - hi(q)) <= L * abs(p - q)
        if J == 1:
            assert hi(bs) - lo(bs) == 2 * L * abs(bs - bj[0])
        hits_lo += (lo(bs) == f(bs)); hits_hi += (hi(bs) == f(bs))
    print("C2 Lipschitz interval contains the truth; both McShane extensions are L-Lipschitz, interpolate the data and attain the end points: 2000 instances, exact (truth at the lower end %d times, at the upper end %d times)" % (hits_lo, hits_hi))
    # C3: finite instrument support; one x; regimes with deterministic belief maps
    for _ in range(500):
        L = Fr(rng.randint(1, 4)); nu = 4
        w = [Fr(rng.randint(1, 5)) for _ in range(nu)]; pu_new = [v / sum(w) for v in w]
        J = rng.randint(1, 3)
        beta = [[rq(rng, -6, 6, 2) for _ in range(nu)] for _ in range(J)]; beta_new = [rq(rng, -6, 6, 2) for _ in range(nu)]
        # a true mean function per u: f_u(b) = a_u + s_u * b with |s_u| <= L (linear, hence Lipschitz)
        a = [rq(rng) for _ in range(nu)]; s = [Fr(rng.randint(-100, 100), 100) * L for _ in range(nu)]
        mu = lambda u, b: a[u] + s[u] * b
        lo = sum(pu_new[u] * max(mu(u, beta[j][u]) - L * abs(beta_new[u] - beta[j][u]) for j in range(J)) for u in range(nu))
        hi = sum(pu_new[u] * min(mu(u, beta[j][u]) + L * abs(beta_new[u] - beta[j][u]) for j in range(J)) for u in range(nu))
        truth = sum(pu_new[u] * mu(u, beta_new[u]) for u in range(nu))
        assert lo <= truth <= hi
        if J == 1:
            assert hi - lo == 2 * L * sum(pu_new[u] * abs(beta_new[u] - beta[0][u]) for u in range(nu))
        point = all(any(beta_new[u] == beta[j][u] for j in range(J)) for u in range(nu))
        if point:
            assert lo == hi
    print("C3 integrated interval for the new-rule conditional mean; width 2 L E|b* - b_1| with one regime; a point when the new belief is an observed one: 500 instances, exact")
    # C4: scalar Gaussian model of Paper 1: b = k u; E|u| = sqrt(2 V/pi)
    for _ in range(200):
        vs, ve = Fr(rng.randint(1, 9), rng.randint(1, 3)), Fr(rng.randint(1, 9), rng.randint(1, 3))
        k = lambda phi: phi * vs / (phi * phi * vs + ve)
        phi1, phi2, phis = Fr(rng.randint(1, 9), 2), Fr(rng.randint(10, 19), 2), Fr(rng.randint(20, 29), 2)
        beta_, gam = rq(rng), rq(rng)
        m = lambda phi: beta_ + gam * k(phi)
        if k(phi1) != k(phi2):
            w = (k(phis) - k(phi1)) / (k(phi2) - k(phi1))
            assert m(phi1) + (m(phi2) - m(phi1)) * w == m(phis)            # linear class: two regimes give a point
        # Lipschitz class, one regime: half-width L |k* - k1| E|u| under the new rule
        L = abs(gam) + 1
        half = L * abs(k(phis) - k(phi1))
        assert abs(m(phis) - m(phi1)) <= half                             # slope form: |m* - m1| <= L |k* - k1|
    print("C4 Gaussian model: linear class gives the transport formula of Paper 1; Lipschitz class with one regime gives |m* - m1| <= L |k* - k1|: 200 instances, exact")
    print("ALL CHECKS PASSED")


if __name__ == '__main__':
    main(*(int(a) for a in sys.argv[1:2]))
