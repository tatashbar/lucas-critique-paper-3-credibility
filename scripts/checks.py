# Checks for Paper 3 (bounds on the speed and cost of acquiring credibility). Statement numbers are those of the paper.
#
# PART A  exact / high-precision checks of the formulas
#   A1  Proposition 1: posterior log-odds recursion equals Bayes' rule step by step (exact rationals for the odds)
#   A2  Lemma 1: E[Lambda^theta] = exp(-theta(1-theta) d^2 / (2 sigma^2)) for the Gaussian likelihood ratio
#       (mpmath quadrature, 30 digits), and E[Lambda] = 1
#   A3  Lemma 2: E exp(-c X^2) = (1+2 c s^2)^(-1/2) exp(-c mu^2/(1+2 c s^2)) for X ~ N(mu, s^2) (quadrature)
#   A4  Lemma 3: the prediction step with subjective switching: predicted odds <= (o (1-q01) + q10)/(1-q10) (exact),
#       and (a o + h)^theta <= a^theta o^theta + h^theta
#   A5  the double sum: sum_t delta^t sum_{j<t} r^(t-1-j) rho^j = delta/((1-delta r)(1-delta rho)) (exact, partial sums)
#   A6  Proposition 2: lower bound (1/2) Phi(.) <= E(1-p_t) <= sqrt(o) exp(-t d^2/(8 sigma^2)) for a constant gap d,
#       with E(1-p_t) computed by quadrature
# PART B  Monte Carlo on a feedback model (synthetic; fixed seed). Linear state equation
#       x_{t+1} = A x_t - Bc u_t - L (1 - p_t) + w_{t+1},  u_t = phi1 x_t + eps_t,  doubted rule phi0 x
#   B1  pathwise identity x^cert_t - x^learn_t = L sum_{j<t} rr^(t-1-j) (1 - p_j), rr = A - Bc phi1
#   B2  Theorem 1: E(1-p_t) against the bound, permanent beliefs and with a subjective reversal hazard, several theta
#   B3  Theorem 2: E|x^learn - x^cert| and the discounted gap against their bounds
#   B4  Theorem 3(a): the trap. Rules that differ only for x > 0, bounded shocks, L(1-p0) >= wbar: the belief
#       never moves and the gap tends to L(1-p0)/(1-r); just below the threshold learning takes place
#   B5  Theorem 3(b): r >= 1 with an exogenous informative signal: beliefs converge, the gap does not vanish
# usage: python -X utf8 checks.py [seed]
import sys, random, math
from fractions import Fraction as Fr
import numpy as np
import mpmath as mp

mp.mp.dps = 30


def part_A(seed):
    rng = random.Random(seed)
    # A1
    for _ in range(300):
        p = Fr(rng.randint(1, 99), 100); odds = p / (1 - p)
        for _ in range(6):
            l1, l0 = Fr(rng.randint(1, 50), 7), Fr(rng.randint(1, 50), 7)      # likelihoods of the observation
            p = p * l1 / (p * l1 + (1 - p) * l0)                                 # Bayes
            odds = odds * l1 / l0                                                 # odds recursion
            assert p / (1 - p) == odds
    print("A1 odds recursion = Bayes' rule: 300 chains of 6 steps, exact")
    # A2
    for _ in range(40):
        d = mp.mpf(rng.uniform(-3, 3)); sg = mp.mpf(rng.uniform(0.3, 2)); th = mp.mpf(rng.uniform(0.05, 0.95))
        lam = lambda e: mp.exp(-(2 * e * d + d * d) / (2 * sg * sg))
        dens = lambda e: mp.exp(-e * e / (2 * sg * sg)) / (sg * mp.sqrt(2 * mp.pi))
        v = mp.quad(lambda e: lam(e) ** th * dens(e), [-mp.inf, 0, mp.inf])
        assert abs(v - mp.exp(-th * (1 - th) * d * d / (2 * sg * sg))) < mp.mpf(10) ** -20
        assert abs(mp.quad(lambda e: lam(e) * dens(e), [-mp.inf, 0, mp.inf]) - 1) < mp.mpf(10) ** -20
    print("A2 E[Lambda^theta] = exp(-theta(1-theta) d^2/(2 sigma^2)), E[Lambda] = 1: 40 instances, error < 1e-20")
    # A3
    for _ in range(40):
        mu = mp.mpf(rng.uniform(-3, 3)); s = mp.mpf(rng.uniform(0.2, 2)); c = mp.mpf(rng.uniform(0.05, 3))
        v = mp.quad(lambda x: mp.exp(-c * x * x) * mp.exp(-(x - mu) ** 2 / (2 * s * s)) / (s * mp.sqrt(2 * mp.pi)), [-mp.inf, mu, mp.inf])
        f = (1 + 2 * c * s * s) ** mp.mpf(-0.5) * mp.exp(-c * mu * mu / (1 + 2 * c * s * s))
        assert abs(v - f) < mp.mpf(10) ** -20 and f <= (1 + 2 * c * s * s) ** mp.mpf(-0.5)
    print("A3 Gaussian formula for E exp(-c X^2) and its bound: 40 instances, error < 1e-20")
    # A4
    for _ in range(2000):
        p = Fr(rng.randint(1, 999), 1000); q01 = Fr(rng.randint(0, 300), 1000); q10 = Fr(rng.randint(0, 300), 1000)
        o = (1 - p) / p
        pbar = p * (1 - q10) + (1 - p) * q01
        obar = (1 - pbar) / pbar
        a, h = (1 - q01) / (1 - q10), q10 / (1 - q10)
        assert obar <= a * o + h
        th = rng.uniform(0.05, 0.95)
        assert float(a * o + h) ** th <= float(a) ** th * float(o) ** th + float(h) ** th + 1e-12
    print("A4 prediction step: predicted odds <= a o + h (exact) and subadditivity of the power: 2000 instances")
    # A5
    for _ in range(200):
        dl, r, rho = Fr(rng.randint(1, 99), 100), Fr(rng.randint(0, 99), 100), Fr(rng.randint(1, 99), 100)
        T = 400
        inner = Fr(0); tot = Fr(0); dp = Fr(1)
        for t in range(1, T):                       # inner_t = sum_{j<t} r^(t-1-j) rho^j = r*inner_{t-1} + rho^(t-1)
            inner = r * inner + rho ** (t - 1); dp *= dl
            tot += dp * inner
        lim = dl / ((1 - dl * r) * (1 - dl * rho))
        assert tot <= lim
        if dl <= Fr(9, 10):
            assert float(lim - tot) < 1e-9 * float(lim)
    print("A5 double geometric sum: partial sums below and close to delta/((1-delta r)(1-delta rho)): 200 instances")
    # A6
    worst = 0
    for _ in range(12):
        d = rng.uniform(0.3, 1.5); sg = rng.uniform(0.5, 1.5); p0 = rng.uniform(0.05, 0.9); o0 = (1 - p0) / p0
        for t in (1, 3, 8, 20):
            m_, v_ = t * d * d / (2 * sg * sg), t * d * d / (sg * sg)       # log-odds gain ~ N(m, v) under the true regime
            dens = lambda z: mp.exp(-(z - m_) ** 2 / (2 * v_)) / mp.sqrt(2 * mp.pi * v_)
            val = mp.quad(lambda z: dens(z) / (1 + mp.exp(z) / o0), [m_ - 12 * mp.sqrt(v_), m_, m_ + 12 * mp.sqrt(v_)])
            up = min(1 - p0, math.sqrt(o0) * math.exp(-t * d * d / (8 * sg * sg)))
            lo = 0.5 * float(mp.ncdf((math.log(o0) - m_) / math.sqrt(v_)))
            assert lo <= val <= up * (1 + 1e-12)
            worst = max(worst, float(val) / up)
    print("A6 constant gap: (1/2) Phi(.) <= E(1-p_t) <= min(1-p0, sqrt(o) exp(-t d^2/(8 sigma^2))): 48 cases (largest ratio value/upper %.3f)" % worst)


def simulate(g, T, N, A, Bc, L, phi1, phi0, sig, sw, p0, q01=0.0, q10=0.0, x0=0.0):
    x = np.full(N, x0); xc = np.full(N, x0)
    pprior = np.full(N, p0)
    one_minus_p = np.zeros((T, N)); gap = np.zeros((T + 1, N)); rr = A - Bc * phi1
    acc = np.zeros(N)
    for t in range(T):
        eps = g.normal(0, sig, N); w = g.normal(0, sw, N)
        u = phi1 * x + eps
        d = (phi1 - phi0) * x
        lam = np.exp(-(2 * eps * d + d * d) / (2 * sig * sig))            # f0/f1 at the observed u
        o = (1 - pprior) / pprior * lam
        p = 1 / (1 + o)
        one_minus_p[t] = 1 - p
        acc = rr * acc + L * (1 - p)                                         # L sum_j rr^(t-j) (1-p_j)
        uc = phi1 * xc + eps
        x = A * x - Bc * u - L * (1 - p) + w
        xc = A * xc - Bc * uc + w
        gap[t + 1] = xc - x
        assert np.max(np.abs(gap[t + 1] - acc)) < 1e-8                       # B1 pathwise identity
        pprior = p * (1 - q10) + (1 - p) * q01
    return one_minus_p, gap


def part_B(seed):
    g = np.random.default_rng(seed)
    A, Bc, L, phi1, phi0, sig, sw, p0, T, N = 0.9, 0.2, 1.0, 1.5, 0.5, 1.0, 0.7, 0.3, 60, 200_000
    rr = A - Bc * phi1; r = abs(rr); s2 = (phi1 - phi0) ** 2 * sw * sw
    omp, gap = simulate(g, T, N, A, Bc, L, phi1, phi0, sig, sw, p0)
    print("B1 pathwise identity for the gap: holds on %d paths, %d periods (tolerance 1e-8); contraction r = %.2f" % (N, T, r))
    o0 = (1 - p0) / p0
    m = omp.mean(axis=1)
    for th in (0.3, 0.5, 0.7):
        rho = (1 + th * (1 - th) * s2 / sig ** 2) ** -0.5
        bound = np.minimum(1 - p0, o0 ** th * rho ** np.arange(T))
        assert np.all(m <= bound * 1.01 + 3e-3)
        print("B2 permanent beliefs, theta = %.1f: rho = %.4f; E(1-p_t) at t = 0, 5, 20, 50: %s; bound: %s"
              % (th, rho, " ".join("%.4f" % m[t] for t in (0, 5, 20, 50)), " ".join("%.4f" % bound[t] for t in (0, 5, 20, 50))))
    th = 0.5; rho = (1 + th * (1 - th) * s2 / sig ** 2) ** -0.5
    eb = np.array([L * sum(r ** (t - 1 - j) * min(1 - p0, o0 ** th * rho ** j) for j in range(t)) for t in range(T + 1)])
    e = np.abs(gap).mean(axis=1)
    assert np.all(e <= eb * 1.01 + 3e-3)
    dl = 0.95
    dH = sum(dl ** t * gap[t].mean() for t in range(T + 1)); dHb = L * o0 ** th * dl / ((1 - dl * r) * (1 - dl * rho))
    print("B3 E|x_cert - x_learn| at t = 1, 5, 20, 50: %s; bound: %s" % (" ".join("%.4f" % e[t] for t in (1, 5, 20, 50)), " ".join("%.4f" % eb[t] for t in (1, 5, 20, 50))))
    print("   discounted gap (delta = 0.95, H = %d): %.4f; closed-form bound %.4f" % (T, dH, dHb))
    assert abs(dH) <= dHb
    for q10 in (0.01, 0.05):
        q01 = 0.0
        omp2, gap2 = simulate(g, 200, 50_000, A, Bc, L, phi1, phi0, sig, sw, p0, q01, q10)
        m2 = omp2.mean(axis=1); a_, h_ = (1 - q01) / (1 - q10), q10 / (1 - q10)
        best = None
        for th in np.linspace(0.05, 0.95, 91):
            rho = (1 + th * (1 - th) * s2 / sig ** 2) ** -0.5
            if rho * a_ ** th < 1:
                fl = rho * h_ ** th / (1 - rho * a_ ** th)
                tt = np.arange(200)
                bnd = (rho * a_ ** th) ** tt * o0 ** th + fl
                assert np.all(m2 <= bnd * 1.01 + 3e-3)
                best = fl if best is None else min(best, fl)
        print("B2 subjective reversal hazard q10 = %.2f: long-run doubt E(1-p_t), t in 150..199: %.4f; best floor of the bound over theta: %.4f"
              % (q10, m2[150:].mean(), best))
    # B4 trap
    r_, L_, p0_, wbar, Dl, T4, N4 = 0.8, 1.0, 0.5, 0.5, 1.0, 400, 20_000
    for label, Lv in (("L(1-p0) = wbar (trap)", wbar / (1 - p0_)), ("L(1-p0) = 0.3 wbar (no trap)", 0.3 * wbar / (1 - p0_))):
        x = np.zeros(N4); xc = np.zeros(N4); p = np.full(N4, p0_); moved = np.zeros(N4, bool)
        for t in range(T4):
            eps = g.normal(0, 1.0, N4); w = g.uniform(-wbar, wbar, N4)
            d = Dl * np.maximum(x, 0.0)
            o = (1 - p) / p * np.exp(-(2 * eps * d + d * d) / 2.0); pn = 1 / (1 + o)
            moved |= (pn != p); p = pn
            x = r_ * x - Lv * (1 - p) + w; xc = r_ * xc + w
        print("B4 %s: paths on which the belief ever moved: %d of %d; mean belief at the end %.4f; mean gap %.4f (limit in the trap L(1-p0)/(1-r) = %.4f)"
              % (label, moved.sum(), N4, p.mean(), (xc - x).mean(), Lv * (1 - p0_) / (1 - r_)))
        if "(trap)" in label:
            assert moved.sum() == 0 and abs((xc - x).mean() - Lv * (1 - p0_) / (1 - r_)) < 1e-6
        else:
            assert moved.sum() > 0.9 * N4
    # B5 instability
    for rv in (0.9, 1.0, 1.05):
        d, sg, T5, N5 = 1.0, 1.0, 80, 100_000
        eps = g.normal(0, sg, (T5, N5)); lo = np.log((1 - 0.3) / 0.3) + np.cumsum(-(2 * eps * d + d * d) / (2 * sg * sg), axis=0)
        omp5 = 1 / (1 + np.exp(-lo))
        gp = np.zeros(N5)
        for t in range(T5):
            gp = rv * gp + 1.0 * omp5[t]
        print("B5 r = %.2f, exogenous signal: E(1-p_t) at t = 79 is %.2e; mean gap at t = 80 is %.4f" % (rv, omp5[-1].mean(), gp.mean()))


def main(seed=20261130):
    print("seed %d" % seed)
    part_A(seed); part_B(seed)
    print("ALL CHECKS PASSED")


if __name__ == '__main__':
    main(*(int(a) for a in sys.argv[1:2]))
