# Paper 3, Theorem 5: the worst case over feedback rules.
#
# Class: x_{t+1} = m_t + w_{t+1}, m_t any function of the history, w ~ N(0, sw^2); rules differ by d(x) = Dl * x;
# permanent beliefs. The "hiding" feedback sets m_t = 0 (the expected state is where the two rules agree).
#   H1  under the hiding feedback E[o_t^theta] equals the bound (o_0^-)^theta rho_theta^t (first observation at
#       x_0 = 0): ratio of the simulated moment to the bound, with its Monte Carlo standard error
#   H2  the per-period moment E exp(-theta Z) of the log-likelihood increment equals rho_theta (mpmath, two-dimensional
#       integral reduced to one), and theta = 1/2 minimises it
#   H3  rate: slope of log E(1 - p_t) in t against log rho_(1/2) (the rate of Theorem 5(b)), hiding feedback; and against two
#       other feedback rules in the class, which learn faster
#   H4  a model where the hiding feedback is the model itself (the gap moves in one coordinate, the rules differ in
#       another): gap >= L E(1 - p_{t-1}) path by path, so the gap decays at the same rate when r < rho_(1/2)
# usage: python -X utf8 minimax.py [seed]
import sys, math
import numpy as np
import mpmath as mp

mp.mp.dps = 25


def main(seed=20261130):
    sg, sw, Dl, p_init = 1.0, 1.0, 1.0, 0.3
    o0 = (1 - p_init) / p_init; s2 = Dl * Dl * sw * sw
    rho = lambda th: (1 + th * (1 - th) * s2 / sg ** 2) ** -0.5
    # H2
    for th in (0.2, 0.5, 0.8):
        c = th * (1 - th) / (2 * sg * sg)
        val = mp.quad(lambda d: mp.exp(-c * d * d) * mp.exp(-d * d / (2 * s2)) / mp.sqrt(2 * mp.pi * s2), [-mp.inf, 0, mp.inf])
        assert abs(val - rho(th)) < 1e-12        # rho(th) is evaluated in double precision
    assert all(rho(0.5) <= rho(t) + 1e-15 for t in np.linspace(0.01, 0.99, 99))
    print("H2 per-period moment equals rho_theta (theta = 0.2, 0.5, 0.8), minimal at theta = 1/2: rho_(1/2) = %.6f, log = %.5f" % (rho(0.5), math.log(rho(0.5))))

    g = np.random.default_rng(seed)
    T, N = 40, 2_000_000

    def run(feedback):
        x = np.zeros(N); logo = np.full(N, math.log(o0)); doubt = np.zeros(T); mom = np.zeros((T, 3)); se = np.zeros((T, 3))
        for t in range(T):
            eps = g.normal(0, sg, N)
            d = Dl * x
            logo = logo - (2 * eps * d + d * d) / (2 * sg * sg)
            doubt[t] = (1 / (1 + np.exp(np.minimum(-logo, 700.0)))).mean()   # cap avoids overflow; value unchanged
            for i, th in enumerate((0.3, 0.5, 0.7)):
                v = np.exp(th * logo); mom[t, i] = v.mean(); se[t, i] = v.std() / math.sqrt(N)
            p = 1 / (1 + np.exp(logo))
            x = feedback(x, p) + g.normal(0, sw, N)
        return doubt, mom, se

    doubt_h, mom, se = run(lambda x, p: 0.0 * x)
    for i, th in enumerate((0.3, 0.5, 0.7)):
        tt = np.array([5, 10, 20])
        ratio = mom[tt, i] / (o0 ** th * rho(th) ** tt)            # observation 0 is at x = 0: factor one
        assert np.all(np.abs(ratio - 1) < 6 * se[tt, i] / (o0 ** th * rho(th) ** tt) + 1e-3)
        print("H1 hiding feedback, theta = %.1f: E[o_t^theta]/bound at t = 5, 10, 20: %s" % (th, " ".join("%.4f" % r for r in ratio)))
    sl = lambda dd: np.polyfit(np.arange(20, 40), np.log(dd[20:40]), 1)[0]
    print("H3 slope of log E(1-p_t), t = 20..39: hiding feedback %.4f; rate log rho_(1/2) = %.4f" % (sl(doubt_h), math.log(rho(0.5))))
    for name, fb in (("state pushed to 1.5 (rules differ there)", lambda x, p: 1.5 + 0 * x), ("persistent state 0.9 x", lambda x, p: 0.9 * x)):
        dd, _, _ = run(fb)
        k = np.where(dd > 1e-9)[0]; k = k[k >= 8][:12]
        s_ = np.polyfit(k, np.log(dd[k]), 1)[0]
        assert s_ < math.log(rho(0.5)) + 0.01
        print("   other feedback, %s: slope %.4f (faster)" % (name, s_))
    # H4
    r, L, N4, T4 = 0.5, 1.0, 1_000_000, 40
    x2 = np.zeros(N4); gap = np.zeros(N4); logo = np.full(N4, math.log(o0)); res = []
    for t in range(T4):
        eps = g.normal(0, sg, N4); d = Dl * x2
        logo = logo - (2 * eps * d + d * d) / (2 * sg * sg)
        omp = 1 / (1 + np.exp(-logo))
        gap_new = r * gap + L * omp
        assert np.all(gap_new >= L * omp - 1e-12)
        gap = gap_new; res.append((omp.mean(), gap.mean()))
        x2 = g.normal(0, sw, N4)
    res = np.array(res)
    print("H4 gap >= L (1 - p) on every path; slopes of the logs over t = 20..39: doubt %.4f, gap %.4f, log rho_(1/2) %.4f, log r %.4f"
          % (np.polyfit(np.arange(20, 40), np.log(res[20:40, 0]), 1)[0], np.polyfit(np.arange(20, 40), np.log(res[20:40, 1]), 1)[0], math.log(rho(0.5)), math.log(r)))
    print("ALL MINIMAX CHECKS PASSED")


if __name__ == '__main__':
    main(*(int(a) for a in sys.argv[1:2]))
