# Paper 3, Theorem 4: a quantitative version of a "modest" intervention.
#
# The old rule pi_0 stays in force. The policymaker adds deviations v_t to it: u_t = pi_0(x_t) + v_t + eps_t.
# The public does not know of the intervention; it entertains that the rule may have changed to pi_1 = pi_0 + d(x)
# (initial probability p_init, odds om = p_init/(1 - p_init)) and updates by Bayes' rule.
#   G1  E[(f1/f0)^theta] = exp(theta d (2 v - (1 - theta) d)/(2 sigma^2)) <= exp(theta v^2/(2 sigma^2 (1 - theta)))
#       (mpmath quadrature; the maximum over d is at d = v/(1 - theta))
#   G2  Monte Carlo with state feedback and a state-dependent d: E p_t <= om^theta exp(theta I_t/(2 sigma^2 (1-theta))),
#       I_t = sum_{j<=t} v_j^2; the gap to the path with belief zero is at most L/(1 - r) times this
#   G3  the threshold: the largest energy I for which the bound certifies a gap below a tolerance, and the simulated
#       gap at that energy for three shapes of intervention with the same energy
# usage: python -X utf8 modest.py [seed]
import sys, random, math
import numpy as np
import mpmath as mp

mp.mp.dps = 30


def main(seed=20261130):
    rng = random.Random(seed)
    for _ in range(40):
        d, v, sg, th = (mp.mpf(rng.uniform(-2, 2)), mp.mpf(rng.uniform(-2, 2)), mp.mpf(rng.uniform(0.4, 2)), mp.mpf(rng.uniform(0.05, 0.95)))
        lr = lambda e: mp.exp((2 * (v + e) * d - d * d) / (2 * sg * sg))
        dens = lambda e: mp.exp(-e * e / (2 * sg * sg)) / (sg * mp.sqrt(2 * mp.pi))
        val = mp.quad(lambda e: lr(e) ** th * dens(e), [-mp.inf, 0, mp.inf])
        form = mp.exp(th * d * (2 * v - (1 - th) * d) / (2 * sg * sg))
        cap = mp.exp(th * v * v / (2 * sg * sg * (1 - th)))
        assert abs(val - form) < mp.mpf(10) ** -18 and form <= cap * (1 + mp.mpf(10) ** -25)
        dstar = v / (1 - th)
        assert abs(mp.exp(th * dstar * (2 * v - (1 - th) * dstar) / (2 * sg * sg)) - cap) < mp.mpf(10) ** -20
    print("G1 moment of the likelihood ratio under an intervention and its maximum over d: 40 instances, error < 1e-18")

    g = np.random.default_rng(seed)
    r, L, sg, sw, p_init, T, N = 0.7, 1.0, 1.0, 0.5, 0.02, 60, 200_000
    om = p_init / (1 - p_init)

    def run(v):
        x = np.zeros(N); x0 = np.zeros(N); p = np.full(N, p_init)
        Ep = np.zeros(T); gap = np.zeros(T + 1)
        for t in range(T):
            eps = g.normal(0, sg, N); w = g.normal(0, sw, N)
            d = 1.0 + 0.8 * np.tanh(x)                              # the doubted alternative differs by a state-dependent amount
            lr = np.exp((2 * (v[t] + eps) * d - d * d) / (2 * sg * sg))
            o = p / (1 - p) * lr; p = o / (1 + o)
            Ep[t] = p.mean()
            x = r * x + 0.3 * (v[t] + eps) + L * p + w              # beliefs feed back on the state
            x0 = r * x0 + 0.3 * (v[t] + eps) + w                    # the old-regime prediction: belief zero
            gap[t + 1] = np.abs(x - x0).mean()
        return Ep, gap

    shapes = {"4 periods of 1.0": [1.0] * 4, "16 periods of 0.5": [0.5] * 16, "1 period of 2.0": [2.0]}
    for name, vv in shapes.items():
        v = np.array(vv + [0.0] * (T - len(vv))); I = np.cumsum(v * v)
        Ep, gap = run(v)
        best = np.full(T, np.inf)
        for th in np.linspace(0.05, 0.95, 19):
            b = np.minimum(1.0, om ** th * np.exp(th * I / (2 * sg * sg * (1 - th))))
            assert np.all(Ep <= b * 1.01 + 2e-3)
            best = np.minimum(best, b)
        gb = L / (1 - r) * best.max()
        assert gap.max() <= gb * 1.01 + 2e-3
        print("G2 %-18s energy %.1f: max_t E p_t = %.4f (bound %.4f); max_t E|gap| = %.4f (bound %.4f)"
              % (name, I[-1], Ep.max(), best.max(), gap.max(), gb))
    tol = 0.5
    bestI = 0.0
    for th in np.linspace(0.02, 0.98, 97):
        arg = tol * (1 - r) / (L * om ** th)
        if arg > 1:
            bestI = max(bestI, 2 * sg * sg * (1 - th) / th * math.log(arg))
    print("G3 tolerance %.2f on the gap: the bound certifies every intervention with energy up to %.3f sigma^2 (p_init = %.2f, r = %.1f, L = %.1f)"
          % (tol, bestI / sg ** 2, p_init, r, L))
    for name, vv in (("one period", [math.sqrt(bestI)]), ("spread over 10 periods", [math.sqrt(bestI / 10)] * 10)):
        v = np.array(vv + [0.0] * (T - len(vv)))
        Ep, gap = run(v)
        assert gap.max() <= tol
        print("   energy at the threshold, %s: simulated max gap %.4f (tolerance %.2f)" % (name, gap.max(), tol))
    print("ALL MODEST-INTERVENTION CHECKS PASSED")


if __name__ == '__main__':
    main(*(int(a) for a in sys.argv[1:2]))
