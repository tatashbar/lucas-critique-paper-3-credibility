# Paper 3, Section 10: a forward-looking example (Fisher equation, switch of the Taylor coefficient).
#
# Model. Real rate x_t = a x_{t-1} + eta_t (observed). Fisher equation i_t = x_t + Ehat_t[pi_{t+1}]. New rule
# i_t = phi1 pi_t + eps_t; doubted old rule phi0 pi_t + eps_t (phi0, phi1 > 1 > a). Under a rule known to be phi_r
# the rational-expectations solution is pi_t = x_t/(phi_r - a) - eps_t/phi_r, so E_t pi_{t+1} = a x_t/(phi_r - a).
# The public's forecast is the belief-weighted average of the two regime forecasts, with the belief p_{t-1} held
# before date t (anticipated utility: future belief revisions are not internalised):
#     Ehat_t = a x_t (p_{t-1} th1 + (1 - p_{t-1}) th0),  th_r = 1/(phi_r - a).
# Then i_t = x_t + Ehat_t is known before pi_t, and pi_t = (i_t - eps_t)/phi1. Under the hypothesis "rule r" the
# public's predictive density of pi_t given i_t is N(i_t/phi_r, sigma^2/phi_r^2).
#
#   F1  the regime-specific solutions satisfy the Fisher equation and the rule (exact rationals)
#   F2  affinity of the two predictive densities: int f0^theta f1^(1-theta) =
#       s0^(1-theta) s1^theta / sqrt(theta s1^2 + (1-theta) s0^2) * exp(-theta(1-theta) dmu^2 / (2 (theta s1^2 + (1-theta) s0^2)))
#       (mpmath quadrature); hence rho_theta = phi0^-(1-theta) phi1^-theta / sqrt(theta/phi1^2 + (1-theta)/phi0^2) < 1
#   F3  Monte Carlo: E(1 - p_t) <= min(1 - p_init, odds^theta rho_theta^(t+1));
#       pathwise identity pi_learn - pi_cert = a x_t (th0 - th1)(1 - p_{t-1})/phi1;
#       E|gap_t| <= Lbar sd(x) sqrt(E(1 - p_{t-1})) and the bound through F3's first line; discounted sum
# usage: python -X utf8 forward_looking.py [seed]
import sys, random, math
from fractions import Fraction as Fr
import numpy as np
import mpmath as mp

mp.mp.dps = 30


def main(seed=20261130):
    rng = random.Random(seed)
    for _ in range(500):                                             # F1
        a = Fr(rng.randint(1, 9), 10); phi = Fr(rng.randint(11, 40), 10)
        x, e, eta = Fr(rng.randint(-9, 9), 4), Fr(rng.randint(-9, 9), 4), Fr(rng.randint(-9, 9), 4)
        pi = x / (phi - a) - e / phi
        exp_next = a * x / (phi - a)                                 # E_t pi_{t+1}: E x_{t+1} = a x, E eps = 0
        assert phi * pi + e == x + exp_next
    print("F1 regime-specific solution pi = x/(phi - a) - eps/phi solves Fisher equation and rule: 500 instances, exact")
    for _ in range(40):                                              # F2
        th = mp.mpf(rng.uniform(0.05, 0.95)); s0, s1 = mp.mpf(rng.uniform(0.2, 2)), mp.mpf(rng.uniform(0.2, 2))
        m0, m1 = mp.mpf(rng.uniform(-2, 2)), mp.mpf(rng.uniform(-2, 2))
        f = lambda z, m, s: mp.exp(-(z - m) ** 2 / (2 * s * s)) / (s * mp.sqrt(2 * mp.pi))
        v = mp.quad(lambda z: f(z, m0, s0) ** th * f(z, m1, s1) ** (1 - th), [-mp.inf, m0, m1, mp.inf] if m0 < m1 else [-mp.inf, m1, m0, mp.inf])
        den = th * s1 * s1 + (1 - th) * s0 * s0
        form = s0 ** (1 - th) * s1 ** th / mp.sqrt(den) * mp.exp(-th * (1 - th) * (m0 - m1) ** 2 / (2 * den))
        assert abs(v - form) < mp.mpf(10) ** -18 and form <= s0 ** (1 - th) * s1 ** th / mp.sqrt(den) <= 1
    print("F2 affinity of two Gaussian densities with different means and variances: 40 instances, error < 1e-18")

    a, phi1, phi0, sig, sd_eta, p_init, T, N = 0.8, 2.0, 1.2, 0.5, 1.0, 0.3, 80, 200_000
    th1, th0 = 1 / (phi1 - a), 1 / (phi0 - a)
    Lbar = a * abs(th0 - th1) / phi1; sdx = sd_eta / math.sqrt(1 - a * a); o0 = (1 - p_init) / p_init
    rho = lambda th: phi0 ** -(1 - th) * phi1 ** -th / math.sqrt(th / phi1 ** 2 + (1 - th) / phi0 ** 2)
    g = np.random.default_rng(seed)
    x = g.normal(0, sdx, N); p = np.full(N, p_init)
    doubt = np.zeros(T); gap_abs = np.zeros(T); gap_mean = np.zeros(T); prior_doubt = np.zeros(T)
    for t in range(T):
        eps = g.normal(0, sig, N)
        i_l = x + a * x * (p * th1 + (1 - p) * th0)                 # nominal rate on the learning path
        pi_l = (i_l - eps) / phi1
        pi_c = (x + a * x * th1 - eps) / phi1                        # same shocks, belief one
        gap = pi_l - pi_c
        assert np.max(np.abs(gap - a * x * (th0 - th1) * (1 - p) / phi1)) < 1e-10
        prior_doubt[t] = (1 - p).mean(); gap_abs[t] = np.abs(gap).mean(); gap_mean[t] = gap.mean()
        # update: densities of pi_l given i_l under the two rules (the Jacobian phi_r matters)
        l1 = phi1 * np.exp(-(i_l - phi1 * pi_l) ** 2 / (2 * sig * sig))
        l0 = phi0 * np.exp(-(i_l - phi0 * pi_l) ** 2 / (2 * sig * sig))
        p = p * l1 / (p * l1 + (1 - p) * l0)
        doubt[t] = (1 - p).mean()
        x = a * x + g.normal(0, sd_eta, N)
    print("F3 model: a = %.1f, phi1 = %.1f, phi0 = %.1f, sigma = %.1f, p_init = %.1f; %d paths" % (a, phi1, phi0, sig, p_init, N))
    for th in (0.3, 0.5, 0.7):
        b = np.minimum(1 - p_init, o0 ** th * rho(th) ** (np.arange(T) + 1))
        assert np.all(doubt <= b * 1.01 + 3e-3)
        print("   theta = %.1f: rho = %.4f; E(1-p_t) at t = 0, 5, 20, 60: %s; bound: %s"
              % (th, rho(th), " ".join("%.4f" % doubt[t] for t in (0, 5, 20, 60)), " ".join("%.4f" % b[t] for t in (0, 5, 20, 60))))
    th = 0.5
    bd_prior = np.minimum(1 - p_init, o0 ** th * rho(th) ** np.arange(T))        # bound on E(1 - p_{t-1})
    b1 = Lbar * sdx * np.sqrt(prior_doubt); b2 = Lbar * sdx * np.sqrt(bd_prior)
    assert np.all(gap_abs <= b1 * 1.01 + 1e-3) and np.all(gap_abs <= b2 * 1.01 + 1e-3)
    print("   pathwise identity for the inflation gap holds (tolerance 1e-10); Lbar = %.4f, sd(x) = %.4f" % (Lbar, sdx))
    print("   E|pi_learn - pi_cert| at t = 0, 5, 20, 60: %s; bound with simulated doubt: %s; closed-form bound: %s"
          % (" ".join("%.4f" % gap_abs[t] for t in (0, 5, 20, 60)), " ".join("%.4f" % b1[t] for t in (0, 5, 20, 60)), " ".join("%.4f" % b2[t] for t in (0, 5, 20, 60))))
    dl = 0.95
    s_sim = sum(dl ** t * gap_abs[t] for t in range(T)); s_bd = Lbar * sdx * math.sqrt(o0 ** th) / (1 - dl * math.sqrt(rho(th)))
    print("   discounted sum of E|gap| (delta = 0.95, %d periods): %.4f; closed-form bound Lbar sd(x) odds^(theta/2)/(1 - delta rho^(1/2)) = %.4f; mean gap sum %.5f"
          % (T, s_sim, s_bd, sum(dl ** t * gap_mean[t] for t in range(T))))
    assert s_sim <= s_bd
    print("ALL FORWARD-LOOKING CHECKS PASSED")


if __name__ == '__main__':
    main(*(int(v) for v in sys.argv[1:2]))
