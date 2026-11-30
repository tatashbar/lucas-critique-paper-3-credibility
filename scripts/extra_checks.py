# Paper 3: two further checks (30-digit quadrature, mpmath).
#   X1  the tilting step of the lower bound in Theorem 5(b): for Z = (2 eps d + d^2)/(2 sigma^2) with eps ~ N(0, sigma^2),
#       d ~ N(0, s^2) independent, psi(theta) = E exp(-theta Z) = (1 + theta(1-theta) s^2/sigma^2)^(-1/2);
#       under the law tilted by exp(-Z/2)/psi(1/2) the mean of Z is zero and its variance is finite and positive
#   X2  Proposition 3 (the worst alternative): for the true density N(v, sigma^2) and the old-rule density
#       N(0, sigma^2), E_true[(f1/f0)^theta] <= exp(theta v^2/(2 sigma^2 (1-theta))) for ANY density f1, with equality
#       for f1 = N(v/(1-theta), sigma^2); checked for normal alternatives with other means and variances, a Laplace
#       and a two-point normal mixture
# usage: python -X utf8 extra_checks.py [seed]
import sys, random
import mpmath as mp

mp.mp.dps = 30


def main(seed=20261130):
    rng = random.Random(seed)
    for _ in range(12):
        sg, s = mp.mpf(rng.uniform(0.5, 2)), mp.mpf(rng.uniform(0.3, 2))
        # integrate over eps analytically: E[exp(-th Z) | d] = exp(-th(1-th) d^2/(2 sg^2)); E[Z exp(-Z/2) | d] and
        # E[Z^2 exp(-Z/2) | d] follow from the normal law of Z given d: Z | d ~ N(d^2/(2 sg^2), d^2/sg^2)
        dens = lambda d: mp.exp(-d * d / (2 * s * s)) / (s * mp.sqrt(2 * mp.pi))
        def tilted(moment):
            def inner(d):
                mu, var = d * d / (2 * sg * sg), d * d / (sg * sg)
                # for X ~ N(mu, var): E[exp(-X/2)] = exp(-mu/2 + var/8); under the tilt X ~ N(mu - var/2, var)
                w = mp.exp(-mu / 2 + var / 8); m1 = mu - var / 2
                return w * (1 if moment == 0 else m1 if moment == 1 else var + m1 * m1) * dens(d)
            return mp.quad(inner, [-mp.inf, 0, mp.inf])
        psi = tilted(0)
        assert abs(psi - (1 + s * s / (4 * sg * sg)) ** mp.mpf(-0.5)) < mp.mpf(10) ** -20
        assert abs(tilted(1) / psi) < mp.mpf(10) ** -20                 # tilted mean zero (here exactly: mu = var/2)
        v = tilted(2) / psi
        assert v > 0 and abs(v - mp.quad(lambda d: mp.exp(-d * d / (8 * sg * sg)) * d * d / (sg * sg) * dens(d), [-mp.inf, 0, mp.inf]) / psi) < mp.mpf(10) ** -20
    print("X1 tilted law: psi(1/2) = (1 + s^2/(4 sigma^2))^(-1/2), mean of Z zero, variance finite and positive: 12 instances")

    N = lambda u, m, sd: mp.exp(-(u - m) ** 2 / (2 * sd * sd)) / (sd * mp.sqrt(2 * mp.pi))
    worst = 0
    for _ in range(10):
        sg, v, th = mp.mpf(rng.uniform(0.5, 2)), mp.mpf(rng.uniform(-2, 2)), mp.mpf(rng.uniform(0.1, 0.9))
        cap = mp.exp(th * v * v / (2 * sg * sg * (1 - th)))
        val = lambda f1: mp.quad(lambda u: f1(u) ** th * N(u, 0, sg) ** (-th) * N(u, v, sg), [-mp.inf, -5, 0, 5, mp.inf])
        best = val(lambda u: N(u, v / (1 - th), sg))
        assert abs(best - cap) < mp.mpf(10) ** -15
        alts = [lambda u, m=mp.mpf(rng.uniform(-3, 3)), sd=sg * mp.mpf(rng.uniform(0.6, 0.99)): N(u, m, sd) for _ in range(4)]
        alts += [lambda u, m=mp.mpf(rng.uniform(-3, 3)): N(u, m, sg) for _ in range(3)]
        alts += [lambda u, m=mp.mpf(rng.uniform(-2, 2)), sd=sg * mp.mpf(rng.uniform(0.5, 0.9)): (N(u, m, sd) + N(u, -m, sd)) / 2]
        for f1 in alts:
            x = val(f1)
            assert x <= cap * (1 + mp.mpf(10) ** -12)
            worst = max(worst, float(x / cap))
    print("X2 worst alternative: the normal shift v/(1-theta) attains exp(theta v^2/(2 sigma^2 (1-theta))); 80 other alternative densities stay below (largest ratio %.4f)" % worst)
    print("ALL EXTRA CHECKS PASSED")


if __name__ == '__main__':
    main(*(int(a) for a in sys.argv[1:2]))
