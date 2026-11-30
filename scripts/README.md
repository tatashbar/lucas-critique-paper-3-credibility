# Programs

Python 3.11; packages: numpy, mpmath. Run in this folder. Every check is an `assert`: a failed check stops the
program with an error. Statement numbers are those of the paper. Saved outputs are in `outputs/`.

| Command | What it checks | Expected last line | Time |
|---|---|---|---|
| `python -X utf8 checks.py` | Proposition 1 (A1, exact), Lemmas 1 to 3 (A2 to A4), the closed form of Theorem 2 (A5), Proposition 2 (A6), by 30-digit quadrature or exactly; by simulation Theorem 1 (B2), Theorem 2 (B1, B3), Theorem 3 (B4, B5) | `ALL CHECKS PASSED` | about 3 minutes |
| `python -X utf8 minimax.py` | Theorem 5: the moment bound holds with equality under the hiding feedback (H1, H2), the rate (H3), the two-coordinate economy (H4) | `ALL MINIMAX CHECKS PASSED` | about 3 minutes |
| `python -X utf8 modest.py` | Theorem 4 with deterministic deviations: the moment of the likelihood ratio (G1, quadrature), the bounds (G2) and the threshold (G3) by simulation | `ALL MODEST-INTERVENTION CHECKS PASSED` | about 2 minutes |
| `python -X utf8 extra_checks.py` | the tilted law used in the proof of Theorem 5(b) (X1); Proposition 3 against 80 other alternative densities (X2); quadrature | `ALL EXTRA CHECKS PASSED` | under 1 minute |
| `python -X utf8 forward_looking.py` | Section 10: the regime solutions (F1, exact), the affinity of two normal densities (F2, quadrature), the example (F3, simulation) | `ALL FORWARD-LOOKING CHECKS PASSED` | about 1 minute |
| `python -X utf8 transport_checks.py` | Section 12, Theorem 6 and the remark on the model of Paper 1 (C1 to C4); exact rational arithmetic | `ALL CHECKS PASSED` | a few seconds |

All programs take an optional seed as first argument (default 20261130). The numbers of Section 11 of the paper are
in `outputs/`. The exact and quadrature checks verify formulas on random instances; the proofs are in the paper.
The simulations use synthetic data, support the statements and prove nothing.
