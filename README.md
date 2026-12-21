# Policy-Rule Counterfactuals after the Lucas Critique, Paper 3: Bounds on the speed and cost of acquiring credibility

Tohid Atashbar. Version v1.0, 30 November 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.24672313 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.24672314 .

## What this is

A short paper (`paper/paper3_credibility.pdf`, with its LaTeX source) and the programs that check its formulas
(`scripts/`).

A policy rule is changed for good, but the public at first gives the new rule a probability below one and learns
from the instrument. The paper bounds the distance between this learning transition and the path on which the new
rule is believed at once, for the same shocks. The public is an anticipated-utility Bayesian choosing between two
known rules; policy noise is Gaussian.

## What is claimed

- Expected doubt decays geometrically at an explicit rate; with Gaussian shocks of variance `s^2` to the state in
  the direction in which the rules differ, the rate holds for every non-anticipating feedback from beliefs to the
  conditional mean of the state (Theorem 1).
- Closed-form bounds on the expected gap to the path of instant credibility, per period and discounted
  (Theorem 2); two examples showing that both assumptions are needed, one of them a trap in which the belief never
  moves (Theorem 3).
- A bound on how far an intervention under an unchanged rule can move beliefs, in terms of its sum of squared
  deviations relative to policy noise, whatever alternative rule the public entertains (Theorem 4,
  Proposition 3); for deviations fixed in advance.
- Within the class of feedback of Theorem 1 the rate cannot be improved: the worst-case speed is exactly
  `(1/2) log(1 + s^2/(4 sigma^2))` per period (Theorem 5).
- A separate short section: sharp bounds on a new-rule outcome when only a limit on the sensitivity of outcomes to
  beliefs is known (Theorem 6).

## What is not claimed

- The tools are classical: the Chernoff bound for Bayesian discrimination, its adversarial form (Brandao, Harrow,
  Lee and Peres 2020, Theorem 7), a coupling argument, McShane's extension. Theorem 5 is an application of the
  adversarial Chernoff principle with a closed form, not a new minimax theorem. The trap is an example of
  incomplete learning in the sense of Easley and Kiefer (1988), not an instance of their theorems. That the effect
  of a belief map never observed is not identified is known (Mendler-Dunner, Ding and Wang 2022).
- These are bounds, not estimates: in the examples they are loose by a factor of five to twenty, and with a
  believed reversal hazard the bound can be empty. The rate is exact in the worst case only.
- Outside the class of Theorem 1 the worst case is no learning at all.
- The fully rational equilibrium with learning is not solved; no real data; no machine-checked proof. Section 14
  of the paper gives the limits of the model.

## How to check

    cd scripts
    python -X utf8 checks.py
    python -X utf8 minimax.py
    python -X utf8 modest.py
    python -X utf8 extra_checks.py
    python -X utf8 forward_looking.py
    python -X utf8 transport_checks.py

`scripts/README.md` gives what each program checks and its expected last line. To rebuild the paper:
`pdflatex paper3_credibility.tex`, twice, in `paper/`.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of the AI system Claude (Anthropic) and his own tool,
Economic Modeling Studio ("The Studio"), https://github.com/tatashbar/Economic-Modeling-Studio, under the author's
direction and step-by-step guidance; see the last section of the paper. The author is responsible for the content
and for any errors.

## Licence

Text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *Policy-Rule Counterfactuals after the Lucas Critique, Paper 3: Bounds on the speed and cost of acquiring credibility.* Version 1.0, 30 November 2026. https://doi.org/10.5281/zenodo.24672313 (all versions); https://github.com/tatashbar/lucas-critique-paper-3-credibility.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
