# pokercfr

Counterfactual Regret Minimization (CFR) poker solvers in Python, built from scratch, starting from
small games with known solutions and working toward Monte Carlo CFR, Deep CFR and
heads-up no-limit Hold'em.

## Current status

Vanilla CFR solves **Kuhn poker**, converging to the known game value of **−1/18** for player 1:

```
$ python scripts/train_kuhn.py
Game value for P1: -0.05555  (theory: -0.05556)
```

The learned strategy matches the analytic equilibrium: it bluffs the Jack about 21% of the time,
bets the King about 3× as often, and never opens with the Queen.

## Quickstart

```bash
git clone https://github.com/<your-username>/pokercfr.git
cd pokercfr
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"

python -m pytest              # run the test suite
python scripts/train_kuhn.py  # train CFR on Kuhn poker
```

## Project structure

```
src/pokercfr/
├── cards.py          # Card: immutable rank/suit with integer ids 0–51
├── deck.py           # Deck: seeded shuffling and dealing
├── evaluation.py     # expected value of a strategy (works with any solver)
├── games/
│   ├── base.py       # GameState: abstract interface every game implements
│   └── kuhn.py       # Kuhn poker
└── solvers/
    └── cfr.py        # vanilla CFR
scripts/              # training and experiment entry points
tests/                # pytest suite
```

Solvers only depend on the `GameState` interface, so the same CFR code runs on any game that
implements it.

## Roadmap

- [x] Cards, deck and seeded RNG
- [x] Game interface + Kuhn poker
- [x] Vanilla CFR
- [ ] Exploitability (best response)
- [ ] CFR+ and solver benchmarks (exploitability vs. iterations and wall-clock time)
- [ ] Monte Carlo CFR (external sampling)
- [ ] Leduc poker
- [ ] Deep CFR
- [ ] Heads-up no-limit Hold'em with action and card abstraction

## References

- Zinkevich et al., *Regret Minimization in Games with Incomplete Information* (2007)
- Neller & Lanctot, *An Introduction to Counterfactual Regret Minimization* (2013)
- Brown & Sandholm, *Superhuman AI for multiplayer poker* (Pluribus, 2019)