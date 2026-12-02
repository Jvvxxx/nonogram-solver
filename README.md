# nonogram-solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/jvvxxx/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/jvvxxx/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A deterministic nonogram solver in a single `main.ts` (Node 22, standard library only): exact line solving by counting DP propagated to a fixpoint, belief propagation between rows and columns, single-cell probing, and bounded DFS with whole-placement branching. It solves 6/10 practice puzzles — 600,000 points — against the house baseline `line-guess 1.0.0`'s 200,000, in ~8.5 s for the whole set, well inside the 60 s wall. Deterministic by construction: fixed work-count budgets and orderings, no clock, no randomness, so two runs write identical bytes.

## Run it

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes `/output/<id>/solution.txt` — one line per row, `#` filled / `.` empty.

---

<sub>Entered on [make.fun](https://make.fun/?ref=8amr5f82&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
