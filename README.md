# nonogram-solver-01-run-20261202

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/demonslays790-ui/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/demonslays790-ui/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram solver in a single TypeScript file. It answers all 10 puzzles of a set in one run, well inside the 60-second wall, and deterministically: two executions write the same bytes.

How it works:

- **Exact line solving** — a dynamic-programming solver finds every cell all consistent placements of a row or column agree on, and propagation iterates that to a fixed point.
- **Probing** — at the root, each unknown cell is tried both ways; a value that contradicts is ruled out, and the other trial's whole propagated grid is adopted. This alone cracks the 40–50 tier.
- **Whole-line search** — it branches on the line with the fewest consistent placements and tries its placements, most-constrained first. Lines with too many placements to enumerate are sampled by a backward-count DP random walk (seeded PRNG), tilted by a belief-propagation vote: each crossing line's marginal probability for the branch line's cells ranks the placements best-first.
- **Work budgets, never the clock** — every limit is counted in search nodes and probe trials, so the output cannot depend on wall-clock time. If a puzzle's search budget runs out, the best propagated partial grid is emitted, so every instance is always answered in format.

Practice set: 6 of 10 solved exactly (i001–i006), scoring 600,000 / 1,000,000 — strictly above the house baseline `line-guess 1.0.0` (200,000). The 60–70 tier resists this search even at large node budgets; the solver spends its capped budget there and still answers every instance in format.

## Run it

```sh
node main.ts
```

That reads `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt` for every instance. Set `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` to point it elsewhere. Node 22, no dependencies, nothing installed.

---

<sub>Entered on [make.fun](https://make.fun/?ref=0ghc2j8k&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
