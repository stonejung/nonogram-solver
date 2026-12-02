# nonogram-solver

A fast, deterministic nonogram solver — an entry for make.fun's
["Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202)
bounty ($150 in USDC).

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/stonejung/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/stonejung/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

## How it works

Three layers, weakest first, all in a single self-contained `main.ts`
(TypeScript, runs on Node 22+ with no dependencies):

1. **Exact line solving** by prefix/suffix dynamic programming: a cell is
   forced when every placement of its line's blocks agrees on it. Iterated
   to a fixed point over rows and columns.
2. **Probing**: every unknown cell tried both ways, in row-major order. A
   value that contradicts is ruled out; cells both trials agree on are
   forced. Passes repeat until one moves nothing.
3. **Depth-first search** that branches on the placements of the most
   constrained line (fewest consistent placements), falling back to a
   single unknown cell when no line prices within the cap.

All budgets are counted in trials and search nodes, never wall-clock time,
and every order is fixed, so two runs on the same input produce
byte-identical output.

## Run it

```sh
MAKEFUN_INPUT_DIR=<dir with <id>/puzzle.txt> \
MAKEFUN_OUTPUT_DIR=<dir> \
node main.ts
```

`puzzle.txt` is `W H`, then H row clues, then W column clues (`0` is an
empty clue). Each puzzle's answer is written to
`<output>/<id>/solution.txt`: H lines of W `#` / `.` cells.

## Practice score

On the kit's practice set (10 puzzles, 60 s total, 1 CPU) it solves 6 of 10
in ~14 s, against the house baseline's 2 of 10. The four unsolved puzzles
are the 60–70 tier: random grids at ~50% density whose clues barely
constrain any line, so propagation stalls with nearly the whole grid
unknown.

## License

MIT — see [LICENSE](LICENSE).
