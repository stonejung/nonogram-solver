// Nonogram solver — entry for make.fun's "Build the best nonogram solver,
// 2 December 2026" bounty.
//
// Approach, in three layers, weakest first:
//   1. Exact line solving by prefix/suffix dynamic programming (a cell is
//      forced when every placement of its line's blocks agrees on it),
//      iterated to a fixed point over rows and columns.
//   2. Probing: every unknown cell tried both ways, in row-major order. A
//      value that contradicts is ruled out; cells both trials agree on are
//      forced. Passes repeat until one moves nothing.
//   3. Depth-first search that branches on the placements of the most
//      constrained line (fewest consistent placements), falling back to a
//      single unknown cell when no line prices within the cap.
// All budgets are counted in trials and search nodes, never wall-clock time,
// and every order is fixed, so two runs on the same input produce
// byte-identical output.
//
// Input:  MAKEFUN_INPUT_DIR/<id>/puzzle.txt — "W H", then H row clues, then W
//           column clues ("0" is an empty clue).
// Output: MAKEFUN_OUTPUT_DIR/<id>/solution.txt — H lines of W '#' / '.' cells.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic budgets per puzzle, counted in trials and search nodes.
const MAX_PROBE_TRIALS = 18000;
const MAX_DFS_NODES = 1200;
// A line is branched on by placement only when it has at most this many.
const MAX_PLACEMENTS = 48;
// How many candidate lines (fewest unknowns first) to price by placement count.
const MAX_CANDIDATES = 8;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const head = lines[0].split(' ');
  const width = Number(head[0]);
  const height = Number(head[1]);
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1) {
    throw new Error('puzzle.txt has no valid "W H" header');
  }
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// Solve one line exactly: `cells` holds the line's known cells, `clue` its block
// lengths. Writes every cell all consistent placements agree on into `out`
// (cells already known are copied through) and returns false when no placement
// fits the known cells at all.
function solveLine(cells: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = cells.length;
  const k = clue.length;
  const filledBefore = new Int32Array(L + 1);
  const emptyBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    filledBefore[i + 1] = filledBefore[i] + (cells[i] === FILLED ? 1 : 0);
    emptyBefore[i + 1] = emptyBefore[i] + (cells[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;

  // fwd[j * (L + 1) + i]: the first j blocks fit inside cells [0, i) and cover
  // every known-filled cell there.
  const fwd = new Uint8Array((k + 1) * (L + 1));
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * (L + 1) + i - 1] === 1 && cells[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          ok = j === 1
            ? fwd[s] === 1
            : s >= 1 && cells[s - 1] !== FILLED && fwd[(j - 1) * (L + 1) + s - 1] === 1;
        }
      }
      fwd[j * (L + 1) + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * (L + 1) + L] !== 1) return false;

  // bwd[j * (L + 2) + i]: blocks j..k-1 fit inside cells [i, L) and cover every
  // known-filled cell there.
  const bwd = new Uint8Array((k + 1) * (L + 2));
  for (let i = 0; i <= L; i++) bwd[k * (L + 2) + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = cells[i] !== FILLED && bwd[j * (L + 2) + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          ok = j === k - 1
            ? bwd[k * (L + 2) + e] === 1
            : e < L && cells[e] !== FILLED && bwd[(j + 1) * (L + 2) + e + 1] === 1;
        }
      }
      bwd[j * (L + 2) + i] = ok ? 1 : 0;
    }
  }

  // A cell may stay empty when some split of the blocks leaves it out.
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (cells[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * (L + 1) + c] === 1 && bwd[j * (L + 2) + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // A cell may be filled when some block can cover it with a valid split around it.
  const fillMark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0
        ? fwd[s] === 1
        : s >= 1 && cells[s - 1] !== FILLED && fwd[j * (L + 1) + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[k * (L + 2) + e] === 1
        : e < L && cells[e] !== FILLED && bwd[(j + 1) * (L + 2) + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canFill = run > 0;
    if (cells[c] !== UNKNOWN) {
      out[c] = cells[c];
      continue;
    }
    const canE = canEmpty[c] === 1;
    if (!canFill && !canE) return false;
    out[c] = canFill && !canE ? FILLED : !canFill && canE ? EMPTY : UNKNOWN;
  }
  return true;
}

// The block lengths of one solved line.
function lineClue(cells: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.height; y++) {
    if (!same(lineClue(grid.subarray(y * p.width, (y + 1) * p.width)), p.rows[y])) return false;
  }
  const col = new Int8Array(p.height);
  for (let x = 0; x < p.width; x++) {
    for (let y = 0; y < p.height; y++) col[y] = grid[y * p.width + x];
    if (!same(lineClue(col), p.cols[x])) return false;
  }
  return true;
}

// Line solving to a fixed point over the dirty rows and columns. The grid is
// changed in place; the dirty flags are consumed. Cells only ever move from
// unknown to known, so this always terminates.
function propagate(
  p: Puzzle,
  grid: Int8Array,
  rowDirty: Uint8Array,
  colDirty: Uint8Array,
): 'solved' | 'stuck' | 'contradiction' {
  const W = p.width;
  const H = p.height;
  const rowCells = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colCells = new Int8Array(H);
  const colOut = new Int8Array(H);
  let moved = true;
  while (moved) {
    moved = false;
    for (let y = 0; y < H; y++) {
      if (rowDirty[y] !== 1) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowCells[x] = grid[y * W + x];
        if (rowCells[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (!solveLine(rowCells, p.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowCells[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          moved = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (colDirty[x] !== 1) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colCells[y] = grid[y * W + x];
        if (colCells[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (!solveLine(colCells, p.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colCells[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          moved = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

// Propagate from a set of freshly set cells (their rows and columns go dirty).
function propagateFromCells(
  p: Puzzle,
  grid: Int8Array,
  cells: number[],
): 'solved' | 'stuck' | 'contradiction' {
  const rd = new Uint8Array(p.height);
  const cd = new Uint8Array(p.width);
  for (const c of cells) {
    rd[Math.floor(c / p.width)] = 1;
    cd[c % p.width] = 1;
  }
  return propagate(p, grid, rd, cd);
}

// Try one value for one cell on a copy of the grid. One unit of the trial
// budget per trial, so the result never depends on the clock.
function tryCell(
  p: Puzzle,
  grid: Int8Array,
  cell: number,
  value: number,
  budget: { trials: number },
): { status: 'solved' | 'stuck' | 'contradiction'; grid: Int8Array | null } {
  if (budget.trials <= 0) return { status: 'stuck', grid: null };
  budget.trials--;
  const g = grid.slice();
  g[cell] = value;
  const rd = new Uint8Array(p.height);
  const cd = new Uint8Array(p.width);
  rd[Math.floor(cell / p.width)] = 1;
  cd[cell % p.width] = 1;
  const st = propagate(p, g, rd, cd);
  return { status: st, grid: st === 'contradiction' ? null : g };
}

// Probing: every unknown cell tried both ways, in row-major order. A value
// that contradicts is ruled out; cells both trials agree on are forced. The
// grid is kept at a propagation fixed point throughout. Passes repeat until
// one moves nothing.
function probe(
  p: Puzzle,
  grid: Int8Array,
  budget: { trials: number },
): 'solved' | 'stuck' | 'contradiction' {
  for (;;) {
    let changed = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = tryCell(p, grid, cell, FILLED, budget);
      if (budget.trials <= 0) return 'stuck';
      if (a.status === 'solved') {
        grid.set(a.grid!);
        return 'solved';
      }
      const b = tryCell(p, grid, cell, EMPTY, budget);
      if (budget.trials <= 0) return 'stuck';
      if (b.status === 'solved') {
        grid.set(b.grid!);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction' || b.status === 'contradiction') {
        grid[cell] = a.status === 'contradiction' ? EMPTY : FILLED;
        const st = propagateFromCells(p, grid, [cell]);
        if (st === 'contradiction') return 'contradiction';
        if (st === 'solved') return 'solved';
        changed = true;
        continue;
      }
      const agreed: number[] = [];
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid![i] !== UNKNOWN && a.grid![i] === b.grid![i]) {
          grid[i] = a.grid![i];
          agreed.push(i);
        }
      }
      if (agreed.length > 0) {
        const st = propagateFromCells(p, grid, agreed);
        if (st === 'contradiction') return 'contradiction';
        if (st === 'solved') return 'solved';
        changed = true;
      }
    }
    if (!changed) return 'stuck';
  }
}

// Every placement of a line's blocks consistent with its known cells, as arrays
// of block start positions. Stops as soon as more than `cap` exist.
function linePlacements(cells: Int8Array, clue: number[], cap: number): number[][] {
  const L = cells.length;
  const k = clue.length;
  const out: number[][] = [];
  const starts: number[] = new Array<number>(k).fill(0);
  // minTail[j]: the fewest cells blocks j..k-1 need, gaps included.
  const minTail = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) minTail[j] = clue[j] + (j + 1 < k ? 1 + minTail[j + 1] : 0);
  const place = (j: number, pos: number): void => {
    if (out.length > cap) return;
    if (j === k) {
      for (let c = pos; c < L; c++) if (cells[c] === FILLED) return;
      out.push(starts.slice());
      return;
    }
    const len = clue[j];
    for (let s = pos; s + len <= L && s + minTail[j] <= L; s++) {
      let ok = true;
      for (let c = pos; c < s; c++) {
        if (cells[c] === FILLED) {
          ok = false;
          break;
        }
      }
      if (!ok) break; // a known-filled cell before s can never be covered later
      for (let c = s; c < s + len; c++) {
        if (cells[c] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) continue; // sliding the block right may still work
      if (j + 1 < k && s + len < L && cells[s + len] === FILLED) continue; // gap cell is filled
      starts[j] = s;
      place(j + 1, s + len + 1);
      if (out.length > cap) return;
    }
  };
  place(0, 0);
  return out;
}

// Copy one line of the grid into `buf`.
function readLine(p: Puzzle, grid: Int8Array, isRow: boolean, index: number, buf: Int8Array): void {
  if (isRow) {
    for (let x = 0; x < p.width; x++) buf[x] = grid[index * p.width + x];
  } else {
    for (let y = 0; y < p.height; y++) buf[y] = grid[y * p.width + index];
  }
}

// The line to branch on: among the lines with the fewest unknown cells, the one
// with the fewest consistent placements (at least two — propagation already
// forced every one-placement line). Null when no line prices within the cap.
function pickBranch(
  p: Puzzle,
  grid: Int8Array,
): { isRow: boolean; index: number; placements: number[][] } | null {
  type Cand = { isRow: boolean; index: number; unknowns: number };
  const cands: Cand[] = [];
  const buf = new Int8Array(Math.max(p.width, p.height));
  for (let y = 0; y < p.height; y++) {
    readLine(p, grid, true, y, buf);
    let n = 0;
    for (let x = 0; x < p.width; x++) if (buf[x] === UNKNOWN) n++;
    if (n > 0) cands.push({ isRow: true, index: y, unknowns: n });
  }
  for (let x = 0; x < p.width; x++) {
    readLine(p, grid, false, x, buf);
    let n = 0;
    for (let y = 0; y < p.height; y++) if (buf[y] === UNKNOWN) n++;
    if (n > 0) cands.push({ isRow: false, index: x, unknowns: n });
  }
  cands.sort((a, b) => a.unknowns - b.unknowns);
  let best: { isRow: boolean; index: number; placements: number[][] } | null = null;
  for (const c of cands.slice(0, MAX_CANDIDATES)) {
    const len = c.isRow ? p.width : p.height;
    const cells = new Int8Array(len);
    readLine(p, grid, c.isRow, c.index, cells);
    const clue = c.isRow ? p.rows[c.index] : p.cols[c.index];
    const pls = linePlacements(cells, clue, MAX_PLACEMENTS);
    if (pls.length < 2 || pls.length > MAX_PLACEMENTS) continue;
    if (best === null || pls.length < best.placements.length) {
      best = { isRow: c.isRow, index: c.index, placements: pls };
    }
  }
  return best;
}

// First unknown cell of the line with the fewest unknowns, for the fallback
// single-cell branch.
function pickCell(p: Puzzle, grid: Int8Array): number {
  let best = -1;
  let bestCount = Infinity;
  const W = p.width;
  const H = p.height;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

// Depth-first search over the stuck grid. `budget.nodes` is spent one per node
// visited and is the only limit — no clock is ever read.
function visit(
  p: Puzzle,
  grid: Int8Array,
  rowDirty: Uint8Array,
  colDirty: Uint8Array,
  budget: { nodes: number },
): Int8Array | null {
  if (budget.nodes <= 0) return null;
  budget.nodes--;
  const status = propagate(p, grid, rowDirty, colDirty);
  if (status === 'contradiction') return null;
  if (status === 'solved') return grid;

  const branch = pickBranch(p, grid);
  if (branch !== null) {
    const clue = branch.isRow ? p.rows[branch.index] : p.cols[branch.index];
    const len = branch.isRow ? p.width : p.height;
    for (const starts of branch.placements) {
      const g = grid.slice();
      const line = new Int8Array(len).fill(EMPTY);
      for (let j = 0; j < clue.length; j++) {
        for (let c = starts[j]; c < starts[j] + clue[j]; c++) line[c] = FILLED;
      }
      // Only the crossing lines whose cells actually changed go dirty: the
      // rest of the grid is untouched, so re-solving them would be pure waste.
      const rd = new Uint8Array(p.height);
      const cd = new Uint8Array(p.width);
      if (branch.isRow) {
        for (let x = 0; x < p.width; x++) {
          if (g[branch.index * p.width + x] !== line[x]) {
            g[branch.index * p.width + x] = line[x];
            cd[x] = 1;
          }
        }
        rd[branch.index] = 1;
      } else {
        for (let y = 0; y < p.height; y++) {
          if (g[y * p.width + branch.index] !== line[y]) {
            g[y * p.width + branch.index] = line[y];
            rd[y] = 1;
          }
        }
        cd[branch.index] = 1;
      }
      const found = visit(p, g, rd, cd, budget);
      if (found !== null) return found;
      if (budget.nodes <= 0) return null;
    }
    return null;
  }

  const cell = pickCell(p, grid);
  if (cell < 0) return null;
  const y = Math.floor(cell / p.width);
  const x = cell % p.width;
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    const rd = new Uint8Array(p.height);
    const cd = new Uint8Array(p.width);
    rd[y] = 1;
    cd[x] = 1;
    const found = visit(p, g, rd, cd, budget);
    if (found !== null) return found;
    if (budget.nodes <= 0) return null;
  }
  return null;
}

// Solve one puzzle: propagate, probe, then depth-first search on what is left.
// On failure the propagation/probing fixed point is returned (unknowns written
// as empty — a valid answer worth no points).
function solvePuzzle(p: Puzzle): Int8Array {
  const grid = new Int8Array(p.width * p.height);
  const rowDirty = new Uint8Array(p.height).fill(1);
  const colDirty = new Uint8Array(p.width).fill(1);
  let st = propagate(p, grid, rowDirty, colDirty);
  if (st === 'stuck') st = probe(p, grid, { trials: MAX_PROBE_TRIALS });
  if (st === 'solved') return grid;
  if (st === 'stuck') {
    const rd = new Uint8Array(p.height).fill(1);
    const cd = new Uint8Array(p.width).fill(1);
    const solved = visit(p, grid, rd, cd, { nodes: MAX_DFS_NODES });
    if (solved !== null) return solved;
  }
  return grid;
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  const lines: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), lines.join('\n') + '\n');
}
