// Nonogram solver — entry for make.fun bounty "nonogram-solver-01-run-20261202".
//
// Contract (from the kit: generator/subject/generate.mjs's header, scorer/checker/check.mjs, rules):
//   Input : $MAKEFUN_INPUT_DIR/<id>/puzzle.txt  (default /input)
//           "<width> <height>", then <height> row clues (top to bottom), then <width> column
//           clues (left to right); a clue is block lengths separated by one space, "0" for an
//           empty line.
//   Output: $MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output), one line per row, '#'
//           filled and '.' empty, a newline after each line. 1000 points iff every clue is
//           satisfied; any satisfying grid counts (puzzles are planted at random and kept only
//           when pure line solving cannot finish them, so search is required).
//   Limits: one run, 60 s wall for the whole set of 10, 1 CPU. Two executions must write the
//           same bytes, so this program never reads the clock and never uses randomness:
//           all search is bounded by deterministic work budgets counted in line solves,
//           allocated from puzzle sizes alone, in two phases over the set (see the driver).
//
// Method (propagation + probing + backtracking, in the spirit of pbnsolve and
// LalaFrogKK, written from scratch here):
//   1. Exact line solving by forward/backward dynamic programming over block placements:
//      for one line it computes the cells every consistent arrangement agrees on, or
//      reports a contradiction. A queue propagates row/column deductions to a fixed point.
//   2. Probing at every search node: each unknown cell is tried both ways on a copy
//      (propagation only); a value that contradicts is ruled out, and cells both trials
//      agree on are set, until a full pass moves nothing.
//   3. Depth-first search branching on the first unknown cell of the line (row or
//      column) with the fewest unknown cells, FILLED first.
//   A puzzle whose budget runs out is answered with the most-settled partial grid
//   seen, unknowns empty: valid format, no points for that puzzle.

import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Search outcomes.
const SOLVED = 0;
const CONTRA = 1; // propagation refuted, or subtree fully explored: no solution here
const STUCK = 2; // propagation fixed point reached, unknowns remain, budget remains
const OUT = 3; // work budget exhausted mid-search: result incomplete

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number) as [number, number];
  const clue = (l: string): number[] => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ---------------------------------------------------------------------------
// Line dynamic programming. Scratch buffers are allocated once per puzzle and
// reused by every call (single-threaded, never re-entered).
//
// For a line of length L with blocks clue[0..k-1] against its current cells:
//   fwd[j*W + i] — the first j blocks fit within the first i cells
//   bwd[j*W + i] — blocks j..k-1 fit within cells [i, L)
// A block placement is feasible when the cells it covers hold no EMPTY, the
// separator cell before it (if any) can be empty and the blocks before it fit
// (fwd), and the separator cell after it (if any) can be empty and the blocks
// after it fit in the cells past that separator (bwd, index e + 1).
// ---------------------------------------------------------------------------

interface Scratch {
  filledPref: Int32Array;
  emptyPref: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  fillDiff: Int32Array;
  lineBuf: Int8Array;
  lineOut: Int8Array;
  stride: number; // maxLen + 1
}

function makeScratch(maxLen: number, maxBlocks: number): Scratch {
  const size = (maxBlocks + 1) * (maxLen + 1);
  return {
    filledPref: new Int32Array(maxLen + 1),
    emptyPref: new Int32Array(maxLen + 1),
    fwd: new Uint8Array(size),
    bwd: new Uint8Array(size),
    fillDiff: new Int32Array(maxLen + 1),
    lineBuf: new Int8Array(maxLen),
    lineOut: new Int8Array(maxLen),
    stride: maxLen + 1,
  };
}

/** Fill the fwd/bwd feasibility tables for one line. Returns false if no arrangement fits. */
function buildTables(line: Int8Array, L: number, clue: number[], S: Scratch): boolean {
  const k = clue.length;
  const W = S.stride;
  const fwd = S.fwd;
  const bwd = S.bwd;
  const fp = S.filledPref;
  const ep = S.emptyPref;
  fp[0] = 0;
  ep[0] = 0;
  for (let i = 0; i < L; i++) {
    fp[i + 1] = fp[i] + (line[i] === FILLED ? 1 : 0);
    ep[i + 1] = ep[i] + (line[i] === EMPTY ? 1 : 0);
  }
  for (let i = 0; i <= L; i++) fwd[i] = fp[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W;
    const prev = (j - 1) * W;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && ep[i] - ep[s] === 0) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return false;
  const kBase = k * W;
  for (let i = 0; i <= L; i++) bwd[kBase + i] = fp[L] - fp[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W;
    const next = (j + 1) * W;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && ep[e] - ep[i] === 0) {
          if (j === k - 1) ok = bwd[kBase + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  return true;
}

/**
 * Solve one line exactly: writes into `out` the value every consistent arrangement
 * agrees on (UNKNOWN where arrangements disagree). False on contradiction.
 */
function solveLine(line: Int8Array, L: number, clue: number[], out: Int8Array, S: Scratch): boolean {
  const k = clue.length;
  const W = S.stride;
  const fwd = S.fwd;
  const bwd = S.bwd;
  const ep = S.emptyPref;
  if (!buildTables(line, L, clue, S)) return false;
  const kBase = k * W;
  // Mark every cell some feasible block placement covers.
  const diff = S.fillDiff;
  diff.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    const base = j * W;
    const next = (j + 1) * W;
    for (let s = 0; s + len <= L; s++) {
      if (ep[s + len] - ep[s] !== 0) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[base + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[kBase + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      diff[s]!++;
      diff[e]!--;
    }
  }
  let cover = 0;
  for (let c = 0; c < L; c++) {
    cover += diff[c]!;
    const canFill = cover > 0;
    let canEmpty = false;
    if (line[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) {
          canEmpty = true;
          break;
        }
      }
    }
    if (!canFill && !canEmpty) return false;
    out[c] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation: queue of dirty lines, exact line solving to a fixed point.
// Each solveLine call spends one unit of the puzzle's work counter; past the
// limit propagation stops early (OUT) with the grid still consistent — every
// cell set so far is a sound deduction. `seedCells` lists the cells whose
// row and column start dirty (null: every line).
// ---------------------------------------------------------------------------

interface Ctx {
  p: Puzzle;
  S: Scratch;
  work: number; // line solves spent by this search so far
}

function propagate(ctx: Ctx, grid: Int8Array, limit: number, seedCells: number[] | null): number {
  const { width: W, height: H, rows, cols } = ctx.p;
  const S = ctx.S;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  const stack: number[] = []; // 0..H-1 rows, H..H+W-1 columns
  if (seedCells === null) {
    for (let y = 0; y < H; y++) {
      rowDirty[y] = 1;
      stack.push(y);
    }
    for (let x = 0; x < W; x++) {
      colDirty[x] = 1;
      stack.push(H + x);
    }
  } else {
    for (const cell of seedCells) {
      const y = (cell / W) | 0;
      const x = cell % W;
      if (!rowDirty[y]) {
        rowDirty[y] = 1;
        stack.push(y);
      }
      if (!colDirty[x]) {
        colDirty[x] = 1;
        stack.push(H + x);
      }
    }
  }
  const buf = S.lineBuf;
  const out = S.lineOut;
  while (stack.length > 0) {
    const id = stack.pop()!;
    if (id < H) {
      const y = id;
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        const v = grid[y * W + x]!;
        buf[x] = v;
        if (v === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++ctx.work > limit) return OUT;
      if (!solveLine(buf, W, rows[y]!, out, S)) return CONTRA;
      for (let x = 0; x < W; x++) {
        if (out[x] !== buf[x]) {
          grid[y * W + x] = out[x]!;
          if (!colDirty[x]) {
            colDirty[x] = 1;
            stack.push(H + x);
          }
        }
      }
    } else {
      const x = id - H;
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        const v = grid[y * W + x]!;
        buf[y] = v;
        if (v === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++ctx.work > limit) return OUT;
      if (!solveLine(buf, H, cols[x]!, out, S)) return CONTRA;
      for (let y = 0; y < H; y++) {
        if (out[y] !== buf[y]) {
          grid[y * W + x] = out[y]!;
          if (!rowDirty[y]) {
            rowDirty[y] = 1;
            stack.push(y);
          }
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return STUCK;
  return verify(ctx.p, grid) ? SOLVED : CONTRA;
}

/** Whether a complete grid satisfies every clue. */
function verify(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H, rows, cols } = p;
  const clueEq = (cells: Int8Array, clue: number[]): boolean => {
    let run = 0;
    let idx = 0;
    for (let i = 0; i < cells.length; i++) {
      if (cells[i] === FILLED) run++;
      else if (run > 0) {
        if (clue[idx] !== run) return false;
        idx++;
        run = 0;
      }
    }
    if (run > 0) {
      if (clue[idx] !== run) return false;
      idx++;
    }
    return idx === clue.length;
  };
  const col = new Int8Array(H);
  for (let y = 0; y < H; y++) {
    if (!clueEq(grid.subarray(y * W, (y + 1) * W), rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
    if (!clueEq(col, cols[x]!)) return false;
  }
  return true;
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---------------------------------------------------------------------------
// Probing: try each unknown cell both ways (on copies, propagation only,
// seeded from the tried cell). A trial that contradicts rules its value out
// (the other trial's grid is kept); a trial that solves settles the puzzle;
// cells both trials settle the same way are set. Passes repeat until a full
// pass moves nothing. Mutates `grid`; the grid must be at a propagation
// fixed point when called.
// ---------------------------------------------------------------------------

function probe(ctx: Ctx, grid: Int8Array, limit: number, firstValue: number): number {
  const secondValue = firstValue === FILLED ? EMPTY : FILLED;
  for (;;) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (ctx.work > limit) return OUT;
      const a = grid.slice();
      a[cell] = firstValue;
      const ra = propagate(ctx, a, limit, [cell]);
      if (ra === SOLVED) {
        grid.set(a);
        return SOLVED;
      }
      const b = grid.slice();
      b[cell] = secondValue;
      const rb = propagate(ctx, b, limit, [cell]);
      if (rb === SOLVED) {
        grid.set(b);
        return SOLVED;
      }
      if (ra === CONTRA && rb === CONTRA) return CONTRA;
      if (ra === CONTRA) {
        grid.set(b);
        moved = true;
        continue;
      }
      if (rb === CONTRA) {
        grid.set(a);
        moved = true;
        continue;
      }
      if (ra === OUT || rb === OUT) return OUT;
      // Consensus: cells both trials settled identically are forced.
      let agreed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) {
          grid[i] = a[i]!;
          agreed = true;
        }
      }
      if (agreed) {
        const r = propagate(ctx, grid, limit, null);
        if (r !== STUCK) return r;
        moved = true;
      }
    }
    if (!moved) return STUCK;
  }
}

// ---------------------------------------------------------------------------
// Depth-first search: propagate, probe, then branch on the first unknown
// cell of the line (row or column) with the fewest unknowns, FILLED first.
// `best` tracks the most-settled grid seen, for a budget-out fallback answer.
// ---------------------------------------------------------------------------

interface Search {
  ctx: Ctx;
  limit: number;
  best: Int8Array;
  bestUnknown: number;
  firstValue: number; // value tried first at every branch and probe (a strategy variant axis)
  branchMode: number; // 0: first unknown of the fewest-unknown line; 1: most constrained cell
}

function noteBest(s: Search, grid: Int8Array): void {
  const n = countUnknown(grid);
  if (n < s.bestUnknown) {
    s.bestUnknown = n;
    s.best.set(grid);
  }
}

function dfs(s: Search, grid: Int8Array): { status: number; grid: Int8Array | null } {
  const ctx = s.ctx;
  const { width: W, height: H } = ctx.p;
  let r = propagate(ctx, grid, s.limit, null);
  if (r === SOLVED) return { status: SOLVED, grid };
  if (r === CONTRA) return { status: CONTRA, grid: null };
  if (r === OUT) return { status: OUT, grid: null };
  r = probe(ctx, grid, s.limit, s.firstValue);
  if (r === SOLVED) return { status: SOLVED, grid };
  if (r === CONTRA) return { status: CONTRA, grid: null };
  if (r === OUT) {
    noteBest(s, grid);
    return { status: OUT, grid: null };
  }
  noteBest(s, grid);
  // Branch cell, by strategy variant.
  let cell = -1;
  if (s.branchMode === 1) {
    // The unknown cell whose row and column hold the fewest unknowns in total.
    const rowUnknown = new Int32Array(H);
    const colUnknown = new Int32Array(W);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          rowUnknown[y]!++;
          colUnknown[x]!++;
        }
      }
    }
    let bestScore = Infinity;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const score = rowUnknown[(i / W) | 0]! + colUnknown[i % W]!;
      if (score < bestScore) {
        bestScore = score;
        cell = i;
      }
    }
  } else {
    // First unknown cell of the line (row or column) with the fewest unknowns.
    let fewest = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < fewest) {
        fewest = n;
        cell = first;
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
      if (n > 0 && n < fewest) {
        fewest = n;
        cell = first;
      }
    }
  }
  if (cell < 0) return { status: CONTRA, grid: null }; // no unknowns but not solved
  let incomplete = false;
  for (const v of [s.firstValue, s.firstValue === FILLED ? EMPTY : FILLED]) {
    const child = grid.slice();
    child[cell] = v;
    const res = dfs(s, child);
    if (res.status === SOLVED) return res;
    if (res.status === OUT) incomplete = true;
    if (ctx.work > s.limit) incomplete = true;
  }
  return { status: incomplete ? OUT : CONTRA, grid: null };
}

function makeCtx(p: Puzzle): Ctx {
  let maxLen = Math.max(p.width, p.height);
  let maxBlocks = 0;
  for (const c of p.rows) maxBlocks = Math.max(maxBlocks, c.length);
  for (const c of p.cols) maxBlocks = Math.max(maxBlocks, c.length);
  maxLen = Math.max(maxLen, 1);
  return { p, S: makeScratch(maxLen, maxBlocks), work: 0 };
}

/** One full search of one puzzle under a work limit, with a strategy variant. */
function searchPuzzle(
  p: Puzzle,
  limit: number,
  firstValue: number,
  branchMode: number,
): { solved: boolean; grid: Int8Array; work: number } {
  const ctx = makeCtx(p);
  const grid = new Int8Array(p.width * p.height);
  const s: Search = { ctx, limit, best: grid.slice(), bestUnknown: grid.length, firstValue, branchMode };
  const res = dfs(s, grid);
  if (res.status === SOLVED && res.grid) return { solved: true, grid: res.grid, work: ctx.work };
  return { solved: false, grid: s.best, work: ctx.work };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Driver: two deterministic phases over the set. Phase 1 gives every puzzle
// a size-scaled work limit — enough for the easy and medium puzzles, which
// bank their points first. Phase 2 hands the still-unsolved puzzles extra
// slices of work, in set order, until a set-wide work cap is reached. All
// budgets are work counts, never the clock, so two executions of this
// program on the same set write byte-identical outputs. The caps are sized
// so the worst case (every budget fully spent) stays well inside the 60 s
// wall on one CPU, while a typical set finishes far sooner.
// ---------------------------------------------------------------------------

const TOTAL_WORK_CAP = 1100000; // line solves across the whole set, worst case
const PHASE2_SLICE = 300000;

// Phase 2 strategy variants, cycled per slice: search runtimes on these
// puzzles are heavy-tailed, so a different deterministic strategy per slice
// is worth more than one longer run of the first strategy.
const VARIANTS: { firstValue: number; branchMode: number }[] = [
  { firstValue: FILLED, branchMode: 0 },
  { firstValue: EMPTY, branchMode: 0 },
  { firstValue: FILLED, branchMode: 1 },
  { firstValue: EMPTY, branchMode: 1 },
];

function phase1Limit(p: Puzzle): number {
  const cells = p.width * p.height;
  // The largest puzzles get only a small first probe in phase 1: if one is
  // easy it still falls here, and the real budget is spent in phase 2.
  if (cells > 2500) return 90000;
  return 50000 + cells * 22;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I)
  .filter((id) => statSync(join(I, id)).isDirectory())
  .sort();
const puzzles = ids.map((id) => readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));
const answers: Int8Array[] = puzzles.map((p) => new Int8Array(p.width * p.height));
const solvedFlag: boolean[] = puzzles.map(() => false);
let spent = 0;
// `spent` accumulates the actual work of every search run; the phase loops
// stop starting new runs once it reaches the cap, so the total never passes
// the cap by more than one run's overshoot past its own limit (a fraction of
// a slice).
for (let i = 0; i < puzzles.length; i++) {
  const r = searchPuzzle(puzzles[i]!, phase1Limit(puzzles[i]!), FILLED, 0);
  spent += r.work;
  answers[i] = r.grid;
  solvedFlag[i] = r.solved;
}
// Phase 2 accounting differs from phase 1: each slice is a fresh search with
// a different strategy variant, so its whole work is new spend.
const sliceIndex: number[] = puzzles.map(() => 0);
while (spent < TOTAL_WORK_CAP) {
  let anyUnsolved = false;
  for (let i = 0; i < puzzles.length; i++) {
    if (solvedFlag[i]) continue;
    anyUnsolved = true;
    if (spent >= TOTAL_WORK_CAP) break;
    const variant = VARIANTS[sliceIndex[i]! % VARIANTS.length]!;
    sliceIndex[i]!++;
    const limit = Math.min(PHASE2_SLICE, TOTAL_WORK_CAP - spent);
    const r = searchPuzzle(puzzles[i]!, limit, variant.firstValue, variant.branchMode);
    spent += r.work;
    if (r.solved) {
      answers[i] = r.grid;
      solvedFlag[i] = true;
    } else if (countUnknown(r.grid) < countUnknown(answers[i]!)) {
      answers[i] = r.grid;
    }
  }
  if (!anyUnsolved) break;
}
for (let i = 0; i < ids.length; i++) {
  mkdirSync(join(O, ids[i]!), { recursive: true });
  writeFileSync(join(O, ids[i]!, 'solution.txt'), gridText(puzzles[i]!, answers[i]!));
}
