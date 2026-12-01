// Nonogram solver — exact constraint propagation + probing + placement search.
//
// Why this shape: the competition's puzzles are planted random grids, kept
// only where line solving alone cannot finish them. On the 60–70 tier, line
// solving settles almost nothing (2 of ~4,000 cells on practice i007), so a
// solver that only propagates and guesses single cells never finishes. This
// solver therefore:
//
//   1. propagates exactly (a DP line solver finds every cell all consistent
//      placements agree on) to a fixed point;
//   2. probes at the root: each unknown cell tried both ways, a value that
//      contradicts ruled out (this alone cracks the 40–50 tier);
//   3. searches by branching on whole lines: it picks the line with the fewest
//      consistent placements and tries its placements, most-constrained first.
//      When a line has too many placements to enumerate, it samples placements
//      uniformly (a DP-count random walk, seeded RNG) and tries those, so the
//      search still moves whole lines at a time instead of single cells.
//
// Determinism: every budget is counted in work (line solves / search nodes /
// probe trials), never in wall-clock time, and the only randomness is a
// fixed-seed PRNG, so two executions write the same bytes. If a puzzle's
// search budget runs out, the best propagated partial grid is emitted
// (unknowns as '.'), so every instance is always answered in format.
import { chmodSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Fixed-seed PRNG (mulberry32). Deterministic: the seed never varies.
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ------------------------------------------------------------ scratch state --

// One reusable scratch block per puzzle, sized to its longest line. All the
// DP tables live here so a line solve allocates nothing.
function makeScratch(maxLen, maxK) {
  const W1 = maxLen + 2;
  return {
    maxLen,
    maxK,
    emptyBefore: new Int32Array(maxLen + 1),
    filledBefore: new Int32Array(maxLen + 1),
    fwd: new Uint8Array((maxK + 1) * W1),
    bwd: new Uint8Array((maxK + 1) * (maxLen + 2)),
    canEmpty: new Uint8Array(maxLen),
    fillMark: new Int32Array(maxLen + 1),
    counts: new Int32Array((maxK + 1) * W1), // forward placement counts
    fCount: new Float64Array((maxK + 1) * (maxLen + 1)), // uncapped forward counts
    back: new Float64Array((maxK + 1) * (maxLen + 2)), // backward placement counts
    rowDirty: null, // set per puzzle (Uint8Array)
    colDirty: null,
    rowBuf: null, // Int8Array per puzzle
    rowOut: null,
    colBuf: null,
    colOut: null,
  };
}

function prefixCounts(S, line) {
  const L = line.length;
  const { emptyBefore, filledBefore } = S;
  // Index 0 is never written by the loop below; pin it, so a shared scratch
  // block never carries a stale value into the tables.
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
}

// ---------------------------------------------------------------- line DP --

// Solve one line exactly: `line` against `clue`. Writes the cells every
// consistent placement agrees on into `out` (UNKNOWN where placements
// disagree) and returns true, or false when no placement fits.
function solveLine(line, clue, out, S) {
  const L = line.length;
  const k = clue.length;
  prefixCounts(S, line);
  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = S;
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  // Boundary cells the recurrence reads but its loops never write: no block
  // fits in zero cells. A shared scratch block must have them pinned, or a
  // stale value from an earlier line leaks in.
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  // Same boundary pin on the other side: blocks left over fit in no cells.
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Count the placements of `line` consistent with `clue`, capped at cap + 1.
function countPlacements(line, clue, cap, S) {
  const L = line.length;
  const k = clue.length;
  prefixCounts(S, line);
  const { emptyBefore, filledBefore, counts: f } = S;
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) f[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) f[j * W1] = 0; // boundary pin, as in solveLine
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v = f[j * W1 + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += f[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += f[(j - 1) * W1 + s - 1];
      }
      f[j * W1 + i] = v > cap ? cap + 1 : v;
    }
  }
  return f[k * W1 + L];
}

// Enumerate every placement of `line` consistent with `clue` (call only when
// countPlacements says the count is small). Placements are Int8Array grids of
// FILLED/EMPTY cells, in left-to-right order.
function enumPlacements(line, clue) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  const cur = new Int8Array(L).fill(EMPTY);
  const rec = (j, pos) => {
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    const last = j === k - 1;
    for (let s = pos; s + len <= L; s++) {
      let gapOk = true;
      for (let i = pos; i < s; i++) if (line[i] === FILLED) { gapOk = false; break; }
      if (!gapOk) break;
      let blockOk = true;
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { blockOk = false; break; }
      if (!blockOk) continue;
      if (!last && (s + len >= L || line[s + len] === FILLED)) continue;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      rec(j + 1, last ? s + len : s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = EMPTY;
    }
  };
  rec(0, 0);
  return out;
}

// Build uncapped forward/backward placement-count tables for a line.
// F[j * W1 + i]: ways the first j blocks fit in [0, i).
// B[j * W2 + i]: ways blocks j..k-1 fit in [i, L).
// Returns the total number of consistent placements (0 when infeasible).
// Float64: a line's placement count stays far below 2^53, so the ratios
// built from these tables are exact to ~1e-15.
function buildCounts(line, clue, S) {
  const L = line.length;
  const k = clue.length;
  prefixCounts(S, line);
  const { emptyBefore, filledBefore, fCount: F, back: B } = S;
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) F[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) F[j * W1] = 0; // boundary pin, as in solveLine
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v = F[j * W1 + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += F[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += F[(j - 1) * W1 + s - 1];
      }
      F[j * W1 + i] = v;
    }
  }
  const total = F[k * W1 + L];
  if (total === 0) return 0;
  for (let i = 0; i <= L; i++) B[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) B[j * W2 + L] = 0; // blocks left, no cells
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED) v = B[j * W2 + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += B[k * W2 + e];
        else if (e < L && line[e] !== FILLED) v += B[(j + 1) * W2 + e + 1];
      }
      B[j * W2 + i] = v;
    }
  }
  return total;
}

// The marginal probability that cell `i` of `line` is FILLED, over the
// line's consistent placements (the fraction that fill it). Returns -1 when
// the line has no consistent placement. A cell the line already fixes comes
// out 0 or 1, as it should.
function cellMarginal(line, clue, i, S) {
  const L = line.length;
  const k = clue.length;
  const total = buildCounts(line, clue, S);
  if (total === 0) return -1;
  const { emptyBefore, fCount: F, back: B } = S;
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const W1 = L + 1;
  const W2 = L + 2;
  let filled = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = Math.max(0, i - len + 1); s <= i && s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? F[s] : s >= 1 && line[s - 1] !== FILLED ? F[j * W1 + s - 1] : 0;
      if (left === 0) continue;
      const e = s + len;
      const right = j === k - 1 ? B[k * W2 + e] : e < L && line[e] !== FILLED ? B[(j + 1) * W2 + e + 1] : 0;
      filled += left * right;
    }
  }
  return filled / total;
}

// Sample up to `n` distinct placements of `line` consistent with `clue`,
// tilted by `m`: m[c] is the probability cell c should be FILLED according
// to the perpendicular lines (a belief-propagation vote). The backward-count
// walk is weighted by those marginals, so sampled placements favour what the
// crossing lines want. `rand` is a seeded PRNG. Marginals are clamped off
// 0/1 so one extreme vote cannot deadlock the walk; propagation still
// checks every sampled placement exactly.
function samplePlacementsWeighted(line, clue, n, rand, S, m) {
  const L = line.length;
  const k = clue.length;
  const total = buildCounts(line, clue, S);
  if (total === 0) return [];
  const { back: C } = S;
  const W = L + 2;
  const w = new Float64Array(L);
  for (let c = 0; c < L; c++) {
    const mc = m[c] < 1e-9 ? 1e-9 : m[c] > 1 - 1e-9 ? 1 - 1e-9 : m[c];
    w[c] = mc;
  }
  const out = [];
  const seen = new Set();
  for (let t = 0; t < n * 3 && out.length < n; t++) {
    const cur = new Int8Array(L).fill(EMPTY);
    let j = 0;
    let i = 0;
    let bad = false;
    while (j < k) {
      const len = clue[j];
      const last = j === k - 1;
      let wEmpty = 0;
      if (i < L && line[i] !== FILLED) wEmpty = C[j * W + i + 1] * (1 - w[i]);
      let wBlock = 0;
      const e = i + len;
      if (e <= L) {
        let ok = true;
        let prod = 1;
        for (let c = i; c < e; c++) {
          if (line[c] === EMPTY) { ok = false; break; }
          prod *= w[c];
        }
        if (ok) {
          if (last) wBlock = C[k * W + e] * prod;
          else if (e < L && line[e] !== FILLED) wBlock = C[(j + 1) * W + e + 1] * prod * (1 - w[e]);
        }
      }
      const tot = wEmpty + wBlock;
      if (tot <= 0) { bad = true; break; }
      if (rand() * tot < wEmpty) {
        i++;
      } else {
        for (let c = i; c < e; c++) cur[c] = FILLED;
        i = last ? e : e + 1;
        j++;
      }
    }
    if (bad) continue;
    let ok = true;
    for (let c = i; c < L; c++) if (line[c] === FILLED) { ok = false; break; }
    if (!ok) continue;
    const key = cur.join(',');
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(cur);
  }
  return out;
}

// Sample up to `n` distinct placements of `line` consistent with `clue`,
// uniformly at random via a backward-count DP walk. `rand` is a seeded PRNG.
function samplePlacements(line, clue, n, rand, S) {
  const L = line.length;
  const k = clue.length;
  const CAP = 1e12;
  prefixCounts(S, line);
  const { emptyBefore, filledBefore, back: C } = S;
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W = L + 2;
  // C[j * W + i]: ways blocks j..k-1 fit in [i, L). C[k][i] is 1 iff no filled
  // cell sits in [i, L).
  for (let i = 0; i <= L; i++) C[k * W + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const last = j === k - 1;
    for (let i = L; i >= 0; i--) {
      let v = 0;
      if (i < L && line[i] !== FILLED) v = C[j * W + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (last) v += C[k * W + e];
        else if (e < L && line[e] !== FILLED) v += C[(j + 1) * W + e + 1];
      }
      C[j * W + i] = v > CAP ? CAP : v;
    }
  }
  if (C[0] === 0) return [];
  const out = [];
  const seen = new Set();
  for (let t = 0; t < n * 3 && out.length < n; t++) {
    const cur = new Int8Array(L).fill(EMPTY);
    let j = 0;
    let i = 0;
    let bad = false;
    while (j < k) {
      const len = clue[j];
      const last = j === k - 1;
      let wEmpty = 0;
      if (i < L && line[i] !== FILLED) wEmpty = C[j * W + i + 1];
      let wBlock = 0;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (last) wBlock = C[k * W + e];
        else if (e < L && line[e] !== FILLED) wBlock = C[(j + 1) * W + e + 1];
      }
      const total = wEmpty + wBlock;
      if (total <= 0) { bad = true; break; }
      if (rand() * total < wEmpty) {
        i++;
      } else {
        for (let c = i; c < e; c++) cur[c] = FILLED;
        i = last ? e : e + 1;
        j++;
      }
    }
    if (bad) continue;
    // The tail must hold no filled cell (guaranteed by the walk's weights,
    // checked here for safety).
    let ok = true;
    for (let c = i; c < L; c++) if (line[c] === FILLED) { ok = false; break; }
    if (!ok) continue;
    const key = cur.join(',');
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(cur);
  }
  return out;
}

// ------------------------------------------------------------- propagation --

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = new Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

// Line solving to a fixed point on `grid` (changed in place). `initDirty`
// true starts with every line dirty (a fresh grid); false reuses the dirty
// flags already in S (a trial that changed one cell). Returns
// 'solved' | 'stuck' | 'contradiction' | 'budget'; `work` counts line solves
// against `workBudget`.
function propagate(puzzle, grid, S, workBudget, initDirty) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = S.rowDirty;
  const colDirty = S.colDirty;
  if (initDirty) {
    rowDirty.fill(1);
    colDirty.fill(1);
  }
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        S.rowBuf[x] = grid[y * W + x];
        if (S.rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > workBudget) return { status: 'budget', work };
      if (!solveLine(S.rowBuf, rows[y], S.rowOut, S)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (S.rowOut[x] !== S.rowBuf[x]) {
          grid[y * W + x] = S.rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        S.colBuf[y] = grid[y * W + x];
        if (S.colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > workBudget) return { status: 'budget', work };
      if (!solveLine(S.colBuf, cols[x], S.colOut, S)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (S.colOut[y] !== S.colBuf[y]) {
          grid[y * W + x] = S.colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

// ------------------------------------------------------------------ probing --

// Probe `grid` in place: try each unknown cell both ways; a value that
// contradicts is ruled out (the other trial's whole propagated grid is
// adopted), cells both trials agree on are set. Passes repeat while they
// move enough: a pass that fixes almost nothing means probing has run out
// of power on this puzzle (the 60–70 tier), so it stops early instead of
// burning trials. `trials` counts probe trials against `trialBudget`.
function probe(puzzle, grid, S, trialBudget) {
  const { width: W, height: H } = puzzle;
  const countUnknown = () => {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  };
  let trials = 0;
  for (let pass = 0; pass < 100; pass++) {
    const before = countUnknown();
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (trials + 2 > trialBudget) return { status: 'stuck', trials };
      const y = (cell / W) | 0;
      const x = cell % W;
      const results = [];
      let solvedGrid = null;
      for (const v of [FILLED, EMPTY]) {
        trials++;
        const g = grid.slice();
        g[cell] = v;
        S.rowDirty.fill(0);
        S.colDirty.fill(0);
        S.rowDirty[y] = 1;
        S.colDirty[x] = 1;
        const r = propagate(puzzle, g, S, 100000, false);
        results.push({ grid: g, status: r.status });
        if (r.status === 'solved') solvedGrid = g;
      }
      const [a, b] = results;
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', trials };
      if (solvedGrid) {
        grid.set(solvedGrid);
        return { status: 'solved', trials };
      }
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        moved = true;
        continue;
      }
      if (b.status === 'contradiction') {
        grid.set(a.grid);
        moved = true;
        continue;
      }
      // Both trials stuck: adopt the cells they agree on, then propagate.
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i];
          changed = true;
        }
      }
      if (changed) {
        moved = true;
        const r = propagate(puzzle, grid, S, 100000, true);
        if (r.status !== 'stuck') return { status: r.status, trials };
      }
    }
    const fixed = before - countUnknown();
    if (!moved || fixed === 0) break;
    // Probing that fixes almost nothing is spent: stop, let search take over.
    if (fixed < Math.max(2, before * 0.01)) break;
  }
  return { status: 'stuck', trials };
}

// ------------------------------------------------------------------ search --

const MAX_PLACEMENTS = 64; // enumerate a line's placements only below this
const MAX_SAMPLES = 24; // placements sampled when a line has more

// The line with the fewest consistent placements among the near-most-
// constrained lines (fewest unknown cells). Returns null when no line has
// unknowns. {isRow, index, count}
function pickBranchLine(puzzle, grid, S) {
  const { width: W, height: H, rows, cols } = puzzle;
  let minUnknown = Infinity;
  const unknowns = (isRow, i) => {
    let n = 0;
    // Braces are load-bearing here: without them the `else` binds to the
    // inner `if (... === UNKNOWN)`, not to `if (isRow)` (dangling else), and
    // a row's count comes out as known-cells x column-unknowns.
    if (isRow) {
      for (let x = 0; x < W; x++) if (grid[i * W + x] === UNKNOWN) n++;
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + i] === UNKNOWN) n++;
    }
    return n;
  };
  for (let y = 0; y < H; y++) {
    const n = unknowns(true, y);
    if (n > 0 && n < minUnknown) minUnknown = n;
  }
  for (let x = 0; x < W; x++) {
    const n = unknowns(false, x);
    if (n > 0 && n < minUnknown) minUnknown = n;
  }
  if (minUnknown === Infinity) return null;
  let best = null;
  let bestCount = Infinity;
  // A line's placement count is what matters, but counting every line each
  // node is the slowest part of the search, so count only a shortlist: the
  // lines with the fewest unknowns (up to 8 of them), plus lines whose clue
  // nearly fills the line (low slack means few placements whatever the
  // unknowns are).
  const slackOf = (clue, len) => {
    let s = len;
    for (const b of clue) s -= b;
    return s - (clue.length > 0 ? clue.length - 1 : 0);
  };
  const shortlist = [];
  for (let y = 0; y < H; y++) {
    const n = unknowns(true, y);
    if (n > 0) shortlist.push({ isRow: true, index: y, n, slack: slackOf(rows[y], W) });
  }
  for (let x = 0; x < W; x++) {
    const n = unknowns(false, x);
    if (n > 0) shortlist.push({ isRow: false, index: x, n, slack: slackOf(cols[x], H) });
  }
  shortlist.sort((a, b) => a.n - b.n || a.slack - b.slack);
  // The first 8 by (fewest unknowns, lowest slack), plus any further line
  // whose clue nearly fills it (low slack), up to 12 candidates in all.
  const candidates = shortlist.slice(0, 8);
  for (const cand of shortlist) {
    if (candidates.length >= 12) break;
    if (candidates.includes(cand)) continue;
    if (cand.slack <= 4) candidates.push(cand);
  }
  for (const cand of candidates) {
    let c;
    if (cand.isRow) {
      for (let x = 0; x < W; x++) S.rowBuf[x] = grid[cand.index * W + x];
      c = countPlacements(S.rowBuf, rows[cand.index], MAX_PLACEMENTS, S);
    } else {
      for (let y = 0; y < H; y++) S.colBuf[y] = grid[y * W + cand.index];
      c = countPlacements(S.colBuf, cols[cand.index], MAX_PLACEMENTS, S);
    }
    if (c === 0) return { isRow: cand.isRow, index: cand.index, count: 0 };
    if (c < bestCount) {
      bestCount = c;
      best = { isRow: cand.isRow, index: cand.index, count: c };
      if (c <= 2) break;
    }
  }
  return best;
}

// Score whole-line placements for a branch line by how well they feed the
// perpendicular lines' remaining needs: a placement scores +need for every
// filled cell it puts in a line that still needs filled cells, and -need for
// every empty cell it leaves there (need = the line's clue total minus the
// filled cells already placed in it). Every placement of a line fills the
// same number of cells, so the score compares only where they land.
// Placements are tried best-first; the sort is stable, so ties keep their
// enumeration/sampling order and re-runs agree.
function orderPlacements(puzzle, grid, branch, placements) {
  const { width: W, height: H, rows, cols } = puzzle;
  const scored = [];
  if (branch.isRow) {
    const need = new Int32Array(W);
    for (let x = 0; x < W; x++) {
      let filled = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === FILLED) filled++;
      let total = 0;
      for (const b of cols[x]) total += b;
      need[x] = total - filled;
    }
    for (const p of placements) {
      let s = 0;
      for (let x = 0; x < W; x++) s += p[x] === FILLED ? need[x] : -need[x];
      scored.push([s, p]);
    }
  } else {
    const need = new Int32Array(H);
    for (let y = 0; y < H; y++) {
      let filled = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === FILLED) filled++;
      let total = 0;
      for (const b of rows[y]) total += b;
      need[y] = total - filled;
    }
    for (const p of placements) {
      let s = 0;
      for (let y = 0; y < H; y++) s += p[y] === FILLED ? need[y] : -need[y];
      scored.push([s, p]);
    }
  }
  scored.sort((a, b) => b[0] - a[0]);
  return scored.map((e) => e[1]);
}

// The marginal vote for every cell of a branch line, from the
// perpendicular lines: m[c] is the fraction of the crossing line's
// consistent placements that fill the branch line's cell c. Known cells get
// 0/1 (they are already fixed); unknown cells get their column/row marginal.
// This is one round of belief propagation: each crossing line votes on what
// the branch line should do, and the sampler listens.
function branchMarginals(puzzle, grid, branch, S) {
  const { width: W, height: H, rows, cols } = puzzle;
  const m = new Float64Array(branch.isRow ? W : H);
  if (branch.isRow) {
    const y = branch.index;
    for (let x = 0; x < W; x++) {
      const v = grid[y * W + x];
      if (v === FILLED) { m[x] = 1; continue; }
      if (v === EMPTY) { m[x] = 0; continue; }
      for (let yy = 0; yy < H; yy++) S.colBuf[yy] = grid[yy * W + x];
      const mg = cellMarginal(S.colBuf, cols[x], y, S);
      m[x] = mg < 0 ? 0.5 : mg;
    }
  } else {
    const x = branch.index;
    for (let y = 0; y < H; y++) {
      const v = grid[y * W + x];
      if (v === FILLED) { m[y] = 1; continue; }
      if (v === EMPTY) { m[y] = 0; continue; }
      for (let xx = 0; xx < W; xx++) S.rowBuf[xx] = grid[y * W + xx];
      const mg = cellMarginal(S.rowBuf, rows[y], x, S);
      m[y] = mg < 0 ? 0.5 : mg;
    }
  }
  return m;
}

// Rank whole-line placements by their log-odds under the marginal vote:
// sum over filled cells of log(m / (1 - m)). A placement that fills cells
// the crossing lines think should be filled (and empties the rest) ranks
// first. Stable sort, so ties keep their sampling/enumeration order.
function scorePlacementsByMarginals(placements, m) {
  const scored = [];
  for (const p of placements) {
    let s = 0;
    for (let c = 0; c < p.length; c++) {
      if (p[c] !== FILLED) continue;
      const mc = m[c] < 1e-9 ? 1e-9 : m[c] > 1 - 1e-9 ? 1 - 1e-9 : m[c];
      s += Math.log(mc / (1 - mc));
    }
    scored.push([s, p]);
  }
  scored.sort((a, b) => b[0] - a[0]);
  return scored.map((e) => e[1]);
}

// Depth-first search for one solution. `grid` holds the solution on success
// and the best propagated partial grid on failure. `budget` is shared across
// the whole set: {nodes, maxNodes, maxNodesPerPuzzle}. `rand` is the puzzle's
// seeded PRNG. Returns true when a solution was found.
//
// Iterative, with an explicit stack: the search can run thousands of
// branchings deep (single-cell fallbacks fix one cell at a time), far past
// what the JS call stack holds, so recursion is not an option.
//
// Propagation is incremental: a child frame's grid differs from its parent's
// (already propagated to a fixed point) only on the line its placement set,
// so only that line and the perpendicular lines crossing its changed cells
// are dirty. A full re-propagation at every node would dominate the run.
function search(puzzle, grid, S, budget, rand) {
  const startNodes = budget.nodes;
  const over = () =>
    budget.nodes - startNodes >= budget.maxNodesPerPuzzle || budget.nodes >= budget.maxNodes;
  const { width: W, height: H } = puzzle;
  // A frame is one search node: its grid, the branch line chosen there, the
  // whole-line placements to try (in order), the single-cell fallback, and
  // the dirty lines for its incremental propagation (null = every line).
  const newFrame = (g, dr, dc) => ({
    g, placements: null, branch: null, pi: 0, cell: -1, cellTried: 0,
    sampled: false, dr, dc, budgetHit: false,
  });
  const stack = [newFrame(grid.slice(), null, null)];
  while (stack.length > 0) {
    const frame = stack[stack.length - 1];
    if (frame.placements === null) {
      if (over()) return false;
      budget.nodes++;
      if (frame.dr === null) {
        S.rowDirty.fill(1);
        S.colDirty.fill(1);
      } else {
        S.rowDirty.fill(0);
        S.colDirty.fill(0);
        for (const y of frame.dr) S.rowDirty[y] = 1;
        for (const x of frame.dc) S.colDirty[x] = 1;
      }
      const r = propagate(puzzle, frame.g, S, 100000, false);
      frame.budgetHit = r.status === 'budget';
      if (r.status === 'solved') {
        grid.set(frame.g);
        return true;
      }
      if (r.status === 'contradiction') {
        stack.pop();
        continue;
      }
      const branch = pickBranchLine(puzzle, frame.g, S);
      if (!branch || branch.count === 0) {
        stack.pop();
        continue;
      }
      frame.branch = branch;
      let placements;
      let sampled = false;
      // The crossing lines vote on this line's cells; placements are sampled
      // tilted by those votes and ranked best-first, so the search tries
      // the placements the rest of the grid wants before the others.
      const m = branchMarginals(puzzle, frame.g, branch, S);
      if (branch.count <= MAX_PLACEMENTS) {
        if (branch.isRow) {
          for (let x = 0; x < W; x++) S.rowBuf[x] = frame.g[branch.index * W + x];
          placements = enumPlacements(S.rowBuf, puzzle.rows[branch.index]);
        } else {
          for (let y = 0; y < H; y++) S.colBuf[y] = frame.g[y * W + branch.index];
          placements = enumPlacements(S.colBuf, puzzle.cols[branch.index]);
        }
      } else {
        sampled = true;
        if (branch.isRow) {
          for (let x = 0; x < W; x++) S.rowBuf[x] = frame.g[branch.index * W + x];
          placements = samplePlacementsWeighted(S.rowBuf, puzzle.rows[branch.index], MAX_SAMPLES, rand, S, m);
        } else {
          for (let y = 0; y < H; y++) S.colBuf[y] = frame.g[y * W + branch.index];
          placements = samplePlacementsWeighted(S.colBuf, puzzle.cols[branch.index], MAX_SAMPLES, rand, S, m);
        }
      }
      frame.placements = scorePlacementsByMarginals(placements, m);
      frame.sampled = sampled;
      frame.pi = 0;
      frame.cell = -1;
      frame.cellTried = 0;
    }
    if (frame.pi < frame.placements.length) {
      const p = frame.placements[frame.pi++];
      const h = frame.g.slice();
      const b = frame.branch;
      let dr;
      let dc;
      if (frame.budgetHit) {
        dr = null;
        dc = null;
      } else if (b.isRow) {
        dc = [];
        for (let x = 0; x < W; x++) {
          if (h[b.index * W + x] !== p[x]) dc.push(x);
          h[b.index * W + x] = p[x];
        }
        dr = [b.index];
      } else {
        dr = [];
        for (let y = 0; y < H; y++) {
          if (h[y * W + b.index] !== p[y]) dr.push(y);
          h[y * W + b.index] = p[y];
        }
        dc = [b.index];
      }
      stack.push(newFrame(h, dr, dc));
      continue;
    }
    // Whole-line placements exhausted. The single-cell fallback only makes
    // sense when the placements were sampled (incomplete): with an exhaustive
    // enumeration, every placement failing proves this node is a dead end.
    if (frame.sampled) {
      if (frame.cell === -1) {
        const b = frame.branch;
        let cell = -1;
        if (b.isRow) {
          for (let x = 0; x < W; x++) if (frame.g[b.index * W + x] === UNKNOWN) { cell = b.index * W + x; break; }
        } else {
          for (let y = 0; y < H; y++) if (frame.g[y * W + b.index] === UNKNOWN) { cell = y * W + b.index; break; }
        }
        frame.cell = cell;
        if (cell < 0) {
          stack.pop();
          continue;
        }
      }
      if (frame.cellTried < 2) {
        const v = frame.cellTried === 0 ? FILLED : EMPTY;
        frame.cellTried++;
        const h = frame.g.slice();
        h[frame.cell] = v;
        const y = (frame.cell / W) | 0;
        const x = frame.cell % W;
        stack.push(newFrame(h, frame.budgetHit ? null : [y], frame.budgetHit ? null : [x]));
        continue;
      }
    }
    stack.pop();
  }
  propagate(puzzle, grid, S, 100000, true);
  return false;
}

// -------------------------------------------------------------------- main --

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function gridText(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  const lines = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budgets, counted in search nodes (one node = one propagation) and
// probe trials, never in wall-clock time, so re-runs agree. A shared cap
// stops one hard puzzle starving the rest of the set.
// Work budgets, counted in nodes/trials, never in wall-clock time, so two
// executions agree. The 60-second wall is a hard fail (a run past it earns
// nothing), and the kit's own guidance is to keep the slowest execution near
// a third of the budget (~20 s), leaving room for a harder set and a slower
// machine, so these caps keep the worst case near that: a big puzzle burns
// its whole per-puzzle cap without solving (the 60-70 tier does not fall to
// this search even at 25,000 nodes), and at ~0.7 ms a node the four big
// puzzles cost at most ~4 x 3,500 x 0.7 ms ~ 10 s plus probing. The small
// and 40-50 puzzles solve in a handful of nodes, so the caps cost them
// nothing.
const budget = { nodes: 0, maxNodes: 20000, maxNodesPerPuzzle: 3500 };
const PROBE_TRIALS = 40000;

const ids = readdirSync(I).sort();
ids.forEach((id, idx) => {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { width: W, height: H } = puzzle;
  let maxK = 0;
  for (const c of puzzle.rows) maxK = Math.max(maxK, c.length);
  for (const c of puzzle.cols) maxK = Math.max(maxK, c.length);
  const S = makeScratch(Math.max(W, H), maxK);
  S.rowDirty = new Uint8Array(H);
  S.colDirty = new Uint8Array(W);
  S.rowBuf = new Int8Array(W);
  S.rowOut = new Int8Array(W);
  S.colBuf = new Int8Array(H);
  S.colOut = new Int8Array(H);
  const grid = new Int8Array(W * H); // all UNKNOWN
  const rand = rng(0xc0ffee + idx * 7919);
  const pr = propagate(puzzle, grid, S, 100000, true);
  if (pr.status === 'stuck') {
    const pb = probe(puzzle, grid, S, PROBE_TRIALS);
    if (pb.status === 'stuck') search(puzzle, grid, S, budget, rand);
    else if (pb.status === 'solved') { /* grid already holds the solution */ }
    // 'contradiction' cannot happen: the planted grid guarantees a solution,
    // so a contradiction means a bug — the partial grid is still emitted.
  } else if (pr.status === 'solved') {
    /* grid already holds the solution */
  } else {
    search(puzzle, grid, S, budget, rand);
  }
  const outDir = join(O, id);
  mkdirSync(outDir, { recursive: true });
  chmodSync(outDir, 0o755);
  const outFile = join(outDir, 'solution.txt');
  writeFileSync(outFile, gridText(puzzle, grid));
  chmodSync(outFile, 0o644);
});
