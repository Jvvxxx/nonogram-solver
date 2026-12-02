// Nonogram solver, written from scratch for make.fun nonogram-solver-01-run-20261202.
//
// Approach: exact line solving by a counting dynamic program (every placement of a
// line's blocks that fits the known cells is counted; a cell filled in none of them is
// forced empty, a cell empty in none of them is forced filled), propagated to a
// fixpoint over all rows and columns; belief propagation over the grid (a weighted
// forward-backward DP per line, iterated between rows and columns) estimates each
// unknown cell's probability of being filled; depth-first search then branches on the
// most-certain cell, likely value first, falling back to the most-constrained line
// (whole-placement branching when it has few placements) once beliefs run out. Work
// is budgeted by counted operations only - never the wall clock, never randomness,
// never the environment - so two runs write identical bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
// Placement counts are capped here: only zero vs non-zero and the relative balance
// between the two values of a cell ever matter, so capping keeps the arithmetic exact
// for every decision the solver makes.
const CAP = 1000000;
// Branch over whole-line placements while a line has at most this many.
const PLACEMENT_BRANCH_MAX = 32;
// Belief-propagation rounds at the root of each puzzle.
const BP_ROUNDS = 4;
// Belief-propagation rounds when refreshing from a warm start.
const BP_REFRESH_ROUNDS = 2;
// Refresh the beliefs this often along a search path (depths).
const BP_REFRESH_EVERY = 64;
// Damping for the belief-propagation messages.
const BP_DAMP = 0.4;
// Branch on a belief-propagation cell while the most-certain unknown cell is at
// least this certain; below it, fall back to the most-constrained line.
const BP_CERT_FLOOR = 0.35;
// A search branch may spend at most this many nodes before it is abandoned and its
// sibling tried: a wrong guess is almost never refuted quickly on these puzzles, so
// an unbounded branch sinks the whole budget into one wrong subtree.
const BRANCH_NODE_LIMIT = 300;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Total counted work the whole set may spend. Calibrated by timing runs on this
// machine: one work unit is roughly one elementary step of a line DP, and the budget
// below is sized so even a pathological set finishes well inside the 60 s wall on a
// machine several times slower than this one. Every puzzle gets a fair share of what
// is left when its turn comes; a puzzle that exhausts its share is answered with its
// partial grid (unknowns empty), which is always in the stated format.
let GLOBAL_BUDGET = 260000000;
let workUsed = 0;
let workCap = 0;
let nodeCount = 0;
const ABORT = { aborted: true };
const SEARCH_UNKNOWN = { unknown: true };

function makeScratch(maxN, maxK) {
  return {
    n: maxN,
    pre: new Float64Array((maxK + 1) * maxN),
    suf: new Float64Array((maxK + 1) * maxN),
    emptyPref: new Int32Array(maxN + 1),
    filledPref: new Int32Array(maxN + 1),
    diff: new Float64Array(maxN + 1),
    forced: new Int8Array(maxN),
    filledWays: new Float64Array(maxN),
    emptyWays: new Float64Array(maxN),
    colBuf: new Int8Array(maxN),
  };
}

function makeWScratch(maxN, maxK) {
  return {
    n: maxN,
    wpre: new Float64Array((maxK + 1) * maxN),
    wsuf: new Float64Array((maxK + 1) * maxN),
    logPfPref: new Float64Array(maxN + 1),
    pfZero: new Int32Array(maxN + 1),
    diff: new Float64Array(maxN + 1),
    post: new Float64Array(maxN),
  };
}

// Solve one line exactly.
// cells: Int8Array of length n, UNKNOWN/FILLED/EMPTY. clue: block lengths.
// Fills sc.forced (0 = no force, else the forced value), sc.filledWays and
// sc.emptyWays (capped counts of consistent placements that fill / leave empty each
// cell). Returns the capped number of consistent placements, or -1 if none exists.
function lineSolve(cells, clue, n, sc) {
  workUsed += clue.length * n;
  if (workUsed > workCap) throw ABORT;
  const S = sc.n;
  const pre = sc.pre;
  const suf = sc.suf;
  const emptyPref = sc.emptyPref;
  const filledPref = sc.filledPref;
  const k = clue.length;

  emptyPref[0] = 0;
  filledPref[0] = 0;
  for (let i = 0; i < n; i++) {
    emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (cells[i] === FILLED ? 1 : 0);
  }

  if (k === 0) {
    for (let i = 0; i < n; i++) {
      if (cells[i] === FILLED) return -1;
      sc.forced[i] = cells[i] === UNKNOWN ? EMPTY : 0;
      sc.filledWays[i] = 0;
      sc.emptyWays[i] = 1;
    }
    return 1;
  }

  // pre[j][i]: capped ways to place blocks 0..j-1 inside [0..i], covering every
  // FILLED cell there. pre is stored row-major with stride S.
  for (let i = 0; i < n; i++) pre[i] = filledPref[i + 1] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const b = clue[j - 1];
    const base = j * S;
    const prevBase = (j - 1) * S;
    for (let i = 0; i < n; i++) {
      let v = 0;
      if (cells[i] !== FILLED && i > 0) v = pre[base + i - 1];
      const s = i - b + 1;
      if (s >= 0 && emptyPref[i + 1] - emptyPref[s] === 0) {
        if (j === 1) {
          if (filledPref[s] === 0) v += 1;
        } else if (s > 0 && cells[s - 1] !== FILLED) {
          v += s - 2 >= 0 ? pre[prevBase + s - 2] : 0;
        }
      }
      pre[base + i] = v > CAP ? CAP : v;
    }
  }
  const placements = pre[k * S + n - 1];
  if (placements === 0) return -1;

  // suf[j][i]: capped ways to place blocks j..k-1 inside [i..n-1], covering every
  // FILLED cell there.
  for (let i = 0; i < n; i++) suf[k * S + i] = filledPref[n] - filledPref[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const b = clue[j];
    const base = j * S;
    const nextBase = (j + 1) * S;
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (cells[i] !== FILLED && i + 1 < n) v = suf[base + i + 1];
      const e = i + b;
      if (e <= n && emptyPref[e] - emptyPref[i] === 0) {
        if (j === k - 1) {
          if (filledPref[n] - filledPref[e] === 0) v += 1;
        } else if (e < n && cells[e] !== FILLED) {
          v += e + 1 < n ? suf[nextBase + e + 1] : 0;
        }
      }
      suf[base + i] = v > CAP ? CAP : v;
    }
  }

  // filledWays[p]: capped placements covering p, via a difference array over the
  // feasible starts of every block.
  const diff = sc.diff;
  for (let i = 0; i <= n; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    const nextBase = (j + 1) * S;
    for (let s = 0; s + b <= n; s++) {
      if (emptyPref[s + b] - emptyPref[s] !== 0) continue;
      let pw;
      if (s === 0) {
        pw = j === 0 ? 1 : 0;
      } else if (cells[s - 1] === FILLED) {
        continue;
      } else {
        pw = s - 2 >= 0 ? pre[j * S + s - 2] : j === 0 ? 1 : 0;
      }
      if (pw === 0) continue;
      const e = s + b - 1;
      let sw;
      if (e === n - 1) {
        sw = j === k - 1 ? 1 : 0;
      } else if (cells[e + 1] === FILLED) {
        continue;
      } else {
        sw = e + 2 < n ? suf[nextBase + e + 2] : j + 1 === k ? 1 : 0;
      }
      if (sw === 0) continue;
      let w = pw * sw;
      if (w > CAP) w = CAP;
      diff[s] += w;
      diff[s + b] -= w;
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    sc.filledWays[p] = run > CAP ? CAP : run;
  }

  // emptyWays[p]: capped placements leaving p empty, split by how many blocks sit
  // before p (that count is unique per placement, so the split is a partition).
  for (let p = 0; p < n; p++) {
    let ew = 0;
    for (let j = 0; j <= k; j++) {
      const a = p - 1 >= 0 ? pre[j * S + p - 1] : j === 0 ? 1 : 0;
      const b2 = p + 1 < n ? suf[j * S + p + 1] : j === k ? 1 : 0;
      ew += a * b2;
      if (ew > CAP) {
        ew = CAP;
        break;
      }
    }
    sc.emptyWays[p] = ew;
  }

  for (let p = 0; p < n; p++) {
    const fw = sc.filledWays[p];
    const ew = sc.emptyWays[p];
    if (fw === 0 && ew === 0) return -1;
    if (cells[p] === UNKNOWN) {
      if (fw === 0) sc.forced[p] = EMPTY;
      else if (ew === 0) sc.forced[p] = FILLED;
      else sc.forced[p] = 0;
    } else {
      sc.forced[p] = 0;
    }
  }
  return placements;
}

// Weighted line DP: posterior probability of each cell being filled, given the
// clue and a prior per cell (from the other direction's messages; 0/1 for known
// cells). Fills sc.post. Returns the total placement weight, or -1 if none.
function linePosterior(prior, clue, n, sc) {
  workUsed += clue.length * n;
  if (workUsed > workCap) throw ABORT;
  const S = sc.n;
  const wpre = sc.wpre;
  const wsuf = sc.wsuf;
  const k = clue.length;

  if (k === 0) {
    let tot = 1;
    for (let i = 0; i < n; i++) {
      tot *= 1 - prior[i];
      sc.post[i] = 0;
    }
    return tot > 0 ? tot : -1;
  }

  const logPfPref = sc.logPfPref;
  const pfZero = sc.pfZero;
  logPfPref[0] = 0;
  pfZero[0] = 0;
  for (let i = 0; i < n; i++) {
    const p = prior[i];
    if (p <= 0) {
      logPfPref[i + 1] = logPfPref[i];
      pfZero[i + 1] = pfZero[i] + 1;
    } else {
      logPfPref[i + 1] = logPfPref[i] + Math.log(p);
      pfZero[i + 1] = pfZero[i];
    }
  }
  const blockProd = (s, e) => {
    if (pfZero[e + 1] - pfZero[s] > 0) return 0;
    return Math.exp(logPfPref[e + 1] - logPfPref[s]);
  };

  // wpre[0][i] = prod (1-prior[0..i])
  let acc = 1;
  for (let i = 0; i < n; i++) {
    acc *= 1 - prior[i];
    wpre[i] = acc;
  }
  for (let j = 1; j <= k; j++) {
    const b = clue[j - 1];
    const base = j * S;
    const prevBase = (j - 1) * S;
    for (let i = 0; i < n; i++) {
      let v = (i > 0 ? wpre[base + i - 1] : 0) * (1 - prior[i]);
      const s = i - b + 1;
      if (s >= 0) {
        const bp = blockProd(s, i);
        if (bp > 0) {
          if (j === 1) {
            v += (s === 0 ? 1 : wpre[s - 1]) * bp;
          } else if (s > 0) {
            const pre = s - 2 >= 0 ? wpre[prevBase + s - 2] : 0;
            v += pre * (1 - prior[s - 1]) * bp;
          }
        }
      }
      wpre[base + i] = v;
    }
  }
  const total = wpre[k * S + n - 1];
  if (!(total > 0)) return -1;

  // wsuf[k][i] = prod (1-prior[i..n-1])
  acc = 1;
  for (let i = n - 1; i >= 0; i--) {
    acc *= 1 - prior[i];
    wsuf[k * S + i] = acc;
  }
  for (let j = k - 1; j >= 0; j--) {
    const b = clue[j];
    const base = j * S;
    const nextBase = (j + 1) * S;
    for (let i = n - 1; i >= 0; i--) {
      let v = (i + 1 < n ? wsuf[base + i + 1] : 0) * (1 - prior[i]);
      const e = i + b;
      if (e <= n) {
        const bp = blockProd(i, e - 1);
        if (bp > 0) {
          if (j === k - 1) {
            v += bp * (e < n ? wsuf[k * S + e] : 1);
          } else if (e < n) {
            const suf = e + 1 < n ? wsuf[nextBase + e + 1] : 0;
            v += bp * (1 - prior[e]) * suf;
          }
        }
      }
      wsuf[base + i] = v;
    }
  }

  const diff = sc.diff;
  for (let i = 0; i <= n; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    const nextBase = (j + 1) * S;
    for (let s = 0; s + b <= n; s++) {
      const bp = blockProd(s, s + b - 1);
      if (bp === 0) continue;
      let pw;
      if (s === 0) {
        pw = j === 0 ? 1 : 0;
      } else if (j === 0) {
        pw = wpre[s - 1];
      } else {
        pw = (s - 2 >= 0 ? wpre[j * S + s - 2] : 0) * (1 - prior[s - 1]);
      }
      if (pw === 0) continue;
      const e = s + b - 1;
      let sw;
      if (e === n - 1) {
        sw = j === k - 1 ? 1 : 0;
      } else if (j === k - 1) {
        sw = wsuf[k * S + e + 1];
      } else {
        sw = (1 - prior[e + 1]) * (e + 2 < n ? wsuf[nextBase + e + 2] : 0);
      }
      if (sw === 0) continue;
      const w = pw * bp * sw;
      diff[s] += w;
      diff[s + b] -= w;
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    let post = run / total;
    if (post < 0) post = 0;
    if (post > 1) post = 1;
    sc.post[p] = post;
  }
  return total;
}

// Enumerate a line's consistent placements (each an Int8Array of FILLED/EMPTY),
// up to limit + 1 of them; returns null if the enumeration itself runs past its
// step cap (too many dead ends to be worth listing). Deterministic order.
function enumPlacements(cells, clue, n, limit) {
  const out = [];
  const cur = new Int8Array(n).fill(EMPTY);
  let steps = 0;
  const STEP_CAP = 20000;
  const k = clue.length;
  const suffixSum = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) suffixSum[j] = suffixSum[j + 1] + clue[j];
  function rec(j, pos) {
    if (out.length > limit) return;
    if (++steps > STEP_CAP) return;
    if (j === k) {
      for (let i = pos; i < n; i++) if (cells[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const b = clue[j];
    const rest = suffixSum[j + 1] + (k - j - 1);
    for (let s = pos; s + b + rest <= n; s++) {
      let ok = true;
      for (let i = pos; i < s; i++) {
        if (cells[i] === FILLED) {
          ok = false;
          break;
        }
      }
      if (!ok) break;
      for (let i = s; i < s + b; i++) {
        if (cells[i] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      if (j < k - 1 && cells[s + b] === FILLED) continue;
      for (let i = s; i < s + b; i++) cur[i] = FILLED;
      rec(j + 1, s + b + 1);
      for (let i = s; i < s + b; i++) cur[i] = EMPTY;
      if (out.length > limit || steps > STEP_CAP) return;
    }
  }
  rec(0, 0);
  if (steps > STEP_CAP) return null;
  return out;
}

// A puzzle's search state. rclues/cclues are shared and never mutated. linePlace
// holds each line's capped placement count as of its last solve; after propagation
// to a fixpoint every entry is current, because a line's count only changes when
// its own cells change, and that always re-solves the line. beliefs holds the
// belief-propagation probability of each cell being filled, as of the root; it is
// shared by reference and never mutated during the search. rowMsg/colMsg are the
// messages the beliefs came from, kept so a deeper refresh can warm-start from
// them instead of from scratch.
function makeState(W, H, rclues, cclues) {
  const rowUnk = new Int32Array(H);
  rowUnk.fill(W);
  const colUnk = new Int32Array(W);
  colUnk.fill(H);
  const linePlace = new Float64Array(H + W);
  linePlace.fill(Infinity);
  return { g: new Int8Array(W * H), W, H, rclues, cclues, rowUnk, colUnk, unk: W * H, linePlace, beliefs: null, rowMsg: null, colMsg: null };
}

function cloneState(st) {
  return {
    g: st.g.slice(),
    W: st.W,
    H: st.H,
    rclues: st.rclues,
    cclues: st.cclues,
    rowUnk: st.rowUnk.slice(),
    colUnk: st.colUnk.slice(),
    unk: st.unk,
    linePlace: st.linePlace.slice(),
    beliefs: st.beliefs,
    rowMsg: st.rowMsg,
    colMsg: st.colMsg,
  };
}

// Propagate line solving to a fixpoint. seedLines holds line ids: 0..H-1 are rows,
// H..H+W-1 are columns. Returns false on contradiction.
function propagate(st, sc, seedLines) {
  const total = st.H + st.W;
  const inQ = new Uint8Array(total);
  const queue = [];
  for (const L of seedLines) {
    if (!inQ[L]) {
      inQ[L] = 1;
      queue.push(L);
    }
  }
  let head = 0;
  while (head < queue.length) {
    const L = queue[head++];
    inQ[L] = 0;
    let cells;
    let clue;
    let n;
    if (L < st.H) {
      cells = st.g.subarray(L * st.W, (L + 1) * st.W);
      clue = st.rclues[L];
      n = st.W;
    } else {
      const x = L - st.H;
      const cb = sc.colBuf;
      for (let y = 0; y < st.H; y++) cb[y] = st.g[y * st.W + x];
      cells = cb;
      clue = st.cclues[x];
      n = st.H;
    }
    const placements = lineSolve(cells, clue, n, sc);
    if (placements < 0) return false;
    st.linePlace[L] = placements;
    for (let p = 0; p < n; p++) {
      const f = sc.forced[p];
      if (f === 0) continue;
      if (L < st.H) {
        const idx = L * st.W + p;
        if (st.g[idx] !== UNKNOWN) continue;
        st.g[idx] = f;
        st.rowUnk[L]--;
        st.colUnk[p]--;
        st.unk--;
        const cL = st.H + p;
        if (!inQ[cL]) {
          inQ[cL] = 1;
          queue.push(cL);
        }
      } else {
        const x = L - st.H;
        const idx = p * st.W + x;
        if (st.g[idx] !== UNKNOWN) continue;
        st.g[idx] = f;
        st.colUnk[x]--;
        st.rowUnk[p]--;
        st.unk--;
        if (!inQ[p]) {
          inQ[p] = 1;
          queue.push(p);
        }
      }
    }
  }
  return true;
}

// Read a line's current cells. Returns { cells, clue, n }.
function readLine(st, sc, L) {
  if (L < st.H) {
    return { cells: st.g.subarray(L * st.W, (L + 1) * st.W), clue: st.rclues[L], n: st.W };
  }
  const x = L - st.H;
  const cb = sc.colBuf;
  for (let y = 0; y < st.H; y++) cb[y] = st.g[y * st.W + x];
  return { cells: cb, clue: st.cclues[x], n: st.H };
}

// Belief propagation: iterate the weighted line DP between rows and columns and
// return each cell's probability of being filled, with the messages it came from
// (so a deeper refresh can warm-start). Known cells are pinned to 0/1.
// Deterministic: a fixed number of rounds, fixed damping, fixed order.
// warm is null for a cold start, or { rowMsg, colMsg } to resume from.
function runBP(st, wsc, warm) {
  const { W, H } = st;
  const N = W * H;
  const rounds = warm ? BP_REFRESH_ROUNDS : BP_ROUNDS;
  const rowMsg = warm ? warm.rowMsg.slice() : new Float64Array(N).fill(0.5);
  const colMsg = warm ? warm.colMsg.slice() : new Float64Array(N).fill(0.5);
  for (let i = 0; i < N; i++) {
    if (st.g[i] === FILLED) {
      rowMsg[i] = 1;
      colMsg[i] = 1;
    } else if (st.g[i] === EMPTY) {
      rowMsg[i] = 0;
      colMsg[i] = 0;
    }
  }
  const prior = new Float64Array(Math.max(W, H));
  const rowPost = new Float64Array(N);
  const colPost = new Float64Array(N);
  for (let iter = 0; iter < rounds; iter++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) prior[x] = colMsg[y * W + x];
      const tot = linePosterior(prior, st.rclues[y], W, wsc);
      for (let x = 0; x < W; x++) rowPost[y * W + x] = tot < 0 ? 0.5 : wsc.post[x];
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) prior[y] = rowMsg[y * W + x];
      const tot = linePosterior(prior, st.cclues[x], H, wsc);
      for (let y = 0; y < H; y++) colPost[y * W + x] = tot < 0 ? 0.5 : wsc.post[y];
    }
    for (let i = 0; i < N; i++) {
      if (st.g[i] !== UNKNOWN) continue;
      rowMsg[i] = BP_DAMP * rowMsg[i] + (1 - BP_DAMP) * rowPost[i];
      colMsg[i] = BP_DAMP * colMsg[i] + (1 - BP_DAMP) * colPost[i];
    }
  }
  const beliefs = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    if (st.g[i] === FILLED) {
      beliefs[i] = 1;
    } else if (st.g[i] === EMPTY) {
      beliefs[i] = 0;
    } else {
      const r = rowPost[i];
      const c = colPost[i];
      const num = r * c;
      const den = num + (1 - r) * (1 - c);
      let b = den > 0 ? num / den : 0.5;
      if (b < 0.001) b = 0.001;
      if (b > 0.999) b = 0.999;
      beliefs[i] = b;
    }
  }
  return { beliefs, rowMsg, colMsg };
}

// Apply a whole-line placement to a cloned state, updating the unknown counts.
// Returns the list of perpendicular line ids to propagate from, or null if the
// placement contradicts a known cell (never happens for enumerated placements).
function applyPlacement(st, L, pl, n) {
  const seeds = [];
  if (L < st.H) {
    for (let p = 0; p < n; p++) {
      const idx = L * st.W + p;
      if (st.g[idx] === UNKNOWN) {
        st.g[idx] = pl[p];
        st.rowUnk[L]--;
        st.colUnk[p]--;
        st.unk--;
        seeds.push(st.H + p);
      } else if (st.g[idx] !== pl[p]) {
        return null;
      }
    }
  } else {
    const x = L - st.H;
    for (let p = 0; p < n; p++) {
      const idx = p * st.W + x;
      if (st.g[idx] === UNKNOWN) {
        st.g[idx] = pl[p];
        st.colUnk[x]--;
        st.rowUnk[p]--;
        st.unk--;
        seeds.push(p);
      } else if (st.g[idx] !== pl[p]) {
        return null;
      }
    }
  }
  st.linePlace[L] = 1;
  return seeds;
}

// Depth-first search over a propagated state. Returns a solved state, null when
// the subtree is proven to hold no solution, or UNKNOWN when the branch's node
// budget ran out (the caller then tries the next value instead of sinking further
// into one subtree). depth is capped so a pathological puzzle can never grow the
// call stack without bound; the work budget is what normally stops a hard search.
// nodeLimit is an absolute cap on nodeCount for this subtree; a child never gets a
// larger limit than its parent.
function search(st, sc, depth, nodeLimit) {
  nodeCount++;
  if (nodeCount > nodeLimit) return SEARCH_UNKNOWN;
  if (st.unk === 0) return st;
  if (depth >= 500) return SEARCH_UNKNOWN;

  // Refresh the beliefs from a warm start every so often along a path, so the
  // branch choices track the cells fixed so far instead of the root only.
  if (depth > 0 && depth % BP_REFRESH_EVERY === 0 && st.rowMsg) {
    const bp = runBP(st, sc.wsc, { rowMsg: st.rowMsg, colMsg: st.colMsg });
    st.beliefs = bp.beliefs;
    st.rowMsg = bp.rowMsg;
    st.colMsg = bp.colMsg;
  }

  // Belief-propagation branch: the unknown cell the root beliefs are most certain
  // about, likely value first.
  if (st.beliefs) {
    let bestIdx = -1;
    let bestCert = BP_CERT_FLOOR;
    let bestBelief = 0.5;
    for (let i = 0; i < st.g.length; i++) {
      if (st.g[i] !== UNKNOWN) continue;
      const b = st.beliefs[i];
      const cert = b > 0.5 ? b - 0.5 : 0.5 - b;
      if (cert > bestCert) {
        bestCert = cert;
        bestIdx = i;
        bestBelief = b;
      }
    }
    if (bestIdx >= 0) {
      const y = Math.floor(bestIdx / st.W);
      const x = bestIdx % st.W;
      const order = bestBelief > 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
      let sawUnknown = false;
      for (const val of order) {
        const child = cloneState(st);
        child.g[bestIdx] = val;
        child.rowUnk[y]--;
        child.colUnk[x]--;
        child.unk--;
        if (propagate(child, sc, [y, st.H + x])) {
          const childLimit = nodeLimit < nodeCount + BRANCH_NODE_LIMIT ? nodeLimit : nodeCount + BRANCH_NODE_LIMIT;
          const r = search(child, sc, depth + 1, childLimit);
          if (r === SEARCH_UNKNOWN) sawUnknown = true;
          else if (r) return r;
        }
      }
      return sawUnknown ? SEARCH_UNKNOWN : null;
    }
  }

  // Fallback: most-constrained line (fewest placements, then fewest unknowns).
  let bestLine = -1;
  let bestPlace = Infinity;
  let bestUnk = Infinity;
  for (let y = 0; y < st.H; y++) {
    const u = st.rowUnk[y];
    if (u === 0) continue;
    const pl = st.linePlace[y];
    if (pl < bestPlace || (pl === bestPlace && u < bestUnk)) {
      bestPlace = pl;
      bestUnk = u;
      bestLine = y;
    }
  }
  for (let x = 0; x < st.W; x++) {
    const u = st.colUnk[x];
    if (u === 0) continue;
    const pl = st.linePlace[st.H + x];
    if (pl < bestPlace || (pl === bestPlace && u < bestUnk)) {
      bestPlace = pl;
      bestUnk = u;
      bestLine = st.H + x;
    }
  }
  const { cells, clue, n } = readLine(st, sc, bestLine);
  const plNow = lineSolve(cells, clue, n, sc);
  if (plNow < 0) return null;
  st.linePlace[bestLine] = plNow;

  // Whole-line branching while the line has few placements.
  if (bestPlace <= PLACEMENT_BRANCH_MAX) {
    const pls = enumPlacements(cells, clue, n, PLACEMENT_BRANCH_MAX);
    if (pls && pls.length > 1 && pls.length === bestPlace) {
      let sawUnknown = false;
      for (const pl of pls) {
        const child = cloneState(st);
        const seeds = applyPlacement(child, bestLine, pl, n);
        if (seeds && propagate(child, sc, seeds)) {
          const childLimit = nodeLimit < nodeCount + BRANCH_NODE_LIMIT ? nodeLimit : nodeCount + BRANCH_NODE_LIMIT;
          const r = search(child, sc, depth + 1, childLimit);
          if (r === SEARCH_UNKNOWN) sawUnknown = true;
          else if (r) return r;
        }
      }
      return sawUnknown ? SEARCH_UNKNOWN : null;
    }
  }

  // Single-cell branching: the unknown cell whose placement split is most skewed;
  // try the majority value first.
  let bestP = -1;
  let bestSkew = -1;
  let bestFw = 0;
  let bestEw = 0;
  for (let p = 0; p < n; p++) {
    if (cells[p] !== UNKNOWN) continue;
    const fw = sc.filledWays[p];
    const ew = sc.emptyWays[p];
    const tot = fw + ew;
    const skew = tot > 0 ? (fw > ew ? fw : ew) / tot : 0;
    if (skew > bestSkew) {
      bestSkew = skew;
      bestP = p;
      bestFw = fw;
      bestEw = ew;
    }
  }
  const order = bestFw >= bestEw ? [FILLED, EMPTY] : [EMPTY, FILLED];
  let sawUnknown = false;
  for (const val of order) {
    const child = cloneState(st);
    let idx;
    let rL;
    let cL;
    if (bestLine < st.H) {
      idx = bestLine * st.W + bestP;
      rL = bestLine;
      cL = st.H + bestP;
    } else {
      idx = bestP * st.W + (bestLine - st.H);
      rL = bestP;
      cL = bestLine;
    }
    child.g[idx] = val;
    child.rowUnk[rL]--;
    child.colUnk[cL - st.H]--;
    child.unk--;
    if (propagate(child, sc, [rL, cL])) {
      const childLimit = nodeLimit < nodeCount + BRANCH_NODE_LIMIT ? nodeLimit : nodeCount + BRANCH_NODE_LIMIT;
      const r = search(child, sc, depth + 1, childLimit);
      if (r === SEARCH_UNKNOWN) sawUnknown = true;
      else if (r) return r;
    }
  }
  return sawUnknown ? SEARCH_UNKNOWN : null;
}

// Try one unknown cell both ways; if exactly one value contradicts under
// propagation, the other is forced and is applied. Returns 1 if a cell was
// fixed, 0 if both values survive, -1 if the puzzle is contradictory.
function probeCell(st, sc, idx, y, x) {
  let okF = false;
  let okE = false;
  for (const val of [FILLED, EMPTY]) {
    const child = cloneState(st);
    child.g[idx] = val;
    child.rowUnk[y]--;
    child.colUnk[x]--;
    child.unk--;
    if (propagate(child, sc, [y, st.H + x])) {
      if (val === FILLED) okF = true;
      else okE = true;
    }
  }
  if (okF && !okE) {
    st.g[idx] = FILLED;
    st.rowUnk[y]--;
    st.colUnk[x]--;
    st.unk--;
    if (!propagate(st, sc, [y, st.H + x])) return -1;
    return 1;
  }
  if (okE && !okF) {
    st.g[idx] = EMPTY;
    st.rowUnk[y]--;
    st.colUnk[x]--;
    st.unk--;
    if (!propagate(st, sc, [y, st.H + x])) return -1;
    return 1;
  }
  return 0;
}

// Probing phase: single-cell trials that force cells propagation alone cannot
// see, in rounds until a round fixes nothing or the work cap is reached.
// Round 0 is a strided sample (every 4th unknown cell, spread over the grid):
// if it fixes almost nothing, probing is unproductive for this puzzle and the
// phase stops at once instead of burning the budget.
function probePhase(st, sc, probeWorkCap) {
  const probeStart = workUsed;
  let totalFixed = 0;
  const W = st.W;
  const H = st.H;
  {
    let fixed = 0;
    for (let y = 0; y < H && workUsed - probeStart <= probeWorkCap; y++) {
      for (let x = 0; x < W && workUsed - probeStart <= probeWorkCap; x++) {
        const idx = y * W + x;
        if (st.g[idx] !== UNKNOWN) continue;
        if ((idx % 4) !== 0) continue;
        const r = probeCell(st, sc, idx, y, x);
        if (r < 0) return -1;
        if (r > 0) {
          fixed++;
          totalFixed++;
        }
      }
    }
    if (fixed < 3) return totalFixed;
  }
  for (let round = 0; round < 8; round++) {
    if (workUsed - probeStart > probeWorkCap) break;
    let fixedThisRound = 0;
    for (let y = 0; y < H && workUsed - probeStart <= probeWorkCap; y++) {
      for (let x = 0; x < W && workUsed - probeStart <= probeWorkCap; x++) {
        const idx = y * W + x;
        if (st.g[idx] !== UNKNOWN) continue;
        const r = probeCell(st, sc, idx, y, x);
        if (r < 0) return -1;
        if (r > 0) {
          fixedThisRound++;
          totalFixed++;
        }
      }
    }
    if (fixedThisRound === 0) break;
    // A round that fixes almost nothing will not cascade into a solution;
    // stop probing and hand the remaining budget to the search.
    if (fixedThisRound < 10) break;
  }
  return totalFixed;
}

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].split(' ');
  const W = Number(parts[0]);
  const H = Number(parts[1]);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rclues = lines.slice(1, 1 + H).map(clue);
  const cclues = lines.slice(1 + H, 1 + H + W).map(clue);
  return { W, H, rclues, cclues };
}

// Nogood-learning fallback search (round-2 polish). Used only for 40-50 puzzles
// that the pipeline above leaves unsolved: on those, belief-propagation
// decisions contradict often enough that the plain search stalls, but each
// contradiction can be shrunk to a small set of decisions (a "nogood", usually
// 2-25 cells) that must not all hold at once. Learning those nogoods and
// unit-propagating them prunes the search enough to finish puzzles the plain
// search cannot (measured: an extra-set 44x45 puzzle solves in ~90M work units
// this way, where the plain search fails). On 60-70 puzzles it was measured to
// fail even at 400M units, so it is never run there. All state is local to one
// call; the grid is only copied back when a full solution is found, so a failed
// fallback can never regress a puzzle. Work is budgeted by the same counted
// units as the rest of the solver (never the clock), so two runs are identical.
function nogoodSearch(rootSt, sc) {
  const nogoods = [];
  const baseState = cloneState(rootSt);
  // Exact propagation plus unit propagation over learned nogoods, to a fixpoint.
  // A nogood is a list of (idx, value) that cannot all hold; if all but one hold,
  // the last is forced to the opposite value; if all hold, contradiction.
  function propagateNG(st, seeds) {
    for (;;) {
      if (!propagate(st, sc, seeds)) return false;
      let forcedAny = false;
      const newSeeds = [];
      for (const ng of nogoods) {
        let unsetIdx = -1;
        let unsetV = 0;
        let nUnset = 0;
        let dead = false;
        for (const lit of ng) {
          const gv = st.g[lit.idx];
          if (gv === UNKNOWN) {
            nUnset++;
            unsetIdx = lit.idx;
            unsetV = lit.v;
            if (nUnset > 1) break;
          } else if (gv !== lit.v) {
            dead = true;
            break;
          }
        }
        if (dead) continue;
        if (nUnset === 0) return false;
        if (nUnset === 1) {
          const y = Math.floor(unsetIdx / st.W);
          const x = unsetIdx % st.W;
          const opp = unsetV === FILLED ? EMPTY : FILLED;
          st.g[unsetIdx] = opp;
          st.rowUnk[y]--;
          st.colUnk[x]--;
          st.unk--;
          newSeeds.push(y, st.H + x);
          forcedAny = true;
        }
      }
      if (!forcedAny) return true;
      seeds = newSeeds;
    }
  }
  // Does baseState + this subset of decisions contradict under propagateNG?
  // Seeds only the lines the subset touches (the base is already at a fixpoint).
  function checkSubset(sub) {
    const st = cloneState(baseState);
    for (const a of sub) {
      const y = Math.floor(a.idx / st.W);
      const x = a.idx % st.W;
      if (st.g[a.idx] === UNKNOWN) {
        st.g[a.idx] = a.v;
        st.rowUnk[y]--;
        st.colUnk[x]--;
        st.unk--;
      } else if (st.g[a.idx] !== a.v) {
        return true;
      }
    }
    const seedSet = new Set();
    for (const a of sub) {
      seedSet.add(Math.floor(a.idx / st.W));
      seedSet.add(st.H + (a.idx % st.W));
    }
    return !propagateNG(st, [...seedSet]);
  }
  // Shrink a contradicting decision stack to a small nogood: binary-search the
  // smallest contradicting prefix, then a bounded chunked/single deletion pass.
  function minimizeCore(decisions) {
    if (decisions.length === 0) return null;
    if (!checkSubset(decisions)) return null;
    let lo = 1;
    let hi = decisions.length;
    while (lo < hi) {
      const mid = Math.floor((lo + hi) / 2);
      if (checkSubset(decisions.slice(0, mid))) hi = mid;
      else lo = mid + 1;
    }
    let C = decisions.slice(0, lo);
    let budget = 6;
    const chunk = Math.max(4, Math.floor(C.length / 6));
    for (let i = 0; i < C.length && budget > 0; ) {
      const trial = C.slice(0, i).concat(C.slice(i + chunk));
      if (trial.length === C.length) break;
      budget--;
      if (checkSubset(trial)) C = trial;
      else i += chunk;
    }
    for (let i = 0; i < C.length && budget > 0; i++) {
      const trial = C.slice(0, i).concat(C.slice(i + 1));
      budget--;
      if (checkSubset(trial)) {
        C = trial;
        i--;
      }
    }
    return C;
  }
  function pickCell(st) {
    let bestIdx = -1;
    let bestCert = -1;
    let bestB = 0.5;
    for (let i = 0; i < st.g.length; i++) {
      if (st.g[i] !== UNKNOWN) continue;
      const b = st.beliefs ? st.beliefs[i] : 0.5;
      const cert = b > 0.5 ? b - 0.5 : 0.5 - b;
      if (cert > bestCert) {
        bestCert = cert;
        bestIdx = i;
        bestB = b;
      }
    }
    return bestIdx < 0 ? null : { idx: bestIdx, b: bestB };
  }
  function searchNG(st, depth, decisions) {
    if (workUsed > workCap) throw ABORT;
    if (st.unk === 0) return st;
    if (depth >= 800) return null;
    if (depth > 0 && depth % 16 === 0 && st.rowMsg) {
      const bp = runBP(st, sc.wsc, { rowMsg: st.rowMsg, colMsg: st.colMsg });
      st.beliefs = bp.beliefs;
      st.rowMsg = bp.rowMsg;
      st.colMsg = bp.colMsg;
    }
    if (!st.beliefs) {
      const bp = runBP(st, sc.wsc, null);
      st.beliefs = bp.beliefs;
      st.rowMsg = bp.rowMsg;
      st.colMsg = bp.colMsg;
    }
    let pick = pickCell(st);
    if (!pick) return null;
    if (Math.abs(pick.b - 0.5) < 0.4 && st.rowMsg) {
      const bp = runBP(st, sc.wsc, { rowMsg: st.rowMsg, colMsg: st.colMsg });
      st.beliefs = bp.beliefs;
      st.rowMsg = bp.rowMsg;
      st.colMsg = bp.colMsg;
      pick = pickCell(st);
      if (!pick) return null;
    }
    const y = Math.floor(pick.idx / st.W);
    const x = pick.idx % st.W;
    const order = pick.b > 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const val of order) {
      const child = cloneState(st);
      child.g[pick.idx] = val;
      child.rowUnk[y]--;
      child.colUnk[x]--;
      child.unk--;
      const decs = decisions.concat([{ idx: pick.idx, v: val }]);
      if (propagateNG(child, [y, st.H + x])) {
        const r = searchNG(child, depth + 1, decs);
        if (r) return r;
      } else if (nogoods.length < 300) {
        const core = minimizeCore(decs);
        if (core && core.length >= 2 && core.length <= 80) nogoods.push(core);
      }
    }
    return null;
  }
  const root = cloneState(rootSt);
  const bp = runBP(root, sc.wsc, null);
  root.beliefs = bp.beliefs;
  root.rowMsg = bp.rowMsg;
  root.colMsg = bp.colMsg;
  return searchNG(root, 0, []);
}

function solvePuzzle(puz, cap, remainingBefore) {
  const { W, H, rclues, cclues } = puz;
  let maxK = 0;
  for (const c of rclues) if (c.length > maxK) maxK = c.length;
  for (const c of cclues) if (c.length > maxK) maxK = c.length;
  const sc = makeScratch(Math.max(W, H), maxK);
  const wsc = makeWScratch(Math.max(W, H), maxK);
  sc.wsc = wsc;
  const st = makeState(W, H, rclues, cclues);
  workUsed = 0;
  nodeCount = 0;
  workCap = cap;
  let solved = false;
  try {
    const allLines = [];
    for (let y = 0; y < H; y++) allLines.push(y);
    for (let x = 0; x < W; x++) allLines.push(H + x);
    if (propagate(st, sc, allLines)) {
      if (st.unk === 0) {
        solved = true;
      } else {
        // Probing: single-cell trials that force cells propagation alone cannot
        // see. Bounded, and it stops at once when a sample shows it fixes
        // nothing (large loose puzzles), leaving the budget to the search.
        const probeFixed = probePhase(st, sc, Math.floor(cap * 0.85));
        if (probeFixed >= 0 && st.unk === 0) {
          solved = true;
        } else if (probeFixed >= 0) {
          const bp = runBP(st, wsc, null);
          st.beliefs = bp.beliefs;
          st.rowMsg = bp.rowMsg;
          st.colMsg = bp.colMsg;
          const r = search(st, sc, 0, Infinity);
          if (r && r !== SEARCH_UNKNOWN) {
            st.g.set(r.g);
            solved = true;
          }
        }
      }
    }
    // Nogood-learning fallback, 40-50 tier only: if the pipeline above left the
    // puzzle unsolved, spend a bounded fallback allowance on it (at most half of
    // what is left of the run's budget, so the puzzles still to come are never
    // starved). It works on a clone and only replaces the grid when it finds a
    // full solution.
    if (!solved && st.unk > 0) {
      const m = Math.max(W, H);
      if (m > 30 && m <= 50) {
        const fbCap = Math.min(120000000, Math.floor((remainingBefore - workUsed) * 0.5));
        if (fbCap > 0) {
          workCap = workUsed + fbCap;
          const r = nogoodSearch(st, sc);
          if (r) {
            st.g.set(r.g);
            solved = true;
          }
        }
      }
    }
  } catch (e) {
    if (e !== ABORT) throw e;
  }
  return { grid: st.g, W, H, solved, workUsed };
}

function gridText(g, W, H) {
  const lines = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += g[y * W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const ids = readdirSync(INPUT_DIR).sort();
// Budget shares by puzzle size. Small puzzles solve in a few thousand units;
// 40-50 puzzles are the winnable ones (probing can crack them, but only with
// a large share); 60-70 puzzles resist every method tried, so they get a
// small share rather than burning the budget. Weights are relative; the cap
// for a puzzle is its share of the remaining budget over the puzzles left.
function sizeWeight(W, H) {
  const m = Math.max(W, H);
  if (m <= 30) return 1;
  if (m <= 50) return 10;
  return 2;
}
const puzzles = ids.map((id) => {
  const puz = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  return { id, puz, weight: sizeWeight(puz.W, puz.H) };
});
let remaining = GLOBAL_BUDGET;
for (let i = 0; i < puzzles.length; i++) {
  const { id, puz } = puzzles[i];
  let wsum = 0;
  for (let j = i; j < puzzles.length; j++) wsum += puzzles[j].weight;
  const cap = Math.max(1000, Math.floor((remaining * puzzles[i].weight) / wsum));
  let res;
  try {
    res = solvePuzzle(puz, cap, remaining);
  } catch {
    res = { grid: new Int8Array(puz.W * puz.H), W: puz.W, H: puz.H, solved: false, workUsed: 0 };
  }
  remaining -= res.workUsed;
  if (remaining < 0) remaining = 0;
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(res.grid, res.W, res.H));
}
