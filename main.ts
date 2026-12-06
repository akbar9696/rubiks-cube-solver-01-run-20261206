// Rubik's Cube solver: a two-phase search written from first principles.
//
// Idea (Kociemba's two-phase split, re-derived here): first drive the cube into
// the subgroup G1 where every corner and edge is oriented and the four middle
// (UD-slice) edges sit in the slice, using any of the 18 face turns; then finish
// it with only U/D quarter turns and R/L/F/B half turns, which never leave G1.
// Both phases are depth-first IDA* searches guided by pruning tables that are
// built at start-up by breadth-first search over the phase coordinates, so the
// program needs no stored tables and stays far under the 1 MiB repo cap.
// The search is fully deterministic: fixed move order, node-count budgets only,
// no clock, no randomness, so two runs write identical bytes.
//
// Coordinates (phase 1): corner twist (0..2186), edge flip (0..2047) and the
// positions of the four slice edges (0..494). Phase 2: corner permutation
// (0..40319), permutation of the eight U/D edges (0..40319) and permutation of
// the four slice edges (0..23). Pruning tables pair slice with each other
// coordinate, which is what makes the search tight enough to find solutions
// near the scramble length instead of the first 22-move answer a plain
// two-phase pass returns.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ------------------------------------------------------------------ cube model
// Corners URF UFL ULB UBR DFR DLF DBL DRB (0..7); edges UR UF UL UB DR DF DL DB
// FR FL BL BR (0..11). A quarter turn is a 4-cycle of the corners and a 4-cycle
// of the edges on that face, plus an orientation change for the corners and
// edges that arrive on the face (U/D turns change none).
const CCYC = [
  [0, 1, 2, 3], // U: URF->UFL->ULB->UBR
  [0, 3, 7, 4], // R: URF->UBR->DRB->DFR
  [0, 4, 5, 1], // F: URF->DFR->DLF->UFL
  [4, 7, 6, 5], // D: DFR->DRB->DBL->DLF
  [2, 1, 5, 6], // L: ULB->UFL->DLF->DBL
  [2, 6, 7, 3], // B: ULB->DBL->DRB->UBR
];
const ECYC = [
  [0, 1, 2, 3], // U: UR->UF->UL->UB
  [0, 11, 4, 8], // R: UR->BR->DR->FR
  [1, 8, 5, 9], // F: UF->FR->DF->FL
  [4, 7, 6, 5], // D: DR->DB->DL->DF
  [2, 9, 6, 10], // L: UL->FL->DL->BL
  [3, 10, 7, 11], // B: UB->BL->DB->BR
];
// Orientation change of a corner arriving at each position (0 for U and D).
const CDELTA = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
// Flip of an edge arriving at each position (only F and B flip edges).
const EDELTA = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];
// "from" permutation for a quarter turn: new piece at `to` comes from `from`.
const CPFROM = [];
const EPFROM = [];
for (let f = 0; f < 6; f++) {
  const cp = [0, 1, 2, 3, 4, 5, 6, 7];
  const ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
  const cc = CCYC[f];
  const ec = ECYC[f];
  for (let i = 0; i < 4; i++) cp[cc[(i + 1) % 4]] = cc[i];
  for (let i = 0; i < 4; i++) ep[ec[(i + 1) % 4]] = ec[i];
  CPFROM.push(cp);
  EPFROM.push(ep);
}

const _ocp = new Array(8);
const _oco = new Array(8);
const _oep = new Array(12);
const _oeo = new Array(12);
function quarter(cp, co, ep, eo, f) {
  for (let i = 0; i < 8; i++) { _ocp[i] = cp[i]; _oco[i] = co[i]; }
  for (let i = 0; i < 12; i++) { _oep[i] = ep[i]; _oeo[i] = eo[i]; }
  const cf = CPFROM[f];
  const cd = CDELTA[f];
  const ef = EPFROM[f];
  const ed = EDELTA[f];
  for (let to = 0; to < 8; to++) {
    const fr = cf[to];
    cp[to] = _ocp[fr];
    co[to] = (_oco[fr] + cd[to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    const fr = ef[to];
    ep[to] = _oep[fr];
    eo[to] = (_oeo[fr] + ed[to]) % 2;
  }
}
// Move index m = face * 3 + power (0 quarter, 1 half, 2 counter-quarter).
function applyMove(cp, co, ep, eo, m) {
  const f = (m / 3) | 0;
  const n = (m % 3) + 1;
  for (let i = 0; i < n; i++) quarter(cp, co, ep, eo, f);
}

const IDCP = [0, 1, 2, 3, 4, 5, 6, 7];
const IDEP = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const ZCO = [0, 0, 0, 0, 0, 0, 0, 0];
const ZEO = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

// ------------------------------------------------------------- facelet parsing
// Facelet indices (0-based) of each corner / edge, in Kociemba order U R F D L B.
const CFACE = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EFACE = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const CCOL = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const ECOL = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
function parseFacelets(s) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    const a = s[CFACE[i][0]];
    const b = s[CFACE[i][1]];
    const c = s[CFACE[i][2]];
    let p = -1;
    for (let k = 0; k < 8; k++) {
      const col = CCOL[k];
      if ((col[0] === a || col[0] === b || col[0] === c) &&
          (col[1] === a || col[1] === b || col[1] === c) &&
          (col[2] === a || col[2] === b || col[2] === c)) { p = k; break; }
    }
    cp[i] = p;
    // Orientation counts the other way round from the facelet's position in
    // the piece's colour string: a corner whose U/D colour sits one step
    // clockwise from its home slot is twisted by 2, not by 1.
    co[i] = (3 - CCOL[p].indexOf(a)) % 3;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EFACE[i][0]];
    const b = s[EFACE[i][1]];
    let p = -1;
    for (let k = 0; k < 12; k++) {
      const col = ECOL[k];
      if ((col[0] === a && col[1] === b) || (col[0] === b && col[1] === a)) { p = k; break; }
    }
    ep[i] = p;
    eo[i] = a === ECOL[p][0] ? 0 : 1;
  }
  return { cp, co, ep, eo };
}

// ------------------------------------------------------------ coordinate codecs
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function Cnk(n, k) {
  if (k < 0 || k > n) return 0;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return r;
}
function twistOf(co) {
  let t = 0;
  for (let i = 6; i >= 0; i--) t = t * 3 + co[i];
  return t;
}
function loadTwist(t, co) {
  let sum = 0;
  for (let i = 0; i < 7; i++) { co[i] = t % 3; sum += co[i]; t = (t / 3) | 0; }
  co[7] = (3 - (sum % 3)) % 3;
}
function flipOf(eo) {
  let f = 0;
  for (let i = 10; i >= 0; i--) f = f * 2 + eo[i];
  return f;
}
function loadFlip(f, eo) {
  let sum = 0;
  for (let i = 0; i < 11; i++) { eo[i] = f % 2; sum += eo[i]; f = (f / 2) | 0; }
  eo[11] = sum % 2;
}
// Slice index: colex rank of the sorted positions of the four slice edges.
function sliceOf(ep) {
  const pos = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
  return Cnk(pos[0], 1) + Cnk(pos[1], 2) + Cnk(pos[2], 3) + Cnk(pos[3], 4);
}
// The solved slice: the four slice edges sit at positions 8..11, whose colex
// rank is 494, not 0 — phase 1 is done only when the slice index equals this.
const SLICE_SOLVED = 494;
function loadSlice(s, ep) {
  const pos = [0, 0, 0, 0];
  let rem = s;
  for (let k = 4; k >= 1; k--) {
    let p = k - 1;
    while (Cnk(p + 1, k) <= rem) p++;
    pos[k - 1] = p;
    rem -= Cnk(p, k);
  }
  const rest = [0, 1, 2, 3, 4, 5, 6, 7];
  let ri = 0;
  for (let i = 0; i < 12; i++) ep[i] = -1;
  for (let k = 0; k < 4; k++) ep[pos[k]] = 8 + k;
  for (let i = 0; i < 12; i++) if (ep[i] === -1) ep[i] = rest[ri++];
}
function permOf(p, n) {
  let idx = 0;
  for (let i = 0; i < n; i++) {
    let cnt = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) cnt++;
    idx += cnt * FACT[n - 1 - i];
  }
  return idx;
}
function loadPerm(idx, n, p) {
  const rem = [];
  for (let i = 0; i < n; i++) rem.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const q = (idx / f) | 0;
    idx -= q * f;
    p[i] = rem.splice(q, 1)[0];
  }
}
const cpOf = (cp) => permOf(cp, 8);
const ep8Of = (ep) => permOf(ep.slice(0, 8), 8);
function slicePermOf(ep) {
  const p = [ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8];
  return permOf(p, 4);
}

// ------------------------------------------------------- move + pruning tables
// Phase-2 moves (10): U U2 U' D D2 D' R2 L2 F2 B2, as 18-move indices.
const P2 = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
const P2FACE = [0, 0, 0, 3, 3, 3, 1, 4, 2, 5];
const OPP = [3, 4, 5, 0, 1, 2];

let twistM;
let flipM;
let sliceM;
let cpM2;
let epM2;
let spM2;
let pST; // slice x twist
let pSF; // slice x flip
let pSCP; // slice-perm x corner-perm
let pSEP; // slice-perm x edge-perm

function buildTables() {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  const reset = () => {
    for (let i = 0; i < 8; i++) { cp[i] = i; co[i] = 0; }
    for (let i = 0; i < 12; i++) { ep[i] = i; eo[i] = 0; }
  };
  twistM = new Uint16Array(2187 * 18);
  flipM = new Uint16Array(2048 * 18);
  sliceM = new Uint16Array(495 * 18);
  for (let t = 0; t < 2187; t++) {
    for (let m = 0; m < 18; m++) {
      reset(); loadTwist(t, co); applyMove(cp, co, ep, eo, m);
      twistM[t * 18 + m] = twistOf(co);
    }
  }
  for (let f = 0; f < 2048; f++) {
    for (let m = 0; m < 18; m++) {
      reset(); loadFlip(f, eo); applyMove(cp, co, ep, eo, m);
      flipM[f * 18 + m] = flipOf(eo);
    }
  }
  for (let s = 0; s < 495; s++) {
    for (let m = 0; m < 18; m++) {
      reset(); loadSlice(s, ep); applyMove(cp, co, ep, eo, m);
      sliceM[s * 18 + m] = sliceOf(ep);
    }
  }
  cpM2 = new Uint16Array(40320 * 10);
  epM2 = new Uint16Array(40320 * 10);
  spM2 = new Uint8Array(24 * 10);
  for (let p = 0; p < 40320; p++) {
    for (let k = 0; k < 10; k++) {
      reset(); loadPerm(p, 8, cp); applyMove(cp, co, ep, eo, P2[k]);
      cpM2[p * 10 + k] = cpOf(cp);
    }
  }
  for (let p = 0; p < 40320; p++) {
    for (let k = 0; k < 10; k++) {
      reset(); loadPerm(p, 8, ep); applyMove(cp, co, ep, eo, P2[k]);
      epM2[p * 10 + k] = ep8Of(ep);
    }
  }
  for (let p = 0; p < 24; p++) {
    for (let k = 0; k < 10; k++) {
      reset();
      const perm = new Array(4);
      loadPerm(p, 4, perm);
      for (let i = 0; i < 4; i++) ep[8 + i] = 8 + perm[i];
      applyMove(cp, co, ep, eo, P2[k]);
      spM2[p * 10 + k] = slicePermOf(ep);
    }
  }
  pST = bfs(495, 2187, sliceM, twistM, 18, SLICE_SOLVED);
  pSF = bfs(495, 2048, sliceM, flipM, 18, SLICE_SOLVED);
  pSCP = bfs(24, 40320, spM2, cpM2, 10, 0);
  pSEP = bfs(24, 40320, spM2, epM2, 10, 0);
}

// Breadth-first distances over pairs (a, b); state index a * B + b, starting
// from (startA, 0) — the solved pair for that coordinate.
function bfs(A, B, tabA, tabB, nm, startA) {
  const size = A * B;
  const dist = new Uint8Array(size).fill(255);
  const q = new Int32Array(size);
  const start = startA * B;
  dist[start] = 0;
  q[0] = start;
  let head = 0;
  let tail = 1;
  while (head < tail) {
    const s = q[head++];
    const d = dist[s];
    const a = (s / B) | 0;
    const b = s % B;
    const ao = a * nm;
    const bo = b * nm;
    for (let m = 0; m < nm; m++) {
      const ns = tabA[ao + m] * B + tabB[bo + m];
      if (dist[ns] === 255) { dist[ns] = d + 1; q[tail++] = ns; }
    }
  }
  return dist;
}

// ---------------------------------------------------------------------- search
const BUDGET = Symbol('budget');
let p1Nodes = 0;
let p2Nodes = 0;
let p1Cap = 0;
let p2Cap = 0;
let bestTotal = 99;
let bestMoves = null; // array of 18-move indices

// Phase-1 state (module-level, mutated by the DFS).
let cTw;
let cFl;
let cSl;
const p1Path = new Int8Array(14);
const p2Path = new Int8Array(14);

function h1() {
  const a = pST[cSl * 2187 + cTw];
  const b = pSF[cSl * 2048 + cFl];
  return a > b ? a : b;
}
function h2(cp, ep, sp) {
  const a = pSCP[sp * 40320 + cp];
  const b = pSEP[sp * 40320 + ep];
  return a > b ? a : b;
}

// Phase-2 IDA*: try depths from the heuristic up to `limit`; on success the
// moves land in p2Path and the depth is returned, else -1.
let sCp;
let sEp;
let sSp;
function dfs2(depth, limit, lastFace) {
  if (h2(sCp, sEp, sSp) > limit - depth) return false;
  if (depth === limit) return sCp === 0 && sEp === 0 && sSp === 0;
  for (let k = 0; k < 10; k++) {
    const f = P2FACE[k];
    if (f === lastFace) continue;
    if (lastFace >= 0 && OPP[f] === lastFace && f < lastFace) continue;
    const oc = sCp;
    const oe = sEp;
    const os = sSp;
    sCp = cpM2[oc * 10 + k];
    sEp = epM2[oe * 10 + k];
    sSp = spM2[os * 10 + k];
    p2Path[depth] = k;
    if (++p2Nodes > p2Cap) throw BUDGET;
    if (dfs2(depth + 1, limit, f)) return true;
    sCp = oc;
    sEp = oe;
    sSp = os;
  }
  return false;
}
function solvePhase2(cp, ep, sp, limit) {
  const start = h2(cp, ep, sp);
  for (let L = start; L <= limit; L++) {
    sCp = cp; sEp = ep; sSp = sp;
    if (dfs2(0, L, -1)) return L;
  }
  return -1;
}

// The cube being solved (cubie form), for turning a phase-1 path into the
// phase-2 start coordinates.
let baseCube = null;
function onPhase1Leaf(d1) {
  const cp = baseCube.cp.slice();
  const co = baseCube.co.slice();
  const ep = baseCube.ep.slice();
  const eo = baseCube.eo.slice();
  for (let i = 0; i < d1; i++) applyMove(cp, co, ep, eo, p1Path[i]);
  const cpI = cpOf(cp);
  const epI = ep8Of(ep);
  const spI = slicePermOf(ep);
  const need = h2(cpI, epI, spI);
  if (d1 + need >= bestTotal) return;
  const limit = Math.min(12, bestTotal - 1 - d1);
  if (limit < need) return;
  const L2 = solvePhase2(cpI, epI, spI, limit);
  if (L2 < 0) return;
  const total = d1 + L2;
  if (total < bestTotal) {
    bestTotal = total;
    const moves = [];
    for (let i = 0; i < d1; i++) moves.push(p1Path[i]);
    for (let i = 0; i < L2; i++) moves.push(P2[p2Path[i]]);
    bestMoves = moves;
  }
}

function dfs1(depth, maxDepth, lastFace) {
  if (h1() > maxDepth - depth) return;
  if (cTw === 0 && cFl === 0 && cSl === SLICE_SOLVED) { onPhase1Leaf(depth); return; }
  if (depth === maxDepth) return;
  for (let face = 0; face < 6; face++) {
    if (face === lastFace) continue;
    if (lastFace >= 0 && OPP[face] === lastFace && face < lastFace) continue;
    for (let pow = 0; pow < 3; pow++) {
      const m = face * 3 + pow;
      const ot = cTw;
      const of = cFl;
      const os = cSl;
      cTw = twistM[ot * 18 + m];
      cFl = flipM[of * 18 + m];
      cSl = sliceM[os * 18 + m];
      p1Path[depth] = m;
      if (++p1Nodes > p1Cap) throw BUDGET;
      dfs1(depth + 1, maxDepth, face);
      cTw = ot; cFl = of; cSl = os;
    }
  }
}

function enumerate(maxDepth, p1Budget, p2Budget) {
  // A budget abort unwinds the DFS past its restores, so the phase-1
  // coordinates may be left mid-search: always restart them from the cube.
  cTw = twistOf(baseCube.co);
  cFl = flipOf(baseCube.eo);
  cSl = sliceOf(baseCube.ep);
  p1Cap = p1Nodes + p1Budget;
  p2Cap = p2Nodes + p2Budget;
  try {
    dfs1(0, maxDepth, -1);
  } catch (e) {
    if (e !== BUDGET) throw e;
  }
}

function solveCube(cube) {
  baseCube = cube;
  bestTotal = 99;
  bestMoves = null;
  p1Nodes = 0;
  p2Nodes = 0;
  cTw = twistOf(cube.co);
  cFl = flipOf(cube.eo);
  cSl = sliceOf(cube.ep);
  if (cTw === 0 && cFl === 0 && cSl === SLICE_SOLVED) {
    // Already in G1 (never for a real scramble): finish with phase 2 alone.
    const L2 = solvePhase2(cpOf(cube.cp), ep8Of(cube.ep), slicePermOf(cube.ep), 12);
    if (L2 >= 0) {
      const moves = [];
      for (let i = 0; i < L2; i++) moves.push(P2[p2Path[i]]);
      return moves;
    }
  }
  // Main pass: every phase-1 route up to depth 13, best phase-2 finish each.
  // Node caps (not wall time) keep the run deterministic and inside 60 s.
  enumerate(13, 40000000, 3000000);
  // If still long, allow one deeper phase-1 step: a 14-move route into G1 can
  // finish in 5 and beat a 13+7 split.
  if (bestTotal > 19 && bestMoves !== null) enumerate(14, 20000000, 2000000);
  // Last resort, only if nothing was found at all.
  if (bestMoves === null) enumerate(13, 3000000, 3000000);
  return bestMoves;
}

// ------------------------------------------------------------------------ main
const NAMES = [
  'U', 'U2', "U'", 'R', 'R2', "R'", 'F', 'F2', "F'",
  'D', 'D2', "D'", 'L', 'L2', "L'", 'B', 'B2', "B'",
];
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

buildTables();
for (const id of readdirSync(I).sort()) {
  const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  const cube = parseFacelets(facelets);
  const moves = solveCube(cube);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), (moves ?? []).map((m) => NAMES[m]).join(' ') + '\n');
}
