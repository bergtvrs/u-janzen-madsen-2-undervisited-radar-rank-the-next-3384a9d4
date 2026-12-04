// Undervisited Radar — rank the next Roblox breakout.
//
// Reads one snapshot from $MAKEFUN_INPUT_DIR (default /input), writes
// {"ranked": [...]} to $MAKEFUN_OUTPUT_DIR/<id>.out (default /output).
// Node 22 stdlib only. Fully deterministic: seeded Monte Carlo, no clock,
// no unseeded randomness, no network.
//
// Method: per game a spike-resistant (robust) log-linear fit of the last
// 14 daily visits gives a trend level and slope; 13 features feed an
// ensemble of a fitted logistic model and a ridge projection of log
// 30-day visits; the final probability blends both. The output length
// k (0..10) is chosen by Monte Carlo simulation of the exact scoring
// rule, so quiet weeks can yield an empty list.
import * as fs from "node:fs";
import * as path from "node:path";

// ---- Fitted model constants ----
const W_LOG: number[] = [
  0.06639295526359221, 1.5730827764075488, -0.647708291903854,
  0.4155367692143976, 0.38253507238211887, -0.25542259309223686,
  1.7780647916893098, 1.0233418264818601, -0.33204316192526395,
  -0.16392916118382397, 1.9128826642926, -1.2368914576767753,
  0.6656747137385398,
];
const B_LOG = -5.891774386276531;
const MU: number[] = [
  3.9533033964087503, 0.05633471498248435, 0.020249334108706895,
  0.0523256063504468, 13.86262365591398, 3.5727746340272803,
  -3.2638683483578492, -0.0029768714147600547, 2.0683870967741935,
  0.02828129519777523, 0.8714023401208048, 1.6627956989247312,
  0.15741935483870967,
];
const SD: number[] = [
  1.916588468049317, 0.13067415298328003, 0.048964946536823935,
  0.029315633385092413, 7.057231539457356, 1.5817431165028097,
  1.1112892486704968, 0.020249791985524665, 4.027759935096761,
  0.4881300285946898, 2.110462097814112, 2.7054410997685605,
  0.3641956922991577,
];
// Ridge weights for the 13 features plus intercept (last element).
const W_RIDGE: number[] = [
  1.3769378045150584, 0.7607548308332416, -0.5596887120886203,
  0.0681676766737174, 0.0729893139862554, -0.13677413357786547,
  0.4557970277140533, 0.14415488012400934, 0.07306546644174403,
  -0.09741627357057356, 1.4833650849785622, -0.47005065304836796,
  0.30532046277852093, 8.00946972607485,
];
const SIGMA = 0.6986997059705291;

const LN_2_5 = Math.log(2.5);

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

// Ordinary least squares of y on x; returns [slope, intercept].
function ols(xs: number[], ys: number[]): [number, number] {
  const n = xs.length;
  let sx = 0;
  let sy = 0;
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    sx += xs[i];
    sy += ys[i];
    sxx += xs[i] * xs[i];
    sxy += xs[i] * ys[i];
  }
  const den = n * sxx - sx * sx;
  const slope = den === 0 ? 0 : (n * sxy - sx * sy) / den;
  const intercept = (sy - slope * sx) / n;
  return [slope, intercept];
}

function median(vals: number[]): number {
  const s = vals.slice().sort((a, b) => a - b);
  const m = s.length;
  if (m === 0) return 0;
  const mid = Math.floor(m / 2);
  return m % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

// erf, Abramowitz-Stegun 7.1.26 (|error| <= 1.5e-7).
function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const poly =
    t *
    (0.254829592 +
      t *
        (-0.284496736 +
          t *
            (1.421413741 +
              t * (-1.453152027 + t * 1.061405429))));
  return sign * (1 - poly * Math.exp(-ax * ax));
}

function phi(z: number): number {
  return 0.5 * (1 + erf(z / Math.SQRT2));
}

// Spike-resistant log-linear fit of daily visits.
// Returns the final slope/intercept, the level L implied by the fit at
// the last day, the last day's residual, and how many spike days were cut.
function robustFit(d: number[]): {
  slope: number;
  intercept: number;
  ndrop: number;
  lastResid: number;
  L: number;
} {
  const n = d.length;
  const ys = d.map((v) => Math.log(v + 1));
  let keep: number[] = [];
  for (let i = 0; i < n; i++) keep.push(i);
  for (let iter = 0; iter < 3; iter++) {
    const [slope, intercept] = ols(keep, keep.map((i) => ys[i]));
    const nk = keep.filter(
      (i) => ys[i] - (intercept + slope * i) < LN_2_5,
    );
    if (nk.length < 5 || nk.length === keep.length) break;
    keep = nk;
  }
  const [slope, intercept] = ols(keep, keep.map((i) => ys[i]));
  const predLast = intercept + slope * (n - 1);
  return {
    slope,
    intercept,
    ndrop: n - keep.length,
    lastResid: ys[n - 1] - predLast,
    L: Math.exp(predLast) - 1,
  };
}

// Weekly platform drift D: median 7-day log-slope over ineligible games.
function drift(games: any[]): number {
  const slopes: number[] = [];
  for (const g of games) {
    if (g.visits < 25000) continue;
    const d: number[] = g.daily_visits;
    const tail = d.slice(d.length - 7);
    const ys = tail.map((v) => Math.log(v + 1));
    const xs = [0, 1, 2, 3, 4, 5, 6];
    const [s] = ols(xs, ys);
    slopes.push(s);
  }
  return slopes.length === 0 ? 0 : median(slopes);
}

// The 13 features, in the fixed order the fitted models expect.
function features(g: any, D: number): number[] {
  const d: number[] = g.daily_visits;
  const n = d.length;
  const f = robustFit(d);
  const need = (100000 - g.visits) / 30;
  let nzero = 0;
  for (const v of d) if (v === 0) nzero++;
  const launch =
    d[n - 1] > 0 && d[n - 2] > 0
      ? Math.log(d[n - 1] + 1) - Math.log(d[n - 2] + 1)
      : 0;
  const s1 = clamp(f.slope, -0.05, 0.4);
  return [
    Math.log(Math.max(1, f.L) + 1),
    s1,
    s1 * s1,
    Math.min(0.15, g.favorites / Math.max(1, g.visits)),
    clamp(g.avg_session_min, 5, 30),
    Math.log(g.days_since_release),
    Math.log(Math.max(1, f.L) / Math.max(1, need) + 0.01),
    D,
    nzero,
    launch,
    f.lastResid,
    f.ndrop,
    nzero >= 8 ? 1 : 0,
  ];
}

// Breakout probability: 0.7 * logistic + 0.3 * ridge projection.
function breakoutProb(x: number[], visits: number): number {
  let zLog = B_LOG;
  let pred = W_RIDGE[13];
  for (let j = 0; j < 13; j++) {
    const zn = (x[j] - MU[j]) / SD[j];
    zLog += zn * W_LOG[j];
    pred += zn * W_RIDGE[j];
  }
  const pLog = 1 / (1 + Math.exp(-zLog));
  const pProj = phi(
    (pred - Math.log(Math.max(1, 100000 - visits))) / SIGMA,
  );
  return clamp(0.7 * pLog + 0.3 * pProj, 0.001, 0.95);
}

// Choose the output length k (0..10) by Monte Carlo over the exact
// scoring rule. probsSnap holds the probabilities in snapshot order
// (the order the games arrive in); rankPos[i] is the rank (0-based,
// likeliest first) of the i-th game in snapshot order. The PRNG is
// consumed in snapshot order, matching the reference implementation,
// and the rank weights are then applied by ranked position.
function chooseK(probsSnap: number[], rankPos: number[]): number {
  const n = probsSnap.length;
  const kmax = Math.min(10, n);
  if (n === 0) return 0;
  const m = Math.max(kmax, n);
  const W: number[] = [0];
  for (let i = 1; i <= m; i++) W.push(1 / Math.log2(i + 1));
  const prefW: number[] = [0];
  for (let i = 1; i <= m; i++) prefW.push(prefW[i - 1] + W[i]);

  // mulberry32, seed 7.
  let a = 7;
  function rnd(): number {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  const S = 4000;
  const E: number[] = new Array(kmax + 1).fill(0);
  const succPref: number[] = new Array(n + 1);
  const okByRank: boolean[] = new Array(n);
  for (let s = 0; s < S; s++) {
    for (let r = 0; r < n; r++) okByRank[r] = false;
    for (let i = 0; i < n; i++) {
      if (rnd() < probsSnap[i]) okByRank[rankPos[i]] = true;
    }
    succPref[0] = 0;
    let T = 0;
    for (let r = 0; r < n; r++) {
      if (okByRank[r]) {
        T++;
        succPref[r + 1] = succPref[r] + W[r + 1];
      } else {
        succPref[r + 1] = succPref[r];
      }
    }
    for (let k = 0; k <= kmax; k++) {
      let sc: number;
      if (T === 0) sc = k === 0 ? 1 : 0;
      else sc = succPref[k] / prefW[Math.max(k, T)];
      E[k] += sc;
    }
  }
  let bestK = 0;
  let bestE = E[0];
  for (let k = 1; k <= kmax; k++) {
    if (E[k] > bestE) {
      bestE = E[k];
      bestK = k;
    }
  }
  return bestK;
}

function main(): void {
  const inDir = process.env.MAKEFUN_INPUT_DIR || "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";
  const files = fs
    .readdirSync(inDir)
    .filter((f) => f.endsWith(".in"))
    .sort();
  if (files.length === 0) throw new Error("no .in file in " + inDir);
  const inFile = files[0];
  const id = inFile.slice(0, -3);
  const snap = JSON.parse(
    fs.readFileSync(path.join(inDir, inFile), "utf8"),
  );
  const games: any[] = snap.games;
  const D = drift(games);
  // Eligible games in snapshot order (the PRNG consumption order).
  const elig = games
    .filter((g) => g.visits < 25000)
    .map((g) => ({ id: g.id, p: breakoutProb(features(g, D), g.visits) }));
  const ranked = elig.slice().sort((x, y) => y.p - x.p);
  const snapIndex = new Map<string, number>();
  elig.forEach((s, i) => snapIndex.set(s.id, i));
  const rankPos = new Array(elig.length);
  ranked.forEach((s, r) => {
    rankPos[snapIndex.get(s.id) as number] = r;
  });
  const k = chooseK(
    elig.map((s) => s.p),
    rankPos,
  );
  const rankedIds = ranked.slice(0, k).map((s) => s.id);
  fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(
    path.join(outDir, id + ".out"),
    JSON.stringify({ ranked: rankedIds }) + "\n",
    "utf8",
  );
}

main();
