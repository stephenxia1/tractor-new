// Ratings (2026-12-20, the user's design): a fixed yardstick. The heuristic
// mixture (MIXTURE_BOTS, ranked.ts: the lobby's Easy, Medium, Hard and
// Expert, and swift and scout) is what everyone is measured against. In
// three stages:
//   1. the mixture's bots, from their games against each other only, their
//      average set to MIXTURE_MEAN; their ratings and the defenders' edges
//      are then fixed;
//   2. every other bot (main2's checkpoints), from its games against the
//      mixture's bots (botPool.ts), each of them weighted equally; then
//      fixed;
//   3. people, from their ranked hands (the bots at a ranked table are
//      drawn from RANKED_BOTS: since 2026-12-20 Hard, Expert, swift and
//      scout), every bot held fixed.
// Nothing a later stage sees moves an earlier one. (2026-12-18 to 12-19
// there was one pool, nobody fixed, every game moving every rating.)
//
// The model: in a hand between teams T and U, T expects
//
//   (mean rating of T - mean rating of U) / SCALE + edge * role
//
// levels (+ when T wins the hand, - when U does; role +1 when T defends,
// -1 when it attacks). Each rating comes with a 95% interval: the
// mixture's bots' relative to their own average, everyone else's given the
// bots before them.
//
// The data. Ranked hands count only as complete duplicate pairs (the same
// deal with the cards swapped between the teams, ranked.ts; 2026-12-19),
// each of a pair's hands one observation of the same weight as any hand,
// just as a bot deal's two halves are; a hand at which a bot sat that is
// not rated (one retired from the ratings, 2026-12-20) does not count. Bot
// games count only with one of the mixture's bots in them: two other bots'
// games against each other (main2 against its own checkpoint) do not.
// Stages 1 and 3 are the posterior mode of the linear-Gaussian model;
// everything is recomputed whenever a hand is added.
//
// No tuned constants (2026-12-18): only the definitions below are fixed.
// Everything else is estimated from the data on every fit and reported:
//   - from the mixture's games against each other (estimateNoise): a
//     hand's noise and a duplicate pair's noise (the spread of results
//     within each pairing, after the role edge), the model error within
//     the mixture (one number each cannot fit every matchup: how far
//     pairings miss the fit beyond their sampling noise, Paule-Mandel), and
//     the defenders' edges (free parameters of the mixture's fit);
//   - the spread of ratings, which sets how far a newcomer may be from the
//     mixture's average before their hands say so (empirical Bayes).
import type { BotRating, CombinedRating, PlayerRating, RatingsSummary } from '@tractor/protocol';
import { BOT_POOL, type BotPairing } from './botPool';
import { humanKey } from './players';
import { MIXTURE_BOTS } from './ranked';
import type { HandRecord } from './results';

// Definitions, not estimates: the scale (a team whose average rating is
// SCALE higher expects to win one level a hand more), the mixture's average
// (an offset is needed to print numbers at all; every newcomer starts
// there), and the interval's level.
export const SCALE = 1000;
export const MIXTURE_MEAN = 1500;
const Z = 1.96;

const botKey = (t: string): string => `bot:${t}`;
// The "Total humans" entry's column (no person's key looks like this).
const ALL_HUMANS = 'all:humans';

// The defenders' edge differs with how the landlord was chosen: by the
// first declaration (the declarer tends to hold strong trumps) or before
// the deal (ranked, since 2026-12-18). Each has its own column.
const EDGES = 2;
const edgeCol = (preset: boolean): number => (preset ? 1 : 0);

type Info = { hands: number; name: string | null; lastPlayed: number; bot: boolean };

// Solves a small dense symmetric positive-definite system (Cholesky);
// returns the solution and, if asked, the inverse.
function cholesky(a: number[][]): { solve: (rhs: number[]) => number[] } {
  const n = a.length;
  const l: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = a[i]![j]!;
      for (let k = 0; k < j; k++) s -= l[i]![k]! * l[j]![k]!;
      if (i === j) l[i]![i] = Math.sqrt(Math.max(s, 1e-300));
      else l[i]![j] = s / l[j]![j]!;
    }
  }
  return {
    solve(rhs) {
      const z = new Array(n).fill(0);
      for (let i = 0; i < n; i++) {
        let s = rhs[i]!;
        for (let k = 0; k < i; k++) s -= l[i]![k]! * z[k];
        z[i] = s / l[i]![i]!;
      }
      const x = new Array(n).fill(0);
      for (let i = n - 1; i >= 0; i--) {
        let s = z[i];
        for (let k = i + 1; k < n; k++) s -= l[k]![i]! * x[k];
        x[i] = s / l[i]![i]!;
      }
      return x;
    },
  };
}

// The data part of the normal equations of a weighted least-squares fit.
// Columns 0 and 1 are the defenders' edge (landlord by first declaration,
// and pre-set); players are added as they appear.
class Normal {
  readonly index = new Map<string, number>();
  readonly a: number[][] = [
    [0, 0],
    [0, 0],
  ];
  readonly b: number[] = [0, 0];
  col(key: string): number {
    let i = this.index.get(key);
    if (i === undefined) {
      i = this.a.length;
      this.index.set(key, i);
      for (const row of this.a) row.push(0);
      this.a.push(new Array(this.a.length + 1).fill(0));
      this.b.push(0);
    }
    return i;
  }
  // w * x x' and w * x y, x given sparsely.
  add(x: ReadonlyArray<readonly [number, number]>, y: number, w: number): void {
    for (const [i, xi] of x) {
      this.b[i]! += w * xi * y;
      for (const [j, xj] of x) this.a[i]![j]! += w * xi * xj;
    }
  }
  // Pre-summed rows over the listed columns.
  addSums(cols: number[], sxx: number[][], sxy: number[], w: number): void {
    cols.forEach((i, p) => {
      this.b[i]! += w * sxy[p]!;
      cols.forEach((j, q) => {
        this.a[i]![j]! += w * sxx[p]![q]!;
      });
    });
  }
  // Posterior mode and covariance with the columns in `fixed` held at the
  // given values and independent Gaussian priors (precision 0 = none) on
  // the rest; a fixed column's covariance is zero.
  solve(
    fixed: ReadonlyMap<number, number>,
    priorMean: number[],
    priorPrec: number[],
  ): { mode: number[]; cov: number[][] } {
    const n = this.a.length;
    const free = [...Array(n).keys()].filter((i) => !fixed.has(i));
    const a = free.map((i, p) => free.map((j, q) => this.a[i]![j]! + (p === q ? priorPrec[i]! : 0)));
    const b = free.map((i) => {
      let s = this.b[i]! + priorPrec[i]! * priorMean[i]!;
      for (const [j, v] of fixed) s -= this.a[i]![j]! * v;
      return s;
    });
    const c = cholesky(a);
    const mode = new Array(n).fill(0);
    for (const [j, v] of fixed) mode[j] = v;
    c.solve(b).forEach((v, p) => (mode[free[p]!] = v));
    const cov: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
    free.forEach((i, p) => {
      const e = new Array(free.length).fill(0);
      e[p] = 1;
      c.solve(e).forEach((v, q) => (cov[free[q]!]![i] = v));
    });
    return { mode, cov };
  }
}

// A bot pairing's hand-level sums as rows of the fit. A pairing's hands
// share one random offset (the model error), so their covariance is
// handVar*I + modelVar*11', whose inverse is (I - c*11')/handVar with
// c = modelVar / (handVar + n*modelVar): the pairing's average is worth no
// more than the model error allows, while the role comparison within it
// (the defenders' edge) is not penalised. (A deal's two halves are treated
// as separate hands, which only understates how precise a pairing's
// average is.)
function addPairing(eq: Normal, p: BotPairing, noise: NoiseModel): void {
  const ia = eq.col(botKey(p.a));
  const ib = eq.col(botKey(p.b));
  const n = p.hands;
  const u = [1 / SCALE, -1 / SCALE];
  const sxx = [
    [n * u[0]! * u[0]!, n * u[0]! * u[1]!, p.sumR * u[0]!],
    [n * u[1]! * u[0]!, n * u[1]! * u[1]!, p.sumR * u[1]!],
    [p.sumR * u[0]!, p.sumR * u[1]!, p.sumRR],
  ];
  const sxy = [p.sumY * u[0]!, p.sumY * u[1]!, p.sumYR];
  const s1 = [n * u[0]!, n * u[1]!, p.sumR]; // X'1
  const c = noise.modelVar / (noise.handVar + n * noise.modelVar);
  const axx = sxx.map((row, i) => row.map((v, j) => v - c * s1[i]! * s1[j]!));
  const axy = sxy.map((v, i) => v - c * s1[i]! * p.sumY);
  eq.addSums([ia, ib, edgeCol(p.landlordMode === 'preset')], axx, axy, 1 / noise.handVar);
}

// --- the noise model, estimated -------------------------------------------

export type NoiseModel = {
  // Variance of a hand's levels, and of a duplicate pair's average, around
  // what the ratings expect.
  readonly handVar: number;
  readonly pairVar: number;
  // Variance of a pairing's average around the one-number-per-player fit,
  // beyond its sampling noise.
  readonly modelVar: number;
};

// Within-pairing spread (after the role edge, one per landlord mode) of
// hand-level and deal-level results, and the between-pairing model error.
export function estimateNoise(pool: ReadonlyArray<BotPairing>, ranked: ReadonlyArray<HandRow>): NoiseModel {
  // Centred sums per landlord mode: [yy, yr, rr] for hands and for deals.
  const zero = (): number[] => [0, 0, 0];
  const byMode = new Map<number, { h: number[]; d: number[] }>();
  let hands = 0;
  let deals = 0;
  for (const p of pool) {
    const m = edgeCol(p.landlordMode === 'preset');
    const g = byMode.get(m) ?? { h: zero(), d: zero() };
    g.h[0]! += p.sumYY - (p.sumY * p.sumY) / p.hands;
    g.h[1]! += p.sumYR - (p.sumY * p.sumR) / p.hands;
    g.h[2]! += p.sumRR - (p.sumR * p.sumR) / p.hands;
    g.d[0]! += p.dSumYY - (p.dSumY * p.dSumY) / p.deals;
    g.d[1]! += p.dSumYR - (p.dSumY * p.dSumR) / p.deals;
    g.d[2]! += p.dSumRR - (p.dSumR * p.dSumR) / p.deals;
    byMode.set(m, g);
    hands += p.hands;
    deals += p.deals;
  }
  const dfHand = hands - pool.length - byMode.size;
  const dfDeal = deals - pool.length - byMode.size;
  if (dfHand < 2 || dfDeal < 2) {
    // No bot games to measure from: the ranked hands' own spread, with no
    // credit for pairing and no model error.
    const ys = ranked.map((r) => r.y);
    const m = ys.reduce((a, b) => a + b, 0) / Math.max(ys.length, 1);
    const v = ys.length > 1 ? ys.reduce((a, y) => a + (y - m) ** 2, 0) / (ys.length - 1) : 1;
    return { handVar: v, pairVar: v / 2, modelVar: 0 };
  }
  // Each mode's role edge within pairings, and what is left after it.
  const edgeIn = new Map<number, number>();
  let ssHand = 0;
  let ssDeal = 0;
  for (const [m, g] of byMode) {
    const e = g.h[2]! > 0 ? g.h[1]! / g.h[2]! : 0;
    edgeIn.set(m, e);
    ssHand += g.h[0]! - e * g.h[1]!;
    const ed = g.d[2]! > 0 ? g.d[1]! / g.d[2]! : 0;
    ssDeal += g.d[0]! - ed * g.d[1]!;
  }
  const handVar = ssHand / dfHand;
  const pairVar = ssDeal / dfDeal;

  // Model error, Paule-Mandel: the between-pairing variance t2 at which the
  // pairings' weighted squared misfit equals its degrees of freedom.
  const bots = [...new Set(pool.flatMap((p) => [p.a, p.b]))];
  const col = new Map(bots.slice(1).map((b, i) => [b, i])); // the first bot is the reference
  const q = bots.length - 1;
  const df = pool.length - q;
  if (df < 1 || q < 1) return { handVar, pairVar, modelVar: 0 };
  const means = pool.map((p) => (p.sumY - edgeIn.get(edgeCol(p.landlordMode === 'preset'))! * p.sumR) / p.hands);
  const vars = pool.map((p) => pairVar / p.deals);
  const misfit = (t2: number): number => {
    const a = Array.from({ length: q }, () => new Array(q).fill(0));
    const b = new Array(q).fill(0);
    const xs = pool.map((p) => {
      const x: Array<[number, number]> = [];
      const ia = col.get(p.a);
      const ib = col.get(p.b);
      if (ia !== undefined) x.push([ia, 1 / SCALE]);
      if (ib !== undefined) x.push([ib, -1 / SCALE]);
      return x;
    });
    pool.forEach((_, k) => {
      const w = 1 / (vars[k]! + t2);
      for (const [i, xi] of xs[k]!) {
        b[i] += w * xi * means[k]!;
        for (const [j, xj] of xs[k]!) a[i]![j] += w * xi * xj;
      }
    });
    const theta = cholesky(a).solve(b);
    return pool.reduce((s, _, k) => {
      const fit = xs[k]!.reduce((f, [i, xi]) => f + xi * theta[i]!, 0);
      return s + (means[k]! - fit) ** 2 / (vars[k]! + t2);
    }, 0);
  };
  if (misfit(0) <= df) return { handVar, pairVar, modelVar: 0 };
  let lo = 0;
  let hi = 1;
  while (misfit(hi) > df) hi *= 2;
  for (let it = 0; it < 60; it++) {
    const mid = (lo + hi) / 2;
    if (misfit(mid) > df) lo = mid;
    else hi = mid;
  }
  return { handVar, pairVar, modelVar: (lo + hi) / 2 };
}

// --- ranked hands -------------------------------------------------------------

// A ranked hand as a row from the human team's side, or null if unusable.
export type HandRow = { coefs: Map<string, number>; role: number; y: number; keys: string[]; preset: boolean };

function handRow(r: HandRecord): HandRow | null {
  if (r.seatingChanged) return null;
  const teams = new Map<string, string[]>();
  r.seats.forEach((s, seat) => {
    const team = r.seatToTeam[seat];
    if (team === undefined) return;
    const list = teams.get(team) ?? [];
    list.push(s.kind === 'human' ? humanKey(s) : botKey(s.botType));
    teams.set(team, list);
  });
  const humanTeams = [...teams.entries()].filter(([, ks]) => ks.some((k) => !k.startsWith('bot:')));
  if (humanTeams.length !== 1 || teams.size !== 2) return null;
  const [tId, tKeys] = humanTeams[0]!;
  const uKeys = [...teams.entries()].find(([id]) => id !== tId)![1];
  const coefs = new Map<string, number>();
  for (const k of tKeys) coefs.set(k, (coefs.get(k) ?? 0) + 1 / (SCALE * tKeys.length));
  for (const k of uKeys) coefs.set(k, (coefs.get(k) ?? 0) - 1 / (SCALE * uKeys.length));
  const tDefends = r.defenders === tId;
  const tWon = (r.winner === 'defenders') === tDefends;
  return {
    coefs,
    role: tDefends ? 1 : -1,
    y: tWon ? r.levelDelta : -r.levelDelta,
    keys: [...tKeys, ...uKeys],
    preset: r.landlordPreset === true,
  };
}

// --- the fit --------------------------------------------------------------------

export function computeRatings(
  records: ReadonlyArray<HandRecord>,
  pool: ReadonlyArray<BotPairing> = BOT_POOL,
  mixture: ReadonlyArray<string> = MIXTURE_BOTS,
): RatingsSummary {
  const info = new Map<string, Info>();
  const touch = (key: string, hands: number, ts: number): void => {
    const i = info.get(key) ?? { hands: 0, name: null, lastPlayed: 0, bot: key.startsWith('bot:') };
    i.hands += hands;
    i.lastPlayed = Math.max(i.lastPlayed, ts);
    info.set(key, i);
  };

  // Stage 1: the mixture's bots, from their games against each other.
  // Only their differences are measured, so one is held at 0 while solving
  // and all are then shifted to average MIXTURE_MEAN; each interval is that
  // of a rating minus the mixture's average. An edge with no games of its
  // kind among them is unidentified and only kept solvable (its value is
  // then 0). One of the mixture's bots with no games against the others is
  // not rated.
  const inMixture = new Set(mixture);
  const among = pool.filter((p) => inMixture.has(p.a) && inMixture.has(p.b));
  const noise = estimateNoise(among, []);
  const eq1 = new Normal();
  for (const p of among) {
    addPairing(eq1, p, noise);
    touch(botKey(p.a), p.hands, 0);
    touch(botKey(p.b), p.hands, 0);
  }
  const fixedBots = [...new Set(among.flatMap((p) => [p.a, p.b]))];
  const fCols = fixedBots.map((b) => eq1.col(botKey(b)));
  const k1 = fCols.length;
  const edgeKnown1 = Array.from({ length: EDGES }, (_, e) => eq1.a[e]![e]! > 0);
  const fit1 = eq1.solve(
    new Map(k1 > 0 ? [[fCols[0]!, 0]] : []),
    new Array(eq1.a.length).fill(0),
    eq1.a.map((_, i) => (i < EDGES && !edgeKnown1[i] ? 1 : 0)),
  );
  const avg = fCols.reduce((s, i) => s + fit1.mode[i]!, 0) / Math.max(k1, 1);
  const covSum = fCols.reduce((s, i) => s + fCols.reduce((t, j) => t + fit1.cov[i]![j]!, 0), 0);
  // Every rated bot, held fixed while people are rated: rating and variance.
  const botRating = new Map<string, { rating: number; v: number; fixed: boolean }>();
  for (const b of fixedBots) {
    const i = eq1.index.get(botKey(b))!;
    const rowSum = fCols.reduce((s, j) => s + fit1.cov[i]![j]!, 0);
    const v = fit1.cov[i]![i]! - (2 * rowSum) / k1 + covSum / (k1 * k1);
    botRating.set(botKey(b), { rating: fit1.mode[i]! - avg + MIXTURE_MEAN, v: Math.max(v, 0), fixed: true });
  }

  // Stage 2: every other bot, from its games against the mixture's bots:
  // their average plus SCALE times its average margin a hand against them,
  // each weighted equally, each margin net of the defenders' edge. Margins
  // against one bot in both landlord modes are pooled by deals. The
  // interval is the margins' sampling noise (a deal's average varies by
  // pairVar); a bot that does relatively better against some of the
  // mixture than the rest is not less certain against the mixture. Only
  // games against the mixture count, and a bot without games against every
  // one of its bots is not rated.
  const isFixed = new Set(fixedBots);
  const vs = new Map<string, Map<string, { sum: number; deals: number; hands: number }>>();
  const outside = (b: string): boolean => !inMixture.has(b);
  for (const p of pool) {
    if (!((isFixed.has(p.a) && outside(p.b)) || (isFixed.has(p.b) && outside(p.a)))) continue;
    const [m, f, sign] = isFixed.has(p.a) ? [p.b, p.a, -1] : [p.a, p.b, 1];
    const margin = (sign * (p.sumY - fit1.mode[edgeCol(p.landlordMode === 'preset')]! * p.sumR)) / p.hands;
    const g = vs.get(m) ?? new Map<string, { sum: number; deals: number; hands: number }>();
    const c = g.get(f) ?? { sum: 0, deals: 0, hands: 0 };
    c.sum += margin * p.deals;
    c.deals += p.deals;
    c.hands += p.hands;
    g.set(f, c);
    vs.set(m, g);
  }
  let otherDeals = 0;
  for (const [m, g] of vs) {
    if (g.size < k1) continue;
    let r = 0;
    let v = 0;
    for (const [f, c] of g) {
      r += botRating.get(botKey(f))!.rating + (SCALE * c.sum) / c.deals;
      v += (SCALE * SCALE * noise.pairVar) / c.deals;
      touch(botKey(m), c.hands, 0);
      otherDeals += c.deals;
    }
    botRating.set(botKey(m), { rating: r / k1, v: v / (k1 * k1), fixed: false });
  }

  // Ranked hands, each its own observation, but only complete duplicate
  // pairs (2026-12-19): a hand counts once the same deal has been played
  // with the cards swapped, so the luck of the deal largely cancels. A hand
  // whose duplicate is still to come, or never will be (lost from the
  // queue; a table of two people is never duplicated), does not count, nor
  // one at which a bot sat that is not rated (2026-12-20: the bots retired
  // from the ratings; a duplicate has the same bots, so pairs go together).
  let skipped = 0;
  let unratedBot = 0;
  const usable: Array<{ rec: HandRecord; row: HandRow }> = [];
  for (const rec of records) {
    if (rec.ranked !== true) continue;
    const row = handRow(rec);
    if (row === null) {
      skipped++;
      continue;
    }
    if (rec.seats.some((s) => s.kind === 'bot' && !botRating.has(botKey(s.botType)))) {
      unratedBot++;
      continue;
    }
    usable.push({ rec, row });
  }
  const halves = new Map<string, Set<number>>();
  for (const { rec } of usable) {
    if (rec.pair !== undefined) halves.set(rec.pair.id, (halves.get(rec.pair.id) ?? new Set()).add(rec.pair.half));
  }
  const paired = (rec: HandRecord): boolean => {
    const h = rec.pair === undefined ? undefined : halves.get(rec.pair.id);
    return h !== undefined && h.has(0) && h.has(1);
  };
  const ranked = usable.filter((h) => paired(h.rec));
  const unpaired = usable.length - ranked.length;

  // Stage 3: people, from their ranked hands, with every bot and the edges
  // the mixture's games measured held fixed (an edge they did not measure, the
  // people's hands do).
  const eq = new Normal();
  for (const { rec, row } of ranked) {
    const x: Array<[number, number]> = [[edgeCol(row.preset), row.role]];
    for (const [k, c] of row.coefs) x.push([eq.col(k), c]);
    eq.add(x, row.y, 1 / noise.handVar);
    for (const k of new Set(row.keys)) touch(k, 1, rec.ts);
  }
  // Latest spelling of each human's nickname, from any ranked hand.
  for (const rec of records) {
    if (rec.ranked !== true) continue;
    for (const s of rec.seats) {
      if (s.kind !== 'human' || s.name === undefined || s.name.trim() === '') continue;
      const i = info.get(humanKey(s));
      if (i !== undefined) i.name = s.name.trim();
    }
  }
  const fixed = new Map<number, number>();
  for (let e = 0; e < EDGES; e++) if (edgeKnown1[e]) fixed.set(e, fit1.mode[e]!);
  for (const [key, b] of botRating) {
    const i = eq.index.get(key);
    if (i !== undefined) fixed.set(i, b.rating);
  }
  const free = [...eq.index.values()].filter((i) => !fixed.has(i));
  const edgeKnown = Array.from({ length: EDGES }, (_, e) => edgeKnown1[e]! || eq.a[e]![e]! > 0);

  // The prior: every newcomer alike, at the mixture's average, with the
  // spread of everyone's ratings (empirical Bayes: s^2 = the average over
  // the rated, bots included, of their squared distance from MIXTURE_MEAN
  // plus their own uncertainty, iterated to a fixed point).
  const n = eq.a.length;
  const priorMean = Array.from({ length: n }, (_, i) => (i < EDGES ? 0 : MIXTURE_MEAN));
  const precision = (s2: number): number[] =>
    Array.from({ length: n }, (_, i) => (i < EDGES ? (edgeKnown[i] ? 0 : 1) : 1 / s2));
  const botSpread = [...botRating.values()].reduce((s, b) => s + (b.rating - MIXTURE_MEAN) ** 2 + b.v, 0);
  const k = botRating.size + free.length;
  let s2 = k > 0 ? Math.max(botSpread / k, 1e-6) : SCALE * SCALE; // a starting point only
  let fit = eq.solve(fixed, priorMean, precision(s2));
  for (let it = 0; it < 100 && free.length > 0; it++) {
    const next = (botSpread + free.reduce((acc, i) => acc + (fit.mode[i]! - MIXTURE_MEAN) ** 2 + fit.cov[i]![i]!, 0)) / k;
    const done = Math.abs(next - s2) <= 1e-6 * s2;
    s2 = Math.max(next, 1e-6);
    fit = eq.solve(fixed, priorMean, precision(s2));
    if (done) break;
  }

  const bots: BotRating[] = [];
  for (const [key, b] of botRating) {
    const half = Z * Math.sqrt(b.v);
    bots.push({
      botType: key.slice(4),
      rating: Math.round(b.rating),
      low: Math.round(b.rating - half),
      high: Math.round(b.rating + half),
      ...(b.fixed ? { fixed: true } : {}),
    });
  }
  const players: PlayerRating[] = [];
  for (const [key, i] of eq.index) {
    const meta = info.get(key);
    if (botRating.has(key) || meta === undefined || meta.hands === 0) continue;
    const rating = fit.mode[i]!;
    players.push({
      player: key,
      name: meta.name,
      rating: Math.round(rating),
      halfWidth: Math.round(Z * Math.sqrt(Math.max(fit.cov[i]![i]!, 0))),
      hands: meta.hands,
      lastPlayed: meta.lastPlayed,
    });
  }
  bots.sort((x, y) => y.rating - x.rating);
  players.sort((x, y) => y.rating - x.rating || y.hands - x.hands);
  const edge = (e: number): number => fixed.get(e) ?? fit.mode[e]!;

  // "Total humans" (2026-12-21): a fictitious player whose history is every
  // rated hand's people taken as one person (a team of two people is then
  // this player alone). Stage 3 again with the people's columns merged, the
  // bots, the edges and the prior as above. Fitted on its own, so it moves
  // no one's rating.
  let humans: CombinedRating | undefined;
  if (ranked.length > 0) {
    const eqH = new Normal();
    for (const { row } of ranked) {
      const merged = new Map<string, number>();
      for (const [k, c] of row.coefs) {
        const key = k.startsWith('bot:') ? k : ALL_HUMANS;
        merged.set(key, (merged.get(key) ?? 0) + c);
      }
      const x: Array<[number, number]> = [[edgeCol(row.preset), row.role]];
      for (const [k, c] of merged) x.push([eqH.col(k), c]);
      eqH.add(x, row.y, 1 / noise.handVar);
    }
    const fixedH = new Map<number, number>();
    for (let e = 0; e < EDGES; e++) fixedH.set(e, edge(e));
    for (const [key, b] of botRating) {
      const i = eqH.index.get(key);
      if (i !== undefined) fixedH.set(i, b.rating);
    }
    const nH = eqH.a.length;
    const fitH = eqH.solve(
      fixedH,
      Array.from({ length: nH }, () => MIXTURE_MEAN),
      Array.from({ length: nH }, () => 1 / s2),
    );
    const i = eqH.index.get(ALL_HUMANS)!;
    humans = {
      rating: Math.round(fitH.mode[i]!),
      halfWidth: Math.round(Z * Math.sqrt(Math.max(fitH.cov[i]![i]!, 0))),
      hands: ranked.length,
      players: players.length,
    };
  }

  const r3 = (x: number): number => Math.round(x * 1000) / 1000;
  const mixtureDeals = among.reduce((s, p) => s + p.deals, 0);
  return {
    bots,
    players,
    ...(humans !== undefined ? { humans } : {}),
    ratedHands: ranked.length,
    skippedHands: skipped,
    unpairedHands: unpaired,
    unratedBotHands: unratedBot,
    start: MIXTURE_MEAN,
    poolDeals: mixtureDeals + otherDeals,
    mixtureDeals,
    defendEdge: r3(edge(edgeCol(false))),
    ...(edgeKnown[edgeCol(true)] ? { defendEdgePreset: r3(edge(edgeCol(true))) } : {}),
    fitted: {
      handSd: r3(Math.sqrt(noise.handVar)),
      pairSd: r3(Math.sqrt(noise.pairVar)),
      modelSd: r3(Math.sqrt(noise.modelVar)),
      ratingSd: Math.round(Math.sqrt(s2)),
    },
  };
}
