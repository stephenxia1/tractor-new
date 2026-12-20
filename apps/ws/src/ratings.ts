// Ratings (2026-12-18): one pool, nobody fixed. Every human and every bot
// type is a player with a rating, fitted jointly from every game they
// played -- like chess ratings, the numbers mean something only relative
// to each other.
//
// The model: in a hand between teams T and U, T expects
//
//   (mean rating of T - mean rating of U) / SCALE + edge * role
//
// levels (+ when T wins the hand, - when U does; role +1 when T defends,
// -1 when it attacks). Every player starts from the same prior,
// POOL_MEAN +/- s, which pins the otherwise arbitrary offset: the fit makes
// the pool's average rating exactly POOL_MEAN. Each rating comes with a 95%
// interval, relative to the pool's well-measured players.
//
// The data: every ranked hand (ranked.ts), plus the bot-against-bot games
// in botPool.ts, which are ordinary games in the pool, not fixed values:
// human results move the bots' ratings too. Only complete duplicate pairs
// of ranked hands count (the same deal with the cards swapped between the
// teams, ranked.ts; 2026-12-19), and each of a pair's two hands is one
// observation of the same weight as any hand, just as a bot deal's two
// halves are (before, a pair's average counted as one observation of
// lower variance, and unpaired hands counted too). The fit
// is the posterior mode of the linear-Gaussian model over the whole
// history (all ratings at once, every hand informing every player in it),
// recomputed whenever a hand is added.
//
// No tuned constants (2026-12-18): only the definitions below are fixed.
// Everything else is estimated from the data on every fit (estimateNoise,
// the prior's spread by empirical Bayes) and reported with the ratings:
//   - a hand's noise and a duplicate pair's noise: the spread of results
//     within each bot pairing, after the role edge;
//   - the model error (one number per player cannot fit every matchup):
//     how far pairings miss the fit beyond their sampling noise
//     (Paule-Mandel);
//   - the defenders' edge: a free parameter of the fit;
//   - the spread of players' ratings, which sets how far a newcomer may be
//     from the average before their hands say so: the pool's own spread.
import type { BotRating, PlayerRating, RatingsSummary } from '@tractor/protocol';
import { BOT_POOL, type BotPairing } from './botPool';
import { humanKey } from './players';
import type { HandRecord } from './results';

// Definitions, not estimates: the scale (a team whose average rating is
// SCALE higher expects to win one level a hand more), the pool's average
// (an offset is needed to print numbers at all), and the interval's level.
export const SCALE = 1000;
export const POOL_MEAN = 1500;
const Z = 1.96;

const botKey = (t: string): string => `bot:${t}`;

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
  // Posterior mode and covariance with independent Gaussian priors
  // (precision 0 = none) added on the diagonal.
  solve(priorMean: number[], priorPrec: number[]): { mode: number[]; cov: number[][] } {
    const a = this.a.map((row, i) => row.map((v, j) => (i === j ? v + priorPrec[i]! : v)));
    const b = this.b.map((v, i) => v + priorPrec[i]! * priorMean[i]!);
    const c = cholesky(a);
    const n = a.length;
    const cov: number[][] = [];
    for (let i = 0; i < n; i++) {
      const e = new Array(n).fill(0);
      e[i] = 1;
      cov.push(c.solve(e));
    }
    return { mode: c.solve(b), cov };
  }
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
): RatingsSummary {
  const info = new Map<string, Info>();
  const touch = (key: string, hands: number, ts: number): void => {
    const i = info.get(key) ?? { hands: 0, name: null, lastPlayed: 0, bot: key.startsWith('bot:') };
    i.hands += hands;
    i.lastPlayed = Math.max(i.lastPlayed, ts);
    info.set(key, i);
  };

  // Ranked hands, each its own observation, but only complete duplicate
  // pairs (2026-12-19): a hand counts once the same deal has been played
  // with the cards swapped, so the luck of the deal largely cancels. A hand
  // whose duplicate is still to come, or never will be (lost from the
  // queue; a table of two people is never duplicated), does not count.
  let rated = 0;
  let skipped = 0;
  const usable: Array<{ rec: HandRecord; row: HandRow }> = [];
  for (const rec of records) {
    if (rec.ranked !== true) continue;
    const row = handRow(rec);
    if (row === null) {
      skipped++;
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

  const noise = estimateNoise(pool, ranked.map((h) => h.row));
  const eq = new Normal();

  // The bot-against-bot games: per pairing, hand-level sums. A pairing's
  // hands share one random offset (the model error), so their covariance
  // is handVar*I + modelVar*11', whose inverse is (I - c*11')/handVar with
  // c = modelVar / (handVar + n*modelVar): the pairing's average is worth
  // no more than the model error allows, while the role comparison within
  // it (the defenders' edge) is not penalised. (A deal's two halves are
  // treated as separate hands, which only understates how precise a
  // pairing's average is.)
  let poolDeals = 0;
  for (const p of pool) {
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
    touch(botKey(p.a), n, 0);
    touch(botKey(p.b), n, 0);
    poolDeals += p.deals;
  }

  const addRow = (coefs: Map<string, number>, role: number, y: number, w: number, preset: boolean): void => {
    const x: Array<[number, number]> = [[edgeCol(preset), role]];
    for (const [k, c] of coefs) x.push([eq.col(k), c]);
    eq.add(x, y, w);
  };
  for (const { rec, row } of ranked) {
    addRow(row.coefs, row.role, row.y, 1 / noise.handVar, row.preset);
    for (const k of new Set(row.keys)) touch(k, 1, rec.ts);
    rated++;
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

  // The prior: every player alike, with the pool's own spread (empirical
  // Bayes: s^2 = the average over players of their squared distance from
  // the pool's average plus their own uncertainty, iterated to a fixed
  // point). The edges have none; an edge with no data at all (no hands of
  // that kind yet) is unidentified and unused, and only kept solvable.
  const cols = [...eq.index.values()];
  const k = cols.length;
  const n = eq.a.length;
  const priorMean = new Array(n).fill(POOL_MEAN);
  const unused = new Array(EDGES).fill(0).map((_, e) => eq.a[e]![e]! === 0);
  for (let e = 0; e < EDGES; e++) priorMean[e] = 0;
  const precision = (s2: number): number[] => {
    const p = new Array(n).fill(1 / s2);
    for (let e = 0; e < EDGES; e++) p[e] = unused[e] ? 1 : 0;
    return p;
  };
  let s2 = SCALE * SCALE; // a starting point only: the fixed point does not depend on it
  let fit = eq.solve(priorMean, precision(s2));
  for (let it = 0; it < 100 && k > 0; it++) {
    const next = cols.reduce((acc, i) => acc + (fit.mode[i]! - POOL_MEAN) ** 2 + fit.cov[i]![i]!, 0) / k;
    const done = Math.abs(next - s2) <= 1e-6 * s2;
    s2 = Math.max(next, 1e-6);
    fit = eq.solve(priorMean, precision(s2));
    if (done) break;
  }
  const { mode, cov } = fit;

  // Intervals relative to the pool: only differences between ratings are
  // measured (the pool's average is a convention, exactly POOL_MEAN at the
  // mode), so each interval is that of R_i minus a reference level: the
  // pool's inverse-variance-weighted average, re-weighted until the weights
  // settle, so the well-measured players set the frame (with a plain
  // average every newcomer's uncertainty widened everyone's interval: seen
  // live 2026-12-18).
  const relTo = (v: Map<number, number>): ((i: number) => number) => {
    const cv = new Map<number, number>();
    let vcv = 0;
    for (const i of cols) {
      let s = 0;
      for (const [j, w] of v) s += cov[i]![j]! * w;
      cv.set(i, s);
    }
    for (const [i, w] of v) vcv += w * cv.get(i)!;
    return (i) => cov[i]![i]! - 2 * cv.get(i)! + vcv;
  };
  let ref = new Map(cols.map((i) => [i, 1 / k]));
  let relVar = relTo(ref);
  for (let it = 0; it < 50 && k > 0; it++) {
    const w = cols.map((i) => 1 / Math.max(relVar(i), 1e-12));
    const total = w.reduce((a, b) => a + b, 0);
    const next = new Map(cols.map((i, m) => [i, w[m]! / total]));
    const moved = cols.reduce((m, i) => Math.max(m, Math.abs(next.get(i)! - ref.get(i)!)), 0);
    ref = next;
    relVar = relTo(ref);
    if (moved < 1e-9) break;
  }

  const bots: BotRating[] = [];
  const players: PlayerRating[] = [];
  for (const [key, i] of eq.index) {
    const meta = info.get(key);
    if (meta === undefined || meta.hands === 0) continue;
    const rating = mode[i]!;
    const half = Z * Math.sqrt(Math.max(relVar(i), 0));
    if (meta.bot) {
      bots.push({ botType: key.slice(4), rating: Math.round(rating), low: Math.round(rating - half), high: Math.round(rating + half) });
    } else {
      players.push({
        player: key,
        name: meta.name,
        rating: Math.round(rating),
        halfWidth: Math.round(half),
        hands: meta.hands,
        lastPlayed: meta.lastPlayed,
      });
    }
  }
  bots.sort((x, y) => y.rating - x.rating);
  players.sort((x, y) => y.rating - x.rating || y.hands - x.hands);
  const r3 = (x: number): number => Math.round(x * 1000) / 1000;
  return {
    bots,
    players,
    ratedHands: rated,
    skippedHands: skipped,
    unpairedHands: unpaired,
    start: POOL_MEAN,
    poolDeals,
    defendEdge: r3(mode[edgeCol(false)]!),
    ...(unused[edgeCol(true)] ? {} : { defendEdgePreset: r3(mode[edgeCol(true)]!) }),
    fitted: {
      handSd: r3(Math.sqrt(noise.handVar)),
      pairSd: r3(Math.sqrt(noise.pairVar)),
      modelSd: r3(Math.sqrt(noise.modelVar)),
      ratingSd: Math.round(Math.sqrt(s2)),
    },
  };
}
