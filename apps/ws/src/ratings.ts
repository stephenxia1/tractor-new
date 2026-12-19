// Ratings (2026-12-18): one pool, nobody fixed. Every human and every bot
// type is a player with a rating, fitted jointly from every game they
// played -- like chess ratings, the numbers mean something only relative
// to each other.
//
// The model: in a hand between teams T and U, T expects
//
//   (mean rating of T - mean rating of U) / 1000 + edge * role
//
// levels (+ when T wins the hand, - when U does; role +1 when T defends,
// -1 when it attacks; the defenders' edge is fitted too). Every player
// starts from the same prior, POOL_MEAN +/- PRIOR_SD, which pins the
// otherwise arbitrary offset: the fit makes the pool's average rating
// exactly POOL_MEAN. Each rating comes with a 95% interval.
//
// The data: every ranked hand (ranked.ts), plus the bot-against-bot games
// in botPool.ts, which are ordinary games in the pool, not fixed values:
// human results move the bots' ratings too. A ranked hand and its
// duplicate (the same deal with the cards swapped between the teams,
// ranked.ts) count as one observation of lower variance. The fit is the
// posterior mode of the linear-Gaussian model over the whole history (all
// ratings at once, every hand informing every player in it), recomputed
// whenever a hand is added.
import type { BotRating, PlayerRating, RatingsSummary } from '@tractor/protocol';
import { BOT_POOL, type BotPairing } from './botPool';
import type { HandRecord } from './results';

export const SCALE = 1000;
export const POOL_MEAN = 1500;
export const PRIOR_SD = 400;
// A hand's levels around what the ratings expect, and a duplicate pair's
// average (bot baseline, 2026-12-18: SD 0.974 and 0.559).
export const HAND_VAR = 0.95;
export const PAIR_VAR = 0.31;
// One number per player cannot fit every matchup: between bot pairings the
// fit misses by about 0.045 levels a hand beyond sampling noise (baseline
// 2026-12-18). Each bot pairing's average carries that error, so no amount
// of bot games makes a bot's rating look more certain than that.
export const MODEL_SD = 0.045;
const EDGE_PRIOR = { mean: 0.6, sd: 1 };
const Z = 1.96;

const botKey = (t: string): string => `bot:${t}`;

type Info = { hands: number; name: string | null; lastPlayed: number; bot: boolean };

// The normal equations of a weighted least-squares fit with Gaussian priors.
class Normal {
  readonly index = new Map<string, number>();
  private a: number[][] = [];
  private b: number[] = [];
  // Column 0 is the defenders' edge.
  constructor() {
    this.grow();
  }
  private grow(): void {
    for (const row of this.a) row.push(0);
    this.a.push(new Array(this.a.length + 1).fill(0));
    this.b.push(0);
  }
  col(key: string): number {
    let i = this.index.get(key);
    if (i === undefined) {
      i = this.a.length;
      this.index.set(key, i);
      this.grow();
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
  // Pre-summed rows: w*sxx, w*sxy (dense in the listed columns).
  addSums(cols: number[], sxx: number[][], sxy: number[], w: number): void {
    cols.forEach((i, p) => {
      this.b[i]! += w * sxy[p]!;
      cols.forEach((j, q) => {
        this.a[i]![j]! += w * sxx[p]![q]!;
      });
    });
  }
  prior(i: number, mean: number, sd: number): void {
    this.a[i]![i]! += 1 / (sd * sd);
    this.b[i]! += mean / (sd * sd);
  }
  get size(): number {
    return this.a.length;
  }
  // Posterior mode and covariance (Cholesky).
  solve(): { mode: number[]; cov: number[][] } {
    const n = this.a.length;
    const l: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= i; j++) {
        let s = this.a[i]![j]!;
        for (let k = 0; k < j; k++) s -= l[i]![k]! * l[j]![k]!;
        if (i === j) l[i]![i] = Math.sqrt(Math.max(s, 1e-300));
        else l[i]![j] = s / l[j]![j]!;
      }
    }
    const solveWith = (rhs: number[]): number[] => {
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
    };
    const mode = solveWith(this.b);
    const cov: number[][] = [];
    for (let i = 0; i < n; i++) {
      const e = new Array(n).fill(0);
      e[i] = 1;
      cov.push(solveWith(e));
    }
    return { mode, cov };
  }
}

// A ranked hand as a row from the human team's side, or null if unusable.
type HandRow = { coefs: Map<string, number>; role: number; y: number; keys: string[] };

function handRow(r: HandRecord): HandRow | null {
  if (r.seatingChanged) return null;
  const teams = new Map<string, string[]>();
  r.seats.forEach((s, seat) => {
    const team = r.seatToTeam[seat];
    if (team === undefined) return;
    const list = teams.get(team) ?? [];
    list.push(s.kind === 'human' ? s.player : botKey(s.botType));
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
  };
}

export function computeRatings(
  records: ReadonlyArray<HandRecord>,
  pool: ReadonlyArray<BotPairing> = BOT_POOL,
): RatingsSummary {
  const eq = new Normal();
  const info = new Map<string, Info>();
  const touch = (key: string, hands: number, ts: number): void => {
    const i = info.get(key) ?? { hands: 0, name: null, lastPlayed: 0, bot: key.startsWith('bot:') };
    i.hands += hands;
    i.lastPlayed = Math.max(i.lastPlayed, ts);
    info.set(key, i);
  };

  // The bot-against-bot games: per pairing, hand-level sums. A pairing's
  // hands share one random offset (the model error, variance MODEL_SD^2),
  // so their covariance is HAND_VAR*I + MODEL_SD^2*11', whose inverse is
  // (I - c*11')/HAND_VAR with c = MODEL_SD^2 / (HAND_VAR + n*MODEL_SD^2):
  // the pairing's average is worth no more than the model error allows,
  // while the role comparison within it (the defenders' edge) is not
  // penalised. (A deal's two halves are treated as separate hands, which
  // only understates how precise a pairing's average is.)
  let poolDeals = 0;
  const t2 = MODEL_SD * MODEL_SD;
  for (const p of pool) {
    const ia = eq.col(botKey(p.a));
    const ib = eq.col(botKey(p.b));
    const n = p.hands;
    const u = [1 / SCALE, -1 / SCALE];
    // Columns [a, b, edge]; x = (u_a, u_b, r) per deal.
    const sxx = [
      [n * u[0]! * u[0]!, n * u[0]! * u[1]!, p.sumR * u[0]!],
      [n * u[1]! * u[0]!, n * u[1]! * u[1]!, p.sumR * u[1]!],
      [p.sumR * u[0]!, p.sumR * u[1]!, p.sumRR],
    ];
    const sxy = [p.sumY * u[0]!, p.sumY * u[1]!, p.sumYR];
    const s1 = [n * u[0]!, n * u[1]!, p.sumR]; // X'1
    const c = t2 / (HAND_VAR + n * t2);
    const axx = sxx.map((row, i) => row.map((v, j) => v - c * s1[i]! * s1[j]!));
    const axy = sxy.map((v, i) => v - c * s1[i]! * p.sumY);
    eq.addSums([ia, ib, 0], axx, axy, 1 / HAND_VAR);
    touch(botKey(p.a), n, 0);
    touch(botKey(p.b), n, 0);
    poolDeals += p.deals;
  }

  // Ranked hands; a duplicate pair's two halves become one row.
  let rated = 0;
  let skipped = 0;
  const pairs = new Map<string, Array<{ rec: HandRecord; row: HandRow }>>();
  const singles: Array<{ rec: HandRecord; row: HandRow }> = [];
  for (const rec of records) {
    if (rec.ranked !== true) continue;
    const row = handRow(rec);
    if (row === null) {
      skipped++;
      continue;
    }
    if (rec.pair !== undefined) {
      const list = pairs.get(rec.pair.id) ?? [];
      list.push({ rec, row });
      pairs.set(rec.pair.id, list);
    } else {
      singles.push({ rec, row });
    }
  }
  const sameLineup = (x: HandRow, y: HandRow): boolean =>
    x.coefs.size === y.coefs.size && [...x.coefs].every(([k, v]) => Math.abs((y.coefs.get(k) ?? NaN) - v) < 1e-12);
  const addRow = (coefs: Map<string, number>, role: number, y: number, w: number): void => {
    const x: Array<[number, number]> = [[0, role]];
    for (const [k, c] of coefs) x.push([eq.col(k), c]);
    eq.add(x, y, w);
  };
  for (const list of pairs.values()) {
    const [h0, h1] = list;
    if (list.length === 2 && h0 !== undefined && h1 !== undefined && sameLineup(h0.row, h1.row)) {
      addRow(h0.row.coefs, (h0.row.role + h1.row.role) / 2, (h0.row.y + h1.row.y) / 2, 1 / PAIR_VAR);
    } else {
      singles.push(...list);
      continue;
    }
    for (const { rec, row } of list) {
      for (const k of new Set(row.keys)) touch(k, 1, rec.ts);
      rated++;
    }
  }
  for (const { rec, row } of singles) {
    addRow(row.coefs, row.role, row.y, 1 / HAND_VAR);
    for (const k of new Set(row.keys)) touch(k, 1, rec.ts);
    rated++;
  }
  // Latest nickname per human, from any ranked hand.
  for (const rec of records) {
    if (rec.ranked !== true) continue;
    for (const s of rec.seats) {
      if (s.kind !== 'human' || s.name === undefined || s.name.trim() === '') continue;
      const i = info.get(s.player);
      if (i !== undefined) i.name = s.name.trim();
    }
  }

  // Priors: every player alike (this sets the pool's average), the edge loosely.
  for (const [, i] of eq.index) eq.prior(i, POOL_MEAN, PRIOR_SD);
  eq.prior(0, EDGE_PRIOR.mean, EDGE_PRIOR.sd);
  const { mode, cov } = eq.solve();

  // Intervals relative to the pool: only differences between ratings are
  // measured (the pool's average is a convention, exactly POOL_MEAN at the
  // mode), so each interval is that of R_i minus a reference level. The
  // reference is the pool's precision-weighted average, so that the
  // well-measured players set the frame: with a plain average, every
  // newcomer's uncertainty would widen everyone else's interval (seen live
  // 2026-12-18: bots +/-90 with two new players against +/-50 without).
  const cols = [...eq.index.values()];
  const k = cols.length;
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
  // Weight each player by the inverse of their spread against the current
  // reference, starting from the plain average, until the weights settle:
  // a single pass still gives newcomers a share, because their own
  // uncertainty inflates everyone's spread against the plain average.
  let ref = new Map(cols.map((i) => [i, 1 / k]));
  let relVar = relTo(ref);
  for (let it = 0; it < 20; it++) {
    const w = cols.map((i) => 1 / Math.max(relVar(i), 1e-9));
    const total = w.reduce((a, b) => a + b, 0);
    const next = new Map(cols.map((i, n) => [i, w[n]! / total]));
    const moved = cols.reduce((m, i) => Math.max(m, Math.abs(next.get(i)! - ref.get(i)!)), 0);
    ref = next;
    relVar = relTo(ref);
    if (moved < 1e-6) break;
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
  return {
    bots,
    players,
    ratedHands: rated,
    skippedHands: skipped,
    start: POOL_MEAN,
    poolDeals,
    defendEdge: Math.round(mode[0]! * 1000) / 1000,
  };
}
