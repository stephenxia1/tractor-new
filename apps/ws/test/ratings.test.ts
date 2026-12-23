import { describe, expect, it } from 'vitest';
import { mulberry32 } from '@tractor/engine';
import type { BotPairing } from '../src/botPool';
import { computeRatings, estimateNoise, MIXTURE_MEAN } from '../src/ratings';
import type { HandRecord, SeatRecord } from '../src/results';

// Simulated bot games: per deal, A's levels in its two halves are
// mean + offset + edge*role + noise, the two halves' noise correlated rho
// (the cards swapped between them), roles mostly flipping between halves.
function simPairing(
  rng: () => number,
  a: string,
  b: string,
  mean: number,
  o: { deals?: number; sd?: number; rho?: number; edge?: number; offset?: number } = {},
): BotPairing {
  const { deals = 3000, sd = 1, rho = -0.5, edge = 0.6, offset = 0 } = o;
  const gauss = (): number => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
  const s = { hands: 0, sumY: 0, sumR: 0, sumRR: 0, sumYR: 0, sumYY: 0, dSumY: 0, dSumR: 0, dSumRR: 0, dSumYR: 0, dSumYY: 0 };
  for (let d = 0; d < deals; d++) {
    const r0 = rng() < 0.5 ? 1 : -1;
    const r1 = rng() < 0.8 ? -r0 : r0;
    const z0 = gauss();
    const z1 = gauss();
    const y0 = mean + offset + edge * r0 + sd * z0;
    const y1 = mean + offset + edge * r1 + sd * (rho * z0 + Math.sqrt(1 - rho * rho) * z1);
    for (const [y, r] of [[y0, r0], [y1, r1]] as const) {
      s.hands++;
      s.sumY += y;
      s.sumR += r;
      s.sumRR += r * r;
      s.sumYR += y * r;
      s.sumYY += y * y;
    }
    const dy = (y0 + y1) / 2;
    const dr = (r0 + r1) / 2;
    s.dSumY += dy;
    s.dSumR += dr;
    s.dSumRR += dr * dr;
    s.dSumYR += dy * dr;
    s.dSumYY += dy * dy;
  }
  return { a, b, deals, ...s };
}

const human = (player: string, name?: string): SeatRecord => ({ kind: 'human', player, name });
const bot = (botType: string): SeatRecord => ({ kind: 'bot', botType });

// Seats 0 and 2 are team A, 1 and 3 team B; team A defends. `aLevels` is
// what team A won (negative: the attackers won).
function hand(seats: SeatRecord[], aLevels: number, extra: Partial<HandRecord> = {}): HandRecord {
  return {
    v: 1,
    ts: 1,
    room: 'R',
    hand: 1,
    seats,
    seatToTeam: { 0: 'A', 1: 'B', 2: 'A', 3: 'B' },
    landlord: 0,
    defenders: 'A',
    attackerPoints: aLevels >= 0 ? 40 : 130,
    winner: aLevels >= 0 ? 'defenders' : 'attackers',
    levelDelta: Math.abs(aLevels),
    levelsBefore: { A: '2', B: '2' },
    levelsAfter: { A: '2', B: '2' },
    gameOver: false,
    gameWinner: null,
    seatingChanged: false,
    ranked: true,
    ...extra,
  };
}

// Both halves of a duplicate pair, since only complete pairs are rated. For
// simplicity the second half repeats the first's lineup and result.
let pairCount = 0;
function duo(seats: SeatRecord[], aLevels: number, extra: Partial<HandRecord> = {}): HandRecord[] {
  const id = `pair${pairCount++}`;
  return [hand(seats, aLevels, { ...extra, pair: { id, half: 0 } }), hand(seats, aLevels, { ...extra, pair: { id, half: 1 } })];
}
const duos = (n: number, seats: SeatRecord[], aLevels: number, extra: Partial<HandRecord> = {}): HandRecord[] =>
  Array.from({ length: n }, () => duo(seats, aLevels, extra)).flat();

// The fixed bots x, y, z (the test's stand-ins for the heuristic mixture); m,
// another bot, 0.1 levels a hand better than y, with games against all
// three; n, with games only against m (which do not count); and w, with
// games against x and y only (not measured against the whole mixture).
const rng0 = mulberry32(1);
const MIX = ['x', 'y', 'z'];
const POOL = [
  simPairing(rng0, 'x', 'y', 0.2),
  simPairing(rng0, 'y', 'z', 0.2),
  simPairing(rng0, 'x', 'z', 0.4),
];
const WITH_M = [
  ...POOL,
  simPairing(rng0, 'm', 'y', 0.1),
  simPairing(rng0, 'x', 'm', 0.1),
  simPairing(rng0, 'm', 'z', 0.3),
  simPairing(rng0, 'm', 'n', 0.5),
  simPairing(rng0, 'w', 'x', 0),
  simPairing(rng0, 'w', 'y', 0.2),
];

describe('estimateNoise', () => {
  it('recovers the hand noise, the pair noise and no model error', () => {
    const n = estimateNoise(POOL, []);
    expect(Math.sqrt(n.handVar)).toBeGreaterThan(0.95);
    expect(Math.sqrt(n.handVar)).toBeLessThan(1.1);
    // Pair average of two halves correlated -0.5: sd * sqrt((1 + rho) / 2) = 0.5 (plus role spread).
    expect(Math.sqrt(n.pairVar)).toBeGreaterThan(0.45);
    expect(Math.sqrt(n.pairVar)).toBeLessThan(0.65);
    expect(Math.sqrt(n.modelVar)).toBeLessThan(0.03);
  });

  it('recovers a model error between pairings', () => {
    const rng = mulberry32(7);
    const r = [0, 0.15, 0.3, 0.45, 0.6, 0.75];
    const names = ['b0', 'b1', 'b2', 'b3', 'b4', 'b5'];
    const pool: BotPairing[] = [];
    for (let i = 0; i < 6; i++) {
      for (let j = i + 1; j < 6; j++) {
        const offset = 0.06 * Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
        pool.push(simPairing(rng, names[j]!, names[i]!, r[j]! - r[i]!, { offset, deals: 4000 }));
      }
    }
    const sd = Math.sqrt(estimateNoise(pool, []).modelVar);
    expect(sd).toBeGreaterThan(0.02);
    expect(sd).toBeLessThan(0.12);
  });
});

describe('computeRatings (pool)', () => {
  it('rates the fixed bots from their games, 1000 points a level, averaging 1500', () => {
    const r = computeRatings([], POOL, MIX);
    const by = Object.fromEntries(r.bots.map((b) => [b.botType, b.rating]));
    expect(by.x! - by.y!).toBeGreaterThan(150);
    expect(by.x! - by.y!).toBeLessThan(250);
    expect(by.x! - by.z!).toBeGreaterThan(330);
    expect(Math.abs((by.x! + by.y! + by.z!) / 3 - MIXTURE_MEAN)).toBeLessThanOrEqual(1); // rounding only
    expect(r.defendEdge).toBeGreaterThan(0.55);
    expect(r.defendEdge).toBeLessThan(0.65);
    expect(r.players).toHaveLength(0);
    expect(r.poolDeals).toBe(9000);
    expect(r.mixtureDeals).toBe(9000);
    for (const b of r.bots) {
      expect(b.fixed).toBe(true);
      expect(b.low).toBeLessThan(b.rating);
    }
  });

  it('measures another bot from its games against the fixed ones only', () => {
    const r = computeRatings([], WITH_M, MIX);
    const by = Object.fromEntries(r.bots.map((b) => [b.botType, b]));
    // The fixed bots are exactly as without m.
    const alone = computeRatings([], POOL, MIX);
    for (const b of alone.bots) expect(by[b.botType]).toEqual(b);
    // m was simulated 0.1 levels a hand better than y and 0.1 worse than x.
    expect(by.m!.fixed).toBeUndefined();
    expect(by.m!.rating - by.y!.rating).toBeGreaterThan(50);
    expect(by.m!.rating - by.y!.rating).toBeLessThan(150);
    expect(by.x!.rating - by.m!.rating).toBeGreaterThan(50);
    expect(by.x!.rating - by.m!.rating).toBeLessThan(150);
    // Its interval: the sampling noise of its three margins.
    expect(by.m!.high - by.m!.low).toBeGreaterThan(0);
    expect(by.m!.high - by.m!.low).toBeLessThan(60);
    // n played only m, who is not one of the fixed bots, and w only two of
    // the three: neither is rated.
    expect(by.n).toBeUndefined();
    expect(by.w).toBeUndefined();
    expect(r.poolDeals).toBe(18000);
    expect(r.mixtureDeals).toBe(9000);
  });

  it('weights each fixed bot equally, however many games another bot had against it', () => {
    // m does unusually well against y (+0.3, as against z, but y is 200
    // stronger), and played y thirty times as often: by deals it would rate
    // near y + 300; against the mixture it is the average of what each of
    // the three implies.
    const pool = [
      ...POOL,
      simPairing(mulberry32(3), 'm', 'y', 0.3, { deals: 30000 }),
      simPairing(mulberry32(4), 'x', 'm', 0.1, { deals: 1000 }),
      simPairing(mulberry32(5), 'm', 'z', 0.3, { deals: 1000 }),
    ];
    const by = Object.fromEntries(computeRatings([], pool, MIX).bots.map((b) => [b.botType, b.rating]));
    const mixture = (by.x! - 100 + (by.y! + 300) + (by.z! + 300)) / 3;
    expect(Math.abs(by.m! - mixture)).toBeLessThan(30);
    expect(by.y! + 300 - by.m!).toBeGreaterThan(80);
  });

  it('starts a new player near the fixed bots\' average, wide, and a win moves them up', () => {
    const r = computeRatings(duo([human('p1', 'Ann'), bot('y'), bot('y'), bot('y')], 2), POOL, MIX);
    const p = r.players[0]!;
    expect(p.name).toBe('Ann');
    expect(p.hands).toBe(2);
    const y = r.bots.find((b) => b.botType === 'y')!;
    expect(p.rating).toBeGreaterThan(y.rating);
    expect(p.halfWidth).toBeGreaterThan(3 * (y.high - y.low) / 2);
  });

  it('a player who keeps winning climbs and their interval narrows', () => {
    const few = computeRatings(duos(3, [human('p1'), bot('y'), bot('y'), bot('y')], 1), POOL, MIX);
    const many = computeRatings(duos(150, [human('p1'), bot('y'), bot('y'), bot('y')], 1), POOL, MIX);
    expect(many.players[0]!.rating).toBeGreaterThan(few.players[0]!.rating);
    expect(many.players[0]!.halfWidth).toBeLessThan(few.players[0]!.halfWidth);
  });

  it('only ranked hands count, and changed seatings are skipped', () => {
    const r = computeRatings(
      [
        hand([human('p1'), bot('y'), bot('y'), bot('y')], 2, { ranked: false }),
        hand([human('p1'), bot('y'), bot('y'), bot('y')], 2, { seatingChanged: true }),
      ],
      POOL,
      MIX,
    );
    expect(r.ratedHands).toBe(0);
    expect(r.skippedHands).toBe(1);
    expect(r.players).toHaveLength(0);
  });

  it('rates only complete duplicate pairs, each half as an ordinary hand', () => {
    const a = hand([human('p1'), bot('y'), bot('y'), bot('z')], 2, { pair: { id: 'q', half: 0 } });
    const b = hand([bot('y'), human('p1'), bot('z'), bot('y')], 1, { pair: { id: 'q', half: 1 } });
    const both = computeRatings([a, b], POOL, MIX);
    expect(both.ratedHands).toBe(2);
    expect(both.unpairedHands).toBe(0);
    expect(both.players[0]!.hands).toBe(2);
    // A first half whose duplicate has not been played, and hands never
    // duplicated (a table of two people), wait.
    const half = computeRatings([a], POOL, MIX);
    expect(half.ratedHands).toBe(0);
    expect(half.unpairedHands).toBe(1);
    expect(half.players).toHaveLength(0);
    const never = computeRatings([{ ...a, pair: undefined }, { ...b, pair: undefined }], POOL, MIX);
    expect(never.ratedHands).toBe(0);
    expect(never.unpairedHands).toBe(2);
    // A pair with a half left out (seats changed) is incomplete.
    const broken = computeRatings([a, { ...b, seatingChanged: true }], POOL, MIX);
    expect(broken.ratedHands).toBe(0);
    expect(broken.skippedHands).toBe(1);
    expect(broken.unpairedHands).toBe(1);
  });

  it('human results never move the fixed bots', () => {
    const before = computeRatings([], POOL, MIX).bots.find((b) => b.botType === 'z')!;
    const recs = duos(200, [human('p1'), bot('z'), bot('x'), bot('z')], -2);
    const after = computeRatings(recs, POOL, MIX).bots.find((b) => b.botType === 'z')!;
    expect(after).toEqual(before);
  });

  it('a hand at which an unrated bot sat is left out', () => {
    const r = computeRatings(
      [...duo([human('p1'), bot('y'), bot('q'), bot('y')], 1), ...duo([human('p1'), bot('m'), bot('y'), bot('x')], 1)],
      WITH_M,
      MIX,
    );
    expect(r.unratedBotHands).toBe(2);
    expect(r.ratedHands).toBe(2); // the hands with m, who is rated against the fixed bots
    expect(r.players[0]!.hands).toBe(2);
  });

  it('pre-set-landlord hands get their own defenders edge', () => {
    // Ranked hands with a pre-set landlord where defenders always win 1
    // level: the declared edge (fixed with the bot games) must not move;
    // the fixed bots' games have no pre-set ones, so that edge is the
    // people's hands' to measure.
    const base = computeRatings([], POOL, MIX);
    const recs = Array.from({ length: 100 }, (_, i) =>
      duo([human(`p${i % 10}`), bot('y'), bot('y'), bot('y')], 1, { landlordPreset: true }),
    ).flat();
    const r = computeRatings(recs, POOL, MIX);
    expect(r.defendEdge).toBe(base.defendEdge);
    expect(r.defendEdgePreset).toBeDefined();
    expect(base.defendEdgePreset).toBeUndefined();
  });

  it('counts the same nickname from different browsers as one player', () => {
    const r = computeRatings(
      [
        ...duo([human('browser1', 'Stephen'), bot('y'), bot('y'), bot('y')], 1),
        ...duo([human('browser2', ' stephen  '), bot('y'), bot('y'), bot('y')], 1),
        ...duo([human('browser3', 'someone else'), bot('y'), bot('y'), bot('y')], 1),
      ],
      POOL,
      MIX,
    );
    expect(r.players.map((p) => [p.name, p.hands])).toEqual([
      ['stephen', 4],
      ['someone else', 2],
    ]);
  });

  it("shows a name's latest spelling", () => {
    const r = computeRatings(
      [...duo([human('p1', 'stephen'), bot('y'), bot('y'), bot('y')], 1), ...duo([human('p1', 'Stephen'), bot('y'), bot('y'), bot('y')], 1)],
      POOL,
      MIX,
    );
    expect(r.players.map((p) => [p.name, p.hands])).toEqual([['Stephen', 4]]);
  });

  it('"Total humans" takes every rated hand\'s people as one player', () => {
    expect(computeRatings([], POOL, MIX).humans).toBeUndefined();
    const r = computeRatings(
      [
        ...duos(20, [human('p1', 'Ann'), bot('y'), bot('y'), bot('y')], 1),
        ...duos(10, [human('p2', 'Bo'), bot('y'), bot('x'), bot('y')], -1),
      ],
      POOL,
      MIX,
    );
    const [ann, bo] = r.players;
    expect([ann!.name, bo!.name]).toEqual(['Ann', 'Bo']);
    expect(r.humans!.hands).toBe(60);
    expect(r.humans!.players).toBe(2);
    expect(r.humans!.rating).toBeLessThan(ann!.rating);
    expect(r.humans!.rating).toBeGreaterThan(bo!.rating);
    expect(r.humans!.halfWidth).toBeLessThan(ann!.halfWidth);
  });

  it('"Total humans" counts a team of two people as that one player', () => {
    // Two people together against bots, and one person in both seats (not a
    // real table; the same rows as the merged pair): the same history.
    const pair = computeRatings(duos(40, [human('p1'), bot('y'), human('p2'), bot('z')], 1), POOL, MIX);
    const one = computeRatings(duos(40, [human('q'), bot('y'), human('q'), bot('z')], 1), POOL, MIX);
    expect(pair.humans!.hands).toBe(80);
    expect(pair.humans!.players).toBe(2);
    // Equal up to the prior's spread, which the two fits estimate from
    // different players (worth about 10 points at 80 hands).
    expect(Math.abs(pair.humans!.rating - one.players[0]!.rating)).toBeLessThan(pair.humans!.halfWidth / 10);
    expect(Math.abs(one.humans!.rating - one.players[0]!.rating)).toBeLessThanOrEqual(1);
  });

  it("fits the shipped bot pool: the heuristic six fixed, main2's bots measured against them", () => {
    const r = computeRatings([]);
    const fixed = r.bots.filter((b) => b.fixed === true).map((b) => b.botType);
    expect(fixed.sort()).toEqual(['scout', 'smart-v18', 'smart-v34', 'smart-v35', 'smart-v36', 'swift']);
    // Every bot that sat at a ranked table is rated, so those hands count.
    const others = r.bots.filter((b) => b.fixed !== true).map((b) => b.botType);
    expect(others.sort()).toEqual(['rl-zero-main2', 'rl-zero-main2-500', 'rl-zero-main2-nolabel-5k']);
    expect(r.defendEdge).toBeGreaterThan(0.5);
    expect(r.defendEdgePreset).toBeDefined();
    expect(r.fitted!.handSd).toBeGreaterThan(0.9);
    expect(r.fitted!.handSd).toBeLessThan(1.05);
    expect(r.fitted!.pairSd).toBeLessThan(r.fitted!.handSd);
    // main2's no-label branch (step 5000) is the strongest, and main2
    // (step 3000) beats every fixed bot.
    const rating = (t: string): number => r.bots.find((b) => b.botType === t)!.rating;
    expect(rating('rl-zero-main2-nolabel-5k')).toBe(Math.max(...r.bots.map((b) => b.rating)));
    expect(rating('rl-zero-main2')).toBeGreaterThan(
      Math.max(...r.bots.filter((b) => b.fixed === true).map((b) => b.rating)),
    );
  });
});
