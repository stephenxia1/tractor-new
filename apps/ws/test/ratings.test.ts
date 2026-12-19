import { describe, expect, it } from 'vitest';
import type { BotPairing } from '../src/botPool';
import { computeRatings, POOL_MEAN } from '../src/ratings';
import type { HandRecord, SeatRecord } from '../src/results';

// A synthetic pool: per pairing, hands whose levels for A average exactly
// `mean`, roles balanced and (here) no defenders' edge.
function pairing(a: string, b: string, mean: number, deals = 2000): BotPairing {
  const hands = 2 * deals;
  return { a, b, deals, hands, sumY: mean * hands, sumR: 0, sumRR: hands, sumYR: 0, sumYY: (mean * mean + 1) * hands };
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

const POOL = [pairing('x', 'y', 0.2), pairing('y', 'z', 0.2), pairing('x', 'z', 0.4)];

describe('computeRatings (pool)', () => {
  it('rates bots from their games, 1000 points a level, the pool averaging 1500', () => {
    const r = computeRatings([], POOL);
    const by = Object.fromEntries(r.bots.map((b) => [b.botType, b.rating]));
    expect(by.x! - by.y!).toBeGreaterThan(170);
    expect(by.x! - by.y!).toBeLessThan(230);
    expect(by.x! - by.z!).toBeGreaterThan(360);
    expect((by.x! + by.y! + by.z!) / 3).toBeCloseTo(POOL_MEAN, -1);
    expect(r.players).toHaveLength(0);
    expect(r.poolDeals).toBe(6000);
    for (const b of r.bots) expect(b.low).toBeLessThan(b.rating);
  });

  it('starts a new player near the pool average with a wide interval, and rewards a win', () => {
    const r = computeRatings([hand([human('p1', 'Ann'), bot('y'), bot('y'), bot('y')], 2)], POOL);
    const p = r.players[0]!;
    expect(p.name).toBe('Ann');
    expect(p.hands).toBe(1);
    const yRating = r.bots.find((b) => b.botType === 'y')!.rating;
    expect(p.rating).toBeGreaterThan(yRating);
    expect(p.halfWidth).toBeGreaterThan(600);
  });

  it('a player who keeps winning climbs and their interval narrows', () => {
    const recs = Array.from({ length: 300 }, () => hand([human('p1'), bot('y'), bot('y'), bot('y')], 1));
    const r = computeRatings(recs, POOL);
    const p = r.players[0]!;
    const y = r.bots.find((b) => b.botType === 'y')!.rating;
    // +1 level a hand (role-adjusted ~+0.4) with a y partner against y: well above y.
    expect(p.rating - y).toBeGreaterThan(500);
    expect(p.halfWidth).toBeLessThan(300);
  });

  it('only ranked hands count, and changed seatings are skipped', () => {
    const r = computeRatings(
      [
        hand([human('p1'), bot('y'), bot('y'), bot('y')], 2, { ranked: false }),
        hand([human('p1'), bot('y'), bot('y'), bot('y')], 2, { seatingChanged: true }),
      ],
      POOL,
    );
    expect(r.ratedHands).toBe(0);
    expect(r.skippedHands).toBe(1);
    expect(r.players).toHaveLength(0);
  });

  it('counts a duplicate pair as one, tighter, observation', () => {
    // Same lineup, cards swapped: the human team wins 2 then loses 1.
    const a = hand([human('p1'), bot('y'), bot('y'), bot('z')], 2, { pair: { id: 'q', half: 0 } });
    const b = hand([bot('y'), human('p1'), bot('z'), bot('y')], 1, { pair: { id: 'q', half: 1 } });
    const paired = computeRatings([a, b], POOL);
    const unpaired = computeRatings([{ ...a, pair: undefined }, { ...b, pair: undefined }], POOL);
    expect(paired.ratedHands).toBe(2);
    expect(paired.players[0]!.hands).toBe(2);
    // In b the human sits on team B (seats 1, 3), which attacks and loses 1 level.
    expect(paired.players[0]!.halfWidth).toBeLessThan(unpaired.players[0]!.halfWidth);
  });

  it('human results move the bots too (nobody is fixed)', () => {
    const before = computeRatings([], POOL).bots.find((b) => b.botType === 'z')!.rating;
    const recs = Array.from({ length: 400 }, () => hand([human('p1'), bot('z'), bot('x'), bot('z')], -2));
    const after = computeRatings(recs, POOL).bots.find((b) => b.botType === 'z')!.rating;
    expect(after).not.toBe(before);
  });

  it("a newcomer barely widens anyone else's interval", () => {
    const alone = computeRatings([], POOL).bots.find((b) => b.botType === 'x')!;
    const withNew = computeRatings(
      [
        hand([human('n1'), bot('y'), bot('y'), bot('y')], 1),
        hand([human('n2'), bot('y'), bot('y'), bot('y')], -1),
      ],
      POOL,
    ).bots.find((b) => b.botType === 'x')!;
    const w0 = alone.high - alone.low;
    const w1 = withNew.high - withNew.low;
    expect(w1).toBeLessThan(w0 * 1.1);
  });

  it('keeps the latest nickname', () => {
    const r = computeRatings(
      [
        hand([human('p1', 'old'), bot('y'), bot('y'), bot('y')], 1),
        hand([human('p1', 'new'), bot('y'), bot('y'), bot('y')], 1),
      ],
      POOL,
    );
    expect(r.players[0]!.name).toBe('new');
  });

  it('fits the shipped bot pool', () => {
    const r = computeRatings([]);
    expect(r.bots.length).toBeGreaterThanOrEqual(9);
    expect(r.defendEdge).toBeGreaterThan(0.4);
    const main2 = r.bots.find((b) => b.botType === 'rl-zero-main2')!;
    expect(main2.rating).toBe(Math.max(...r.bots.map((b) => b.rating)));
  });
});
