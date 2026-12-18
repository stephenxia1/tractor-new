import { describe, expect, it } from 'vitest';
import { computeRatings, START, START_SD, type RatingModel } from '../src/ratings';
import type { HandRecord, SeatRecord } from '../src/results';

const MODEL: RatingModel = {
  bots: {
    strong: { rating: 2500, low: 2450, high: 2550 },
    even: { rating: 2000, low: 1950, high: 2050 },
  },
  defend: 0,
  handSd: 1.3,
};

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

describe('computeRatings', () => {
  it('starts a new player at 2000 with a wide interval, and rewards a win', () => {
    const r = computeRatings(
      [hand([human('p1', 'Ann'), bot('even'), bot('even'), bot('even')], 2)],
      MODEL,
    );
    expect(r.ratedHands).toBe(1);
    const p = r.players[0]!;
    expect(p.name).toBe('Ann');
    expect(p.rating).toBeGreaterThan(START);
    expect(p.halfWidth).toBeLessThan(1.96 * START_SD + 1);
    expect(p.halfWidth).toBeGreaterThan(1.96 * START_SD * 0.9);
  });

  it('moves less for a loss that the ratings expected', () => {
    // Against the strong bots a loss of 1 level is roughly what's expected
    // (0.5 levels for a 1000 lower team average: (2000+2000)/2 vs 2500).
    const vsStrong = computeRatings(
      [hand([human('p1'), bot('strong'), bot('even'), bot('strong')], -1)],
      MODEL,
    ).players[0]!;
    const vsEven = computeRatings(
      [hand([human('p1'), bot('even'), bot('even'), bot('even')], -1)],
      MODEL,
    ).players[0]!;
    expect(START - vsStrong.rating).toBeLessThan(START - vsEven.rating);
  });

  it('converges toward a player who keeps winning and narrows the interval', () => {
    const recs = Array.from({ length: 300 }, () =>
      hand([human('p1'), bot('even'), bot('even'), bot('even')], 1),
    );
    const p = computeRatings(recs, MODEL).players[0]!;
    // +1 level a hand with an even partner against even bots: the team
    // average is 1000 higher, so the player is about 2000 higher.
    expect(p.rating).toBeGreaterThan(3000);
    expect(p.halfWidth).toBeLessThan(400);
    expect(p.hands).toBe(300);
  });

  it('skips hands with a changed seating or a bot without a rating', () => {
    const r = computeRatings(
      [
        hand([human('p1'), bot('even'), bot('even'), bot('even')], 2, { seatingChanged: true }),
        hand([human('p1'), bot('mystery'), bot('even'), bot('even')], 2),
      ],
      MODEL,
    );
    expect(r.ratedHands).toBe(0);
    expect(r.skippedHands).toBe(2);
    expect(r.players).toHaveLength(0);
  });

  it('rates humans on both teams in opposite directions', () => {
    const r = computeRatings([hand([human('a'), human('b'), bot('even'), bot('even')], 3)], MODEL);
    const a = r.players.find((p) => p.player === 'a')!;
    const b = r.players.find((p) => p.player === 'b')!;
    expect(a.rating - START).toBeCloseTo(START - b.rating, 6);
    expect(a.rating).toBeGreaterThan(START);
  });

  it('ignores casual (unranked) hands', () => {
    const r = computeRatings(
      [hand([human('p1'), bot('even'), bot('even'), bot('even')], 2, { ranked: false })],
      MODEL,
    );
    expect(r.ratedHands).toBe(0);
    expect(r.players).toHaveLength(0);
  });

  it('keeps the latest nickname', () => {
    const r = computeRatings(
      [
        hand([human('p1', 'old'), bot('even'), bot('even'), bot('even')], 1),
        hand([human('p1', 'new'), bot('even'), bot('even'), bot('even')], 1),
      ],
      MODEL,
    );
    expect(r.players[0]!.name).toBe('new');
  });
});
