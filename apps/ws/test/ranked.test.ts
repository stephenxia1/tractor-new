import { describe, expect, it } from 'vitest';
import { NATURAL_RANKS } from '@tractor/engine';
import {
  RANKED_RL_BOT,
  RANKED_OTHER_BOTS,
  mirrorSeats,
  pairUp,
  planRankedTable,
  type RankedSeat,
} from '../src/ranked';
import { mulberry32 } from '@tractor/engine';

const teamOf = (seat: number): number => seat % 2;
const humansOf = (seats: ReadonlyArray<RankedSeat>): number[] =>
  seats.flatMap((s, i) => (s.kind === 'human' ? [i] : []));
const botsOf = (seats: ReadonlyArray<RankedSeat>): string[] =>
  seats.flatMap((s) => (s.kind === 'bot' ? [s.botType] : []));

describe('planRankedTable', () => {
  it('seats two humans on one team and fills the rest with ranked bots', () => {
    const rng = mulberry32(7);
    for (let i = 0; i < 200; i++) {
      const plan = planRankedTable(['a', 'b'], rng);
      const hs = humansOf(plan.seats);
      expect(hs).toHaveLength(2);
      expect(teamOf(hs[0]!)).toBe(teamOf(hs[1]!));
      for (const b of botsOf(plan.seats)) {
        expect([RANKED_RL_BOT, ...RANKED_OTHER_BOTS]).toContain(b);
      }
      expect(NATURAL_RANKS).toContain(plan.level);
      expect([0, 1, 2, 3]).toContain(plan.landlord);
    }
  });

  it('draws every one of the other ranked bots, about equally', () => {
    const rng = mulberry32(5);
    const count = new Map<string, number>();
    const n = 6000;
    for (let i = 0; i < n; i++) {
      for (const b of botsOf(planRankedTable(['a'], rng).seats)) {
        if (b !== RANKED_RL_BOT) count.set(b, (count.get(b) ?? 0) + 1);
      }
    }
    expect([...count.keys()].sort()).toEqual([...RANKED_OTHER_BOTS].sort());
    // Each of the k others: half the seats, split k ways.
    const expected = (3 * n) / 2 / RANKED_OTHER_BOTS.length;
    for (const c of count.values()) expect(Math.abs(c / expected - 1)).toBeLessThan(0.1);
  });

  it('pre-sets the landlord at random, every seat coming up', () => {
    const rng = mulberry32(3);
    const seen = new Set<number>();
    for (let i = 0; i < 200; i++) seen.add(planRankedTable(['a'], rng).landlord);
    expect(seen.size).toBe(4);
  });

  it('draws the bots by the ranked rules', () => {
    const rng = mulberry32(11);
    const n = 4000;
    let bothRl = 0;
    let rlSeats = 0;
    let soloRlSeats = 0;
    const levels = new Set<string>();
    const humanSeats = new Set<number>();
    for (let i = 0; i < n; i++) {
      const pair = planRankedTable(['a', 'b'], rng);
      const bots = botsOf(pair.seats);
      if (bots.every((b) => b === RANKED_RL_BOT)) bothRl++;
      rlSeats += bots.filter((b) => b === RANKED_RL_BOT).length;
      const solo = planRankedTable(['a'], rng);
      expect(botsOf(solo.seats)).toHaveLength(3);
      soloRlSeats += botsOf(solo.seats).filter((b) => b === RANKED_RL_BOT).length;
      levels.add(solo.level);
      humanSeats.add(humansOf(solo.seats)[0]!);
    }
    // Two humans: half the time both opponents are the RL bot, the other
    // half each is the RL bot with probability 1/2 (so 1/4 both): 5/8.
    expect(bothRl / n).toBeGreaterThan(0.58);
    expect(bothRl / n).toBeLessThan(0.67);
    // RL share of opponent seats: 1/2 + 1/2 * 1/2 = 3/4.
    expect(rlSeats / (2 * n)).toBeGreaterThan(0.72);
    expect(rlSeats / (2 * n)).toBeLessThan(0.78);
    // One human: each bot seat is the RL bot half the time.
    expect(soloRlSeats / (3 * n)).toBeGreaterThan(0.47);
    expect(soloRlSeats / (3 * n)).toBeLessThan(0.53);
    // Every trump number and every seat comes up.
    expect(levels.size).toBe(NATURAL_RANKS.length);
    expect(humanSeats.size).toBe(4);
  });

  it('refuses tables of zero or three humans', () => {
    expect(() => planRankedTable([], Math.random)).toThrow();
    expect(() => planRankedTable(['a', 'b', 'c'], Math.random)).toThrow();
  });
});

describe('mirrorSeats', () => {
  it('moves everyone to the seat beside theirs on the other team', () => {
    expect(mirrorSeats(['H', 'b1', 'p', 'b3'])).toEqual(['b1', 'H', 'b3', 'p']);
    const plan = planRankedTable(['a'], mulberry32(5));
    const m = mirrorSeats(plan.seats);
    const h0 = humansOf(plan.seats)[0]!;
    const h1 = humansOf(m)[0]!;
    // The human changes team; the partner stays the partner.
    expect(teamOf(h0)).not.toBe(teamOf(h1));
    expect(m[h1 ^ 2]).toEqual(plan.seats[h0 ^ 2]);
  });
});

describe('pairUp', () => {
  it('makes pairs and leaves an odd player alone', () => {
    const groups = pairUp(['a', 'b', 'c', 'd', 'e'], mulberry32(3));
    expect(groups.map((g) => g.length).sort()).toEqual([1, 2, 2]);
    expect(groups.flat().sort()).toEqual(['a', 'b', 'c', 'd', 'e']);
    expect(pairUp(['a'], Math.random)).toEqual([['a']]);
    expect(pairUp([], Math.random)).toEqual([]);
  });
});
