import { describe, expect, it } from 'vitest';
import { NATURAL_RANKS } from '@tractor/engine';
import {
  RANKED_RL_BOT,
  RANKED_OTHER_BOTS,
  RANKED_SET_NEW,
  RANKED_SET_SIZE,
  RankedSet,
  mirrorSeats,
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
  it('seats the player with three ranked bots', () => {
    const rng = mulberry32(7);
    for (let i = 0; i < 200; i++) {
      const plan = planRankedTable('a', rng);
      expect(humansOf(plan.seats)).toHaveLength(1);
      expect(botsOf(plan.seats)).toHaveLength(3);
      for (const b of botsOf(plan.seats)) expect([RANKED_RL_BOT, ...RANKED_OTHER_BOTS]).toContain(b);
      expect(NATURAL_RANKS).toContain(plan.level);
      expect([0, 1, 2, 3]).toContain(plan.landlord);
    }
  });

  it('draws every one of the other ranked bots, about equally', () => {
    const rng = mulberry32(5);
    const count = new Map<string, number>();
    const n = 6000;
    for (let i = 0; i < n; i++) {
      for (const b of botsOf(planRankedTable('a', rng).seats)) {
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
    for (let i = 0; i < 200; i++) seen.add(planRankedTable('a', rng).landlord);
    expect(seen.size).toBe(4);
  });

  it('draws the bots, the trump number and the seat by the ranked rules', () => {
    const rng = mulberry32(11);
    const n = 4000;
    let rlSeats = 0;
    const levels = new Set<string>();
    const humanSeats = new Set<number>();
    for (let i = 0; i < n; i++) {
      const plan = planRankedTable('a', rng);
      rlSeats += botsOf(plan.seats).filter((b) => b === RANKED_RL_BOT).length;
      levels.add(plan.level);
      humanSeats.add(humansOf(plan.seats)[0]!);
    }
    // Each bot seat is the RL bot half the time.
    expect(rlSeats / (3 * n)).toBeGreaterThan(0.47);
    expect(rlSeats / (3 * n)).toBeLessThan(0.53);
    // Every trump number and every seat comes up.
    expect(levels.size).toBe(NATURAL_RANKS.length);
    expect(humanSeats.size).toBe(4);
  });
});

describe('mirrorSeats', () => {
  it('moves everyone to the seat beside theirs on the other team', () => {
    expect(mirrorSeats(['H', 'b1', 'p', 'b3'])).toEqual(['b1', 'H', 'b3', 'p']);
    const plan = planRankedTable('a', mulberry32(5));
    const m = mirrorSeats(plan.seats);
    const h0 = humansOf(plan.seats)[0]!;
    const h1 = humansOf(m)[0]!;
    // The human changes team; the partner stays the partner.
    expect(teamOf(h0)).not.toBe(teamOf(h1));
    expect(m[h1 ^ 2]).toEqual(plan.seats[h0 ^ 2]);
  });
});

describe('RankedSet', () => {
  // Plays n tables of a set as the server does (a fresh deal queues its
  // duplicate); returns what each table was.
  const play = (set: RankedSet<string>, n: number, start = 0): string[] => {
    const out: string[] = [];
    for (let i = 0; i < n; i++) {
      const m = set.next();
      if (m === null) {
        const id = `deal${start + i}`;
        set.queue(id);
        out.push(id);
      } else {
        out.push(`dup:${m}`);
      }
      set.finish();
    }
    return out;
  };

  it('is ten games: five fresh deals, then their duplicates in the same order', () => {
    expect(RANKED_SET_NEW).toBe(5);
    expect(RANKED_SET_SIZE).toBe(10);
    const set = new RankedSet<string>();
    expect(play(set, 10)).toEqual([
      'deal0', 'deal1', 'deal2', 'deal3', 'deal4',
      'dup:deal0', 'dup:deal1', 'dup:deal2', 'dup:deal3', 'dup:deal4',
    ]);
    // Then a new set begins with fresh deals.
    expect(play(set, 6, 10)).toEqual(['deal10', 'deal11', 'deal12', 'deal13', 'deal14', 'dup:deal10']);
  });

  it('counts down the games left in the set, the one being played included', () => {
    const set = new RankedSet<string>();
    const seen: number[] = [set.left];
    for (let i = 0; i < 12; i++) {
      if (set.next() === null) set.queue(`d${i}`);
      seen.push(set.left); // while the table is played
      set.finish();
    }
    expect(seen).toEqual([10, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 10, 9]);
  });
});
