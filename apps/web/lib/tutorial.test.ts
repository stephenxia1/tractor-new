// The tutorial's hand, checked against the engine: every play legal, every
// trick won by whom the text says, and the points as told.
import { describe, expect, it } from 'vitest';
import {
  cardKey,
  classifyCombo,
  computeHandResult,
  kittyMultiplier,
  resolveTrick,
  sumPoints,
  validateFollow,
} from '@tractor/engine';
import {
  BEFORE_LAST,
  DECKS,
  FINAL_SCORE,
  KITTY,
  KITTY_POINTS,
  LAST_TRICK,
  LEVEL_TABLE,
  PLAY_ORDER,
  STEPS,
  TRICK_1,
  TRICK_2,
  TRICK_3,
  TRUMP,
  YOUR_HAND,
  handBefore,
  parseCard,
  parseCards,
  playOrderFrom,
  type Trick,
  type Who,
} from './tutorial';

const TRICKS = [TRICK_1, TRICK_2, TRICK_3, LAST_TRICK];
const SEAT: Record<Who, number> = { you: 0, left: 1, partner: 2, right: 3 };

// What the other players hold of the led suit when they play (only what
// the follow rules look at): enough to show each play was forced or
// allowed.
const HOLDS: ReadonlyMap<Trick, Partial<Record<Who, string[]>>> = new Map([
  [TRICK_1, { left: ['10♣', 'K♣', '5♣'], partner: ['4♣', '3♣', '8♣'] }],
  [TRICK_2, { left: ['K♣', '5♣'], partner: ['3♣', '8♣'] }],
  [TRICK_3, { left: ['3♦', '4♦', '9♦', '9♦'], partner: ['5♦', '10♦', 'J♦', 'K♦'], right: ['6♦', '6♦', 'Q♦', 'A♦'] }],
  [LAST_TRICK, { left: ['9♥'], partner: ['10♠'], right: ['7♥'] }],
]);

describe('the tutorial hand', () => {
  it('uses each physical card at most twice (two decks)', () => {
    const count = new Map<string, number>();
    const add = (codes: ReadonlyArray<string>): void => {
      for (const c of codes) count.set(c, (count.get(c) ?? 0) + 1);
    };
    add(YOUR_HAND);
    for (const t of TRICKS) for (const w of PLAY_ORDER) if (w !== 'you') add(t.plays[w]);
    add(KITTY);
    for (const [c, n] of count) expect(n, c).toBeLessThanOrEqual(2);
  });

  it('plays every trick legally, won by whom the text says', () => {
    let score = 0;
    for (const t of TRICKS) {
      if (t === LAST_TRICK) score = BEFORE_LAST;
      const order = playOrderFrom(t.leader);
      const lead = classifyCombo(parseCards(t.plays[t.leader]), TRUMP, DECKS);
      expect(lead.ok).toBe(true);
      if (!lead.ok) continue;
      for (const w of order.slice(1)) {
        const cards = parseCards(t.plays[w]);
        expect(cards).toHaveLength(t.plays[t.leader].length);
        const hand = w === 'you' ? parseCards(handBefore(t)) : parseCards(HOLDS.get(t)![w]!);
        // A filler card of a suit nobody led, so a void hand is not empty.
        const res = validateFollow(lead.combo, cards, [...hand, parseCard('3♠', 1)], TRUMP, DECKS);
        expect(res, `${w} in the trick led by ${t.leader}`).toEqual({ ok: true });
      }
      const resolved = resolveTrick(
        { leader: SEAT[t.leader], plays: order.map((w) => ({ seat: SEAT[w], cards: parseCards(t.plays[w]) })) },
        TRUMP,
        DECKS,
      );
      expect(resolved.winner).toBe(SEAT[t.winner]);
      const points = sumPoints(order.flatMap((w) => parseCards(t.plays[w])));
      if (t.winner === 'you' || t.winner === 'partner') score += points;
      expect(score).toBe(t.score);
    }
  });

  it('your plays come from your hand', () => {
    const hand = [...YOUR_HAND];
    for (const t of TRICKS) {
      for (const c of t.plays.you) {
        expect(hand).toContain(c);
        hand.splice(hand.indexOf(c), 1);
      }
    }
  });

  it('scores the kitty and the hand as the text says', () => {
    expect(KITTY).toHaveLength(8);
    expect(sumPoints(parseCards(KITTY))).toBe(KITTY_POINTS);
    // The last trick was won with one card.
    expect(LAST_TRICK.plays[LAST_TRICK.winner]).toHaveLength(1);
    expect(LAST_TRICK.score + KITTY_POINTS * kittyMultiplier(1)).toBe(FINAL_SCORE);
    expect(computeHandResult(FINAL_SCORE)).toEqual({ winner: 'attackers', levelDelta: 1 });
  });

  it('the level table matches the engine', () => {
    for (const row of LEVEL_TABLE) {
      for (const p of [row.from, row.to]) {
        const r = computeHandResult(p);
        const expected =
          r.winner === 'defenders'
            ? `Defenders go up ${r.levelDelta} level${r.levelDelta > 1 ? 's' : ''}`
            : r.levelDelta === 0
              ? 'Attackers win, no level change'
              : `Attackers go up ${r.levelDelta} level${r.levelDelta > 1 ? 's' : ''}`;
        expect(row.result, `${p} points`).toBe(expected);
      }
    }
    // The rows cover every score a hand can end with (multiples of 5).
    for (let p = 0; p <= 200; p += 5) expect(LEVEL_TABLE.some((r) => r.from <= p && p <= r.to), `${p}`).toBe(true);
  });

  it('every card named in the text and pictures is a real card', () => {
    for (const s of STEPS) {
      const v = s.visual;
      if (v?.kind === 'cards') for (const g of v.groups) parseCards(g.cards);
      if (v?.kind === 'hand') parseCards(v.cards);
    }
    expect(cardKey(parseCard('10♦'))).toBe('diamonds:10');
  });
});
