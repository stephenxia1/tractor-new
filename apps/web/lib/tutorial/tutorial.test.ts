// The tutorial's hand and script, checked against the engine and against
// what the boxes say.
import { describe, expect, it } from 'vitest';
import { isTrump, type Card } from '@tractor/engine';
import { codeOf, fromCode } from './cards';
import { KITTY_POINTS, initialGame, replay, wsState } from './game';
import { EVENTS, FINAL_POINTS } from './hand';
import { BEATS, TRICKS, pointsAfter } from './script';

const handBefore = (event: number, seat: number): ReadonlyArray<Card> => replay(event).currentHand!.hands[seat]!;
const trump = (c: Card): boolean => isTrump(c, { trumpRank: '2', trumpSuit: 'hearts' });
const inSuit = (cs: ReadonlyArray<Card>, suit: string): Card[] =>
  cs.filter((c) => c.kind === 'standard' && c.suit === suit && !trump(c));

describe('the tutorial hand', () => {
  it('replays through the engine to the end of the hand', () => {
    const end = replay(EVENTS.length);
    expect(end.phase).toBe('between_hands');
    expect(end.currentHand!.attackerPoints).toBe(FINAL_POINTS);
    // Your team (A: seats 0 and 2) goes from 2 to 3.
    expect(end.teamLevels).toEqual({ A: '3', B: '2' });
  });

  it('is dealt 25 cards a seat and an 8-card kitty, every card at most twice', () => {
    const ch = initialGame().currentHand!;
    const all = [...Object.values(ch.hands).flat(), ...ch.kitty];
    expect(Object.values(ch.hands).map((h) => h.length)).toEqual([25, 25, 25, 25]);
    expect(ch.kitty).toHaveLength(8);
    const n = new Map<string, number>();
    for (const c of all) n.set(`${codeOf(c)}/${c.deckId}`, (n.get(`${codeOf(c)}/${c.deckId}`) ?? 0) + 1);
    expect([...n.values()].every((k) => k === 1)).toBe(true);
    expect(all).toHaveLength(108);
  });

  it('the beats use the scripted events exactly, your plays being yours', () => {
    let cursor = 0;
    for (const b of BEATS) {
      if (b.kind === 'auto') {
        expect(b.count).toBeGreaterThan(0);
        cursor += b.count;
      } else if (b.kind === 'you') {
        const e = EVENTS[cursor]!;
        expect(e.k).toBe('play');
        expect(e.s).toBe(0);
        // The box names the cards to play.
        for (const c of e.c!) expect(b.coach.text + b.hint).toContain(codeOf(fromCode(c)));
        cursor++;
      } else if (b.kind === 'advance') {
        expect(EVENTS[cursor]!.k).toBe('advance');
        cursor++;
      }
    }
    expect(cursor).toBe(EVENTS.length);
  });

  it('says who wins each trick, and the points, as the hand has them', () => {
    const end = replay(EVENTS.length).currentHand!;
    const winners = end.tricks.map((t) => t.winner);
    expect(winners.slice(0, 4)).toEqual([3, 0, 0, 0]); // Cal, then you three times
    expect(winners[winners.length - 1]).toBe(0); // you take the last trick
    expect(TRICKS).toHaveLength(end.tricks.length);
    expect([pointsAfter(0), pointsAfter(1), pointsAfter(2), pointsAfter(3)]).toEqual([0, 25, 45, 70]);
    expect(pointsAfter(TRICKS.length - 2)).toBeGreaterThanOrEqual(80);
    expect(KITTY_POINTS).toBe(25);
    // The last trick was won with one card, so the kitty counts double.
    const last = end.tricks[end.tricks.length - 1]!;
    expect(last.plays.find((p) => p.seat === 0)!.cards).toHaveLength(1);
    expect(pointsAfter(TRICKS.length - 1)).toBe(FINAL_POINTS);
  });

  it('the plays the boxes call forced are forced', () => {
    // Trick 1: your only club is the 6♣.
    expect(inSuit(handBefore(TRICKS[0]!.start, 0), 'clubs').map(codeOf)).toEqual(['6♣']);
    // Trick 2: you have no clubs left.
    expect(inSuit(handBefore(TRICKS[1]!.start, 0), 'clubs')).toEqual([]);
    // Trick 3: everyone else has spades to follow your pair with.
    for (const s of [1, 2, 3]) expect(inSuit(handBefore(TRICKS[2]!.start, s), 'spades').length).toBeGreaterThanOrEqual(2);
    // Trick 4: Cal holds exactly four diamonds, the K♦ among them.
    const calDiamonds = inSuit(handBefore(TRICKS[3]!.start, 3), 'diamonds').map(codeOf);
    expect(calDiamonds).toHaveLength(4);
    expect(calDiamonds).toContain('K♦');
  });

  it('shows the table as the server would: your cards, everyone else as counts', () => {
    const ws = wsState(initialGame());
    expect(ws.priv!.cards).toHaveLength(25);
    expect(ws.room!.seats.map((s) => s.occupant!.nickname)).toEqual(['You', 'Ben', 'Partner', 'Cal']);
    expect(JSON.stringify(ws.room!.gameState)).not.toContain('"hands"');
  });
});
