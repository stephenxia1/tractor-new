// scout: the budgeted light-search bot (src/bots/scout.ts).
//
// Strength and speed are measured elsewhere (research/src/eloMatch.ts and
// research/src/botTiming.ts). Pinned here: it is registered but not yet
// offered in the lobby, it plays whole hands with every move accepted by
// the engine (and none needing the follow guard's repair), and its play
// decisions read only what its seat can see.

import { describe, expect, it } from 'vitest';
import {
  BOT_TYPES,
  VISIBLE_BOT_TYPES,
  botFollowRepairs,
  botTypeLabel,
  pickBotAction,
  resetBotFollowRepairs,
  type BotAction,
} from '../src/bot';
import { makeScoutAgent } from '../src/bots/scout';
import { runHand } from '../src/eval';
import { mulberry32, shuffle } from '../src/prng';
import type { GameState, Seat } from '../src/state';
import { cardKey, type Card } from '../src/types';

const keysOf = (cards: ReadonlyArray<Card>): string => cards.map(cardKey).sort().join(' ');
const playedCards = (a: BotAction): string => (a.kind === 'play_cards' ? keysOf(a.cards) : a.kind);

// The same position with every card `seat` cannot see dealt again.
function redeal(state: GameState, seat: Seat, seed: number): GameState {
  const hand = state.currentHand!;
  const others = [0, 1, 2, 3].filter((s) => s !== seat);
  const seesKitty = hand.landlord === seat;
  const pool = shuffle(
    [...others.flatMap((s) => hand.hands[s] ?? []), ...(seesKitty ? [] : hand.kitty)],
    mulberry32(seed),
  );
  const hands: Record<Seat, ReadonlyArray<Card>> = { [seat]: hand.hands[seat] ?? [] };
  let at = 0;
  for (const s of others) {
    const n = (hand.hands[s] ?? []).length;
    hands[s] = pool.slice(at, at + n);
    at += n;
  }
  const kitty = seesKitty ? hand.kitty : pool.slice(at);
  return { ...state, currentHand: { ...hand, hands, kitty } };
}

describe('scout', () => {
  it('is registered with its label, and not yet offered in the lobby', () => {
    expect(BOT_TYPES).toContain('scout');
    expect(VISIBLE_BOT_TYPES).not.toContain('scout');
    expect(botTypeLabel('scout')).toBe('Scout (light search)');
  });

  it('plays whole hands with every move legal as chosen', () => {
    resetBotFollowRepairs();
    // runHand throws on any refused move or a stalled hand.
    for (const seed of [1, 2, 3, 4]) {
      const { summary } = runHand({ agents: ['scout', 'scout', 'scout', 'scout'], seed });
      expect(summary.tricksPlayed).toBeGreaterThan(0);
    }
    for (const seed of [5, 6, 7, 8]) {
      runHand({ agents: ['scout', 'smart', 'scout', 'smart-v3'], seed });
      runHand({ agents: ['smart', 'scout', 'smart-v3', 'scout'], seed });
    }
    expect(botFollowRepairs().get('scout') ?? 0).toBe(0);
  }, 120_000);

  it('decides from what its seat can see: re-dealing hidden cards changes nothing', () => {
    // No wall-clock cutoff, so the decision is a function of the position.
    const scout = makeScoutAgent({ softMs: 1e9, hardMs: 1e9 });
    const positions: Array<{ state: GameState; seat: Seat }> = [];
    for (const seed of [31, 32]) {
      const agent = (s: GameState, seat: Seat): BotAction => {
        if (s.phase === 'play' && seat % 2 === 0) positions.push({ state: s, seat });
        return pickBotAction(s, seat, 'smart');
      };
      runHand({ agents: [agent, agent, agent, agent], seed });
    }
    const picked = positions.filter((_, i) => i % 4 === 0).slice(0, 14);
    expect(picked.length).toBeGreaterThan(8);
    let redealtDiffers = 0;
    for (const [i, { state, seat }] of picked.entries()) {
      const before = playedCards(scout(state, seat));
      for (let k = 0; k < 2; k++) {
        const other = redeal(state, seat, 1000 * i + k);
        const next = (seat + 1) % 4;
        if (keysOf(other.currentHand!.hands[next]!) !== keysOf(state.currentHand!.hands[next]!)) {
          redealtDiffers++;
        }
        expect(playedCards(scout(other, seat))).toBe(before);
      }
    }
    expect(redealtDiffers).toBeGreaterThan(picked.length);
  }, 120_000);
});
