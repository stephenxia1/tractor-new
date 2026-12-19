// smart-v36: smart-v35's search with a card-counting rollout player.
//
// Strength is measured elsewhere (research/scripts/v36dev, duplicate
// deals against smart-v35). Pinned here: offered in the lobby, legal on
// every move, and fair -- re-dealing every card its seat cannot see
// changes neither the searched move nor the rollout player's own.

import { describe, expect, it } from 'vitest';
import {
  BOT_TYPES,
  VISIBLE_BOT_TYPES,
  botTypeLabel,
  makeSmartV36Agent,
  pickBotAction,
  type BotAction,
} from '../src/bot';
import { runHand } from '../src/eval';
import { mulberry32, shuffle } from '../src/prng';
import { type GameState, type Seat } from '../src/state';
import { cardKey, type Card } from '../src/types';

const keysOf = (cards: ReadonlyArray<Card>): string => cards.map(cardKey).sort().join(' ');
const playedCards = (a: BotAction): string => (a.kind === 'play_cards' ? keysOf(a.cards) : a.kind);

function playPositions(seeds: ReadonlyArray<number>): Array<{ state: GameState; seat: Seat }> {
  const out: Array<{ state: GameState; seat: Seat }> = [];
  for (const seed of seeds) {
    const agent = (s: GameState, seat: Seat): BotAction => {
      if (s.phase === 'play' && seat % 2 === 0) out.push({ state: s, seat });
      return pickBotAction(s, seat, 'smart');
    };
    runHand({ agents: [agent, agent, agent, agent], seed });
  }
  return out;
}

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

describe('smart-v36', () => {
  // Offered on the site since 2026-12-19, as "Expert" (it thinks on the
  // server's worker threads, so its searches hold up no other table).
  it('is registered and offered in the lobby as Expert', () => {
    expect(BOT_TYPES).toContain('smart-v36');
    expect(VISIBLE_BOT_TYPES).toContain('smart-v36');
    expect(botTypeLabel('smart-v36')).toBe('Expert');
  });

  it('plays whole hands with every move accepted by the engine', () => {
    for (const seed of [11, 12]) {
      const { summary } = runHand({
        agents: ['smart-v36', 'smart-v35', 'smart-v36', 'smart'],
        seed,
      });
      expect(summary.attackerPoints).toBeGreaterThanOrEqual(0);
    }
    // The rollout player on its own, at every seat.
    const player = makeSmartV36Agent({ search: false });
    for (const seed of [21, 22, 23, 24, 25, 26]) {
      runHand({ agents: [player, player, player, player], seed });
    }
  }, 180_000);

  it('decides from what its seat can see: re-dealing hidden cards changes nothing', () => {
    const positions = playPositions([31, 32]);
    const picked = positions.filter((_, i) => i % 4 === 0).slice(0, 12);
    expect(picked.length).toBeGreaterThan(8);
    const player = makeSmartV36Agent({ search: false });
    for (const [i, { state, seat }] of picked.entries()) {
      const before = playedCards(pickBotAction(state, seat, 'smart-v36'));
      const beforePlayer = playedCards(player(state, seat));
      for (let k = 0; k < 2; k++) {
        const other = redeal(state, seat, 1000 * i + k);
        expect(playedCards(pickBotAction(other, seat, 'smart-v36'))).toBe(before);
        expect(playedCards(player(other, seat))).toBe(beforePlayer);
      }
    }
  }, 180_000);
});
