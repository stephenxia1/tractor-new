// rl-zero-soft10k: the zero agent with the weights in src/rl/zero/soft10k
// (research run zero2-c1e4-soft-long, step 10000). The full-size parity
// checks against PyTorch are research/src/zeroParity.ts and
// zeroPrePlayParity.ts with --weights pointing there; this keeps the
// shipped export loadable, shaped like rl-zero's, and playing whole hands.

import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { describe, expect, it } from 'vitest';

import {
  applyEvent,
  BOT_TYPES,
  botTypeLabel,
  createGame,
  defaultV1Config,
  pickBotAction,
  VISIBLE_BOT_TYPES,
  type BotAction,
  type GameState,
  type Seat,
} from '../src';
import '../src/rl/zero/register';
import { loadZeroWeights } from '../src/rl/zero/weights';

const ZERO = join(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'rl', 'zero');

describe('rl-zero-soft10k', () => {
  it('is a listed bot type with its own label, no longer in the lobby', () => {
    // Offered 2026-11-28 to 12-20; the lobby now has only main2 and the
    // four levels.
    for (const t of ['rl-zero-soft10k', 'rl-zero-soft10k-search'] as const) {
      expect(BOT_TYPES).toContain(t);
      expect(VISIBLE_BOT_TYPES).not.toContain(t);
    }
    expect(botTypeLabel('rl-zero-soft10k')).toBe('Zero soft (10k)');
    expect(botTypeLabel('rl-zero-soft10k-search')).toBe('Zero soft (10k) + search (slower)');
  });

  it('ships an export of step 10000 shaped like rl-zero', () => {
    const soft = loadZeroWeights(join(ZERO, 'soft10k'));
    const zero = loadZeroWeights(ZERO);
    expect(soft.manifest.step).toBe(10000);
    expect(soft.manifest.source).toContain('soft-long');
    // Later research code records `action_space` (absent from rl-zero's
    // older export); the port implements only "candidates", the default.
    const { action_space: softSpace = 'candidates', ...softModel } = soft.manifest
      .model_config as Record<string, unknown>;
    const { action_space: zeroSpace = 'candidates', ...zeroModel } = zero.manifest
      .model_config as Record<string, unknown>;
    expect(softSpace).toBe('candidates');
    expect(zeroSpace).toBe('candidates');
    expect(softModel).toEqual(zeroModel);
    expect(soft.manifest.declare_config).toEqual(zero.manifest.declare_config);
    expect(soft.manifest.bury_config).toEqual(zero.manifest.bury_config);
    const shapes = (w: typeof soft) =>
      Object.fromEntries(Object.entries(w.manifest.tensors).map(([k, v]) => [k, v.shape]));
    expect(shapes(soft)).toEqual(shapes(zero));
  });

  it('plays a whole hand at a live table without a refused move', () => {
    type Event = Parameters<typeof applyEvent>[1];
    const toEvent = (a: BotAction, seat: Seat): Event | null => {
      switch (a.kind) {
        case 'declare':
          return { kind: 'declare', seat, cards: a.cards };
        case 'pick_up_kitty':
          return { kind: 'pick_up_kitty', seat };
        case 'replace_kitty':
          return { kind: 'replace_kitty', seat, cards: a.cards };
        case 'play_cards':
          return { kind: 'play_cards', seat, cards: a.cards };
        case 'wait':
          return null;
      }
    };
    const apply = (s: GameState, ev: Event): GameState => {
      const r = applyEvent(s, ev);
      if (!r.ok) throw new Error(`engine refused ${JSON.stringify(ev).slice(0, 160)}: ${r.error}`);
      return r.state;
    };
    const ask = (s: GameState, seat: Seat) => toEvent(pickBotAction(s, seat, 'rl-zero-soft10k'), seat);

    let state = createGame({ ...defaultV1Config(), incrementalDeal: true });
    state = apply(state, { kind: 'start_hand', seed: 4321 });
    const total = state.config.numDecks * 54 - state.config.kittySize;
    for (let dealt = 0; dealt < total; dealt++) {
      state = apply(state, { kind: 'reveal_card', seat: (dealt % 4) as Seat });
      for (let s = 0; s < 4; s++) {
        const ev = ask(state, s as Seat);
        if (ev === null) continue;
        const r = applyEvent(state, ev);
        if (r.ok) state = r.state;
      }
    }
    state = apply(state, { kind: 'finish_dealing' });
    for (let quiet = 0, s = 0; quiet < 4; s = (s + 1) % 4) {
      const ev = ask(state, s as Seat);
      const r = ev === null ? null : applyEvent(state, ev);
      if (r !== null && r.ok) {
        state = r.state;
        quiet = 0;
      } else quiet += 1;
    }
    state = apply(state, { kind: 'release_lockout', seed: 99 });
    let tricks = 0;
    for (let guard = 0; state.phase !== 'between_hands' && state.phase !== 'game_over'; guard++) {
      if (guard > 2000) throw new Error(`stalled in ${state.phase}`);
      if (state.phase === 'trick_review') {
        state = apply(state, { kind: 'advance_trick' });
        tricks += 1;
        continue;
      }
      let acted = false;
      for (let s = 0; s < 4 && !acted; s++) {
        const ev = ask(state, s as Seat);
        if (ev === null) continue;
        state = apply(state, ev);
        acted = true;
      }
      if (!acted) throw new Error(`no seat acts in ${state.phase}`);
    }
    expect(tricks).toBeGreaterThan(0);
  }, 120_000);
});
