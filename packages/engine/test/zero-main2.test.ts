// rl-zero-main2: the zero agent with the weights in src/rl/zero/main2-3k
// (research run main2, step 3000: the v8 networks, 256 wide with 4 heads,
// trained on four GPUs). The full-size parity checks against PyTorch are
// research/src/zeroParity.ts and zeroPrePlayParity.ts with --weights
// pointing there; this keeps the shipped export loadable, sized as v8,
// and playing whole hands. Policy only: there is no searched variant.
//
// The same run's earlier milestones ship as their own weaker bots
// (rl-zero-main2-<step>, weights in src/rl/zero/main2-<step>): the same
// networks and code, so the same checks apply to each.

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
  type BotType,
  type GameState,
  type Seat,
} from '../src';
import '../src/rl/zero/register';
import { loadZeroWeights } from '../src/rl/zero/weights';

const ZERO = join(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'rl', 'zero');

// A whole hand at a live table (incremental deal, every seat asked at
// every reveal), all four seats played by `type`; throws on a move the
// engine refuses. Returns the number of tricks played.
function playLiveHand(type: BotType): number {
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
  const ask = (s: GameState, seat: Seat) => toEvent(pickBotAction(s, seat, type), seat);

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
  return tricks;
}

describe('rl-zero-main2', () => {
  it('is a listed bot type, offered in the lobby, with its own label', () => {
    expect(BOT_TYPES).toContain('rl-zero-main2');
    expect(VISIBLE_BOT_TYPES).toContain('rl-zero-main2');
    expect(botTypeLabel('rl-zero-main2')).toBe('Zero main2 (3k)');
  });

  it('ships an export of main2 step 3000 with the v8 sizes', () => {
    const main2 = loadZeroWeights(join(ZERO, 'main2-3k'));
    const zero = loadZeroWeights(ZERO);
    expect(main2.manifest.step).toBe(3000);
    expect(main2.manifest.source).toContain('main2');
    const model = main2.manifest.model_config as Record<string, unknown>;
    expect(model.action_space ?? 'candidates').toBe('candidates');
    expect(model).toMatchObject({ d_model: 256, n_heads: 4, d_ff: 768, ffn: 'gelu' });
    // v8 keeps v5's declaration and burial networks.
    expect(main2.manifest.declare_config).toEqual(zero.manifest.declare_config);
    expect(main2.manifest.bury_config).toEqual(zero.manifest.bury_config);
  });

  it('plays a whole hand at a live table without a refused move', () => {
    expect(playLiveHand('rl-zero-main2')).toBeGreaterThan(0);
  }, 120_000);
});

// Earlier milestones of the same run: [bot type, step, label].
const EARLIER: ReadonlyArray<readonly [BotType, number, string]> = [
  ['rl-zero-main2-500', 500, 'Zero main2 (500)'],
];

describe.each(EARLIER)('%s', (type, step, label) => {
  it('is a listed bot type with its own label, not yet offered in the lobby', () => {
    expect(BOT_TYPES).toContain(type);
    expect(VISIBLE_BOT_TYPES).not.toContain(type);
    expect(botTypeLabel(type)).toBe(label);
  });

  it(`ships an export of main2 step ${step}, the same networks as step 3000`, () => {
    const early = loadZeroWeights(join(ZERO, `main2-${step}`));
    const main2 = loadZeroWeights(join(ZERO, 'main2-3k'));
    expect(early.manifest.step).toBe(step);
    expect(early.manifest.source).toMatch(/\/main2\/milestones\//);
    expect(early.manifest.model_config).toEqual(main2.manifest.model_config);
    expect(early.manifest.declare_config).toEqual(main2.manifest.declare_config);
    expect(early.manifest.bury_config).toEqual(main2.manifest.bury_config);
    expect(early.manifest.elements).toBe(main2.manifest.elements);
  });

  it('plays a whole hand at a live table without a refused move', () => {
    expect(playLiveHand(type)).toBeGreaterThan(0);
  }, 120_000);
});

// main2's branch from step 3000 without search labels (research run
// main2-nolabels), at step 5000: the same networks, offered in the lobby.
describe('rl-zero-main2-nolabel-5k', () => {
  it('is a listed bot type, offered in the lobby, with its own label', () => {
    expect(BOT_TYPES).toContain('rl-zero-main2-nolabel-5k');
    expect(VISIBLE_BOT_TYPES).toContain('rl-zero-main2-nolabel-5k');
    expect(botTypeLabel('rl-zero-main2-nolabel-5k')).toBe('Zero main2 no-label (5k)');
  });

  it('ships an export of main2-nolabels step 5000, the same networks as main2', () => {
    const branch = loadZeroWeights(join(ZERO, 'main2-nolabel-5k'));
    const main2 = loadZeroWeights(join(ZERO, 'main2-3k'));
    expect(branch.manifest.step).toBe(5000);
    expect(branch.manifest.source).toMatch(/\/main2-nolabels\/milestones\//);
    expect(branch.manifest.model_config).toEqual(main2.manifest.model_config);
    expect(branch.manifest.declare_config).toEqual(main2.manifest.declare_config);
    expect(branch.manifest.bury_config).toEqual(main2.manifest.bury_config);
    expect(branch.manifest.elements).toBe(main2.manifest.elements);
  });

  it('plays a whole hand at a live table without a refused move', () => {
    expect(playLiveHand('rl-zero-main2-nolabel-5k')).toBeGreaterThan(0);
  }, 120_000);
});
