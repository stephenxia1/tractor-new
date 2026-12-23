import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { applyEvent, pickBotAction, runHand, type BotType, type GameState, type Seat } from '@tractor/engine';
import { inlineRunner, laneFor, threadRunner, type BotRunner } from '../src/botThreads';

// States where a seat had to play a card, from a few swift self-play hands.
function playStates(n: number): Array<{ game: GameState; seat: Seat }> {
  const out: Array<{ game: GameState; seat: Seat }> = [];
  for (let h = 0; out.length < n && h < 10; h++) {
    const agent = (s: GameState, seat: Seat) => {
      const a = pickBotAction(s, seat, 'swift');
      if (a.kind === 'play_cards' && (s.currentHand?.tricks.length ?? 0) % 3 === 1) out.push({ game: s, seat });
      return a;
    };
    runHand({ agents: [agent, agent, agent, agent], seed: 500 + h });
  }
  return out.slice(0, n);
}

const legal = (game: GameState, seat: Seat, cards: ReadonlyArray<unknown>): boolean =>
  applyEvent(game, { kind: 'play_cards', seat, cards: cards as never }).ok;

describe('laneFor', () => {
  it('sends the search bots to the slow lane and the rest to the fast one', () => {
    const slow: BotType[] = ['smart-v18', 'smart-v35', 'smart-v36', 'rl-zero-search', 'rl-zero-soft10k-search'];
    const fast: BotType[] = ['swift', 'scout', 'rl-zero-main2', 'rl-zero-main2-500', 'rl-zero-main2-nolabel-5k', 'rl-v2', 'random', 'lowball'];
    for (const t of slow) expect(laneFor(t)).toBe('slow');
    for (const t of fast) expect(laneFor(t)).toBe('fast');
  });
});

describe('threadRunner', () => {
  let runner: BotRunner;
  const states = playStates(12);

  beforeAll(async () => {
    runner = threadRunner({ fast: 1, slow: 1 });
    // Warm both lanes (each thread loads the engine on start).
    await Promise.all([
      runner.decide({ ...states[0]!, botType: 'swift' }),
      runner.decide({ ...states[0]!, botType: 'smart-v35' }),
    ]);
  }, 60_000);
  afterAll(async () => {
    await runner.close();
  });

  it('answers as the bot does on the main thread', async () => {
    const inline = inlineRunner();
    for (const st of states) {
      const [a, b] = await Promise.all([
        runner.decide({ ...st, botType: 'swift' }),
        inline.decide({ ...st, botType: 'swift' }),
      ]);
      expect(a.action).toEqual(b.action);
    }
  }, 60_000);

  it('plays legal moves for search and neural bots too', async () => {
    for (const botType of ['smart-v36', 'rl-zero-main2', 'scout'] as BotType[]) {
      for (const st of states.slice(0, 4)) {
        const { action } = await runner.decide({ ...st, botType });
        expect(action.kind).toBe('play_cards');
        if (action.kind === 'play_cards') expect(legal(st.game, st.seat, action.cards)).toBe(true);
      }
    }
  }, 120_000);

  it("a slow bot's search never holds up a fast bot", async () => {
    const done: string[] = [];
    const slow = states.slice(0, 4).map((st, i) =>
      runner.decide({ ...st, botType: 'smart-v36' }).then(() => done.push(`slow${i}`)),
    );
    // Asked after all four searches were queued, answered before any.
    const fast = runner.decide({ ...states[5]!, botType: 'swift' }).then(() => done.push('fast'));
    await Promise.all([...slow, fast]);
    expect(done[0]).toBe('fast');
  }, 120_000);
});
