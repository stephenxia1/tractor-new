// The swift bot (src/bots/swift.ts) must play whole hands by the rules on
// its own -- declaring, burying and every lead and follow -- without the
// follow guard in pickBotAction ever having to repair one of its moves.

import { describe, expect, it } from 'vitest';
import {
  applyEvent,
  botFollowRepairs,
  createGame,
  defaultV1Config,
  pickBotAction,
  resetBotFollowRepairs,
  runHand,
  type BotType,
  type GameState,
} from '../src';
import { makeSwiftAgent } from '../src/bots/swift';

describe('swift bot', () => {
  it('plays complete legal hands at every seat and beside other bots', () => {
    resetBotFollowRepairs();
    const lineups: ReadonlyArray<ReadonlyArray<BotType>> = [
      ['swift', 'swift', 'swift', 'swift'],
      ['swift', 'smart', 'swift', 'smart'],
      ['lowball', 'swift', 'random', 'swift'],
    ];
    for (let seed = 1; seed <= 6; seed++) {
      for (const agents of lineups) {
        const { summary } = runHand({ agents, seed });
        expect(summary.tricksPlayed).toBeGreaterThan(0);
        expect(summary.attackerPoints).toBeGreaterThanOrEqual(0);
      }
    }
    expect(botFollowRepairs().get('swift') ?? 0).toBe(0);
  });

  it('plays legal moves unguarded (the agent function straight to the reducer)', () => {
    const agent = makeSwiftAgent();
    for (let seed = 11; seed <= 16; seed++) {
      // runHand throws if any move is refused by the reducer.
      const { summary } = runHand({ agents: [agent, agent, agent, agent], seed });
      expect(summary.tricksPlayed).toBeGreaterThan(0);
    }
  });

  it('plays a full game across several hands', () => {
    let state: GameState = createGame();
    for (let h = 0; h < 4 && state.phase !== 'game_over'; h++) {
      state = runHand({ agents: ['swift', 'swift', 'swift', 'swift'], seed: 100 + h, state }).state;
    }
    expect(state.handsCompleted).toBeGreaterThan(0);
  });

  it('declares while the cards are still being dealt', () => {
    const config = { ...defaultV1Config(), incrementalDeal: true };
    let declared = 0;
    for (let seed = 1; seed <= 10; seed++) {
      const start = applyEvent(createGame(config), { kind: 'start_hand', seed });
      if (!start.ok) throw new Error(start.error);
      let s = start.state;
      // Deal round-robin, asking every seat after each card.
      for (let round = 0; round < 25; round++) {
        for (let seat = 0; seat < 4; seat++) {
          const r = applyEvent(s, { kind: 'reveal_card', seat });
          if (!r.ok) throw new Error(r.error);
          s = r.state;
          for (let q = 0; q < 4; q++) {
            const a = pickBotAction(s, q, 'swift');
            if (a.kind === 'declare') {
              const d = applyEvent(s, { kind: 'declare', seat: q, cards: a.cards });
              expect(d.ok).toBe(true);
              if (d.ok) {
                s = d.state;
                declared++;
              }
            } else {
              expect(a.kind).toBe('wait');
            }
          }
        }
      }
    }
    expect(declared).toBeGreaterThan(0);
  });
});
