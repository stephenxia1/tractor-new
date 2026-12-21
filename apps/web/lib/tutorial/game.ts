// The tutorial's hand, run through the real engine in the browser, and
// shown to the real table (RoomScreen) the way the game server shows a
// room to a player: a redacted room view plus the player's own cards.
import {
  applyEvent,
  createGame,
  defaultV1Config,
  pointsForCard,
  type GameEvent,
  type GameState,
  type Seat,
} from '@tractor/engine';
import type { GameStateView, HandStateView, RoomView, SeatInfo } from '@tractor/protocol';
import type { WsState } from '../ws';
import { fromCode } from './cards';
import { EVENTS, HANDS, KITTY, type TutorialEvent } from './hand';

export const YOU = 0;
export const NAMES = ['You', 'Ben', 'Partner', 'Cal'] as const;
export const CLIENT_ID = 'tutorial-you';

// The hand as dealt: the engine starts a hand, then the scripted cards
// replace the random ones.
export function initialGame(): GameState {
  const started = applyEvent(createGame(defaultV1Config()), { kind: 'start_hand', seed: 1 });
  if (!started.ok) throw new Error(started.error);
  const s = started.state;
  const hands: Record<Seat, ReturnType<typeof fromCode>[]> = {};
  const dealt: Record<Seat, number> = {};
  HANDS.forEach((h, seat) => {
    hands[seat] = h.map(fromCode);
    dealt[seat] = h.length;
  });
  return {
    ...s,
    currentHand: { ...s.currentHand!, hands, cardsDealtBySeat: dealt, kitty: KITTY.map(fromCode) },
  };
}

export function engineEvent(e: TutorialEvent): GameEvent {
  const cards = (e.c ?? []).map(fromCode);
  switch (e.k) {
    case 'declare':
      return { kind: 'declare', seat: e.s!, cards };
    case 'release':
      return { kind: 'release_lockout' };
    case 'pickup':
      return { kind: 'pick_up_kitty', seat: e.s! };
    case 'bury':
      return { kind: 'replace_kitty', seat: e.s!, cards };
    case 'play':
      return { kind: 'play_cards', seat: e.s!, cards };
    case 'advance':
      return { kind: 'advance_trick' };
  }
}

export function step(s: GameState, e: TutorialEvent): GameState {
  const r = applyEvent(s, engineEvent(e));
  if (!r.ok) throw new Error(`tutorial event ${JSON.stringify(e)}: ${r.error}`);
  return r.state;
}

// The game after the first `n` events.
export function replay(n: number): GameState {
  let s = initialGame();
  for (const e of EVENTS.slice(0, n)) s = step(s, e);
  return s;
}

// As apps/ws/src/rooms.ts redactGameState: no one's cards, only counts.
function redact(game: GameState): GameStateView {
  const ch = game.currentHand;
  if (ch === null) return { ...game, currentHand: null };
  const handSizes: Record<Seat, number> = {};
  for (const [seat, cards] of Object.entries(ch.hands)) handSizes[Number(seat)] = cards.length;
  const view: HandStateView = {
    handNumber: ch.handNumber,
    trumpRank: ch.trumpRank,
    trumpSuit: ch.trumpSuit,
    trumpFinalized: ch.trumpFinalized,
    landlord: ch.landlord,
    handSizes,
    kittySize: ch.kitty.length,
    standingDeclaration: ch.standingDeclaration,
    tricks: ch.tricks,
    currentTrick: ch.currentTrick,
    attackerPoints: ch.attackerPoints,
  };
  if (game.phase === 'between_hands' || game.phase === 'game_over') {
    return { ...game, currentHand: { ...view, kittyCards: [...ch.kitty] } };
  }
  return { ...game, currentHand: view };
}

export function wsState(game: GameState): WsState {
  const seats: SeatInfo[] = NAMES.map((name, seat) => ({
    seat,
    occupant: { clientId: seat === YOU ? CLIENT_ID : `tutorial-${seat}`, nickname: name, connected: true },
    isBot: false,
  }));
  const room: RoomView = { roomCode: 'tutorial', seats, gameState: redact(game), log: [] };
  const cards = game.currentHand?.hands[YOU] ?? [];
  return {
    clientId: CLIENT_ID,
    room,
    priv: { seat: YOU, cards: [...cards] },
    spectateHands: null,
    errors: [],
    connected: true,
    ranked: null,
  };
}

export const KITTY_POINTS = KITTY.map(fromCode).reduce((a, c) => a + pointsForCard(c), 0);
