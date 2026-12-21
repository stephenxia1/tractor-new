'use client';
// Runs the tutorial: the scripted hand's state, the beat it is at, and the
// `send` the table uses (only the play the script expects, or the Next
// trick it waits for, gets through; anything else gets a hint).
import { useCallback, useEffect, useMemo, useReducer } from 'react';
import { cardKey, type Card, type GameState } from '@tractor/engine';
import type { ClientMessage } from '@tractor/protocol';
import type { WsState } from '../ws';
import { fromCode, sameCards } from './cards';
import { initialGame, step, wsState } from './game';
import { EVENTS } from './hand';
import { BEATS, type Beat } from './script';

type S = {
  readonly game: GameState;
  readonly beat: number;
  // The next scripted event, and how many of an 'auto' beat's are done.
  readonly cursor: number;
  readonly done: number;
  // Shown after a play the script does not expect.
  readonly hint: string | null;
};

type A =
  | { readonly type: 'auto' }
  | { readonly type: 'next' }
  | { readonly type: 'play'; readonly cards: ReadonlyArray<Card> }
  | { readonly type: 'advance' }
  | { readonly type: 'restart' }
  | { readonly type: 'jump'; readonly beat: number };

const start = (): S => ({ game: initialGame(), beat: 0, cursor: 0, done: 0, hint: null });

// The tutorial as it stands when beat `n` begins (the page's #beat-N, for
// checking a step without playing up to it).
export function at(n: number): S {
  let s = start();
  for (const b of BEATS.slice(0, n)) {
    const count = b.kind === 'auto' ? b.count : b.kind === 'you' || b.kind === 'advance' ? 1 : 0;
    for (let i = 0; i < count; i++) s = { ...s, game: step(s.game, EVENTS[s.cursor]!), cursor: s.cursor + 1 };
    s = { ...s, beat: s.beat + 1 };
  }
  return s;
}

function reducer(s: S, a: A): S {
  const b = BEATS[s.beat];
  if (a.type === 'restart') return start();
  if (a.type === 'jump') return at(Math.max(0, Math.min(a.beat, BEATS.length - 1)));
  if (b === undefined) return s;
  const apply = (): S => ({ ...s, game: step(s.game, EVENTS[s.cursor]!), cursor: s.cursor + 1 });
  switch (a.type) {
    case 'auto': {
      if (b.kind !== 'auto') return s;
      const t = apply();
      return t.done + 1 >= b.count ? { ...t, beat: s.beat + 1, done: 0 } : { ...t, done: t.done + 1 };
    }
    case 'next':
      return b.kind === 'say' ? { ...s, beat: s.beat + 1 } : s;
    case 'play': {
      if (b.kind !== 'you') return s;
      const expected = (EVENTS[s.cursor]!.c ?? []).map(fromCode);
      if (!sameCards(a.cards, expected)) return { ...s, hint: b.hint };
      return { ...apply(), beat: s.beat + 1, hint: null };
    }
    case 'advance':
      return b.kind === 'advance' ? { ...apply(), beat: s.beat + 1 } : s;
  }
}

export function useTutorial(): {
  ws: WsState;
  send: (msg: ClientMessage) => void;
  beat: Beat | undefined;
  beatIndex: number;
  // The cards your current play should be (to mark in your hand).
  expected: ReadonlyArray<Card>;
  hint: string | null;
  next: () => void;
  restart: () => void;
} {
  const [s, dispatch] = useReducer(reducer, undefined, start);
  const beat = BEATS[s.beat];

  useEffect(() => {
    const m = /^#beat-(\d+)$/.exec(window.location.hash);
    if (m !== null) dispatch({ type: 'jump', beat: Number(m[1]) });
  }, []);

  useEffect(() => {
    if (beat?.kind !== 'auto') return;
    const t = setTimeout(() => dispatch({ type: 'auto' }), beat.pace);
    return () => clearTimeout(t);
  }, [beat, s.done]);

  const send = useCallback((msg: ClientMessage) => {
    if (msg.kind === 'play_cards') dispatch({ type: 'play', cards: msg.cards });
    if (msg.kind === 'advance_trick') dispatch({ type: 'advance' });
  }, []);

  const ws = useMemo(() => wsState(s.game), [s.game]);
  const expected = useMemo(
    () => (beat?.kind === 'you' ? (EVENTS[s.cursor]!.c ?? []).map(fromCode) : []),
    [beat, s.cursor],
  );

  return {
    ws,
    send,
    beat,
    beatIndex: s.beat,
    expected,
    hint: s.hint,
    next: () => dispatch({ type: 'next' }),
    restart: () => dispatch({ type: 'restart' }),
  };
}

// Whether `selected` is part of the play `expected` (as many copies of
// each card as it has).
export function partOf(selected: ReadonlyArray<Card>, expected: ReadonlyArray<Card>): boolean {
  const left = expected.map(cardKey);
  for (const c of selected) {
    const i = left.indexOf(cardKey(c));
    if (i < 0) return false;
    left.splice(i, 1);
  }
  return true;
}
