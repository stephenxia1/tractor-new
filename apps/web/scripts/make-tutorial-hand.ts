// Builds the tutorial's scripted hand (apps/web/lib/tutorial/hand.ts):
//
//   npx tsx apps/web/scripts/make-tutorial-hand.ts
//
// The first four tricks are designed, one lesson each (follow suit, trump
// in, a pair, a tractor); the deal around them is filled at random under
// the constraints that make those plays forced or sensible; the rest of the
// hand is played by bots, all four seats, and frozen. Seeds are tried until
// the hand ends the way the tutorial tells it: you win the last trick (so
// the kitty bonus is yours) and your team scores 120-155 (one level up).
// tutorial.test.ts replays the result through the engine.
import { writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  applyEvent,
  buildDeck,
  cardKey,
  createGame,
  defaultV1Config,
  isTrump,
  mulberry32,
  nextToPlay,
  pickBotAction,
  shuffle,
  type Card,
  type GameEvent,
  type GameState,
  type TrumpContext,
} from '@tractor/engine';
import { codeOf, fromCode, toCode } from '../lib/tutorial/cards';

const YOU = 0;
const BEN = 1;
const PARTNER = 2;
const CAL = 3;
const TRUMP: TrumpContext = { trumpRank: '2', trumpSuit: 'hearts' };

// Cards each seat must hold for the designed tricks.
const DESIGNED: Record<number, string[]> = {
  [YOU]: ['6♣', 'A♠', 'A♠', '7♦', '7♦', '8♦', '8♦', '3♥'],
  [BEN]: ['10♣', '5♣', '3♠', '9♠', '9♦', '9♦', 'J♦', 'Q♦'],
  [PARTNER]: ['4♣', '10♣', 'K♠', '10♠', '5♦', '10♦', '3♦', '4♦'],
  [CAL]: ['A♣', 'K♣', '4♠', '6♠', 'A♦', 'K♦', '6♦', '3♦', '2♥'],
};
// Non-trump suits a seat may hold no more of than designed (so its plays
// in those suits are forced).
const CLOSED: Record<number, string[]> = {
  [YOU]: ['clubs'],
  [BEN]: ['clubs', 'diamonds'],
  [PARTNER]: ['diamonds'],
  [CAL]: ['diamonds'],
};
// The designed tricks: [leader, plays by seat].
const TRICKS: Array<Record<number, string[]>> = [
  { [CAL]: ['A♣'], [YOU]: ['6♣'], [BEN]: ['10♣'], [PARTNER]: ['4♣'] },
  { [CAL]: ['K♣'], [YOU]: ['3♥'], [BEN]: ['5♣'], [PARTNER]: ['10♣'] },
  { [YOU]: ['A♠', 'A♠'], [BEN]: ['3♠', '9♠'], [PARTNER]: ['K♠', '10♠'], [CAL]: ['4♠', '6♠'] },
  { [YOU]: ['7♦', '7♦', '8♦', '8♦'], [BEN]: ['9♦', '9♦', 'J♦', 'Q♦'], [PARTNER]: ['5♦', '10♦', '3♦', '4♦'], [CAL]: ['A♦', 'K♦', '6♦', '3♦'] },
];

type Ev = { k: 'declare' | 'release' | 'pickup' | 'bury' | 'play' | 'advance'; s?: number; c?: string[] };

const suitOf = (c: Card): string => (isTrump(c, TRUMP) ? 'trump' : c.kind === 'standard' ? c.suit : 'trump');

function deal(seed: number): { hands: Card[][]; kitty: Card[] } | null {
  const rng = mulberry32(seed);
  // Every physical card once; take the designed ones out by code.
  let pool = buildDeck(2);
  const hands: Card[][] = [[], [], [], []];
  for (const [seat, codes] of Object.entries(DESIGNED)) {
    for (const code of codes) {
      const i = pool.findIndex((c) => codeOf(c) === code);
      if (i < 0) throw new Error(`designed card used three times: ${code}`);
      hands[Number(seat)]!.push(pool[i]!);
      pool = [...pool.slice(0, i), ...pool.slice(i + 1)];
    }
  }
  const kitty: Card[] = [];
  for (const c of shuffle(pool, rng)) {
    const seats = [0, 1, 2, 3].filter((s) => hands[s]!.length < 25 && !CLOSED[s]!.includes(suitOf(c)));
    if (seats.length === 0) {
      if (kitty.length >= 8) return null;
      kitty.push(c);
      continue;
    }
    // Into the kitty now and then, so it is not just the leftovers.
    if (kitty.length < 8 && rng() < 8 / 108) {
      kitty.push(c);
      continue;
    }
    hands[seats[Math.floor(rng() * seats.length)]!]!.push(c);
  }
  if (kitty.length !== 8 || hands.some((h) => h.length !== 25)) return null;
  // No pairs where the designed plays assume none: Ben's, Partner's and
  // Cal's spades (they follow your pair of aces with two singles), and no
  // pair of 2s or jokers for you (you could then override Cal's
  // declaration, which the tutorial leaves out).
  const hasPair = (h: Card[], f: (c: Card) => boolean): boolean => {
    const keys = h.filter(f).map(cardKey);
    return new Set(keys).size < keys.length;
  };
  const spade = (c: Card): boolean => suitOf(c) === 'spades';
  if ([BEN, PARTNER, CAL].some((s) => hasPair(hands[s]!, spade))) return null;
  if (hasPair(hands[YOU]!, (c) => c.kind === 'joker' || c.rank === '2')) return null;
  return { hands, kitty };
}

function play(seed: number): { hands: string[][]; kitty: string[]; events: Ev[]; points: number } | null {
  const d = deal(seed);
  if (d === null) return null;
  let s: GameState = createGame(defaultV1Config());
  const step = (e: GameEvent): boolean => {
    const r = applyEvent(s, e);
    if (!r.ok) return false;
    s = r.state;
    return true;
  };
  step({ kind: 'start_hand', seed: 1 });
  const ch = s.currentHand!;
  s = {
    ...s,
    currentHand: {
      ...ch,
      hands: { 0: d.hands[0]!, 1: d.hands[1]!, 2: d.hands[2]!, 3: d.hands[3]! },
      cardsDealtBySeat: { 0: 25, 1: 25, 2: 25, 3: 25 },
      kitty: d.kitty,
    },
  };
  const events: Ev[] = [];
  const pick = (seat: number, codes: string[]): Card[] => {
    const hand = [...s.currentHand!.hands[seat]!];
    return codes.map((code) => {
      const i = hand.findIndex((c) => codeOf(c) === code);
      if (i < 0) throw new Error(`seat ${seat} has no ${code}`);
      return hand.splice(i, 1)[0]!;
    });
  };
  const two = pick(CAL, ['2♥']);
  if (!step({ kind: 'declare', seat: CAL, cards: two })) return null;
  events.push({ k: 'declare', s: CAL, c: two.map(toCode) });
  if (!step({ kind: 'release_lockout' })) return null;
  events.push({ k: 'release' });
  if (!step({ kind: 'pick_up_kitty', seat: CAL })) return null;
  events.push({ k: 'pickup', s: CAL });
  // Cal buries the kitty as dealt.
  if (!step({ kind: 'replace_kitty', seat: CAL, cards: d.kitty })) return null;
  events.push({ k: 'bury', s: CAL, c: d.kitty.map(toCode) });

  const playOne = (seat: number, cards: ReadonlyArray<Card>): boolean => {
    if (!step({ kind: 'play_cards', seat, cards })) return false;
    events.push({ k: 'play', s: seat, c: cards.map(toCode) });
    if (s.phase === 'trick_review') {
      if (!step({ kind: 'advance_trick' })) return false;
      events.push({ k: 'advance' });
    }
    return true;
  };
  for (const t of TRICKS) {
    for (let i = 0; i < 4; i++) {
      const seat = nextToPlay(s)!;
      const codes = t[seat];
      if (codes === undefined || !playOne(seat, pick(seat, codes))) return null;
    }
  }
  // The rest: bots, every seat.
  while (s.phase === 'play') {
    const seat = nextToPlay(s)!;
    const a = pickBotAction(s, seat, 'smart-v35');
    if (a.kind !== 'play_cards' || !playOne(seat, a.cards)) return null;
  }
  const done = s.currentHand!;
  const last = done.tricks[done.tricks.length - 1]!;
  if (last.winner !== YOU) return null;
  const points = done.attackerPoints;
  if (points < 120 || points >= 160) return null;
  const kittyPoints = d.kitty.reduce((a, c) => a + (c.kind === 'standard' ? (c.rank === '5' ? 5 : c.rank === '10' || c.rank === 'K' ? 10 : 0) : 0), 0);
  if (kittyPoints < 10) return null;
  return { hands: d.hands.map((h) => h.map(toCode)), kitty: d.kitty.map(toCode), events, points };
}

for (let seed = 1; seed < 5000; seed++) {
  const r = play(seed);
  if (r === null) continue;
  const out = join(dirname(fileURLToPath(import.meta.url)), '..', 'lib', 'tutorial', 'hand.ts');
  writeFileSync(
    out,
    `// GENERATED by apps/web/scripts/make-tutorial-hand.ts (fill seed ${seed}): the
// tutorial's hand. Seats: 0 you, 1 Ben, 2 your partner, 3 Cal. Cards as
// 'rank+suit/deck' (lib/tutorial/cards.ts). The events replay the whole
// hand through the engine: Cal declares the 2♥ and buries the kitty as
// dealt, four designed tricks, then the bots' play to the end; your team
// finishes with ${r.points} points.
export type TutorialEvent = {
  readonly k: 'declare' | 'release' | 'pickup' | 'bury' | 'play' | 'advance';
  readonly s?: number;
  readonly c?: ReadonlyArray<string>;
};

export const HANDS: ReadonlyArray<ReadonlyArray<string>> = ${JSON.stringify(r.hands)};

export const KITTY: ReadonlyArray<string> = ${JSON.stringify(r.kitty)};

export const EVENTS: ReadonlyArray<TutorialEvent> = [
${r.events.map((e) => `  ${JSON.stringify(e)},`).join('\n')}
];

export const FINAL_POINTS = ${r.points};
`,
  );
  console.log(`seed ${seed}: ${r.events.length} events, attackers ${r.points} -> ${out}`);
  // Check the round trip of the card codes.
  if (fromCode(r.hands[0]![0]!).deckId === undefined) throw new Error('bad code');
  process.exit(0);
}
console.log('no seed worked');
process.exit(1);
