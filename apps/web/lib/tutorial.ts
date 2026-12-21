// The tutorial (2026-12-21): the basic rules, one idea a step, told
// through one scripted hand seen from your seat. The tricks are checked
// against the engine in tutorial.test.ts (legal plays, winners, points),
// so the story cannot teach a rule the game does not play by.
import { NATURAL_RANKS, type Card, type Suit, type TrumpContext } from '@tractor/engine';

// The four players, in the order they play (clockwise, starting from you).
export type Who = 'you' | 'left' | 'partner' | 'right';
export const PLAY_ORDER: ReadonlyArray<Who> = ['you', 'left', 'partner', 'right'];
export const NAME: Record<Who, string> = {
  you: 'You',
  left: 'Left',
  partner: 'Partner',
  right: 'Right',
};
export const ON_YOUR_TEAM: Record<Who, boolean> = {
  you: true,
  left: false,
  partner: true,
  right: false,
};

// This hand: everyone is at level 2, Right shows the 2♥, so 2s and hearts
// (and the jokers) are trump.
export const TRUMP: TrumpContext = { trumpRank: '2', trumpSuit: 'hearts' };
export const DECKS = 2;

// Cards are written as on the card: 'A♠', '10♦', 'SJ' (small joker), 'BJ'
// (big joker).
const SUIT_OF: Record<string, Suit> = { '♠': 'spades', '♥': 'hearts', '♦': 'diamonds', '♣': 'clubs' };

export function parseCard(code: string, deckId = 0): Card {
  if (code === 'SJ') return { kind: 'joker', rank: 'small', deckId };
  if (code === 'BJ') return { kind: 'joker', rank: 'big', deckId };
  const suit = SUIT_OF[code.slice(-1)];
  const rank = NATURAL_RANKS.find((r) => r === code.slice(0, -1));
  if (suit === undefined || rank === undefined) throw new Error(`not a card: ${code}`);
  return { kind: 'standard', suit, rank, deckId };
}

// A group of cards; a repeated card gets the second deck's copy, so a pair
// is two different physical cards.
export function parseCards(codes: ReadonlyArray<string>): Card[] {
  const seen = new Map<string, number>();
  return codes.map((c) => {
    const n = seen.get(c) ?? 0;
    seen.set(c, n + 1);
    return parseCard(c, n);
  });
}

export type Trick = {
  readonly leader: Who;
  // What each player played, by name; shown in play order from the leader.
  readonly plays: Readonly<Record<Who, ReadonlyArray<string>>>;
  readonly winner: Who;
  // Your team's points after this trick.
  readonly score: number;
};

// The players in the order they played to a trick.
export function playOrderFrom(leader: Who): Who[] {
  const i = PLAY_ORDER.indexOf(leader);
  return [...PLAY_ORDER.slice(i), ...PLAY_ORDER.slice(0, i)];
}

// Some of your 25 cards, sorted as the game sorts them (trumps last).
export const YOUR_HAND: ReadonlyArray<string> = ['A♠', 'K♠', '6♣', '7♦', '7♦', '8♦', '8♦', '6♥', '6♥', '2♣', 'SJ'];

export const TRICK_1: Trick = {
  leader: 'right',
  plays: { right: ['A♣'], you: ['6♣'], left: ['10♣'], partner: ['4♣'] },
  winner: 'right',
  score: 0,
};
export const TRICK_2: Trick = {
  leader: 'right',
  plays: { right: ['Q♣', 'Q♣'], you: ['6♥', '6♥'], left: ['K♣', '5♣'], partner: ['3♣', '8♣'] },
  winner: 'you',
  score: 15,
};
export const TRICK_3: Trick = {
  leader: 'you',
  plays: {
    you: ['7♦', '7♦', '8♦', '8♦'],
    left: ['3♦', '4♦', '9♦', '9♦'],
    partner: ['5♦', '10♦', 'J♦', 'K♦'],
    right: ['6♦', '6♦', 'Q♦', 'A♦'],
  },
  winner: 'you',
  score: 40,
};
// Many tricks later, your team has 95 points going into the last trick.
export const BEFORE_LAST = 95;
export const LAST_TRICK: Trick = {
  leader: 'you',
  plays: { you: ['SJ'], left: ['9♥'], partner: ['10♠'], right: ['7♥'] },
  winner: 'you',
  score: 105,
};
export const KITTY: ReadonlyArray<string> = ['3♠', '4♠', '5♠', 'J♠', '7♣', '9♣', '10♣', 'Q♦'];
export const KITTY_POINTS = 15;
export const FINAL_SCORE = 135;

// Your cards still in hand before each trick you play to.
export function handBefore(trick: Trick): string[] {
  const order = [TRICK_1, TRICK_2, TRICK_3, LAST_TRICK];
  const left = [...YOUR_HAND];
  for (const t of order) {
    if (t === trick) return left;
    for (const c of t.plays.you) left.splice(left.indexOf(c), 1);
  }
  return left;
}

// What a step shows under its text.
export type Visual =
  | { readonly kind: 'seats' }
  | {
      readonly kind: 'cards';
      readonly groups: ReadonlyArray<{ readonly label: string; readonly cards: ReadonlyArray<string>; readonly highlight?: ReadonlyArray<string> }>;
      readonly trump?: boolean;
    }
  | { readonly kind: 'backs'; readonly count: number; readonly label: string }
  | { readonly kind: 'hand'; readonly cards: ReadonlyArray<string>; readonly highlight?: ReadonlyArray<string> }
  | { readonly kind: 'lead'; readonly trick: Trick; readonly highlight: ReadonlyArray<string> }
  | { readonly kind: 'trick'; readonly trick: Trick }
  | { readonly kind: 'score'; readonly points: number }
  | { readonly kind: 'levels'; readonly points: number };

export type Step = {
  readonly title: string;
  // Short paragraphs. Card names (A♣, 2♥) are drawn in their suit's colour.
  readonly text: ReadonlyArray<string>;
  readonly visual?: Visual;
};

export const STEPS: ReadonlyArray<Step> = [
  {
    title: 'Welcome to Tractor',
    text: [
      'Tractor (升级, “level up”) is a card game for four players in two teams.',
      'You and your partner sit across from each other. The players on your left and right are your opponents.',
      'This tutorial walks through one hand, one step at a time.',
    ],
    visual: { kind: 'seats' },
  },
  {
    title: 'The cards',
    text: [
      'Two decks are shuffled together, so every card appears twice, and there are four jokers.',
      'Each player gets 25 cards. The last 8 cards are set aside face down. They are called the kitty.',
    ],
    visual: {
      kind: 'cards',
      groups: [
        { label: 'Every card twice', cards: ['A♠', 'A♠'] },
        { label: 'Small and big jokers', cards: ['SJ', 'SJ', 'BJ', 'BJ'] },
      ],
    },
  },
  {
    title: 'Points',
    text: [
      'Only three kinds of card are worth points: a 5 is worth 5, and a 10 or a King is worth 10.',
      'There are 200 points in all. The hand is a fight over them.',
    ],
    visual: {
      kind: 'cards',
      groups: [
        { label: '5 points', cards: ['5♣'] },
        { label: '10 points', cards: ['10♥'] },
        { label: '10 points', cards: ['K♠'] },
      ],
    },
  },
  {
    title: 'Trump',
    text: [
      'Each team has a level. Everyone starts at level 2, and in this hand every 2 is a trump.',
      'While the cards are dealt, a player can show a 2 to choose the trump suit. Right shows the 2♥, so hearts are trump.',
      'Right becomes the landlord: Right’s team defends this hand, and Right plays first.',
    ],
    visual: { kind: 'cards', groups: [{ label: 'Right shows', cards: ['2♥'] }], trump: true },
  },
  {
    title: 'Your goal',
    text: [
      'You and your partner are attacking. Your team needs 80 points or more to win the hand.',
      'Only points your team captures count. Right and Left are trying to keep you under 80.',
    ],
    visual: { kind: 'score', points: 0 },
  },
  {
    title: 'Which cards are trump',
    text: [
      'The trumps are all the hearts, all the 2s and the jokers. They are marked with a crown.',
      'Any trump beats any card of another suit. From highest to lowest:',
    ],
    visual: {
      kind: 'cards',
      groups: [
        { label: 'Big, then small joker', cards: ['BJ', 'SJ'] },
        { label: '2 of trump suit', cards: ['2♥'] },
        { label: 'Other 2s', cards: ['2♠'] },
        { label: 'Then hearts', cards: ['A♥', 'K♥', '3♥'] },
      ],
      trump: true,
    },
  },
  {
    title: 'The kitty',
    text: [
      'The landlord picks up the 8 kitty cards, then puts 8 cards back face down.',
      'The kitty matters at the very end: whoever wins the last trick gets it.',
    ],
    visual: { kind: 'backs', count: 8, label: 'The kitty' },
  },
  {
    title: 'Your hand',
    text: [
      'Here are some of your cards (a real hand has 25). Your trumps are sorted to the right.',
    ],
    visual: { kind: 'hand', cards: YOUR_HAND },
  },
  {
    title: 'Leading',
    text: [
      'A trick is one card play from each player. Whoever wins a trick leads the next one.',
      'You can lead one card, a pair of identical cards, or a tractor: two or more pairs in a row.',
    ],
    visual: {
      kind: 'cards',
      groups: [
        { label: 'One card', cards: ['A♠'] },
        { label: 'A pair', cards: ['6♥', '6♥'] },
        { label: 'A tractor', cards: ['7♦', '7♦', '8♦', '8♦'] },
      ],
      trump: true,
    },
  },
  {
    title: 'Follow suit',
    text: [
      'Right, the landlord, leads the A♣. Everyone must play a club if they have one.',
      'Your only club is the 6♣, so you must play it.',
    ],
    visual: { kind: 'lead', trick: TRICK_1, highlight: ['6♣'] },
  },
  {
    title: 'The highest card wins',
    text: [
      'Right’s A♣ is the highest club, so Right wins the trick.',
      'Left added the 10♣, but points the defenders win don’t count. Your team still has 0.',
    ],
    visual: { kind: 'trick', trick: TRICK_1 },
  },
  {
    title: 'Pairs',
    text: [
      'Right leads a pair: Q♣ Q♣. A pair can only be beaten by a higher pair.',
      'You have no clubs left, so you may play any two cards, including trumps.',
    ],
    visual: { kind: 'lead', trick: TRICK_2, highlight: ['6♥', '6♥'] },
  },
  {
    title: 'Trumps win',
    text: [
      'You play your pair of 6♥. A pair of trumps beats a pair of any other suit.',
      'Left had to play clubs, so the K♣ and 5♣ go to your team: 15 points.',
    ],
    visual: { kind: 'trick', trick: TRICK_2 },
  },
  {
    title: 'Tractors',
    text: [
      'You won, so you lead. You play a tractor: 7♦ 7♦ 8♦ 8♦. Only a higher tractor could beat it.',
      'No one has one. Your partner sees you winning and adds points: 5♦, 10♦ and K♦. Your team has 40.',
    ],
    visual: { kind: 'trick', trick: TRICK_3 },
  },
  {
    title: 'The last trick',
    text: [
      'Play goes on until all 25 tricks are done. Your team has 95 points going into the last one.',
      'You lead your small joker. Nobody has a higher trump, so you win, with Partner’s 10♠: 105 points.',
    ],
    visual: { kind: 'trick', trick: LAST_TRICK },
  },
  {
    title: 'The kitty’s points',
    text: [
      'Because your team won the last trick, it also wins the points in the kitty: 15.',
      'They count double when the last trick is won with one card (four times with a pair): 15 × 2 = 30.',
      'Your team finishes with 105 + 30 = 135 points.',
    ],
    visual: { kind: 'cards', groups: [{ label: 'The kitty: 5♠ and 10♣ are its points', cards: KITTY, highlight: ['5♠', '10♣'] }], trump: true },
  },
  {
    title: 'Levelling up',
    text: [
      'Your team scored 135, more than 80, so you win the hand. 120 to 155 points moves you up one level: from 2 to 3.',
      'If you had scored under 80, the defenders would have gone up instead.',
    ],
    visual: { kind: 'levels', points: FINAL_SCORE },
  },
  {
    title: 'Winning the game',
    text: [
      'Levels go from 2 up to Ace, and each hand’s trump rank is the defenders’ level.',
      'The first team to win a hand as defenders while at Ace wins the game.',
      'That’s all you need to start playing. The bots will wait for you.',
    ],
  },
];

// The level table (rules.md §8.3), in the points the attackers can score.
export const LEVEL_TABLE: ReadonlyArray<{ readonly range: string; readonly result: string; readonly from: number; readonly to: number }> = [
  { range: '0', result: 'Defenders go up 3 levels', from: 0, to: 0 },
  { range: '5 – 35', result: 'Defenders go up 2 levels', from: 5, to: 35 },
  { range: '40 – 75', result: 'Defenders go up 1 level', from: 40, to: 75 },
  { range: '80 – 115', result: 'Attackers win, no level change', from: 80, to: 115 },
  { range: '120 – 155', result: 'Attackers go up 1 level', from: 120, to: 155 },
  { range: '160 – 195', result: 'Attackers go up 2 levels', from: 160, to: 195 },
  { range: '200', result: 'Attackers go up 3 levels', from: 200, to: 200 },
];
