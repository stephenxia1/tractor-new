// Cards as short text for the tutorial's scripted hand: 'A♣', '10♦', 'SJ'
// (small joker), 'BJ' (big joker); with the deck they come from, 'A♣/1'
// (two decks, so every card exists twice).
import { NATURAL_RANKS, cardKey, type Card, type Suit } from '@tractor/engine';

const SUIT_OF: Record<string, Suit> = { '♠': 'spades', '♥': 'hearts', '♦': 'diamonds', '♣': 'clubs' };
const SYMBOL: Record<Suit, string> = { spades: '♠', hearts: '♥', diamonds: '♦', clubs: '♣' };

export function codeOf(c: Card): string {
  if (c.kind === 'joker') return c.rank === 'big' ? 'BJ' : 'SJ';
  return `${c.rank}${SYMBOL[c.suit]}`;
}

export function toCode(c: Card): string {
  return `${codeOf(c)}/${c.deckId}`;
}

export function fromCode(s: string): Card {
  const [code = '', deck = '0'] = s.split('/');
  const deckId = Number(deck);
  if (code === 'SJ') return { kind: 'joker', rank: 'small', deckId };
  if (code === 'BJ') return { kind: 'joker', rank: 'big', deckId };
  const suit = SUIT_OF[code.slice(-1)];
  const rank = NATURAL_RANKS.find((r) => r === code.slice(0, -1));
  if (suit === undefined || rank === undefined) throw new Error(`not a card: ${s}`);
  return { kind: 'standard', suit, rank, deckId };
}

// The same cards, whichever deck each came from.
export function sameCards(a: ReadonlyArray<Card>, b: ReadonlyArray<Card>): boolean {
  const key = (cs: ReadonlyArray<Card>): string => cs.map(cardKey).sort().join(',');
  return a.length === b.length && key(a) === key(b);
}
