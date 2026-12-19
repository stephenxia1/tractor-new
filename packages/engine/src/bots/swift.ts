// Swift: a fast rule-based Tractor bot.
//
// No search of any kind -- no sampled worlds, no rollouts, no lookahead
// over hidden hands. Every decision reads the public record into card
// counts and scores a short list of moves with closed-form estimates:
//
// - **Card counting.** Which copies of each card this seat has not seen
//   (the full deck minus its own hand, everything played, and its own
//   burial when it is the landlord); which seat has shown a void in a
//   suit (it followed a lead with fewer cards of the led suit than the
//   lead had); which seat has shown it holds no pair in a suit (it
//   followed a pair-carrying lead without enough pairs); and which cards
//   a declarer still holds (cards shown face up when declaring stay in
//   that hand until played).
//
// - **Trick odds.** For each later seat in the trick, the chance it can
//   beat the play currently winning: a higher card, pair or tractor of
//   the led suit, or -- when it is (or may be) void there -- a trump
//   holding of the same shape. Each unseen card is treated as sitting in
//   a seat in proportion to that seat's hand size, among the seats not
//   known to be void in its suit (and the kitty, for a non-landlord).
//
// - **One score for every move.** A move is worth the chance this
//   seat's team takes the trick times the points it should hold (plus a
//   bonus for keeping the lead, and on the last trick the kitty at its
//   multiplier), minus what the cards spent would have been worth later:
//   boss cards, trumps, pairs, and point cards that could have gone to a
//   trick the team wins instead. Points are valued by how far they move
//   the expected level result across the 0/40/80/120/160/200 brackets,
//   so late in a hand points that cannot change the result count for
//   little and points at a bracket edge for a lot. Leads add the value of
//   drawing trumps when this seat is long in them and of making a void.
//
// Declaring picks the declaration whose trump suit this hand is longest
// and strongest in (while cards are still being dealt, a single waits
// for most of the hand); burial voids the cheapest short suits and keeps
// aces, pairs and point cards out of the kitty.
//
// The weights in SWIFT_PARAMS were set by duplicate-deal self-play A/Bs
// (research/src/swiftBench.ts ab); knobs at 0 tested neutral or worse.

import type { BotAction } from '../bot';
import { findNKinds, findTractors, chainPosition } from '../combos';
import { availableDeclarationsFor, type AvailableDeclaration } from '../declareEnum';
import { canonicalFollow, leadObligations, validateFollow, validateFollowThrow } from '../follow';
import { compareCards, effectiveSuit, isTrump, trumpTier } from '../ordering';
import { nextToPlay } from '../reducer';
import { pointsForCard } from '../scoring';
import { teamOf, type ActiveTrick, type GameState, type HandState, type Seat } from '../state';
import { decomposePlay, decomposedBeats, type ThrowDecomposition } from '../throws';
import { enumerateCandidates } from '../rl/v2/candidates';
import {
  NATURAL_RANKS,
  SUITS,
  type Card,
  type EffectiveSuit,
  type NaturalRank,
  type Suit,
  type TrumpContext,
} from '../types';

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------

export type SwiftParams = {
  // Value, in points, of winning the trick and so leading the next.
  readonly leadBonus: number;
  // Discount on a partner's chance to rescue a trick an opponent took
  // (the opponent's card is unknown and usually higher than ours).
  readonly partnerRescue: number;
  // The same, when the opponent's winning play is already on the table.
  readonly rescueKnown: number;
  // Future value of a non-trump card nothing unseen outranks.
  readonly bossCost: number;
  // Share of a point card's points counted as lost when it is spent on a
  // trick the other team takes (it could have gone to one ours takes).
  readonly pointHold: number;
  // Extra value of holding a pair (once per pair touched).
  readonly pairCost: number;
  // Extra value of a pair that is part of a tractor.
  readonly tractorCost: number;
  // Value of emptying a plain suit while holding trumps.
  readonly voidBonus: number;
  // Value per opponent trump drawn by a trump lead, scaled by how much
  // longer in trumps this seat is than an average opponent.
  readonly trumpDrain: number;
  // Base and slope of an opponent's willingness to ruff or overtake,
  // by the points at stake.
  readonly willBase: number;
  readonly willPerPoint: number;
  // Burial: value of each plain suit voided, and of keeping one point.
  readonly buryVoid: number;
  readonly buryPoint: number;
  // Hand size from which a boss trump is held back for the last trick,
  // and the share of the kitty's (doubled) points it is worth.
  readonly lastTrickCards: number;
  readonly lastTrickHold: number;
  // 1: value points by how they move the expected level result (the
  // 0/40/80/120/160/200 brackets), not one for one; 0: one for one.
  readonly levelAware: number;
  // Chance the landlord is void in a plain suit it has not yet played.
  readonly landlordVoidPrior: number;
  // Bonus per pair in a lead.
  readonly pairLeadBonus: number;
};

export const SWIFT_PARAMS: SwiftParams = {
  leadBonus: 5.5,
  partnerRescue: 0.65,
  rescueKnown: 0.95,
  bossCost: 5,
  pointHold: 0.6,
  pairCost: 2,
  tractorCost: 2,
  voidBonus: 4.5,
  trumpDrain: 3.5,
  willBase: 0.45,
  willPerPoint: 0.04,
  buryVoid: 13,
  buryPoint: 0.7,
  lastTrickCards: 0,
  lastTrickHold: 0.4,
  levelAware: 1,
  landlordVoidPrior: 0,
  pairLeadBonus: 0,
};

export function makeSwiftAgent(
  overrides: Partial<SwiftParams> = {},
): (state: GameState, seat: Seat) => BotAction {
  const params = { ...SWIFT_PARAMS, ...overrides };
  return (state, seat) => pickSwift(state, seat, params);
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

export function pickSwift(
  state: GameState,
  seat: Seat,
  params: SwiftParams = SWIFT_PARAMS,
): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };

  if (state.phase === 'dealing') return swiftDealingDeclare(state, seat, hand);
  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return swiftDeclare(state, seat, hand, hand.hands[seat] ?? [], false);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat || hand.trumpRank === null) return { kind: 'wait' };
    return swiftBury(state, seat, hand, params);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null || hand.landlord === null) return { kind: 'wait' };
  if (nextToPlay(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = { trumpRank: hand.trumpRank, trumpSuit: hand.trumpSuit };
  const K = buildKnow(state, seat, ctx, params);
  const trick = hand.currentTrick;
  if (trick === null || trick.plays.length === 0) {
    return { kind: 'play_cards', cards: chooseLead(state, seat, K, params) };
  }
  return { kind: 'play_cards', cards: chooseFollow(K, trick, params) };
}

// ---------------------------------------------------------------------------
// Card slots and per-trump tables
// ---------------------------------------------------------------------------

const TRUMP = 4; // effective-suit index of trump; plain suits are 0..3
const NUM_SLOTS = 54;
const SUIT_INDEX: Readonly<Record<Suit, number>> = { spades: 0, hearts: 1, diamonds: 2, clubs: 3 };
const RANK_INDEX = new Map<NaturalRank, number>(NATURAL_RANKS.map((r, i) => [r, i]));

function slotOf(c: Card): number {
  if (c.kind === 'joker') return c.rank === 'small' ? 52 : 53;
  return SUIT_INDEX[c.suit] * 13 + RANK_INDEX.get(c.rank)!;
}

const SLOT_CARDS: ReadonlyArray<Card> = (() => {
  const out: Card[] = [];
  for (const suit of SUITS) {
    for (const rank of NATURAL_RANKS) out.push({ kind: 'standard', suit, rank, deckId: 0 });
  }
  out.push({ kind: 'joker', rank: 'small', deckId: 0 });
  out.push({ kind: 'joker', rank: 'big', deckId: 0 });
  return out;
})();

function esIndex(es: EffectiveSuit): number {
  return es === 'trump' ? TRUMP : SUIT_INDEX[es];
}

type Table = {
  // Effective-suit index and chain position of every slot.
  readonly es: Int8Array;
  readonly pos: Int8Array;
  // Slots of each effective suit, by chain position ascending.
  readonly suitSlots: ReadonlyArray<ReadonlyArray<number>>;
  // Highest chain position in each effective suit.
  readonly topPos: ReadonlyArray<number>;
};

const TABLES = new Map<string, Table>();

function tableFor(ctx: TrumpContext): Table {
  const key = `${ctx.trumpRank}|${ctx.trumpSuit ?? 'none'}`;
  const hit = TABLES.get(key);
  if (hit !== undefined) return hit;
  const es = new Int8Array(NUM_SLOTS);
  const pos = new Int8Array(NUM_SLOTS);
  const lists: number[][] = [[], [], [], [], []];
  for (let s = 0; s < NUM_SLOTS; s++) {
    const card = SLOT_CARDS[s]!;
    es[s] = esIndex(effectiveSuit(card, ctx));
    pos[s] = chainPosition(card, ctx);
    lists[es[s]!]!.push(s);
  }
  for (const l of lists) l.sort((a, b) => pos[a]! - pos[b]!);
  const topPos = lists.map((l) => (l.length === 0 ? -1 : pos[l[l.length - 1]!]!));
  const t: Table = { es, pos, suitSlots: lists, topPos };
  TABLES.set(key, t);
  return t;
}

// ---------------------------------------------------------------------------
// What this seat knows
// ---------------------------------------------------------------------------

type Know = {
  readonly ctx: TrumpContext;
  readonly n: number;
  readonly tb: Table;
  readonly me: Seat;
  readonly np: number;
  readonly mate: ReadonlyArray<boolean>; // same team as me (me included)
  readonly iDefend: boolean;
  readonly landlord: Seat;
  readonly hand: ReadonlyArray<Card>;
  readonly mine: Int8Array; // my copies per slot
  readonly free: Int8Array; // unseen copies not pinned to a seat
  readonly pinned: ReadonlyArray<Int8Array>; // copies known to sit in a seat
  readonly size: ReadonlyArray<number>;
  readonly kittyUnknown: number;
  readonly voids: ReadonlyArray<Uint8Array>; // [seat][es]
  readonly noPair: ReadonlyArray<Uint8Array>; // [seat][es]
  readonly shown: ReadonlyArray<Uint8Array>; // [seat][es]: has played that suit
  readonly landlordVoidPrior: number;
  readonly holders: ReadonlyArray<number>; // [es] cards that can hold that suit
  readonly freeInSuit: ReadonlyArray<number>;
  readonly myInSuit: ReadonlyArray<number>;
  readonly unseenCards: number;
  readonly unseenPoints: number;
  // Kitty points: exact for the landlord, an estimate otherwise.
  readonly kittyPoints: number;
  // cardCost per slot, filled on first use.
  readonly costCache: Float64Array;
  // Attackers' points so far, and points not yet in a completed trick.
  readonly attackerPoints: number;
  readonly outstanding: number;
  // Worth of one point now, relative to one-for-one (levelAware).
  readonly pointScale: number;
};

function buildKnow(state: GameState, me: Seat, ctx: TrumpContext, P: SwiftParams): Know {
  const hand = state.currentHand!;
  const n = state.config.numDecks;
  const np = state.config.numPlayers;
  const tb = tableFor(ctx);
  const myTeam = teamOf(state, me);
  const mate: boolean[] = [];
  for (let s = 0; s < np; s++) mate.push(teamOf(state, s) === myTeam);
  const landlord = hand.landlord!;
  const iDefend = mate[landlord]!;

  const unseen = new Int8Array(NUM_SLOTS).fill(n);
  const mine = new Int8Array(NUM_SLOTS);
  const myCards = hand.hands[me] ?? [];
  for (const c of myCards) {
    const s = slotOf(c);
    unseen[s]!--;
    mine[s]!++;
  }
  const playedBy: Int8Array[] = [];
  const voids: Uint8Array[] = [];
  const noPair: Uint8Array[] = [];
  const shownSuit: Uint8Array[] = [];
  for (let s = 0; s < np; s++) {
    playedBy.push(new Int8Array(NUM_SLOTS));
    voids.push(new Uint8Array(5));
    noPair.push(new Uint8Array(5));
    shownSuit.push(new Uint8Array(5));
  }

  const readTrick = (plays: ActiveTrick['plays']): void => {
    const lead = plays[0];
    if (lead === undefined) return;
    const L = tb.es[slotOf(lead.cards[0]!)]!;
    const k = lead.cards.length;
    let leadPairs = 0;
    if (k >= 2) {
      const d = decomposePlay(lead.cards, ctx, n);
      if (d !== null) leadPairs = leadObligations(d.components, n).pairs;
    }
    for (let i = 0; i < plays.length; i++) {
      const p = plays[i]!;
      for (const c of p.cards) {
        const s = slotOf(c);
        unseen[s]!--;
        playedBy[p.seat]![s]!++;
        shownSuit[p.seat]![tb.es[s]!] = 1;
      }
      if (i === 0) continue;
      let inL = 0;
      const counts = new Map<number, number>();
      for (const c of p.cards) {
        const s = slotOf(c);
        if (tb.es[s] === L) {
          inL++;
          counts.set(s, (counts.get(s) ?? 0) + 1);
        }
      }
      if (inL < k) {
        voids[p.seat]![L] = 1;
        noPair[p.seat]![L] = 1;
      } else if (leadPairs > 0) {
        let pairs = 0;
        for (const v of counts.values()) if (v >= n) pairs++;
        if (pairs < leadPairs) noPair[p.seat]![L] = 1;
      }
    }
  };
  for (const t of hand.tricks) readTrick(t.plays);
  if (hand.currentTrick !== null) readTrick(hand.currentTrick.plays);

  let kittyPointsKnown: number | null = null;
  if (landlord === me) {
    kittyPointsKnown = 0;
    for (const c of hand.kitty) {
      unseen[slotOf(c)]!--;
      kittyPointsKnown += pointsForCard(c);
    }
  }
  const kittyUnknown = landlord === me ? 0 : hand.kitty.length;

  // Declared cards stay with their declarer until played (a landlord
  // declarer might have buried them; it rarely does).
  const pinned: Int8Array[] = [];
  for (let s = 0; s < np; s++) pinned.push(new Int8Array(NUM_SLOTS));
  const shown: Int8Array[] = [];
  for (let s = 0; s < np; s++) shown.push(new Int8Array(NUM_SLOTS));
  for (const d of hand.declarationLog) {
    if (d.seat === me) continue;
    const cnt = new Map<number, number>();
    for (const c of d.cards) cnt.set(slotOf(c), (cnt.get(slotOf(c)) ?? 0) + 1);
    for (const [s, v] of cnt) if (v > shown[d.seat]![s]!) shown[d.seat]![s] = v;
  }
  const free = new Int8Array(NUM_SLOTS);
  for (let s = 0; s < NUM_SLOTS; s++) {
    let left = Math.max(0, unseen[s]!);
    for (let seat = 0; seat < np; seat++) {
      if (seat === me) continue;
      const pin = Math.min(left, Math.max(0, shown[seat]![s]! - playedBy[seat]![s]!));
      pinned[seat]![s] = pin;
      left -= pin;
    }
    free[s] = left;
  }

  const size: number[] = [];
  for (let s = 0; s < np; s++) size.push((hand.hands[s] ?? []).length);
  const holders: number[] = [];
  const freeInSuit = [0, 0, 0, 0, 0];
  const myInSuit = [0, 0, 0, 0, 0];
  let unseenCards = 0;
  let unseenPoints = 0;
  let freePoints = 0;
  for (let s = 0; s < NUM_SLOTS; s++) {
    freeInSuit[tb.es[s]!]! += free[s]!;
    myInSuit[tb.es[s]!]! += mine[s]!;
    const u = Math.max(0, unseen[s]!);
    unseenCards += u;
    unseenPoints += u * pointsForCard(SLOT_CARDS[s]!);
    freePoints += free[s]! * pointsForCard(SLOT_CARDS[s]!);
  }
  for (let e = 0; e < 5; e++) {
    let h = kittyUnknown;
    for (let s = 0; s < np; s++) if (s !== me && voids[s]![e] === 0) h += size[s]!;
    holders.push(h);
  }
  let freeTotal = 0;
  for (let e = 0; e < 5; e++) freeTotal += freeInSuit[e]!;
  let completedPoints = 0;
  for (const t of hand.tricks) completedPoints += t.points;
  const outstanding = Math.max(0, 200 - completedPoints);
  const attackerPoints = hand.attackerPoints;
  const kittyPoints =
    kittyPointsKnown ??
    (freeTotal > 0 ? (freePoints * kittyUnknown) / Math.max(kittyUnknown, freeTotal) : 0);

  return {
    ctx,
    n,
    tb,
    me,
    np,
    mate,
    iDefend,
    landlord,
    hand: myCards,
    mine,
    free,
    pinned,
    size,
    kittyUnknown,
    voids,
    noPair,
    shown: shownSuit,
    landlordVoidPrior: P.landlordVoidPrior,
    holders,
    freeInSuit,
    myInSuit,
    unseenCards,
    unseenPoints,
    kittyPoints,
    costCache: new Float64Array(NUM_SLOTS).fill(NaN),
    attackerPoints,
    outstanding,
    pointScale:
      P.levelAware > 0 ? Math.max(0.05, levelWorth(attackerPoints, 10, outstanding) / 10) : 1,
  };
}

// ---------------------------------------------------------------------------
// Holdings odds for one seat
// ---------------------------------------------------------------------------

function share(K: Know, r: Seat, e: number): number {
  if (K.voids[r]![e] === 1) return 0;
  const h = K.holders[e]!;
  return h > 0 ? Math.min(1, K.size[r]! / h) : 0;
}

function pinnedInSuit(K: Know, r: Seat, e: number): number {
  let c = 0;
  for (const s of K.tb.suitSlots[e]!) c += K.pinned[r]![s]!;
  return c;
}

// Chance seat r holds none of suit e.
function pVoid(K: Know, r: Seat, e: number): number {
  if (K.voids[r]![e] === 1) return 1;
  if (pinnedInSuit(K, r, e) > 0) return 0;
  const u = K.freeInSuit[e]!;
  if (u === 0) return 1;
  const p = Math.pow(1 - share(K, r, e), u);
  // The landlord buries to void short plain suits; until it shows a suit
  // it may well have none.
  if (r === K.landlord && e !== TRUMP && K.shown[r]![e] === 0) return Math.max(p, K.landlordVoidPrior);
  return p;
}

// Chance seat r holds a card of suit e above chain position `pos`.
function pHigherSingle(K: Know, r: Seat, e: number, pos: number): number {
  if (K.voids[r]![e] === 1) return 0;
  let h = 0;
  for (const s of K.tb.suitSlots[e]!) {
    if (K.tb.pos[s]! <= pos) continue;
    if (K.pinned[r]![s]! > 0) return 1;
    h += K.free[s]!;
  }
  if (h === 0) return 0;
  return 1 - Math.pow(1 - share(K, r, e), h);
}

function pPairOfSlot(K: Know, r: Seat, s: number, f: number): number {
  const pin = K.pinned[r]![s]!;
  const fr = K.free[s]!;
  if (pin >= K.n) return 1;
  if (pin === 1) return fr >= 1 ? f : 0;
  return fr >= K.n ? f * f : 0;
}

// Chance seat r holds a pair of suit e above chain position `pos`.
function pHigherPair(K: Know, r: Seat, e: number, pos: number): number {
  if (K.voids[r]![e] === 1 || K.noPair[r]![e] === 1) return 0;
  const f = share(K, r, e);
  let q = 1;
  for (const s of K.tb.suitSlots[e]!) {
    if (K.tb.pos[s]! <= pos) continue;
    const p = pPairOfSlot(K, r, s, f);
    if (p >= 1) return 1;
    q *= 1 - p;
  }
  return 1 - q;
}

// Chance seat r holds a tractor of `len` pairs in suit e topping above `pos`.
function pHigherTractor(K: Know, r: Seat, e: number, len: number, pos: number): number {
  if (K.voids[r]![e] === 1 || K.noPair[r]![e] === 1) return 0;
  const f = share(K, r, e);
  const top = K.tb.topPos[e]!;
  if (top < 0) return 0;
  const pp = new Float64Array(top + 1);
  const present = new Uint8Array(top + 1);
  const q = new Float64Array(top + 1).fill(1);
  for (const s of K.tb.suitSlots[e]!) {
    const p = K.tb.pos[s]!;
    present[p] = 1;
    q[p] = q[p]! * (1 - pPairOfSlot(K, r, s, f));
  }
  for (let p = 0; p <= top; p++) pp[p] = present[p] ? 1 - q[p]! : 0;
  let none = 1;
  for (let start = 0; start + len - 1 <= top; start++) {
    const end = start + len - 1;
    if (end <= pos) continue;
    let w = 1;
    for (let p = start; p <= end; p++) w *= pp[p]!;
    none *= 1 - w;
  }
  return 1 - none;
}

// Chance seat r holds at least m trumps.
function pTrumpsAtLeast(K: Know, r: Seat, m: number): number {
  if (K.voids[r]![TRUMP] === 1) return 0;
  const pin = pinnedInSuit(K, r, TRUMP);
  const need = m - pin;
  if (need <= 0) return 1;
  const u = K.freeInSuit[TRUMP]!;
  if (u < need) return 0;
  const f = share(K, r, TRUMP);
  // Binomial(u, f) tail.
  let pmf = Math.pow(1 - f, u);
  let below = 0;
  for (let x = 0; x < need; x++) {
    below += pmf;
    pmf = f >= 1 ? 0 : (pmf * (u - x) * f) / ((x + 1) * (1 - f));
  }
  return Math.max(0, 1 - below);
}

// Expected trumps held by seat r.
function expectedTrumps(K: Know, r: Seat): number {
  if (K.voids[r]![TRUMP] === 1) return 0;
  return pinnedInSuit(K, r, TRUMP) + K.freeInSuit[TRUMP]! * share(K, r, TRUMP);
}

type Shape = { kind: 'single' } | { kind: 'pair' } | { kind: 'tractor'; len: number };

function shapeOf(comp: ThrowDecomposition['components'][number]): Shape {
  if (comp.kind === 'single') return { kind: 'single' };
  if (comp.kind === 'nkind') return { kind: 'pair' };
  return { kind: 'tractor', len: comp.length };
}

function pHigherShape(K: Know, r: Seat, e: number, shape: Shape, pos: number): number {
  if (shape.kind === 'single') return pHigherSingle(K, r, e, pos);
  if (shape.kind === 'pair') return pHigherPair(K, r, e, pos);
  return pHigherTractor(K, r, e, shape.len, pos);
}

function topOf(d: ThrowDecomposition): number {
  let t = -1;
  for (const c of d.components) if (c.topPosition > t) t = c.topPosition;
  return t;
}

// Chance seat r beats `best` (the play winning a trick led by `lead`).
function pBeat(
  K: Know,
  r: Seat,
  lead: ThrowDecomposition,
  best: ThrowDecomposition,
  will: number,
): number {
  const L = esIndex(lead.effectiveSuit);
  const bestTrump = best.effectiveSuit === 'trump';
  const bestTop = topOf(best);
  if (lead.components.length === 1) {
    const shape = shapeOf(lead.components[0]!);
    if (L === TRUMP) return pHigherShape(K, r, TRUMP, shape, bestTop);
    const pv = pVoid(K, r, L);
    const inSuit = bestTrump ? 0 : pHigherShape(K, r, L, shape, bestTop);
    const ruff = pHigherShape(K, r, TRUMP, shape, bestTrump ? bestTop : -1);
    return (1 - pv) * inSuit + pv * ruff * will;
  }
  // A throw: nothing of its suit beats it; a void seat may ruff it whole.
  if (L === TRUMP) return 0;
  const pv = pVoid(K, r, L);
  if (pv === 0) return 0;
  let cards = 0;
  let pairs = 0;
  for (const c of lead.components) {
    if (c.kind === 'single') cards += 1;
    else if (c.kind === 'nkind') {
      cards += c.n;
      pairs += 1;
    } else {
      cards += c.n * c.length;
      pairs += c.length;
    }
  }
  let p = pTrumpsAtLeast(K, r, cards);
  if (pairs > 0) p *= Math.pow(pHigherPair(K, r, TRUMP, -1), pairs);
  if (bestTrump) p *= 0.4;
  return pv * p * will;
}

// ---------------------------------------------------------------------------
// Card values
// ---------------------------------------------------------------------------

// Unseen copies outranking slot s within its effective suit.
function higherUnseen(K: Know, s: number): number {
  const e = K.tb.es[s]!;
  const p = K.tb.pos[s]!;
  let h = 0;
  for (const t of K.tb.suitSlots[e]!) {
    if (K.tb.pos[t]! <= p) continue;
    h += K.free[t]!;
    for (let seat = 0; seat < K.np; seat++) h += K.pinned[seat]![t]!;
  }
  return h;
}

// What a single card would be worth later, in points.
function cardCost(K: Know, c: Card, P: SwiftParams): number {
  const s = slotOf(c);
  const hit = K.costCache[s]!;
  if (!Number.isNaN(hit)) return hit;
  const v = cardCostUncached(K, c, s, P);
  K.costCache[s] = v;
  return v;
}

function cardCostUncached(K: Know, c: Card, s: number, P: SwiftParams): number {
  let v = P.pointHold * K.pointScale * pointsForCard(c);
  if (isTrump(c, K.ctx)) {
    const tier = trumpTier(c, K.ctx);
    if (tier === 5) v += 10;
    else if (tier === 4) v += 9;
    else if (tier === 3) v += 8;
    else if (tier === 2) v += 7;
    else v += 3 + (3 * K.tb.pos[s]!) / 11;
    const h = higherUnseen(K, s);
    if (h === 0) {
      v += 1;
      // Late in the hand a boss trump is what takes the last trick and
      // with it the kitty (or keeps it from the attackers).
      if (K.hand.length <= P.lastTrickCards) v += P.lastTrickHold * K.kittyPoints * 2;
    }
    return v;
  }
  const h = higherUnseen(K, s);
  if (h === 0) v += P.bossCost;
  else if (h <= 2) v += P.bossCost * 0.35;
  else if (h <= 4) v += P.bossCost * 0.12;
  else v += (0.3 * K.tb.pos[s]!) / 11;
  return v;
}

// Value of the pair at slot s (once, whether the pair is played or broken).
function pairValue(K: Know, s: number, P: SwiftParams): number {
  let v = P.pairCost;
  if (K.tb.es[s] === TRUMP) v += 1;
  // A pair nothing unseen can top is a sure winner as a pair.
  const e = K.tb.es[s]!;
  const p = K.tb.pos[s]!;
  let higherPairs = 0;
  for (const t of K.tb.suitSlots[e]!) {
    if (K.tb.pos[t]! <= p) continue;
    let u = K.free[t]!;
    for (let seat = 0; seat < K.np; seat++) u += K.pinned[seat]![t]!;
    if (u >= K.n) higherPairs++;
  }
  if (higherPairs === 0) v += 2;
  // Part of a tractor: a neighbouring position also held as a pair.
  for (const t of K.tb.suitSlots[e]!) {
    if (t === s || K.mine[t]! < K.n) continue;
    if (Math.abs(K.tb.pos[t]! - p) === 1) {
      v += P.tractorCost;
      break;
    }
  }
  return v;
}

function setCost(K: Know, cards: ReadonlyArray<Card>, P: SwiftParams): number {
  let v = 0;
  const touched = new Set<number>();
  for (const c of cards) {
    v += cardCost(K, c, P);
    const s = slotOf(c);
    if (K.mine[s]! >= K.n) touched.add(s);
  }
  for (const s of touched) v += pairValue(K, s, P);
  return v;
}

// Bonus for emptying plain suits while keeping trumps to ruff with.
function voidValue(K: Know, cards: ReadonlyArray<Card>, P: SwiftParams): number {
  const used = [0, 0, 0, 0, 0];
  for (const c of cards) used[K.tb.es[slotOf(c)]!]!++;
  const trumpsLeft = K.myInSuit[TRUMP]! - used[TRUMP]!;
  if (trumpsLeft <= 0) return 0;
  let v = 0;
  for (let e = 0; e < 4; e++) {
    if (used[e]! > 0 && K.myInSuit[e]! === used[e]! && K.freeInSuit[e]! >= 2) v += P.voidBonus;
  }
  return v;
}

// ---------------------------------------------------------------------------
// Trick outcome
// ---------------------------------------------------------------------------

type Play = { readonly seat: Seat; readonly cards: ReadonlyArray<Card> };

// The engine's resolution (reducer.resolveTrick): each response is held
// against the lead; among those that beat it, trump first, then the
// highest top card, ties to the earlier play.
function winnerOf(
  plays: ReadonlyArray<Play>,
  ctx: TrumpContext,
  n: number,
): { seat: Seat; dec: ThrowDecomposition; leadDec: ThrowDecomposition } | null {
  const leadDec = decomposePlay(plays[0]!.cards, ctx, n);
  if (leadDec === null) return null;
  let seat = plays[0]!.seat;
  let dec = leadDec;
  let bestT = -1;
  let bestTop = -1;
  for (let i = 1; i < plays.length; i++) {
    const d = decomposePlay(plays[i]!.cards, ctx, n);
    if (d === null) continue;
    if (!decomposedBeats(d, leadDec, ctx, n)) continue;
    const t = d.effectiveSuit === 'trump' ? 1 : 0;
    const top = topOf(d);
    if (t > bestT || (t === bestT && top > bestTop)) {
      bestT = t;
      bestTop = top;
      seat = plays[i]!.seat;
      dec = d;
    }
  }
  return { seat, dec, leadDec };
}

function pointsOf(cards: ReadonlyArray<Card>): number {
  let p = 0;
  for (const c of cards) p += pointsForCard(c);
  return p;
}

// Score of playing `cards` now, the trick so far being `before`.
function scorePlay(
  K: Know,
  before: ReadonlyArray<Play>,
  cards: ReadonlyArray<Card>,
  P: SwiftParams,
): number {
  const plays: Play[] = [...before, { seat: K.me, cards }];
  const w = winnerOf(plays, K.ctx, K.n);
  if (w === null) return -1e9;
  const k = plays[0]!.cards.length;
  let table = 0;
  for (const p of plays) table += pointsOf(p.cards);
  const remaining: Seat[] = [];
  for (let i = plays.length; i < K.np; i++) remaining.push((plays[0]!.seat + i) % K.np);
  const dens = K.unseenCards > 0 ? K.unseenPoints / K.unseenCards : 0;
  let T = table + remaining.length * k * dens;
  // The last trick carries the kitty at 2x its winning combo's size.
  if (K.hand.length === cards.length) T += K.kittyPoints * 2 * k;
  const will = Math.min(1, P.willBase + P.willPerPoint * T);
  if (P.levelAware > 0) T = levelWorth(K.attackerPoints, T, Math.max(0, K.outstanding - T));
  // Three states: ours, theirs with the play already on the table, and
  // theirs by an overtake we only fear (whose card we cannot know, so a
  // partner's chance to take it back is discounted more).
  let pMine = K.mate[w.seat] ? 1 : 0;
  let pKnown = 1 - pMine;
  let pFeared = 0;
  for (const r of remaining) {
    if (K.mate[r]) {
      if (pMine >= 1) continue;
      const b = pBeat(K, r, w.leadDec, w.dec, 1);
      const bk = b * P.rescueKnown;
      const bf = b * P.partnerRescue;
      pMine += pKnown * bk + pFeared * bf;
      pKnown *= 1 - bk;
      pFeared *= 1 - bf;
    } else {
      const a = pBeat(K, r, w.leadDec, w.dec, will);
      pFeared += pMine * a;
      pMine *= 1 - a;
    }
  }
  return pMine * (T + P.leadBonus) - setCost(K, cards, P) + voidValue(K, cards, P);
}

// What `x` more attacker points are worth, in points of the one-for-one
// scale (40 points a level), with `a` points scored and `rest` still out:
// the change in the expected level result when the attackers' final total
// is a + x + (a normal guess at their share of the rest).
const BRACKETS = [5, 40, 80, 120, 160, 200];
function levelWorth(a: number, x: number, rest: number): number {
  const mu = 0.4 * rest;
  const sigma = 5 + 0.3 * rest;
  let d = 0;
  for (const t of BRACKETS) {
    d += normCdf((a + x + mu - t + 2.5) / sigma) - normCdf((a + mu - t + 2.5) / sigma);
  }
  return 40 * d;
}

function normCdf(z: number): number {
  // Abramowitz-Stegun 7.1.26 via erf.
  const x = Math.abs(z) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * x);
  const y =
    1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return z >= 0 ? 0.5 * (1 + y) : 0.5 * (1 - y);
}

// ---------------------------------------------------------------------------
// Leading
// ---------------------------------------------------------------------------

function chooseLead(state: GameState, seat: Seat, K: Know, P: SwiftParams): ReadonlyArray<Card> {
  const hand = state.currentHand!;
  const myKitty = hand.landlord === seat ? hand.kitty : [];
  const cands = enumerateCandidates(state, seat, { includeThrows: true, myKitty, maxCandidates: 512 });
  if (cands.length === 0) {
    const sorted = [...K.hand].sort((a, b) => compareCards(a, b, K.ctx));
    return [sorted[0]!];
  }
  // Trump drawing: worth more the longer this seat is in trumps than an
  // average opponent, and only while opponents may still hold some.
  let oppTrumps = 0;
  let opps = 0;
  for (let s = 0; s < K.np; s++) {
    if (K.mate[s]) continue;
    oppTrumps += expectedTrumps(K, s);
    opps++;
  }
  const avgOpp = opps > 0 ? oppTrumps / opps : 0;
  const lengthEdge = Math.max(-1, Math.min(1, (K.myInSuit[TRUMP]! - avgOpp) / 4));

  let best: ReadonlyArray<Card> = cands[0]!.cards;
  let bestScore = -Infinity;
  for (const cand of cands) {
    const cards = cand.cards;
    let score = scorePlay(K, [], cards, P);
    if (P.pairLeadBonus !== 0 && cards.length >= 2) {
      // Pairs and tractors make followers break their own structure.
      const d = decomposePlay(cards, K.ctx, K.n);
      if (d !== null) score += P.pairLeadBonus * leadObligations(d.components, K.n).pairs;
    }
    if (K.tb.es[slotOf(cards[0]!)] === TRUMP && avgOpp > 0.2) {
      const drawn = Math.min(cards.length, avgOpp) * opps;
      score += P.trumpDrain * lengthEdge * drawn;
    }
    if (score > bestScore) {
      bestScore = score;
      best = cards;
    }
  }
  return best;
}

// ---------------------------------------------------------------------------
// Following
// ---------------------------------------------------------------------------

function identity(c: Card): string {
  return c.kind === 'joker' ? `j${c.rank}${c.deckId}` : `${c.suit}${c.rank}${c.deckId}`;
}

function signature(cards: ReadonlyArray<Card>): string {
  return cards
    .map(slotOf)
    .sort((a, b) => a - b)
    .join(',');
}

type FillMode = 'low' | 'high' | 'points' | 'nopoints';
type OffMode = 'discard' | 'points' | 'ruffLow' | 'ruffHigh';

function chooseFollow(K: Know, trick: ActiveTrick, P: SwiftParams): ReadonlyArray<Card> {
  const { ctx, n } = K;
  const my = K.hand;
  const leadCards = trick.plays[0]!.cards;
  const k = leadCards.length;
  const leadDec = decomposePlay(leadCards, ctx, n);
  if (leadDec === null) return canonicalFollow([], k, effectiveSuit(leadCards[0]!, ctx), my, ctx, n);
  const L = leadDec.effectiveSuit;
  const Li = esIndex(L);
  const single = leadDec.components.length === 1;
  const legal = (cards: ReadonlyArray<Card>): boolean =>
    single
      ? validateFollow(leadDec.components[0]!, cards, my, ctx, n).ok
      : validateFollowThrow(leadDec, cards, my, ctx, n).ok;

  const byPos = (a: Card, b: Card): number => compareCards(a, b, ctx);
  const inL = my.filter((c) => K.tb.es[slotOf(c)] === Li).sort(byPos);

  const cands: ReadonlyArray<Card>[] = [];
  const seen = new Set<string>();
  const add = (cards: ReadonlyArray<Card> | null): void => {
    if (cards === null || cards.length !== k) return;
    const sig = signature(cards);
    if (seen.has(sig)) return;
    seen.add(sig);
    if (!legal(cards)) return;
    cands.push(cards);
  };

  if (k === 1) {
    const pool = inL.length > 0 ? inL : my;
    for (const c of pool) add([c]);
  } else {
    const obligations = leadObligations(leadDec.components, n);
    const offModes: OffMode[] = inL.length >= k ? ['discard'] : ['discard', 'points', 'ruffLow', 'ruffHigh'];
    for (const struct of ['low', 'high'] as const) {
      for (const fill of ['low', 'high', 'points', 'nopoints'] as const) {
        for (const off of offModes) {
          add(buildFollow(K, inL, k, obligations, leadDec, struct, fill, off, P));
        }
      }
    }
    // A pair lead: every pair of the led suit, or every two of its cards.
    if (single && leadDec.components[0]!.kind === 'nkind') {
      const pairs = findNKinds(inL, n);
      if (pairs.length > 0) {
        for (const p of pairs) add(p.cards);
      } else if (inL.length > 2 && inL.length <= 10) {
        for (let i = 0; i < inL.length; i++) {
          for (let j = i + 1; j < inL.length; j++) add([inL[i]!, inL[j]!]);
        }
      }
    }
    // Void in the led suit against a pair or tractor: every trump pair or
    // tractor of the lead's shape is a ruff to weigh, not just the ends.
    if (single && inL.length === 0) {
      const comp = leadDec.components[0]!;
      const trumps = my.filter((c) => K.tb.es[slotOf(c)] === TRUMP);
      if (comp.kind === 'nkind') {
        for (const p of findNKinds(trumps, n)) add(p.cards);
      } else if (comp.kind === 'tractor') {
        for (const t of findTractors(trumps, ctx, n, comp.length)) {
          if (t.length === comp.length) add(t.cards);
        }
      }
    }
    add(canonicalFollow(leadDec.components, k, L, my, ctx, n));
  }
  if (cands.length === 0) return canonicalFollow(leadDec.components, k, L, my, ctx, n);

  let best = cands[0]!;
  let bestScore = -Infinity;
  for (const cards of cands) {
    const score = scorePlay(K, trick.plays, cards, P);
    if (score > bestScore) {
      bestScore = score;
      best = cards;
    }
  }
  return best;
}

function buildFollow(
  K: Know,
  inL: ReadonlyArray<Card>,
  k: number,
  obligations: ReturnType<typeof leadObligations>,
  leadDec: ThrowDecomposition,
  struct: 'low' | 'high',
  fill: FillMode,
  off: OffMode,
  P: SwiftParams,
): Card[] | null {
  const { ctx, n } = K;
  const chosen: Card[] = [];
  const used = new Set<string>();
  const take = (c: Card): void => {
    chosen.push(c);
    used.add(identity(c));
  };
  const isUsed = (c: Card): boolean => used.has(identity(c));
  const topOfCards = (cs: ReadonlyArray<Card>): number => {
    let t = -1;
    for (const c of cs) t = Math.max(t, K.tb.pos[slotOf(c)]!);
    return t;
  };

  // Tractors the lead demands, then pairs, from the led suit.
  let pairsHeld = 0;
  for (const want of obligations.tractors) {
    if (chosen.length + want * n > k) continue;
    const free = inL.filter((c) => !isUsed(c));
    const ts = findTractors(free, ctx, n, want).filter((t) => t.length === want);
    if (ts.length === 0) continue;
    ts.sort((a, b) => topOfCards(a.cards) - topOfCards(b.cards));
    const pick = struct === 'low' ? ts[0]! : ts[ts.length - 1]!;
    for (const c of pick.cards) take(c);
    pairsHeld += want;
  }
  const pairs = findNKinds(inL, n).filter((p) => !p.cards.some(isUsed));
  const needPairs = Math.min(pairs.length + pairsHeld, obligations.pairs);
  pairs.sort((a, b) => topOfCards(a.cards) - topOfCards(b.cards));
  if (struct === 'high') pairs.reverse();
  for (const p of pairs) {
    if (pairsHeld >= needPairs) break;
    if (chosen.length + p.cards.length > k) break;
    for (const c of p.cards) take(c);
    pairsHeld++;
  }

  // Led-suit filler.
  const restL = inL.filter((c) => !isUsed(c));
  const asc = (a: Card, b: Card): number => K.tb.pos[slotOf(a)]! - K.tb.pos[slotOf(b)]!;
  let orderL: Card[];
  if (fill === 'low') orderL = [...restL].sort(asc);
  else if (fill === 'high') orderL = [...restL].sort((a, b) => asc(b, a));
  else if (fill === 'points') {
    orderL = [...restL].sort((a, b) => pointsForCard(b) - pointsForCard(a) || asc(a, b));
  } else {
    orderL = [...restL].sort((a, b) => pointsForCard(a) - pointsForCard(b) || asc(a, b));
  }
  for (const c of orderL) {
    if (chosen.length >= k) break;
    take(c);
  }
  if (chosen.length >= k) return chosen;

  // Off-suit filler.
  const Li = esIndex(leadDec.effectiveSuit);
  const rest = K.hand.filter((c) => !isUsed(c) && K.tb.es[slotOf(c)] !== Li);
  const discardKey = (c: Card): number => cardCost(K, c, P) + (isTrump(c, ctx) ? 20 : 0);
  if (off === 'discard') {
    const order = [...rest].sort((a, b) => discardKey(a) - discardKey(b));
    for (const c of order) {
      if (chosen.length >= k) break;
      take(c);
    }
    return chosen.length === k ? chosen : null;
  }
  if (off === 'points') {
    const order = [...rest].sort((a, b) => {
      const ta = isTrump(a, ctx) ? 1 : 0;
      const tb = isTrump(b, ctx) ? 1 : 0;
      if (ta !== tb) return ta - tb;
      return pointsForCard(b) - pointsForCard(a) || discardKey(a) - discardKey(b);
    });
    for (const c of order) {
      if (chosen.length >= k) break;
      take(c);
    }
    return chosen.length === k ? chosen : null;
  }
  // Ruffing needs the whole play in trumps, so only a seat void in the
  // led suit can.
  if (inL.length > 0) return null;
  const trumps = rest.filter((c) => isTrump(c, ctx)).sort(asc);
  if (trumps.length === 0) return null;
  const high = off === 'ruffHigh';
  const comps = [...leadDec.components].sort((a, b) => sizeOf(b, n) - sizeOf(a, n));
  for (const comp of comps) {
    const free = trumps.filter((c) => !isUsed(c));
    if (comp.kind === 'tractor') {
      const ts = findTractors(free, ctx, n, comp.length).filter((t) => t.length === comp.length);
      if (ts.length === 0) continue;
      ts.sort((a, b) => topOfCards(a.cards) - topOfCards(b.cards));
      for (const c of (high ? ts[ts.length - 1]! : ts[0]!).cards) take(c);
    } else if (comp.kind === 'nkind') {
      const ps = findNKinds(free, n);
      if (ps.length === 0) continue;
      ps.sort((a, b) => topOfCards(a.cards) - topOfCards(b.cards));
      for (const c of (high ? ps[ps.length - 1]! : ps[0]!).cards) take(c);
    }
  }
  // Singles: lowest (or highest) trumps not in a pair, then any trump.
  const singlesNeeded = (): number => k - chosen.length;
  const freeT = trumps.filter((c) => !isUsed(c));
  const paired = new Set(findNKinds(freeT, n).flatMap((p) => p.cards.map(identity)));
  const orderT = [
    ...freeT.filter((c) => !paired.has(identity(c))),
    ...freeT.filter((c) => paired.has(identity(c))),
  ];
  if (high) orderT.sort((a, b) => asc(b, a));
  for (const c of orderT) {
    if (singlesNeeded() <= 0) break;
    take(c);
  }
  if (chosen.length < k) {
    const order = rest.filter((c) => !isUsed(c)).sort((a, b) => discardKey(a) - discardKey(b));
    for (const c of order) {
      if (chosen.length >= k) break;
      take(c);
    }
  }
  return chosen.length === k ? chosen : null;
}

function sizeOf(c: ThrowDecomposition['components'][number], n: number): number {
  if (c.kind === 'single') return 1;
  if (c.kind === 'nkind') return c.n;
  return c.n * c.length;
}

// ---------------------------------------------------------------------------
// Declaring
// ---------------------------------------------------------------------------

// How good a trump suit (null: no trump) would be for these cards, in
// rough "trump cards" units: every trump counts, high ones and pairs more.
function trumpStrength(cards: ReadonlyArray<Card>, R: NaturalRank, suit: Suit | null): number {
  const ctx: TrumpContext = { trumpRank: R, trumpSuit: suit };
  let v = 0;
  const counts = new Map<number, number>();
  for (const c of cards) {
    if (!isTrump(c, ctx)) {
      // Plain aces still win tricks.
      if (c.kind === 'standard' && c.rank === 'A') v += 0.5;
      continue;
    }
    const tier = trumpTier(c, ctx);
    if (tier === 5) v += 2.2;
    else if (tier === 4) v += 1.9;
    else if (tier === 3) v += 1.7;
    else if (tier === 2) v += 1.5;
    else if (c.kind === 'standard') v += c.rank === 'A' ? 1.4 : c.rank === 'K' ? 1.2 : 1;
    const s = slotOf(c);
    counts.set(s, (counts.get(s) ?? 0) + 1);
  }
  for (const cnt of counts.values()) if (cnt >= 2) v += 0.8;
  return v;
}

function declarationSuit(d: AvailableDeclaration): Suit | null {
  return d.kind === 'joker-pair' ? null : d.suit;
}

function swiftDeclare(
  state: GameState,
  seat: Seat,
  hand: HandState,
  cards: ReadonlyArray<Card>,
  partial: boolean,
): BotAction {
  const R: NaturalRank | null =
    state.landlord !== null ? hand.trumpRank : state.teamLevels[teamOf(state, seat)]!;
  if (R === null) return { kind: 'wait' };
  const standing = hand.standingDeclaration;
  const myTeam = teamOf(state, seat);
  if (standing !== null && teamOf(state, standing.seat) === myTeam) return { kind: 'wait' };
  const avail = availableDeclarationsFor(cards, R, standing);
  if (avail.length === 0) return { kind: 'wait' };

  // Strength per option, scaled to a full hand when only part is dealt.
  let best: AvailableDeclaration | null = null;
  let bestV = -Infinity;
  for (const d of avail) {
    let v = trumpStrength(cards, R, declarationSuit(d));
    // A higher tier is harder to override.
    v += d.tier === 1 ? 0 : d.tier === 2 ? 0.8 : 1.2;
    if (v > bestV) {
      bestV = v;
      best = d;
    }
  }
  if (best === null) return { kind: 'wait' };
  if (partial) {
    // While cards are still coming, hold a single unless forced.
    const dealt = hand.cardsDealtBySeat[seat] ?? 0;
    const full = (hand.hands[seat] ?? []).length;
    const frac = full > 0 ? dealt / full : 1;
    const scaled = frac > 0 ? bestV / frac : bestV;
    if (best.tier === 1 && standing === null && frac < 0.6) return { kind: 'wait' };
    if (best.tier === 1 && standing === null && scaled < 7) return { kind: 'wait' };
  }
  return { kind: 'declare', cards: [...best.cards] };
}

function swiftDealingDeclare(state: GameState, seat: Seat, hand: HandState): BotAction {
  const dealt = hand.cardsDealtBySeat[seat] ?? 0;
  if (dealt === 0) return { kind: 'wait' };
  const visible = (hand.hands[seat] ?? []).slice(0, dealt);
  return swiftDeclare(state, seat, hand, visible, true);
}

// ---------------------------------------------------------------------------
// Burial
// ---------------------------------------------------------------------------

function swiftBury(state: GameState, seat: Seat, hand: HandState, P: SwiftParams): BotAction {
  const ctx: TrumpContext = { trumpRank: hand.trumpRank!, trumpSuit: hand.trumpSuit };
  const kitty = state.config.kittySize;
  const n = state.config.numDecks;
  const cards = hand.hands[seat] ?? [];
  const tb = tableFor(ctx);
  const counts = new Int8Array(NUM_SLOTS);
  for (const c of cards) counts[slotOf(c)]!++;

  const bySuit: Card[][] = [[], [], [], []];
  const trumps: Card[] = [];
  for (const c of cards) {
    const e = tb.es[slotOf(c)]!;
    if (e === TRUMP) trumps.push(c);
    else bySuit[e]!.push(c);
  }

  // What keeping each plain card is worth.
  const keep = (c: Card): number => {
    const s = slotOf(c);
    const e = tb.es[s]!;
    const p = tb.pos[s]!;
    const top = tb.topPos[e]!;
    let v: number;
    if (p === top) v = 30; // the ace (or the top card when the ace is the level)
    else if (p === top - 1) v = hasTop(e) ? 9 : 6;
    else if (p === top - 2) v = 3.5;
    else v = 0.25 * p;
    v += P.buryPoint * pointsForCard(c);
    if (counts[s]! >= n) {
      v += 6;
      // A pair next to another pair: a tractor.
      for (const t of tb.suitSlots[e]!) {
        if (t !== s && counts[t]! >= n && Math.abs(tb.pos[t]! - p) === 1) {
          v += 4;
          break;
        }
      }
    }
    return v;
  };
  function hasTop(e: number): boolean {
    const list = tb.suitSlots[e]!;
    return counts[list[list.length - 1]!]! > 0;
  }

  const keepOf = new Map<Card, number>();
  for (const c of cards) keepOf.set(c, isTrump(c, ctx) ? 100 + tb.pos[slotOf(c)]! : keep(c));

  let bestSet: Card[] | null = null;
  let bestCost = Infinity;
  for (let mask = 0; mask < 16; mask++) {
    const chosen: Card[] = [];
    let ok = true;
    for (let e = 0; e < 4; e++) {
      if ((mask >> e) & 1) {
        if (bySuit[e]!.length === 0) {
          ok = false;
          break;
        }
        chosen.push(...bySuit[e]!);
      }
    }
    if (!ok || chosen.length > kitty) continue;
    const inChosen = new Set(chosen);
    const rest = cards
      .filter((c) => !inChosen.has(c))
      .sort((a, b) => keepOf.get(a)! - keepOf.get(b)!);
    for (const c of rest) {
      if (chosen.length >= kitty) break;
      chosen.push(c);
    }
    let cost = 0;
    for (const c of chosen) cost += keepOf.get(c)!;
    // Suits left empty, counting ones the filler happened to empty.
    const left = [0, 0, 0, 0];
    for (const c of cards) {
      const e = tb.es[slotOf(c)]!;
      if (e !== TRUMP) left[e]!++;
    }
    for (const c of chosen) {
      const e = tb.es[slotOf(c)]!;
      if (e !== TRUMP) left[e]!--;
    }
    for (let e = 0; e < 4; e++) {
      if (bySuit[e]!.length > 0 && left[e] === 0) cost -= P.buryVoid;
    }
    if (cost < bestCost) {
      bestCost = cost;
      bestSet = chosen;
    }
  }
  if (bestSet === null) {
    bestSet = [...cards].sort((a, b) => keepOf.get(a)! - keepOf.get(b)!).slice(0, kitty);
  }
  return { kind: 'replace_kitty', cards: bestSet.slice(0, kitty) };
}
