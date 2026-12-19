// =========================================================================
// Strategy: scout -- budgeted light search
// =========================================================================
//
// A search bot cheap enough for the game server's single event loop:
// a few milliseconds a move where smart-v35 takes about a hundred.
//
// smart-v35 already showed what pays in this game: deal the cards this
// seat cannot see consistently with what the table has shown, play each
// candidate out to the end of the hand in every dealt world, score the
// hand the way the rules do (kitty bonus and the 80-point cliff
// included). What it costs is the simulator: every rollout move goes
// through the engine's immutable reducer and the v1 heuristics, which
// allocate and re-classify cards at every step.
//
// Scout keeps the idea and replaces the machinery:
//
// 1. **A compact simulator.** Inside a rollout a hand is 54 card-type
//    counts (two decks, so 0..2 each) plus per-suit totals, a trick is
//    a few small integer arrays, and the rules are reduced to what a
//    rollout needs: follow suit, keep pairs and tractors together, trump
//    only when void, the trick to the highest matching combo, points
//    and the kitty multiplier at the end. One simulated play costs well
//    under a microsecond, so a decision affords hundreds of full-hand
//    rollouts inside its budget.
//
// 2. **A fast default policy that reads the dealt world.** Rollouts are
//    played by a small heuristic that, unlike the real player, looks at
//    the world's hands: it leads cards no other hand can beat, leads
//    into a suit its partner can ruff, dumps points only when no
//    opponent still to play can take the trick, and ruffs tricks worth
//    taking. Clairvoyant rollouts are the usual price of determinized
//    search; they make each rollout a better estimate of how a hand
//    plays between competent players.
//
// 3. **Worlds from public information only.** Hand sizes, voids shown
//    by following off suit, pair shortfalls shown by breaking a pair
//    lead, declared cards still unplayed (or, for the landlord's
//    declaration, possibly buried), and for the landlord its own
//    burial. The seed is a hash of this seat's view, so equal views get
//    equal worlds.
//
// 4. **A hard budget.** Candidates (engine-legal moves: every pair,
//    tractor and publicly safe throw, singles thinned to the ones that
//    can matter, plus heuristic follows) share the worlds and the weaker
//    half is dropped round by round (sequential halving). The budget is
//    counted in simulated plays, and a wall-clock deadline caps every
//    decision no matter how slow the machine is. A seat with one legal
//    move plays it without searching.
//
// Declaring is a fast suit-strength heuristic; burial picks among three
// heuristic burials by the same rollouts.

import type { BotAction } from '../bot';
import { classifyCombo } from '../classifier';
import { chainPosition } from '../combos';
import { availableDeclarationsFor } from '../declareEnum';
import { validateFollow, validateFollowThrow } from '../follow';
import { compareCards, isTrump, naturalRankIndex } from '../ordering';
import { mulberry32 } from '../prng';
import { nextToPlay } from '../reducer';
import { enumerateCandidates } from '../rl/v2/candidates';
import { pointsForCard } from '../scoring';
import { teamOf, type GameState, type HandState, type Seat } from '../state';
import { decomposeThrow } from '../throws';
import {
  NATURAL_RANKS,
  SUITS,
  type Card,
  type NaturalRank,
  type Suit,
  type TrumpContext,
} from '../types';

// ---- parameters -----------------------------------------------------------

export type ScoutParams = {
  // Simulated plays per searched decision (the search's whole budget).
  readonly budget: number;
  // Most worlds dealt for one decision, and worlds every candidate sees
  // before any is dropped.
  readonly maxWorlds: number;
  readonly minWorlds: number;
  // Wall clock, from the start of the decision: no new world after
  // `softMs`, no new rollout after `hardMs`.
  readonly softMs: number;
  readonly hardMs: number;
  // Utility weights in attacker points: the win and each level.
  readonly winWeight: number;
  readonly levelWeight: number;
  // Worlds each candidate burial is played out on (0: heuristic only).
  readonly buryWorlds: number;
  // Rollout policy switches (1 on, 0 off), for A/B tests:
  // smartBeat -- a follower wins a single trick only with a card no
  //   opponent still to play can beat, and secures a partner's trick
  //   that is about to be taken;
  // feed -- the leader plays a point card into a suit its partner wins.
  readonly smartBeat: number;
  readonly feed: number;
  // trumpLead -- with clearly more trumps than either opponent, the
  //   leader draws trumps with a trump no other hand can beat.
  readonly trumpLead: number;
};

const SCOUT_PARAMS: ScoutParams = {
  budget: 12000,
  maxWorlds: 40,
  minWorlds: 3,
  softMs: 40,
  hardMs: 120,
  winWeight: 20,
  levelWeight: 10,
  buryWorlds: 24,
  smartBeat: 0,
  feed: 0,
  trumpLead: 0,
};

// Experiment hook: a scout with some knobs changed (not a bot type).
export function makeScoutAgent(
  overrides: Partial<ScoutParams> = {},
): (state: GameState, seat: Seat) => BotAction {
  const params = { ...SCOUT_PARAMS, ...overrides };
  return (state, seat) => pickScout(state, seat, params);
}

const nowMs: () => number = (() => {
  const p = (globalThis as { performance?: { now(): number } }).performance;
  return p !== undefined ? () => p.now() : () => Date.now();
})();

// ---- entry point ------------------------------------------------------------

export function pickScout(
  state: GameState,
  seat: Seat,
  params: ScoutParams = SCOUT_PARAMS,
): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];
  P = params;

  if (state.phase === 'dealing') {
    const revealed = hand.cardsDealtBySeat[seat] ?? 0;
    if (revealed === 0) return { kind: 'wait' };
    return scoutDeclare(state, seat, myCards.slice(0, revealed), hand, myCards.length);
  }
  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return scoutDeclare(state, seat, myCards, hand, myCards.length);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat || hand.trumpRank === null) return { kind: 'wait' };
    return scoutBury(state, seat, hand, params);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null || hand.landlord === null) return { kind: 'wait' };
  if (nextToPlay(state) !== seat) return { kind: 'wait' };
  return scoutPlay(state, seat, params);
}

// ---- card types -------------------------------------------------------------
//
// A card type is suit * 13 + natural rank index for standard cards, 52
// for the small joker and 53 for the big one. Both decks' copies share a
// type, which is all the rules care about.

const NT = 54;
const TR = 4; // the trump effective suit
const SUIT_INDEX: Readonly<Record<Suit, number>> = { spades: 0, hearts: 1, diamonds: 2, clubs: 3 };

function typeOf(c: Card): number {
  if (c.kind === 'joker') return c.rank === 'small' ? 52 : 53;
  return SUIT_INDEX[c.suit] * 13 + naturalRankIndex(c.rank);
}

const TYPE_CARD: ReadonlyArray<Card> = (() => {
  const out: Card[] = [];
  for (const suit of SUITS) {
    for (const rank of NATURAL_RANKS) out.push({ kind: 'standard', suit, rank, deckId: 0 });
  }
  out.push({ kind: 'joker', rank: 'small', deckId: 0 });
  out.push({ kind: 'joker', rank: 'big', deckId: 0 });
  return out;
})();

// Per trump context: each type's effective suit, chain position (so a
// tractor is pairs on consecutive positions) and points, and the types
// of each effective suit in ascending order.
type Tables = {
  readonly es: Int8Array;
  readonly lv: Int8Array;
  readonly pt: Uint8Array;
  readonly suitAsc: ReadonlyArray<Int8Array>;
  readonly ntAsc: Int8Array; // non-trump types, ascending position
  readonly ntPts: Int8Array; // non-trump point types, most points first
  readonly maxLv: number;
};

const TABLES = new Map<string, Tables>();

function tablesFor(ctx: TrumpContext): Tables {
  const key = `${ctx.trumpRank}|${ctx.trumpSuit ?? '-'}`;
  const hit = TABLES.get(key);
  if (hit !== undefined) return hit;
  const es = new Int8Array(NT);
  const lv = new Int8Array(NT);
  const pt = new Uint8Array(NT);
  let maxLv = 0;
  for (let t = 0; t < NT; t++) {
    const c = TYPE_CARD[t]!;
    es[t] = isTrump(c, ctx) ? TR : SUIT_INDEX[(c as { suit: Suit }).suit];
    lv[t] = chainPosition(c, ctx);
    pt[t] = pointsForCard(c);
    if (lv[t]! > maxLv) maxLv = lv[t]!;
  }
  const byLv = (a: number, b: number): number => lv[a]! - lv[b]! || a - b;
  const suitAsc: Int8Array[] = [];
  for (let e = 0; e <= TR; e++) {
    const list: number[] = [];
    for (let t = 0; t < NT; t++) if (es[t] === e) list.push(t);
    list.sort(byLv);
    suitAsc.push(Int8Array.from(list));
  }
  const nt: number[] = [];
  for (let t = 0; t < NT; t++) if (es[t] !== TR) nt.push(t);
  nt.sort(byLv);
  const ntPts = nt.filter((t) => pt[t]! > 0).sort((a, b) => pt[b]! - pt[a]! || lv[a]! - lv[b]! || a - b);
  const tables: Tables = {
    es,
    lv,
    pt,
    suitAsc,
    ntAsc: Int8Array.from(nt),
    ntPts: Int8Array.from(ntPts),
    maxLv,
  };
  TABLES.set(key, tables);
  return tables;
}

// ---- the compact simulator --------------------------------------------------
//
// Module-level buffers: the bot runs on one thread, and a rollout must
// not allocate.

const H = new Uint8Array(4 * NT); // hand counts, seat * NT + type
const SC = new Uint8Array(4 * 5); // cards per seat per effective suit
const NC = new Int32Array(4); // cards per seat
const TK = new Uint8Array(NT); // taken while building one play
const RUN = new Int8Array(24); // pair type at each chain position
const PB: Int8Array[] = [new Int8Array(64), new Int8Array(64), new Int8Array(64), new Int8Array(64)];

let T: Tables = tablesFor({ trumpRank: '2', trumpSuit: 'spades' });
let P: ScoutParams = SCOUT_PARAMS;
let KITTY_PTS = 0;
let LL_TEAM = 0; // landlord's seat parity (seats 0/2 and 1/3 are partners)
let PLAYS = 0; // simulated plays so far

// The trick in progress: lead kind (0 single, 1 pair, 2 tractor,
// 3 throw), led suit, cards per play, pairs and longest tractor in the
// lead; the play currently winning, and the points on the table.
let Lkind = 0;
let Lsuit = 0;
let Lm = 0;
let Lpairs = 0;
let Lrun = 0;
let bestSeat = 0;
let bestSuit = 0;
let bestTop = 0;
let trickPts = 0;

// analyze(): suit of the play (-1 if mixed), pairs, longest run of
// pairs on consecutive positions, and the top position.
const ACNT = new Uint8Array(NT);
const AFLAG = new Uint8Array(24);
let A_suit = 0;
let A_pairs = 0;
let A_run = 0;
let A_top = 0;

function analyze(cards: Int8Array, len: number): void {
  const es = T.es;
  const lv = T.lv;
  if (len <= 2) {
    const a = cards[0]!;
    const b = cards[len - 1]!;
    A_suit = es[a] === es[b] ? es[a]! : -1;
    A_top = lv[a]! > lv[b]! ? lv[a]! : lv[b]!;
    A_pairs = len === 2 && a === b ? 1 : 0;
    A_run = A_pairs;
    return;
  }
  let suit = es[cards[0]!]!;
  let top = -1;
  for (let i = 0; i < len; i++) {
    const t = cards[i]!;
    ACNT[t] = ACNT[t]! + 1;
    if (es[t] !== suit) suit = -1;
    if (lv[t]! > top) top = lv[t]!;
  }
  let pairs = 0;
  for (let i = 0; i < len; i++) {
    const t = cards[i]!;
    if (ACNT[t]! >= 2) {
      pairs++;
      AFLAG[lv[t]!] = 1;
    }
    ACNT[t] = 0;
  }
  let run = 0;
  let cur = 0;
  for (let l = 0; l <= T.maxLv; l++) {
    if (AFLAG[l]) {
      cur++;
      if (cur > run) run = cur;
      AFLAG[l] = 0;
    } else cur = 0;
  }
  A_suit = suit;
  A_pairs = pairs;
  A_run = run;
  A_top = top;
}

function playPoints(cards: Int8Array, len: number): number {
  let p = 0;
  for (let i = 0; i < len; i++) p += T.pt[cards[i]!]!;
  return p;
}

function setLead(seat: number, cards: Int8Array, len: number): void {
  analyze(cards, len);
  Lsuit = T.es[cards[0]!]!;
  Lm = len;
  if (len === 1) Lkind = 0;
  else if (A_suit >= 0 && A_pairs * 2 === len && A_run === A_pairs) Lkind = A_pairs === 1 ? 1 : 2;
  else Lkind = 3;
  Lpairs = A_pairs;
  Lrun = A_run >= 2 ? A_run : 0;
  bestSeat = seat;
  bestSuit = Lsuit;
  bestTop = Lkind === 3 ? 99 : A_top;
}

// Does this follow take the trick from the current best? Leaves the
// play's analysis in A_*.
function beats(cards: Int8Array, len: number): boolean {
  analyze(cards, len);
  if (A_suit < 0) return false;
  if (A_suit !== Lsuit && A_suit !== TR) return false;
  if (Lkind === 1) {
    if (A_pairs !== 1) return false;
  } else if (Lkind === 2) {
    if (A_pairs !== Lpairs || A_run !== Lpairs) return false;
  } else if (Lkind === 3) {
    if (A_suit !== TR || Lsuit === TR) return false;
    if (A_pairs < Lpairs || A_run < Lrun) return false;
  }
  if (bestSuit === TR) return A_suit === TR && A_top > bestTop;
  return A_suit === TR || A_top > bestTop;
}

function removePlay(seat: number, cards: Int8Array, len: number): void {
  const b = seat * NT;
  const sb = seat * 5;
  const es = T.es;
  for (let i = 0; i < len; i++) {
    const t = cards[i]!;
    H[b + t] = H[b + t]! - 1;
    SC[sb + es[t]!] = SC[sb + es[t]!]! - 1;
  }
  NC[seat] = NC[seat]! - len;
}

// ---- selection helpers (respecting TK, the cards already chosen) ----

function availOf(b: number, t: number): number {
  return H[b + t]! - TK[t]!;
}

function lowestIn(b: number, e: number, avoidPoints: boolean): number {
  const arr = T.suitAsc[e]!;
  let fallback = -1;
  for (let i = 0; i < arr.length; i++) {
    const t = arr[i]!;
    if (availOf(b, t) <= 0) continue;
    if (!avoidPoints || T.pt[t] === 0) return t;
    if (fallback < 0) fallback = t;
  }
  return fallback;
}

function lowestAbove(b: number, e: number, x: number): number {
  const arr = T.suitAsc[e]!;
  for (let i = 0; i < arr.length; i++) {
    const t = arr[i]!;
    if (T.lv[t]! > x && availOf(b, t) > 0) return t;
  }
  return -1;
}

function lowestPairAbove(b: number, e: number, x: number): number {
  const arr = T.suitAsc[e]!;
  for (let i = 0; i < arr.length; i++) {
    const t = arr[i]!;
    if (T.lv[t]! > x && availOf(b, t) >= 2) return t;
  }
  return -1;
}

function hasAbove(b: number, e: number, x: number, need: number): boolean {
  const arr = T.suitAsc[e]!;
  for (let i = arr.length - 1; i >= 0; i--) {
    const t = arr[i]!;
    if (T.lv[t]! <= x) return false;
    if (H[b + t]! >= need) return true;
  }
  return false;
}

// Most points in suit e (lowest position among equals), or -1.
function pointCardIn(b: number, e: number): number {
  const arr = T.suitAsc[e]!;
  let best = -1;
  for (let i = 0; i < arr.length; i++) {
    const t = arr[i]!;
    if (T.pt[t] === 0 || availOf(b, t) <= 0) continue;
    if (best < 0 || T.pt[t]! > T.pt[best]!) best = t;
  }
  return best;
}

function lowestNonTrump(b: number, avoidPoints: boolean): number {
  const arr = T.ntAsc;
  let fallback = -1;
  for (let i = 0; i < arr.length; i++) {
    const t = arr[i]!;
    if (availOf(b, t) <= 0) continue;
    if (!avoidPoints || T.pt[t] === 0) return t;
    if (fallback < 0) fallback = t;
  }
  return fallback;
}

function nonTrumpPointCard(b: number): number {
  const arr = T.ntPts;
  for (let i = 0; i < arr.length; i++) {
    const t = arr[i]!;
    if (availOf(b, t) > 0) return t;
  }
  return -1;
}

// Pair types at each chain position of suit e (lowest type per position),
// then the start of the lowest run of k whose top is above minTop.
function findRun(b: number, e: number, k: number, minTop: number): number {
  RUN.fill(-1);
  const arr = T.suitAsc[e]!;
  for (let i = 0; i < arr.length; i++) {
    const t = arr[i]!;
    if (availOf(b, t) >= 2) {
      const l = T.lv[t]!;
      if (RUN[l]! < 0) RUN[l] = t;
    }
  }
  let run = 0;
  for (let l = 0; l <= T.maxLv; l++) {
    if (RUN[l]! >= 0) {
      run++;
      if (run >= k && l > minTop) return l - k + 1;
    } else run = 0;
  }
  return -1;
}

function put(out: Int8Array, k: number, t: number): number {
  out[k] = t;
  TK[t] = TK[t]! + 1;
  return k + 1;
}

function clearTaken(out: Int8Array, k: number): void {
  for (let i = 0; i < k; i++) TK[out[i]!] = 0;
}

function takePairs(out: Int8Array, k: number, b: number, e: number, maxPairs: number): number {
  const arr = T.suitAsc[e]!;
  let pairs = 0;
  for (let i = 0; i < arr.length && pairs < maxPairs; i++) {
    const t = arr[i]!;
    if (availOf(b, t) >= 2) {
      k = put(out, k, t);
      k = put(out, k, t);
      pairs++;
    }
  }
  return k;
}

// Up to `need` more cards of suit e: lowest non-point first, or (dump)
// points first.
function fillSuit(out: Int8Array, k: number, need: number, b: number, e: number, dump: boolean): number {
  const arr = T.suitAsc[e]!;
  const end = k + need;
  if (dump) {
    while (k < end) {
      const t = pointCardIn(b, e);
      if (t < 0) break;
      k = put(out, k, t);
    }
  }
  for (let pass = 0; pass < 2 && k < end; pass++) {
    for (let i = 0; i < arr.length && k < end; i++) {
      const t = arr[i]!;
      if ((T.pt[t] === 0) !== (pass === 0)) continue;
      while (k < end && availOf(b, t) > 0) k = put(out, k, t);
    }
  }
  return k;
}

// Up to `need` more cards from anywhere: cheap non-trumps first (or
// point cards first when dumping), trumps last, lowest first.
function fillAny(out: Int8Array, k: number, need: number, b: number, dump: boolean): number {
  const end = k + need;
  if (dump) {
    const arr = T.ntPts;
    for (let i = 0; i < arr.length && k < end; i++) {
      const t = arr[i]!;
      while (k < end && availOf(b, t) > 0) k = put(out, k, t);
    }
  }
  const nt = T.ntAsc;
  for (let pass = 0; pass < 2 && k < end; pass++) {
    for (let i = 0; i < nt.length && k < end; i++) {
      const t = nt[i]!;
      if ((T.pt[t] === 0) !== (pass === 0)) continue;
      while (k < end && availOf(b, t) > 0) k = put(out, k, t);
    }
  }
  const tr = T.suitAsc[TR]!;
  for (let i = 0; i < tr.length && k < end; i++) {
    const t = tr[i]!;
    while (k < end && availOf(b, t) > 0) k = put(out, k, t);
  }
  return k;
}

// Could an opponent still to play after position `pos` take the trick?
// Reads the world's hands (rollouts are clairvoyant).
function threatAfter(seat: number, pos: number): boolean {
  for (let p = pos + 1; p < 4; p++) {
    const s = (seat + p - pos) & 3;
    if (((s ^ seat) & 1) === 0) continue;
    const b = s * NT;
    const sb = s * 5;
    if (SC[sb + Lsuit]! > 0) {
      if (bestSuit !== Lsuit) continue;
      if (Lkind === 0 && hasAbove(b, Lsuit, bestTop, 1)) return true;
      if (Lkind === 1 && hasAbove(b, Lsuit, bestTop, 2)) return true;
    } else if (Lsuit !== TR && SC[sb + TR]! >= Lm) {
      const x = bestSuit === TR ? bestTop : -1;
      if (Lkind === 0 && hasAbove(b, TR, x, 1)) return true;
      if (Lkind === 1 && hasAbove(b, TR, x, 2)) return true;
      if (Lkind >= 2 && bestSuit !== TR) return true;
    }
  }
  return false;
}

// Follow modes for the root's heuristic candidates: 0 the policy,
// 1 never win (lowest), 2 dump points, 3 win if possible.
let FOLLOW_MODE = 0;

// Could an opponent still to play after `pos` beat a single of suit e at
// position x (by following higher, or by ruffing a plain suit)?
function oppAfterBeats(seat: number, pos: number, e: number, x: number): boolean {
  for (let p = pos + 1; p < 4; p++) {
    const s = (seat + p - pos) & 3;
    if (((s ^ seat) & 1) === 0) continue;
    if (SC[s * 5 + e]! > 0) {
      if (hasAbove(s * NT, e, x, 1)) return true;
    } else if (e !== TR && SC[s * 5 + TR]! > 0) return true;
  }
  return false;
}

function highestIn(b: number, e: number): number {
  const arr = T.suitAsc[e]!;
  for (let i = arr.length - 1; i >= 0; i--) if (H[b + arr[i]!]! > 0) return arr[i]!;
  return -1;
}

function followSingle(seat: number, pos: number, out: Int8Array): number {
  const b = seat * NT;
  const sb = seat * 5;
  const pw = ((bestSeat ^ seat) & 1) === 0;
  const last = pos === 3;
  let t = -1;
  if (SC[sb + Lsuit]! > 0) {
    if (pw) {
      const threat = !last && threatAfter(seat, pos);
      if (!threat) t = pointCardIn(b, Lsuit);
      else if (P.smartBeat && bestSuit === Lsuit && trickPts >= 5) {
        // Take over the partner's trick with a card nobody after can beat.
        const hi = highestIn(b, Lsuit);
        if (T.lv[hi]! > bestTop && !oppAfterBeats(seat, pos, Lsuit, T.lv[hi]!)) t = hi;
      }
      if (t < 0) t = lowestIn(b, Lsuit, true);
    } else {
      if (bestSuit === Lsuit) {
        t = lowestAbove(b, Lsuit, bestTop);
        if (t >= 0 && P.smartBeat && !last && oppAfterBeats(seat, pos, Lsuit, T.lv[t]!)) {
          // The cheap winner would be overtaken: win with the top card
          // if nobody after can beat it, else keep the high cards.
          const hi = highestIn(b, Lsuit);
          t = oppAfterBeats(seat, pos, Lsuit, T.lv[hi]!) ? -1 : hi;
        }
      }
      if (t < 0) t = lowestIn(b, Lsuit, true);
    }
  } else if (pw) {
    if (last || !threatAfter(seat, pos)) t = nonTrumpPointCard(b);
    if (t < 0) t = lowestNonTrump(b, true);
    if (t < 0) t = lowestIn(b, TR, false);
  } else {
    if (SC[sb + TR]! > 0 && (trickPts >= 10 || (last && trickPts >= 5))) {
      t = bestSuit === TR ? lowestAbove(b, TR, bestTop) : lowestIn(b, TR, false);
    }
    if (t < 0) t = lowestNonTrump(b, true);
    if (t < 0) t = lowestIn(b, TR, false);
  }
  out[0] = t;
  return 1;
}

// Trumps covering a pair, tractor or throw lead, or 0 if none.
function trumpResponse(out: Int8Array, b: number): number {
  const minTop = bestSuit === TR ? bestTop : -1;
  let k = 0;
  if (Lkind === 1) {
    const t = lowestPairAbove(b, TR, minTop);
    if (t < 0) return 0;
    k = put(out, k, t);
    return put(out, k, t);
  }
  if (Lkind === 2) {
    const st = findRun(b, TR, Lpairs, minTop);
    if (st < 0) return 0;
    for (let i = 0; i < Lpairs; i++) {
      const t = RUN[st + i]!;
      k = put(out, k, t);
      k = put(out, k, t);
    }
    return k;
  }
  let pairsNeeded = Lpairs;
  if (Lrun >= 2) {
    const st = findRun(b, TR, Lrun, -1);
    if (st < 0) return 0;
    for (let i = 0; i < Lrun; i++) {
      const t = RUN[st + i]!;
      k = put(out, k, t);
      k = put(out, k, t);
    }
    pairsNeeded -= Lrun;
  }
  if (pairsNeeded > 0) {
    const before = k;
    k = takePairs(out, k, b, TR, pairsNeeded);
    if (k - before < 2 * pairsNeeded) return k === 0 ? 0 : -k;
  }
  k = fillSuit(out, k, Lm - k, b, TR, false);
  return k === Lm ? k : -k;
}

function followMulti(seat: number, pos: number, out: Int8Array): number {
  const b = seat * NT;
  const sb = seat * 5;
  const pw = ((bestSeat ^ seat) & 1) === 0;
  const last = pos === 3;
  const dump = FOLLOW_MODE === 2 || (FOLLOW_MODE === 0 && pw && (last || !threatAfter(seat, pos)));
  const tryWin = FOLLOW_MODE === 3 || (FOLLOW_MODE === 0 && !pw);
  const c = SC[sb + Lsuit]!;
  let k = 0;
  if (c > 0) {
    if (Lkind === 1) {
      if (c >= 2) {
        let t = -1;
        if (tryWin && bestSuit === Lsuit) t = lowestPairAbove(b, Lsuit, bestTop);
        if (t < 0) t = lowestPairAbove(b, Lsuit, -1);
        if (t >= 0) {
          out[0] = t;
          out[1] = t;
          return 2;
        }
      }
    } else if (Lkind === 2) {
      if (c >= Lm) {
        let st = -1;
        if (tryWin && bestSuit === Lsuit) st = findRun(b, Lsuit, Lpairs, bestTop);
        if (st < 0) st = findRun(b, Lsuit, Lpairs, -1);
        if (st >= 0) {
          for (let i = 0; i < Lpairs; i++) {
            out[k++] = RUN[st + i]!;
            out[k++] = RUN[st + i]!;
          }
          return k;
        }
      }
      k = takePairs(out, k, b, Lsuit, Lpairs);
    } else {
      k = takePairs(out, k, b, Lsuit, Lpairs);
    }
    k = fillSuit(out, k, Lm - k, b, Lsuit, dump);
    if (k < Lm) k = fillAny(out, k, Lm - k, b, dump);
    clearTaken(out, k);
    return k;
  }
  // Void in the led suit: trump in when the trick is worth it.
  const worth =
    FOLLOW_MODE === 3 ||
    (FOLLOW_MODE === 0 && !pw && (trickPts >= 10 || (last && trickPts >= 5)));
  if (worth && Lsuit !== TR && SC[sb + TR]! >= Lm) {
    const r = trumpResponse(out, b);
    if (r > 0) {
      clearTaken(out, r);
      const sAsuit = A_suit;
      const sApairs = A_pairs;
      const sArun = A_run;
      const sAtop = A_top;
      const ok = beats(out, r);
      A_suit = sAsuit;
      A_pairs = sApairs;
      A_run = sArun;
      A_top = sAtop;
      if (ok) return r;
    } else if (r < 0) clearTaken(out, -r);
  }
  k = fillAny(out, 0, Lm, b, dump);
  clearTaken(out, k);
  return k;
}

function othersAbove(seat: number, e: number, x: number, need: number): boolean {
  for (let s = 0; s < 4; s++) {
    if (s === seat) continue;
    if (SC[s * 5 + e]! === 0) continue;
    if (hasAbove(s * NT, e, x, need)) return true;
  }
  return false;
}

function oppCanRuff(seat: number, e: number): boolean {
  const o1 = (seat + 1) & 3;
  const o2 = (seat + 3) & 3;
  return (SC[o1 * 5 + e] === 0 && SC[o1 * 5 + TR]! > 0) || (SC[o2 * 5 + e] === 0 && SC[o2 * 5 + TR]! > 0);
}

function simLead(seat: number, out: Int8Array): number {
  const b = seat * NT;
  const sb = seat * 5;
  // 1. The longest non-trump tractor.
  let bestE = -1;
  let bestSt = -1;
  let bestK = 1;
  for (let e = 0; e < 4; e++) {
    if (SC[sb + e]! < 4) continue;
    findRun(b, e, 99, -1);
    let run = 0;
    for (let l = 0; l <= T.maxLv; l++) {
      if (RUN[l]! >= 0) {
        run++;
        if (run > bestK) {
          bestK = run;
          bestE = e;
          bestSt = l - run + 1;
        }
      } else run = 0;
    }
  }
  if (bestE >= 0) {
    findRun(b, bestE, 99, -1);
    let k = 0;
    for (let i = 0; i < bestK; i++) {
      out[k++] = RUN[bestSt + i]!;
      out[k++] = RUN[bestSt + i]!;
    }
    return k;
  }
  // 2. A pair or single no other hand can beat, nobody able to ruff.
  let surePair = -1;
  let sureSingle = -1;
  for (let e = 0; e < 4; e++) {
    if (SC[sb + e]! === 0) continue;
    const arr = T.suitAsc[e]!;
    let top = -1;
    for (let i = arr.length - 1; i >= 0; i--) {
      if (H[b + arr[i]!]! > 0) {
        top = arr[i]!;
        break;
      }
    }
    if (top < 0 || oppCanRuff(seat, e)) continue;
    if (othersAbove(seat, e, T.lv[top]!, 1)) continue;
    if (H[b + top]! >= 2) {
      if (surePair < 0 || T.pt[top]! > T.pt[surePair]!) surePair = top;
    } else if (sureSingle < 0 || T.pt[top]! > T.pt[sureSingle]!) sureSingle = top;
  }
  if (surePair >= 0) {
    out[0] = surePair;
    out[1] = surePair;
    return 2;
  }
  if (sureSingle >= 0) {
    out[0] = sureSingle;
    return 1;
  }
  const pa = seat ^ 2;
  const o1 = (seat + 1) & 3;
  const o2 = (seat + 3) & 3;
  // 2a. Draw trumps with a top trump while clearly longer in them.
  if (P.trumpLead) {
    const mine = SC[sb + TR]!;
    const t1 = SC[o1 * 5 + TR]!;
    const t2 = SC[o2 * 5 + TR]!;
    if (t1 + t2 > 0 && mine >= Math.max(t1, t2) + 2) {
      const top = highestIn(b, TR);
      if (!othersAbove(seat, TR, T.lv[top]! - 1, 1)) {
        out[0] = top;
        return 1;
      }
    }
  }
  // 2b. A point card into a plain suit the partner wins outright.
  if (P.feed) {
    for (let e = 0; e < 4; e++) {
      if (SC[sb + e]! === 0 || SC[pa * 5 + e]! === 0 || oppCanRuff(seat, e)) continue;
      const ph = highestIn(pa * NT, e);
      const x = T.lv[ph]! - 1;
      if (hasAbove(o1 * NT, e, x, 1) || hasAbove(o2 * NT, e, x, 1)) continue;
      const t = pointCardIn(b, e);
      if (t >= 0) {
        out[0] = t;
        return 1;
      }
    }
  }
  // 3. A suit the partner can ruff and the opponents must follow.
  for (let e = 0; e < 4; e++) {
    if (SC[sb + e]! === 0) continue;
    if (SC[pa * 5 + e] === 0 && SC[pa * 5 + TR]! > 0 && SC[o1 * 5 + e]! > 0 && SC[o2 * 5 + e]! > 0) {
      out[0] = lowestIn(b, e, true);
      return 1;
    }
  }
  // 4. The highest non-trump pair.
  let hp = -1;
  for (let e = 0; e < 4; e++) {
    const arr = T.suitAsc[e]!;
    for (let i = arr.length - 1; i >= 0; i--) {
      const t = arr[i]!;
      if (H[b + t]! >= 2) {
        if (hp < 0 || T.lv[t]! > T.lv[hp]!) hp = t;
        break;
      }
    }
  }
  if (hp >= 0) {
    out[0] = hp;
    out[1] = hp;
    return 2;
  }
  // 5. A low non-trump, non-point card; then any non-trump; then trump.
  let t = lowestNonTrump(b, true);
  if (t < 0) t = lowestIn(b, TR, false);
  out[0] = t;
  return 1;
}

// Plays the hand out from a trick in progress (plays 0..pos-1 made, the
// lead set up) and returns the attackers' final total.
function playOut(leader: number, pos: number, atk0: number): number {
  let atk = atk0;
  let lead = leader;
  for (let guard = 0; guard < 64; guard++) {
    for (let p = pos; p < 4; p++) {
      const s = (lead + p) & 3;
      if (NC[s]! < Lm) return atk;
      const out = PB[p]!;
      const len = Lkind === 0 ? followSingle(s, p, out) : followMulti(s, p, out);
      removePlay(s, out, len);
      trickPts += playPoints(out, len);
      if (beats(out, len)) {
        bestSeat = s;
        bestSuit = A_suit;
        bestTop = A_top;
      }
      PLAYS++;
    }
    const w = bestSeat;
    const atkWon = (w & 1) !== LL_TEAM;
    if (atkWon) atk += trickPts;
    if (NC[w]! <= 0) {
      if (atkWon) atk += KITTY_PTS * 2 * Lm;
      return atk;
    }
    lead = w;
    const out = PB[0]!;
    const len = simLead(lead, out);
    removePlay(lead, out, len);
    setLead(lead, out, len);
    trickPts = playPoints(out, len);
    PLAYS++;
    pos = 1;
  }
  return atk;
}

function utility(atk: number, iAttack: boolean, p: ScoutParams): number {
  // computeHandResult, inlined.
  let win: boolean;
  let delta: number;
  if (atk < 80) {
    win = !iAttack;
    delta = atk === 0 ? 3 : atk < 40 ? 2 : 1;
  } else {
    win = iAttack;
    delta = atk < 120 ? 0 : atk < 160 ? 1 : atk < 200 ? 2 : 3;
  }
  return (iAttack ? atk : -atk) + (win ? 1 : -1) * (p.winWeight + p.levelWeight * delta);
}

// ---- worlds -------------------------------------------------------------------

type World = {
  readonly h: Uint8Array;
  readonly sc: Uint8Array;
  readonly nc: Int32Array;
  readonly kittyPts: number;
};

type Info = {
  readonly me: number;
  readonly mine: Uint8Array;
  readonly free: ReadonlyArray<number>; // unseen types, one entry per copy
  readonly pinned: ReadonlyArray<readonly [number, number]>; // [type, seat]
  readonly pinnedOrKitty: ReadonlyArray<readonly [number, number]>;
  readonly sizes: ReadonlyArray<number>; // 0 for me
  readonly kittyUnknown: number;
  readonly knownKittyPts: number;
  readonly voids: ReadonlyArray<number>; // effective-suit bitmasks
  readonly noPair: ReadonlyArray<number>;
  readonly seed: number;
};

function cardId(c: Card): number {
  return typeOf(c) * 2 + (c.deckId & 1);
}

function buildInfo(
  state: GameState,
  seat: Seat,
  mineCards: ReadonlyArray<Card>,
  myKitty: ReadonlyArray<Card> | null,
): Info {
  const hand = state.currentHand!;
  const known = new Uint8Array(NT * 2);
  let h = 0x811c9dc5;
  const mix = (v: number): void => {
    h = Math.imul(h ^ (v & 0xffff), 0x01000193) >>> 0;
  };
  const mine = new Uint8Array(NT);
  const ids = mineCards.map(cardId).sort((a, b) => a - b);
  for (const id of ids) {
    known[id] = 1;
    mine[id >> 1] = mine[id >> 1]! + 1;
    mix(id);
  }
  mix(0xfe);
  const voids = [0, 0, 0, 0];
  const noPair = [0, 0, 0, 0];
  const scan = (plays: ReadonlyArray<{ seat: Seat; cards: ReadonlyArray<Card> }>): void => {
    const lead = plays[0];
    if (lead === undefined) return;
    for (const p of plays) {
      mix(0xa0 + p.seat);
      for (const c of p.cards) {
        known[cardId(c)] = 1;
        mix(cardId(c));
      }
    }
    const led = T.es[typeOf(lead.cards[0]!)]!;
    const cnt = new Map<number, number>();
    for (const c of lead.cards) cnt.set(typeOf(c), (cnt.get(typeOf(c)) ?? 0) + 1);
    let demanded = 0;
    for (const v of cnt.values()) if (v >= 2) demanded++;
    for (let i = 1; i < plays.length; i++) {
      const p = plays[i]!;
      const inLed = p.cards.filter((c) => T.es[typeOf(c)] === led);
      if (inLed.length < p.cards.length) voids[p.seat] = voids[p.seat]! | (1 << led);
      if (demanded > 0) {
        const pc = new Map<number, number>();
        let pairs = 0;
        for (const c of inLed) {
          const v = (pc.get(typeOf(c)) ?? 0) + 1;
          pc.set(typeOf(c), v);
          if (v === 2) pairs++;
        }
        if (pairs < demanded) noPair[p.seat] = noPair[p.seat]! | (1 << led);
      }
    }
  };
  for (const t of hand.tricks) scan(t.plays);
  if (hand.currentTrick !== null) scan(hand.currentTrick.plays);
  let knownKittyPts = 0;
  if (myKitty !== null) {
    mix(0xfd);
    for (const c of myKitty) {
      known[cardId(c)] = 1;
      knownKittyPts += pointsForCard(c);
    }
  }
  const owner = new Map<number, Seat>();
  for (const d of hand.declarationLog) for (const c of d.cards) owner.set(cardId(c), d.seat);
  const free: number[] = [];
  const pinned: Array<readonly [number, number]> = [];
  const pinnedOrKitty: Array<readonly [number, number]> = [];
  const iAmLandlord = myKitty !== null;
  for (let id = 0; id < NT * 2; id++) {
    if (known[id]) continue;
    const t = id >> 1;
    const o = owner.get(id);
    if (o === undefined || o === seat) free.push(t);
    else if (o === hand.landlord && !iAmLandlord) pinnedOrKitty.push([t, o]);
    else pinned.push([t, o]);
  }
  const sizes = [0, 0, 0, 0];
  for (let s = 0; s < 4; s++) {
    sizes[s] = s === seat ? 0 : (hand.hands[s] ?? []).length;
    mix(0xb0 + sizes[s]!);
  }
  mix(seat);
  mix(hand.landlord ?? 7);
  return {
    me: seat,
    mine,
    free,
    pinned,
    pinnedOrKitty,
    sizes,
    kittyUnknown: iAmLandlord ? 0 : hand.kitty.length,
    knownKittyPts,
    voids,
    noPair,
    seed: h >>> 0,
  };
}

// One assignment of the unseen cards: most constrained suit first, each
// card to a holder that can take it with probability proportional to
// its room. Holder 4 is the kitty. Pair shortfalls are then repaired by
// swaps that break no other constraint.
function dealWorld(info: Info, rng: () => number): World {
  const me = info.me;
  const h = new Uint8Array(4 * NT);
  const kit = new Uint8Array(NT);
  const pin = new Uint8Array(5 * NT);
  const accepts = (i: number, e: number): boolean => i === 4 || ((info.voids[i]! >> e) & 1) === 0;
  const free = info.free.slice();
  for (let attempt = 0; attempt < 4; attempt++) {
    h.fill(0);
    kit.fill(0);
    pin.fill(0);
    for (let t = 0; t < NT; t++) h[me * NT + t] = info.mine[t]!;
    const room = [info.sizes[0]!, info.sizes[1]!, info.sizes[2]!, info.sizes[3]!, info.kittyUnknown];
    room[me] = 0;
    const give = (i: number, t: number): void => {
      if (i === 4) kit[t] = kit[t]! + 1;
      else h[i * NT + t] = h[i * NT + t]! + 1;
      room[i] = room[i]! - 1;
    };
    for (const [t, s] of info.pinned) {
      const i = room[s]! > 0 ? s : 4;
      give(i, t);
      pin[i * NT + t] = pin[i * NT + t]! + 1;
    }
    for (const [t, s] of info.pinnedOrKitty) {
      const total = room[s]! + room[4]!;
      if (total <= 0) continue;
      const i = rng() * total < room[s]! ? s : 4;
      give(i, t);
      pin[i * NT + t] = pin[i * NT + t]! + 1;
    }
    for (let i = free.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const x = free[i]!;
      free[i] = free[j]!;
      free[j] = x;
    }
    // Suits fewest holders can take go first.
    const reach = [0, 0, 0, 0, 0];
    for (let e = 0; e <= TR; e++) {
      for (let i = 0; i <= 4; i++) if (i !== me && room[i]! > 0 && accepts(i, e)) reach[e] = reach[e]! + 1;
    }
    const suitOrder = [0, 1, 2, 3, 4].sort((a, b) => reach[a]! - reach[b]! || a - b);
    let relaxed = false;
    for (const e of suitOrder) {
      for (const t of free) {
        if (T.es[t] !== e) continue;
        let total = 0;
        for (let i = 0; i <= 4; i++) if (i !== me && room[i]! > 0 && accepts(i, e)) total += room[i]!;
        let target = -1;
        if (total > 0) {
          let r = rng() * total;
          for (let i = 0; i <= 4; i++) {
            if (i === me || room[i]! <= 0 || !accepts(i, e)) continue;
            target = i;
            r -= room[i]!;
            if (r < 0) break;
          }
        } else {
          relaxed = true;
          for (let i = 0; i <= 4; i++) {
            if (i !== me && room[i]! > 0) {
              target = i;
              break;
            }
          }
        }
        if (target >= 0) give(target, t);
      }
    }
    if (!relaxed) break;
  }
  // Pair shortfalls: a seat shown to hold no pair of a suit gives one copy
  // of each such pair away for a card that breaks nothing.
  const countOf = (i: number, t: number): number => (i === 4 ? kit[t]! : h[i * NT + t]!);
  const add = (i: number, t: number, d: number): void => {
    if (i === 4) kit[t] = kit[t]! + d;
    else h[i * NT + t] = h[i * NT + t]! + d;
  };
  const sizeOf = (i: number): number => (i === 4 ? info.kittyUnknown : info.sizes[i]!);
  for (let s = 0; s < 4; s++) {
    if (s === me || info.noPair[s] === 0) continue;
    for (let t = 0; t < NT; t++) {
      if (h[s * NT + t]! < 2 || ((info.noPair[s]! >> T.es[t]!) & 1) === 0) continue;
      if (h[s * NT + t]! - pin[s * NT + t]! < 1) continue;
      const e = T.es[t]!;
      for (let tries = 0; tries < 40; tries++) {
        const j = Math.floor(rng() * 5);
        if (j === s || j === me || sizeOf(j) === 0) continue;
        if (!accepts(j, e)) continue;
        if (j < 4 && ((info.noPair[j]! >> e) & 1) === 1 && countOf(j, t) >= 1) continue;
        let r = Math.floor(rng() * sizeOf(j));
        let u = -1;
        for (let x = 0; x < NT; x++) {
          r -= countOf(j, x);
          if (r < 0) {
            u = x;
            break;
          }
        }
        if (u < 0 || u === t) continue;
        if (countOf(j, u) - pin[j * NT + u]! < 1) continue;
        const eu = T.es[u]!;
        if (((info.voids[s]! >> eu) & 1) === 1) continue;
        if (((info.noPair[s]! >> eu) & 1) === 1 && h[s * NT + u]! >= 1) continue;
        add(s, t, -1);
        add(s, u, 1);
        add(j, t, 1);
        add(j, u, -1);
        break;
      }
    }
  }
  const sc = new Uint8Array(20);
  const nc = new Int32Array(4);
  for (let s = 0; s < 4; s++) {
    for (let t = 0; t < NT; t++) {
      const v = h[s * NT + t]!;
      if (v === 0) continue;
      sc[s * 5 + T.es[t]!] = sc[s * 5 + T.es[t]!]! + v;
      nc[s] = nc[s]! + v;
    }
  }
  let kittyPts = info.knownKittyPts;
  if (info.kittyUnknown > 0) {
    kittyPts = 0;
    for (let t = 0; t < NT; t++) kittyPts += kit[t]! * T.pt[t]!;
  }
  return { h, sc, nc, kittyPts };
}

function loadWorld(w: World): void {
  H.set(w.h);
  SC.set(w.sc);
  NC.set(w.nc);
  KITTY_PTS = w.kittyPts;
}

// ---- the play search ----------------------------------------------------------

type Cand = { readonly cards: ReadonlyArray<Card>; readonly types: Int8Array };

function toTypes(cards: ReadonlyArray<Card>): Int8Array {
  const out = new Int8Array(cards.length);
  for (let i = 0; i < cards.length; i++) out[i] = typeOf(cards[i]!);
  return out;
}

function typesKey(types: Int8Array): string {
  return Array.from(types)
    .sort((a, b) => a - b)
    .join(',');
}

// Real cards from `myCards` for a list of types.
function cardsForTypes(myCards: ReadonlyArray<Card>, types: Int8Array, len: number): Card[] | null {
  const used = new Set<number>();
  const out: Card[] = [];
  for (let i = 0; i < len; i++) {
    const t = types[i]!;
    let found = -1;
    for (let j = 0; j < myCards.length; j++) {
      if (!used.has(j) && typeOf(myCards[j]!) === t) {
        found = j;
        break;
      }
    }
    if (found < 0) return null;
    used.add(found);
    out.push(myCards[found]!);
  }
  return out;
}

type Root = {
  readonly me: number;
  readonly leader: number;
  readonly pos: number;
  readonly prior: ReadonlyArray<Int8Array>;
  readonly atk0: number;
};

// Sets up the trick as it stands, before this seat's play.
function setupRoot(root: Root): void {
  if (root.pos === 0) return;
  const lead = root.prior[0]!;
  setLead(root.leader, lead, lead.length);
  trickPts = playPoints(lead, lead.length);
  for (let i = 1; i < root.prior.length; i++) {
    const p = root.prior[i]!;
    trickPts += playPoints(p, p.length);
    if (beats(p, p.length)) {
      bestSeat = (root.leader + i) & 3;
      bestSuit = A_suit;
      bestTop = A_top;
    }
  }
}

function rolloutCandidate(w: World, root: Root, cand: Int8Array): number {
  loadWorld(w);
  const len = cand.length;
  removePlay(root.me, cand, len);
  if (root.pos === 0) {
    setLead(root.me, cand, len);
    trickPts = playPoints(cand, len);
  } else {
    setupRoot(root);
    trickPts += playPoints(cand, len);
    if (beats(cand, len)) {
      bestSeat = root.me;
      bestSuit = A_suit;
      bestTop = A_top;
    }
  }
  PLAYS++;
  return playOut(root.leader, root.pos + 1, root.atk0);
}

function scoutPlay(state: GameState, seat: Seat, params: ScoutParams): BotAction {
  const t0 = nowMs();
  const hand = state.currentHand!;
  const myCards = hand.hands[seat] ?? [];
  const ctx: TrumpContext = { trumpRank: hand.trumpRank!, trumpSuit: hand.trumpSuit };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;
  const isLead = trick === null || trick.plays.length === 0;
  T = tablesFor(ctx);

  const cands: Cand[] = [];
  const seen = new Set<string>();
  const consider = (cards: ReadonlyArray<Card> | null): void => {
    if (cards === null || cards.length === 0) return;
    const types = toTypes(cards);
    const key = typesKey(types);
    if (seen.has(key)) return;
    seen.add(key);
    cands.push({ cards, types });
  };

  const myKitty = hand.landlord === seat ? hand.kitty : [];
  const base = enumerateCandidates(state, seat, {
    includeThrows: isLead,
    myKitty,
    maxCandidates: isLead ? 256 : 96,
  });
  // Singles are thinned: per effective suit the lowest, the lowest
  // without points, the highest, the cheapest that beats the trick so
  // far, and the point cards (one per point value).
  const singles: Card[][] = [[], [], [], [], []];
  for (const c of base) {
    if (c.cards.length > 1) consider(c.cards);
    else singles[T.es[typeOf(c.cards[0]!)]!]!.push(c.cards[0]!);
  }
  // The single winning the trick so far, when a single was led.
  let beatSuit = -1;
  let beatTop = -1;
  if (!isLead && trick!.plays[0]!.cards.length === 1) {
    for (const p of trick!.plays) {
      const t = typeOf(p.cards[0]!);
      const e = T.es[t]!;
      if (beatSuit < 0 || (e === TR && beatSuit !== TR) || (e === beatSuit && T.lv[t]! > beatTop)) {
        beatSuit = e;
        beatTop = T.lv[t]!;
      }
    }
  }
  for (let e = 0; e <= TR; e++) {
    const list = singles[e]!;
    if (list.length === 0) continue;
    list.sort((a, b) => T.lv[typeOf(a)]! - T.lv[typeOf(b)]!);
    consider([list[0]!]);
    const np = list.find((c) => pointsForCard(c) === 0);
    if (np !== undefined) consider([np]);
    consider([list[list.length - 1]!]);
    for (const v of [5, 10]) {
      const pc = list.find((c) => pointsForCard(c) === v);
      if (pc !== undefined) consider([pc]);
    }
    if (beatSuit >= 0 && (e === beatSuit || (e === TR && beatSuit !== TR))) {
      const b = list.find((c) => e !== beatSuit || T.lv[typeOf(c)]! > beatTop);
      if (b !== undefined) consider([b]);
    }
  }
  if (cands.length === 0) {
    // Cannot happen with a legal position; play anything legal.
    const any = base[0]?.cards ?? [myCards[0]!];
    return { kind: 'play_cards', cards: any };
  }
  // One distinct legal move: nothing to search.
  if (cands.length === 1) return { kind: 'play_cards', cards: cands[0]!.cards };

  const info = buildInfo(state, seat, myCards, hand.landlord === seat ? hand.kitty : null);
  const rng = mulberry32(info.seed);
  const worlds: World[] = [];
  const worldAt = (i: number): World => {
    while (worlds.length <= i) worlds.push(dealWorld(info, rng));
    return worlds[i]!;
  };

  const prior: Int8Array[] = [];
  let leader = seat;
  if (!isLead) {
    leader = trick!.leader;
    for (const p of trick!.plays) prior.push(toTypes(p.cards));
  }
  const root: Root = { me: seat, leader, pos: prior.length, prior, atk0: hand.attackerPoints };
  LL_TEAM = hand.landlord! & 1;

  // Multi-card follows: the enumerated list is capped, so add the
  // policy's own follows (lowest, point dump, win) for this hand.
  if (!isLead && trick!.plays[0]!.cards.length > 1) {
    loadWorld(worldAt(0));
    setupRoot(root);
    const buf = new Int8Array(64);
    for (const mode of [0, 1, 2, 3]) {
      FOLLOW_MODE = mode;
      const len = followMulti(seat, root.pos, buf);
      FOLLOW_MODE = 0;
      const cards = cardsForTypes(myCards, buf, len);
      if (cards !== null && legalFollow(state, seat, cards, ctx, n)) consider(cards);
    }
  }
  if (cands.length === 1) return { kind: 'play_cards', cards: cands[0]!.cards };

  const iAttack = (seat & 1) !== LL_TEAM;
  const N = cands.length;
  const sum = new Float64Array(N);
  const cnt = new Int32Array(N);
  let alive = cands.map((_, i) => i);
  const start = PLAYS;
  let nextWorld = 0;
  let timedOut = false;
  const rounds = Math.max(1, Math.ceil(Math.log2(N)));
  for (let round = 0; round < rounds && alive.length > 1 && !timedOut; round++) {
    const spent0 = PLAYS - start;
    const share = (params.budget - spent0) / (rounds - round);
    let worldsThisRound = 0;
    while (nextWorld < params.maxWorlds) {
      const w = worldAt(nextWorld++);
      for (const ci of alive) {
        const atk = rolloutCandidate(w, root, cands[ci]!.types);
        sum[ci] = sum[ci]! + utility(atk, iAttack, params);
        cnt[ci] = cnt[ci]! + 1;
        if (nowMs() - t0 > params.hardMs) {
          timedOut = true;
          break;
        }
      }
      worldsThisRound++;
      if (timedOut) break;
      if (round === 0 && worldsThisRound < params.minWorlds) continue;
      if (PLAYS - start - spent0 >= share) break;
      if (nowMs() - t0 > params.softMs) {
        timedOut = true;
        break;
      }
    }
    if (timedOut || round === rounds - 1 || nextWorld >= params.maxWorlds) break;
    // Every candidate scored the same on every world so far (moves that
    // differ only in irrelevant cards): more worlds will not separate them.
    if (round === 0 && alive.every((ci) => sum[ci] === sum[alive[0]!])) break;
    alive.sort((a, b) => sum[b]! / cnt[b]! - sum[a]! / cnt[a]! || a - b);
    alive = alive.slice(0, Math.max(2, Math.ceil(alive.length / 2)));
  }
  let best = alive[0]!;
  let bestMean = -Infinity;
  for (const ci of alive) {
    if (cnt[ci]! === 0) continue;
    const m = sum[ci]! / cnt[ci]!;
    if (m > bestMean + 1e-9) {
      bestMean = m;
      best = ci;
    }
  }
  return { kind: 'play_cards', cards: cands[best]!.cards };
}

function legalFollow(
  state: GameState,
  seat: Seat,
  cards: ReadonlyArray<Card>,
  ctx: TrumpContext,
  n: number,
): boolean {
  const hand = state.currentHand!;
  const lead = hand.currentTrick!.plays[0]!.cards;
  const mine = hand.hands[seat] ?? [];
  const cls = classifyCombo(lead, ctx, n);
  if (cls.ok) return validateFollow(cls.combo, cards, mine, ctx, n).ok;
  const d = decomposeThrow(lead, ctx, n);
  if (!d.ok) return false;
  return validateFollowThrow(d.throw, cards, mine, ctx, n).ok;
}

// ---- burial ---------------------------------------------------------------------

function scoutBury(state: GameState, seat: Seat, hand: HandState, params: ScoutParams): BotAction {
  const t0 = nowMs();
  const ctx: TrumpContext = { trumpRank: hand.trumpRank!, trumpSuit: hand.trumpSuit };
  const kittySize = state.config.kittySize;
  const myCards = hand.hands[seat] ?? [];
  T = tablesFor(ctx);
  const options: Card[][] = [];
  const seen = new Set<string>();
  for (const b of [buryVoid(myCards, ctx, kittySize), buryKeep(myCards, ctx, kittySize), buryLow(myCards, ctx, kittySize)]) {
    if (b.length !== kittySize) continue;
    const key = typesKey(toTypes(b));
    if (seen.has(key)) continue;
    seen.add(key);
    options.push(b);
  }
  if (options.length === 0) {
    const sorted = [...myCards].sort((a, b) => compareCards(a, b, ctx));
    return { kind: 'replace_kitty', cards: sorted.slice(0, kittySize) };
  }
  if (options.length === 1 || params.buryWorlds <= 0 || state.config.numPlayers !== 4) {
    return { kind: 'replace_kitty', cards: options[0]! };
  }
  // What the landlord cannot see is the same whichever eight it buries.
  const without = (cards: ReadonlyArray<Card>, out: ReadonlyArray<Card>): Card[] => {
    const drop = new Set(out);
    return cards.filter((c) => !drop.has(c));
  };
  const info = buildInfo(state, seat, without(myCards, options[0]!), options[0]!);
  const rng = mulberry32(info.seed ^ 0x6b17);
  LL_TEAM = seat & 1;
  const mineCounts = options.map((b) => {
    const m = new Uint8Array(NT);
    for (const c of without(myCards, b)) m[typeOf(c)] = m[typeOf(c)]! + 1;
    return m;
  });
  const kittyPts = options.map((b) => b.reduce((s, c) => s + pointsForCard(c), 0));
  const sums = options.map(() => 0);
  const out = PB[0]!;
  for (let w = 0; w < params.buryWorlds; w++) {
    const world = dealWorld(info, rng);
    for (let i = 0; i < options.length; i++) {
      loadWorld(world);
      const m = mineCounts[i]!;
      let total = 0;
      for (let e = 0; e <= TR; e++) SC[seat * 5 + e] = 0;
      for (let t = 0; t < NT; t++) {
        H[seat * NT + t] = m[t]!;
        SC[seat * 5 + T.es[t]!] = SC[seat * 5 + T.es[t]!]! + m[t]!;
        total += m[t]!;
      }
      NC[seat] = total;
      KITTY_PTS = kittyPts[i]!;
      const len = simLead(seat, out);
      removePlay(seat, out, len);
      setLead(seat, out, len);
      trickPts = playPoints(out, len);
      PLAYS++;
      const atk = playOut(seat, 1, 0);
      sums[i] = sums[i]! + utility(atk, false, params);
    }
    if (nowMs() - t0 > params.softMs) break;
  }
  let best = 0;
  for (let i = 1; i < options.length; i++) if (sums[i]! > sums[best]! + 1e-9) best = i;
  return { kind: 'replace_kitty', cards: options[best]! };
}

// Void the shortest plain suits whole (no aces, not a pile of points),
// then the cheapest plain cards; trumps only if nothing else is left.
function buryVoid(myCards: ReadonlyArray<Card>, ctx: TrumpContext, k: number): Card[] {
  const plain = myCards.filter((c) => !isTrump(c, ctx)) as Array<Extract<Card, { kind: 'standard' }>>;
  const copies = new Map<number, number>();
  for (const c of myCards) copies.set(typeOf(c), (copies.get(typeOf(c)) ?? 0) + 1);
  const bySuit = new Map<Suit, Array<Extract<Card, { kind: 'standard' }>>>();
  for (const c of plain) {
    const list = bySuit.get(c.suit) ?? [];
    list.push(c);
    bySuit.set(c.suit, list);
  }
  const chosen = new Set<Card>();
  const suits = [...bySuit.values()].sort((a, b) => a.length - b.length);
  for (const cards of suits) {
    if (chosen.size + cards.length > k) continue;
    if (cards.some((c) => c.rank === 'A')) continue;
    const pts = cards.reduce((s, c) => s + pointsForCard(c), 0);
    if (pts >= 20 && cards.length <= 4) continue;
    for (const c of cards) chosen.add(c);
  }
  const score = (c: Extract<Card, { kind: 'standard' }>): number =>
    naturalRankIndex(c.rank) +
    8 * pointsForCard(c) +
    ((copies.get(typeOf(c)) ?? 0) >= 2 ? 30 : 0) +
    (c.rank === 'A' ? 200 : 0);
  const rest = plain.filter((c) => !chosen.has(c)).sort((a, b) => score(a) - score(b));
  for (const c of rest) {
    if (chosen.size >= k) break;
    chosen.add(c);
  }
  if (chosen.size < k) {
    const trumps = myCards.filter((c) => isTrump(c, ctx)).sort((a, b) => compareCards(a, b, ctx));
    for (const c of trumps) {
      if (chosen.size >= k) break;
      chosen.add(c);
    }
  }
  return [...chosen].slice(0, k);
}

// Keep score per card (trumps highest; rank, twice the points, a pair
// bonus, a penalty for short suits so they still get voided); bury the
// lowest.
function buryKeep(myCards: ReadonlyArray<Card>, ctx: TrumpContext, k: number): Card[] {
  const suitLen = new Map<number, number>();
  const copies = new Map<number, number>();
  for (const c of myCards) {
    const e = T.es[typeOf(c)]!;
    suitLen.set(e, (suitLen.get(e) ?? 0) + 1);
    copies.set(typeOf(c), (copies.get(typeOf(c)) ?? 0) + 1);
  }
  const sorted = [...myCards].sort((a, b) => compareCards(a, b, ctx));
  const keep = new Map<Card, number>();
  sorted.forEach((c, i) => {
    if (isTrump(c, ctx) || c.kind !== 'standard') {
      keep.set(c, 100 + i);
      return;
    }
    let s = naturalRankIndex(c.rank) + 2 * pointsForCard(c);
    if ((copies.get(typeOf(c)) ?? 0) >= 2) s += 6;
    s -= 2 * Math.max(0, 6 - (suitLen.get(T.es[typeOf(c)]!) ?? 0));
    keep.set(c, s);
  });
  return sorted
    .map((c, i) => ({ c, i }))
    .sort((a, b) => keep.get(a.c)! - keep.get(b.c)! || a.i - b.i)
    .slice(0, k)
    .map((x) => x.c);
}

// No points at all if possible: the cheapest plain non-point singles,
// then plain non-point pairs, then whatever buryKeep would add.
function buryLow(myCards: ReadonlyArray<Card>, ctx: TrumpContext, k: number): Card[] {
  const copies = new Map<number, number>();
  for (const c of myCards) copies.set(typeOf(c), (copies.get(typeOf(c)) ?? 0) + 1);
  const plain = myCards.filter(
    (c) => !isTrump(c, ctx) && c.kind === 'standard' && c.rank !== 'A' && pointsForCard(c) === 0,
  );
  const rankOf = (c: Card): number => (c.kind === 'standard' ? naturalRankIndex(c.rank) : 99);
  plain.sort(
    (a, b) =>
      ((copies.get(typeOf(a)) ?? 0) >= 2 ? 1 : 0) - ((copies.get(typeOf(b)) ?? 0) >= 2 ? 1 : 0) ||
      rankOf(a) - rankOf(b),
  );
  const chosen = new Set<Card>(plain.slice(0, k));
  if (chosen.size < k) {
    for (const c of buryKeep(myCards, ctx, myCards.length)) {
      if (chosen.size >= k) break;
      chosen.add(c);
    }
  }
  return [...chosen];
}

// ---- declaring ------------------------------------------------------------------

// How good a trump suit (null: no-trump) would be for this hand.
function trumpStrength(cards: ReadonlyArray<Card>, R: NaturalRank, suit: Suit | null): number {
  let s = 0;
  const seen = new Map<string, number>();
  for (const c of cards) {
    let trump = false;
    if (c.kind === 'joker') {
      s += c.rank === 'big' ? 3 : 2.5;
      trump = true;
    } else if (c.rank === R) {
      s += suit !== null && c.suit === suit ? 2.2 : 1.6;
      trump = true;
    } else if (suit !== null && c.suit === suit) {
      s += 1 + (c.rank === 'A' ? 0.8 : c.rank === 'K' ? 0.5 : c.rank === 'Q' ? 0.3 : 0);
      trump = true;
    }
    if (trump) {
      const k = c.kind === 'joker' ? `j${c.rank}` : `${c.suit}${c.rank}`;
      const v = (seen.get(k) ?? 0) + 1;
      seen.set(k, v);
      if (v === 2) s += 0.8;
    }
  }
  return s;
}

function scoutDeclare(
  state: GameState,
  seat: Seat,
  cards: ReadonlyArray<Card>,
  hand: HandState,
  fullCount: number,
): BotAction {
  const R: NaturalRank | null =
    state.landlord !== null ? hand.trumpRank : state.teamLevels[teamOf(state, seat)]!;
  if (R === null) return { kind: 'wait' };
  const standing = hand.standingDeclaration;
  if (standing !== null && teamOf(state, standing.seat) === teamOf(state, seat)) {
    return { kind: 'wait' };
  }
  const avail = availableDeclarationsFor(cards, R, standing);
  if (avail.length === 0) return { kind: 'wait' };
  let best = avail[0]!;
  let bestScore = -Infinity;
  for (const a of avail) {
    const strength = trumpStrength(cards, R, a.kind === 'joker-pair' ? null : a.suit);
    // A pair (or joker pair) is harder to override than a single.
    const score = strength + (a.kind === 'single' ? 0 : 1.5);
    if (score > bestScore) {
      bestScore = score;
      best = a;
    }
  }
  // While cards are still coming, a single can wait for a better suit
  // (or the pair) until half the hand is in, unless someone declared.
  if (best.kind === 'single' && standing === null && cards.length * 2 < fullCount) {
    return { kind: 'wait' };
  }
  return { kind: 'declare', cards: [...best.cards] };
}
