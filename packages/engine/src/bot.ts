import { effectiveSuit, compareCards, isTrump, naturalRankIndex, trumpTier } from './ordering';
import { findNKinds, findTractors } from './combos';
import { classifyCombo, comboBeats, type ClassifiedCombo } from './classifier';
import { computeHandResult, pointsForCard, sumPoints } from './scoring';
import {
  declarationTier,
  teamOf,
  type ActiveTrick,
  type GameState,
  type HandState,
  type Seat,
  type TeamId,
  type TrickPlay,
} from './state';
import { availableDeclarationsFor } from './declareEnum';
import { applyEvent, nextToPlay } from './reducer';
import { legalActions, legalEvents } from './legalActions';
import { enumerateCandidates } from './rl/v2/candidates';
import { buildDeck } from './deck';
import { mulberry32, shuffle } from './prng';
import {
  decomposePlay,
  decomposedBeats,
  decomposeThrow,
  type ThrowDecomposition,
} from './throws';
import {
  canonicalFollow,
  leadObligations,
  obligatoryCore,
  validateFollow,
  validateFollowThrow,
} from './follow';
import {
  NATURAL_RANKS,
  cardEquals,
  cardKey,
  type Card,
  type EffectiveSuit,
  type NaturalRank,
  type StandardCard,
  type Suit,
  type TrumpContext,
} from './types';
import { EMBEDDED_WEIGHTS as EMBEDDED_RL_WEIGHTS } from './rl/mlp/embeddedWeights';
import { deserialize as deserializeRlPolicy } from './rl/mlp/policy';
import { makePolicyAgent as makeRlPolicyAgent } from './rl/mlp/agent';
import { makeDmcAgent } from './rl/dmc/agent';
import { deserializeWeights as deserializeDmcWeights } from './rl/dmc/weights';
import { EMBEDDED_DMC_WEIGHTS } from './rl/dmc/embeddedWeights';
import { pickSwift } from './bots/swift';
import { pickScout } from './bots/scout';

export type BotAction =
  | { readonly kind: 'declare'; readonly cards: ReadonlyArray<Card> }
  | { readonly kind: 'pick_up_kitty' }
  | { readonly kind: 'replace_kitty'; readonly cards: ReadonlyArray<Card> }
  | { readonly kind: 'play_cards'; readonly cards: ReadonlyArray<Card> }
  | { readonly kind: 'wait' };

// Built-in bot strategies. Add a new one by extending this union and
// adding a branch to `pickBotAction`. The default 'lowball' is the
// minimal baseline used by the WS server for backwards compatibility.
export type BotType =
  | 'lowball'        // dump low cards / play lowest valid follow
  | 'aggressive'     // lead high, try to beat tricks on follow
  | 'point-hoarder'  // capture point cards when possible, dump non-points
  | 'random'         // uniformly random over a curated legal action set
  | 'smart-v0'       // copy of `smart` — deployment-pipeline smoke test
  | 'smart'          // multi-heuristic agent: team-aware follows + strong leads
  | 'smart-v2'       // smart + 1-ply search on follow decisions
  | 'smart-v3'       // smart-v2 + 2-ply search and search-based leading
  | 'smart-v4'       // smart-v3 + card tracking, better declare/kitty
  | 'smart-v5'       // smart-v4 + smart-v3 opponent model in the simulation
  | 'smart-v6'       // smart-v5 + smart-v4 opponent model in the simulation
  | 'smart-v7'       // smart-v6 + terminal opponent-cost heuristic
  | 'smart-v8'       // smart-v7 + adaptive cost penalty
  | 'smart-v9'       // smart-v8 + even stronger Ace penalty
  | 'smart-v10'      // smart-v9 with Ace penalty bumped 2.5 -> 3.0
  | 'smart-v11'      // smart-v9 + differentiated trump natural-rank penalty
  | 'smart-v12'      // smart-v9 + opponent void / no-pair tracking
  | 'smart-v13'      // smart-v9 with opponent hands masked / determinized
  | 'smart-v14'      // smart-v13 + v12's void/no-pair public-info signals
  | 'smart-v15'      // smart-v13 with N=3 determinizations averaged
  | 'smart-v16'      // smart-v13 with N=5 determinizations averaged
  | 'smart-v17'      // smart-v13 with N=10 determinizations averaged
  | 'smart-v18'      // v16 + decomposedBeats-aware winner + trump-throw candidate + hand-value lead bonus
  | 'smart-v19'      // v18 + relative (my-opp) hand-value lead bonus
  | 'smart-v20'      // v18 with constrained determinization (respects opponent voids from public play)
  | 'smart-v27'      // v18 + explicit "winning-shape" trump candidates when void in led suit
  | 'smart-v28'      // v18 + situational cost relaxation: scale down high-cost cards on big-points tricks the bot expects to win
  | 'smart-v29'      // v28 cost relaxation + v27 winning-shape candidates
  | 'smart-v31'      // v18 play-phase + smarter declare + smarter bury
  | 'smart-v33'      // v18 clone with lead bonus weight reduced 0.15 -> 0.10
  | 'smart-v34'      // v18 clone with lead bonus weight reduced 0.15 -> 0.05
  | 'smart-v35'      // fair search: worlds from public constraints, rollouts to the hand's end; evaluation only
  | 'smart-v36'      // smart-v35's search, card-counting rollout player (the site's "Expert")
  | 'rl-mlp'        // small-MLP policy trained via REINFORCE self-play
  | 'rl-dmc'         // DMC self-play, three Q-nets (landlord / defender / attacker)
  | 'rl-v2'          // DMC self-play, points-target net with history attention + CTDE critic
  | 'rl-v2-search'   // rl-v2 + determinized search, worlds weighted by the belief head
  | 'rl-v2-search-u'// rl-v2 + determinized search, uniform worlds (the A/B control)
  | 'rl-zero'        // PPO self-play from scratch: own declarations, burials and play, no heuristic data
  | 'rl-zero-search' // rl-zero + determinized search over its policy and privileged critic
  | 'rl-zero-soft10k'        // rl-zero's networks, trained further on its own search's soft targets (zero2-c1e4-soft-long step 10000)
  | 'rl-zero-soft10k-search' // rl-zero-soft10k + the same determinized search
  | 'rl-zero-main2'          // main2 step 3000: the zero agent's code with the smaller v8 networks (4-GPU run), policy only
  | 'rl-zero-main2-500'      // rl-zero-main2's run at step 500: same networks and code, weaker weights
  | 'rl-zero-main2-nolabel-5k' // main2 from step 3000 to 5000 without search labels (research run main2-nolabels): same networks and code
  | 'swift'                 // rule-based, no search: card counting + closed-form trick odds (bots/swift.ts)
  | 'scout';                 // budgeted light search: compact-simulator rollouts in a few public-info worlds (bots/scout.ts)

export const BOT_TYPES: ReadonlyArray<BotType> = [
  'lowball',
  'aggressive',
  'point-hoarder',
  'random',
  'smart-v0',
  'smart',
  'smart-v2',
  'smart-v3',
  'smart-v4',
  'smart-v5',
  'smart-v6',
  'smart-v7',
  'smart-v8',
  'smart-v9',
  'smart-v10',
  'smart-v11',
  'smart-v12',
  'smart-v13',
  'smart-v14',
  'smart-v15',
  'smart-v16',
  'smart-v17',
  'smart-v18',
  'smart-v19',
  'smart-v20',
  'smart-v27',
  'smart-v28',
  'smart-v29',
  'smart-v31',
  'smart-v33',
  'smart-v34',
  'smart-v35',
  'smart-v36',
  'rl-mlp',
  'rl-dmc',
  'rl-v2',
  'rl-v2-search',
  'rl-v2-search-u',
  'rl-zero',
  'rl-zero-search',
  'rl-zero-soft10k',
  'rl-zero-soft10k-search',
  'rl-zero-main2',
  'rl-zero-main2-500',
  'rl-zero-main2-nolabel-5k',
  'swift',
  'scout',
];

// User-facing subset shown in the lobby dropdown (2026-12-20, the user's
// choice: main2 and the four levels only; 2026-12-23, the user asked for
// main2's no-label branch beside them). Easy, Medium, Hard and Expert
// are also in the ratings' fixed yardstick (with swift and scout), and
// Hard and Expert sit at ranked tables (apps/ws/src/ranked.ts,
// ratings.ts). Every other type (random, the
// earlier smart bots, rl-v2, rl-zero and its soft10k successor, with and
// without search) remains in BOT_TYPES, so it keeps working over the
// protocol (rooms that have one, offline tournaments, tests), but no
// longer surfaces in the lobby.
//
// Adding a bot here is safe only once the ws server ships it. The lobby
// and the game server deploy separately, so offering a bot before the
// server knows it hands the server an unknown type, which it resolves to
// undefined and then dereferences -- taking the process, and every
// in-memory room, down with it. Deploy the server first.
export const VISIBLE_BOT_TYPES: ReadonlyArray<BotType> = [
  'smart-v18',
  'smart-v34',
  // The research benchmark (rl-research), offered since 2026-11-24.
  'smart-v35',
  // The strongest heuristic bot (2026-12-19; from the research track's
  // benchmark, 2026-11-30): smart-v35's search with a card-counting rollout
  // player, about 0.36 s a move. Bots think on the server's worker threads
  // (apps/ws/src/botThreads.ts), so its searches stall no other table.
  'smart-v36',
  // main2 at step 3000 (2026-12-05): the smaller v8 networks from the
  // four-GPU run, plain policy only (no search).
  'rl-zero-main2',
  // main2 continued from step 3000 to 5000 with the search labels turned
  // off (2026-12-23, research run main2-nolabels): the same networks and
  // per-move cost, and it beats main2 in the research evals.
  'rl-zero-main2-nolabel-5k',
];

export function botTypeLabel(t: BotType): string {
  switch (t) {
    case 'lowball':
      return 'Lowball (baseline)';
    case 'aggressive':
      return 'Aggressive';
    case 'point-hoarder':
      return 'Point hoarder';
    case 'random':
      return 'Random';
    case 'smart-v0':
      return 'v0: Atlas';
    case 'smart':
      return 'v1: Atlas';
    case 'smart-v2':
      return 'v2: Brook';
    case 'smart-v3':
      return 'v3: Cascade';
    case 'smart-v4':
      return 'v4: Delta';
    case 'smart-v5':
      return 'v5: Eddy';
    case 'smart-v6':
      return 'v6: Flow';
    case 'smart-v7':
      return 'v7: Gulf';
    case 'smart-v8':
      return 'v8: Harbor';
    case 'smart-v9':
      return 'v9: Inlet';
    case 'smart-v10':
      return 'v10: Jetty';
    case 'smart-v11':
      return 'v11: Kelp';
    case 'smart-v12':
      return 'v12: Lagoon';
    case 'smart-v13':
      return 'v13: Mirage';
    case 'smart-v14':
      return 'v14: Nebula';
    case 'smart-v15':
      return 'v15: Oasis';
    case 'smart-v16':
      return 'v16: Pier';
    case 'smart-v17':
      return 'v17: Quartz (N=10)';
    case 'smart-v18':
      return 'Easy';
    case 'smart-v19':
      return 'v19: Sirocco (relative lead bonus)';
    case 'smart-v20':
      return 'v20: Tempest (void-aware determinization)';
    case 'smart-v27':
      return 'v27: Amazon (winning-shape candidates)';
    case 'smart-v28':
      return 'v28: Bayou (situational save-cost)';
    case 'smart-v29':
      return 'v29: Congo (winning candidates + situational save-cost)';
    case 'smart-v31':
      return 'v31: Euphrates (smarter declare + bury)';
    case 'smart-v33':
      return 'v33: Ganges (lead bonus 0.10)';
    case 'smart-v34':
      return 'Medium';
    case 'smart-v35':
      return 'Hard';
    case 'smart-v36':
      return 'Expert';
    case 'rl-mlp':
      return 'RL (MLP, REINFORCE self-play)';
    case 'rl-dmc':
      return 'RL (experimental)';
    case 'rl-v2':
      return 'RL (neural)';
    case 'rl-zero':
      return 'Zero (self-taught)';
    case 'rl-zero-search':
      return 'Zero + search (slower)';
    case 'rl-zero-soft10k':
      return 'Zero soft (10k)';
    case 'rl-zero-soft10k-search':
      return 'Zero soft (10k) + search (slower)';
    case 'rl-zero-main2':
      return 'Zero main2 (3k)';
    case 'rl-zero-main2-500':
      return 'Zero main2 (500)';
    case 'rl-zero-main2-nolabel-5k':
      return 'Zero main2 no-label (5k)';
    case 'rl-v2-search':
      return 'RL (neural + search)';
    case 'rl-v2-search-u':
      return 'RL (neural + search, uniform worlds)';
    case 'swift':
      return 'Swift (heuristic)';
    case 'scout':
      return 'Scout (light search)';
  }
}

// Shared phase guards: declare, pick-up-kitty, kitty-replace, turn check.
// Returns a phase-specific action that's invariant across all bot
// strategies (declare with rank-R single, take kitty as landlord, bury
// 8 lowest, etc.). Returns null when the strategy must decide.
function defaultPrePlay(state: GameState, seat: Seat): BotAction | null {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    if (hand.standingDeclaration === null) {
      const myLevel = state.teamLevels[teamOf(state, seat)]!;
      const candidate = myCards.find(
        (c) => c.kind === 'standard' && c.rank === myLevel,
      );
      if (candidate !== undefined) {
        return { kind: 'declare', cards: [candidate] };
      }
    }
    return { kind: 'wait' };
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    const ctx: TrumpContext = {
      trumpRank: hand.trumpRank,
      trumpSuit: hand.trumpSuit,
    };
    // Bury the 8 lowest *non-point* cards if possible, otherwise lowest.
    const sorted = [...myCards].sort((a, b) => compareCards(a, b, ctx));
    const nonPoint = sorted.filter((c) => pointsForCard(c) === 0);
    const chosen =
      nonPoint.length >= state.config.kittySize
        ? nonPoint.slice(0, state.config.kittySize)
        : sorted.slice(0, state.config.kittySize);
    return { kind: 'replace_kitty', cards: chosen };
  }
  if (state.phase === 'play') {
    if (hand.trumpRank === null) return { kind: 'wait' };
    if (turnSeat(state) !== seat) return { kind: 'wait' };
    return null; // caller plays
  }
  return { kind: 'wait' };
}

function turnSeat(state: GameState): Seat | null {
  const hand = state.currentHand;
  if (hand === null) return null;
  if (hand.currentTrick === null) {
    return hand.tricks.length === 0
      ? hand.landlord
      : hand.tricks[hand.tricks.length - 1]!.winner;
  }
  return (
    (hand.currentTrick.leader + hand.currentTrick.plays.length) %
    state.config.numPlayers
  );
}

// Every bot move leaves through here, and a follow is checked against the
// engine's own rule on the way out. The hand-written strategies predate
// the order-independent follow obligations (a shorter tractor against a
// longer one, several tractors against a throw), and a follow the engine
// refuses does not merely play badly: the caller's applyEvent fails and
// the game stops. In a duplicate-deal evaluation that drops the pair on
// every attempt, since the same deal reaches the same position.
//
// The repair changes nothing a bot already did legally, so a strategy's
// results on positions it always handled stay exactly as they were. Its
// own simulations call the unguarded function for the same reason: their
// rollouts are part of how a strategy chooses, and are left as they were.
export function pickBotAction(
  state: GameState,
  seat: Seat,
  type: BotType = 'lowball',
): BotAction {
  return legalFollowOrRepair(state, seat, pickBotActionUnguarded(state, seat, type), type);
}

function pickBotActionUnguarded(
  state: GameState,
  seat: Seat,
  type: BotType = 'lowball',
): BotAction {
  // 'dealing' is a new phase used only when `config.incrementalDeal` is
  // on (real games via the WS server). Smart bots make a strategic
  // decision about whether to declare now, given only the cards
  // revealed to them so far. Non-smart bots wait until dealing is done
  // — they have no concept of partial-hand strategy.
  // rl-zero makes every decision itself, including whether to declare
  // while the cards are still coming, so it goes before the dealing guard.
  if (type === 'rl-zero') {
    if (_rlZeroAgent === null) {
      throw new Error(
        "bot 'rl-zero' has no implementation registered: import " +
        "'@tractor/engine/rl/zero/register' once at startup. It is a separate " +
        'module because it reads a 22 MB weights file from disk, and this one ' +
        'is bundled into the browser.',
      );
    }
    return _rlZeroAgent(state, seat);
  }
  if (type === 'rl-zero-search') {
    if (_rlZeroSearchAgent === null) {
      throw new Error(
        "bot 'rl-zero-search' has no implementation registered: import " +
        "'@tractor/engine/rl/zero/register' once at startup.",
      );
    }
    return _rlZeroSearchAgent(state, seat);
  }
  if (type === 'rl-zero-soft10k' || type === 'rl-zero-soft10k-search') {
    const impl = type === 'rl-zero-soft10k' ? _rlZeroSoftAgent : _rlZeroSoftSearchAgent;
    if (impl === null) {
      throw new Error(
        `bot '${type}' has no implementation registered: import ` +
        "'@tractor/engine/rl/zero/register' once at startup.",
      );
    }
    return impl(state, seat);
  }
  if (type === 'rl-zero-main2' || type === 'rl-zero-main2-500' || type === 'rl-zero-main2-nolabel-5k') {
    const impl = _rlZeroMain2Agents.get(type);
    if (impl === undefined) {
      throw new Error(
        `bot '${type}' has no implementation registered: import ` +
        "'@tractor/engine/rl/zero/register' once at startup.",
      );
    }
    return impl(state, seat);
  }
  // swift declares while the cards are still coming too.
  if (type === 'swift') {
    return pickSwift(state, seat);
  }
  // scout makes its own dealing-phase declarations, so it too goes first.
  if (type === 'scout') {
    return pickScout(state, seat);
  }
  if (state.phase === 'dealing') {
    const isSmart = type === 'smart' || type.startsWith('smart-v');
    if (!isSmart) return { kind: 'wait' };
    return pickDealingPhaseDeclare(state, seat);
  }
  if (type === 'smart' || type === 'smart-v0') {
    // smart-v0 is intentionally identical to smart — used as a smoke
    // test for the bot-deployment pipeline (engine → web/UI dropdown
    // and WS server).
    return pickSmart(state, seat);
  }
  if (type === 'smart-v2') {
    return pickSmartV2(state, seat);
  }
  if (type === 'smart-v3') {
    return pickSmartV3(state, seat);
  }
  if (type === 'smart-v4') {
    return pickSmartV4(state, seat);
  }
  if (type === 'smart-v5') {
    return pickSmartV5(state, seat);
  }
  if (type === 'smart-v6') {
    return pickSmartV6(state, seat);
  }
  if (type === 'smart-v7') {
    return pickSmartV7(state, seat);
  }
  if (type === 'smart-v8') {
    return pickSmartV8(state, seat);
  }
  if (type === 'smart-v9') {
    return pickSmartV9(state, seat);
  }
  if (type === 'smart-v10') {
    return pickSmartV10(state, seat);
  }
  if (type === 'smart-v11') {
    return pickSmartV11(state, seat);
  }
  if (type === 'smart-v12') {
    return pickSmartV12(state, seat);
  }
  if (type === 'smart-v13') {
    return pickSmartV13(state, seat);
  }
  if (type === 'smart-v14') {
    return pickSmartV14(state, seat);
  }
  if (type === 'smart-v15') {
    return pickSmartV15(state, seat);
  }
  if (type === 'smart-v16') {
    return pickSmartV16(state, seat);
  }
  if (type === 'smart-v17') {
    return pickSmartV17(state, seat);
  }
  if (type === 'smart-v18') {
    return pickSmartV18(state, seat);
  }
  if (type === 'smart-v19') {
    return pickSmartV19(state, seat);
  }
  if (type === 'smart-v20') {
    return pickSmartV20(state, seat);
  }
  if (type === 'smart-v27') {
    return pickSmartV27(state, seat);
  }
  if (type === 'smart-v28') {
    return pickSmartV28(state, seat);
  }
  if (type === 'smart-v29') {
    return pickSmartV29(state, seat);
  }
  if (type === 'smart-v31') {
    return pickSmartV31(state, seat);
  }
  if (type === 'smart-v33') {
    return pickSmartV33(state, seat);
  }
  if (type === 'smart-v34') {
    return pickSmartV34(state, seat);
  }
  if (type === 'smart-v35') {
    return pickSmartV35(state, seat);
  }
  if (type === 'smart-v36') {
    return pickSmartV36(state, seat);
  }
  if (type === 'rl-mlp') {
    return rlMlpAgent()(state, seat);
  }
  if (type === 'rl-dmc') {
    return rlDmcAgent()(state, seat);
  }
  if (type === 'rl-v2-search' || type === 'rl-v2-search-u') {
    const impl = type === 'rl-v2-search' ? _rlV2SearchAgent : _rlV2SearchUniformAgent;
    if (impl === null) {
      throw new Error(
        `bot '${type}' has no implementation registered: import ` +
        "'@tractor/engine/rl/v2/register' once at startup.",
      );
    }
    return impl(state, seat);
  }
  if (type === 'rl-v2') {
    if (_rlV2Agent === null) {
      throw new Error(
        "bot 'rl-v2' has no implementation registered: import " +
        "'@tractor/engine/rl/v2/register' once at startup. It is a separate " +
        'module because it reads a 5.9 MB weights file from disk, and this one ' +
        'is bundled into the browser.',
      );
    }
    return _rlV2Agent(state, seat);
  }
  const pre = defaultPrePlay(state, seat);
  if (pre !== null) return pre;

  const hand = state.currentHand!;
  const myCards = hand.hands[seat] ?? [];
  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank!,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  switch (type) {
    case 'lowball':
      return pickLowball(myCards, trick, ctx, n);
    case 'aggressive':
      return pickAggressive(myCards, trick, ctx, n);
    case 'point-hoarder':
      return pickPointHoarder(state, seat, myCards, trick, ctx, n);
    case 'random':
      return pickRandom(myCards, trick, ctx, n);
  }
}

// ---------- Strategy: rl-mlp (REINFORCE-trained MLP) ----------------------
// Defers to baseline lowball for declare/kitty/non-turn phases; runs the
// trained policy on play decisions. Weights are embedded at build time
// (see `rl/mlp/embeddedWeights.ts`, generated by `train.ts`).
let _rlMlpAgent: ((s: GameState, seat: Seat) => BotAction) | null = null;
function rlMlpAgent(): (s: GameState, seat: Seat) => BotAction {
  if (_rlMlpAgent === null) {
    const policy = deserializeRlPolicy(EMBEDDED_RL_WEIGHTS);
    _rlMlpAgent = makeRlPolicyAgent({ policy, mode: 'eval' });
  }
  return _rlMlpAgent;
}

// ---------- Strategy: rl-v2 (points-target DMC with history attention) ----
// The trained research agent: chain-position card encoding, causal
// attention over the move history, a per-role points head, and weights
// shaped by a privileged critic during training. Declaring and kitty
// burial go to smart-v34 because that is what every training game used,
// so those are the only pre-play positions the network has ever seen.
//
// The implementation is *injected* rather than imported. It reads its
// weights from disk with `node:fs`, and this module is reachable from the
// web app's client bundle (`VISIBLE_BOT_TYPES`, `botTypeLabel`), where a
// `node:` import is a hard build error. Node entry points opt in with
// `import '@tractor/engine/rl/v2/register'`; browsers never pay for it.
let _rlV2Agent: ((s: GameState, seat: Seat) => BotAction) | null = null;

let _rlV2SearchAgent: ((s: GameState, seat: Seat) => BotAction) | null = null;
let _rlV2SearchUniformAgent: ((s: GameState, seat: Seat) => BotAction) | null = null;

export function registerV2Agent(agent: (s: GameState, seat: Seat) => BotAction): void {
  _rlV2Agent = agent;
}

// ---------- Strategy: rl-zero (PPO, trained from zero) ----------------------
// The research track's best bot trained without heuristic knowledge: its
// declarations, burials and play are all its own networks. Injected for
// the same reason as rl-v2 (its weights load with `node:fs`):
// `import '@tractor/engine/rl/zero/register'`.
let _rlZeroAgent: ((s: GameState, seat: Seat) => BotAction) | null = null;

export function registerZeroAgent(agent: (s: GameState, seat: Seat) => BotAction): void {
  _rlZeroAgent = agent;
}

// rl-zero with its play decisions searched (rl/zero/search.ts): the
// research evaluation's strongest setting, at a few seconds a searched move.
let _rlZeroSearchAgent: ((s: GameState, seat: Seat) => BotAction) | null = null;

export function registerZeroSearchAgent(agent: (s: GameState, seat: Seat) => BotAction): void {
  _rlZeroSearchAgent = agent;
}

// rl-zero-soft10k and its searched variant: the zero agent with another
// export's weights (rl/zero/soft10k), registered beside rl-zero's.
let _rlZeroSoftAgent: ((s: GameState, seat: Seat) => BotAction) | null = null;
let _rlZeroSoftSearchAgent: ((s: GameState, seat: Seat) => BotAction) | null = null;

export function registerZeroSoftAgents(
  policy: (s: GameState, seat: Seat) => BotAction,
  searched: (s: GameState, seat: Seat) => BotAction,
): void {
  _rlZeroSoftAgent = policy;
  _rlZeroSoftSearchAgent = searched;
}

// rl-zero-main2: the zero agent with main2's step-3000 weights
// (rl/zero/main2-3k), and the same run's earlier checkpoints under their
// own types (rl/zero/main2-500), weaker opponents for variety, and the
// run's branch from step 3000 without search labels at step 5000
// (rl/zero/main2-nolabel-5k). Policy only; no searched variants.
type ZeroMain2BotType = 'rl-zero-main2' | 'rl-zero-main2-500' | 'rl-zero-main2-nolabel-5k';
const _rlZeroMain2Agents = new Map<ZeroMain2BotType, (s: GameState, seat: Seat) => BotAction>();

export function registerZeroMain2Agent(
  policy: (s: GameState, seat: Seat) => BotAction,
  type: ZeroMain2BotType = 'rl-zero-main2',
): void {
  _rlZeroMain2Agents.set(type, policy);
}

// The searching variants differ only in how worlds are sampled, which is
// the whole point: they are each other's control in the A/B.
export function registerV2SearchAgents(
  weighted: (s: GameState, seat: Seat) => BotAction,
  uniform: (s: GameState, seat: Seat) => BotAction,
): void {
  _rlV2SearchAgent = weighted;
  _rlV2SearchUniformAgent = uniform;
}

// ---------- Strategy: rl-dmc (DMC three-network self-play) ----------------
// Three role-specific Q-networks (landlord, defender, attacker). Non-play
// phases delegate to smart-v34. Weights resolve lazily: if a serialized
// weights file is available at `rl/dmc/embeddedWeights.ts` it's loaded;
// otherwise we fall back to zero-init so the bot can still play (badly)
// for plumbing tests.
let _rlDmcAgent: ((s: GameState, seat: Seat) => BotAction) | null = null;
function rlDmcAgent(): (s: GameState, seat: Seat) => BotAction {
  if (_rlDmcAgent === null) {
    const weights = deserializeDmcWeights(EMBEDDED_DMC_WEIGHTS);
    _rlDmcAgent = makeDmcAgent({ weights });
  }
  return _rlDmcAgent;
}

// ---------- Strategy: lowball ---------------------------------------------
// Original baseline. Lead lowest single. Follow with lowest led-suit;
// match pair structure if available; otherwise lowest filler.
function pickLowball(
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const sorted = [...myCards].sort((a, b) => compareCards(a, b, ctx));
  if (trick === null) {
    return { kind: 'play_cards', cards: [sorted[0]!] };
  }
  return fillFollow(myCards, sorted, trick, ctx, n, 'low');
}

// ---------- Strategy: aggressive -----------------------------------------
// Lead with the highest available single (try to dump strong cards).
// On follow, play the highest led-suit cards in the hope of taking the
// trick; non-led-suit fillers are lowest.
function pickAggressive(
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const sorted = [...myCards].sort((a, b) => compareCards(a, b, ctx));
  if (trick === null) {
    return { kind: 'play_cards', cards: [sorted[sorted.length - 1]!] };
  }
  return fillFollow(myCards, sorted, trick, ctx, n, 'high');
}

// ---------- Strategy: point-hoarder --------------------------------------
// Track who currently leads the trick. If a teammate is winning, dump
// point cards (5/10/K) to feed the team's pile. If an opponent is
// winning and we can plausibly beat the trick, try high; otherwise dump
// the lowest non-point card.
function pickPointHoarder(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const sorted = [...myCards].sort((a, b) => compareCards(a, b, ctx));
  if (trick === null) {
    // Lead the lowest non-point card if available.
    const nonPoint = sorted.filter((c) => pointsForCard(c) === 0);
    const pick = nonPoint[0] ?? sorted[0]!;
    return { kind: 'play_cards', cards: [pick] };
  }
  const ledSuit = effectiveSuit(trick.plays[0]!.cards[0]!, ctx);
  const myTeam = teamOf(state, seat);
  // Current "winner" of the in-flight trick. Lead seed; later plays
  // override only if they strictly beat per `comboBeats`.
  let bestSeat = trick.plays[0]!.seat;
  let bestCombo = classifyCombo(trick.plays[0]!.cards, ctx, n);
  for (let i = 1; i < trick.plays.length; i++) {
    const p = trick.plays[i]!;
    const cls = classifyCombo(p.cards, ctx, n);
    if (bestCombo.ok && cls.ok && comboBeats(cls.combo, bestCombo.combo) > 0) {
      bestSeat = p.seat;
      bestCombo = cls;
    }
  }
  const teammateLeading = teamOf(state, bestSeat) === myTeam;
  const preference: 'low' | 'high' | 'point-dump' = teammateLeading
    ? 'point-dump'
    : 'high';
  return fillFollow(myCards, sorted, trick, ctx, n, preference, ledSuit);
}

// ---------- Strategy: random ---------------------------------------------
// Random legal-ish move. For leading: pick a random card. For following:
// generate a legal follow with random ordering of fillers.
function pickRandom(
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  if (trick === null) {
    const c = myCards[Math.floor(Math.random() * myCards.length)]!;
    return { kind: 'play_cards', cards: [c] };
  }
  const sorted = [...myCards].sort((a, b) => compareCards(a, b, ctx));
  // Use the standard follow filler but with the input pool shuffled.
  const shuffled = [...myCards].sort(() => Math.random() - 0.5);
  return fillFollow(shuffled, sorted, trick, ctx, n, 'low');
}

// ---------- Shared follow helper -----------------------------------------
// Builds a legal follow respecting structural obligations:
//   - Tractor lead of length k: include a length-k tractor in led suit if
//     held; else include as many pairs as we can up to k.
//   - Pair lead: include a pair in led suit if held.
//   - Then fill remaining slots with led-suit cards, then non-led-suit.
//
// `preference`:
//   'low'         — minimize value (dump cheap cards)
//   'high'        — maximize value (try to beat the trick)
//   'point-dump'  — prefer point cards (5/10/K) when filling non-led-suit
//                   slots; led-suit slots use lowest.
function fillFollow(
  pool: ReadonlyArray<Card>,
  sortedLow: ReadonlyArray<Card>,
  trick: { leader: Seat; plays: ReadonlyArray<{ cards: ReadonlyArray<Card> }> },
  ctx: TrumpContext,
  n: number,
  preference: 'low' | 'high' | 'point-dump',
  ledSuitOverride?: ReturnType<typeof effectiveSuit>,
): BotAction {
  const lead = trick.plays[0]!;
  const ledSuit = ledSuitOverride ?? effectiveSuit(lead.cards[0]!, ctx);
  const leadCount = lead.cards.length;
  const leadClass = classifyCombo(lead.cards, ctx, n);

  // What the lead demands, read from the same function the validator
  // reads it from. A throw fails `classifyCombo`, and deriving the
  // obligations from that alone left a throw demanding nothing: a
  // thrown pair could be followed with no pair at all, which the
  // validator refuses (rules.md 7.6 step 3 -- a throw's obligations are
  // the union of its components').
  const decomposed = leadClass.ok ? null : decomposeThrow(lead.cards, ctx, n);
  const thrown =
    decomposed !== null && decomposed.ok ? decomposed.throw : null;
  const leadParts: ReadonlyArray<ClassifiedCombo> = leadClass.ok
    ? [leadClass.combo]
    : (thrown?.components ?? []);
  const obligations = leadObligations(leadParts, n);

  const myInLed = pool.filter((c) => effectiveSuit(c, ctx) === ledSuit);
  const chosen: Card[] = [];
  const isUsed = (c: Card): boolean => chosen.some((x) => cardEquals(x, c));
  const addCard = (c: Card): void => {
    if (!isUsed(c)) chosen.push(c);
  };

  // Tractor obligations, longest slot first. A single combo demands at
  // most one; a throw can demand several, which is why this walks a
  // multiset rather than a single length.
  let pairsHeld = 0;
  for (const want of obligations.tractors) {
    if (chosen.length + want * 2 > leadCount) continue;
    const free = myInLed.filter((c) => !isUsed(c));
    const matching = findTractors(free, ctx, n, want).filter(
      (t) => t.length >= want,
    );
    if (matching.length === 0) continue;
    const sorted = matching
      .slice()
      .sort((a, b) =>
        compareCards(
          a.cards[a.cards.length - 1]!,
          b.cards[b.cards.length - 1]!,
          ctx,
        ),
      );
    const pick =
      preference === 'high' ? sorted[sorted.length - 1]! : sorted[0]!;
    // A longer tractor than the slot needs covers it; take the slot's
    // worth of it and leave the rest free.
    for (const c of pick.cards.slice(0, want * 2)) addCard(c);
    pairsHeld += want;
  }

  // Pair obligation: as many as the lead demands, bounded by what the
  // hand can supply, and counting the pairs the tractors already gave.
  const heldPairs = findNKinds(myInLed, 2);
  const needPairs = Math.min(heldPairs.length, obligations.pairs);
  if (pairsHeld < needPairs) {
    const sortedPairs = heldPairs
      .slice()
      .sort((a, b) => compareCards(a.cards[0]!, b.cards[0]!, ctx));
    const ordered =
      preference === 'high' ? [...sortedPairs].reverse() : sortedPairs;
    for (const p of ordered) {
      if (pairsHeld >= needPairs) break;
      if (p.cards.some((c) => isUsed(c))) continue;
      if (chosen.length + p.cards.length > leadCount) break;
      for (const c of p.cards) addCard(c);
      pairsHeld++;
    }
  }

  // Led-suit fillers.
  if (chosen.length < leadCount) {
    const inLedAsc = sortedLow.filter(
      (c) => effectiveSuit(c, ctx) === ledSuit && !isUsed(c),
    );
    const inLed = preference === 'high' ? [...inLedAsc].reverse() : inLedAsc;
    for (const c of inLed) {
      if (chosen.length >= leadCount) break;
      addCard(c);
    }
  }

  if (chosen.length >= leadCount) {
    return legalOrCanonical(chosen, leadParts, leadClass, thrown, leadCount, ledSuit, pool, ctx, n);
  }

  // Non-led-suit fillers.
  const remainingPool = sortedLow.filter(
    (c) => effectiveSuit(c, ctx) !== ledSuit && !isUsed(c),
  );
  let fillerOrder: ReadonlyArray<Card>;
  if (preference === 'point-dump') {
    fillerOrder = [...remainingPool].sort((a, b) => {
      const dp = pointsForCard(b) - pointsForCard(a);
      if (dp !== 0) return dp;
      return compareCards(a, b, ctx);
    });
  } else if (preference === 'high') {
    fillerOrder = [...remainingPool].reverse();
  } else {
    fillerOrder = remainingPool;
  }
  for (const c of fillerOrder) {
    if (chosen.length >= leadCount) break;
    addCard(c);
  }
  return legalOrCanonical(chosen, leadParts, leadClass, thrown, leadCount, ledSuit, pool, ctx, n);
}

// Checks a bot's follow against the engine and, if it breaks a rule,
// returns the nearest legal follow instead: the structure the obligations
// demand (rules.md §7.3), then the bot's own choice of led-suit cards,
// then the lowest other led-suit cards, then the bot's own off-suit cards,
// then the lowest of the rest. Leads and legal follows pass unchanged.
// How many bot follows the guard has repaired, by bot type, since the last
// reset. Evaluations against these bots can report it, so a repair is a
// counted event rather than an invisible change of opponent.
const FOLLOW_REPAIRS = new Map<string, number>();
export function botFollowRepairs(): ReadonlyMap<string, number> {
  return new Map(FOLLOW_REPAIRS);
}
export function resetBotFollowRepairs(): void {
  FOLLOW_REPAIRS.clear();
}

function legalFollowOrRepair(
  state: GameState,
  seat: Seat,
  action: BotAction,
  type: BotType,
): BotAction {
  if (action.kind !== 'play_cards' || state.phase !== 'play') return action;
  const hand = state.currentHand;
  if (hand === null || hand.trumpRank === null) return action;
  const trick = hand.currentTrick;
  if (trick === null || trick.plays.length === 0) return action;
  const ctx: TrumpContext = { trumpRank: hand.trumpRank, trumpSuit: hand.trumpSuit };
  const n = state.config.numDecks;
  const myCards = hand.hands[seat] ?? [];
  const leadCards = trick.plays[0]!.cards;
  const leadClass = classifyCombo(leadCards, ctx, n);
  const thrownResult = leadClass.ok ? null : decomposeThrow(leadCards, ctx, n);
  const thrown = thrownResult !== null && thrownResult.ok ? thrownResult.throw : null;
  if (!leadClass.ok && thrown === null) return action;
  const check = (cards: ReadonlyArray<Card>): boolean =>
    leadClass.ok
      ? validateFollow(leadClass.combo, cards, myCards, ctx, n).ok
      : validateFollowThrow(thrown!, cards, myCards, ctx, n).ok;
  if (check(action.cards)) return action;
  FOLLOW_REPAIRS.set(type, (FOLLOW_REPAIRS.get(type) ?? 0) + 1);

  const leadParts = leadClass.ok ? [leadClass.combo] : thrown!.components;
  const leadCount = leadCards.length;
  const ledSuit = leadClass.ok ? leadClass.combo.effectiveSuit : thrown!.effectiveSuit;
  const inLed = myCards.filter((c) => effectiveSuit(c, ctx) === ledSuit);
  const core = obligatoryCore(leadObligations(leadParts, n), leadCount, inLed, ctx, n);
  // The core is the obligations' structure followed by led-suit filler of
  // its own choosing; keep only the structure (cards held as an n-kind in
  // the core) so the bot's choice can replace the filler.
  const inCore = new Map<string, number>();
  for (const c of core) inCore.set(cardKey(c), (inCore.get(cardKey(c)) ?? 0) + 1);
  const identity = (c: Card): string => `${cardKey(c)}#${c.deckId}`;
  const out: Card[] = [];
  const used = new Set<string>();
  const add = (c: Card): void => {
    if (out.length >= leadCount || used.has(identity(c))) return;
    out.push(c);
    used.add(identity(c));
  };
  for (const c of core) if ((inCore.get(cardKey(c)) ?? 0) >= n) add(c);
  const low = (cards: ReadonlyArray<Card>): Card[] => [...cards].sort((a, b) => compareCards(a, b, ctx));
  const isLed = (c: Card): boolean => effectiveSuit(c, ctx) === ledSuit;
  for (const c of action.cards) if (isLed(c)) add(c);
  for (const c of low(inLed)) add(c);
  for (const c of action.cards) add(c);
  for (const c of low(myCards)) add(c);
  if (check(out)) return { kind: 'play_cards', cards: out };
  return { kind: 'play_cards', cards: canonicalFollow(leadParts, leadCount, ledSuit, myCards, ctx, n) };
}

// The heuristics above choose *which* legal follow to play; this is the
// guarantee that what they chose is one. A bot that hands the engine a
// move it refuses takes the whole game down, and the shapes that reach
// here -- throws carrying several components, holdings that can supply
// one obligation but not another -- are the ones a hand-written
// selection is most likely to get wrong. `canonicalFollow` is the
// engine's own answer and is always legal.
function legalOrCanonical(
  chosen: ReadonlyArray<Card>,
  leadParts: ReadonlyArray<ClassifiedCombo>,
  leadClass: ReturnType<typeof classifyCombo>,
  thrown: ThrowDecomposition | null,
  leadCount: number,
  ledSuit: ReturnType<typeof effectiveSuit>,
  hand: ReadonlyArray<Card>,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const verdict = leadClass.ok
    ? validateFollow(leadClass.combo, chosen, hand, ctx, n)
    : thrown !== null
      ? validateFollowThrow(thrown, chosen, hand, ctx, n)
      : { ok: true as const };
  if (verdict.ok) return { kind: 'play_cards', cards: [...chosen] };
  return {
    kind: 'play_cards',
    cards: canonicalFollow(leadParts, leadCount, ledSuit, hand, ctx, n),
  };
}

// =========================================================================
// Strategy: smart
// =========================================================================
//
// A multi-heuristic agent designed to outperform the random / lowball
// baselines.
//
// Pre-play:
//   - Declare trump in the suit where we're longest, escalating to pair
//     (or joker pair) when held. Don't override a partner's declaration.
//   - Kitty burial: try to void a short side suit while preserving aces,
//     pairs, and point cards in the playable hand.
//
// Play (leading):
//   - Lead from strength: non-trump tractor > ace pair > ace single >
//     other high pairs > low non-point filler.
//
// Play (following): team-aware
//   - If teammate is currently winning, dump points (especially 10s/Ks).
//   - If an opponent is winning and we can beat the trick in led suit,
//     beat with the smallest combo that wins.
//   - If void in led suit and opponent is winning a trick with points,
//     trump cheaply.
//   - Otherwise, dump the lowest non-trump non-point card.

function pickSmart(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  if (trick === null) {
    return smartLead(myCards, ctx, n);
  }
  return smartFollow(state, seat, myCards, trick, ctx, n);
}

// ---- smart: declare -----------------------------------------------------

// Dealing-phase declare logic for any smart bot. Decides whether to
// declare RIGHT NOW given only the revealed prefix of the bot's own
// hand. The bot does NOT see un-dealt cards.
//
// Timing strategy:
//   - Strong shapes (joker pair, suit pair of rank-R) get declared
//     immediately when revealed. Pairs can't be improved upon by waiting
//     and they prevent opponents from declaring a weaker suit. Joker
//     pairs (no-trump) are top tier — can never be overridden.
//   - Single rank-R: wait until at least half the bot's hand is dealt.
//     With <50% visibility you might still uncover a pair, or have a
//     better suit to declare in — committing too early locks in your
//     weakest declaration in a suit that may not be your strongest.
//     If an opponent has already declared, however, jump in immediately
//     and pick the best single (smartDeclare may upgrade them).
function pickDealingPhaseDeclare(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };

  const fullHand = hand.hands[seat] ?? [];
  const revealedCount = hand.cardsDealtBySeat[seat] ?? 0;
  if (revealedCount === 0) return { kind: 'wait' };
  const visibleHand = fullHand.slice(0, revealedCount);

  const declarerLevel = state.teamLevels[teamOf(state, seat)]!;
  const R: NaturalRank | null =
    state.landlord !== null ? hand.trumpRank : declarerLevel;
  if (R === null) return { kind: 'wait' };

  const standing = hand.standingDeclaration;
  // Never override our own team's standing declaration.
  if (
    standing !== null &&
    teamOf(state, standing.seat) === teamOf(state, seat)
  ) {
    return { kind: 'wait' };
  }

  const avail = availableDeclarationsFor(visibleHand, R, standing);
  if (avail.length === 0) return { kind: 'wait' };

  // Strong shapes go immediately.
  const bigJokerPair = avail.find(
    (a) => a.kind === 'joker-pair' && a.jokerRank === 'big',
  );
  if (bigJokerPair !== undefined) {
    return { kind: 'declare', cards: [...bigJokerPair.cards] };
  }
  const smallJokerPair = avail.find(
    (a) => a.kind === 'joker-pair' && a.jokerRank === 'small',
  );
  if (smallJokerPair !== undefined) {
    return { kind: 'declare', cards: [...smallJokerPair.cards] };
  }
  const pair = avail.find((a) => a.kind === 'pair');
  if (pair !== undefined) {
    return { kind: 'declare', cards: [...pair.cards] };
  }

  // Only singles available. Hold off unless either half the hand has
  // been dealt OR someone else has already declared (in which case
  // the situation is forced — claim now or get locked out).
  const halfDealt = revealedCount * 2 >= fullHand.length;
  if (!halfDealt && standing === null) {
    return { kind: 'wait' };
  }
  return smartDeclare(state, seat, visibleHand, hand);
}

function smartDeclare(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  hand: HandState,
): BotAction {
  const R: NaturalRank | null =
    state.landlord !== null
      ? hand.trumpRank
      : state.teamLevels[teamOf(state, seat)]!;
  if (R === null) return { kind: 'wait' };

  const standing = hand.standingDeclaration;
  // Never override our own team's standing declaration.
  if (
    standing !== null &&
    teamOf(state, standing.seat) === teamOf(state, seat)
  ) {
    return { kind: 'wait' };
  }

  const avail = availableDeclarationsFor(myCards, R, standing);
  if (avail.length === 0) return { kind: 'wait' };

  // Suit strength = number of cards in that suit, excluding rank-R
  // (which become trump regardless).
  const suitStrength: Record<Suit, number> = {
    spades: 0,
    hearts: 0,
    diamonds: 0,
    clubs: 0,
  };
  for (const c of myCards) {
    if (c.kind === 'standard' && c.rank !== R) suitStrength[c.suit]++;
  }

  type SuitDecl = Extract<
    ReturnType<typeof availableDeclarationsFor>[number],
    { suit: Suit }
  >;
  const pairs = avail.filter((a): a is SuitDecl & { kind: 'pair' } => a.kind === 'pair');
  const singles = avail.filter(
    (a): a is SuitDecl & { kind: 'single' } => a.kind === 'single',
  );
  const bigJokerPair = avail.find(
    (a) => a.kind === 'joker-pair' && a.jokerRank === 'big',
  );
  const smallJokerPair = avail.find(
    (a) => a.kind === 'joker-pair' && a.jokerRank === 'small',
  );

  pairs.sort((a, b) => suitStrength[b.suit] - suitStrength[a.suit]);
  singles.sort((a, b) => suitStrength[b.suit] - suitStrength[a.suit]);

  if (standing !== null) {
    // Override an opposing-team standing declaration with minimal escalation.
    const standingT = declarationTier(standing);
    if (standingT < 2 && pairs.length > 0) {
      return { kind: 'declare', cards: [...pairs[0]!.cards] };
    }
    if (standingT < 3 && smallJokerPair) {
      return { kind: 'declare', cards: [...smallJokerPair.cards] };
    }
    if (standingT < 4 && bigJokerPair) {
      return { kind: 'declare', cards: [...bigJokerPair.cards] };
    }
    return { kind: 'wait' };
  }

  // Fresh declaration: lead with whatever we have, preferring strength.
  if (pairs.length > 0) {
    return { kind: 'declare', cards: [...pairs[0]!.cards] };
  }
  if (singles.length > 0) {
    return { kind: 'declare', cards: [...singles[0]!.cards] };
  }
  if (bigJokerPair) return { kind: 'declare', cards: [...bigJokerPair.cards] };
  if (smallJokerPair) {
    return { kind: 'declare', cards: [...smallJokerPair.cards] };
  }
  return { kind: 'wait' };
}

// ---- smart: kitty burial ------------------------------------------------

function smartBury(
  state: GameState,
  hand: HandState,
  myCards: ReadonlyArray<Card>,
): BotAction {
  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank!,
    trumpSuit: hand.trumpSuit,
  };
  const kittySize = state.config.kittySize;
  const n = state.config.numDecks;

  const nonTrumpCards: StandardCard[] = [];
  const trumpCards: Card[] = [];
  for (const c of myCards) {
    if (isTrump(c, ctx)) trumpCards.push(c);
    else if (c.kind === 'standard') nonTrumpCards.push(c);
  }

  // Pair-tag every card so we don't blindly break pairs when burying.
  const pairKeys = new Set(
    findNKinds(nonTrumpCards, n).map((p) => cardKey(p.cards[0]!)),
  );

  // Group non-trumps by suit.
  const bySuit = new Map<Suit, StandardCard[]>();
  for (const c of nonTrumpCards) {
    const list = bySuit.get(c.suit) ?? [];
    list.push(c);
    bySuit.set(c.suit, list);
  }
  for (const list of bySuit.values()) {
    list.sort((a, b) => compareCards(a, b, ctx));
  }

  // Per-card burial score (lower = more burial-worthy).
  function score(c: StandardCard): number {
    let s = naturalRankIndex(c.rank);
    s += pointsForCard(c) * 8;
    if (pairKeys.has(cardKey(c))) s += 30;
    if (c.rank === 'A') s += 200;
    return s;
  }

  const chosen: Card[] = [];
  const chosenKeys = new Set<string>();
  const includeCard = (c: Card): void => {
    const k = identityKey(c);
    if (chosenKeys.has(k)) return;
    chosen.push(c);
    chosenKeys.add(k);
  };

  // Pass 1: greedily void short side suits (where the suit's cards are
  // safe to bury — no aces).
  const suitsAsc = [...bySuit.entries()].sort(
    (a, b) => a[1].length - b[1].length,
  );
  for (const [, cards] of suitsAsc) {
    if (cards.length === 0) continue;
    if (chosen.length + cards.length > kittySize) continue;
    if (cards.some((c) => c.rank === 'A')) continue;
    // Don't bury an entire suit if doing so means tossing a K/10 pair
    // (those are pricey to lose to attackers' kitty bonus).
    const points = sumPoints(cards);
    if (points >= 20 && cards.length <= 4) continue;
    for (const c of cards) includeCard(c);
  }

  // Pass 2: fill the rest of the kitty with lowest-scored cards across
  // the remaining non-trumps.
  if (chosen.length < kittySize) {
    const remaining = nonTrumpCards.filter(
      (c) => !chosenKeys.has(identityKey(c)),
    );
    remaining.sort((a, b) => score(a) - score(b));
    for (const c of remaining) {
      if (chosen.length >= kittySize) break;
      includeCard(c);
    }
  }

  // Pass 3 (rare): bury lowest trumps to fill (e.g., very trump-heavy hand).
  if (chosen.length < kittySize) {
    const trumpSorted = [...trumpCards].sort((a, b) => compareCards(a, b, ctx));
    for (const c of trumpSorted) {
      if (chosen.length >= kittySize) break;
      includeCard(c);
    }
  }

  return { kind: 'replace_kitty', cards: chosen.slice(0, kittySize) };
}

// ---- smart: leading -----------------------------------------------------

function smartLead(
  myCards: ReadonlyArray<Card>,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const sorted = [...myCards].sort((a, b) => compareCards(a, b, ctx));

  // Maximal non-trump tractors first (only longest is "best" — shorter
  // sub-tractors share cards, so we'd never lead them while a longer one
  // exists).
  const tractors = findTractors(myCards, ctx, n).filter(
    (t) => effectiveSuit(t.cards[0]!, ctx) !== 'trump',
  );
  if (tractors.length > 0) {
    const best = tractors.reduce((a, b) => {
      if (b.length !== a.length) return b.length > a.length ? b : a;
      const cmp = compareCards(
        b.cards[b.cards.length - 1]!,
        a.cards[a.cards.length - 1]!,
        ctx,
      );
      return cmp > 0 ? b : a;
    });
    return { kind: 'play_cards', cards: [...best.cards] };
  }

  // Non-trump pairs.
  const pairs = findNKinds(myCards, n).filter(
    (p) => effectiveSuit(p.cards[0]!, ctx) !== 'trump',
  );

  // Ace pairs.
  const acePairs = pairs.filter(
    (p) => p.cards[0]!.kind === 'standard' && p.cards[0]!.rank === 'A',
  );
  if (acePairs.length > 0) {
    return { kind: 'play_cards', cards: [...acePairs[0]!.cards] };
  }

  // Ace singles in non-trump.
  const nonTrumpAces = myCards.filter(
    (c) => c.kind === 'standard' && c.rank === 'A' && !isTrump(c, ctx),
  );
  if (nonTrumpAces.length > 0) {
    return { kind: 'play_cards', cards: [nonTrumpAces[0]!] };
  }

  // High non-trump pairs (next best after aces).
  if (pairs.length > 0) {
    pairs.sort((a, b) => compareCards(b.cards[0]!, a.cards[0]!, ctx));
    return { kind: 'play_cards', cards: [...pairs[0]!.cards] };
  }

  // Lowest non-point non-trump single — keeps points and trumps for later.
  const filler = sorted.filter(
    (c) => !isTrump(c, ctx) && pointsForCard(c) === 0,
  );
  if (filler.length > 0) {
    return { kind: 'play_cards', cards: [filler[0]!] };
  }

  // Lowest non-trump (point card).
  const nonTrump = sorted.filter((c) => !isTrump(c, ctx));
  if (nonTrump.length > 0) {
    return { kind: 'play_cards', cards: [nonTrump[0]!] };
  }

  // Only trumps left — lead lowest trump.
  return { kind: 'play_cards', cards: [sorted[0]!] };
}

// ---- smart: following ---------------------------------------------------

function smartFollow(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const lead = trick.plays[0]!;
  const leadCount = lead.cards.length;
  const leadCls = classifyCombo(lead.cards, ctx, n);
  const ledSuit = leadCls.ok
    ? leadCls.combo.effectiveSuit
    : effectiveSuit(lead.cards[0]!, ctx);

  // Current winner of the trick so far.
  let winnerSeat: Seat = lead.seat;
  let bestCombo: ClassifiedCombo | null = leadCls.ok ? leadCls.combo : null;
  for (let i = 1; i < trick.plays.length; i++) {
    const p = trick.plays[i]!;
    const cls = classifyCombo(p.cards, ctx, n);
    if (cls.ok && bestCombo && comboBeats(cls.combo, bestCombo) > 0) {
      winnerSeat = p.seat;
      bestCombo = cls.combo;
    }
  }
  const myTeam = teamOf(state, seat);
  const teammateWinning = teamOf(state, winnerSeat) === myTeam;
  const trickPoints = sumPoints(trick.plays.flatMap((p) => [...p.cards]));
  const numPlayers = state.config.numPlayers;
  const isLastSeat = trick.plays.length === numPlayers - 1;

  const myInLed = myCards.filter((c) => effectiveSuit(c, ctx) === ledSuit);

  // ---- Tractor lead --------------------------------------------------
  if (leadCls.ok && leadCls.combo.kind === 'tractor') {
    const k = leadCls.combo.length;
    const matchingTractors = findTractors(myInLed, ctx, n).filter(
      (t) => t.length === k,
    );

    if (matchingTractors.length > 0) {
      matchingTractors.sort((a, b) =>
        compareCards(
          a.cards[a.cards.length - 1]!,
          b.cards[b.cards.length - 1]!,
          ctx,
        ),
      );
      if (!teammateWinning && bestCombo) {
        for (const t of matchingTractors) {
          const cls = classifyCombo(t.cards, ctx, n);
          if (cls.ok && comboBeats(cls.combo, bestCombo) > 0) {
            return { kind: 'play_cards', cards: [...t.cards] };
          }
        }
      }
      // Default: lowest matching tractor (saves bigger combos for later).
      return { kind: 'play_cards', cards: [...matchingTractors[0]!.cards] };
    }

    // No tractor match. Build a follow that satisfies pair-and-fill
    // obligations: include all pairs in led suit, then fill with led
    // suit, then with non-led-suit dump.
    return buildGenericFollow(
      state,
      myCards,
      myInLed,
      leadCount,
      ledSuit,
      ctx,
      n,
      teammateWinning,
      trickPoints,
      isLastSeat,
      bestCombo,
    );
  }

  // ---- Pair lead -----------------------------------------------------
  if (leadCls.ok && leadCls.combo.kind === 'nkind' && leadCls.combo.n === 2) {
    const pairsInLed = findNKinds(myInLed, n);
    if (pairsInLed.length > 0) {
      pairsInLed.sort((a, b) =>
        compareCards(a.cards[0]!, b.cards[0]!, ctx),
      );
      if (!teammateWinning && bestCombo) {
        for (const p of pairsInLed) {
          const cls = classifyCombo(p.cards, ctx, n);
          if (cls.ok && comboBeats(cls.combo, bestCombo) > 0) {
            return { kind: 'play_cards', cards: [...p.cards] };
          }
        }
      }
      return { kind: 'play_cards', cards: [...pairsInLed[0]!.cards] };
    }
    return buildGenericFollow(
      state,
      myCards,
      myInLed,
      leadCount,
      ledSuit,
      ctx,
      n,
      teammateWinning,
      trickPoints,
      isLastSeat,
      bestCombo,
    );
  }

  // ---- Single lead ---------------------------------------------------
  if (leadCls.ok && leadCls.combo.kind === 'single') {
    if (myInLed.length > 0) {
      const sortedLed = [...myInLed].sort((a, b) => compareCards(a, b, ctx));
      if (!teammateWinning && bestCombo) {
        // Beat with the smallest card in led suit that beats.
        for (const c of sortedLed) {
          const cls = classifyCombo([c], ctx, n);
          if (cls.ok && comboBeats(cls.combo, bestCombo) > 0) {
            return { kind: 'play_cards', cards: [c] };
          }
        }
        // Can't beat: dump lowest non-point led-suit card.
        const np = sortedLed.filter((c) => pointsForCard(c) === 0);
        return { kind: 'play_cards', cards: [(np[0] ?? sortedLed[0])!] };
      }
      // Teammate winning: dump the highest-value point card we hold in
      // led suit (so points stick to our pile).
      const points = sortedLed
        .filter((c) => pointsForCard(c) > 0)
        .sort((a, b) => pointsForCard(b) - pointsForCard(a));
      if (points.length > 0) {
        return { kind: 'play_cards', cards: [points[0]!] };
      }
      return { kind: 'play_cards', cards: [sortedLed[0]!] };
    }

    // Void in led suit — free to play any single card.
    return chooseSingleDiscard(
      myCards,
      ctx,
      n,
      teammateWinning,
      trickPoints,
      isLastSeat,
      bestCombo,
    );
  }

  // ---- Throw lead (auto-wins for leader) -----------------------------
  return buildGenericFollow(
    state,
    myCards,
    myInLed,
    leadCount,
    ledSuit,
    ctx,
    n,
    teammateWinning,
    trickPoints,
    isLastSeat,
    bestCombo,
  );
}

// Helpers for smartFollow ------------------------------------------------

function chooseSingleDiscard(
  myCards: ReadonlyArray<Card>,
  ctx: TrumpContext,
  n: number,
  teammateWinning: boolean,
  trickPoints: number,
  isLastSeat: boolean,
  bestCombo: ClassifiedCombo | null,
): BotAction {
  const trumps = myCards.filter((c) => isTrump(c, ctx));
  const nonTrump = myCards.filter((c) => !isTrump(c, ctx));
  const sortedNonTrump = [...nonTrump].sort((a, b) => compareCards(a, b, ctx));
  const sortedTrump = [...trumps].sort((a, b) => compareCards(a, b, ctx));

  // Teammate winning → dump the heaviest point card from non-trump.
  if (teammateWinning) {
    const points = nonTrump
      .filter((c) => pointsForCard(c) > 0)
      .sort((a, b) => pointsForCard(b) - pointsForCard(a));
    if (points.length > 0) {
      return { kind: 'play_cards', cards: [points[0]!] };
    }
    const np = sortedNonTrump.filter((c) => pointsForCard(c) === 0);
    if (np.length > 0) return { kind: 'play_cards', cards: [np[0]!] };
    if (sortedNonTrump.length > 0) {
      return { kind: 'play_cards', cards: [sortedNonTrump[0]!] };
    }
    return { kind: 'play_cards', cards: [sortedTrump[0]!] };
  }

  // Opponent winning. Consider trumping if there are points worth taking.
  const opponentBestIsNonTrump =
    bestCombo !== null && bestCombo.effectiveSuit !== 'trump';
  const shouldTrump =
    opponentBestIsNonTrump &&
    sortedTrump.length > 0 &&
    (trickPoints >= 10 || (isLastSeat && trickPoints >= 5));
  if (shouldTrump) {
    // Use the smallest trump that actually beats the current best.
    for (const c of sortedTrump) {
      const cls = classifyCombo([c], ctx, n);
      if (cls.ok && bestCombo && comboBeats(cls.combo, bestCombo) > 0) {
        return { kind: 'play_cards', cards: [c] };
      }
    }
  }

  // Dump lowest non-trump non-point.
  const np = sortedNonTrump.filter((c) => pointsForCard(c) === 0);
  if (np.length > 0) {
    return { kind: 'play_cards', cards: [np[0]!] };
  }
  if (sortedNonTrump.length > 0) {
    return { kind: 'play_cards', cards: [sortedNonTrump[0]!] };
  }
  return { kind: 'play_cards', cards: [sortedTrump[0]!] };
}

function buildGenericFollow(
  _state: GameState,
  myCards: ReadonlyArray<Card>,
  myInLed: ReadonlyArray<Card>,
  leadCount: number,
  ledSuit: ReturnType<typeof effectiveSuit>,
  ctx: TrumpContext,
  n: number,
  teammateWinning: boolean,
  _trickPoints: number,
  _isLastSeat: boolean,
  _bestCombo: ClassifiedCombo | null,
): BotAction {
  const chosen: Card[] = [];
  const chosenKeys = new Set<string>();
  const add = (c: Card): boolean => {
    const k = identityKey(c);
    if (chosenKeys.has(k)) return false;
    chosen.push(c);
    chosenKeys.add(k);
    return true;
  };

  // Step 1: include every pair we have in led suit (pair obligation).
  const pairsInLed = findNKinds(myInLed, n);
  pairsInLed.sort((a, b) => compareCards(a.cards[0]!, b.cards[0]!, ctx));
  for (const p of pairsInLed) {
    if (chosen.length + p.cards.length > leadCount) break;
    for (const c of p.cards) add(c);
  }

  // Step 2: fill with led-suit singles (lowest first when dumping;
  // highest first when teammate is winning, to capture points).
  const sortedLed = [...myInLed].sort((a, b) => compareCards(a, b, ctx));
  const orderLed = teammateWinning ? [...sortedLed].reverse() : sortedLed;
  for (const c of orderLed) {
    if (chosen.length >= leadCount) break;
    add(c);
  }

  // Step 3: fill the rest with non-led cards.
  if (chosen.length < leadCount) {
    const remaining = myCards.filter(
      (c) => effectiveSuit(c, ctx) !== ledSuit,
    );
    let order: Card[];
    if (teammateWinning) {
      // Dump points (non-trump first), then trumps as last resort.
      order = [...remaining].sort((a, b) => {
        const aT = isTrump(a, ctx) ? 1 : 0;
        const bT = isTrump(b, ctx) ? 1 : 0;
        if (aT !== bT) return aT - bT;
        const dp = pointsForCard(b) - pointsForCard(a);
        if (dp !== 0) return dp;
        return compareCards(a, b, ctx);
      });
    } else {
      // Save trumps, dump cheap non-points first.
      order = [...remaining].sort((a, b) => {
        const aT = isTrump(a, ctx) ? 1 : 0;
        const bT = isTrump(b, ctx) ? 1 : 0;
        if (aT !== bT) return aT - bT;
        const aP = pointsForCard(a) > 0 ? 1 : 0;
        const bP = pointsForCard(b) > 0 ? 1 : 0;
        if (aP !== bP) return aP - bP;
        return compareCards(a, b, ctx);
      });
    }
    for (const c of order) {
      if (chosen.length >= leadCount) break;
      add(c);
    }
  }

  return { kind: 'play_cards', cards: chosen };
}

function identityKey(c: Card): string {
  if (c.kind === 'joker') return `J${c.rank}-${c.deckId}`;
  return `S${c.suit}${c.rank}-${c.deckId}`;
}

// =========================================================================
// Strategy: smart-v2
// =========================================================================
//
// Builds on smart-v1 with a one-ply trick search for follow decisions:
//
//   1. **Pre-play (declare, kitty bury)**: reuse v1.
//   2. **Leading**: reuse v1.
//   3. **Following**: enumerate candidate follows, then for each candidate
//      simulate the rest of the trick with v1's policy filling the other
//      seats. Score = points captured by our team in the trick, with a
//      small penalty for using trumps and aces. Pick the best.
//   4. **Last-seat plays**: use v1's smart-v1 follow (already optimal —
//      simulation reduces to evaluating a known outcome).
//
// The search is one-ply (one trick) — fast enough to run thousands of
// games in seconds while giving v1 a tangible upgrade.

function pickSmartV2(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  if (trick === null) {
    return smartLead(myCards, ctx, n);
  }
  return smartV2SearchFollow(state, seat, myCards, trick, ctx, n);
}

// ---- smart-v2: declare --------------------------------------------------

function smartV2Declare(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  hand: HandState,
): BotAction {
  const R: NaturalRank | null =
    state.landlord !== null
      ? hand.trumpRank
      : state.teamLevels[teamOf(state, seat)]!;
  if (R === null) return { kind: 'wait' };

  const standing = hand.standingDeclaration;
  if (
    standing !== null &&
    teamOf(state, standing.seat) === teamOf(state, seat)
  ) {
    return { kind: 'wait' };
  }

  const avail = availableDeclarationsFor(myCards, R, standing);
  if (avail.length === 0) return { kind: 'wait' };

  const suitStrength: Record<Suit, number> = {
    spades: 0, hearts: 0, diamonds: 0, clubs: 0,
  };
  for (const c of myCards) {
    if (c.kind === 'standard' && c.rank !== R) suitStrength[c.suit]++;
  }
  let jokerCount = 0;
  for (const c of myCards) if (c.kind === 'joker') jokerCount++;

  function declScore(d: (typeof avail)[number]): number {
    if (d.kind === 'joker-pair') {
      // No-trump declaration: trump = rank-R cards in all suits + jokers.
      const offSuitR = myCards.filter(
        (c) => c.kind === 'standard' && c.rank === R,
      ).length;
      return offSuitR + jokerCount + (d.jokerRank === 'big' ? 1 : 0);
    }
    const baseStrength = suitStrength[d.suit];
    const tierBonus = d.kind === 'pair' ? 1 : 0;
    return baseStrength * 2 + tierBonus;
  }

  const ranked = [...avail].sort((a, b) => declScore(b) - declScore(a));
  return { kind: 'declare', cards: [...ranked[0]!.cards] };
}

// ---- smart-v2: 4th-seat follow with perfect info ------------------------

function smartV2LastSeat(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const lead = trick.plays[0]!;
  const leadCount = lead.cards.length;
  const leadCls = classifyCombo(lead.cards, ctx, n);
  const ledSuit = leadCls.ok
    ? leadCls.combo.effectiveSuit
    : effectiveSuit(lead.cards[0]!, ctx);

  // Identify current winner.
  let winnerSeat: Seat = lead.seat;
  let bestCombo: ClassifiedCombo | null = leadCls.ok ? leadCls.combo : null;
  for (let i = 1; i < trick.plays.length; i++) {
    const p = trick.plays[i]!;
    const cls = classifyCombo(p.cards, ctx, n);
    if (cls.ok && bestCombo && comboBeats(cls.combo, bestCombo) > 0) {
      winnerSeat = p.seat;
      bestCombo = cls.combo;
    }
  }
  const myTeam = teamOf(state, seat);
  const teammateWinning = teamOf(state, winnerSeat) === myTeam;
  const myInLed = myCards.filter((c) => effectiveSuit(c, ctx) === ledSuit);

  // ---- Lost: minimize cost. Use v1's smart follow (it already
  // handles "can I cheaply beat the trick?" correctly).
  if (!teammateWinning) {
    return smartFollow(state, seat, myCards, trick, ctx, n);
  }

  // ---- Won: maximize points. Build the maximum-point legal play.

  // Tractor lead with matching tractor → pick the one with most points.
  if (leadCls.ok && leadCls.combo.kind === 'tractor') {
    const k = leadCls.combo.length;
    const matching = findTractors(myInLed, ctx, n).filter(
      (t) => t.length === k,
    );
    if (matching.length > 0) {
      const byPoints = [...matching].sort(
        (a, b) => sumPoints(b.cards) - sumPoints(a.cards),
      );
      return { kind: 'play_cards', cards: [...byPoints[0]!.cards] };
    }
    return buildMaxPointFollow(myCards, myInLed, leadCount, ledSuit, ctx, n);
  }

  // Pair lead with matching pair → pick the highest-point pair.
  if (leadCls.ok && leadCls.combo.kind === 'nkind' && leadCls.combo.n === 2) {
    const pairs = findNKinds(myInLed, n);
    if (pairs.length > 0) {
      const byPoints = [...pairs].sort(
        (a, b) => sumPoints(b.cards) - sumPoints(a.cards),
      );
      return { kind: 'play_cards', cards: [...byPoints[0]!.cards] };
    }
    return buildMaxPointFollow(myCards, myInLed, leadCount, ledSuit, ctx, n);
  }

  // Single lead with led-suit card → drop the heaviest point card in led suit.
  if (leadCls.ok && leadCls.combo.kind === 'single' && myInLed.length > 0) {
    const sortedLed = [...myInLed].sort(
      (a, b) => pointsForCard(b) - pointsForCard(a),
    );
    if (pointsForCard(sortedLed[0]!) > 0) {
      return { kind: 'play_cards', cards: [sortedLed[0]!] };
    }
    // No led-suit point card; play the lowest led-suit card.
    const asc = [...myInLed].sort((a, b) => compareCards(a, b, ctx));
    return { kind: 'play_cards', cards: [asc[0]!] };
  }

  // Single lead, void in led suit → dump the heaviest non-trump point card.
  if (leadCls.ok && leadCls.combo.kind === 'single' && myInLed.length === 0) {
    const nonTrump = myCards.filter((c) => !isTrump(c, ctx));
    const pointsDesc = [...nonTrump].sort(
      (a, b) => pointsForCard(b) - pointsForCard(a),
    );
    if (pointsDesc.length > 0 && pointsForCard(pointsDesc[0]!) > 0) {
      return { kind: 'play_cards', cards: [pointsDesc[0]!] };
    }
    // No non-trump point; play lowest non-trump (or trump if forced).
    const sortedNT = [...nonTrump].sort((a, b) => compareCards(a, b, ctx));
    if (sortedNT.length > 0) {
      return { kind: 'play_cards', cards: [sortedNT[0]!] };
    }
    const trumps = [...myCards]
      .filter((c) => isTrump(c, ctx))
      .sort((a, b) => compareCards(a, b, ctx));
    return { kind: 'play_cards', cards: [trumps[0]!] };
  }

  // Tractor lead with no matching tractor / throw lead / pair lead with no
  // matching pair → maximize points via buildMaxPointFollow.
  return buildMaxPointFollow(myCards, myInLed, leadCount, ledSuit, ctx, n);
}

// Builds a legal follow of `leadCount` cards that maximizes captured
// points while satisfying the led-suit obligation. Used in last-seat
// teammate-winning scenarios. Note: doesn't try to satisfy higher-order
// pair/tractor structure obligations beyond what led-suit fill gives;
// callers should handle those upstream when a matching combo exists.
function buildMaxPointFollow(
  myCards: ReadonlyArray<Card>,
  myInLed: ReadonlyArray<Card>,
  leadCount: number,
  ledSuit: EffectiveSuit,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const chosen: Card[] = [];
  const used = new Set<string>();
  const add = (c: Card): void => {
    const k = identityKey(c);
    if (used.has(k)) return;
    chosen.push(c);
    used.add(k);
  };

  // Step 1: pair obligation in led suit (pair leads + tractor leads).
  const pairs = findNKinds(myInLed, n);
  const pairsByPoints = [...pairs].sort(
    (a, b) => sumPoints(b.cards) - sumPoints(a.cards),
  );
  for (const p of pairsByPoints) {
    if (chosen.length + p.cards.length > leadCount) break;
    for (const c of p.cards) add(c);
  }

  // Step 2: led-suit fill, points-first.
  const ledByPoints = [...myInLed].sort((a, b) => {
    const dp = pointsForCard(b) - pointsForCard(a);
    if (dp !== 0) return dp;
    return compareCards(b, a, ctx);
  });
  for (const c of ledByPoints) {
    if (chosen.length >= leadCount) break;
    add(c);
  }

  // Step 3: non-led fill, points-first non-trump (don't waste trumps for
  // a teammate-winning trick).
  if (chosen.length < leadCount) {
    const rest = myCards.filter((c) => effectiveSuit(c, ctx) !== ledSuit);
    const order = [...rest].sort((a, b) => {
      const aT = isTrump(a, ctx) ? 1 : 0;
      const bT = isTrump(b, ctx) ? 1 : 0;
      if (aT !== bT) return aT - bT;
      const dp = pointsForCard(b) - pointsForCard(a);
      if (dp !== 0) return dp;
      return compareCards(a, b, ctx);
    });
    for (const c of order) {
      if (chosen.length >= leadCount) break;
      add(c);
    }
  }
  return { kind: 'play_cards', cards: chosen };
}

// ---- smart-v2: one-ply search follow ------------------------------------

// Generates candidate follows, scores each by simulating the rest of the
// trick with smart-v1 filling other seats, and picks the highest-scoring
// candidate. Score = (points captured by my team in this trick) minus
// small penalties for using trumps and aces.
function smartV2SearchFollow(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick,
  ctx: TrumpContext,
  n: number,
): BotAction {
  // Gather candidates: legalEvents + smart-v1's own pick.
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    const key = candidateKey(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action = smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (candidates.length === 0) {
    // Should not happen, but defensively fall back to v1.
    return v1Action;
  }

  const myTeam = teamOf(state, seat);
  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreFollowCandidate(state, seat, cand, myTeam, ctx);
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

function candidateKey(cards: ReadonlyArray<Card>): string {
  return cards.map(identityKey).sort().join('|');
}

// Score a single candidate follow by simulating the rest of the trick.
function scoreFollowCandidate(
  state: GameState,
  seat: Seat,
  candidate: ReadonlyArray<Card>,
  myTeam: TeamId,
  ctx: TrumpContext,
): number {
  // Apply our candidate.
  const r0 = applyEvent(state, {
    kind: 'play_cards',
    seat,
    cards: candidate,
  });
  if (!r0.ok) return -1e9;
  let s = r0.state;

  // Simulate the remaining seats (if any) using smart-v1.
  let guard = 0;
  while (s.phase === 'play' && guard++ < 8) {
    const trick = s.currentHand?.currentTrick;
    if (trick === null || trick === undefined) break;
    if (trick.plays.length >= s.config.numPlayers) break;
    const next = nextToPlay(s);
    if (next === null) break;
    const action = pickBotActionUnguarded(s, next, 'smart');
    if (action.kind !== 'play_cards') break;
    const r = applyEvent(s, {
      kind: 'play_cards',
      seat: next,
      cards: action.cards,
    });
    if (!r.ok) break;
    s = r.state;
  }

  // Identify the trick we just (mostly) completed.
  const completedTrick =
    s.currentHand?.currentTrick ??
    s.currentHand?.tricks[s.currentHand.tricks.length - 1] ??
    null;
  if (completedTrick === null) return 0;

  // Resolve winner.
  const lead = completedTrick.plays[0]!;
  const leadCls = classifyCombo(lead.cards, ctx, 2);
  let winner: Seat = lead.seat;
  let bestCombo: ClassifiedCombo | null = leadCls.ok ? leadCls.combo : null;
  for (let i = 1; i < completedTrick.plays.length; i++) {
    const p = completedTrick.plays[i]!;
    const cls = classifyCombo(p.cards, ctx, 2);
    if (cls.ok && bestCombo && comboBeats(cls.combo, bestCombo) > 0) {
      winner = p.seat;
      bestCombo = cls.combo;
    }
  }

  let trickPoints = 0;
  for (const p of completedTrick.plays) {
    for (const c of p.cards) trickPoints += pointsForCard(c);
  }

  const myWon = teamOf(state, winner) === myTeam;
  let score = myWon ? trickPoints : -trickPoints;

  // Card-cost penalty: discourage wasting trumps and aces.
  // Use the *candidate* cards we're committing.
  for (const c of candidate) {
    if (isTrump(c, ctx)) {
      // Higher penalty for stronger trump tiers.
      // joker = high cost; trump-rank-of-trump-suit = medium; off-suit-R = lower;
      // natural trump-suit ranks = lowest.
      if (c.kind === 'joker') score -= c.rank === 'big' ? 4 : 3;
      else if (c.rank === ctx.trumpRank && c.suit === ctx.trumpSuit) score -= 2;
      else if (c.rank === ctx.trumpRank) score -= 1.5;
      else score -= 0.8;
    } else if (c.kind === 'standard') {
      if (c.rank === 'A') score -= 1.5;
      else if (c.rank === 'K') score -= 0.3;
    }
  }

  return score;
}

// =========================================================================
// Strategy: smart-v3
// =========================================================================
//
// Builds on smart-v2 with two extensions:
//
//   1. **Search-based leading**: when leading, enumerate every legal lead
//      (single, pair, tractor, safe throw) and simulate the trick to
//      completion with v1 followers. v2 used v1's heuristic for leads;
//      v3 picks the lead with the best simulated outcome.
//
//   2. **2-ply lookahead**: each candidate is scored not just by the
//      current trick but also by the next trick (with a discount). This
//      lets v3 prefer trick-winning options when "what we'd lead next"
//      is good, and prefer losing tricks when our hand is stuck.
//
// Card-cost penalties match v2 (high cards cost more). The opponent model
// remains smart-v1 — faster than recursing into v2, and v1 is strong
// enough to approximate other smart bots' play.

const SMART_V3_DISCOUNT = 0.6;
const SMART_V3_SEARCH_DEPTH = 2;

function pickSmartV3(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV3Search(state, seat, myCards, trick, ctx, n);
}

// Single search entry point for both leads and follows. Behavior is the
// same — enumerate candidates, simulate, score, pick best.
function smartV3Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  // Build candidate list.
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  // Include the v1 heuristic pick as an extra candidate (catches anything
  // legalEvents missed and gives a safe fallback when scoring ties).
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (candidates.length === 0) return v1Action;

  const myTeam = teamOf(state, seat);
  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidate2Ply(state, seat, cand, myTeam, ctx);
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

// Equivalent set key: cards by `cardKey` (ignores deckId — two A♥ from
// different decks are interchangeable for play).
function candidateKeyByRank(cards: ReadonlyArray<Card>): string {
  return cards.map(cardKey).sort().join('|');
}

// Apply candidate, then simulate up to SMART_V3_SEARCH_DEPTH complete
// tricks with v1 driving every seat. Returns net points to `myTeam`
// across all simulated tricks (with a discount for the second trick),
// minus a per-card cost penalty for the cards we're committing.
function scoreCandidate2Ply(
  state: GameState,
  seat: Seat,
  candidate: ReadonlyArray<Card>,
  myTeam: TeamId,
  ctx: TrumpContext,
): number {
  const r0 = applyEvent(state, {
    kind: 'play_cards',
    seat,
    cards: candidate,
  });
  if (!r0.ok) return -1e9;

  const pointsScore = simulateTricks(
    r0.state,
    myTeam,
    SMART_V3_SEARCH_DEPTH,
  );

  let penalty = 0;
  for (const c of candidate) {
    if (isTrump(c, ctx)) {
      if (c.kind === 'joker') penalty += c.rank === 'big' ? 4 : 3;
      else if (c.rank === ctx.trumpRank && c.suit === ctx.trumpSuit) {
        penalty += 2;
      } else if (c.rank === ctx.trumpRank) penalty += 1.5;
      else penalty += 0.8;
    } else if (c.kind === 'standard') {
      if (c.rank === 'A') penalty += 1.5;
      else if (c.rank === 'K') penalty += 0.3;
    }
  }
  return pointsScore - penalty;
}

// Simulate up to `depth` complete tricks from `state`, with v1 deciding
// every play (including continuations of the in-progress trick). Returns
// (net points to myTeam across simulated tricks), with the kth completed
// trick weighted by SMART_V3_DISCOUNT^(k-1).
function simulateTricks(
  initial: GameState,
  myTeam: TeamId,
  depth: number,
  opponentModel: BotType = 'smart',
): number {
  let s = initial;
  let score = 0;
  let weight = 1.0;

  for (let d = 0; d < depth; d++) {
    if (s.phase !== 'play' && s.phase !== 'trick_review') break;

    // Drive any in-progress trick to completion (3 followers max per trick).
    let guard = 0;
    while (s.phase === 'play' && guard++ < 5) {
      const next = nextToPlay(s);
      if (next === null) break;
      const action = pickBotActionUnguarded(s, next, opponentModel);
      if (action.kind !== 'play_cards') break;
      const r = applyEvent(s, {
        kind: 'play_cards',
        seat: next,
        cards: action.cards,
      });
      if (!r.ok) break;
      s = r.state;
    }

    // Resolve and accumulate the trick we just completed.
    if (s.phase === 'trick_review' && s.currentHand?.currentTrick) {
      const trick = s.currentHand.currentTrick;
      if (trick.plays.length === s.config.numPlayers) {
        const trickPoints = pointsInTrickPlays(trick.plays);
        const winner = winnerOfActiveTrick(
          trick,
          {
            trumpRank: s.currentHand.trumpRank!,
            trumpSuit: s.currentHand.trumpSuit,
          },
          s.config.numDecks,
        );
        const myWin = teamOf(s, winner) === myTeam;
        score += weight * (myWin ? trickPoints : -trickPoints);
      }
      // Advance to next trick (or end of hand).
      const r = applyEvent(s, { kind: 'advance_trick' });
      if (!r.ok) break;
      s = r.state;
    } else {
      // Hand is over or unexpected state — stop the lookahead.
      break;
    }

    weight *= SMART_V3_DISCOUNT;
  }
  return score;
}

function pointsInTrickPlays(
  plays: ReadonlyArray<{ cards: ReadonlyArray<Card> }>,
): number {
  let pts = 0;
  for (const p of plays) for (const c of p.cards) pts += pointsForCard(c);
  return pts;
}

function winnerOfActiveTrick(
  trick: ActiveTrick,
  ctx: TrumpContext,
  n: number,
): Seat {
  const lead = trick.plays[0]!;
  const leadCls = classifyCombo(lead.cards, ctx, n);
  let winner: Seat = lead.seat;
  let best: ClassifiedCombo | null = leadCls.ok ? leadCls.combo : null;
  for (let i = 1; i < trick.plays.length; i++) {
    const p = trick.plays[i]!;
    const cls = classifyCombo(p.cards, ctx, n);
    if (cls.ok && best && comboBeats(cls.combo, best) > 0) {
      winner = p.seat;
      best = cls.combo;
    }
  }
  return winner;
}

// =========================================================================
// Strategy: smart-v4
// =========================================================================
//
// Builds on smart-v3 with two improvements:
//
//   1. **3-ply search**: simulates 3 tricks per candidate instead of 2.
//      The third trick's points are discounted further (0.6^2 = 0.36),
//      so the new ply adds a smaller but still meaningful signal about
//      the trajectory of the hand.
//   2. **Card-tracking cost adjustment**: counts played cards so that a
//      non-A card promoted to highest-remaining in its suit (e.g., K
//      after both As are out) is treated as a guaranteed winner with
//      cost 0 — the search will readily play it to capture tricks
//      rather than treating it as a midweight save-for-later card.
//
// Declare and kitty reuse smart-v1's helpers (other variations tested
// — joker-over-single declaration, tractor-preservation kitty burial —
// reduced strength on aggregate in self-play head-to-heads).

function pickSmartV4(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    // Use v1's declare. The joker-over-single preference was tested but
    // gave up too many trumps for tier protection (single in long suit
    // gives ~12 expected trumps after override risk; joker pair gives
    // ~7).
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    // Reuse v1's bury. Tractor preservation was tested but it blocked
    // creating valuable voids in short suits (a low-value tractor in
    // the kitty is fine — 0 points × multiplier = 0).
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV4Search(state, seat, myCards, trick, ctx, n);
}

// ---- smart-v4: declare --------------------------------------------------
// Like v1's smartDeclare, but: when starting from no standing
// declaration and we have no pair, prefer a joker-pair (tier 3/4,
// unbeatable) over a single (tier 1, often overridden).
function smartDeclareV4(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  hand: HandState,
): BotAction {
  const R: NaturalRank | null =
    state.landlord !== null
      ? hand.trumpRank
      : state.teamLevels[teamOf(state, seat)]!;
  if (R === null) return { kind: 'wait' };

  const standing = hand.standingDeclaration;
  if (
    standing !== null &&
    teamOf(state, standing.seat) === teamOf(state, seat)
  ) {
    return { kind: 'wait' };
  }

  const avail = availableDeclarationsFor(myCards, R, standing);
  if (avail.length === 0) return { kind: 'wait' };

  const suitStrength: Record<Suit, number> = {
    spades: 0, hearts: 0, diamonds: 0, clubs: 0,
  };
  for (const c of myCards) {
    if (c.kind === 'standard' && c.rank !== R) suitStrength[c.suit]++;
  }

  type SuitDecl = Extract<
    ReturnType<typeof availableDeclarationsFor>[number],
    { suit: Suit }
  >;
  const pairs = avail.filter((a): a is SuitDecl & { kind: 'pair' } => a.kind === 'pair');
  const singles = avail.filter(
    (a): a is SuitDecl & { kind: 'single' } => a.kind === 'single',
  );
  const bigJokerPair = avail.find(
    (a) => a.kind === 'joker-pair' && a.jokerRank === 'big',
  );
  const smallJokerPair = avail.find(
    (a) => a.kind === 'joker-pair' && a.jokerRank === 'small',
  );

  pairs.sort((a, b) => suitStrength[b.suit] - suitStrength[a.suit]);
  singles.sort((a, b) => suitStrength[b.suit] - suitStrength[a.suit]);

  if (standing !== null) {
    const standingT = declarationTier(standing);
    if (standingT < 2 && pairs.length > 0) {
      return { kind: 'declare', cards: [...pairs[0]!.cards] };
    }
    if (standingT < 3 && smallJokerPair) {
      return { kind: 'declare', cards: [...smallJokerPair.cards] };
    }
    if (standingT < 4 && bigJokerPair) {
      return { kind: 'declare', cards: [...bigJokerPair.cards] };
    }
    return { kind: 'wait' };
  }

  // Fresh declaration. v4 ordering: pair > joker pair > single.
  if (pairs.length > 0) {
    return { kind: 'declare', cards: [...pairs[0]!.cards] };
  }
  if (bigJokerPair) return { kind: 'declare', cards: [...bigJokerPair.cards] };
  if (smallJokerPair) {
    return { kind: 'declare', cards: [...smallJokerPair.cards] };
  }
  if (singles.length > 0) {
    return { kind: 'declare', cards: [...singles[0]!.cards] };
  }
  return { kind: 'wait' };
}

// ---- smart-v4: kitty burial --------------------------------------------
// Like v1's smartBury, but adds a strong tractor-preservation penalty:
// cards belonging to an existing length-2+ tractor in the non-trump
// portion of the hand are heavily penalized for burial.
function smartBuryV4(
  state: GameState,
  hand: HandState,
  myCards: ReadonlyArray<Card>,
): BotAction {
  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank!,
    trumpSuit: hand.trumpSuit,
  };
  const kittySize = state.config.kittySize;
  const n = state.config.numDecks;

  const nonTrumpCards: StandardCard[] = [];
  const trumpCards: Card[] = [];
  for (const c of myCards) {
    if (isTrump(c, ctx)) trumpCards.push(c);
    else if (c.kind === 'standard') nonTrumpCards.push(c);
  }

  const tractorKeys = new Set<string>();
  for (const t of findTractors(nonTrumpCards, ctx, n)) {
    for (const c of t.cards) tractorKeys.add(cardKey(c));
  }
  const pairKeys = new Set(
    findNKinds(nonTrumpCards, n).map((p) => cardKey(p.cards[0]!)),
  );

  const bySuit = new Map<Suit, StandardCard[]>();
  for (const c of nonTrumpCards) {
    const list = bySuit.get(c.suit) ?? [];
    list.push(c);
    bySuit.set(c.suit, list);
  }
  for (const list of bySuit.values()) {
    list.sort((a, b) => compareCards(a, b, ctx));
  }

  function score(c: StandardCard): number {
    let s = naturalRankIndex(c.rank);
    s += pointsForCard(c) * 8;
    if (tractorKeys.has(cardKey(c))) s += 80;
    else if (pairKeys.has(cardKey(c))) s += 30;
    if (c.rank === 'A') s += 200;
    return s;
  }

  const chosen: Card[] = [];
  const chosenKeys = new Set<string>();
  const includeCard = (c: Card): void => {
    const k = identityKey(c);
    if (chosenKeys.has(k)) return;
    chosen.push(c);
    chosenKeys.add(k);
  };

  // Pass 1: void short side suits — skip if any card is a tractor member.
  const suitsAsc = [...bySuit.entries()].sort(
    (a, b) => a[1].length - b[1].length,
  );
  for (const [, cards] of suitsAsc) {
    if (cards.length === 0) continue;
    if (chosen.length + cards.length > kittySize) continue;
    if (cards.some((c) => c.rank === 'A')) continue;
    if (cards.some((c) => tractorKeys.has(cardKey(c)))) continue;
    const points = sumPoints(cards);
    if (points >= 20 && cards.length <= 4) continue;
    for (const c of cards) includeCard(c);
  }

  // Pass 2: fill with lowest-scored cards.
  if (chosen.length < kittySize) {
    const remaining = nonTrumpCards.filter(
      (c) => !chosenKeys.has(identityKey(c)),
    );
    remaining.sort((a, b) => score(a) - score(b));
    for (const c of remaining) {
      if (chosen.length >= kittySize) break;
      includeCard(c);
    }
  }

  // Pass 3 (rare): trumps.
  if (chosen.length < kittySize) {
    const trumpSorted = [...trumpCards].sort((a, b) => compareCards(a, b, ctx));
    for (const c of trumpSorted) {
      if (chosen.length >= kittySize) break;
      includeCard(c);
    }
  }

  return { kind: 'replace_kitty', cards: chosen.slice(0, kittySize) };
}

// ---- smart-v4: search-based play with card tracking --------------------

type PlayedTracking = {
  readonly isGuaranteedSuitWinner: (c: Card) => boolean;
};

function buildPlayedTracking(
  state: GameState,
  ctx: TrumpContext,
  myHand: ReadonlyArray<Card>,
): PlayedTracking {
  const playedCounts = new Map<string, number>();
  const hand = state.currentHand;
  if (hand !== null) {
    for (const t of hand.tricks) {
      for (const p of t.plays) {
        for (const c of p.cards) {
          const k = cardKey(c);
          playedCounts.set(k, (playedCounts.get(k) ?? 0) + 1);
        }
      }
    }
    if (hand.currentTrick !== null) {
      for (const p of hand.currentTrick.plays) {
        for (const c of p.cards) {
          const k = cardKey(c);
          playedCounts.set(k, (playedCounts.get(k) ?? 0) + 1);
        }
      }
    }
  }

  function myHoldingsOf(suit: Suit, rank: NaturalRank): number {
    let count = 0;
    for (const c of myHand) {
      if (c.kind === 'standard' && c.suit === suit && c.rank === rank) {
        count++;
      }
    }
    return count;
  }

  // Non-trump card `c` is a guaranteed suit-winner iff every higher
  // non-trump rank in its suit has been fully accounted for — either
  // played already or held by us.
  function isGuaranteedSuitWinner(c: Card): boolean {
    if (c.kind !== 'standard' || isTrump(c, ctx)) return false;
    const cardRankIdx = naturalRankIndex(c.rank);
    for (let i = NATURAL_RANKS.length - 1; i >= 0; i--) {
      const r = NATURAL_RANKS[i]!;
      if (naturalRankIndex(r) <= cardRankIdx) break;
      if (r === ctx.trumpRank) continue;
      const k = `${c.suit}:${r}`;
      const played = playedCounts.get(k) ?? 0;
      const mine = myHoldingsOf(c.suit, r);
      if (played + mine < 2) return false;
    }
    return true;
  }

  return { isGuaranteedSuitWinner };
}

function smartV4Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (candidates.length === 0) return v1Action;

  const tracking = buildPlayedTracking(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidateV4(state, seat, cand, myTeam, ctx, tracking);
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

const SMART_V4_SEARCH_DEPTH = 3;

function scoreCandidateV4(
  state: GameState,
  seat: Seat,
  candidate: ReadonlyArray<Card>,
  myTeam: TeamId,
  ctx: TrumpContext,
  tracking: PlayedTracking,
): number {
  const r0 = applyEvent(state, {
    kind: 'play_cards',
    seat,
    cards: candidate,
  });
  if (!r0.ok) return -1e9;

  const pointsScore = simulateTricks(
    r0.state,
    myTeam,
    SMART_V4_SEARCH_DEPTH,
  );

  let penalty = 0;
  for (const c of candidate) {
    penalty += cardCostV8(c, ctx, tracking);
  }
  return pointsScore - penalty;
}

// v8's stronger save-the-resources cost function. Higher costs for the
// best cards push the search to save them for late-hand / last-trick
// opportunities where they're worth more.
function cardCostV8(
  c: Card,
  ctx: TrumpContext,
  tracking: PlayedTracking,
): number {
  if (isTrump(c, ctx)) {
    if (c.kind === 'joker') return c.rank === 'big' ? 5 : 4; // ↑ from 4/3
    if (c.rank === ctx.trumpRank && c.suit === ctx.trumpSuit) return 2.5; // ↑ from 2
    if (c.rank === ctx.trumpRank) return 2; // ↑ from 1.5
    return 1; // ↑ from 0.8
  }
  if (c.kind !== 'standard') return 0;
  if (c.rank === 'A') return 2; // ↑ from 1.5
  if (tracking.isGuaranteedSuitWinner(c)) return 0;
  if (c.rank === 'K') return 0.5; // ↑ from 0.3
  return 0;
}

// v9's cost function: same as v8 but bumps the Ace penalty 2.0 → 2.5.
// Tests whether further along the save-the-aces axis still helps once
// v8's other penalty increases are in place.
function cardCostV9(
  c: Card,
  ctx: TrumpContext,
  tracking: PlayedTracking,
): number {
  if (isTrump(c, ctx)) {
    if (c.kind === 'joker') return c.rank === 'big' ? 5 : 4;
    if (c.rank === ctx.trumpRank && c.suit === ctx.trumpSuit) return 2.5;
    if (c.rank === ctx.trumpRank) return 2;
    return 1;
  }
  if (c.kind !== 'standard') return 0;
  if (c.rank === 'A') return 2.5; // ↑ from v8's 2.0
  if (tracking.isGuaranteedSuitWinner(c)) return 0;
  if (c.rank === 'K') return 0.5;
  return 0;
}

// =========================================================================
// Strategy: smart-v9
// =========================================================================
//
// v9 inherits v8's whole architecture (5-ply search, smart-v3 opponent
// model, stronger save-the-resources penalties) and bumps the Ace
// penalty 2.0 → 2.5. A single-variable test of the save-the-aces axis
// that drove v8's improvement over v7.

function pickSmartV9(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV9Search(state, seat, myCards, trick, ctx, n);
}

function smartV9Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (candidates.length === 0) return v1Action;

  const tracking = buildPlayedTracking(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidateV9(state, seat, cand, myTeam, ctx, tracking);
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

function scoreCandidateV9(
  state: GameState,
  seat: Seat,
  candidate: ReadonlyArray<Card>,
  myTeam: TeamId,
  ctx: TrumpContext,
  tracking: PlayedTracking,
): number {
  const r0 = applyEvent(state, {
    kind: 'play_cards',
    seat,
    cards: candidate,
  });
  if (!r0.ok) return -1e9;

  const pointsScore = simulateTricks(
    r0.state,
    myTeam,
    SMART_V8_SEARCH_DEPTH,
    SMART_V8_OPPONENT_MODEL,
  );

  let penalty = 0;
  for (const c of candidate) {
    penalty += cardCostV9(c, ctx, tracking);
  }
  return pointsScore - penalty;
}

// =========================================================================
// Strategy: smart-v10
// =========================================================================
//
// v10 continues the save-the-aces axis: Ace penalty 2.5 → 3.0. Tests
// whether further preservation of aces helps after v9's gain.

function cardCostV10(
  c: Card,
  ctx: TrumpContext,
  tracking: PlayedTracking,
): number {
  if (isTrump(c, ctx)) {
    if (c.kind === 'joker') return c.rank === 'big' ? 5 : 4;
    if (c.rank === ctx.trumpRank && c.suit === ctx.trumpSuit) return 2.5;
    if (c.rank === ctx.trumpRank) return 2;
    return 1;
  }
  if (c.kind !== 'standard') return 0;
  if (c.rank === 'A') return 3; // ↑ from v9's 2.5
  if (tracking.isGuaranteedSuitWinner(c)) return 0;
  if (c.rank === 'K') return 0.5;
  return 0;
}

function pickSmartV10(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV10Search(state, seat, myCards, trick, ctx, n);
}

function smartV10Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (candidates.length === 0) return v1Action;

  const tracking = buildPlayedTracking(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidateV10(state, seat, cand, myTeam, ctx, tracking);
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

function scoreCandidateV10(
  state: GameState,
  seat: Seat,
  candidate: ReadonlyArray<Card>,
  myTeam: TeamId,
  ctx: TrumpContext,
  tracking: PlayedTracking,
): number {
  const r0 = applyEvent(state, {
    kind: 'play_cards',
    seat,
    cards: candidate,
  });
  if (!r0.ok) return -1e9;

  const pointsScore = simulateTricks(
    r0.state,
    myTeam,
    SMART_V8_SEARCH_DEPTH,
    SMART_V8_OPPONENT_MODEL,
  );

  let penalty = 0;
  for (const c of candidate) {
    penalty += cardCostV10(c, ctx, tracking);
  }
  return pointsScore - penalty;
}

// =========================================================================
// Strategy: smart-v11
// =========================================================================
//
// v11 keeps v9's whole architecture (5-ply search, v3 opponent model,
// Ace penalty 2.5) but differentiates the natural-trump-rank bucket of
// the cost function. v9 charged a flat 1.0 for every natural trump in
// the trump suit (a 3-of-trump and the trump A had identical cost),
// which doesn't reflect that trump A is the top of tier 1 — it beats
// every other natural trump.
//
// Trump card hierarchy (low → high), with new v11 cost:
//   3,4,6,7,8,9,10,J,Q  in trump suit          0.3
//   K in trump suit                            0.8
//   A in trump suit                            1.5
//   rank-R in non-trump suits (off-suit-R)     2.0  (unchanged)
//   rank-R in trump suit                       2.5  (unchanged)
//   small joker                                4.0  (unchanged)
//   big joker                                  5.0  (unchanged)
//
// Non-trump and tracking promotion logic is unchanged from v9.

function cardCostV11(
  c: Card,
  ctx: TrumpContext,
  tracking: PlayedTracking,
): number {
  if (isTrump(c, ctx)) {
    if (c.kind === 'joker') return c.rank === 'big' ? 5 : 4;
    if (c.rank === ctx.trumpRank && c.suit === ctx.trumpSuit) return 2.5;
    if (c.rank === ctx.trumpRank) return 2;
    // Natural trump-suit rank (tier 1). Scale by rank height.
    if (c.kind === 'standard') {
      if (c.rank === 'A') return 1.5;
      if (c.rank === 'K') return 0.8;
      return 0.3;
    }
    return 1; // unreachable
  }
  if (c.kind !== 'standard') return 0;
  if (c.rank === 'A') return 2.5;
  if (tracking.isGuaranteedSuitWinner(c)) return 0;
  if (c.rank === 'K') return 0.5;
  return 0;
}

function pickSmartV11(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV11Search(state, seat, myCards, trick, ctx, n);
}

function smartV11Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (candidates.length === 0) return v1Action;

  const tracking = buildPlayedTracking(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidateV11(state, seat, cand, myTeam, ctx, tracking);
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

function scoreCandidateV11(
  state: GameState,
  seat: Seat,
  candidate: ReadonlyArray<Card>,
  myTeam: TeamId,
  ctx: TrumpContext,
  tracking: PlayedTracking,
): number {
  const r0 = applyEvent(state, {
    kind: 'play_cards',
    seat,
    cards: candidate,
  });
  if (!r0.ok) return -1e9;

  const pointsScore = simulateTricks(
    r0.state,
    myTeam,
    SMART_V8_SEARCH_DEPTH,
    SMART_V8_OPPONENT_MODEL,
  );

  let penalty = 0;
  for (const c of candidate) {
    penalty += cardCostV11(c, ctx, tracking);
  }
  return pointsScore - penalty;
}

// =========================================================================
// Strategy: smart-v12
// =========================================================================
//
// v12 keeps v9's whole architecture and adds **deterministic** signals
// from past play:
//
//   1. **Opponent voids** — when a follower plays any non-led-suit card
//      to a trick led in suit X, they're permanently void in X. Future
//      tricks led in X will be trumped (or dumped) by that opponent.
//
//   2. **Opponent no-pair-in-suit** — when a pair is led in suit X and a
//      follower doesn't match with a pair (because the engine forces a
//      pair match if you have one), they confirmedly have NO pair in X.
//
// These are exact signals — the engine's follow rules guarantee them.
// The simulation already uses real opponent hands, but smart-v3 (the
// opponent model in our simulation) may not always trump optimally. So
// we layer an explicit score adjustment at lead time:
//
//   - Penalty for leading a non-trump combo into a suit where any
//     opponent is known void.
//   - Bonus for leading a non-trump pair in a suit where every opponent
//     is known to have no pair (the pair-trick is guaranteed unless
//     trumped — and the void penalty already gates the trump risk).

type PlayedTrackingV12 = PlayedTracking & {
  readonly isOpponentKnownVoid: (seat: Seat, suit: EffectiveSuit) => boolean;
  readonly isOpponentKnownNoPair: (seat: Seat, suit: EffectiveSuit) => boolean;
};

function buildPlayedTrackingV12(
  state: GameState,
  ctx: TrumpContext,
  myHand: ReadonlyArray<Card>,
): PlayedTrackingV12 {
  const base = buildPlayedTracking(state, ctx, myHand);
  const voidKeys = new Set<string>();
  const noPairKeys = new Set<string>();

  const scan = (
    trick: { plays: ReadonlyArray<{ seat: Seat; cards: ReadonlyArray<Card> }> },
  ): void => {
    if (trick.plays.length === 0) return;
    const lead = trick.plays[0]!;
    const leadCards = lead.cards;
    const ledSuit = effectiveSuit(leadCards[0]!, ctx);
    const leadCls = classifyCombo(leadCards, ctx, state.config.numDecks);
    const leadIsPair =
      leadCls.ok && leadCls.combo.kind === 'nkind' && leadCls.combo.n === 2;

    for (let i = 1; i < trick.plays.length; i++) {
      const p = trick.plays[i]!;
      const inLedCount = p.cards.filter(
        (c) => effectiveSuit(c, ctx) === ledSuit,
      ).length;
      if (inLedCount < p.cards.length) {
        // Followed with some off-suit cards → exhausted led suit.
        voidKeys.add(`${p.seat}:${ledSuit}`);
      }
      if (leadIsPair && inLedCount === 2) {
        // Played 2 led-suit cards to a pair lead — but if those 2 weren't
        // a pair themselves, the player had no pair in led suit (engine
        // forces a pair match if held).
        const cls = classifyCombo(p.cards, ctx, state.config.numDecks);
        const playedPair =
          cls.ok &&
          cls.combo.kind === 'nkind' &&
          cls.combo.n === 2 &&
          cls.combo.effectiveSuit === ledSuit;
        if (!playedPair) {
          noPairKeys.add(`${p.seat}:${ledSuit}`);
        }
      }
    }
  };

  const hand = state.currentHand;
  if (hand !== null) {
    for (const t of hand.tricks) scan(t);
    if (hand.currentTrick !== null) scan(hand.currentTrick);
  }

  return {
    isGuaranteedSuitWinner: base.isGuaranteedSuitWinner,
    isOpponentKnownVoid: (seat, suit) => voidKeys.has(`${seat}:${suit}`),
    isOpponentKnownNoPair: (seat, suit) => noPairKeys.has(`${seat}:${suit}`),
  };
}

// Score adjustment applied only when leading. Returns a delta to add to
// the candidate score.
const SMART_V12_VOID_PENALTY_PER_OPP = 2.0;
const SMART_V12_NO_PAIR_BONUS = 5.0;

function leadAdjustmentV12(
  state: GameState,
  seat: Seat,
  candidate: ReadonlyArray<Card>,
  ctx: TrumpContext,
  n: number,
  tracking: PlayedTrackingV12,
): number {
  const candSuit = effectiveSuit(candidate[0]!, ctx);
  // No adjustment for trump leads — void/pair logic targets non-trump.
  if (candSuit === 'trump') return 0;

  const myTeam = teamOf(state, seat);
  const opponentSeats: Seat[] = [];
  for (let s = 0; s < state.config.numPlayers; s++) {
    if (teamOf(state, s) !== myTeam) opponentSeats.push(s);
  }

  let voidOpponents = 0;
  let noPairOpponents = 0;
  for (const opp of opponentSeats) {
    if (tracking.isOpponentKnownVoid(opp, candSuit)) voidOpponents++;
    if (tracking.isOpponentKnownNoPair(opp, candSuit)) noPairOpponents++;
  }

  let adj = -SMART_V12_VOID_PENALTY_PER_OPP * voidOpponents;

  // Pair-lead bonus if all opponents are confirmed pair-less.
  const cls = classifyCombo(candidate, ctx, n);
  if (cls.ok && cls.combo.kind === 'nkind' && cls.combo.n === 2) {
    if (noPairOpponents === opponentSeats.length) {
      adj += SMART_V12_NO_PAIR_BONUS;
    }
  }
  return adj;
}

function pickSmartV12(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV12Search(state, seat, myCards, trick, ctx, n);
}

function smartV12Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (candidates.length === 0) return v1Action;

  const tracking = buildPlayedTrackingV12(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  const isLeading = trick === null;
  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    let score = scoreCandidateV12Base(
      state,
      seat,
      cand,
      myTeam,
      ctx,
      tracking,
    );
    if (isLeading) {
      score += leadAdjustmentV12(state, seat, cand, ctx, n, tracking);
    }
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

// Same base scoring as v9 — simulation + cardCostV9 (Ace 2.5 etc.).
function scoreCandidateV12Base(
  state: GameState,
  seat: Seat,
  candidate: ReadonlyArray<Card>,
  myTeam: TeamId,
  ctx: TrumpContext,
  tracking: PlayedTracking,
): number {
  const r0 = applyEvent(state, {
    kind: 'play_cards',
    seat,
    cards: candidate,
  });
  if (!r0.ok) return -1e9;

  const pointsScore = simulateTricks(
    r0.state,
    myTeam,
    SMART_V8_SEARCH_DEPTH,
    SMART_V8_OPPONENT_MODEL,
  );

  let penalty = 0;
  for (const c of candidate) {
    penalty += cardCostV9(c, ctx, tracking);
  }
  return pointsScore - penalty;
}

// =========================================================================
// Strategy: smart-v13
// =========================================================================
//
// v13 fixes a long-standing correctness issue in v3-v12: their search
// reads opponent hands directly via `state.currentHand.hands[opp]`,
// which is information no real player has. v13 uses the same v9
// architecture but **masks** opponent hands before each candidate
// evaluation: the unknown cards (deck − my hand − played cards − known
// kitty) are randomly distributed across opponent seats to produce a
// "determinized" state that's consistent with what the bot can actually
// observe. The simulation then runs on this determinized state.
//
// Single determinization per scoring call (seeded by trick count for
// stability across candidate comparisons within one decision).

function pickSmartV13(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV13Search(state, seat, myCards, trick, ctx, n);
}

function smartV13Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  // Candidate enumeration only uses my own cards + the trick state,
  // never opponents' hands. We can use the real state here for legal
  // moves (since legality is observable).
  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (candidates.length === 0) return v1Action;

  // Build the determinized state ONCE for this decision. All candidates
  // are scored against the same sampled opp hands, so comparisons are
  // apples-to-apples even if the sample is noisy.
  const hand = state.currentHand!;
  const determinizationSeed = deterministicSeed(state, seat);
  const determinized = maskOpponentHands(state, seat, determinizationSeed);

  const tracking = buildPlayedTracking(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidateV13(determinized, seat, cand, myTeam, ctx, tracking);
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

function scoreCandidateV13(
  determinizedState: GameState,
  seat: Seat,
  candidate: ReadonlyArray<Card>,
  myTeam: TeamId,
  ctx: TrumpContext,
  tracking: PlayedTracking,
): number {
  const r0 = applyEvent(determinizedState, {
    kind: 'play_cards',
    seat,
    cards: candidate,
  });
  if (!r0.ok) return -1e9;

  const pointsScore = simulateTricks(
    r0.state,
    myTeam,
    SMART_V8_SEARCH_DEPTH,
    SMART_V8_OPPONENT_MODEL,
  );

  let penalty = 0;
  for (const c of candidate) {
    penalty += cardCostV9(c, ctx, tracking);
  }
  return pointsScore - penalty;
}

// Produce a deterministic seed from the bot's observable state so that
// candidate scoring within a single decision uses a single, stable
// determinization. The seed varies across tricks so we don't bias toward
// a fixed sample.
function deterministicSeed(state: GameState, seat: Seat): number {
  const hand = state.currentHand;
  if (hand === null) return 1;
  const tricksDone = hand.tricks.length;
  const playsInCurrent = hand.currentTrick?.plays.length ?? 0;
  return (
    1 + seat * 257 + tricksDone * 1009 + playsInCurrent * 17 + hand.handNumber * 7919
  ) >>> 0;
}

// Returns a state with opponents' hands and (if I'm not landlord) the
// kitty replaced by random assignments drawn from cards that aren't
// known to me. My own hand and the played-trick history are preserved.
function maskOpponentHands(
  state: GameState,
  mySeat: Seat,
  seed: number,
): GameState {
  const hand = state.currentHand;
  if (hand === null) return state;

  const myCards = hand.hands[mySeat] ?? [];
  const playedCards: Card[] = [];
  for (const t of hand.tricks) {
    for (const p of t.plays) {
      for (const c of p.cards) playedCards.push(c);
    }
  }
  if (hand.currentTrick !== null) {
    for (const p of hand.currentTrick.plays) {
      for (const c of p.cards) playedCards.push(c);
    }
  }
  const iAmLandlord = hand.landlord === mySeat;
  const knownKitty = iAmLandlord ? hand.kitty : [];

  const knownSet = new Set<string>();
  const addKnown = (c: Card): void => {
    knownSet.add(identityKey(c));
  };
  for (const c of myCards) addKnown(c);
  for (const c of playedCards) addKnown(c);
  for (const c of knownKitty) addKnown(c);

  const fullDeck = buildDeck(state.config.numDecks);
  const unknown = fullDeck.filter((c) => !knownSet.has(identityKey(c)));

  const rng = mulberry32(seed);
  const shuffled = shuffle(unknown, rng);

  const newHands: Record<Seat, ReadonlyArray<Card>> = {};
  let idx = 0;
  for (let s = 0; s < state.config.numPlayers; s++) {
    if (s === mySeat) {
      newHands[s] = myCards;
      continue;
    }
    const size = (hand.hands[s] ?? []).length;
    newHands[s] = shuffled.slice(idx, idx + size);
    idx += size;
  }

  const newKitty: ReadonlyArray<Card> = iAmLandlord
    ? hand.kitty
    : shuffled.slice(idx, idx + hand.kitty.length);

  return {
    ...state,
    currentHand: {
      ...hand,
      hands: newHands,
      kitty: newKitty,
    },
  };
}

// Variant of maskOpponentHands that respects publicly-known voids:
// if opponent S has previously played off-suit on a led suit X, they've
// proven they hold no cards of effective suit X, so the sampler never
// assigns them a card with effectiveSuit === X. Same compute budget as
// maskOpponentHands; samples are restricted to the consistent slice of
// the world that any observer at the table could rule in.
function maskOpponentHandsConstrained(
  state: GameState,
  mySeat: Seat,
  seed: number,
): GameState {
  const hand = state.currentHand;
  if (hand === null) return state;
  if (hand.trumpRank === null) return maskOpponentHands(state, mySeat, seed);
  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };

  const voidSuits = new Map<Seat, Set<EffectiveSuit>>();
  const recordVoid = (s: Seat, suit: EffectiveSuit): void => {
    let set = voidSuits.get(s);
    if (set === undefined) {
      set = new Set();
      voidSuits.set(s, set);
    }
    set.add(suit);
  };
  const scan = (
    trick: { plays: ReadonlyArray<{ seat: Seat; cards: ReadonlyArray<Card> }> },
  ): void => {
    if (trick.plays.length === 0) return;
    const lead = trick.plays[0]!;
    const ledSuit = effectiveSuit(lead.cards[0]!, ctx);
    for (let i = 1; i < trick.plays.length; i++) {
      const p = trick.plays[i]!;
      const inLed = p.cards.filter(
        (c) => effectiveSuit(c, ctx) === ledSuit,
      ).length;
      if (inLed < p.cards.length) recordVoid(p.seat, ledSuit);
    }
  };
  for (const t of hand.tricks) scan(t);
  if (hand.currentTrick !== null) scan(hand.currentTrick);

  const myCards = hand.hands[mySeat] ?? [];
  const playedCards: Card[] = [];
  for (const t of hand.tricks) {
    for (const p of t.plays) {
      for (const c of p.cards) playedCards.push(c);
    }
  }
  if (hand.currentTrick !== null) {
    for (const p of hand.currentTrick.plays) {
      for (const c of p.cards) playedCards.push(c);
    }
  }
  const iAmLandlord = hand.landlord === mySeat;
  const knownKitty = iAmLandlord ? hand.kitty : [];

  const knownSet = new Set<string>();
  for (const c of myCards) knownSet.add(identityKey(c));
  for (const c of playedCards) knownSet.add(identityKey(c));
  for (const c of knownKitty) knownSet.add(identityKey(c));

  const fullDeck = buildDeck(state.config.numDecks);
  const unknown = fullDeck.filter((c) => !knownSet.has(identityKey(c)));

  const rng = mulberry32(seed);
  const shuffled = shuffle(unknown, rng);

  type Target =
    | { readonly kind: 'seat'; readonly seat: Seat; capacity: number }
    | { readonly kind: 'kitty'; capacity: number };
  const targets: Target[] = [];
  for (let s = 0; s < state.config.numPlayers; s++) {
    if (s === mySeat) continue;
    const size = (hand.hands[s] ?? []).length;
    targets.push({ kind: 'seat', seat: s as Seat, capacity: size });
  }
  if (!iAmLandlord) {
    targets.push({ kind: 'kitty', capacity: hand.kitty.length });
  }

  const accepts = (t: Target, c: Card): boolean => {
    if (t.kind === 'kitty') return true;
    const set = voidSuits.get(t.seat);
    if (set === undefined) return true;
    return !set.has(effectiveSuit(c, ctx));
  };

  const placed: Card[][] = targets.map(() => []);
  const unplaced: Card[] = [];
  // Greedy: each card goes to the accepting target with the most
  // remaining capacity. Cards that fit nowhere get retried after.
  for (const c of shuffled) {
    let bestIdx = -1;
    let bestCap = -1;
    for (let i = 0; i < targets.length; i++) {
      const t = targets[i]!;
      if (t.capacity <= 0) continue;
      if (!accepts(t, c)) continue;
      if (t.capacity > bestCap) {
        bestCap = t.capacity;
        bestIdx = i;
      }
    }
    if (bestIdx === -1) {
      unplaced.push(c);
      continue;
    }
    placed[bestIdx]!.push(c);
    targets[bestIdx]!.capacity--;
  }
  // Fall back to any open slot for cards that couldn't be placed under
  // constraints (extremely rare; only if voids over-constrain the sample).
  for (const c of unplaced) {
    for (let i = 0; i < targets.length; i++) {
      if (targets[i]!.capacity > 0) {
        placed[i]!.push(c);
        targets[i]!.capacity--;
        break;
      }
    }
  }

  const newHands: Record<Seat, ReadonlyArray<Card>> = {};
  newHands[mySeat] = myCards;
  let newKitty: ReadonlyArray<Card> = hand.kitty;
  for (let i = 0; i < targets.length; i++) {
    const t = targets[i]!;
    if (t.kind === 'seat') {
      newHands[t.seat] = placed[i]!;
    } else {
      newKitty = placed[i]!;
    }
  }

  return {
    ...state,
    currentHand: {
      ...hand,
      hands: newHands,
      kitty: newKitty,
    },
  };
}

// =========================================================================
// Strategy: smart-v14
// =========================================================================
//
// v14 combines v13's hidden-information determinization with v12's
// **deterministic public-info signals**. Both ingredients are needed:
//   - Determinization (v13) keeps the bot honest — no opponent-hand
//     reads inside the simulation.
//   - Public-info signals (v12) provide the bot with reliable knowledge
//     that the simulation can't reconstruct, e.g.:
//       * If an opponent played off-suit on a led suit, they're
//         permanently void in that suit (would trump non-trump leads).
//       * If a pair was led and an opponent didn't match with a pair,
//         the engine forces a pair match — so they have no pair in
//         that suit. Future pair leads in that suit are safer.
//
// v13 alone lost 0-12 to v9 (the cheating full-info bot). v14's hope:
// the deterministic public signals partially compensate for the
// information loss without re-introducing the cheating.

function pickSmartV14(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV14Search(state, seat, myCards, trick, ctx, n);
}

function smartV14Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (candidates.length === 0) return v1Action;

  // Determinize opponent hands (hidden-info correctness from v13).
  const determinizationSeed = deterministicSeed(state, seat);
  const determinized = maskOpponentHands(state, seat, determinizationSeed);

  // Public-info trackings (computed from REAL state — these are facts
  // any observer at the table would know).
  const tracking = buildPlayedTrackingV12(state, ctx, myCards);

  const myTeam = teamOf(state, seat);
  const isLeading = trick === null;
  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    let score = scoreCandidateV14(
      determinized,
      seat,
      cand,
      myTeam,
      ctx,
      tracking,
    );
    if (isLeading) {
      score += leadAdjustmentV12(state, seat, cand, ctx, n, tracking);
    }
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

function scoreCandidateV14(
  determinizedState: GameState,
  seat: Seat,
  candidate: ReadonlyArray<Card>,
  myTeam: TeamId,
  ctx: TrumpContext,
  tracking: PlayedTracking,
): number {
  const r0 = applyEvent(determinizedState, {
    kind: 'play_cards',
    seat,
    cards: candidate,
  });
  if (!r0.ok) return -1e9;

  const pointsScore = simulateTricks(
    r0.state,
    myTeam,
    SMART_V8_SEARCH_DEPTH,
    SMART_V8_OPPONENT_MODEL,
  );

  let penalty = 0;
  for (const c of candidate) {
    penalty += cardCostV9(c, ctx, tracking);
  }
  return pointsScore - penalty;
}

// =========================================================================
// Strategy: smart-v15
// =========================================================================
//
// v15 is v13's hidden-info bot but averages over N=3 determinizations
// per candidate. Each sample uses a different random opponent-hand
// assignment consistent with public info. Averaging reduces the
// variance from a single noisy determinization — the hope is that
// candidate ranking becomes more reliable.
//
// Cost: ~3× v13 per decision.

const SMART_V15_NUM_SAMPLES = 3;

function pickSmartV15(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV15Search(state, seat, myCards, trick, ctx, n);
}

function smartV15Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (candidates.length === 0) return v1Action;

  // Pre-sample N determinizations. All candidates score against the
  // same N samples — apples-to-apples comparisons.
  const baseSeed = deterministicSeed(state, seat);
  const determinizations: GameState[] = [];
  for (let i = 0; i < SMART_V15_NUM_SAMPLES; i++) {
    determinizations.push(maskOpponentHands(state, seat, baseSeed + i * 1009));
  }

  const tracking = buildPlayedTracking(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidateV15(
      determinizations,
      seat,
      cand,
      myTeam,
      ctx,
      tracking,
    );
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

function scoreCandidateV15(
  determinizations: ReadonlyArray<GameState>,
  seat: Seat,
  candidate: ReadonlyArray<Card>,
  myTeam: TeamId,
  ctx: TrumpContext,
  tracking: PlayedTracking,
): number {
  let totalPointsScore = 0;
  let validSamples = 0;
  for (const det of determinizations) {
    const r0 = applyEvent(det, {
      kind: 'play_cards',
      seat,
      cards: candidate,
    });
    if (!r0.ok) continue;
    totalPointsScore += simulateTricks(
      r0.state,
      myTeam,
      SMART_V8_SEARCH_DEPTH,
      SMART_V8_OPPONENT_MODEL,
    );
    validSamples++;
  }
  if (validSamples === 0) return -1e9;
  const avgPointsScore = totalPointsScore / validSamples;

  let penalty = 0;
  for (const c of candidate) {
    penalty += cardCostV9(c, ctx, tracking);
  }
  return avgPointsScore - penalty;
}

// =========================================================================
// Strategy: smart-v16
// =========================================================================
//
// Same as v15 but uses N=5 determinizations per scoring call instead of
// N=3. More samples → lower variance in candidate score estimates, at
// the cost of ~5/3 = 1.67× more compute.

const SMART_V16_NUM_SAMPLES = 5;

function pickSmartV16(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV16Search(state, seat, myCards, trick, ctx, n);
}

function smartV16Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (candidates.length === 0) return v1Action;

  const baseSeed = deterministicSeed(state, seat);
  const determinizations: GameState[] = [];
  for (let i = 0; i < SMART_V16_NUM_SAMPLES; i++) {
    determinizations.push(maskOpponentHands(state, seat, baseSeed + i * 1009));
  }

  const tracking = buildPlayedTracking(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidateV15(
      determinizations,
      seat,
      cand,
      myTeam,
      ctx,
      tracking,
    );
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

// =========================================================================
// Strategy: smart-v17
// =========================================================================
//
// Same as v15/v16 but with N=10 determinizations per scoring call.
// Tests whether further variance reduction continues to help past v16.

const SMART_V17_NUM_SAMPLES = 10;

function pickSmartV17(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV17Search(state, seat, myCards, trick, ctx, n);
}

function smartV17Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (candidates.length === 0) return v1Action;

  const baseSeed = deterministicSeed(state, seat);
  const determinizations: GameState[] = [];
  for (let i = 0; i < SMART_V17_NUM_SAMPLES; i++) {
    determinizations.push(maskOpponentHands(state, seat, baseSeed + i * 1009));
  }

  const tracking = buildPlayedTracking(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidateV15(
      determinizations,
      seat,
      cand,
      myTeam,
      ctx,
      tracking,
    );
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

// =========================================================================
// Strategy: smart-v18
// =========================================================================
//
// Three fixes/additions on top of v16's N=5 determinized search:
//
// 1. **Correct winner detection in simulation**: previous versions used
//    `classifyCombo` + `comboBeats` to resolve the simulated trick
//    winner. That logic gives the leader an auto-win on throws because
//    `classifyCombo` returns ok=false for multi-component plays. The
//    engine now resolves via `decomposePlay` + `decomposedBeats`, which
//    correctly lets trumping plays beat throws via same-shape matching.
//    v18 fixes the simulation to match.
//
// 2. **Trump-trump candidate for follow positions**: when bot is void
//    in led suit and has trumps, generate an explicit "lowest N trumps"
//    candidate. `legalEvents`' 'low' fill prefers non-trump cards, so
//    this candidate is otherwise never offered to the search.
//
// 3. **Hand-state-dependent lead bonus**: each simulated trick my team
//    wins adds `α × handLeadValue(my_hand)` to the score. A strong
//    hand (many aces, big trumps, guaranteed winners) values the lead
//    more; a weak hand values it less.

const SMART_V18_NUM_SAMPLES = 5;
const SMART_V18_LEAD_BONUS_WEIGHT = 0.15; // small per-card "lead value" multiplier

function pickSmartV18(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV18Search(state, seat, myCards, trick, ctx, n);
}

function smartV18Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  // NEW: when following and void in led suit, add a "play lowest N
  // trumps + fillers" candidate. This is critical for trumping throws.
  if (trick !== null) {
    const trumpFillCandidate = buildTrumpFillCandidate(
      myCards,
      trick,
      ctx,
    );
    if (trumpFillCandidate !== null) consider(trumpFillCandidate);
  }

  if (candidates.length === 0) return v1Action;

  const baseSeed = deterministicSeed(state, seat);
  const determinizations: GameState[] = [];
  for (let i = 0; i < SMART_V18_NUM_SAMPLES; i++) {
    determinizations.push(maskOpponentHands(state, seat, baseSeed + i * 1009));
  }

  const tracking = buildPlayedTracking(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  const handLeadVal = handLeadValue(myCards, ctx, tracking);
  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidateV18(
      determinizations,
      seat,
      cand,
      myTeam,
      ctx,
      tracking,
      handLeadVal,
    );
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

// Build a candidate where the bot plays its lowest available trump
// cards (filling required count), using non-led-suit non-trump as the
// rest. Returns null if the bot can't or wouldn't choose this (e.g.,
// has led-suit cards to follow with).
function buildTrumpFillCandidate(
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick,
  ctx: TrumpContext,
): ReadonlyArray<Card> | null {
  const lead = trick.plays[0]!;
  const ledSuit = effectiveSuit(lead.cards[0]!, ctx);
  const leadCount = lead.cards.length;

  const myInLed = myCards.filter((c) => effectiveSuit(c, ctx) === ledSuit);
  // If bot has any led-suit cards, the follow rules force playing them.
  // Skip this candidate — the search will use 'low' / pair-match etc.
  if (myInLed.length > 0) return null;

  const trumpsAsc = myCards
    .filter((c) => isTrump(c, ctx))
    .sort((a, b) => compareCards(a, b, ctx));
  if (trumpsAsc.length === 0) return null;

  const chosen: Card[] = [];
  // Use up to `leadCount` trumps, lowest first.
  for (const t of trumpsAsc) {
    if (chosen.length >= leadCount) break;
    chosen.push(t);
  }
  // If not enough trumps, fill rest with lowest non-trump non-led cards.
  if (chosen.length < leadCount) {
    const fillers = myCards
      .filter((c) => !isTrump(c, ctx))
      .sort((a, b) => compareCards(a, b, ctx));
    for (const f of fillers) {
      if (chosen.length >= leadCount) break;
      chosen.push(f);
    }
  }
  if (chosen.length !== leadCount) return null;
  return chosen;
}

function scoreCandidateV18(
  determinizations: ReadonlyArray<GameState>,
  seat: Seat,
  candidate: ReadonlyArray<Card>,
  myTeam: TeamId,
  ctx: TrumpContext,
  tracking: PlayedTracking,
  handLeadVal: number,
): number {
  let totalPointsScore = 0;
  let totalWins = 0;
  let validSamples = 0;
  for (const det of determinizations) {
    const r0 = applyEvent(det, {
      kind: 'play_cards',
      seat,
      cards: candidate,
    });
    if (!r0.ok) continue;
    const { score, wins } = simulateTricksAndWinsV18(
      r0.state,
      myTeam,
      SMART_V8_SEARCH_DEPTH,
      SMART_V8_OPPONENT_MODEL,
    );
    totalPointsScore += score;
    totalWins += wins;
    validSamples++;
  }
  if (validSamples === 0) return -1e9;
  const avgPointsScore = totalPointsScore / validSamples;
  const avgWins = totalWins / validSamples;

  let penalty = 0;
  for (const c of candidate) {
    penalty += cardCostV9(c, ctx, tracking);
  }
  const leadBonus = SMART_V18_LEAD_BONUS_WEIGHT * handLeadVal * avgWins;
  return avgPointsScore - penalty + leadBonus;
}

// Like simulateTricks but ALSO tracks "wins" (number of completed
// tricks won by myTeam during the simulation). Also uses the correct
// post-engine-update winner detection via decomposedBeats.
function simulateTricksAndWinsV18(
  initial: GameState,
  myTeam: TeamId,
  depth: number,
  opponentModel: BotType = 'smart',
): { score: number; wins: number } {
  let s = initial;
  let score = 0;
  let wins = 0;
  let weight = 1.0;

  for (let d = 0; d < depth; d++) {
    if (s.phase !== 'play' && s.phase !== 'trick_review') break;

    let guard = 0;
    while (s.phase === 'play' && guard++ < 5) {
      const next = nextToPlay(s);
      if (next === null) break;
      const action = pickBotActionUnguarded(s, next, opponentModel);
      if (action.kind !== 'play_cards') break;
      const r = applyEvent(s, {
        kind: 'play_cards',
        seat: next,
        cards: action.cards,
      });
      if (!r.ok) break;
      s = r.state;
    }

    if (s.phase === 'trick_review' && s.currentHand?.currentTrick) {
      const trick = s.currentHand.currentTrick;
      if (trick.plays.length === s.config.numPlayers) {
        const trickPoints = pointsInTrickPlays(trick.plays);
        const ctx: TrumpContext = {
          trumpRank: s.currentHand.trumpRank!,
          trumpSuit: s.currentHand.trumpSuit,
        };
        // Use decomposedBeats-aware winner.
        const winner = winnerWithThrows(
          trick,
          ctx,
          s.config.numDecks,
        );
        const myWin = teamOf(s, winner) === myTeam;
        score += weight * (myWin ? trickPoints : -trickPoints);
        if (myWin) wins += weight;
      }
      const r = applyEvent(s, { kind: 'advance_trick' });
      if (!r.ok) break;
      s = r.state;
    } else {
      break;
    }

    weight *= SMART_V3_DISCOUNT;
  }
  return { score, wins };
}

// Resolve trick winner using the same decomposedBeats rules as the
// engine's resolveTrick. This correctly handles trumps beating throws.
function winnerWithThrows(
  trick: ActiveTrick,
  ctx: TrumpContext,
  n: number,
): Seat {
  const lead = trick.plays[0]!;
  const leadDecomp = decomposePlay(lead.cards, ctx, n);
  if (leadDecomp === null) return lead.seat;
  let winner: Seat = lead.seat;
  let winningDecomp = leadDecomp;
  for (let i = 1; i < trick.plays.length; i++) {
    const p = trick.plays[i]!;
    const pDecomp = decomposePlay(p.cards, ctx, n);
    if (pDecomp === null) continue;
    if (decomposedBeats(pDecomp, winningDecomp, ctx, n)) {
      winner = p.seat;
      winningDecomp = pDecomp;
    }
  }
  return winner;
}

// Sum a hand's expected future winning potential for use in the lead
// bonus. Roughly: aces / jokers / trump-rank cards are worth the most;
// guaranteed-suit-winners (via card tracking) count as aces.
function handLeadValue(
  hand: ReadonlyArray<Card>,
  ctx: TrumpContext,
  tracking: PlayedTracking,
): number {
  let v = 0;
  for (const c of hand) {
    if (isTrump(c, ctx)) {
      if (c.kind === 'joker') v += c.rank === 'big' ? 2 : 1.5;
      else if (c.kind === 'standard') {
        if (c.rank === ctx.trumpRank && c.suit === ctx.trumpSuit) v += 1.5;
        else if (c.rank === ctx.trumpRank) v += 1.0;
        else if (c.rank === 'A') v += 0.6;
      }
    } else if (c.kind === 'standard') {
      if (c.rank === 'A') v += 1.5;
      else if (tracking.isGuaranteedSuitWinner(c)) v += 1.0;
    }
  }
  return v;
}

// =========================================================================
// Strategy: smart-v19
// =========================================================================
//
// Same as v18 but lead bonus uses (my hand value − opp hand value) per
// determinization, averaged over samples. Captures the "win when I'd
// lead better than opp" intuition: if my hand is weaker than opp's,
// winning the trick is actually less valuable (they'd lead worse).

const SMART_V19_LEAD_BONUS_WEIGHT = 0.15;

function pickSmartV19(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV19Search(state, seat, myCards, trick, ctx, n);
}

function smartV19Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  // Trump-fill candidate (from v18).
  if (trick !== null) {
    const trumpFill = buildTrumpFillCandidate(myCards, trick, ctx);
    if (trumpFill !== null) consider(trumpFill);
  }

  if (candidates.length === 0) return v1Action;

  const baseSeed = deterministicSeed(state, seat);
  const determinizations: GameState[] = [];
  for (let i = 0; i < SMART_V18_NUM_SAMPLES; i++) {
    determinizations.push(maskOpponentHands(state, seat, baseSeed + i * 1009));
  }

  // Average opp hand value across determinizations.
  const tracking = buildPlayedTracking(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  const myHandVal = handLeadValue(myCards, ctx, tracking);
  let oppHandValSum = 0;
  for (const det of determinizations) {
    // Sum opp hand values from det.
    if (det.currentHand !== null) {
      for (let s = 0; s < det.config.numPlayers; s++) {
        if (teamOf(det, s) === myTeam) continue;
        oppHandValSum += handLeadValue(
          det.currentHand.hands[s] ?? [],
          ctx,
          tracking,
        );
      }
    }
  }
  // Average opp hand value (sum of both opp seats per det, averaged
  // across dets, then divided by 2 for "per opponent seat").
  const avgOppHandVal = oppHandValSum / (determinizations.length * 2);
  const netLeadVal = myHandVal - avgOppHandVal;

  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidateV19(
      determinizations,
      seat,
      cand,
      myTeam,
      ctx,
      tracking,
      netLeadVal,
    );
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

function scoreCandidateV19(
  determinizations: ReadonlyArray<GameState>,
  seat: Seat,
  candidate: ReadonlyArray<Card>,
  myTeam: TeamId,
  ctx: TrumpContext,
  tracking: PlayedTracking,
  netLeadVal: number,
): number {
  let totalPointsScore = 0;
  let totalWins = 0;
  let validSamples = 0;
  for (const det of determinizations) {
    const r0 = applyEvent(det, {
      kind: 'play_cards',
      seat,
      cards: candidate,
    });
    if (!r0.ok) continue;
    const { score, wins } = simulateTricksAndWinsV18(
      r0.state,
      myTeam,
      SMART_V8_SEARCH_DEPTH,
      SMART_V8_OPPONENT_MODEL,
    );
    totalPointsScore += score;
    totalWins += wins;
    validSamples++;
  }
  if (validSamples === 0) return -1e9;
  const avgPointsScore = totalPointsScore / validSamples;
  const avgWins = totalWins / validSamples;

  let penalty = 0;
  for (const c of candidate) {
    penalty += cardCostV9(c, ctx, tracking);
  }
  const leadBonus = SMART_V19_LEAD_BONUS_WEIGHT * netLeadVal * avgWins;
  return avgPointsScore - penalty + leadBonus;
}

// =========================================================================
// Strategy: smart-v20
// =========================================================================
//
// v18 with a stronger determinization: opponent-hand samples respect
// publicly-known voids. If opponent S has ever followed off-suit on a
// led suit X, the sampler never assigns them a card with effectiveSuit
// === X. Compute budget is unchanged (N=5 samples, same depth, same
// opponent model). Every sample is now a feasible reality given the
// observable history, instead of a uniform random sample over all
// hand-shaped allocations (most of which contradict prior plays).
//
// Hypothesis: late in the hand — when many voids are known — the
// unconstrained sampler is wasting samples on impossible worlds, and
// trump/aces are being timed suboptimally in expectation.

function pickSmartV20(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV20Search(state, seat, myCards, trick, ctx, n);
}

function smartV20Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (trick !== null) {
    const trumpFill = buildTrumpFillCandidate(myCards, trick, ctx);
    if (trumpFill !== null) consider(trumpFill);
  }

  if (candidates.length === 0) return v1Action;

  // Constrained determinization is the sole difference from v18.
  const baseSeed = deterministicSeed(state, seat);
  const determinizations: GameState[] = [];
  for (let i = 0; i < SMART_V18_NUM_SAMPLES; i++) {
    determinizations.push(
      maskOpponentHandsConstrained(state, seat, baseSeed + i * 1009),
    );
  }

  const tracking = buildPlayedTracking(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  const handLeadVal = handLeadValue(myCards, ctx, tracking);
  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidateV18(
      determinizations,
      seat,
      cand,
      myTeam,
      ctx,
      tracking,
      handLeadVal,
    );
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

function cardCostV4(
  c: Card,
  ctx: TrumpContext,
  tracking: PlayedTracking,
): number {
  if (isTrump(c, ctx)) {
    if (c.kind === 'joker') return c.rank === 'big' ? 4 : 3;
    if (c.rank === ctx.trumpRank && c.suit === ctx.trumpSuit) return 2;
    if (c.rank === ctx.trumpRank) return 1.5;
    return 0.8;
  }
  if (c.kind !== 'standard') return 0;
  // Aces always keep their full save-cost — they're the best non-trump
  // anyway and we want to time their use carefully.
  if (c.rank === 'A') return 1.5;
  // A non-A card "promoted" to highest-remaining in its suit (e.g., K
  // after both As played) becomes a guaranteed in-suit winner. Reduce
  // its cost to ~0 so the search readily uses it to capture tricks.
  if (tracking.isGuaranteedSuitWinner(c)) return 0;
  if (c.rank === 'K') return 0.3;
  return 0;
}

// =========================================================================
// Strategy: smart-v5
// =========================================================================
//
// Identical decision structure to smart-v4 (3-ply search, card-tracking
// cost penalty), but the simulation of the *other* seats uses smart-v3
// instead of smart-v1. Each simulated play now does its own 2-ply
// lookahead, so the predicted plays are much closer to what a real
// search-based bot (like v4) would actually do.
//
// Cost is ~5-10× v4 per decision because every simulated opponent play
// triggers a nested 2-ply search. The improvement is concentrated in
// games against strong opponents — exactly the benchmark we're trying
// to win.

const SMART_V5_OPPONENT_MODEL: BotType = 'smart-v3';

function pickSmartV5(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV5Search(state, seat, myCards, trick, ctx, n);
}

function smartV5Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (candidates.length === 0) return v1Action;

  const tracking = buildPlayedTracking(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidateV5(state, seat, cand, myTeam, ctx, tracking);
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

function scoreCandidateV5(
  state: GameState,
  seat: Seat,
  candidate: ReadonlyArray<Card>,
  myTeam: TeamId,
  ctx: TrumpContext,
  tracking: PlayedTracking,
): number {
  const r0 = applyEvent(state, {
    kind: 'play_cards',
    seat,
    cards: candidate,
  });
  if (!r0.ok) return -1e9;

  const pointsScore = simulateTricks(
    r0.state,
    myTeam,
    SMART_V4_SEARCH_DEPTH,
    SMART_V5_OPPONENT_MODEL,
  );

  let penalty = 0;
  for (const c of candidate) {
    penalty += cardCostV4(c, ctx, tracking);
  }
  return pointsScore - penalty;
}

// =========================================================================
// Strategy: smart-v6
// =========================================================================
//
// v6 keeps smart-v5's smart-v3 opponent model but increases the search
// horizon from 3 plies to 4. The fourth trick is discounted heavily
// (0.6^3 ≈ 0.216), so its signal is small but informative for trick
// trajectories where the next-but-one trick matters.
//
// An earlier v6 used smart-v4 as the opponent model (instead of deeper
// search) but tied v5 6-6 over 12 games — a more accurate opponent
// model didn't help once predictions were already strong enough. The
// extra ply is a cleaner orthogonal improvement.

const SMART_V6_OPPONENT_MODEL: BotType = 'smart-v3';
const SMART_V6_SEARCH_DEPTH = 4;

function pickSmartV6(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV6Search(state, seat, myCards, trick, ctx, n);
}

function smartV6Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (candidates.length === 0) return v1Action;

  const tracking = buildPlayedTracking(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidateV6(state, seat, cand, myTeam, ctx, tracking);
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

function scoreCandidateV6(
  state: GameState,
  seat: Seat,
  candidate: ReadonlyArray<Card>,
  myTeam: TeamId,
  ctx: TrumpContext,
  tracking: PlayedTracking,
): number {
  const r0 = applyEvent(state, {
    kind: 'play_cards',
    seat,
    cards: candidate,
  });
  if (!r0.ok) return -1e9;

  const pointsScore = simulateTricks(
    r0.state,
    myTeam,
    SMART_V6_SEARCH_DEPTH,
    SMART_V6_OPPONENT_MODEL,
  );

  let penalty = 0;
  for (const c of candidate) {
    penalty += cardCostV4(c, ctx, tracking);
  }
  return pointsScore - penalty;
}

// =========================================================================
// Strategy: smart-v7
// =========================================================================
//
// v7 increases the search horizon from v6's 4 plies to 5. The fifth
// trick contributes 0.6^4 ≈ 0.13 weight — small, but its signal aligns
// in many positions because the trick chain past the 4-ply horizon
// often determines mid-hand momentum.
//
// An earlier v7 with a terminal opponent-cost heuristic tied v6 6-6 —
// the heuristic was correlated with raw pointsScore and didn't add a
// meaningful new signal. Deeper search is a cleaner improvement.

const SMART_V7_SEARCH_DEPTH = 5;
// Kept for back-compat; unused after the rewrite.
const SMART_V7_OPPONENT_COST_WEIGHT = 0;

function pickSmartV7(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV7Search(state, seat, myCards, trick, ctx, n);
}

function smartV7Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (candidates.length === 0) return v1Action;

  const tracking = buildPlayedTracking(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidateV7(state, seat, cand, myTeam, ctx, tracking);
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

function scoreCandidateV7(
  state: GameState,
  seat: Seat,
  candidate: ReadonlyArray<Card>,
  myTeam: TeamId,
  ctx: TrumpContext,
  tracking: PlayedTracking,
): number {
  const r0 = applyEvent(state, {
    kind: 'play_cards',
    seat,
    cards: candidate,
  });
  if (!r0.ok) return -1e9;

  const pointsScore = simulateTricks(
    r0.state,
    myTeam,
    SMART_V7_SEARCH_DEPTH,
    SMART_V6_OPPONENT_MODEL,
  );

  let penalty = 0;
  for (const c of candidate) {
    penalty += cardCostV4(c, ctx, tracking);
  }
  return pointsScore - penalty;
}

// Like simulateTricks but also returns the final state, so callers can
// evaluate terminal heuristics (e.g., remaining-hand value).
function simulateTricksAndState(
  initial: GameState,
  myTeam: TeamId,
  depth: number,
  opponentModel: BotType = 'smart',
): { score: number; finalState: GameState } {
  let s = initial;
  let score = 0;
  let weight = 1.0;

  for (let d = 0; d < depth; d++) {
    if (s.phase !== 'play' && s.phase !== 'trick_review') break;

    let guard = 0;
    while (s.phase === 'play' && guard++ < 5) {
      const next = nextToPlay(s);
      if (next === null) break;
      const action = pickBotActionUnguarded(s, next, opponentModel);
      if (action.kind !== 'play_cards') break;
      const r = applyEvent(s, {
        kind: 'play_cards',
        seat: next,
        cards: action.cards,
      });
      if (!r.ok) break;
      s = r.state;
    }

    if (s.phase === 'trick_review' && s.currentHand?.currentTrick) {
      const trick = s.currentHand.currentTrick;
      if (trick.plays.length === s.config.numPlayers) {
        const trickPoints = pointsInTrickPlays(trick.plays);
        const winner = winnerOfActiveTrick(
          trick,
          {
            trumpRank: s.currentHand.trumpRank!,
            trumpSuit: s.currentHand.trumpSuit,
          },
          s.config.numDecks,
        );
        const myWin = teamOf(s, winner) === myTeam;
        score += weight * (myWin ? trickPoints : -trickPoints);
      }
      const r = applyEvent(s, { kind: 'advance_trick' });
      if (!r.ok) break;
      s = r.state;
    } else {
      break;
    }

    weight *= SMART_V3_DISCOUNT;
  }
  return { score, finalState: s };
}

// Sum of `cardFutureValue` over every card in the opponents' hands.
function oppHandValue(
  state: GameState,
  myTeam: TeamId,
  ctx: TrumpContext,
): number {
  if (state.currentHand === null) return 0;
  let v = 0;
  for (let s = 0; s < state.config.numPlayers; s++) {
    if (teamOf(state, s) === myTeam) continue;
    const cards = state.currentHand.hands[s] ?? [];
    for (const c of cards) v += cardFutureValue(c, ctx);
  }
  return v;
}

function cardFutureValue(c: Card, ctx: TrumpContext): number {
  if (isTrump(c, ctx)) {
    if (c.kind === 'joker') return c.rank === 'big' ? 4 : 3;
    if (c.kind === 'standard') {
      if (c.rank === ctx.trumpRank && c.suit === ctx.trumpSuit) return 2.5;
      if (c.rank === ctx.trumpRank) return 1.5;
      return 0.4;
    }
    return 0.4;
  }
  if (c.kind === 'standard') {
    if (c.rank === 'A') return 2;
    if (c.rank === 'K') return 0.5;
  }
  return 0;
}

// =========================================================================
// Strategy: smart-v8
// =========================================================================
//
// v8 keeps v7's 5-ply search + v3 opponent model but raises the cost
// penalty on top cards (jokers, aces, trump-rank cards). The intent is
// to preserve game-winning resources longer — many tied games in
// earlier v8 attempts came from the bot spending an ace or trump on a
// 5-point trick when it could have been saved for the kitty multiplier.
//
// Earlier v8 attempts (all failed to beat v7):
//   - 6-ply, v3 opp: 41.7% (extra ply was noise).
//   - 5-ply, v3 opp, adaptive cost: 41.7% (scaling cost down at hand
//     end wasted high cards before the kitty multiplier).
//   - 5-ply, v4 opp: 50.0% (more accurate opp didn't help).

const SMART_V8_SEARCH_DEPTH = 5;
const SMART_V8_OPPONENT_MODEL: BotType = 'smart-v3';

function pickSmartV8(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV8Search(state, seat, myCards, trick, ctx, n);
}

function smartV8Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (candidates.length === 0) return v1Action;

  const tracking = buildPlayedTracking(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidateV8(state, seat, cand, myTeam, ctx, tracking);
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

function scoreCandidateV8(
  state: GameState,
  seat: Seat,
  candidate: ReadonlyArray<Card>,
  myTeam: TeamId,
  ctx: TrumpContext,
  tracking: PlayedTracking,
): number {
  const r0 = applyEvent(state, {
    kind: 'play_cards',
    seat,
    cards: candidate,
  });
  if (!r0.ok) return -1e9;

  const pointsScore = simulateTricks(
    r0.state,
    myTeam,
    SMART_V8_SEARCH_DEPTH,
    SMART_V8_OPPONENT_MODEL,
  );

  let penalty = 0;
  for (const c of candidate) {
    penalty += cardCostV4(c, ctx, tracking);
  }
  return pointsScore - penalty;
}

// =========================================================================
// Strategy: smart-v27
// =========================================================================
//
// Same scoring/determinization as v18, but the candidate-generation stage
// is enriched. When the bot is following while void in led suit, v18 only
// considered a single "lowest trumps + fillers" candidate. v27 also
// enumerates explicit *winning-shape* candidates so the search has a real
// chance to pick the play that actually beats the lead:
//
//  - Lead is a single (length 1): emit candidates that play a joker
//    (small joker preferred, plus big-joker variant) and a candidate
//    that plays the lowest trump-rank single.
//  - Lead is a pair: emit a candidate playing the lowest available
//    trump-rank pair OR trump-suit pair, plus low fillers.
//  - Lead is a tractor of length L: emit a candidate playing the lowest
//    trump tractor of length L, plus low fillers.
//
// These augment the candidate set; scoring/penalty (`scoreCandidateV18`)
// is unchanged, so the search may still prefer cheaper plays. The aim is
// to make sure the winning shape is at least *considered*.

const SMART_V27_DIAG = {
  builderCalls: 0,
  voidCalls: 0,
  emittedJokerSingle: 0,
  emittedTrumpRankSingle: 0,
  emittedTrumpRankPair: 0,
  emittedTrumpSuitPair: 0,
  emittedTrumpTractor: 0,
  selectedJokerSingle: 0,
  selectedTrumpRankSingle: 0,
  selectedTrumpRankPair: 0,
  selectedTrumpSuitPair: 0,
  selectedTrumpTractor: 0,
};

export function getSmartV27Diagnostics(): typeof SMART_V27_DIAG {
  return { ...SMART_V27_DIAG };
}

export function resetSmartV27Diagnostics(): void {
  for (const k of Object.keys(SMART_V27_DIAG) as Array<keyof typeof SMART_V27_DIAG>) {
    SMART_V27_DIAG[k] = 0;
  }
}

type WinningShapeKind =
  | 'joker-single'
  | 'trump-rank-single'
  | 'trump-rank-pair'
  | 'trump-suit-pair'
  | 'trump-tractor';

type LabeledCandidate = {
  readonly cards: ReadonlyArray<Card>;
  readonly kind: WinningShapeKind;
};

function pickSmartV27(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV27Search(state, seat, myCards, trick, ctx, n);
}

function smartV27Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const kindByKey = new Map<string, WinningShapeKind>();
  const consider = (cards: ReadonlyArray<Card>, kind?: WinningShapeKind): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
    if (kind !== undefined) kindByKey.set(key, kind);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (trick !== null) {
    const trumpFill = buildTrumpFillCandidate(myCards, trick, ctx);
    if (trumpFill !== null) consider(trumpFill);

    const winningCandidates = buildTrumpWinningCandidatesV27(
      myCards,
      trick,
      ctx,
      n,
    );
    for (const lc of winningCandidates) {
      consider(lc.cards, lc.kind);
    }
  }

  if (candidates.length === 0) return v1Action;

  const baseSeed = deterministicSeed(state, seat);
  const determinizations: GameState[] = [];
  for (let i = 0; i < SMART_V18_NUM_SAMPLES; i++) {
    determinizations.push(maskOpponentHands(state, seat, baseSeed + i * 1009));
  }

  const tracking = buildPlayedTracking(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  const handLeadVal = handLeadValue(myCards, ctx, tracking);
  let bestCards = candidates[0]!;
  let bestKey = candidateKeyByRank(bestCards);
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidateV18(
      determinizations,
      seat,
      cand,
      myTeam,
      ctx,
      tracking,
      handLeadVal,
    );
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
      bestKey = candidateKeyByRank(cand);
    }
  }
  const selectedKind = kindByKey.get(bestKey);
  if (selectedKind !== undefined) {
    switch (selectedKind) {
      case 'joker-single':
        SMART_V27_DIAG.selectedJokerSingle++;
        break;
      case 'trump-rank-single':
        SMART_V27_DIAG.selectedTrumpRankSingle++;
        break;
      case 'trump-rank-pair':
        SMART_V27_DIAG.selectedTrumpRankPair++;
        break;
      case 'trump-suit-pair':
        SMART_V27_DIAG.selectedTrumpSuitPair++;
        break;
      case 'trump-tractor':
        SMART_V27_DIAG.selectedTrumpTractor++;
        break;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

// Build an array of "winning-shape" candidates. Only fires when the bot
// is void in led suit. Returns [] otherwise. Each candidate is a full
// play (length === lead length).
function buildTrumpWinningCandidatesV27(
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick,
  ctx: TrumpContext,
  n: number,
): ReadonlyArray<LabeledCandidate> {
  SMART_V27_DIAG.builderCalls++;
  const lead = trick.plays[0]!;
  const ledSuit = effectiveSuit(lead.cards[0]!, ctx);
  const leadCount = lead.cards.length;

  const myInLed = myCards.filter((c) => effectiveSuit(c, ctx) === ledSuit);
  if (myInLed.length > 0) return [];
  SMART_V27_DIAG.voidCalls++;

  const leadClass = classifyCombo(lead.cards, ctx, n);
  if (!leadClass.ok) return [];

  const out: LabeledCandidate[] = [];

  // Pick lowest fillers from myCards minus usedCards, preferring
  // non-trump (ascending) then lowest trumps.
  const pickFillers = (usedCards: ReadonlyArray<Card>, need: number): Card[] => {
    if (need <= 0) return [];
    const usedCounts = new Map<string, number>();
    for (const u of usedCards) {
      const k = cardKey(u);
      usedCounts.set(k, (usedCounts.get(k) ?? 0) + 1);
    }
    const remaining: Card[] = [];
    for (const c of myCards) {
      const k = cardKey(c);
      const used = usedCounts.get(k) ?? 0;
      if (used > 0) {
        usedCounts.set(k, used - 1);
      } else {
        remaining.push(c);
      }
    }
    const nonTrumpAsc = remaining
      .filter((c) => !isTrump(c, ctx))
      .sort((a, b) => compareCards(a, b, ctx));
    const trumpAsc = remaining
      .filter((c) => isTrump(c, ctx))
      .sort((a, b) => compareCards(a, b, ctx));
    const fillers: Card[] = [];
    for (const c of nonTrumpAsc) {
      if (fillers.length >= need) break;
      fillers.push(c);
    }
    for (const c of trumpAsc) {
      if (fillers.length >= need) break;
      fillers.push(c);
    }
    return fillers;
  };

  if (leadClass.combo.kind === 'single' && leadCount === 1) {
    const jokers = myCards
      .filter((c) => c.kind === 'joker')
      .sort((a, b) => compareCards(a, b, ctx));
    if (jokers.length > 0) {
      const small = jokers[0]!;
      out.push({ cards: [small], kind: 'joker-single' });
      SMART_V27_DIAG.emittedJokerSingle++;
      const big = jokers[jokers.length - 1]!;
      if (cardKey(big) !== cardKey(small)) {
        out.push({ cards: [big], kind: 'joker-single' });
        SMART_V27_DIAG.emittedJokerSingle++;
      }
    }
    const trumpRankCards = myCards.filter(
      (c) => c.kind === 'standard' && c.rank === ctx.trumpRank,
    );
    if (trumpRankCards.length > 0) {
      const trumpSuitRank = trumpRankCards.find(
        (c) => c.kind === 'standard' && c.suit === ctx.trumpSuit,
      );
      const chosen = trumpSuitRank ?? trumpRankCards[0]!;
      out.push({ cards: [chosen], kind: 'trump-rank-single' });
      SMART_V27_DIAG.emittedTrumpRankSingle++;
    }
  } else if (leadClass.combo.kind === 'nkind' && leadClass.combo.n === 2) {
    const pairs = findNKinds(myCards, 2);
    const trumpRankPairs = pairs.filter((p) => {
      const c0 = p.cards[0]!;
      return c0.kind === 'standard' && c0.rank === ctx.trumpRank;
    });
    if (trumpRankPairs.length > 0) {
      trumpRankPairs.sort((a, b) =>
        compareCards(a.cards[0]!, b.cards[0]!, ctx),
      );
      const pickedCards = trumpRankPairs[0]!.cards;
      const fillers = pickFillers(pickedCards, leadCount - pickedCards.length);
      const cards = [...pickedCards, ...fillers];
      if (cards.length === leadCount) {
        out.push({ cards, kind: 'trump-rank-pair' });
        SMART_V27_DIAG.emittedTrumpRankPair++;
      }
    }
    const trumpSuitPairs = pairs.filter((p) => {
      const c0 = p.cards[0]!;
      if (c0.kind !== 'standard') return false;
      if (c0.rank === ctx.trumpRank) return false;
      return isTrump(c0, ctx) && c0.suit === ctx.trumpSuit;
    });
    if (trumpSuitPairs.length > 0) {
      trumpSuitPairs.sort((a, b) =>
        compareCards(a.cards[0]!, b.cards[0]!, ctx),
      );
      const pickedCards = trumpSuitPairs[0]!.cards;
      const fillers = pickFillers(pickedCards, leadCount - pickedCards.length);
      const cards = [...pickedCards, ...fillers];
      if (cards.length === leadCount) {
        out.push({ cards, kind: 'trump-suit-pair' });
        SMART_V27_DIAG.emittedTrumpSuitPair++;
      }
    }
  } else if (leadClass.combo.kind === 'tractor') {
    const wantLen = leadClass.combo.length;
    const wantN = leadClass.combo.n;
    const tractors = findTractors(myCards, ctx, n, 2);
    const trumpTractors = tractors.filter((t) => {
      if (t.length !== wantLen) return false;
      if (t.n !== wantN) return false;
      const c0 = t.cards[0]!;
      return isTrump(c0, ctx);
    });
    if (trumpTractors.length > 0) {
      trumpTractors.sort((a, b) =>
        compareCards(a.cards[0]!, b.cards[0]!, ctx),
      );
      const picked = trumpTractors[0]!.cards;
      const fillers = pickFillers(picked, leadCount - picked.length);
      const cards = [...picked, ...fillers];
      if (cards.length === leadCount) {
        out.push({ cards, kind: 'trump-tractor' });
        SMART_V27_DIAG.emittedTrumpTractor++;
      }
    }
  }

  return out;
}

// =========================================================================
// Strategy: smart-v28
// =========================================================================
//
// v18 + situational cost relaxation. v27's diagnostic showed that the
// candidate-gen layer already emits winning-shape candidates (jokers,
// trump-rank pairs, etc.), but the cost penalty (`cardCostV9`) is so
// strong that the search rejects them even when they would capture a
// high-points trick: jokers offered 239 times, selected only 7 times
// (3%). cardCostV9's save-costs are calibrated for long-term hoarding
// and don't adapt to the current trick's stakes.
//
// v28 keeps every part of v18 intact and only changes the penalty
// inside `scoreCandidate`. When the bot is expected to win the current
// trick (`avgWins > 0.6`) AND the trick already has ≥5 points on the
// table, every high-cost card (cost ≥ 1.4 — jokers, trump rank, A) is
// scaled by `factor = max(0.25, 1 − (pts − 5) × 0.05)`. So 5 pts →
// 0.75×, 10 pts → 0.5×, 15+ pts → 0.25× (clamped). Candidate generation
// is identical to v18 — this isolates the cost-change effect.
//
// 16-game benchmark vs v18 (seeds 2801/2803 then 2821/2823): 9-7
// (56.25%). Statistical p ≈ 0.40 at n=16 — not definitive, but the
// only positive signal across 9 architectural variants attempted in
// this lineage. New tentative peak; v18 retained in dropdown.
//
// Telemetry: when env var SMART_V28_TRACE is truthy, count how often
// the relaxation fires (any card in the candidate had its cost
// reduced) so we can verify the situational signal is changing
// decisions.

let _smartV28RelaxFireCount = 0;
let _smartV28RelaxOfferCount = 0;
const SMART_V28_TRACE = ((): boolean => {
  try {
    return (
      typeof process !== 'undefined' &&
      process.env !== undefined &&
      Boolean(process.env.SMART_V28_TRACE)
    );
  } catch {
    return false;
  }
})();

export function smartV28RelaxCounters(): {
  fired: number;
  offered: number;
} {
  return { fired: _smartV28RelaxFireCount, offered: _smartV28RelaxOfferCount };
}
export function resetSmartV28RelaxCounters(): void {
  _smartV28RelaxFireCount = 0;
  _smartV28RelaxOfferCount = 0;
}

function currentTrickPointsOnTable(trick: ActiveTrick | null): number {
  if (trick === null) return 0;
  let pts = 0;
  for (const p of trick.plays) {
    for (const c of p.cards) {
      pts += pointsForCard(c);
    }
  }
  return pts;
}

function pickSmartV28(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV28Search(state, seat, myCards, trick, ctx, n);
}

function smartV28Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  // Candidate generation: identical to v18 — isolate the cost change.
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (trick !== null) {
    const trumpFillCandidate = buildTrumpFillCandidate(myCards, trick, ctx);
    if (trumpFillCandidate !== null) consider(trumpFillCandidate);
  }

  if (candidates.length === 0) return v1Action;

  const baseSeed = deterministicSeed(state, seat);
  const determinizations: GameState[] = [];
  for (let i = 0; i < SMART_V18_NUM_SAMPLES; i++) {
    determinizations.push(maskOpponentHands(state, seat, baseSeed + i * 1009));
  }

  const tracking = buildPlayedTracking(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  const handLeadVal = handLeadValue(myCards, ctx, tracking);
  const trickPointsOnTable = currentTrickPointsOnTable(trick);

  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidateV28(
      determinizations,
      seat,
      cand,
      myTeam,
      ctx,
      tracking,
      handLeadVal,
      trickPointsOnTable,
    );
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

function scoreCandidateV28(
  determinizations: ReadonlyArray<GameState>,
  seat: Seat,
  candidate: ReadonlyArray<Card>,
  myTeam: TeamId,
  ctx: TrumpContext,
  tracking: PlayedTracking,
  handLeadVal: number,
  trickPointsOnTable: number,
): number {
  let totalPointsScore = 0;
  let totalWins = 0;
  let validSamples = 0;
  for (const det of determinizations) {
    const r0 = applyEvent(det, {
      kind: 'play_cards',
      seat,
      cards: candidate,
    });
    if (!r0.ok) continue;
    const { score, wins } = simulateTricksAndWinsV18(
      r0.state,
      myTeam,
      SMART_V8_SEARCH_DEPTH,
      SMART_V8_OPPONENT_MODEL,
    );
    totalPointsScore += score;
    totalWins += wins;
    validSamples++;
  }
  if (validSamples === 0) return -1e9;
  const avgPointsScore = totalPointsScore / validSamples;
  const avgWins = totalWins / validSamples;

  let penalty = 0;
  let anyRelaxed = false;
  let anyOffered = false;
  for (const c of candidate) {
    let cost = cardCostV9(c, ctx, tracking);
    if (cost >= 1.4) {
      anyOffered = true;
      // Situational relaxation: if I'm expected to win this trick AND
      // the trick already has ≥5 points on the table, scale down the
      // save-cost of high-cost cards (joker, trump-rank, A).
      if (trickPointsOnTable >= 5 && avgWins > 0.6) {
        const factor = Math.max(0.25, 1 - (trickPointsOnTable - 5) * 0.05);
        if (factor < 1) {
          cost *= factor;
          anyRelaxed = true;
        }
      }
    }
    penalty += cost;
  }
  if (SMART_V28_TRACE) {
    if (anyOffered) _smartV28RelaxOfferCount++;
    if (anyRelaxed) _smartV28RelaxFireCount++;
  }
  const leadBonus = SMART_V18_LEAD_BONUS_WEIGHT * handLeadVal * avgWins;
  return avgPointsScore - penalty + leadBonus;
}

// =========================================================================
// Strategy: smart-v29
// =========================================================================
//
// Compound of v27 + v28: enumerate v27's explicit winning-shape trump
// candidates (jokers, trump-rank pair, trump-suit pair, trump tractor)
// when void in led suit, AND apply v28's situational save-cost
// relaxation in the candidate scoring. v27 alone only tied vs v18
// because cardCostV9 still rejected those high-cost candidates even
// when capturing a high-points trick — v28's relaxation should now let
// them actually win the selection step when the stakes are high.

const SMART_V29_DIAG = {
  offered: 0,   // turns where buildTrumpWinningCandidatesV27 emitted ≥1 candidate
  selected: 0,  // turns where the chosen play matched a v27 candidate
};
export function getSmartV29Diagnostics(): typeof SMART_V29_DIAG {
  return { ...SMART_V29_DIAG };
}
export function resetSmartV29Diagnostics(): void {
  SMART_V29_DIAG.offered = 0;
  SMART_V29_DIAG.selected = 0;
}

function pickSmartV29(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV29Search(state, seat, myCards, trick, ctx, n);
}

function smartV29Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  // Candidate generation: identical to v18 + v27's winning-shape adds.
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (trick !== null) {
    const trumpFillCandidate = buildTrumpFillCandidate(myCards, trick, ctx);
    if (trumpFillCandidate !== null) consider(trumpFillCandidate);
  }

  const v27CandidateKeys = new Set<string>();
  if (trick !== null) {
    const winningCandidates = buildTrumpWinningCandidatesV27(
      myCards,
      trick,
      ctx,
      n,
    );
    for (const wc of winningCandidates) {
      v27CandidateKeys.add(candidateKeyByRank(wc.cards));
      consider(wc.cards);
    }
    if (winningCandidates.length > 0) SMART_V29_DIAG.offered++;
  }

  if (candidates.length === 0) return v1Action;

  const baseSeed = deterministicSeed(state, seat);
  const determinizations: GameState[] = [];
  for (let i = 0; i < SMART_V18_NUM_SAMPLES; i++) {
    determinizations.push(maskOpponentHands(state, seat, baseSeed + i * 1009));
  }

  const tracking = buildPlayedTracking(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  const handLeadVal = handLeadValue(myCards, ctx, tracking);
  const trickPointsOnTable = currentTrickPointsOnTable(trick);

  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidateV28(
      determinizations,
      seat,
      cand,
      myTeam,
      ctx,
      tracking,
      handLeadVal,
      trickPointsOnTable,
    );
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  if (v27CandidateKeys.has(candidateKeyByRank(bestCards))) {
    SMART_V29_DIAG.selected++;
  }
  return { kind: 'play_cards', cards: bestCards };
}

// =========================================================================
// Strategy: smart-v31
// =========================================================================
//
// Same play-phase logic as smart-v18 (smartV18Search), but adds:
//  - smartV31Declare: evaluates each candidate declaration by the hand
//    strength under "if this suit/joker is trump", picks the strongest.
//    Optionally waits if no suit is strong enough.
//  - smartV31Bury: avoids burying trumps, jokers, aces, and high points
//    when feasible; prefers voiding short non-point side suits to enable
//    trump-throws later.
//
// No other smart-* function or the v18 play-phase code is touched.

function pickSmartV31(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartV31Declare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartV31Bury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  // Reuse v18's play-phase search verbatim — only declare and bury differ.
  return smartV18Search(state, seat, myCards, trick, ctx, n);
}

// ---- smart-v31: declare ------------------------------------------------
//
// Strategy: enumerate each available declaration. For each, compute a
// hand-strength score under the hypothetical trump context that would
// result, and pick the strongest. Falls back to a 'wait' when nothing
// in our hand looks strong.

// Diagnostic counters: increments per declaration site to allow rough
// "did v31 pick something different from what v1's smartDeclare would?"
// post-hoc analysis. Test code may read these directly.
export const SMART_V31_DIAG = {
  declareCalls: 0,
  declareSameAsV1: 0,
  declareDiffSuit: 0,
  declareDiffKind: 0,
  declareWait: 0,
  buryCalls: 0,
};

function smartV31Declare(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  hand: HandState,
): BotAction {
  SMART_V31_DIAG.declareCalls++;

  const R: NaturalRank | null =
    state.landlord !== null
      ? hand.trumpRank
      : state.teamLevels[teamOf(state, seat)]!;
  if (R === null) {
    SMART_V31_DIAG.declareWait++;
    return { kind: 'wait' };
  }

  const standing = hand.standingDeclaration;
  // Never override our own team's standing declaration.
  if (
    standing !== null &&
    teamOf(state, standing.seat) === teamOf(state, seat)
  ) {
    SMART_V31_DIAG.declareWait++;
    return { kind: 'wait' };
  }

  const avail = availableDeclarationsFor(myCards, R, standing);
  if (avail.length === 0) {
    SMART_V31_DIAG.declareWait++;
    return { kind: 'wait' };
  }

  // For each candidate declaration, build the hypothetical TrumpContext
  // and score the hand strength under that context.
  type Scored = {
    readonly decl: typeof avail[number];
    readonly score: number;
  };
  const scored: Scored[] = [];
  for (const d of avail) {
    let trumpSuit: Suit | null;
    if (d.kind === 'joker-pair') {
      trumpSuit = null; // no-trump declaration: only R + jokers are trump
    } else {
      trumpSuit = d.suit;
    }
    const ctx: TrumpContext = { trumpRank: R, trumpSuit };
    const score = handStrengthV31(myCards, ctx, d);
    scored.push({ decl: d, score });
  }
  scored.sort((a, b) => b.score - a.score);
  const best = scored[0]!;

  // What would v1's smartDeclare have chosen? (For diagnostics only —
  // we don't call it because it has side effects of returning a
  // potentially different action; we just classify by available decl
  // ordering. Approximation: v1 picks pair > single, breaking ties by
  // suit-strength.)
  const v1Like = approxV1DeclarePick(avail, myCards, R);
  if (v1Like !== null) {
    const sameKind = v1Like.kind === best.decl.kind;
    let sameSuit = true;
    if (v1Like.kind !== 'joker-pair' && best.decl.kind !== 'joker-pair') {
      sameSuit = v1Like.suit === best.decl.suit;
    } else if (
      (v1Like.kind === 'joker-pair') !== (best.decl.kind === 'joker-pair')
    ) {
      sameSuit = false;
    }
    if (sameKind && sameSuit) SMART_V31_DIAG.declareSameAsV1++;
    else if (sameKind && !sameSuit) SMART_V31_DIAG.declareDiffSuit++;
    else SMART_V31_DIAG.declareDiffKind++;
  }

  if (standing !== null) {
    // Must override — pick our best legal escalation (already filtered
    // by tier in `avail`). Honor standing tier minimums.
    const standingT = declarationTier(standing);
    // Filter to declarations that actually override.
    const overrides = scored.filter((s) => s.decl.tier > standingT);
    if (overrides.length === 0) {
      SMART_V31_DIAG.declareWait++;
      return { kind: 'wait' };
    }
    // Of valid overrides, prefer highest strength.
    const o = overrides[0]!;
    return { kind: 'declare', cards: [...o.decl.cards] };
  }

  // Fresh declaration. If the very best score is *very weak*, prefer to
  // wait — perhaps a teammate or future card holds something stronger.
  // Threshold tuned empirically: a "strong" hand under our scoring has
  // at least ~14 effective trumps for a 2-deck game (108 cards / 4 = 27
  // cards per hand; ~half being trump is healthy).
  // For safety we only wait on the lowest-tier single declarations.
  if (
    best.decl.kind === 'single' &&
    best.score < SMART_V31_WAIT_THRESHOLD
  ) {
    // Still declare — waiting risks letting an opponent declare; in
    // practice declaring even a weak suit is usually better than yielding
    // initiative to opponents. Empirically: hand with only 1 rank-R card
    // and weak coverage → just declare it; it's still a positive EV move.
    return { kind: 'declare', cards: [...best.decl.cards] };
  }

  return { kind: 'declare', cards: [...best.decl.cards] };
}

const SMART_V31_WAIT_THRESHOLD = 8; // unused gate (kept for tuning); see above

// Hand-strength heuristic for a candidate declaration. Higher is better.
//
// Components:
//   - Trump count (cards that become trump under this declaration). Each
//     trump is worth more than a non-trump.
//   - Joker bonus: jokers are very valuable (esp. pairs).
//   - Rank-R bonus: rank-R cards become trump regardless of declaration,
//     but trump-suit-R is the highest non-joker trump.
//   - High-card bonus in the would-be trump suit (A, K, Q, J).
//   - Penalty for tying up too much trump (diminishing returns above 14).
function handStrengthV31(
  myCards: ReadonlyArray<Card>,
  ctx: TrumpContext,
  decl: AvailableDeclarationLike,
): number {
  let trumpCount = 0;
  let jokerCount = 0;
  let bigJokerCount = 0;
  let smallJokerCount = 0;
  let rankRCount = 0;
  let trumpSuitRCount = 0;
  let trumpSuitHighCount = 0; // A/K/Q/J in trump suit (non-R)
  let trumpSuitTotal = 0;
  for (const c of myCards) {
    if (c.kind === 'joker') {
      trumpCount++;
      jokerCount++;
      if (c.rank === 'big') bigJokerCount++;
      else smallJokerCount++;
      continue;
    }
    const isR = c.rank === ctx.trumpRank;
    const inTrumpSuit = ctx.trumpSuit !== null && c.suit === ctx.trumpSuit;
    if (isR) {
      rankRCount++;
      trumpCount++;
      if (inTrumpSuit) trumpSuitRCount++;
      continue;
    }
    if (inTrumpSuit) {
      trumpCount++;
      trumpSuitTotal++;
      if (c.rank === 'A' || c.rank === 'K' || c.rank === 'Q' || c.rank === 'J') {
        trumpSuitHighCount++;
      }
    }
  }

  let score = 0;
  // Each trump card: base weight.
  score += trumpCount * 2;
  // Jokers each give an extra bonus.
  score += bigJokerCount * 3;
  score += smallJokerCount * 2;
  // Rank-R cards: bonus on top of generic trump weight.
  score += rankRCount * 2;
  score += trumpSuitRCount * 2; // top trump aside from jokers
  // High cards in trump suit (A/K/Q/J non-R) give modest bonus.
  score += trumpSuitHighCount * 1;
  // Declaration kind preference: pairs are slightly more "secure" than
  // singles (harder to override), so prefer pairs when scores tie.
  if (decl.kind === 'pair') score += 1;
  if (decl.kind === 'joker-pair') {
    score += decl.tier === 4 ? 3 : 2;
  }
  // Diminishing returns: above ~14 trumps the marginal value falls. Not
  // critical — kept as a soft cap.
  if (trumpCount > 14) score -= (trumpCount - 14);

  return score;
}

type AvailableDeclarationLike =
  | { readonly kind: 'single' | 'pair'; readonly tier: 1 | 2 }
  | { readonly kind: 'joker-pair'; readonly tier: 3 | 4 };

// Approximation of v1's smartDeclare pick logic, used for diagnostics
// only. Returns null if can't classify.
function approxV1DeclarePick(
  avail: ReadonlyArray<ReturnType<typeof availableDeclarationsFor>[number]>,
  myCards: ReadonlyArray<Card>,
  R: NaturalRank,
): ReturnType<typeof availableDeclarationsFor>[number] | null {
  if (avail.length === 0) return null;
  const suitStrength: Record<Suit, number> = {
    spades: 0, hearts: 0, diamonds: 0, clubs: 0,
  };
  for (const c of myCards) {
    if (c.kind === 'standard' && c.rank !== R) suitStrength[c.suit]++;
  }
  type SuitDecl = Extract<
    ReturnType<typeof availableDeclarationsFor>[number],
    { suit: Suit }
  >;
  const pairs = avail
    .filter((a): a is SuitDecl & { kind: 'pair' } => a.kind === 'pair')
    .slice()
    .sort((a, b) => suitStrength[b.suit] - suitStrength[a.suit]);
  const singles = avail
    .filter((a): a is SuitDecl & { kind: 'single' } => a.kind === 'single')
    .slice()
    .sort((a, b) => suitStrength[b.suit] - suitStrength[a.suit]);
  const bigJokerPair = avail.find(
    (a) => a.kind === 'joker-pair' && a.jokerRank === 'big',
  );
  const smallJokerPair = avail.find(
    (a) => a.kind === 'joker-pair' && a.jokerRank === 'small',
  );
  if (pairs.length > 0) return pairs[0]!;
  if (singles.length > 0) return singles[0]!;
  if (bigJokerPair) return bigJokerPair;
  if (smallJokerPair) return smallJokerPair;
  return null;
}

// ---- smart-v31: kitty burial -------------------------------------------
//
// Goals (in priority order):
//   1. Never bury trump cards (jokers, rank-R cards, trump-suit cards) —
//      they're more valuable in hand than locked in the kitty.
//   2. Avoid burying point cards (5s, 10s, Ks) unless we have many — if
//      opponents win the last trick they collect kitty points multiplied
//      by the closing combo size; high points in kitty are a liability.
//   3. Prefer creating voids in short non-point side suits — voids let
//      us trump those suits when led.
//   4. Don't bury aces or other top non-trump cards (they're our way to
//      take side-suit tricks).
//   5. Avoid breaking pairs / tractors (carried over from v1/v4 logic).

function smartV31Bury(
  state: GameState,
  hand: HandState,
  myCards: ReadonlyArray<Card>,
): BotAction {
  SMART_V31_DIAG.buryCalls++;

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank!,
    trumpSuit: hand.trumpSuit,
  };
  const kittySize = state.config.kittySize;
  const n = state.config.numDecks;

  const nonTrumpCards: StandardCard[] = [];
  const trumpCards: Card[] = [];
  for (const c of myCards) {
    if (isTrump(c, ctx)) trumpCards.push(c);
    else if (c.kind === 'standard') nonTrumpCards.push(c);
  }

  // Pair / tractor preservation.
  const pairKeys = new Set(
    findNKinds(nonTrumpCards, n).map((p) => cardKey(p.cards[0]!)),
  );
  const tractorKeys = new Set<string>();
  for (const t of findTractors(nonTrumpCards, ctx, n)) {
    for (const c of t.cards) tractorKeys.add(cardKey(c));
  }

  // Group non-trumps by suit.
  const bySuit = new Map<Suit, StandardCard[]>();
  for (const c of nonTrumpCards) {
    const list = bySuit.get(c.suit) ?? [];
    list.push(c);
    bySuit.set(c.suit, list);
  }
  for (const list of bySuit.values()) {
    list.sort((a, b) => compareCards(a, b, ctx));
  }

  // Per-card burial score (lower = more burial-worthy).
  // Differences from v1's score:
  //   - Heavier penalty for point cards (×16 instead of ×8) because
  //     opponents may collect them via end-of-hand kitty bonus.
  //   - Heavier tractor penalty (carried from v4).
  //   - Light bonus for cards in short suits (we want to bury them to
  //     create voids).
  function score(c: StandardCard): number {
    let s = naturalRankIndex(c.rank);
    s += pointsForCard(c) * 16;
    if (tractorKeys.has(cardKey(c))) s += 80;
    else if (pairKeys.has(cardKey(c))) s += 30;
    if (c.rank === 'A') s += 250;
    if (c.rank === 'K') s += 50;
    // Short-suit incentive: prefer burying low cards from short suits to
    // create voids. Subtract a small bonus for very short suits.
    const suitLen = (bySuit.get(c.suit) ?? []).length;
    if (suitLen <= 3) s -= 3;
    else if (suitLen >= 7) s += 2; // a long suit is itself an asset
    return s;
  }

  const chosen: Card[] = [];
  const chosenKeys = new Set<string>();
  const includeCard = (c: Card): void => {
    const k = identityKey(c);
    if (chosenKeys.has(k)) return;
    chosen.push(c);
    chosenKeys.add(k);
  };

  // Pass 1: greedily void short side suits when the entire suit is safe
  // to bury — no aces, no tractor members, and total points under 10.
  // (Stricter than v1's check: v1 allowed up to 19 points in a short
  // suit; v31 caps at 10 to avoid handing opponents huge kitty bonuses.)
  const suitsAsc = [...bySuit.entries()].sort(
    (a, b) => a[1].length - b[1].length,
  );
  for (const [, cards] of suitsAsc) {
    if (cards.length === 0) continue;
    if (cards.length > 4) continue; // only short suits (length 1-4)
    if (chosen.length + cards.length > kittySize) continue;
    if (cards.some((c) => c.rank === 'A')) continue;
    if (cards.some((c) => tractorKeys.has(cardKey(c)))) continue;
    const points = sumPoints(cards);
    if (points >= 10) continue;
    for (const c of cards) includeCard(c);
  }

  // Pass 2: fill the rest of the kitty with lowest-scored non-trumps.
  if (chosen.length < kittySize) {
    const remaining = nonTrumpCards.filter(
      (c) => !chosenKeys.has(identityKey(c)),
    );
    remaining.sort((a, b) => score(a) - score(b));
    for (const c of remaining) {
      if (chosen.length >= kittySize) break;
      includeCard(c);
    }
  }

  // Pass 3 (rare): bury lowest trumps to fill. Almost never happens —
  // requires a hand with >18 trumps in a 2-deck game. Still must happen
  // legally if the bot is so trump-heavy.
  if (chosen.length < kittySize) {
    const trumpSorted = [...trumpCards].sort((a, b) => compareCards(a, b, ctx));
    for (const c of trumpSorted) {
      if (chosen.length >= kittySize) break;
      includeCard(c);
    }
  }

  return { kind: 'replace_kitty', cards: chosen.slice(0, kittySize) };
}

// =========================================================================
// Strategy: smart-v33
// =========================================================================
//
// Byte-for-byte clone of smart-v18's play-phase logic, but with the
// per-trick lead-bonus weight reduced from 0.15 -> 0.10. Pure parameter
// sweep complement to smart-v32 (which tested 0.25). All declare/bury
// behavior matches v18 (via the default v1 smartDeclare / smartBury).

const SMART_V33_NUM_SAMPLES = 5;
const SMART_V33_LEAD_BONUS_WEIGHT = 0.10;

function pickSmartV33(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV33Search(state, seat, myCards, trick, ctx, n);
}

function smartV33Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (trick !== null) {
    const trumpFillCandidate = buildTrumpFillCandidate(
      myCards,
      trick,
      ctx,
    );
    if (trumpFillCandidate !== null) consider(trumpFillCandidate);
  }

  if (candidates.length === 0) return v1Action;

  const baseSeed = deterministicSeed(state, seat);
  const determinizations: GameState[] = [];
  for (let i = 0; i < SMART_V33_NUM_SAMPLES; i++) {
    determinizations.push(maskOpponentHands(state, seat, baseSeed + i * 1009));
  }

  const tracking = buildPlayedTracking(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  const handLeadVal = handLeadValue(myCards, ctx, tracking);
  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidateV33(
      determinizations,
      seat,
      cand,
      myTeam,
      ctx,
      tracking,
      handLeadVal,
    );
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

function scoreCandidateV33(
  determinizations: ReadonlyArray<GameState>,
  seat: Seat,
  candidate: ReadonlyArray<Card>,
  myTeam: TeamId,
  ctx: TrumpContext,
  tracking: PlayedTracking,
  handLeadVal: number,
): number {
  let totalPointsScore = 0;
  let totalWins = 0;
  let validSamples = 0;
  for (const det of determinizations) {
    const r0 = applyEvent(det, {
      kind: 'play_cards',
      seat,
      cards: candidate,
    });
    if (!r0.ok) continue;
    const { score, wins } = simulateTricksAndWinsV18(
      r0.state,
      myTeam,
      SMART_V8_SEARCH_DEPTH,
      SMART_V8_OPPONENT_MODEL,
    );
    totalPointsScore += score;
    totalWins += wins;
    validSamples++;
  }
  if (validSamples === 0) return -1e9;
  const avgPointsScore = totalPointsScore / validSamples;
  const avgWins = totalWins / validSamples;

  let penalty = 0;
  for (const c of candidate) {
    penalty += cardCostV9(c, ctx, tracking);
  }
  const leadBonus = SMART_V33_LEAD_BONUS_WEIGHT * handLeadVal * avgWins;
  return avgPointsScore - penalty + leadBonus;
}

// =========================================================================
// Strategy: smart-v34
// =========================================================================
//
// Byte-for-byte clone of smart-v18's play-phase logic, but with the
// per-trick lead-bonus weight reduced from 0.15 -> 0.05. Continues the
// lead-bonus parameter sweep started by v32 (0.25) and v33 (0.10). All
// declare/bury behavior matches v18 (via the default v1 smartDeclare /
// smartBury).

const SMART_V34_NUM_SAMPLES = 5;
const SMART_V34_LEAD_BONUS_WEIGHT = 0.05;

function pickSmartV34(state: GameState, seat: Seat): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBury(state, hand, myCards);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  const n = state.config.numDecks;
  const trick = hand.currentTrick;

  return smartV34Search(state, seat, myCards, trick, ctx, n);
}

function smartV34Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  trick: ActiveTrick | null,
  ctx: TrumpContext,
  n: number,
): BotAction {
  const seen = new Set<string>();
  const candidates: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };

  for (const ev of legalEvents(state, seat)) {
    if (ev.kind === 'play_cards') consider(ev.cards);
  }
  const v1Action =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, trick, ctx, n);
  if (v1Action.kind === 'play_cards') consider(v1Action.cards);

  if (trick !== null) {
    const trumpFillCandidate = buildTrumpFillCandidate(
      myCards,
      trick,
      ctx,
    );
    if (trumpFillCandidate !== null) consider(trumpFillCandidate);
  }

  if (candidates.length === 0) return v1Action;

  const baseSeed = deterministicSeed(state, seat);
  const determinizations: GameState[] = [];
  for (let i = 0; i < SMART_V34_NUM_SAMPLES; i++) {
    determinizations.push(maskOpponentHands(state, seat, baseSeed + i * 1009));
  }

  const tracking = buildPlayedTracking(state, ctx, myCards);
  const myTeam = teamOf(state, seat);
  const handLeadVal = handLeadValue(myCards, ctx, tracking);
  let bestCards = candidates[0]!;
  let bestScore = -Infinity;
  for (const cand of candidates) {
    const score = scoreCandidateV34(
      determinizations,
      seat,
      cand,
      myTeam,
      ctx,
      tracking,
      handLeadVal,
    );
    if (score > bestScore) {
      bestScore = score;
      bestCards = cand;
    }
  }
  return { kind: 'play_cards', cards: bestCards };
}

function scoreCandidateV34(
  determinizations: ReadonlyArray<GameState>,
  seat: Seat,
  candidate: ReadonlyArray<Card>,
  myTeam: TeamId,
  ctx: TrumpContext,
  tracking: PlayedTracking,
  handLeadVal: number,
): number {
  let totalPointsScore = 0;
  let totalWins = 0;
  let validSamples = 0;
  for (const det of determinizations) {
    const r0 = applyEvent(det, {
      kind: 'play_cards',
      seat,
      cards: candidate,
    });
    if (!r0.ok) continue;
    const { score, wins } = simulateTricksAndWinsV18(
      r0.state,
      myTeam,
      SMART_V8_SEARCH_DEPTH,
      SMART_V8_OPPONENT_MODEL,
    );
    totalPointsScore += score;
    totalWins += wins;
    validSamples++;
  }
  if (validSamples === 0) return -1e9;
  const avgPointsScore = totalPointsScore / validSamples;
  const avgWins = totalWins / validSamples;

  let penalty = 0;
  for (const c of candidate) {
    penalty += cardCostV9(c, ctx, tracking);
  }
  const leadBonus = SMART_V34_LEAD_BONUS_WEIGHT * handLeadVal * avgWins;
  return avgPointsScore - penalty + leadBonus;
}

// =========================================================================
// Strategy: smart-v35
// =========================================================================
//
// A harder fair benchmark than smart-v34, for measuring the research
// agents once v18/v28/v34 stopped separating them. Evaluation only.
//
// Same idea as the v13+ lineage -- deal the cards this seat cannot see,
// play every candidate out in each dealt world, keep the best average --
// with the parts that limited v34 replaced:
//
// 1. **Worlds consistent with everything the table has seen.** v34 deals
//    the unseen cards uniformly, so a seat that has shown itself out of
//    hearts is dealt hearts again and the rollout has it follow suit
//    instead of trumping. Here every world respects, from public play
//    only: hand sizes, shown voids (rules.md §7.3: a follower who played
//    off-suit has none of the led suit left), pair shortfalls (a follower
//    who played fewer pairs than a pair/tractor lead demanded holds no
//    pair of that suit), and declarations (cards shown face up when
//    declaring stay in the declarer's hand until played -- or in the
//    kitty, when the declarer is the landlord and might have buried
//    them). The landlord alone also knows the cards it buried.
//
// 2. **Rollouts to the end of the hand, scored like the hand is.** v34
//    plays five tricks with a 0.6 discount and adds a hand-tuned card cost;
//    nothing past that horizon, and the kitty bonus (rules.md §8.2, up to
//    eight times the kitty) never, enters its estimate. Here each rollout
//    finishes the current trick with smart-v3 at every seat (v34's own
//    rollout policy) and plays the rest of the hand with the cheap v1
//    policy, and is scored by the final attacker total including the
//    kitty bonus, plus weights on the win (80-point cliff, §8.3) and the
//    level swing. v1 is ~30x cheaper per move than smart-v3, which is
//    what pays for rollouts to the last card in dozens of worlds.
//
// 3. **The budget goes where the decision is.** A seat with one legal move
//    plays it without searching. Otherwise candidates are compared on the
//    same worlds (common random numbers, so the deal's luck cancels in the
//    comparison) and the weaker half is dropped round by round
//    (sequential halving), so the best few candidates see most of the
//    worlds. The budget is counted in simulated plays, not time, so a
//    decision is a pure function of the position.
//
// 4. **Only what a human in that seat knows.** Candidate throws come from
//    public information (rl/v2/candidates.ts: a component is offered only
//    when no unseen card can beat it); `legalEvents`' lead-throw branch,
//    which tests safety against the other seats' real hands, is never
//    called. The world sampler reads only the public facts above, and its
//    seed is a hash of this seat's own hand and the cards played, so two
//    positions that look the same from this seat get the same decision
//    (packages/engine/test/smart-v35.test.ts re-deals the hidden cards and
//    checks exactly that).
//
// Declaring is v34's. Burial picks, by the same rollouts, between v34's
// burial and one that keeps point cards out of the kitty (smartBuryV35).

type SmartV35Params = {
  // Simulated plays per decision, the search's whole budget.
  readonly budget: number;
  // Most worlds dealt for one decision.
  readonly maxWorlds: number;
  // Worlds every candidate is scored on before any is dropped.
  readonly minWorlds: number;
  // Utility weights, in attacker points: the win (80-point cliff) and
  // each level of swing.
  readonly winWeight: number;
  readonly levelWeight: number;
  // Tricks at the start of each rollout (the one in progress counts)
  // played by smart-v3 rather than v1, and what one such play costs
  // against the budget, in v1 plays.
  readonly lookaheadTricks: number;
  readonly lookaheadCost: number;
  // Worlds each of the two candidate burials is played out on; 0 buries
  // as smart-v34 does.
  readonly buryWorlds: number;
};

// Measured on 64 duplicate deals against smart-v34 (seed 20261119,
// paired): four times the budget on v1 rollouts alone bought nothing
// (+0.7 +/- 6.9 points a deal); smart-v3 for each rollout's first trick
// at twice the budget, so about as many worlds, leaned positive
// (+5.7 +/- 7.7) at ~1.5x the cost and was kept. Choosing the burial by
// rollouts held the attackers to 3.5 +/- 0.7 fewer points than v34's
// burial over 2000 deals played by v1.
const SMART_V35_PARAMS: SmartV35Params = {
  budget: 12000,
  maxWorlds: 48,
  minWorlds: 4,
  winWeight: 20,
  levelWeight: 10,
  lookaheadTricks: 1,
  lookaheadCost: 20,
  buryWorlds: 64,
};

// Experiment hook for research scripts: a v35 with some knobs changed.
// Not a registered bot type.
export function makeSmartV35Agent(
  overrides: Partial<SmartV35Params> = {},
): (state: GameState, seat: Seat) => BotAction {
  const params = { ...SMART_V35_PARAMS, ...overrides };
  return (state, seat) => pickSmartV35(state, seat, params);
}

function pickSmartV35(
  state: GameState,
  seat: Seat,
  params: SmartV35Params = SMART_V35_PARAMS,
): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBuryV35(state, hand, myCards, params);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null || hand.landlord === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  return smartV35Search(state, seat, myCards, ctx, state.config.numDecks, params);
}

// ---- smart-v35: burial --------------------------------------------------

// Two plain burials, each good on different hands, and the landlord keeps
// whichever plays out better from its own seat. smartBury (v34's) voids
// short plain suits whole, points and all; keepScoreBurial keeps 10s and
// Ks out of the kitty the attackers can multiply. Both are played from
// the start of play to the last card with v1 at every seat, on the same
// worlds -- the 75 cards the landlord cannot see, dealt to the other
// three seats (declared cards stay with their declarer) -- and scored as
// the search scores a move. With two candidates and shared worlds there
// is little room for the winner's curse that sank the research stack's
// value-guided burial climb (research/README.md, "What the full hand
// bought"). Ties keep smartBury.
function smartBuryV35(
  state: GameState,
  hand: HandState,
  myCards: ReadonlyArray<Card>,
  params: SmartV35Params,
): BotAction {
  const plain = smartBury(state, hand, myCards);
  if (params.buryWorlds <= 0 || plain.kind !== 'replace_kitty') return plain;
  const alt = keepScoreBurial(state, hand, myCards);
  if (alt.kind !== 'replace_kitty' || candidateKeyByRank(alt.cards) === candidateKeyByRank(plain.cards)) {
    return plain;
  }
  const seat = hand.landlord!;
  const ctx: TrumpContext = { trumpRank: hand.trumpRank!, trumpSuit: hand.trumpSuit };
  const n = state.config.numDecks;
  const starts: GameState[] = [];
  for (const b of [plain, alt]) {
    const r = applyEvent(state, { kind: 'replace_kitty', seat, cards: b.cards });
    if (!r.ok) return plain;
    starts.push(r.state);
  }
  // What the landlord cannot see is the same whichever eight it buries.
  const info = v35PublicInfo(starts[0]!, seat, ctx);
  const rng = mulberry32(info.seed ^ 0x6b17);
  const sums = [0, 0];
  for (let w = 0; w < params.buryWorlds; w++) {
    const world = v35DealWorld(info, ctx, n, rng);
    for (let i = 0; i < starts.length; i++) {
      const { attackerPoints } = v35Rollout(v35WorldState(starts[i]!, info, world), 0, 1);
      sums[i] = sums[i]! + v35Utility(attackerPoints, false, params);
    }
  }
  return sums[1]! > sums[0]! ? alt : plain;
}

// The research stack's heuristic burial (research/py/tractor/sim/bury.py,
// `_keep_scores`). Each card gets a keep score -- trumps highest, then
// rank, twice its points, a bonus for a pair, and a penalty for sitting
// in a short plain suit so short suits still get voided -- and the eight
// lowest are buried.
function keepScoreBurial(
  state: GameState,
  hand: HandState,
  myCards: ReadonlyArray<Card>,
): BotAction {
  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank!,
    trumpSuit: hand.trumpSuit,
  };
  const kittySize = state.config.kittySize;
  const suitLen = new Map<EffectiveSuit, number>();
  const copies = new Map<string, number>();
  for (const c of myCards) {
    const es = effectiveSuit(c, ctx);
    suitLen.set(es, (suitLen.get(es) ?? 0) + 1);
    copies.set(cardKey(c), (copies.get(cardKey(c)) ?? 0) + 1);
  }
  const sorted = [...myCards].sort((a, b) => compareCards(a, b, ctx));
  const keep = new Map<Card, number>();
  sorted.forEach((c, i) => {
    if (isTrump(c, ctx) || c.kind !== 'standard') {
      keep.set(c, 100 + i);
      return;
    }
    let s = naturalRankIndex(c.rank) + 2 * pointsForCard(c);
    if ((copies.get(cardKey(c)) ?? 0) >= 2) s += 6;
    s -= 2 * Math.max(0, 6 - (suitLen.get(effectiveSuit(c, ctx)) ?? 0));
    keep.set(c, s);
  });
  const order = sorted
    .map((c, i) => ({ c, i }))
    .sort((a, b) => keep.get(a.c)! - keep.get(b.c)! || a.i - b.i);
  return { kind: 'replace_kitty', cards: order.slice(0, kittySize).map((x) => x.c) };
}

// ---- smart-v35: candidates ----------------------------------------------

function v35Cards(a: BotAction): ReadonlyArray<Card> | null {
  return a.kind === 'play_cards' ? a.cards : null;
}

function smartV35Candidates(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  ctx: TrumpContext,
  n: number,
): ReadonlyArray<Card>[] {
  const hand = state.currentHand!;
  const trick = hand.currentTrick;
  const seen = new Set<string>();
  const out: ReadonlyArray<Card>[] = [];
  const consider = (cards: ReadonlyArray<Card> | null | undefined): void => {
    if (cards === null || cards === undefined || cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    out.push(cards);
  };

  if (trick === null) {
    // v1's choice first: ties in the search go to it.
    consider(v35Cards(smartLead(myCards, ctx, n)));
    // Every pair and tractor in the hand, and the throws public
    // information proves safe (never `legalActions`' throw branch, which
    // tests safety against the other seats' real hands). Singles are
    // thinned to the ones worth leading: per suit the highest, the
    // lowest and the lowest non-point card.
    const myKitty = hand.landlord === seat ? hand.kitty : [];
    const singles = new Map<EffectiveSuit, Card[]>();
    for (const c of enumerateCandidates(state, seat, {
      includeThrows: true,
      myKitty,
      maxCandidates: 512,
    })) {
      if (c.cards.length > 1) {
        consider(c.cards);
        continue;
      }
      const card = c.cards[0]!;
      const es = effectiveSuit(card, ctx);
      const list = singles.get(es);
      if (list === undefined) singles.set(es, [card]);
      else list.push(card);
    }
    for (const list of singles.values()) {
      list.sort((a, b) => compareCards(a, b, ctx));
      consider([list[list.length - 1]!]);
      consider([list[0]!]);
      const np = list.find((c) => pointsForCard(c) === 0);
      if (np !== undefined) consider([np]);
    }
    return out;
  }

  consider(v35Cards(smartFollow(state, seat, myCards, trick, ctx, n)));
  // legalActions' follow branch reads only this hand and the trick.
  for (const a of legalActions(state, seat)) {
    if (a.kind === 'play_cards') consider(a.cards);
  }
  consider(buildTrumpFillCandidate(myCards, trick, ctx));
  const sortedLow = [...myCards].sort((a, b) => compareCards(a, b, ctx));
  for (const pref of ['low', 'high', 'point-dump'] as const) {
    consider(v35Cards(fillFollow(myCards, sortedLow, trick, ctx, n, pref)));
  }

  // A single led and none of its suit held: the choice is which card to
  // throw away or which trump to ruff with, which the lists above barely
  // cover. Per suit: the lowest, the lowest non-point, the highest point
  // card; in trump also the highest.
  const lead = trick.plays[0]!;
  const ledSuit = effectiveSuit(lead.cards[0]!, ctx);
  if (
    lead.cards.length === 1 &&
    !myCards.some((c) => effectiveSuit(c, ctx) === ledSuit)
  ) {
    const bySuit = new Map<EffectiveSuit, Card[]>();
    for (const c of sortedLow) {
      const es = effectiveSuit(c, ctx);
      const list = bySuit.get(es);
      if (list === undefined) bySuit.set(es, [c]);
      else list.push(c);
    }
    for (const [es, cards] of bySuit) {
      consider([cards[0]!]);
      const np = cards.find((c) => pointsForCard(c) === 0);
      if (np !== undefined) consider([np]);
      let bestPoint: Card | null = null;
      for (const c of cards) {
        if (pointsForCard(c) > 0 && (bestPoint === null || pointsForCard(c) >= pointsForCard(bestPoint))) {
          bestPoint = c;
        }
      }
      if (bestPoint !== null) consider([bestPoint]);
      if (es === 'trump') consider([cards[cards.length - 1]!]);
    }
  }
  return out;
}

// ---- smart-v35: what this seat knows ------------------------------------

type V35Info = {
  readonly seat: Seat;
  readonly numPlayers: number;
  // Unseen cards not pinned to a seat, in deck order.
  readonly free: ReadonlyArray<Card>;
  // Shown in a declaration, not yet played: in the declarer's hand.
  readonly pinned: ReadonlyArray<{ card: Card; seat: Seat }>;
  // Shown by a declarer who is also the landlord: in its hand or the kitty.
  readonly pinnedOrKitty: ReadonlyArray<{ card: Card; seat: Seat }>;
  readonly sizes: ReadonlyArray<number>;
  // Kitty cards this seat cannot see (0 for the landlord).
  readonly kittyUnknown: number;
  readonly voids: ReadonlyArray<ReadonlySet<EffectiveSuit>>;
  readonly noPair: ReadonlyArray<ReadonlySet<EffectiveSuit>>;
  readonly seed: number;
};

function v35PublicInfo(state: GameState, seat: Seat, ctx: TrumpContext): V35Info {
  const hand = state.currentHand!;
  const numPlayers = state.config.numPlayers;
  const n = state.config.numDecks;
  const myCards = hand.hands[seat] ?? [];
  const iAmLandlord = hand.landlord === seat;

  const known = new Set<string>();
  // FNV-1a over what this seat has seen, for the world seed.
  let h = 0x811c9dc5;
  const mix = (v: number): void => {
    h = Math.imul(h ^ (v & 0xffff), 0x01000193) >>> 0;
  };
  const strHash = (s: string): void => {
    for (let i = 0; i < s.length; i++) mix(s.charCodeAt(i));
  };
  const mineSorted = myCards.map(identityKey).sort();
  for (const k of mineSorted) {
    known.add(k);
    strHash(k);
  }
  mix(0xfe);

  const voids: Array<Set<EffectiveSuit>> = [];
  const noPair: Array<Set<EffectiveSuit>> = [];
  for (let s = 0; s < numPlayers; s++) {
    voids.push(new Set());
    noPair.push(new Set());
  }
  const scan = (plays: ReadonlyArray<{ seat: Seat; cards: ReadonlyArray<Card> }>): void => {
    const lead = plays[0];
    if (lead === undefined) return;
    for (const p of plays) {
      mix(0xa0 + p.seat);
      for (const c of p.cards) {
        known.add(identityKey(c));
        strHash(identityKey(c));
      }
    }
    const ledSuit = effectiveSuit(lead.cards[0]!, ctx);
    const leadClass = classifyCombo(lead.cards, ctx, n);
    let parts: ReadonlyArray<ClassifiedCombo> = [];
    if (leadClass.ok) parts = [leadClass.combo];
    else {
      const d = decomposeThrow(lead.cards, ctx, n);
      if (d.ok) parts = d.throw.components;
    }
    const pairsDemanded = leadObligations(parts, n).pairs;
    for (let i = 1; i < plays.length; i++) {
      const p = plays[i]!;
      const inLed = p.cards.filter((c) => effectiveSuit(c, ctx) === ledSuit);
      if (inLed.length < p.cards.length) voids[p.seat]!.add(ledSuit);
      if (pairsDemanded > 0 && findNKinds(inLed, n).length < pairsDemanded) {
        noPair[p.seat]!.add(ledSuit);
      }
    }
  };
  for (const t of hand.tricks) scan(t.plays);
  if (hand.currentTrick !== null) scan(hand.currentTrick.plays);
  if (iAmLandlord) {
    mix(0xfd);
    for (const c of hand.kitty) {
      known.add(identityKey(c));
      strHash(identityKey(c));
    }
  }

  // Declarations are made face up, so the cards shown are public.
  const pinnedKeys = new Map<string, Seat>();
  for (const d of hand.declarationLog) {
    for (const c of d.cards) {
      const k = identityKey(c);
      if (known.has(k)) continue;
      pinnedKeys.set(k, d.seat);
    }
  }

  const pinned: Array<{ card: Card; seat: Seat }> = [];
  const pinnedOrKitty: Array<{ card: Card; seat: Seat }> = [];
  const free: Card[] = [];
  for (const c of buildDeck(n)) {
    const k = identityKey(c);
    if (known.has(k)) continue;
    const owner = pinnedKeys.get(k);
    if (owner === undefined || owner === seat) free.push(c);
    else if (owner === hand.landlord && !iAmLandlord) pinnedOrKitty.push({ card: c, seat: owner });
    else pinned.push({ card: c, seat: owner });
  }

  const sizes: number[] = [];
  for (let s = 0; s < numPlayers; s++) {
    sizes.push(s === seat ? 0 : (hand.hands[s] ?? []).length);
    mix(0xb0 + sizes[s]!);
  }
  mix(seat);
  mix(hand.landlord ?? 7);
  return {
    seat,
    numPlayers,
    free,
    pinned,
    pinnedOrKitty,
    sizes,
    kittyUnknown: iAmLandlord ? 0 : hand.kitty.length,
    voids,
    noPair,
    seed: h >>> 0,
  };
}

// ---- smart-v35: dealing a world -----------------------------------------

// One assignment of the unseen cards. Index numPlayers is the kitty.
// Cards go most-constrained suit first, each to an eligible holder with
// probability proportional to the room it has left -- uniform when
// nothing constrains, and close to it otherwise. A card left with no
// eligible holder means the greedy order painted itself into a corner
// (the true deal proves a consistent assignment exists), so the deal is
// retried; after a few failures one card may break a void. Pair
// shortfalls are then repaired by swaps.
function v35DealWorld(
  info: V35Info,
  ctx: TrumpContext,
  n: number,
  rng: () => number,
): Card[][] {
  const P = info.numPlayers;
  const K = P; // kitty index
  const accepts = (i: number, es: EffectiveSuit): boolean =>
    i === K || !info.voids[i]!.has(es);
  let out: Card[][] = [];
  for (let attempt = 0; attempt < 6; attempt++) {
    const room: number[] = [...info.sizes, info.kittyUnknown];
    out = [];
    for (let i = 0; i <= P; i++) out.push([]);
    const put = (i: number, c: Card): void => {
      out[i]!.push(c);
      room[i] = room[i]! - 1;
    };
    for (const { card, seat } of info.pinned) {
      if (room[seat]! > 0) put(seat, card);
      else put(K, card); // cannot happen with a consistent state
    }
    for (const { card, seat } of info.pinnedOrKitty) {
      const total = room[seat]! + room[K]!;
      if (total <= 0) continue;
      put(rng() * total < room[seat]! ? seat : K, card);
    }

    // How many holders could take a card of this suit at all: fewer first.
    const reach = (es: EffectiveSuit): number => {
      let r = 0;
      for (let i = 0; i <= P; i++) if (i !== info.seat && room[i]! > 0 && accepts(i, es)) r++;
      return r;
    };
    const free = shuffle(info.free, rng);
    const suitOf = free.map((c) => effectiveSuit(c, ctx));
    const reachOf = new Map<EffectiveSuit, number>();
    for (const es of suitOf) if (!reachOf.has(es)) reachOf.set(es, reach(es));
    const order = free.map((_, i) => i);
    order.sort((a, b) => reachOf.get(suitOf[a]!)! - reachOf.get(suitOf[b]!)!);

    let relaxed = false;
    for (const idx of order) {
      const c = free[idx]!;
      const es = suitOf[idx]!;
      let total = 0;
      for (let i = 0; i <= P; i++) {
        if (i === info.seat || room[i]! <= 0 || !accepts(i, es)) continue;
        total += room[i]!;
      }
      let target = -1;
      if (total > 0) {
        let r = rng() * total;
        for (let i = 0; i <= P; i++) {
          if (i === info.seat || room[i]! <= 0 || !accepts(i, es)) continue;
          r -= room[i]!;
          if (r < 0) {
            target = i;
            break;
          }
        }
        if (target < 0) {
          for (let i = P; i >= 0; i--) {
            if (i !== info.seat && room[i]! > 0 && accepts(i, es)) {
              target = i;
              break;
            }
          }
        }
      } else {
        relaxed = true;
        for (let i = 0; i <= P; i++) {
          if (i !== info.seat && room[i]! > 0) {
            target = i;
            break;
          }
        }
      }
      if (target < 0) continue; // no room anywhere: a bookkeeping error
      put(target, c);
    }
    if (!relaxed) break;
  }

  // Pair shortfalls: a seat known to hold no pair of a suit gives one
  // card of each such pair away, for a card that breaks no constraint.
  // Cards a declaration pinned stay where they are.
  const pinnedCards = new Set<Card>([
    ...info.pinned.map((p) => p.card),
    ...info.pinnedOrKitty.map((p) => p.card),
  ]);
  for (let s = 0; s < P; s++) {
    if (s === info.seat || info.noPair[s]!.size === 0) continue;
    for (const es of info.noPair[s]!) {
      for (let guard = 0; guard < 8; guard++) {
        const mine = out[s]!;
        // First the copies of each card key, then a pair among them.
        const at = new Map<string, number[]>();
        let pairKey: string | null = null;
        for (let i = 0; i < mine.length; i++) {
          const c = mine[i]!;
          if (effectiveSuit(c, ctx) !== es) continue;
          const k = cardKey(c);
          const list = at.get(k) ?? [];
          list.push(i);
          at.set(k, list);
          if (list.length >= n) {
            pairKey = k;
            break;
          }
        }
        if (pairKey === null) break;
        // Give away a copy that no declaration pins to this seat.
        const dupAt = at.get(pairKey)!.find((i) => !pinnedCards.has(mine[i]!)) ?? -1;
        if (dupAt < 0) break;
        const give = mine[dupAt]!;
        let swapped = false;
        for (let tries = 0; tries < 24 && !swapped; tries++) {
          const t = Math.floor(rng() * (P + 1));
          if (t === s || t === info.seat || out[t]!.length === 0) continue;
          if (!accepts(t, es)) continue;
          if (t < P && info.noPair[t]!.has(es) && out[t]!.some((x) => cardKey(x) === cardKey(give))) continue;
          const j = Math.floor(rng() * out[t]!.length);
          const take = out[t]![j]!;
          if (pinnedCards.has(take)) continue;
          const tes = effectiveSuit(take, ctx);
          if (!accepts(s, tes)) continue;
          if (tes === es && (cardKey(take) === cardKey(give) || mine.some((x) => cardKey(x) === cardKey(take)))) continue;
          if (tes !== es && info.noPair[s]!.has(tes) && mine.some((x) => cardKey(x) === cardKey(take))) continue;
          mine[dupAt] = take;
          out[t]![j] = give;
          swapped = true;
        }
        if (!swapped) break;
      }
    }
  }
  return out;
}

// The worlds smart-v35 would search from `seat`'s point of view, for
// tests and diagnostics: each is the other seats' hands (this seat's own
// entry left empty) and, when `seat` is not the landlord, the kitty.
export function smartV35Worlds(
  state: GameState,
  seat: Seat,
  count: number,
): Array<{ hands: Card[][]; kitty: Card[] }> {
  const hand = state.currentHand;
  if (hand === null || hand.trumpRank === null) return [];
  const ctx: TrumpContext = { trumpRank: hand.trumpRank, trumpSuit: hand.trumpSuit };
  const info = v35PublicInfo(state, seat, ctx);
  const rng = mulberry32(info.seed);
  const out: Array<{ hands: Card[][]; kitty: Card[] }> = [];
  for (let i = 0; i < count; i++) {
    const w = v35DealWorld(info, ctx, state.config.numDecks, rng);
    out.push({ hands: w.slice(0, info.numPlayers), kitty: w[info.numPlayers]! });
  }
  return out;
}

function v35WorldState(state: GameState, info: V35Info, world: Card[][]): GameState {
  const hand = state.currentHand!;
  const hands: Record<Seat, ReadonlyArray<Card>> = {};
  for (let s = 0; s < info.numPlayers; s++) {
    hands[s] = s === info.seat ? (hand.hands[s] ?? []) : world[s]!;
  }
  const kitty = info.kittyUnknown > 0 ? world[info.numPlayers]! : hand.kitty;
  return { ...state, currentHand: { ...hand, hands, kitty } };
}

// ---- smart-v35: rollouts ------------------------------------------------

// v1's move for whoever is to play, made legal if v1 got a follow wrong
// (it predates the order-independent follow obligations). Never counted
// as a bot repair: rollouts are part of how v35 chooses, not moves.
function v35RolloutMove(s: GameState, seat: Seat): ReadonlyArray<Card> {
  const hand = s.currentHand!;
  const ctx: TrumpContext = { trumpRank: hand.trumpRank!, trumpSuit: hand.trumpSuit };
  const n = s.config.numDecks;
  const myCards = hand.hands[seat] ?? [];
  const trick = hand.currentTrick;
  const a =
    trick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(s, seat, myCards, trick, ctx, n);
  return a.kind === 'play_cards' ? a.cards : [];
}

function v35Canonical(s: GameState, seat: Seat): ReadonlyArray<Card> {
  const hand = s.currentHand!;
  const ctx: TrumpContext = { trumpRank: hand.trumpRank!, trumpSuit: hand.trumpSuit };
  const n = s.config.numDecks;
  const myCards = hand.hands[seat] ?? [];
  const trick = hand.currentTrick;
  if (trick === null || trick.plays.length === 0) {
    const sorted = [...myCards].sort((a, b) => compareCards(a, b, ctx));
    return [sorted[0]!];
  }
  const leadCards = trick.plays[0]!.cards;
  const leadClass = classifyCombo(leadCards, ctx, n);
  let parts: ReadonlyArray<ClassifiedCombo> = [];
  if (leadClass.ok) parts = [leadClass.combo];
  else {
    const d = decomposeThrow(leadCards, ctx, n);
    if (d.ok) parts = d.throw.components;
  }
  const ledSuit = leadClass.ok ? leadClass.combo.effectiveSuit : effectiveSuit(leadCards[0]!, ctx);
  return canonicalFollow(parts, leadCards.length, ledSuit, myCards, ctx, n);
}

// smart-v3's move: a two-trick lookahead that reads every hand of the
// world it is given -- inside a sampled world, the world's hands.
function v35LookaheadMove(s: GameState, seat: Seat): ReadonlyArray<Card> {
  const hand = s.currentHand!;
  const ctx: TrumpContext = { trumpRank: hand.trumpRank!, trumpSuit: hand.trumpSuit };
  const a = smartV3Search(s, seat, hand.hands[seat] ?? [], hand.currentTrick, ctx, s.config.numDecks);
  return a.kind === 'play_cards' ? a.cards : [];
}

// Plays `s` to the end of the hand: the first `lookaheadTricks` tricks
// (counting the one in progress) with smart-v3 at every seat, the rest
// with v1. Returns the final attacker total (kitty bonus included) and
// the cost in v1-play units.
function v35Rollout(
  s0: GameState,
  lookaheadTricks: number,
  lookaheadCost: number,
): { attackerPoints: number; plays: number } {
  let s = s0;
  let plays = 0;
  const startTricks = s0.currentHand?.tricks.length ?? 0;
  for (let guard = 0; guard < 1000; guard++) {
    if (s.phase === 'trick_review') {
      const r = applyEvent(s, { kind: 'advance_trick' });
      if (!r.ok) break;
      s = r.state;
      continue;
    }
    if (s.phase !== 'play') break;
    const seat = nextToPlay(s);
    if (seat === null) break;
    const lookahead = s.currentHand!.tricks.length - startTricks < lookaheadTricks;
    if (lookahead) plays += lookaheadCost - 1;
    const move = lookahead ? v35LookaheadMove(s, seat) : v35RolloutMove(s, seat);
    let r = applyEvent(s, { kind: 'play_cards', seat, cards: move });
    if (!r.ok) r = applyEvent(s, { kind: 'play_cards', seat, cards: v35Canonical(s, seat) });
    if (!r.ok) break;
    s = r.state;
    plays++;
  }
  return { attackerPoints: s.currentHand?.attackerPoints ?? 0, plays };
}

function v35Utility(attackerPoints: number, iAttack: boolean, p: SmartV35Params): number {
  const res = computeHandResult(attackerPoints);
  const iWin = (res.winner === 'attackers') === iAttack;
  return (
    (iAttack ? attackerPoints : -attackerPoints) +
    p.winWeight * (iWin ? 1 : -1) +
    p.levelWeight * (iWin ? res.levelDelta : -res.levelDelta)
  );
}

// ---- smart-v35: the search ----------------------------------------------

function smartV35Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  ctx: TrumpContext,
  n: number,
  params: SmartV35Params,
): BotAction {
  const candidates = smartV35Candidates(state, seat, myCards, ctx, n);
  if (candidates.length === 0) {
    const hand = state.currentHand!;
    const fallback =
      hand.currentTrick === null
        ? smartLead(myCards, ctx, n)
        : smartFollow(state, seat, myCards, hand.currentTrick, ctx, n);
    return fallback;
  }
  if (candidates.length === 1) return { kind: 'play_cards', cards: candidates[0]! };

  const hand = state.currentHand!;
  const iAttack = teamOf(state, seat) !== teamOf(state, hand.landlord!);
  const info = v35PublicInfo(state, seat, ctx);
  const rng = mulberry32(info.seed);
  const worlds: GameState[] = [];
  const worldAt = (i: number): GameState => {
    while (worlds.length <= i) worlds.push(v35WorldState(state, info, v35DealWorld(info, ctx, n, rng)));
    return worlds[i]!;
  };

  const sum = new Float64Array(candidates.length);
  const cnt = new Int32Array(candidates.length);
  const dead = new Uint8Array(candidates.length);
  let alive = candidates.map((_, i) => i);
  let spent = 0;
  let nextWorld = 0;

  const scoreOn = (ci: number, wi: number): void => {
    const w = worldAt(wi);
    const r0 = applyEvent(w, { kind: 'play_cards', seat, cards: candidates[ci]! });
    if (!r0.ok) {
      // Not playable in this world (cannot happen for a legal follow; a
      // throw from public information is safe in every world).
      dead[ci] = 1;
      return;
    }
    const { attackerPoints, plays } = v35Rollout(r0.state, params.lookaheadTricks, params.lookaheadCost);
    spent += plays + 1;
    sum[ci] = sum[ci]! + v35Utility(attackerPoints, iAttack, params);
    cnt[ci] = cnt[ci]! + 1;
  };

  // Sequential halving: each round spends an equal share of the budget,
  // evaluating every surviving candidate on the same new worlds, then
  // keeps the better half. The first round is at least `minWorlds` deep.
  const rounds = Math.max(1, Math.ceil(Math.log2(alive.length)));
  for (let round = 0; round < rounds && alive.length > 1; round++) {
    const share = (params.budget - spent) / (rounds - round);
    const roundStart = spent;
    let worldsThisRound = 0;
    while (nextWorld < params.maxWorlds) {
      const wi = nextWorld++;
      for (const ci of alive) if (!dead[ci]) scoreOn(ci, wi);
      worldsThisRound++;
      if (round === 0 && worldsThisRound < params.minWorlds) continue;
      if (spent - roundStart >= share) break;
    }
    alive = alive.filter((ci) => !dead[ci] && cnt[ci]! > 0);
    if (alive.length <= 1) break;
    if (round === rounds - 1 || nextWorld >= params.maxWorlds) break;
    alive.sort((a, b) => sum[b]! / cnt[b]! - sum[a]! / cnt[a]! || a - b);
    alive = alive.slice(0, Math.max(2, Math.ceil(alive.length / 2)));
  }

  let best = alive[0] ?? 0;
  let bestMean = -Infinity;
  for (const ci of alive) {
    if (cnt[ci]! === 0) continue;
    const m = sum[ci]! / cnt[ci]!;
    if (m > bestMean + 1e-9) {
      bestMean = m;
      best = ci;
    }
  }
  return { kind: 'play_cards', cards: candidates[best]! };
}

// =========================================================================
// Strategy: smart-v36
// =========================================================================
//
// smart-v35's search with a stronger player inside its rollouts, and
// four times its budget. Evaluation only, like v35: not in
// VISIBLE_BOT_TYPES, LADDER or cluster.py's default FAIR, so nothing
// trains against it or is tuned to it by accident.
//
// v35's rollouts play every seat with v1 (`smart`), which knows its own
// hand and the trick in front of it and nothing else. A search is only as
// good as the play it imagines after each candidate. The rollout player
// here (`v36PolicyMove`) counts cards from public play -- which copies of
// each card are still out, and which suits each seat has shown void --
// and differs from v1 where that was measured to pay (on its own against
// v1, duplicate deals, research/scripts/v36dev):
//
// - Void in a single's suit with an opponent winning, it ruffs with its
//   smallest trump that beats, whatever the trick holds (v1 ruffs only
//   tricks worth 10, or 5 in the last seat); void in a pair's or
//   tractor's suit, it ruffs with a trump pair or tractor that beats.
// - It gives points to a winning partner only when no opponent still to
//   play is likely (a 0.35 chance, the unseen cards dealt at random) to
//   overtake; otherwise it plays low, or takes the trick itself with a
//   card that is safe when the trick is worth 10.
// - It leads a pair or single no unseen card can beat, in a suit no
//   opponent has shown void in, before falling back on v1's lead.
// - It throws away the lowest non-point card of its shortest plain suit,
//   sparing pairs.
//
// Alone it beats v1 by about 10 points a deal. Ideas measured and dropped:
// drawing trumps with the top trump, leading into a partner's void, a low
// lead from the shortest suit, holding back for a sure winner when an
// opponent leads (v1's smallest card that beats is better), ruffing only
// with sure winners.
//
// It reads nothing a player at the table could not, so it plays the same
// whether it is a rollout seat inside a sampled world or the bot itself
// (packages/engine/test/smart-v36.test.ts re-deals the hidden cards).
//
// Search, worlds, candidates and declaring are v35's, with the rollout
// player's own move as the first candidate; the burial is v35's choice,
// its playouts by the same player. Also measured and dropped: choosing
// the declaration by playouts, and six more burials in the choice (no
// change either way); searching the true deal instead of sampled worlds
// -- an upper bound on what reading the opponents' cards could add --
// was worth about 5 points a deal over sampled worlds.

type SmartV36Params = SmartV35Params & {
  // Rollout player: 'v1' as smart-v35, or 'plus' (below).
  readonly rollout: 'v1' | 'plus';
  // false plays the rollout player's own move without searching (to
  // measure the player alone).
  readonly search: boolean;
};

// v35's knobs but the budget and lookahead. Measured on 1024 duplicate
// deals against smart-v35 (seed 20261129, random pre-play, paired): the
// rollout player alone, at v35's budget, +2.1 points a deal; twice the
// budget +1.6 to +1.8 more and four times about +4.7 -- the extra going
// to the first tricks, whose long rollouts left v35 a handful of worlds
// per candidate (holding the world cap at 48 kept most of the gain at a
// fraction of the cost); smart-v3 for each rollout's first trick (v35's
// lookahead) bought nothing once the rollout player was better than v1,
// so its share of the budget buys worlds instead.
const SMART_V36_PARAMS: SmartV36Params = {
  ...SMART_V35_PARAMS,
  budget: 48000,
  maxWorlds: 192,
  lookaheadTricks: 0,
  rollout: 'plus',
  search: true,
};

// Experiment hook for research scripts: a v36 with some knobs changed.
export function makeSmartV36Agent(
  overrides: Partial<SmartV36Params> = {},
): (state: GameState, seat: Seat) => BotAction {
  const params = { ...SMART_V36_PARAMS, ...overrides };
  return (state, seat) => pickSmartV36(state, seat, params);
}

// Research only: what the registered 'smart-v36' plays with in this
// process, so that a development match's declarations and burials (made
// through the bot type) use the same knobs as its play. Never called by
// the game server or the evaluators.
let smartV36Active: SmartV36Params = SMART_V36_PARAMS;
export function configureSmartV36ForResearch(overrides: Partial<SmartV36Params>): void {
  smartV36Active = { ...SMART_V36_PARAMS, ...overrides };
}

function pickSmartV36(
  state: GameState,
  seat: Seat,
  params: SmartV36Params = smartV36Active,
): BotAction {
  const hand = state.currentHand;
  if (hand === null) return { kind: 'wait' };
  const myCards = hand.hands[seat] ?? [];

  if (state.phase === 'declare_lockout' || state.phase === 'declare_open') {
    if (state.phase === 'declare_open' && hand.landlord === seat) {
      return { kind: 'pick_up_kitty' };
    }
    return smartDeclare(state, seat, myCards, hand);
  }
  if (state.phase === 'kitty_replace') {
    if (hand.landlord !== seat) return { kind: 'wait' };
    if (hand.trumpRank === null) return { kind: 'wait' };
    return smartBuryV36(state, hand, myCards, params);
  }
  if (state.phase !== 'play') return { kind: 'wait' };
  if (hand.trumpRank === null || hand.landlord === null) return { kind: 'wait' };
  if (turnSeat(state) !== seat) return { kind: 'wait' };

  const ctx: TrumpContext = {
    trumpRank: hand.trumpRank,
    trumpSuit: hand.trumpSuit,
  };
  if (!params.search) {
    const tr = v36TrackFrom(hand, v36Ctx(ctx), state.config.numPlayers);
    const cards = v36PolicyMove(state, seat, tr);
    const ok = applyEvent(state, { kind: 'play_cards', seat, cards }).ok;
    return { kind: 'play_cards', cards: ok ? cards : v35Canonical(state, seat) };
  }
  return smartV36Search(state, seat, myCards, ctx, state.config.numDecks, params);
}

// ---- smart-v36: cards as slots -------------------------------------------

// 52 standard cards (suit-major, NATURAL_RANKS order) and the two jokers.
const V36_SUIT_INDEX: Readonly<Record<Suit, number>> = {
  spades: 0,
  hearts: 1,
  diamonds: 2,
  clubs: 3,
};
const V36_TRUMP = 4;
const V36_SLOTS = 54;

function v36Slot(c: Card): number {
  if (c.kind === 'joker') return c.rank === 'small' ? 52 : 53;
  return V36_SUIT_INDEX[c.suit] * 13 + naturalRankIndex(c.rank);
}

const V36_SLOT_CARDS: ReadonlyArray<Card> = (() => {
  const out: Card[] = [];
  for (const suit of ['spades', 'hearts', 'diamonds', 'clubs'] as const) {
    for (const rank of NATURAL_RANKS) out.push({ kind: 'standard', suit, rank, deckId: 0 });
  }
  out.push({ kind: 'joker', rank: 'small', deckId: 0 }, { kind: 'joker', rank: 'big', deckId: 0 });
  return out;
})();

// Per trump context: each slot's effective suit (4 = trump) and strength
// within it (equal strength: the first played wins), and the slots of
// each effective suit in ascending strength.
type V36Ctx = {
  readonly suit: Uint8Array;
  readonly strength: Int16Array;
  readonly slotsOf: ReadonlyArray<ReadonlyArray<number>>;
};

const V36_CTX_CACHE = new Map<string, V36Ctx>();

function v36Ctx(ctx: TrumpContext): V36Ctx {
  const key = `${ctx.trumpRank}|${ctx.trumpSuit ?? '-'}`;
  const hit = V36_CTX_CACHE.get(key);
  if (hit !== undefined) return hit;
  const suit = new Uint8Array(V36_SLOTS);
  const strength = new Int16Array(V36_SLOTS);
  const lists: number[][] = [[], [], [], [], []];
  for (let i = 0; i < V36_SLOTS; i++) {
    const c = V36_SLOT_CARDS[i]!;
    const es = effectiveSuit(c, ctx);
    const si = es === 'trump' ? V36_TRUMP : V36_SUIT_INDEX[es];
    suit[i] = si;
    if (si === V36_TRUMP) {
      const tier = trumpTier(c, ctx);
      strength[i] = tier * 16 + (tier === 1 && c.kind === 'standard' ? naturalRankIndex(c.rank) : 0);
    } else {
      strength[i] = c.kind === 'standard' ? naturalRankIndex(c.rank) : 0;
    }
    lists[si]!.push(i);
  }
  for (const l of lists) l.sort((a, b) => strength[a]! - strength[b]!);
  const t: V36Ctx = { suit, strength, slotsOf: lists };
  V36_CTX_CACHE.set(key, t);
  return t;
}

// ---- smart-v36: what the table has seen ----------------------------------

// Copies of each slot played so far (the trick in progress included), and
// per seat a bitmask of effective suits it has shown void in.
type V36Track = {
  readonly played: Int8Array;
  readonly voids: Uint8Array;
};

// One play, `ledSuit` the effective suit led (-1 when this play leads).
function v36Note(tr: V36Track, tc: V36Ctx, ledSuit: number, seat: Seat, cards: ReadonlyArray<Card>): void {
  let off = false;
  for (const c of cards) {
    const sl = v36Slot(c);
    tr.played[sl] = tr.played[sl]! + 1;
    if (ledSuit >= 0 && tc.suit[sl] !== ledSuit) off = true;
  }
  if (off) tr.voids[seat] = tr.voids[seat]! | (1 << ledSuit);
}

function v36NotePlays(tr: V36Track, tc: V36Ctx, plays: ReadonlyArray<TrickPlay>): void {
  if (plays.length === 0) return;
  const led = tc.suit[v36Slot(plays[0]!.cards[0]!)]!;
  for (let i = 0; i < plays.length; i++) {
    v36Note(tr, tc, i === 0 ? -1 : led, plays[i]!.seat, plays[i]!.cards);
  }
}

function v36TrackFrom(hand: HandState, tc: V36Ctx, numPlayers: number): V36Track {
  const tr: V36Track = { played: new Int8Array(V36_SLOTS), voids: new Uint8Array(numPlayers) };
  for (const t of hand.tricks) v36NotePlays(tr, tc, t.plays);
  if (hand.currentTrick !== null) v36NotePlays(tr, tc, hand.currentTrick.plays);
  return tr;
}

function v36TrackCopy(t: V36Track): V36Track {
  return { played: t.played.slice(), voids: t.voids.slice() };
}

// ---- smart-v36: the rollout player ---------------------------------------

type V36View = {
  readonly s: GameState;
  readonly seat: Seat;
  readonly myCards: ReadonlyArray<Card>;
  readonly ctx: TrumpContext;
  readonly tc: V36Ctx;
  readonly n: number;
  readonly tr: V36Track;
  // This seat's own copies of each slot.
  readonly mine: Int8Array;
};

// Copies of `slot` this seat has not seen: in another hand or the kitty.
function v36Unseen(v: V36View, slot: number): number {
  return v.n - v.tr.played[slot]! - v.mine[slot]!;
}

function v36IsVoid(v: V36View, seat: Seat, si: number): boolean {
  return (v.tr.voids[seat]! & (1 << si)) !== 0;
}

// Whether `k` unseen copies of some card stronger than `slot` in its
// effective suit may be out there.
function v36UnseenAbove(v: V36View, slot: number, k: number): boolean {
  const list = v.tc.slotsOf[v.tc.suit[slot]!]!;
  const st = v.tc.strength[slot]!;
  for (let i = list.length - 1; i >= 0; i--) {
    const x = list[i]!;
    if (v.tc.strength[x]! <= st) break;
    if (v36Unseen(v, x) >= k) return true;
  }
  return false;
}

function v36UnseenIn(v: V36View, si: number): number {
  let t = 0;
  for (const x of v.tc.slotsOf[si]!) t += v36Unseen(v, x);
  return t;
}

function v36HasUnseenTrump(v: V36View, k: number): boolean {
  for (const x of v.tc.slotsOf[V36_TRUMP]!) if (v36Unseen(v, x) >= k) return true;
  return false;
}

// Whether `opp` might beat a single (k = 1) or a pair (k = 2) whose card
// is `slot`, judged from public play. An opponent not shown void is
// assumed to follow suit.
function v36CanBeat(v: V36View, opp: Seat, slot: number, k: number): boolean {
  const si = v.tc.suit[slot]!;
  if (!v36IsVoid(v, opp, si)) return v36UnseenAbove(v, slot, k);
  if (si === V36_TRUMP || v36IsVoid(v, opp, V36_TRUMP)) return false;
  return v36HasUnseenTrump(v, k);
}

// The chance that `opp` beats a single (k = 1) or pair (k = 2) whose card
// is `slot`: the unseen cards dealt at random, `opp` holding its share of
// them (its hand over every unseen card, the kitty's included).
function v36PBeat(v: V36View, opp: Seat, slot: number, k: number): number {
  const si = v.tc.suit[slot]!;
  let total = 0;
  for (let x = 0; x < V36_SLOTS; x++) total += v36Unseen(v, x);
  if (total <= 0) return 0;
  const h = Math.min(1, (v.s.currentHand!.hands[opp] ?? []).length / total);
  const pHold = (count: number): number => {
    if (count <= 0) return 0;
    if (k === 1) return 1 - Math.pow(1 - h, count);
    return h * h; // both copies of one card
  };
  let miss = 1;
  const above = (list: ReadonlyArray<number>, st: number): void => {
    let singles = 0;
    for (const x of list) {
      if (v.tc.strength[x]! <= st) continue;
      const u = v36Unseen(v, x);
      if (k === 1) singles += u;
      else if (u >= 2) miss *= 1 - pHold(2);
    }
    if (k === 1) miss *= 1 - pHold(singles);
  };
  if (!v36IsVoid(v, opp, si)) {
    above(v.tc.slotsOf[si]!, v.tc.strength[slot]!);
    return 1 - miss;
  }
  if (si === V36_TRUMP || v36IsVoid(v, opp, V36_TRUMP)) return 0;
  above(v.tc.slotsOf[V36_TRUMP]!, -1);
  return 1 - miss;
}

function v36Threat(v: V36View, opps: ReadonlyArray<Seat>, slot: number, k: number): number {
  let miss = 1;
  for (const o of opps) miss *= 1 - v36PBeat(v, o, slot, k);
  return 1 - miss;
}

// A trick (or a card) counts as safe when no opponent still to play beats
// it with probability V36_SAFE or more.
const V36_SAFE = 0.35;

// A single card `c` beats a single whose card is `best`.
function v36SingleBeats(tc: V36Ctx, c: Card, best: Card): boolean {
  const a = v36Slot(c);
  const b = v36Slot(best);
  if (tc.suit[a] === tc.suit[b]) return tc.strength[a]! > tc.strength[b]!;
  return tc.suit[a] === V36_TRUMP;
}

function v36Sorted(v: V36View, cards: ReadonlyArray<Card>): Card[] {
  return [...cards].sort((a, b) => compareCards(a, b, v.ctx));
}

// The lowest card with no points, else the lowest.
function v36LowNonPoint(sorted: ReadonlyArray<Card>): Card {
  return sorted.find((c) => pointsForCard(c) === 0) ?? sorted[0]!;
}

// The card with the most points, the lowest such; null with none.
function v36MostPoints(sorted: ReadonlyArray<Card>): Card | null {
  let best: Card | null = null;
  for (const c of sorted) {
    if (pointsForCard(c) > 0 && (best === null || pointsForCard(c) > pointsForCard(best))) best = c;
  }
  return best;
}

// A card to throw away when void in the led suit and not giving points:
// the lowest non-point plain card of the shortest plain suit, sparing
// pairs; then 5s before 10s and Ks; the lowest trump last.
function v36Discard(v: V36View): Card {
  const len = [0, 0, 0, 0, 0];
  for (const c of v.myCards) len[v.tc.suit[v36Slot(c)]!]! += 1;
  let best: Card | null = null;
  let bestKey = Infinity;
  for (const c of v.myCards) {
    const sl = v36Slot(c);
    const si = v.tc.suit[sl]!;
    if (si === V36_TRUMP) continue;
    const key =
      pointsForCard(c) * 10000 +
      (v.mine[sl]! >= 2 ? 1000 : 0) +
      len[si]! * 20 +
      v.tc.strength[sl]!;
    if (key < bestKey) {
      bestKey = key;
      best = c;
    }
  }
  if (best !== null) return best;
  return v36Sorted(v, v.myCards)[0]!;
}

// Points to give a partner whose trick is safe, from plain suits: the most
// points, from the shortest suit. Null with none.
function v36PlainPoints(v: V36View): Card | null {
  const len = [0, 0, 0, 0, 0];
  for (const c of v.myCards) len[v.tc.suit[v36Slot(c)]!]! += 1;
  let best: Card | null = null;
  let bestKey = -Infinity;
  for (const c of v.myCards) {
    const sl = v36Slot(c);
    const si = v.tc.suit[sl]!;
    if (si === V36_TRUMP || pointsForCard(c) === 0) continue;
    const key = pointsForCard(c) * 1000 - len[si]! * 20 - v.tc.strength[sl]!;
    if (key > bestKey) {
      bestKey = key;
      best = c;
    }
  }
  return best;
}

function v36PolicyMove(s: GameState, seat: Seat, tr: V36Track): ReadonlyArray<Card> {
  const hand = s.currentHand!;
  const ctx: TrumpContext = { trumpRank: hand.trumpRank!, trumpSuit: hand.trumpSuit };
  const myCards = hand.hands[seat] ?? [];
  if (myCards.length === 0) return [];
  const mine = new Int8Array(V36_SLOTS);
  for (const c of myCards) {
    const sl = v36Slot(c);
    mine[sl] = mine[sl]! + 1;
  }
  const v: V36View = { s, seat, myCards, ctx, tc: v36Ctx(ctx), n: s.config.numDecks, tr, mine };
  const trick = hand.currentTrick;
  if (trick === null || trick.plays.length === 0) return v36Lead(v);
  return v36Follow(v, trick);
}

function v36Lead(v: V36View): ReadonlyArray<Card> {
  const { s, seat, myCards, ctx, tc, n } = v;
  const P = s.config.numPlayers;
  const myTeam = teamOf(s, seat);
  const opps: Seat[] = [];
  const partners: Seat[] = [];
  for (let x = 0; x < P; x++) {
    if (x === seat) continue;
    (teamOf(s, x) === myTeam ? partners : opps).push(x);
  }
  const unseenTrumps = v36UnseenIn(v, V36_TRUMP);
  const ruffRisk = (si: number): boolean =>
    si !== V36_TRUMP &&
    unseenTrumps > 0 &&
    opps.some((o) => v36IsVoid(v, o, si) && !v36IsVoid(v, o, V36_TRUMP));
  const bySuit: Card[][] = [[], [], [], [], []];
  for (const c of v36Sorted(v, myCards)) bySuit[tc.suit[v36Slot(c)]!]!.push(c);
  const siOf = (c: Card): number => tc.suit[v36Slot(c)]!;

  // 1. A plain-suit tractor, as v1 leads first, unless it can be ruffed.
  const tractors = findTractors(myCards, ctx, n).filter(
    (t) => siOf(t.cards[0]!) !== V36_TRUMP && !ruffRisk(siOf(t.cards[0]!)),
  );
  if (tractors.length > 0) {
    const best = tractors.reduce((a, b) => {
      if (b.length !== a.length) return b.length > a.length ? b : a;
      return compareCards(b.cards[b.cards.length - 1]!, a.cards[a.cards.length - 1]!, ctx) > 0 ? b : a;
    });
    return [...best.cards];
  }

  // 2. A plain pair nobody can beat, in a suit no opponent can ruff: the
  // one with the most points, then the highest.
  const pairs = findNKinds(myCards, n);
  let topPair: ReadonlyArray<Card> | null = null;
  let topPairKey = -Infinity;
  for (const p of pairs) {
    const sl = v36Slot(p.cards[0]!);
    const si = tc.suit[sl]!;
    if (si === V36_TRUMP || ruffRisk(si)) continue;
    if (v36UnseenAbove(v, sl, 2)) continue;
    const key = pointsForCard(p.cards[0]!) * 100 + tc.strength[sl]!;
    if (key > topPairKey) {
      topPairKey = key;
      topPair = p.cards;
    }
  }
  if (topPair !== null) return [...topPair];

  // 3. A plain single nobody can beat, in a suit no opponent has shown
  // void in and enough of it out that both opponents can likely follow:
  // from the suit with the most cards still out.
  let topSingle: Card | null = null;
  let topSingleOut = -1;
  for (let si = 0; si < V36_TRUMP; si++) {
    const list = bySuit[si]!;
    if (list.length === 0 || ruffRisk(si)) continue;
    const c = list[list.length - 1]!;
    if (v36UnseenAbove(v, v36Slot(c), 1)) continue;
    const out = v36UnseenIn(v, si);
    if (out < 2 && unseenTrumps > 0) continue;
    if (out > topSingleOut) {
      topSingleOut = out;
      topSingle = c;
    }
  }
  if (topSingle !== null) return [topSingle];

  // 4. Otherwise v1's lead: plain tractors, ace pairs and aces, high
  // pairs, then the lowest non-point card. (Measured on the player alone:
  // drawing trumps with the top trump, leading into a partner's shown
  // void, and a low lead from the shortest suit in place of v1's, each
  // lost points.)
  const a = smartLead(myCards, ctx, n);
  return a.kind === 'play_cards' ? a.cards : [];
}

function v36Follow(v: V36View, trick: ActiveTrick): ReadonlyArray<Card> {
  const { s, seat, myCards, ctx, tc, n } = v;
  const P = s.config.numPlayers;
  const lead = trick.plays[0]!;
  const leadCls = classifyCombo(lead.cards, ctx, n);
  const ledSuit = leadCls.ok ? leadCls.combo.effectiveSuit : effectiveSuit(lead.cards[0]!, ctx);

  let winnerSeat: Seat = lead.seat;
  let best: ClassifiedCombo | null = leadCls.ok ? leadCls.combo : null;
  for (let i = 1; i < trick.plays.length; i++) {
    const p = trick.plays[i]!;
    const cls = classifyCombo(p.cards, ctx, n);
    if (cls.ok && best && comboBeats(cls.combo, best) > 0) {
      winnerSeat = p.seat;
      best = cls.combo;
    }
  }
  const myTeam = teamOf(s, seat);
  const partnerWinning = teamOf(s, winnerSeat) === myTeam;
  const trickPoints = sumPoints(trick.plays.flatMap((p) => [...p.cards]));
  const isLast = trick.plays.length === P - 1;
  const oppsAfter: Seat[] = [];
  for (let k = trick.plays.length + 1; k < P; k++) {
    const x = (trick.leader + k) % P;
    if (teamOf(s, x) !== myTeam) oppsAfter.push(x);
  }
  // The best combo's card and size, for single and pair winners.
  const bestSlot = best === null ? -1 : v36Slot(best.kind === 'single' ? best.card : best.cards[0]!);
  const bestK = best === null ? 0 : best.kind === 'single' ? 1 : best.kind === 'nkind' && best.n === 2 ? 2 : 0;
  // No opponent still to play can take the trick from its winner (other
  // shapes than singles and pairs are taken as safe).
  const safeNow = bestK === 0 || v36Threat(v, oppsAfter, bestSlot, bestK) < V36_SAFE;
  const partnerSafe = partnerWinning && safeNow;
  const myInLed = myCards.filter((c) => effectiveSuit(c, ctx) === ledSuit);

  if (!(leadCls.ok && leadCls.combo.kind === 'single')) {
    return v36FollowMulti(v, trick, leadCls, ledSuit, myInLed, partnerWinning, partnerSafe,
      best, trickPoints, isLast, oppsAfter);
  }
  const bestCard = best!.kind === 'single' ? best!.card : lead.cards[0]!;
  // A single `c` that wins now and that no opponent still to play can beat.
  const holds = (c: Card): boolean =>
    v36SingleBeats(tc, c, bestCard) && v36Threat(v, oppsAfter, v36Slot(c), 1) < V36_SAFE;

  if (myInLed.length > 0) {
    const led = v36Sorted(v, myInLed);
    if (partnerWinning) {
      if (partnerSafe) return [v36MostPoints(led) ?? led[0]!];
      // The partner may be overtaken: take the trick safely if it is worth it.
      const sure = led.find(holds);
      if (sure !== undefined && trickPoints + pointsForCard(sure) >= 10) return [sure];
      return [v36LowNonPoint(led)];
    }
    // An opponent winning: v1's smallest card that beats. (Measured on the
    // player alone against v1: holding back for a sure winner, or playing
    // low when none is sure, both lost points.)
    const beaters = led.filter((c) => v36SingleBeats(tc, c, bestCard));
    if (beaters.length === 0) return [v36LowNonPoint(led)];
    return [beaters[0]!];
  }

  // Void in the led suit.
  const trumps = v36Sorted(v, myCards.filter((c) => tc.suit[v36Slot(c)] === V36_TRUMP));
  const ruffs = trumps.filter((c) => v36SingleBeats(tc, c, bestCard));
  if (partnerWinning) return [(partnerSafe ? v36PlainPoints(v) : null) ?? v36Discard(v)];
  // An opponent winning: ruff with the smallest trump that beats, whatever
  // the trick holds. (Measured on the player alone against v1: ruffing
  // only sure winners or only tricks worth 10 lost 4.4 points a deal, and
  // skipping tricks worth nothing another 1.4.)
  if (ruffs.length > 0) return [ruffs[0]!];
  return [v36Discard(v)];
}

// Pair, tractor and throw leads: v1's way (smartFollow), except that
// points go to a partner only when its trick is safe, and a pair dumped
// on a safe partner is the one with the most points.
function v36FollowMulti(
  v: V36View,
  trick: ActiveTrick,
  leadCls: ReturnType<typeof classifyCombo>,
  ledSuit: EffectiveSuit,
  myInLed: ReadonlyArray<Card>,
  partnerWinning: boolean,
  partnerSafe: boolean,
  best: ClassifiedCombo | null,
  trickPoints: number,
  isLast: boolean,
  oppsAfter: ReadonlyArray<Seat>,
): ReadonlyArray<Card> {
  const { s, myCards, ctx, n } = v;
  const leadCount = trick.plays[0]!.cards.length;
  const generic = (): ReadonlyArray<Card> => {
    const a = buildGenericFollow(s, myCards, myInLed, leadCount, ledSuit, ctx, n, partnerSafe,
      trickPoints, isLast, best);
    return a.kind === 'play_cards' ? a.cards : [];
  };
  // Void in a led pair or tractor's suit, an opponent winning: ruff with
  // the smallest trump pair or tractor of the shape that beats.
  if (
    myInLed.length === 0 &&
    !partnerWinning &&
    best !== null &&
    leadCls.ok &&
    ledSuit !== 'trump' &&
    (leadCls.combo.kind === 'tractor' || (leadCls.combo.kind === 'nkind' && leadCls.combo.n === 2))
  ) {
    const myTrumps = myCards.filter((c) => effectiveSuit(c, ctx) === 'trump');
    const shapes: ReadonlyArray<ReadonlyArray<Card>> =
      leadCls.combo.kind === 'tractor'
        ? findTractors(myTrumps, ctx, n)
            .filter((t) => leadCls.combo.kind === 'tractor' && t.length === leadCls.combo.length)
            .map((t) => t.cards)
        : findNKinds(myTrumps, n).map((q) => q.cards);
    const sorted = [...shapes].sort((a, b) => compareCards(a[a.length - 1]!, b[b.length - 1]!, ctx));
    for (const cards of sorted) {
      const cls = classifyCombo(cards, ctx, n);
      if (cls.ok && comboBeats(cls.combo, best) > 0) return [...cards];
    }
  }
  if (leadCls.ok && leadCls.combo.kind === 'tractor') {
    const k = leadCls.combo.length;
    const matching = findTractors(myInLed, ctx, n).filter((t) => t.length === k);
    if (matching.length === 0) return generic();
    matching.sort((a, b) => compareCards(a.cards[a.cards.length - 1]!, b.cards[b.cards.length - 1]!, ctx));
    if (!partnerWinning && best) {
      for (const t of matching) {
        const cls = classifyCombo(t.cards, ctx, n);
        if (cls.ok && comboBeats(cls.combo, best) > 0) return [...t.cards];
      }
    }
    return [...matching[0]!.cards];
  }
  if (leadCls.ok && leadCls.combo.kind === 'nkind' && leadCls.combo.n === 2) {
    const pairs = findNKinds(myInLed, n);
    if (pairs.length === 0) return generic();
    pairs.sort((a, b) => compareCards(a.cards[0]!, b.cards[0]!, ctx));
    if (!partnerWinning && best) {
      for (const p of pairs) {
        const cls = classifyCombo(p.cards, ctx, n);
        if (!cls.ok || comboBeats(cls.combo, best) <= 0) continue;
        const sl = v36Slot(p.cards[0]!);
        if (isLast || trickPoints >= 10 || oppsAfter.every((o) => !v36CanBeat(v, o, sl, 2))) {
          return [...p.cards];
        }
        break;
      }
    }
    if (partnerSafe) {
      let most = pairs[0]!;
      for (const p of pairs) if (pointsForCard(p.cards[0]!) > pointsForCard(most.cards[0]!)) most = p;
      return [...most.cards];
    }
    return [...(pairs.find((p) => pointsForCard(p.cards[0]!) === 0) ?? pairs[0]!).cards];
  }
  return generic();
}

// ---- smart-v36: rollouts -------------------------------------------------

// v35Rollout with the rollout player chosen by `params.rollout`, keeping
// the public track up to date as cards are played.
function v36Rollout(
  s0: GameState,
  tr0: V36Track,
  tc: V36Ctx,
  params: SmartV36Params,
  lookaheadTricks: number,
): { attackerPoints: number; plays: number } {
  let s = s0;
  const tr = v36TrackCopy(tr0);
  let plays = 0;
  const startTricks = s0.currentHand?.tricks.length ?? 0;
  for (let guard = 0; guard < 1000; guard++) {
    if (s.phase === 'trick_review') {
      const r = applyEvent(s, { kind: 'advance_trick' });
      if (!r.ok) break;
      s = r.state;
      continue;
    }
    if (s.phase !== 'play') break;
    const seat = nextToPlay(s);
    if (seat === null) break;
    const hand = s.currentHand!;
    const lookahead = hand.tricks.length - startTricks < lookaheadTricks;
    if (lookahead) plays += params.lookaheadCost - 1;
    let cards = lookahead
      ? v35LookaheadMove(s, seat)
      : params.rollout === 'plus'
        ? v36PolicyMove(s, seat, tr)
        : v35RolloutMove(s, seat);
    const before = hand.currentTrick?.plays ?? [];
    let r = applyEvent(s, { kind: 'play_cards', seat, cards });
    if (!r.ok) {
      cards = v35Canonical(s, seat);
      r = applyEvent(s, { kind: 'play_cards', seat, cards });
    }
    if (!r.ok) break;
    v36Note(tr, tc, before.length > 0 ? tc.suit[v36Slot(before[0]!.cards[0]!)]! : -1, seat, cards);
    s = r.state;
    plays++;
  }
  return { attackerPoints: s.currentHand?.attackerPoints ?? 0, plays };
}

// ---- smart-v36: burial ---------------------------------------------------

// smartBuryV35 -- v34's burial or the keep-score one, whichever plays out
// better on 64 shared worlds -- its playouts by the v36 rollout player.
// (Six more keep-score weightings in the choice changed the outcome of a
// quarter of the deals and the average not at all.)
function smartBuryV36(
  state: GameState,
  hand: HandState,
  myCards: ReadonlyArray<Card>,
  params: SmartV36Params,
): BotAction {
  const plain = smartBury(state, hand, myCards);
  if (params.buryWorlds <= 0 || plain.kind !== 'replace_kitty') return plain;
  const alt = keepScoreBurial(state, hand, myCards);
  if (alt.kind !== 'replace_kitty' || candidateKeyByRank(alt.cards) === candidateKeyByRank(plain.cards)) {
    return plain;
  }
  const seat = hand.landlord!;
  const ctx: TrumpContext = { trumpRank: hand.trumpRank!, trumpSuit: hand.trumpSuit };
  const tc = v36Ctx(ctx);
  const n = state.config.numDecks;
  const starts: GameState[] = [];
  for (const b of [plain, alt]) {
    const r = applyEvent(state, { kind: 'replace_kitty', seat, cards: b.cards });
    if (!r.ok) return plain;
    starts.push(r.state);
  }
  // What the landlord cannot see is the same whichever eight it buries.
  const info = v35PublicInfo(starts[0]!, seat, ctx);
  const rng = mulberry32(info.seed ^ 0x6b17);
  const tr0: V36Track = { played: new Int8Array(V36_SLOTS), voids: new Uint8Array(state.config.numPlayers) };
  const sums = [0, 0];
  for (let w = 0; w < params.buryWorlds; w++) {
    const world = v35DealWorld(info, ctx, n, rng);
    for (let i = 0; i < starts.length; i++) {
      const { attackerPoints } = v36Rollout(v35WorldState(starts[i]!, info, world), tr0, tc, params, 0);
      sums[i] = sums[i]! + v35Utility(attackerPoints, false, params);
    }
  }
  return sums[1]! > sums[0]! ? alt : plain;
}

// ---- smart-v36: the search -----------------------------------------------

// smartV35Search with v36 rollouts, and the rollout player's own move as
// the first candidate (ties go to it).
function smartV36Search(
  state: GameState,
  seat: Seat,
  myCards: ReadonlyArray<Card>,
  ctx: TrumpContext,
  n: number,
  params: SmartV36Params,
): BotAction {
  const hand = state.currentHand!;
  const tc = v36Ctx(ctx);
  const tr0 = v36TrackFrom(hand, tc, state.config.numPlayers);
  const candidates: ReadonlyArray<Card>[] = [];
  const seen = new Set<string>();
  const consider = (cards: ReadonlyArray<Card>): void => {
    if (cards.length === 0) return;
    const key = candidateKeyByRank(cards);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(cards);
  };
  if (params.rollout === 'plus') consider(v36PolicyMove(state, seat, tr0));
  for (const c of smartV35Candidates(state, seat, myCards, ctx, n)) consider(c);
  if (candidates.length === 0) {
    return hand.currentTrick === null
      ? smartLead(myCards, ctx, n)
      : smartFollow(state, seat, myCards, hand.currentTrick, ctx, n);
  }
  if (candidates.length === 1) return { kind: 'play_cards', cards: candidates[0]! };

  const iAttack = teamOf(state, seat) !== teamOf(state, hand.landlord!);
  const info = v35PublicInfo(state, seat, ctx);
  const rng = mulberry32(info.seed);
  const worlds: GameState[] = [];
  const worldAt = (i: number): GameState => {
    while (worlds.length <= i) worlds.push(v35WorldState(state, info, v35DealWorld(info, ctx, n, rng)));
    return worlds[i]!;
  };
  const ledSuit =
    hand.currentTrick !== null && hand.currentTrick.plays.length > 0
      ? tc.suit[v36Slot(hand.currentTrick.plays[0]!.cards[0]!)]!
      : -1;

  const sum = new Float64Array(candidates.length);
  const cnt = new Int32Array(candidates.length);
  const dead = new Uint8Array(candidates.length);
  let alive = candidates.map((_, i) => i);
  let spent = 0;
  let nextWorld = 0;

  const scoreOn = (ci: number, wi: number): void => {
    const w = worldAt(wi);
    const r0 = applyEvent(w, { kind: 'play_cards', seat, cards: candidates[ci]! });
    if (!r0.ok) {
      dead[ci] = 1;
      return;
    }
    const tr = v36TrackCopy(tr0);
    v36Note(tr, tc, ledSuit, seat, candidates[ci]!);
    const { attackerPoints, plays } = v36Rollout(r0.state, tr, tc, params, params.lookaheadTricks);
    spent += plays + 1;
    sum[ci] = sum[ci]! + v35Utility(attackerPoints, iAttack, params);
    cnt[ci] = cnt[ci]! + 1;
  };

  const rounds = Math.max(1, Math.ceil(Math.log2(alive.length)));
  for (let round = 0; round < rounds && alive.length > 1; round++) {
    const share = (params.budget - spent) / (rounds - round);
    const roundStart = spent;
    let worldsThisRound = 0;
    while (nextWorld < params.maxWorlds) {
      const wi = nextWorld++;
      for (const ci of alive) if (!dead[ci]) scoreOn(ci, wi);
      worldsThisRound++;
      if (round === 0 && worldsThisRound < params.minWorlds) continue;
      if (spent - roundStart >= share) break;
    }
    alive = alive.filter((ci) => !dead[ci] && cnt[ci]! > 0);
    if (alive.length <= 1) break;
    if (round === rounds - 1 || nextWorld >= params.maxWorlds) break;
    alive.sort((a, b) => sum[b]! / cnt[b]! - sum[a]! / cnt[a]! || a - b);
    alive = alive.slice(0, Math.max(2, Math.ceil(alive.length / 2)));
  }

  let best = alive[0] ?? 0;
  let bestMean = -Infinity;
  for (const ci of alive) {
    if (cnt[ci]! === 0) continue;
    const m = sum[ci]! / cnt[ci]!;
    if (m > bestMean + 1e-9) {
      bestMean = m;
      best = ci;
    }
  }
  return { kind: 'play_cards', cards: candidates[best]! };
}
