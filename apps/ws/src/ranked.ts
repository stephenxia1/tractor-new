// Ranked mode (2026-12-17). Everyone in ranked mode is re-paired every
// round: two players to a table, one left over plays alone. Each round
// draws, at random:
//   - the trump number (both teams start the hand at that level);
//   - the landlord's seat (2026-12-18: pre-set, not the first declarer;
//     declarations only choose the trump suit);
//   - the seating: which team the humans hold and in what order;
//   - the bots. With two humans, half the time both opponents are the best
//     RL bot; otherwise every bot seat is, independently, the best RL bot
//     or one of the other ranked bots (half and half). With one human,
//     each of the three bot seats is drawn that way.
// The bots' types are hidden from the players; the hand records keep them.
//
// Duplicate pairs (2026-12-18): a lone player's table is replayed later
// with the same deal, trump number and bots, the cards swapped between the
// teams (mirrorSeats), so the luck of the cards cancels in the pair (a
// pair's average has about two thirds the variance of two separate
// hands). The replay comes at least RANKED_MIRROR_GAP of the player's
// hands later, so the first deal is not remembered.
import { NATURAL_RANKS, type BotType, type NaturalRank, type Seat } from '@tractor/engine';

// The best policy-only RL bot by the bot-against-bot baseline (2026-12-18:
// ahead of every other bot, search ones included): no search, so a ranked
// table never stalls the server's event loop.
export const RANKED_RL_BOT: BotType = 'rl-zero-main2';
// The other ranked bots, drawn uniformly: the smart heuristic bots of the
// rating baseline, (2026-12-19) three fast ones added for variety --
// swift (rules, no search), scout (light search) and main2 at training
// step 500 (same networks as the RL bot, weaker weights) -- and smart-v36,
// the strongest heuristic bot (a search bot: it thinks on the server's
// slow-lane threads, botThreads.ts, so it holds up no other table).
export const RANKED_OTHER_BOTS: ReadonlyArray<BotType> = [
  'smart-v18',
  'smart-v34',
  'smart-v35',
  'smart-v36',
  'swift',
  'scout',
  'rl-zero-main2-500',
];

// Seats by team in the default config (seatToTeam 0,2 -> A; 1,3 -> B).
const TEAM_SEATS: ReadonlyArray<readonly [Seat, Seat]> = [
  [0, 2],
  [1, 3],
];

export type RankedSeat = { kind: 'human'; clientId: string } | { kind: 'bot'; botType: BotType };

export type RankedPlan = {
  readonly level: NaturalRank;
  readonly seats: ReadonlyArray<RankedSeat>;
  // The landlord's seat, drawn with the rest (2026-12-18: pre-set, not the
  // first declarer; declarations then only choose the trump suit). A
  // duplicate keeps the seat, so the role stays with the cards.
  readonly landlord: Seat;
};

const pick = <T>(xs: ReadonlyArray<T>, rng: () => number): T => xs[Math.floor(rng() * xs.length)]!;

// One bot seat's draw: the RL bot or one of the others, half and half.
export function drawRankedBot(rng: () => number): BotType {
  return rng() < 0.5 ? RANKED_RL_BOT : pick(RANKED_OTHER_BOTS, rng);
}

export function planRankedTable(humans: ReadonlyArray<string>, rng: () => number): RankedPlan {
  if (humans.length < 1 || humans.length > 2) {
    throw new Error(`a ranked table seats one or two humans, not ${humans.length}`);
  }
  const level = pick(NATURAL_RANKS, rng);
  const team = rng() < 0.5 ? 0 : 1;
  const own = [...TEAM_SEATS[team]!];
  if (rng() < 0.5) own.reverse();
  const seats: RankedSeat[] = new Array(4);
  humans.forEach((clientId, i) => {
    seats[own[i]!] = { kind: 'human', clientId };
  });
  const bothRl = humans.length === 2 && rng() < 0.5;
  for (let s = 0; s < 4; s++) {
    if (seats[s] !== undefined) continue;
    seats[s] = { kind: 'bot', botType: bothRl ? RANKED_RL_BOT : drawRankedBot(rng) };
  }
  const landlord = Math.floor(rng() * 4) as Seat;
  return { level, seats, landlord };
}

// The duplicate of a table (2026-12-18): every occupant moves to the seat
// beside theirs on the other team (0<->1, 2<->3), so with the same deal
// each team holds the cards the other team held, against the same players.
export function mirrorSeats<T>(seats: ReadonlyArray<T>): T[] {
  return seats.map((_, s) => seats[s ^ 1]!);
}

// Everyone shuffled into pairs; with an odd count, the last plays alone.
export function pairUp<T>(players: ReadonlyArray<T>, rng: () => number): T[][] {
  const xs = [...players];
  for (let i = xs.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [xs[i], xs[j]] = [xs[j]!, xs[i]!];
  }
  const out: T[][] = [];
  for (let i = 0; i < xs.length; i += 2) out.push(xs.slice(i, i + 2));
  return out;
}
