// Ranked mode (2026-12-17). Every ranked table is one player and three bots
// (2026-12-19: no tables of two people; they were never duplicated, so
// under pair-only ratings they never counted). Each round draws, at
// random:
//   - the trump number (both teams start the hand at that level);
//   - the landlord's seat (2026-12-18: pre-set, not the first declarer;
//     declarations only choose the trump suit);
//   - the player's seat;
//   - the bots: every bot seat is, independently, one of RANKED_BOTS,
//     uniformly (2026-12-20: Hard, Expert, swift and scout; before, the
//     best RL bot half the time).
// The bots' types are hidden from the players; the hand records keep them.
//
// Duplicate pairs (2026-12-18): a table is replayed later with the same
// deal, trump number and bots, the cards swapped between the teams
// (mirrorSeats), so the luck of the cards cancels in the pair (a pair's
// average has about two thirds the variance of two separate hands); only
// complete pairs are rated (ratings.ts). Sets (2026-12-19): a player's
// tables come in sets of RANKED_SET_SIZE, RANKED_SET_NEW fresh deals and
// then their duplicates in the same order (RankedSet), each duplicate
// coming RANKED_SET_NEW tables after its original; the player sees how
// many games are left in the set.
import { NATURAL_RANKS, type BotType, type NaturalRank, type Seat } from '@tractor/engine';

// The ratings' fixed yardstick, the heuristic mixture (2026-12-20, the
// user's design): the lobby's Easy, Medium, Hard and Expert, and swift and
// scout, rated from their games against each other and then held fixed
// while everyone else (main2's checkpoints, people) is measured against
// them (ratings.ts).
export const MIXTURE_BOTS: ReadonlyArray<BotType> = ['smart-v18', 'smart-v34', 'smart-v35', 'smart-v36', 'swift', 'scout'];

// The ranked bots, drawn uniformly (2026-12-20, the user's choice): the
// mixture without Easy and Medium (they stay in the yardstick, the lobby
// and /stats; some of their moves take 2-3 s). Hard and Expert are search
// bots too, thinking on the server's slow-lane threads (botThreads.ts), so
// they hold up no other table; swift and scout answer in milliseconds.
export const RANKED_BOTS: ReadonlyArray<BotType> = ['smart-v35', 'smart-v36', 'swift', 'scout'];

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

// One bot seat's draw.
export function drawRankedBot(rng: () => number): BotType {
  return pick(RANKED_BOTS, rng);
}

export function planRankedTable(clientId: string, rng: () => number): RankedPlan {
  const level = pick(NATURAL_RANKS, rng);
  const team = rng() < 0.5 ? 0 : 1;
  const own = TEAM_SEATS[team]![rng() < 0.5 ? 0 : 1]!;
  const seats: RankedSeat[] = [0, 1, 2, 3].map((s) =>
    s === own ? { kind: 'human', clientId } : { kind: 'bot', botType: drawRankedBot(rng) },
  );
  const landlord = Math.floor(rng() * 4) as Seat;
  return { level, seats, landlord };
}

// A set: this many fresh deals, then their duplicates (the user's choice,
// 2026-12-19: ten games a set).
export const RANKED_SET_NEW = 5;
export const RANKED_SET_SIZE = 2 * RANKED_SET_NEW;

// A player's current set: which table comes next, and how many games are
// left. M is whatever the caller keeps to replay a duplicate.
export class RankedSet<M> {
  private fresh = 0; // fresh tables started in this set
  private done = 0; // tables finished in this set
  private readonly waiting: M[] = [];

  constructor(private readonly newPerSet: number = RANKED_SET_NEW) {}

  // The next table: null for a fresh deal (the caller then queues its
  // duplicate with queue()), else the oldest duplicate waiting.
  next(): M | null {
    if (this.fresh < this.newPerSet) {
      this.fresh++;
      return null;
    }
    const m = this.waiting.shift();
    if (m !== undefined) return m;
    // Every table of the set started but not all finished (cannot happen
    // while the player stays in ranked mode): begin a new set.
    this.reset();
    this.fresh++;
    return null;
  }

  queue(m: M): void {
    this.waiting.push(m);
  }

  // A table of the set was played to the end; after the last, a new set.
  finish(): void {
    this.done++;
    if (this.done >= 2 * this.newPerSet) this.reset();
  }

  // Games left in the set, the one being played included.
  get left(): number {
    return 2 * this.newPerSet - this.done;
  }

  private reset(): void {
    this.fresh = 0;
    this.done = 0;
    this.waiting.length = 0;
  }
}

// The duplicate of a table (2026-12-18): every occupant moves to the seat
// beside theirs on the other team (0<->1, 2<->3), so with the same deal
// each team holds the cards the other team held, against the same players.
export function mirrorSeats<T>(seats: ReadonlyArray<T>): T[] {
  return seats.map((_, s) => seats[s ^ 1]!);
}
