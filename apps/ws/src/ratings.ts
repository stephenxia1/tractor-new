// Ratings (2026-12-17). The scale: a team whose average rating is 1000
// higher than the other's expects to win one level a hand more, so on a
// hand the defenders expect
//
//   (mean rating of defenders - mean rating of attackers) / 1000 + DEFEND
//
// levels (+ when they win the hand, - when the attackers do; DEFEND is the
// defenders' own edge). The bots' ratings are fixed, measured in
// bot-against-bot matches (botRatings.ts). A player's rating starts at
// START and is tracked as an estimate with an uncertainty: every rated
// hand moves it by the surprise (levels won minus levels expected) times a
// gain that is large while the player is new and shrinks as their hands
// add up -- a Kalman filter on the linear model above, one hand at a
// time. Its 95% interval is +/- 1.96 standard deviations.
//
// Only ranked hands are rated (ranked.ts). Every rating is replayed from
// the recorded hands in order, so a change here rewrites them all
// consistently.
import type { PlayerRating, RatingsSummary } from '@tractor/protocol';
import { BOT_RATINGS, DEFEND, HAND_SD } from './botRatings';
import type { HandRecord } from './results';

export const SCALE = 1000;
export const START = 2000;
// Spread of a new player's rating before any hand: about how far players
// are from 2000 in either direction.
export const START_SD = 400;
// How much a rating may drift between hands (a player getting better or
// worse), as a standard deviation a hand. It keeps the interval from
// narrowing below about +/-170 and lets an established rating still move.
export const DRIFT_SD = 3;

const Z = 1.96;

type Est = { mean: number; variance: number; hands: number; name: string | null; lastPlayed: number };

export type RatingModel = {
  readonly bots: Readonly<Record<string, { rating: number; low: number; high: number }>>;
  readonly defend: number;
  readonly handSd: number;
};

const BASELINE: RatingModel = { bots: BOT_RATINGS, defend: DEFEND, handSd: HAND_SD };

export function computeRatings(
  records: ReadonlyArray<HandRecord>,
  model: RatingModel = BASELINE,
): RatingsSummary {
  const { bots: botRatings, defend, handSd } = model;
  const players = new Map<string, Est>();
  let rated = 0;
  let skipped = 0;
  for (const r of records) {
    // Only ranked hands are rated: casual tables pick their own bots.
    if (r.ranked !== true) continue;
    if (r.seatingChanged || !r.seats.some((s) => s.kind === 'human')) {
      skipped++;
      continue;
    }
    // Who sits on which side, and the bots' fixed ratings.
    type Member = { kind: 'bot'; rating: number } | { kind: 'human'; est: Est };
    const sides = { def: [] as Member[], att: [] as Member[] };
    let unrated = false;
    r.seats.forEach((s, seat) => {
      const side = r.seatToTeam[seat] === r.defenders ? sides.def : sides.att;
      if (s.kind === 'bot') {
        const rating = botRatings[s.botType]?.rating;
        if (rating === undefined) unrated = true;
        else side.push({ kind: 'bot', rating });
        return;
      }
      let est = players.get(s.player);
      if (est === undefined) {
        est = { mean: START, variance: START_SD ** 2, hands: 0, name: null, lastPlayed: r.ts };
        players.set(s.player, est);
      }
      side.push({ kind: 'human', est });
    });
    if (unrated || sides.def.length === 0 || sides.att.length === 0) {
      skipped++;
      continue;
    }
    // Each player's rating may have drifted since their last hand.
    const humans = new Set<Est>();
    for (const m of [...sides.def, ...sides.att]) if (m.kind === 'human') humans.add(m.est);
    for (const e of humans) e.variance += DRIFT_SD ** 2;

    const mean = (side: Member[]): number =>
      side.reduce((a, m) => a + (m.kind === 'bot' ? m.rating : m.est.mean), 0) / side.length;
    const expected = (mean(sides.def) - mean(sides.att)) / SCALE + defend;
    const actual = r.winner === 'defenders' ? r.levelDelta : -r.levelDelta;
    // How much each player's rating moves the defenders' expected levels
    // (a player sitting twice counts twice).
    const coef = new Map<Est, number>();
    for (const [side, sign] of [
      [sides.def, 1],
      [sides.att, -1],
    ] as const) {
      for (const m of side) {
        if (m.kind === 'human') coef.set(m.est, (coef.get(m.est) ?? 0) + sign / (SCALE * side.length));
      }
    }
    let s = handSd ** 2;
    for (const [e, c] of coef) s += c * c * e.variance;
    const surprise = actual - expected;
    for (const [e, c] of coef) {
      const gain = (e.variance * c) / s;
      e.mean += gain * surprise;
      e.variance -= gain * c * e.variance;
    }
    rated++;
    r.seats.forEach((st) => {
      if (st.kind !== 'human') return;
      const e = players.get(st.player)!;
      if (st.name !== undefined && st.name.trim() !== '') e.name = st.name.trim();
    });
    for (const e of humans) {
      e.hands++;
      e.lastPlayed = r.ts;
    }
  }
  const out: PlayerRating[] = [];
  for (const [player, e] of players) {
    if (e.hands === 0) continue;
    out.push({
      player,
      name: e.name,
      rating: Math.round(e.mean),
      halfWidth: Math.round(Z * Math.sqrt(e.variance)),
      hands: e.hands,
      lastPlayed: e.lastPlayed,
    });
  }
  out.sort((x, y) => y.rating - x.rating || y.hands - x.hands);
  const bots = Object.entries(botRatings)
    .map(([botType, b]) => ({ botType, rating: b.rating, low: b.low, high: b.high }))
    .sort((x, y) => y.rating - x.rating);
  return { bots, players: out, ratedHands: rated, skippedHands: skipped, start: START };
}
