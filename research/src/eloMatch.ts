// Duplicate-deal matches between two of the site's bots, for the rating
// baseline (2026-12-17): the engine's own `runHand`, so declaration,
// burial and play are each bot's, exactly as the game server runs them.
//
//   npx tsx research/src/eloMatch.ts --a smart-v18 --b smart-v34 \
//     --deals 400 --seed 20261217 --shard 0 --of 8 --out runs/elo/v18-v34.s0.jsonl
//
// Each deal is played twice from the same cards: half 0 puts A on seats
// 0 and 2 (team A), half 1 puts A on seats 1 and 3 (team B), so what the
// cards were worth cancels in the pair. Every deal is a game's first
// hand, both teams at level 2 and the first declarer the landlord -- or,
// as in ranked play (2026-12-18), with `--landlord preset` a landlord seat
// drawn before the deal and with `--level random` a random trump number,
// both drawn per deal from its seed and the same in both halves.
//
// One JSON line per deal, appended as it finishes; a file that already
// holds some deals is resumed. `--shard i --of n` plays the deals whose
// index is i mod n, so n processes split one match.

import { appendFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs';
import { dirname } from 'node:path';

import '@tractor/engine/rl/v2/register';
import '@tractor/engine/rl/zero/register';
import {
  BOT_TYPES,
  NATURAL_RANKS,
  createGame,
  defaultV1Config,
  mulberry32,
  runHand,
  type BotType,
  type GameState,
  type NaturalRank,
} from '@tractor/engine';

const argv = process.argv.slice(2);
const arg = (k: string, d: string): string => {
  const i = argv.indexOf(`--${k}`);
  return i >= 0 ? (argv[i + 1] ?? d) : d;
};

const a = arg('a', '') as BotType;
const b = arg('b', '') as BotType;
for (const t of [a, b]) {
  if (!BOT_TYPES.includes(t)) throw new Error(`unknown bot type ${JSON.stringify(t)}`);
}
const deals = Number(arg('deals', '100'));
const seed = Number(arg('seed', '20261217'));
const shard = Number(arg('shard', '0'));
const of = Number(arg('of', '1'));
const out = arg('out', '');
if (out === '') throw new Error('--out is required');
const landlordMode = arg('landlord', 'declared');
if (landlordMode !== 'declared' && landlordMode !== 'preset') throw new Error('--landlord declared|preset');
const levelArg = arg('level', '2');
if (levelArg !== 'random' && !(NATURAL_RANKS as ReadonlyArray<string>).includes(levelArg)) {
  throw new Error('--level random|2..A');
}

type Half = {
  readonly a_team: 'A' | 'B';
  readonly landlord: number;
  readonly a_defends: boolean;
  readonly attacker_points: number;
  readonly winner: 'attackers' | 'defenders';
  readonly level_delta: number;
  // A's signed levels on this hand: the winner's levelDelta, + if A won.
  readonly a_levels: number;
  readonly seconds: number;
};

const done = new Set<number>();
if (existsSync(out)) {
  for (const line of readFileSync(out, 'utf8').split('\n')) {
    if (line.trim() === '') continue;
    try {
      done.add((JSON.parse(line) as { deal: number }).deal);
    } catch {
      // A torn last line from a killed process is replayed.
    }
  }
}
mkdirSync(dirname(out), { recursive: true });

// Seats 0 and 2 are team A, 1 and 3 team B (defaultV1Config).
const SEATS: ReadonlyArray<ReadonlyArray<BotType>> = [
  [a, b, a, b],
  [b, a, b, a],
];

for (let deal = shard; deal < deals; deal += of) {
  if (done.has(deal)) continue;
  // The same deal seeds every match, so all pairs meet the same cards.
  const handSeed = (seed * 1_000_003 + deal * 7919) % 0x7fffffff;
  // The deal's trump number and pre-set landlord seat, if any: from its seed,
  // so every pairing meets the same ones.
  const draw = mulberry32(handSeed ^ 0x5bd1e995);
  const level: NaturalRank =
    levelArg === 'random' ? NATURAL_RANKS[Math.floor(draw() * NATURAL_RANKS.length)]! : (levelArg as NaturalRank);
  const presetSeat = Math.floor(draw() * 4);
  const halves: Half[] = [];
  for (let half = 0; half < 2; half++) {
    const t0 = performance.now();
    const created = createGame({ ...defaultV1Config(), startingLevel: level });
    const state: GameState = landlordMode === 'preset' ? { ...created, landlord: presetSeat } : created;
    const { summary } = runHand({ agents: SEATS[half]!, seed: handSeed, state });
    const aTeam = half === 0 ? 'A' : 'B';
    const landlordTeam = summary.landlord % 2 === 0 ? 'A' : 'B';
    const aDefends = landlordTeam === aTeam;
    const aWon = (summary.winner === 'defenders') === aDefends;
    halves.push({
      a_team: aTeam,
      landlord: summary.landlord,
      a_defends: aDefends,
      attacker_points: summary.attackerPoints,
      winner: summary.winner,
      level_delta: summary.levelDelta,
      a_levels: aWon ? summary.levelDelta : -summary.levelDelta,
      seconds: (performance.now() - t0) / 1000,
    });
  }
  const meta = {
    ...(landlordMode === 'preset' ? { landlord_mode: 'preset' } : {}),
    ...(levelArg !== '2' ? { level } : {}),
  };
  appendFileSync(out, `${JSON.stringify({ a, b, seed, deal, ...meta, halves })}\n`);
}
