// Duplicate-deal A/B between two scout parameter sets (or scout against a
// built-in bot), same deals and output format as eloMatch.ts:
//
//   npx tsx research/src/scoutAB.ts --a '{"budget":3000}' --b smart-v18 \
//     --deals 200 --seed 20261217 --shard 0 --of 4 --out runs/scout/ab.s0.jsonl
//
// `--a` / `--b` is either a JSON object of ScoutParams overrides or a bot
// type id.

import { appendFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs';
import { dirname } from 'node:path';

import {
  BOT_TYPES,
  makeScoutAgent,
  runHand,
  type Agent,
  type BotType,
} from '@tractor/engine';

const argv = process.argv.slice(2);
const arg = (k: string, d: string): string => {
  const i = argv.indexOf(`--${k}`);
  return i >= 0 ? (argv[i + 1] ?? d) : d;
};

const agentOf = (spec: string): Agent => {
  if (spec.startsWith('{')) return makeScoutAgent(JSON.parse(spec) as Record<string, number>);
  if (!BOT_TYPES.includes(spec as BotType)) throw new Error(`unknown bot ${spec}`);
  return spec as BotType;
};
const aSpec = arg('a', '{}');
const bSpec = arg('b', 'smart-v18');
const a = agentOf(aSpec);
const b = agentOf(bSpec);
const deals = Number(arg('deals', '100'));
const seed = Number(arg('seed', '20261217'));
const shard = Number(arg('shard', '0'));
const of = Number(arg('of', '1'));
const out = arg('out', '');
if (out === '') throw new Error('--out is required');

const done = new Set<number>();
if (existsSync(out)) {
  for (const line of readFileSync(out, 'utf8').split('\n')) {
    if (line.trim() === '') continue;
    try {
      done.add((JSON.parse(line) as { deal: number }).deal);
    } catch {
      // torn last line
    }
  }
}
mkdirSync(dirname(out), { recursive: true });

const SEATS: ReadonlyArray<ReadonlyArray<Agent>> = [
  [a, b, a, b],
  [b, a, b, a],
];

for (let deal = shard; deal < deals; deal += of) {
  if (done.has(deal)) continue;
  const handSeed = (seed * 1_000_003 + deal * 7919) % 0x7fffffff;
  const halves = [];
  for (let half = 0; half < 2; half++) {
    const t0 = performance.now();
    const { summary } = runHand({ agents: SEATS[half]!, seed: handSeed });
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
  appendFileSync(out, `${JSON.stringify({ a: aSpec, b: bSpec, seed, deal, halves })}\n`);
}
