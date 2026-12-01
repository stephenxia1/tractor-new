// smart-v36 development: a smart-v36 with some knobs changed
// (makeSmartV36Agent's overrides, as JSON), or any engine bot as
// `bot:<type>`, against an engine bot on duplicate deals -- the seeding
// research/src/botMatch.ts uses, and its record format, so
// `botMatch.ts --summary` reads the records and paired.ts compares two
// arms on the same deals. One shard per process.
//   npx tsx research/scripts/v36dev/match.ts --a '{"rollout":"plus"}' --b smart-v35 \
//     --deals 128 --seed 20261129 --shards 32 --shard 0 --out x.s0.jsonl
import { appendFileSync, existsSync, readFileSync } from 'node:fs';
import {
  makeSmartV36Agent,
  pickBotAction,
  type BotAction,
  type BotType,
  type GameState,
  type Seat,
} from '@tractor/engine';
import { configureSmartV36ForResearch } from '../../../packages/engine/src/bot';
import { cardSlot, NUM_SLOTS } from '../../src/cards';
import { GameSlot } from '../../src/env';

const arg = (k: string, d: string): string => {
  const i = process.argv.indexOf(`--${k}`);
  return i >= 0 ? process.argv[i + 1] ?? d : d;
};
const aSpec = arg('a', '{}');
const bBot = arg('b', 'smart-v35') as BotType;
const deals = Number(arg('deals', '8'));
const first = Number(arg('first', '0'));
const seedBase = Number(arg('seed', '20261129'));
const shards = Number(arg('shards', '1'));
const shard = Number(arg('shard', '0'));
const prePlay = arg('pre-play', 'random');
const out = arg('out', '');
// Who declares and buries for A's seats under --pre-play bot, when A is
// a v36 spec: v36 itself.
const aIsBot = aSpec.startsWith('bot:');
const aName = aIsBot ? aSpec.slice(4) : `smart-v36${aSpec === '{}' ? '' : ' ' + aSpec}`;

const v36 = makeSmartV36Agent(aIsBot ? {} : JSON.parse(aSpec));
// A's declarations and burials go through the registered type; give it
// the spec's knobs too (B is never smart-v36 here).
if (!aIsBot) configureSmartV36ForResearch(JSON.parse(aSpec));
if (bBot === 'smart-v36' && !aIsBot) throw new Error('a v36 spec against smart-v36 would share its knobs');
const agentA: (s: GameState, seat: Seat) => BotAction = aIsBot
  ? (s, seat) => pickBotAction(s, seat, aSpec.slice(4) as BotType)
  : v36;

const halves = [
  [true, false, true, false],
  [false, true, false, true],
];

const done = new Set<number>();
if (out && existsSync(out)) {
  for (const line of readFileSync(out, 'utf8').split('\n')) {
    if (line.trim()) done.add((JSON.parse(line) as { game: number }).game);
  }
}

for (let game = first + shard; game < first + deals; game += shards) {
  if (done.has(game)) continue;
  const rec: any = { a: aName, b: bBot, seed: seedBase, pre_play: prePlay, game, halves: [] };
  for (let half = 0; half < 2; half++) {
    const slot = new GameSlot({
      gameId: game,
      seed: seedBase * 1_000_003 + game * 7919 + half,
      learnerSeats: halves[half]!,
      baselineBot: bBot,
      prePlayBot: bBot,
      // A's pre-play under --pre-play bot: the A bot, or smart-v36 with the
      // spec's knobs (configureSmartV36ForResearch above).
      prePlayBotBySeat: halves[half]!.map((isA) =>
        isA ? ((aIsBot ? aSpec.slice(4) : 'smart-v36') as BotType) : undefined,
      ),
      randomPrePlay: prePlay === 'random',
      maxCandidates: 128,
      randomize: false,
      dealSeedBase: seedBase,
    });
    let aMs = 0;
    let bMs = 0;
    let aPlays = 0;
    for (;;) {
      const t0 = performance.now();
      const { episodes, pending } = slot.advance();
      bMs += performance.now() - t0;
      if (episodes.length > 0) {
        const e = episodes[0]!;
        rec.halves.push({
          landlord: e.landlordSeat,
          attacker_points: e.attackerPoints,
          digest: e.dealDigest,
          a_s: aMs / 1000,
          b_s: bMs / 1000,
          a_plays: aPlays,
          b_plays: e.numTricks * 4 - aPlays,
        });
        break;
      }
      if (pending === null) throw new Error(`deal ${game} half ${half}: stalled`);
      const t1 = performance.now();
      const a = agentA(slot.gameState, pending.seat);
      aMs += performance.now() - t1;
      aPlays++;
      if (a.kind !== 'play_cards') throw new Error(`A returned ${a.kind}`);
      const counts = new Array<number>(NUM_SLOTS).fill(0);
      for (const c of a.cards) counts[cardSlot(c)]! += 1;
      slot.playCounts(counts);
    }
  }
  if (rec.halves[0].digest !== rec.halves[1].digest) throw new Error('digest mismatch');
  const line = JSON.stringify(rec);
  if (out) appendFileSync(out, line + '\n');
  else console.log(line);
}
