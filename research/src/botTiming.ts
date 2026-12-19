// Per-decision wall time of one bot, measured the way the game server
// pays for it: every call the bot makes on its own turn (declaring,
// burying, playing), timed with performance.now().
//
//   npx tsx research/src/botTiming.ts --bot scout --opp smart-v18 --hands 40 --seed 1
//
// The bot sits at seats 0 and 2, `--opp` at 1 and 3. Calls that return
// 'wait' are counted separately (they are cheap and the server makes
// many of them). Prints mean / p50 / p99 / max in ms, overall and per
// phase.

import '@tractor/engine/rl/v2/register';
import '@tractor/engine/rl/zero/register';
import {
  BOT_TYPES,
  pickBotAction,
  runHand,
  type BotAction,
  type BotType,
  type GameState,
  type Seat,
} from '@tractor/engine';

const argv = process.argv.slice(2);
const arg = (k: string, d: string): string => {
  const i = argv.indexOf(`--${k}`);
  return i >= 0 ? (argv[i + 1] ?? d) : d;
};
const bot = arg('bot', 'scout') as BotType;
const opp = arg('opp', 'smart-v18') as BotType;
for (const t of [bot, opp]) {
  if (!BOT_TYPES.includes(t)) throw new Error(`unknown bot type ${JSON.stringify(t)}`);
}
const hands = Number(arg('hands', '20'));
const seed = Number(arg('seed', '1'));

const times = new Map<string, number[]>();
const record = (phase: string, ms: number): void => {
  const list = times.get(phase) ?? [];
  list.push(ms);
  times.set(phase, list);
};

const timed = (state: GameState, seat: Seat): BotAction => {
  const t0 = performance.now();
  const a = pickBotAction(state, seat, bot);
  const ms = performance.now() - t0;
  record(a.kind === 'wait' ? 'wait' : state.phase, ms);
  return a;
};

const t0 = performance.now();
for (let h = 0; h < hands; h++) {
  const handSeed = (seed * 1_000_003 + h * 7919) % 0x7fffffff;
  runHand({ agents: [timed, opp, timed, opp], seed: handSeed });
}
const wall = (performance.now() - t0) / 1000;

const stats = (xs: number[]): string => {
  const s = [...xs].sort((a, b) => a - b);
  const mean = s.reduce((a, b) => a + b, 0) / s.length;
  const q = (p: number): number => s[Math.min(s.length - 1, Math.floor(p * s.length))]!;
  return `n=${s.length} mean=${mean.toFixed(2)} p50=${q(0.5).toFixed(2)} p99=${q(0.99).toFixed(2)} max=${s[s.length - 1]!.toFixed(2)}`;
};
const decisions: number[] = [];
for (const [phase, list] of times) {
  if (phase !== 'wait') decisions.push(...list);
}
console.log(`${bot} (vs ${opp}), ${hands} hands, ${wall.toFixed(1)} s wall`);
console.log(`  decisions: ${stats(decisions)}`);
for (const [phase, list] of [...times].sort()) console.log(`  ${phase}: ${stats(list)}`);
