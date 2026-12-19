// Speed and quick A/B checks for the swift bot (packages/engine/src/bots/swift.ts).
//
// Per-decision timing of one bot type, every other seat played by `--others`:
//   npx tsx research/src/swiftBench.ts time --bot swift --others smart-v18 --hands 20
//
// Duplicate-deal A/B between two swift parameter sets (JSON overrides),
// the same deals and seat swap as eloMatch.ts:
//   npx tsx research/src/swiftBench.ts ab --a '{}' --b '{"leadBonus":2}' --deals 400
// Either side may instead name a bot type: --a type:smart-v18.

import { botFollowRepairs, pickBotAction, runHand, type BotAction, type BotType, type GameState } from '@tractor/engine';
import { makeSwiftAgent, type SwiftParams } from '../../packages/engine/src/bots/swift';

const argv = process.argv.slice(2);
const mode = argv[0] ?? 'time';
const arg = (k: string, d: string): string => {
  const i = argv.indexOf(`--${k}`);
  return i >= 0 ? (argv[i + 1] ?? d) : d;
};

type Agent = (s: GameState, seat: number) => BotAction;

function agentOf(spec: string): Agent {
  if (spec.startsWith('type:')) {
    const t = spec.slice(5) as BotType;
    return (s, seat) => pickBotAction(s, seat, t);
  }
  return makeSwiftAgent(JSON.parse(spec) as Partial<SwiftParams>);
}

if (mode === 'time') {
  const bot = arg('bot', 'swift') as BotType;
  const others = arg('others', 'swift') as BotType;
  const hands = Number(arg('hands', '20'));
  const seed = Number(arg('seed', '7'));
  const times: number[] = [];
  const playTimes: number[] = [];
  const timed: Agent = (s, seat) => {
    const t0 = performance.now();
    const a = pickBotAction(s, seat, bot);
    const dt = performance.now() - t0;
    if (a.kind !== 'wait') {
      times.push(dt);
      if (s.phase === 'play') playTimes.push(dt);
    }
    return a;
  };
  const plain: Agent = (s, seat) => pickBotAction(s, seat, others);
  for (let h = 0; h < hands; h++) {
    // Alternate which team the timed bot sits on.
    const agents = h % 2 === 0 ? [timed, plain, timed, plain] : [plain, timed, plain, timed];
    runHand({ agents, seed: (seed * 1_000_003 + h * 7919) % 0x7fffffff });
  }
  const stats = (xs: number[]): string => {
    const s = [...xs].sort((a, b) => a - b);
    const mean = s.reduce((a, b) => a + b, 0) / Math.max(1, s.length);
    const p = (q: number): number => s[Math.min(s.length - 1, Math.floor(q * s.length))] ?? 0;
    return `n=${s.length} mean=${mean.toFixed(3)}ms p50=${p(0.5).toFixed(3)} p99=${p(0.99).toFixed(3)} max=${(s[s.length - 1] ?? 0).toFixed(3)}`;
  };
  console.log(`${bot} (others ${others}), ${hands} hands`);
  console.log(`  all decisions:  ${stats(times)}`);
  console.log(`  play decisions: ${stats(playTimes)}`);
  console.log(`  follow repairs: ${JSON.stringify([...botFollowRepairs()])}`);
} else if (mode === 'trace') {
  // One hand, trick by trick: --a plays seats 0 and 2, --b seats 1 and 3.
  const A = agentOf(arg('a', '{}'));
  const B = agentOf(arg('b', 'type:smart-v18'));
  const seed = Number(arg('seed', '1'));
  const { state, summary } = runHand({ agents: [A, B, A, B], seed });
  const h = state.currentHand!;
  const show = (c: { kind: string; rank: string; suit?: string }): string =>
    c.kind === 'joker' ? (c.rank === 'big' ? 'BJ' : 'SJ') : `${c.rank}${c.suit![0]!.toUpperCase()}`;
  console.log(`landlord ${summary.landlord} trump ${h.trumpRank}${h.trumpSuit ?? 'NT'} kitty ${h.kitty.map(show).join(' ')}`);
  for (const t of h.tricks) {
    const line = t.plays.map((p) => `${p.seat}${p.seat % 2 === 0 ? 'A' : 'B'}:${p.cards.map(show).join(' ')}`);
    console.log(`${line.join(' | ')}  -> ${t.winner} (${t.points})`);
  }
  console.log(JSON.stringify(summary));
} else if (mode === 'disagree') {
  // Swift self-play hands; at each play decision also ask a reference bot
  // (default smart-v35) and print where they differ.
  const ref = arg('ref', 'smart-v35') as BotType;
  const hands = Number(arg('hands', '4'));
  const seed = Number(arg('seed', '99'));
  const swift = makeSwiftAgent();
  const show = (c: { kind: string; rank: string; suit?: string }): string =>
    c.kind === 'joker' ? (c.rank === 'big' ? 'BJ' : 'SJ') : `${c.rank}${c.suit![0]!.toUpperCase()}`;
  const keyOf = (cs: ReadonlyArray<{ kind: string; rank: string; suit?: string }>): string =>
    cs.map(show).sort().join(' ');
  let total = 0;
  let differ = 0;
  const agent: Agent = (s, seat) => {
    const a = swift(s, seat);
    if (s.phase === 'play' && a.kind === 'play_cards') {
      const b = pickBotAction(s, seat, ref);
      total++;
      if (b.kind === 'play_cards' && keyOf(a.cards) !== keyOf(b.cards)) {
        differ++;
        const h = s.currentHand!;
        const trick = h.currentTrick;
        const sorted = [...(h.hands[seat] ?? [])].map(show).join(' ');
        const table = trick === null ? 'LEAD' : trick.plays.map((p) => `${p.seat}:${p.cards.map(show).join(' ')}`).join(' | ');
        const role = (h.landlord! % 2) === (seat % 2) ? 'DEF' : 'ATT';
        console.log(
          `seat ${seat} ${role} trump ${h.trumpRank}${h.trumpSuit ?? 'NT'} att ${h.attackerPoints} | ${table}\n  hand: ${sorted}\n  swift: ${keyOf(a.cards)}   ${ref}: ${keyOf(b.cards)}`,
        );
      }
    }
    return a;
  };
  for (let i = 0; i < hands; i++) runHand({ agents: [agent, agent, agent, agent], seed: seed + i });
  console.log(`differ ${differ}/${total}`);
} else if (mode === 'ab') {
  const A = agentOf(arg('a', '{}'));
  const B = agentOf(arg('b', '{}'));
  const deals = Number(arg('deals', '200'));
  const seed = Number(arg('seed', '20261217'));
  const shard = Number(arg('shard', '0'));
  const of = Number(arg('of', '1'));
  const xs: number[] = [];
  let aDef = 0;
  let aDefN = 0;
  for (let deal = shard; deal < deals; deal += of) {
    const handSeed = (seed * 1_000_003 + deal * 7919) % 0x7fffffff;
    let sum = 0;
    for (let half = 0; half < 2; half++) {
      const agents = half === 0 ? [A, B, A, B] : [B, A, B, A];
      const { summary } = runHand({ agents, seed: handSeed });
      const aTeam = half === 0 ? 0 : 1;
      const aDefends = summary.landlord % 2 === aTeam;
      const aWon = (summary.winner === 'defenders') === aDefends;
      sum += aWon ? summary.levelDelta : -summary.levelDelta;
      if (aDefends) {
        aDefN++;
        aDef += summary.attackerPoints;
      }
    }
    xs.push(sum / 2);
  }
  const m = xs.reduce((a, b) => a + b, 0) / xs.length;
  const sd = Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(1, xs.length - 1));
  console.log(
    JSON.stringify({
      deals: xs.length,
      mean: +m.toFixed(4),
      ci95: +((1.96 * sd) / Math.sqrt(xs.length)).toFixed(4),
      aDefendHands: aDefN,
      attackerPtsWhenADefends: +(aDef / Math.max(1, aDefN)).toFixed(1),
      repairs: [...botFollowRepairs()],
    }),
  );
}
