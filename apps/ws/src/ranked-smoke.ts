// End-to-end check of ranked mode against a running server (2026-12-17):
// scripted players join ranked mode and play their own hands with the
// engine's 'lowball' logic, from nothing but what the server sends them,
// advancing every trick. Reports each table they are seated at.
//
//   PORT=8799 npx tsx src/index.ts &   # then:
//   PORT=8799 npx tsx src/ranked-smoke.ts --players 3 --stagger 4000 --seconds 420
import WebSocket from 'ws';
import { pickBotAction, type GameState, type Seat } from '@tractor/engine';
import type { PrivateState, RoomView, ServerMessage, StatsSummary } from '@tractor/protocol';

const PORT = Number(process.env.PORT ?? 8787);
const URL = `ws://localhost:${PORT}/ws`;
const arg = (k: string, d: string): string => {
  const i = process.argv.indexOf(`--${k}`);
  return i >= 0 ? (process.argv[i + 1] ?? d) : d;
};
const PLAYERS = Number(arg('players', '3'));
const STAGGER = Number(arg('stagger', '4000'));
const SECONDS = Number(arg('seconds', '420'));
const LEAVE_AFTER = Number(arg('leave-after', '0')); // ms; the last player leaves mid-hand

type P = {
  name: string;
  ws: WebSocket;
  clientId: string | null;
  room: RoomView | null;
  priv: PrivateState | null;
  tables: string[];
  acting: boolean;
};

// The game as this player can see it: their own cards, nobody else's.
function visibleState(room: RoomView, priv: PrivateState): GameState {
  const g = room.gameState;
  const ch = g.currentHand;
  if (ch === null) return { ...g, currentHand: null } as unknown as GameState;
  const hands: Record<number, unknown> = {};
  for (let s = 0; s < 4; s++) hands[s] = s === priv.seat ? priv.cards : [];
  return {
    ...g,
    currentHand: {
      ...ch,
      hands,
      kitty: priv.buriedKitty ?? [],
      cardsDealtBySeat: ch.handSizes,
    },
  } as unknown as GameState;
}

function act(p: P): void {
  const room = p.room;
  const priv = p.priv;
  if (room === null || priv === null || p.acting) return;
  const phase = room.gameState.phase;
  if (phase === 'trick_review') {
    p.ws.send(JSON.stringify({ kind: 'advance_trick' }));
    return;
  }
  if (phase === 'between_hands' || phase === 'game_over' || phase === 'dealing') return;
  let a;
  try {
    a = pickBotAction(visibleState(room, priv), priv.seat as Seat, 'lowball');
  } catch (e) {
    return; // not this player's move (or a view the bot can't read): wait
  }
  if (a.kind === 'wait') return;
  p.acting = true;
  setTimeout(() => {
    p.acting = false;
    const msg =
      a.kind === 'pick_up_kitty' ? { kind: 'pick_up_kitty' } : { ...a };
    p.ws.send(JSON.stringify(msg));
  }, 50);
}

function describe(room: RoomView, me: string | null): string {
  const seats = room.seats
    .map((s) => (s.isBot ? `bot${s.botType !== undefined ? `(${s.botType}!)` : ''}` : s.occupant?.clientId === me ? 'ME' : s.occupant?.nickname ?? '-'))
    .join(' ');
  return `${room.roomCode} ranked=${room.ranked} level=${room.gameState.teamLevels.A}/${room.gameState.teamLevels.B} [${seats}]`;
}

function join(name: string): P {
  const ws = new WebSocket(URL);
  const p: P = { name, ws, clientId: null, room: null, priv: null, tables: [], acting: false };
  ws.on('open', () =>
    ws.send(JSON.stringify({ kind: 'join_ranked', nickname: name, sessionToken: `smoke-${name}-${Date.now()}` })),
  );
  ws.on('message', (raw) => {
    const msg = JSON.parse(String(raw)) as ServerMessage;
    if (msg.kind === 'welcome') p.clientId = msg.clientId;
    if (msg.kind === 'ranked_status') console.log(`${name}: status ${JSON.stringify(msg.status)}`);
    if (msg.kind === 'error') console.log(`${name}: error ${msg.error}`);
    if (msg.kind === 'room_state') {
      if (p.room?.roomCode !== msg.room.roomCode) {
        p.tables.push(msg.room.roomCode);
        console.log(`${name}: seated at ${describe(msg.room, p.clientId)}`);
      }
      const before = p.room?.gameState.phase;
      p.room = msg.room;
      if (before !== msg.room.gameState.phase && (msg.room.gameState.phase === 'between_hands' || msg.room.gameState.phase === 'game_over') && msg.room.gameState.currentHand !== null) {
        console.log(`${name}: hand over at ${msg.room.roomCode}, attackers ${msg.room.gameState.currentHand.attackerPoints}`);
      }
    }
    if (msg.kind === 'private_state') p.priv = msg.state;
    act(p);
  });
  return p;
}

async function main(): Promise<void> {
  const ps: P[] = [];
  for (let i = 0; i < PLAYERS; i++) {
    ps.push(join(`smoke${i}`));
    await new Promise((r) => setTimeout(r, i === 0 ? 100 : STAGGER));
  }
  // Keep nudging (a bot's move doesn't always arrive as a fresh message).
  const nudge = setInterval(() => ps.forEach(act), 1500);
  if (LEAVE_AFTER > 0) {
    setTimeout(() => {
      const last = ps[ps.length - 1]!;
      console.log(`${last.name}: leaving mid-hand`);
      last.ws.send(JSON.stringify({ kind: 'leave' }));
      last.ws.close();
    }, LEAVE_AFTER);
  }
  await new Promise((r) => setTimeout(r, SECONDS * 1000));
  clearInterval(nudge);
  for (const p of ps) console.log(`${p.name}: tables ${p.tables.join(' ')}`);
  const stats = (await fetch(`http://localhost:${PORT}/stats`).then((r) => r.json())) as StatsSummary;
  console.log(`stats: totalHands=${stats.totalHands} matchups=${stats.matchups.length} ratings=${JSON.stringify(stats.ratings && { rated: stats.ratings.ratedHands, skipped: stats.ratings.skippedHands, players: stats.ratings.players })}`);
  for (const p of ps) p.ws.close();
  process.exit(0);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
