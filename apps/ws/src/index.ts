import { createServer } from 'node:http';
import { WebSocketServer, type WebSocket } from 'ws';
// Installs the `rl-v2` bot. Side-effect import: it reads its weights
// from disk, so it is deliberately not part of the engine barrel.
import '@tractor/engine/rl/v2/register';
// Installs the `rl-zero` bot (the PPO agent trained from zero), likewise.
import '@tractor/engine/rl/zero/register';

import {
  decodeClient,
  encode,
  DEAL_INTERVAL_MS,
  POST_DEAL_LOCKOUT_MS,
  type ClientMessage,
  type ServerMessage,
} from '@tractor/protocol';
import type {
  ApplyNotice,
  BotAction,
  Card,
  GameState as EngineGameState,
  Seat,
} from '@tractor/engine';
import {
  appendLog,
  applyToRoom,
  botTypeForSeat,
  findBotSeats,
  findClientSeat,
  newRoom,
  privateStateFor,
  roomView,
  setApplyObserver,
  type Client,
  type Room,
} from './rooms';
import { ResultsStore, handRecorder, isHandEnd, playerId, type SeatRecord } from './results';
import { drawRankedBot, mirrorSeats, pairUp, planRankedTable, type RankedPlan } from './ranked';
import {
  applyEvent,
  createGame,
  defaultV1Config,
  BOT_TYPES,
  type GameState,
} from '@tractor/engine';
import { runnerFromEnv } from './botThreads';

const PORT = Number(process.env.PORT ?? 8787);

const clients = new Map<string, Client>();
const rooms = new Map<string, Room>();
const sockets = new Map<string, WebSocket>();
// Map sessionToken → clientId. Lets a reconnecting client reclaim their seat.
const sessions = new Map<string, string>();
// Map clientId → disconnect-cleanup timer. Cleared on reconnect.
const disconnectTimers = new Map<string, ReturnType<typeof setTimeout>>();
const DISCONNECT_GRACE_MS = 60_000;
// Delay before the server auto-advances a completed trick when every
// seat is a bot. Gives spectators a beat to read the trick before it
// clears.
const ALL_BOT_TRICK_REVIEW_MS = 1200;

// Ranked mode (ranked.ts). Every client in ranked mode, by id, with the time
// they are next free to be seated: Infinity while their table's hand is
// being played, a few seconds after it ends (so they see the result), now
// when they join.
// Also, per player: ranked hands finished, and duplicates of their past solo
// tables waiting to be replayed (ranked.ts, mirrorSeats).
type PendingMirror = {
  readonly id: string;
  readonly seed: number;
  readonly lockoutSeed: number;
  readonly level: RankedPlan['level'];
  readonly seats: RankedPlan['seats'];
  readonly landlord: RankedPlan['landlord'];
  readonly due: number;
};
type RankedEntry = { readyAt: number; hands: number; mirrors: PendingMirror[] };
const rankedPool = new Map<string, RankedEntry>();
// A solo table's duplicate is replayed after this many more of the player's
// ranked hands, so the deal is not remembered (RANKED_MIRROR_GAP overrides,
// for tests).
const RANKED_MIRROR_GAP = Number(process.env.RANKED_MIRROR_GAP ?? 10);
const RANKED_MIRRORS_KEPT = 20;
// After a ranked hand, how long the result stays up before the next round.
const RANKED_BREAK_MS = 8000;
// A free player waits for players about to be free too -- in the break
// after a hand, or with at most RANKED_NEAR_END_TRICKS tricks left -- so
// tables that finish near each other are re-paired together, but for no
// longer than RANKED_GATHER_MS. (With a 15 s wait for anyone busy, a
// table that started a few seconds after another never caught up with
// it, and the same players were paired every round: smoke test,
// 2026-12-17.)
const RANKED_GATHER_MS = 90_000;
const RANKED_NEAR_END_TRICKS = 5;
// From seating a ranked table to dealing its hand.
const RANKED_START_MS = 2000;

function nextSeed(): number {
  return Math.floor(Math.random() * 0x7fffffff);
}

// Cumulative results (results.ts). RESULTS_PATH is a file on the Fly
// volume in production; unset (local dev), records are kept in memory.
const results = new ResultsStore(process.env.RESULTS_PATH || null);
console.log(
  `[results] ${process.env.RESULTS_PATH || '(memory only)'}: ${results.size} hands recorded so far`,
);

function seatRecords(room: Room): Array<SeatRecord | null> {
  const out: Array<SeatRecord | null> = [];
  for (let s = 0; s < room.game.config.numPlayers; s++) {
    const occ = room.seating[s];
    if (occ === null || occ === undefined) {
      out.push(null);
    } else if (occ.kind === 'bot') {
      out.push({ kind: 'bot', botType: occ.botType });
    } else {
      const client = clients.get(occ.clientId);
      const token = client?.sessionToken;
      // The nickname is kept for the ratings table on /stats (2026-12-17).
      out.push({ kind: 'human', player: playerId(token ?? occ.clientId), name: client?.nickname });
    }
  }
  return out;
}

// Records each finished hand at a table with a human; at a ranked table,
// also frees its players for the next round once the result has shown.
const recordHand = handRecorder(results, seatRecords);
setApplyObserver((before, after) => {
  recordHand(before, after);
  if (after.ranked !== true || !isHandEnd(before.game, after.game)) return;
  const at = Date.now() + RANKED_BREAK_MS;
  for (let s = 0; s < after.game.config.numPlayers; s++) {
    const occ = after.seating[s];
    if (occ?.kind !== 'human') continue;
    const entry = rankedPool.get(occ.clientId);
    if (entry !== undefined) {
      entry.readyAt = at;
      entry.hands++;
    }
  }
});

const SUIT_SYMBOL: Record<string, string> = {
  spades: '♠',
  hearts: '♥',
  diamonds: '♦',
  clubs: '♣',
};

function cardText(c: Card): string {
  if (c.kind === 'joker') return c.rank === 'big' ? 'BJ' : 'SJ';
  return `${c.rank}${SUIT_SYMBOL[c.suit] ?? c.suit}`;
}

function cardsText(cards: ReadonlyArray<Card>): string {
  return cards.map(cardText).join(' ');
}

function seatName(room: Room, seat: Seat): string {
  const occ = room.seating[seat];
  if (occ === null || occ === undefined) return `seat ${seat}`;
  if (occ.kind === 'bot') return occ.name;
  const c = clients.get(occ.clientId);
  return c?.nickname ?? `seat ${seat}`;
}

// Describes the diff between two game states in a player-facing log line.
function logEventEffect(
  room: Room,
  prev: EngineGameState,
  next: EngineGameState,
  cause: { kind: string; seat?: Seat; cards?: ReadonlyArray<Card> },
  notice?: ApplyNotice,
): void {
  if (notice !== undefined && notice.kind === 'forced_lead') {
    appendLog(
      room,
      `⚠ ${seatName(room, notice.beaterSeat)} can beat ${seatName(room, notice.leaderSeat)}'s throw — only ${cardsText(notice.playedCards)} stays as the lead; ${cardsText(notice.returnedCards)} returned to hand.`,
    );
  }
  const ch = next.currentHand;
  const prevCh = prev.currentHand;

  if (cause.kind === 'start_hand') {
    appendLog(room, `🃏 New hand begins (hand ${ch?.handNumber ?? '?'}).`);
    return;
  }

  if (cause.kind === 'finish_dealing') {
    appendLog(room, `All cards dealt. Declaration window closing soon.`);
    return;
  }

  if (cause.kind === 'declare' && ch?.standingDeclaration !== null) {
    const d = ch!.standingDeclaration!;
    const seat = d.seat;
    const name = seatName(room, seat);
    if (d.kind === 'single') {
      appendLog(room, `${name} declares ${SUIT_SYMBOL[d.suit] ?? d.suit} (${cardText(d.cards[0])}).`);
    } else if (d.kind === 'pair') {
      appendLog(room, `${name} declares ${SUIT_SYMBOL[d.suit] ?? d.suit} pair.`);
    } else {
      appendLog(room, `${name} declares no-trump (${d.jokerRank} jokers).`);
    }
    return;
  }

  if (cause.kind === 'release_lockout') {
    if (prev.phase === 'declare_lockout' && next.phase === 'kitty_replace') {
      const seat = ch?.landlord;
      const name = seat === null || seat === undefined ? '(random)' : seatName(room, seat);
      const suit = ch?.trumpSuit ?? 'no-trump';
      appendLog(
        room,
        `No declarations → kitty flipped. Trump ${suit}; ${name} is landlord.`,
      );
    } else if (prev.phase === 'declare_lockout' && next.phase === 'declare_open') {
      appendLog(room, `Declaration window opens (landlord may take the kitty).`);
    }
    return;
  }

  if (cause.kind === 'pick_up_kitty') {
    const seat = ch?.landlord;
    if (seat !== null && seat !== undefined) {
      appendLog(room, `${seatName(room, seat)} picks up the kitty.`);
    }
    return;
  }

  if (cause.kind === 'replace_kitty') {
    const seat = ch?.landlord;
    if (seat !== null && seat !== undefined) {
      appendLog(
        room,
        `${seatName(room, seat)} buries 8 cards. Trump is ${ch?.trumpSuit ?? 'no-trump'} (R=${ch?.trumpRank ?? '?'}).`,
      );
    }
    return;
  }

  if (cause.kind === 'play_cards' && cause.seat !== undefined && cause.cards) {
    appendLog(
      room,
      `${seatName(room, cause.seat)} plays ${cardsText(cause.cards)}.`,
    );
    return;
  }

  if (cause.kind === 'advance_trick') {
    // The trick that just finalized is the last entry of next.tricks.
    const nextTricks = ch?.tricks.length ?? 0;
    if (nextTricks > (prevCh?.tricks.length ?? 0) && ch !== null) {
      const t = ch.tricks[nextTricks - 1]!;
      appendLog(
        room,
        `→ ${seatName(room, t.winner)} wins trick${t.points > 0 ? ` (+${t.points} pts)` : ''}.`,
      );
    }
    if (next.phase !== 'trick_review' && next.phase !== 'play') {
      appendLog(
        room,
        `Hand complete: attackers ${ch?.attackerPoints ?? 0} pts.`,
      );
      if (next.phase === 'game_over' && next.winner !== null) {
        appendLog(room, `🏆 Game over — Team ${next.winner} wins!`);
      }
    }
  }
}

// Pending bot timers. Keyed by `${roomCode}:${seat}` so we don't
// double-schedule when multiple broadcasts arrive in quick succession.
const pendingBots = new Set<string>();
// Where bots think (botThreads.ts): worker threads, one lane for the
// search bots and one for the rest, so no table waits on another's bot.
const botRunner = runnerFromEnv();

// Track which rooms have an active deal-driver running so we never
// double-start the loop.
const dealDriving = new Set<string>();

// Drives the incremental deal for a room. Fires `reveal_card` events
// round-robin across seats at `DEAL_INTERVAL_MS` intervals, then
// `finish_dealing`, then schedules `release_lockout`
// `POST_DEAL_LOCKOUT_MS` later. Each reveal broadcasts state so
// clients animate the new card and bots get a chance to declare
// based on their updated revealed slice.
function driveIncrementalDeal(roomCode: string): void {
  if (dealDriving.has(roomCode)) return;
  const initial = rooms.get(roomCode);
  if (initial === undefined) return;
  if (initial.game.phase !== 'dealing') return;
  dealDriving.add(roomCode);

  const totalCards =
    initial.game.config.numDecks * 54 - initial.game.config.kittySize;
  let dealt = 0;

  const tick = (): void => {
    const current = rooms.get(roomCode);
    if (current === undefined) {
      dealDriving.delete(roomCode);
      return;
    }
    if (current.game.phase !== 'dealing') {
      dealDriving.delete(roomCode);
      return;
    }
    if (dealt >= totalCards) {
      // Finish dealing → declare_lockout.
      const prevGame = current.game;
      const r = applyToRoom(current, { kind: 'finish_dealing' });
      if (!r.ok) {
        console.error('finish_dealing failed:', r.error);
        dealDriving.delete(roomCode);
        return;
      }
      logEventEffect(r.room, prevGame, r.room.game, {
        kind: 'finish_dealing',
      });
      rooms.set(roomCode, r.room);
      broadcastRoom(r.room);
      // After a brief lockout grace, release.
      setTimeout(() => {
        dealDriving.delete(roomCode);
        const cur2 = rooms.get(roomCode);
        if (cur2 === undefined) return;
        if (cur2.game.phase !== 'declare_lockout') return;
        const prevGame2 = cur2.game;
        const r2 = applyToRoom(cur2, {
          kind: 'release_lockout',
          // A ranked table's own seed, so its duplicate flips the same kitty.
          seed: cur2.lockoutSeed ?? nextSeed(),
        });
        if (!r2.ok) return;
        logEventEffect(r2.room, prevGame2, r2.room.game, {
          kind: 'release_lockout',
        });
        rooms.set(roomCode, r2.room);
        broadcastRoom(r2.room);
      }, POST_DEAL_LOCKOUT_MS);
      return;
    }
    const seat = dealt % current.game.config.numPlayers;
    dealt++;
    const r = applyToRoom(current, { kind: 'reveal_card', seat });
    if (!r.ok) {
      console.error('reveal_card failed:', r.error);
      dealDriving.delete(roomCode);
      return;
    }
    rooms.set(roomCode, r.room);
    broadcastRoom(r.room);
    setTimeout(tick, DEAL_INTERVAL_MS);
  };

  setTimeout(tick, DEAL_INTERVAL_MS);
}

function allSeatsAreBots(room: Room): boolean {
  for (let s = 0; s < room.game.config.numPlayers; s++) {
    const occ = room.seating[s];
    if (occ === null || occ === undefined) return false;
    if (occ.kind !== 'bot') return false;
  }
  return true;
}

function scheduleBotActions(room: Room): void {
  if (room.game.phase === 'between_hands') {
    // All-bot tables auto-start the next hand after a short delay so a
    // spectator doesn't have to click "Start next hand" between rounds.
    if (allSeatsAreBots(room)) {
      const key = `${room.code}:autostart`;
      if (pendingBots.has(key)) return;
      pendingBots.add(key);
      setTimeout(() => {
        pendingBots.delete(key);
        const current = rooms.get(room.code);
        if (current === undefined) return;
        if (current.game.phase !== 'between_hands') return;
        if (!allSeatsAreBots(current)) return;
        const seed = nextSeed();
        const prevGame = current.game;
        const r = applyToRoom(current, { kind: 'start_hand', seed });
        if (!r.ok) return;
        r.room.log = current.log;
        logEventEffect(r.room, prevGame, r.room.game, { kind: 'start_hand' });
        rooms.set(current.code, r.room);
        broadcastRoom(r.room);
        // Drive the incremental deal: round-robin reveal_card events
        // at DEAL_INTERVAL_MS, then finish_dealing, then release_lockout.
        driveIncrementalDeal(current.code);
      }, 2000);
    }
    return;
  }
  if (room.game.phase === 'game_over') {
    return;
  }
  if (process.env.BOT_DEBUG === '1') {
    console.log(
      `[scheduleBotActions] phase=${room.game.phase} ` +
        `trick=${JSON.stringify(room.game.currentHand?.currentTrick)} ` +
        `landlord=${room.game.currentHand?.landlord} ` +
        `tricks=${room.game.currentHand?.tricks.length ?? 0}`,
    );
  }
  // Trick review only advances when a human clicks (or has auto-advance
  // toggled on). When every seat is a bot, spectators have no UI to
  // click — auto-advance after a short delay so all-bot games keep
  // playing on their own.
  if (room.game.phase === 'trick_review') {
    if (!allSeatsAreBots(room)) return;
    const key = `${room.code}:trick-advance`;
    if (pendingBots.has(key)) return;
    pendingBots.add(key);
    setTimeout(() => {
      pendingBots.delete(key);
      const current = rooms.get(room.code);
      if (current === undefined) return;
      if (current.game.phase !== 'trick_review') return;
      if (!allSeatsAreBots(current)) return;
      const prevGame = current.game;
      const r = applyToRoom(current, { kind: 'advance_trick' });
      if (!r.ok) return;
      r.room.log = current.log;
      logEventEffect(r.room, prevGame, r.room.game, { kind: 'advance_trick' });
      rooms.set(current.code, r.room);
      broadcastRoom(r.room);
    }, ALL_BOT_TRICK_REVIEW_MS);
    return;
  }
  // During the 'dealing' phase, bots act on their revealed-prefix
  // hand — strong shapes declare immediately, singles wait — and the
  // deal-driver loop emits `reveal_card` events on a timer. No
  // suppression needed.
  // Each bot seat asks its bot once (on a bot thread, botThreads.ts); a
  // seat already waiting on an answer is skipped -- when that answer comes
  // back to a table that has moved on, it asks again (see botMove).
  for (const s of findBotSeats(room)) {
    const key = `${room.code}:${s}`;
    if (pendingBots.has(key)) continue;
    pendingBots.add(key);
    botMove(room.code, s, Date.now() + 500 + Math.random() * 500);
  }
}

// A bot move (2026-12-19): ask the bot on a thread, then act no sooner
// than `notBefore` (bots take half a second to a second, so play reads
// naturally). The answer stands only for the state it was given: if the
// table changed meanwhile (a card dealt, a human's play, the seat taken
// or given to another bot), the bot is asked again about the table as it
// is now. Logs any move that took more than SLOW_BOT_MS.
const SLOW_BOT_MS = 2000;

function botMove(code: string, s: Seat, notBefore: number): void {
  const key = `${code}:${s}`;
  const room = rooms.get(code);
  if (room === undefined || !findBotSeats(room).includes(s)) {
    pendingBots.delete(key);
    return;
  }
  const game = room.game;
  const botType = botTypeForSeat(room, s);
  const unchanged = (cur: Room | undefined): cur is Room =>
    cur !== undefined && cur.game === game && findBotSeats(cur).includes(s) && botTypeForSeat(cur, s) === botType;
  botRunner.decide({ game, seat: s, botType }).then(
    ({ action, ms }) => {
      if (ms > SLOW_BOT_MS) console.log(`[bot ${s}] ${botType} at ${code} took ${Math.round(ms)} ms`);
      if (process.env.BOT_DEBUG === '1') console.log(`[bot ${s}] ${botType} action=${action.kind} (${Math.round(ms)} ms)`);
      const act = (): void => {
        const cur = rooms.get(code);
        if (!unchanged(cur)) {
          botMove(code, s, notBefore);
          return;
        }
        pendingBots.delete(key);
        const event = botActionToEvent(action, s);
        if (event === null) return; // 'wait': a later state change asks again
        const prevGame = cur.game;
        const r = applyToRoom(cur, event);
        if (!r.ok) {
          console.error(`[bot ${s}] play rejected: ${r.error}`, 'event=', JSON.stringify(event));
          return;
        }
        logEventEffect(
          r.room,
          prevGame,
          r.room.game,
          { kind: event.kind, seat: s, cards: 'cards' in event ? event.cards : undefined },
          r.notice,
        );
        rooms.set(cur.code, r.room);
        broadcastRoom(r.room);
      };
      // A 'wait' is settled at once; a move waits out the pacing delay.
      const delay = action.kind === 'wait' ? 0 : notBefore - Date.now();
      if (delay > 0) setTimeout(act, delay);
      else act();
    },
    (err: unknown) => {
      pendingBots.delete(key);
      console.error(`[bot ${s}] ${botType} at ${code} failed:`, err);
    },
  );
}

function botActionToEvent(
  action: BotAction,
  seat: Seat,
): Parameters<typeof applyEvent>[1] | null {
  switch (action.kind) {
    case 'declare':
      return { kind: 'declare', seat, cards: action.cards };
    case 'pick_up_kitty':
      return { kind: 'pick_up_kitty', seat };
    case 'replace_kitty':
      return { kind: 'replace_kitty', seat, cards: action.cards };
    case 'play_cards':
      return { kind: 'play_cards', seat, cards: action.cards };
    case 'wait':
      return null;
  }
}

function send(clientId: string, msg: ServerMessage): void {
  const ws = sockets.get(clientId);
  if (ws === undefined) return;
  if (ws.readyState !== ws.OPEN) return;
  ws.send(encode(msg));
}

function broadcastRoom(room: Room): void {
  const view = roomView(room, clients);
  const spectateHands = collectAllHands(room);
  for (let s = 0; s < room.game.config.numPlayers; s++) {
    const occ = room.seating[s];
    if (occ === null || occ === undefined) continue;
    if (occ.kind !== 'human') continue;
    send(occ.clientId, { kind: 'room_state', room: view });
    const client = clients.get(occ.clientId);
    if (client !== undefined) {
      send(occ.clientId, { kind: 'private_state', state: privateStateFor(room, client) });
      // Nobody sees other hands at a ranked table.
      if (client.spectating && room.ranked !== true) {
        send(occ.clientId, { kind: 'spectate_state', hands: spectateHands });
      }
    }
  }
  // Also notify spectators (clients in the room but not seated).
  for (const c of clients.values()) {
    if (c.roomCode !== room.code) continue;
    if (c.seat !== null) continue;
    send(c.id, { kind: 'room_state', room: view });
    send(c.id, { kind: 'private_state', state: null });
    if (c.spectating && room.ranked !== true) {
      send(c.id, { kind: 'spectate_state', hands: spectateHands });
    }
  }
  // After every state broadcast, schedule any pending bot actions.
  scheduleBotActions(room);
}

// Snapshot of every seat's cards. Used to power spectate mode. During
// the 'dealing' phase, only reveal as many cards per seat as the engine
// has dealt so far (cardsDealtBySeat), so spectators see the deal
// animate one card at a time just like regular players.
function collectAllHands(
  room: Room,
): Readonly<Record<Seat, ReadonlyArray<Card>>> {
  const ch = room.game.currentHand;
  const out: Record<Seat, ReadonlyArray<Card>> = {};
  const dealing = room.game.phase === 'dealing';
  for (let s = 0; s < room.game.config.numPlayers; s++) {
    if (ch === null) {
      out[s] = [];
      continue;
    }
    const full = ch.hands[s] ?? [];
    if (dealing) {
      const dealt = ch.cardsDealtBySeat[s] ?? 0;
      out[s] = full.slice(0, dealt);
    } else {
      out[s] = [...full];
    }
  }
  return out;
}

// --- ranked mode ------------------------------------------------------------

function hasHumans(room: Room): boolean {
  return Object.values(room.seating).some((o) => o?.kind === 'human');
}

function isLive(room: Room): boolean {
  return room.game.phase !== 'between_hands' && room.game.phase !== 'game_over';
}

// Takes a player out of their seat. At a ranked table mid-hand a bot takes
// it over, so the others can finish the hand (it goes unrated: the seating
// changed); a ranked table left with no humans is closed. Returns false
// when the room was closed (nothing left to broadcast).
function vacateSeat(room: Room, clientId: string): boolean {
  const seat = findClientSeat(room, clientId);
  if (seat !== null) {
    if (room.ranked === true && isLive(room)) {
      room.seating[seat] = { kind: 'bot', name: `Bot ${seat}`, botType: drawRankedBot(Math.random) };
      appendLog(room, 'A player left; a bot finishes the hand for them.');
    } else {
      room.seating[seat] = null;
    }
  }
  if (room.ranked === true && !hasHumans(room)) {
    rooms.delete(room.code);
    return false;
  }
  return true;
}

// Seats one or two ranked players at a fresh table (ranked.ts draws the
// trump number, seats and bots) and deals its hand shortly after. A lone
// player whose earlier table's duplicate is due replays that instead;
// otherwise a lone player's new table queues its own duplicate.
function startRankedTable(ids: ReadonlyArray<string>): void {
  const solo = ids.length === 1 ? ids[0]! : undefined;
  const soloEntry = solo === undefined ? undefined : rankedPool.get(solo);
  const dueAt = soloEntry?.mirrors.findIndex((m) => m.due <= soloEntry.hands) ?? -1;
  let plan: RankedPlan;
  let seed: number;
  let lockoutSeed: number;
  let pair: { id: string; half: 0 | 1 } | undefined;
  if (soloEntry !== undefined && dueAt >= 0) {
    const m = soloEntry.mirrors.splice(dueAt, 1)[0]!;
    plan = {
      level: m.level,
      seats: m.seats.map((s) => (s.kind === 'human' ? { kind: 'human', clientId: solo! } : s)),
      landlord: m.landlord,
    };
    ({ seed, lockoutSeed } = m);
    pair = { id: m.id, half: 1 };
  } else {
    plan = planRankedTable(ids, Math.random);
    seed = nextSeed();
    lockoutSeed = nextSeed();
    if (soloEntry !== undefined) {
      pair = { id: generateId(), half: 0 };
      soloEntry.mirrors.push({
        id: pair.id,
        seed,
        lockoutSeed,
        level: plan.level,
        seats: mirrorSeats(plan.seats),
        // The landlord's seat stays: the role stays with the cards.
        landlord: plan.landlord,
        due: soloEntry.hands + RANKED_MIRROR_GAP,
      });
      if (soloEntry.mirrors.length > RANKED_MIRRORS_KEPT) soloEntry.mirrors.shift();
    }
  }
  const code = `RANKED-${generateId().slice(0, 6).toUpperCase()}`;
  const room = newRoom(code, { ranked: true, level: plan.level, landlord: plan.landlord });
  room.rankedSeed = seed;
  room.lockoutSeed = lockoutSeed;
  if (pair !== undefined) room.rankedPair = pair;
  plan.seats.forEach((s, seat) => {
    room.seating[seat] =
      s.kind === 'human'
        ? { kind: 'human', clientId: s.clientId }
        : { kind: 'bot', name: `Bot ${seat}`, botType: s.botType };
  });
  rooms.set(code, room);
  for (const id of ids) {
    const c = clients.get(id);
    if (c === undefined) continue;
    const old = c.roomCode === null ? undefined : rooms.get(c.roomCode);
    c.roomCode = code;
    c.seat = findClientSeat(room, id);
    c.spectating = false;
    if (old !== undefined && vacateSeat(old, id)) broadcastRoom(old);
    const entry = rankedPool.get(id);
    if (entry !== undefined) entry.readyAt = Infinity;
  }
  console.log(
    `[ranked] ${code}: ${ids.length} human(s), level ${plan.level}, landlord seat ${plan.landlord}, ` +
      plan.seats.map((s) => (s.kind === 'human' ? 'H' : s.botType)).join(' ') +
      (pair !== undefined ? `, pair ${pair.id} half ${pair.half}` : ''),
  );
  appendLog(room, `Ranked round: trump number ${plan.level}. Your hand is dealt in a moment.`);
  broadcastRoom(room);
  setTimeout(() => {
    const cur = rooms.get(code);
    if (cur === undefined || cur.game.phase !== 'between_hands') return;
    const prevGame = cur.game;
    const r = applyToRoom(cur, { kind: 'start_hand', seed: cur.rankedSeed ?? nextSeed() });
    if (!r.ok) return;
    r.room.log = cur.log;
    logEventEffect(r.room, prevGame, r.room.game, { kind: 'start_hand' });
    rooms.set(code, r.room);
    broadcastRoom(r.room);
    driveIncrementalDeal(code);
  }, RANKED_START_MS);
}

const lastRankedStatus = new Map<string, string>();

function sendRankedStatus(clientId: string, force = false): void {
  const c = clients.get(clientId);
  if (c === undefined) return;
  let players = 0;
  for (const id of rankedPool.keys()) if (clients.get(id)?.connected === true) players++;
  const room = c.roomCode === null ? undefined : rooms.get(c.roomCode);
  const status = { players, waiting: room === undefined || !isLive(room) };
  const text = JSON.stringify(status);
  if (!force && lastRankedStatus.get(clientId) === text) return;
  lastRankedStatus.set(clientId, text);
  send(clientId, { kind: 'ranked_status', status });
}

// Whether a busy ranked player will be free shortly: in the break after
// their hand, or at a table with few tricks left.
function freeSoon(clientId: string, readyAt: number): boolean {
  if (Number.isFinite(readyAt)) return true;
  const c = clients.get(clientId);
  const room = c?.roomCode == null ? undefined : rooms.get(c.roomCode);
  const ch = room?.game.currentHand;
  if (room === undefined || ch === null || ch === undefined) return false;
  const perHand = Math.floor(
    (room.game.config.numDecks * 54 - room.game.config.kittySize) / room.game.config.numPlayers,
  );
  return ch.tricks.length >= perHand - RANKED_NEAR_END_TRICKS;
}

// Once a second: seat everyone who is free, re-paired at random. Free
// players wait (up to RANKED_GATHER_MS) for anyone about to be free.
function rankedTick(): void {
  const now = Date.now();
  const ready: string[] = [];
  let earliest = Infinity;
  let othersSoon = false;
  for (const [id, entry] of rankedPool) {
    const c = clients.get(id);
    if (c === undefined) {
      rankedPool.delete(id);
      lastRankedStatus.delete(id);
      continue;
    }
    if (!c.connected) continue;
    if (entry.readyAt <= now) {
      ready.push(id);
      earliest = Math.min(earliest, entry.readyAt);
    } else if (freeSoon(id, entry.readyAt)) {
      othersSoon = true;
    }
  }
  if (ready.length > 0 && (!othersSoon || now - earliest >= RANKED_GATHER_MS)) {
    for (const group of pairUp(ready, Math.random)) startRankedTable(group);
  }
  for (const id of rankedPool.keys()) sendRankedStatus(id);
}
setInterval(rankedTick, 1000);

function getOrCreateRoom(code: string): Room {
  let room = rooms.get(code);
  if (room === undefined) {
    room = newRoom(code);
    rooms.set(code, room);
  }
  return room;
}

function handleClientMessage(clientId: string, msg: ClientMessage): void {
  const client = clients.get(clientId);
  if (client === undefined) return;

  switch (msg.kind) {
    case 'join': {
      const token = msg.sessionToken;
      if (token !== undefined && token.length > 0) {
        if (!sessions.has(token)) {
          sessions.set(token, clientId);
        }
        client.sessionToken = token;
      }
      // Only vacate the previous room if we're switching rooms. Rejoining
      // the same room (e.g., after a refresh that already migrated us via
      // session token or nickname match) must preserve the existing seat.
      if (client.roomCode !== null && client.roomCode !== msg.roomCode) {
        leaveRoom(clientId);
      }
      // Opening a room leaves ranked mode.
      rankedPool.delete(clientId);
      client.nickname = msg.nickname.slice(0, 32) || 'guest';
      client.roomCode = msg.roomCode;
      const room = getOrCreateRoom(msg.roomCode);
      send(clientId, { kind: 'welcome', clientId });
      broadcastRoom(room);
      return;
    }
    case 'join_ranked': {
      const token = msg.sessionToken;
      if (token !== undefined && token.length > 0) {
        if (!sessions.has(token)) sessions.set(token, clientId);
        client.sessionToken = token;
      }
      client.nickname = msg.nickname.slice(0, 32) || 'guest';
      // Leave a casual room, or a ranked one this client only watches; a
      // ranked player reconnecting keeps their seat.
      const cur = client.roomCode === null ? undefined : rooms.get(client.roomCode);
      if (cur !== undefined && (cur.ranked !== true || findClientSeat(cur, clientId) === null)) {
        leaveRoom(clientId);
      } else if (cur === undefined) {
        client.roomCode = null;
        client.seat = null;
      }
      if (!rankedPool.has(clientId)) rankedPool.set(clientId, { readyAt: Date.now(), hands: 0, mirrors: [] });
      send(clientId, { kind: 'welcome', clientId });
      const room = client.roomCode === null ? undefined : rooms.get(client.roomCode);
      if (room !== undefined) broadcastRoom(room);
      sendRankedStatus(clientId, true);
      return;
    }
    case 'leave': {
      leaveRoom(clientId);
      return;
    }
    case 'take_seat': {
      if (client.roomCode === null) {
        send(clientId, { kind: 'error', error: 'not in a room' });
        return;
      }
      const room = rooms.get(client.roomCode);
      if (room === undefined) return;
      if (refuseRanked(room, clientId)) return;
      if (room.seating[msg.seat] !== null) {
        send(clientId, { kind: 'error', error: 'seat taken' });
        return;
      }
      const prev = findClientSeat(room, clientId);
      if (prev !== null) room.seating[prev] = null;
      room.seating[msg.seat] = { kind: 'human', clientId };
      client.seat = msg.seat;
      broadcastRoom(room);
      return;
    }
    case 'leave_seat': {
      if (client.roomCode === null) return;
      const room = rooms.get(client.roomCode);
      if (room === undefined) return;
      if (refuseRanked(room, clientId)) return;
      const prev = findClientSeat(room, clientId);
      if (prev !== null) {
        room.seating[prev] = null;
        client.seat = null;
        broadcastRoom(room);
      }
      return;
    }
    case 'add_bot': {
      const room = mustRoom(client);
      if (room === null) return;
      if (refuseRanked(room, clientId)) return;
      if (room.seating[msg.seat] !== null) {
        send(clientId, { kind: 'error', error: 'seat taken' });
        return;
      }
      const botType = msg.botType ?? 'lowball';
      // A lobby deployed ahead of this server can offer a bot it lacks.
      if (!BOT_TYPES.includes(botType)) {
        send(clientId, { kind: 'error', error: `unknown bot: ${botType}` });
        return;
      }
      room.seating[msg.seat] = {
        kind: 'bot',
        name: `Bot ${msg.seat} (${botType})`,
        botType,
      };
      broadcastRoom(room);
      return;
    }
    case 'remove_bot': {
      const room = mustRoom(client);
      if (room === null) return;
      if (refuseRanked(room, clientId)) return;
      const occ = room.seating[msg.seat];
      if (occ !== null && occ !== undefined && occ.kind === 'bot') {
        room.seating[msg.seat] = null;
        broadcastRoom(room);
      }
      return;
    }
    case 'start_hand': {
      const room = mustRoom(client);
      if (room === null) return;
      if (refuseRanked(room, clientId)) return;
      for (let s = 0; s < room.game.config.numPlayers; s++) {
        if (room.seating[s] === null) {
          send(clientId, {
            kind: 'error',
            error: `seat ${s} is empty — fill with a player or bot first`,
          });
          return;
        }
      }
      const seed = nextSeed();
      const prevGame = room.game;
      const r = applyToRoom(room, { kind: 'start_hand', seed });
      if (!r.ok) {
        send(clientId, { kind: 'error', error: r.error });
        return;
      }
      // Carry log forward to the new room object.
      r.room.log = room.log;
      logEventEffect(r.room, prevGame, r.room.game, { kind: 'start_hand' });
      rooms.set(room.code, r.room);
      broadcastRoom(r.room);
      // Drive incremental deal → finish_dealing → release_lockout.
      driveIncrementalDeal(room.code);
      return;
    }
    case 'declare': {
      forwardSeatEvent(clientId, (seat) => ({
        kind: 'declare',
        seat,
        cards: msg.cards,
      }));
      return;
    }
    case 'release_lockout': {
      const room = mustRoom(client);
      if (room === null) return;
      if (refuseRanked(room, clientId)) return;
      const prevGame = room.game;
      const r = applyToRoom(room, { kind: 'release_lockout', seed: nextSeed() });
      if (!r.ok) {
        send(clientId, { kind: 'error', error: r.error });
        return;
      }
      logEventEffect(r.room, prevGame, r.room.game, { kind: 'release_lockout' });
      rooms.set(room.code, r.room);
      broadcastRoom(r.room);
      return;
    }
    case 'pick_up_kitty': {
      forwardSeatEvent(clientId, (seat) => ({ kind: 'pick_up_kitty', seat }));
      return;
    }
    case 'replace_kitty': {
      forwardSeatEvent(clientId, (seat) => ({
        kind: 'replace_kitty',
        seat,
        cards: msg.cards,
      }));
      return;
    }
    case 'play_cards': {
      forwardSeatEvent(clientId, (seat) => ({
        kind: 'play_cards',
        seat,
        cards: msg.cards,
      }));
      return;
    }
    case 'set_spectate': {
      const room = mustRoom(client);
      // Nobody sees other hands at a ranked table.
      client.spectating = msg.on && room?.ranked !== true;
      if (room !== null && room.ranked !== true) {
        send(clientId, {
          kind: 'spectate_state',
          hands: msg.on ? collectAllHands(room) : null,
        });
      } else {
        send(clientId, { kind: 'spectate_state', hands: null });
      }
      return;
    }
    case 'advance_trick': {
      const room = mustRoom(client);
      if (room === null) return;
      const prevGame = room.game;
      const r = applyToRoom(room, { kind: 'advance_trick' });
      if (!r.ok) {
        send(clientId, { kind: 'error', error: r.error });
        return;
      }
      logEventEffect(r.room, prevGame, r.room.game, { kind: 'advance_trick' });
      rooms.set(room.code, r.room);
      broadcastRoom(r.room);
      return;
    }
    case 'reset_game': {
      const room = mustRoom(client);
      if (room === null) return;
      if (refuseRanked(room, clientId)) return;
      const fresh = {
        ...room,
        game: createGame({ ...defaultV1Config(), incrementalDeal: true }),
        log: room.log,
      };
      appendLog(fresh, '🔄 Game reset — starting fresh.');
      rooms.set(room.code, fresh);
      broadcastRoom(fresh);
      return;
    }
    case 'chat_message': {
      const room = mustRoom(client);
      if (room === null) return;
      const text = msg.text.slice(0, 300).trim();
      if (text === '') return;
      appendLog(room, text, client.nickname);
      broadcastRoom(room);
      return;
    }
  }
}

// The server seats and starts ranked tables; players can only play.
function refuseRanked(room: Room, clientId: string): boolean {
  if (room.ranked !== true) return false;
  send(clientId, { kind: 'error', error: 'not available at a ranked table' });
  return true;
}

function mustRoom(client: Client): Room | null {
  if (client.roomCode === null) return null;
  return rooms.get(client.roomCode) ?? null;
}

function forwardSeatEvent(
  clientId: string,
  build: (seat: Seat) => Parameters<typeof applyToRoom>[1],
): void {
  const client = clients.get(clientId);
  if (client === undefined) return;
  if (client.roomCode === null) {
    send(clientId, { kind: 'error', error: 'not in a room' });
    return;
  }
  const room = rooms.get(client.roomCode);
  if (room === undefined) return;
  const seat = findClientSeat(room, clientId);
  if (seat === null) {
    send(clientId, { kind: 'error', error: 'not seated' });
    return;
  }
  const ev = build(seat);
  const prevGame = room.game;
  const r = applyToRoom(room, ev);
  if (!r.ok) {
    send(clientId, { kind: 'error', error: r.error });
    return;
  }
  logEventEffect(
    r.room,
    prevGame,
    r.room.game,
    {
      kind: ev.kind,
      seat,
      cards: 'cards' in ev ? ev.cards : undefined,
    },
    r.notice,
  );
  rooms.set(room.code, r.room);
  broadcastRoom(r.room);
}

function leaveRoom(clientId: string): void {
  const client = clients.get(clientId);
  if (client === undefined) return;
  // Leaving also leaves ranked mode.
  rankedPool.delete(clientId);
  lastRankedStatus.delete(clientId);
  if (client.roomCode === null) return;
  const room = rooms.get(client.roomCode);
  // Clear first, so the room's last broadcast doesn't go to this client.
  client.roomCode = null;
  client.seat = null;
  if (room !== undefined && vacateSeat(room, clientId)) broadcastRoom(room);
}

const http = createServer((req, res) => {
  if (req.url === '/health') {
    res.writeHead(200, { 'content-type': 'text/plain' });
    res.end('ok');
    return;
  }
  // Public aggregate results for the web app's /stats page. Readable from
  // any origin: it holds only per-matchup totals.
  if (req.method === 'GET' && (req.url === '/stats' || req.url?.startsWith('/stats?'))) {
    res.writeHead(200, {
      'content-type': 'application/json',
      'cache-control': 'no-store',
      'access-control-allow-origin': '*',
    });
    res.end(JSON.stringify(results.summary()));
    return;
  }
  res.writeHead(404);
  res.end();
});

const ALLOWED_ORIGINS = (process.env.ALLOWED_ORIGINS ?? '')
  .split(',')
  .map((s) => s.trim())
  .filter((s) => s.length > 0);

const wss = new WebSocketServer({
  server: http,
  path: '/ws',
  verifyClient: ({ origin }, cb) => {
    if (ALLOWED_ORIGINS.length === 0) return cb(true);
    if (origin === undefined || origin === '') return cb(true);
    if (ALLOWED_ORIGINS.includes(origin)) return cb(true);
    cb(false, 403, 'origin not allowed');
  },
});

wss.on('connection', (socket) => {
  // ctx.clientId can be reassigned if the first 'join' message includes a
  // known sessionToken — the socket then "becomes" the existing client.
  const ctx = { clientId: generateId() };
  clients.set(ctx.clientId, {
    id: ctx.clientId,
    nickname: 'guest',
    roomCode: null,
    seat: null,
    connected: true,
    sessionToken: null,
    spectating: false,
  });
  sockets.set(ctx.clientId, socket);

  socket.on('message', (raw) => {
    let msg;
    try {
      msg = decodeClient(String(raw));
    } catch (e) {
      send(ctx.clientId, { kind: 'error', error: String(e) });
      return;
    }

    // On the first 'join', attempt to migrate this socket onto an
    // existing client identity in priority order:
    //   1. Matching sessionToken (same browser/tab reconnect).
    //   2. Matching nickname in the same room (cross-browser rejoin —
    //      "usernames are unique accounts").
    if (msg.kind === 'join' || msg.kind === 'join_ranked') {
      let existingId: string | undefined;

      const token = msg.sessionToken;
      if (token !== undefined && token.length > 0) {
        const candidate = sessions.get(token);
        if (candidate !== undefined && candidate !== ctx.clientId) {
          existingId = candidate;
        }
      }

      // (A ranked join reclaims an identity by session token only.)
      if (existingId === undefined && msg.kind === 'join') {
        const wantedName = msg.nickname.trim().toLowerCase();
        if (wantedName.length > 0) {
          for (const c of clients.values()) {
            if (c.id === ctx.clientId) continue;
            if (c.roomCode !== msg.roomCode) continue;
            if (c.nickname.trim().toLowerCase() === wantedName) {
              existingId = c.id;
              break;
            }
          }
        }
      }

      if (existingId !== undefined) {
        // Kick the prior socket (if any) so it doesn't keep sending events.
        const oldSocket = sockets.get(existingId);
        if (oldSocket !== undefined && oldSocket !== socket) {
          try {
            oldSocket.close(1000, 'replaced');
          } catch {
            // ignore
          }
        }
        const tempId = ctx.clientId;
        clients.delete(tempId);
        sockets.delete(tempId);
        sockets.set(existingId, socket);
        ctx.clientId = existingId;
        const existing = clients.get(existingId);
        if (existing !== undefined) {
          existing.connected = true;
        }
        const t = disconnectTimers.get(existingId);
        if (t !== undefined) {
          clearTimeout(t);
          disconnectTimers.delete(existingId);
        }
      }
    }

    try {
      handleClientMessage(ctx.clientId, msg);
    } catch (e) {
      send(ctx.clientId, { kind: 'error', error: String(e) });
    }
  });

  socket.on('close', () => {
    const c = clients.get(ctx.clientId);
    if (c === undefined) return;
    // If a newer socket has already taken over this client identity, the
    // identity is still in use — don't mark disconnected or schedule cleanup.
    if (sockets.get(ctx.clientId) !== socket) return;
    c.connected = false;
    sockets.delete(ctx.clientId);
    if (c.roomCode !== null) {
      const room = rooms.get(c.roomCode);
      if (room !== undefined) broadcastRoom(room);
    }
    // Schedule full cleanup after the grace period.
    const id = ctx.clientId;
    const timer = setTimeout(() => {
      const stillThere = clients.get(id);
      if (stillThere === undefined) return;
      if (stillThere.connected) return;
      // Free the seat if still held (a bot takes it over at a ranked
      // table mid-hand), and leave ranked mode.
      rankedPool.delete(id);
      lastRankedStatus.delete(id);
      if (stillThere.roomCode !== null) {
        const room = rooms.get(stillThere.roomCode);
        if (room !== undefined && vacateSeat(room, id)) broadcastRoom(room);
      }
      if (stillThere.sessionToken !== null) {
        sessions.delete(stillThere.sessionToken);
      }
      clients.delete(id);
      disconnectTimers.delete(id);
    }, DISCONNECT_GRACE_MS);
    disconnectTimers.set(ctx.clientId, timer);
  });
});

http.listen(PORT, () => {
  console.log(`tractor ws server listening on :${PORT}`);
});

function generateId(): string {
  return (
    Math.random().toString(36).slice(2, 10) +
    Math.random().toString(36).slice(2, 10)
  );
}
