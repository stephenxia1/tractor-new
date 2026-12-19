// A bot thread (2026-12-19): answers "what does this bot do here?" off the
// server's main thread, so a slow bot (a search taking seconds) never
// holds up the other tables, the deal timers or anyone's websocket.
//
// The bots keep no memory between calls (module-level state in the
// engine is lazily loaded weights, pure caches and diagnostic counters),
// so any thread can answer any request.
import { parentPort } from 'node:worker_threads';
// The same side-effect imports as the server: they install the neural
// bots, which read their weights from disk on first use.
import '@tractor/engine/rl/v2/register';
import '@tractor/engine/rl/zero/register';
import { pickBotAction } from '@tractor/engine';
import type { BotRequest, WorkerReply } from './botThreads';

const port = parentPort;
if (port === null) throw new Error('botWorker.ts runs as a worker thread');

port.on('message', (m: { id: number; req: BotRequest }) => {
  const t0 = performance.now();
  let reply: WorkerReply;
  try {
    const action = pickBotAction(m.req.game, m.req.seat, m.req.botType);
    reply = { id: m.id, action, ms: performance.now() - t0 };
  } catch (e) {
    reply = { id: m.id, error: e instanceof Error ? (e.stack ?? e.message) : String(e), ms: performance.now() - t0 };
  }
  port.postMessage(reply);
});
