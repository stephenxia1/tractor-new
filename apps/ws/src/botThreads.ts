// Bot decisions on worker threads (2026-12-19). The server used to ask
// every bot for its move on its one thread: a search bot's move (smart-v18
// about half a second, worst cases several seconds; smart-v36 more) froze
// every table on the server while it thought. Now each request goes to a
// thread, and the main thread only applies the answer.
//
// Two lanes, so a fast bot's move never waits behind a slow search:
//   - slow: the search bots (smart-*, *-search), BOT_THREADS_SLOW threads;
//   - fast: everything else (rules, light search, plain neural policies),
//     BOT_THREADS_FAST threads.
// Within a lane a request goes to the thread with the fewest waiting.
// BOT_THREADS_FAST=0 (or BOT_THREADS=inline) answers on the main thread
// instead, as before.
//
// A thread that dies fails its waiting requests and is replaced.
import { Worker } from 'node:worker_threads';
import { pickBotAction, type BotAction, type BotType, type GameState, type Seat } from '@tractor/engine';

export type BotRequest = { readonly game: GameState; readonly seat: Seat; readonly botType: BotType };
export type BotReply = { readonly action: BotAction; readonly ms: number };
export type WorkerReply =
  | { readonly id: number; readonly action: BotAction; readonly ms: number }
  | { readonly id: number; readonly error: string; readonly ms: number };

export type Lane = 'fast' | 'slow';

// Search bots: the smart-* family (determinized search) and the neural
// bots with search. The rest answer in milliseconds.
export function laneFor(t: BotType): Lane {
  return t.startsWith('smart') || t.endsWith('-search') ? 'slow' : 'fast';
}

export interface BotRunner {
  decide(req: BotRequest): Promise<BotReply>;
  close(): Promise<void>;
}

// Answers on the calling thread (tests; BOT_THREADS=inline).
export function inlineRunner(): BotRunner {
  return {
    decide(req) {
      const t0 = performance.now();
      try {
        return Promise.resolve({ action: pickBotAction(req.game, req.seat, req.botType), ms: performance.now() - t0 });
      } catch (e) {
        return Promise.reject(e);
      }
    },
    close: () => Promise.resolve(),
  };
}

type Waiting = { resolve: (r: BotReply) => void; reject: (e: Error) => void };

class Thread {
  private worker: Worker;
  readonly waiting = new Map<number, Waiting>();
  private closing = false;

  constructor(
    private readonly name: string,
    private readonly url: URL,
  ) {
    this.worker = this.spawn();
  }

  private spawn(): Worker {
    // botWorker.mjs loads the TypeScript worker through tsx.
    const w = new Worker(this.url, { name: this.name });
    w.on('message', (m: WorkerReply) => {
      const p = this.waiting.get(m.id);
      if (p === undefined) return;
      this.waiting.delete(m.id);
      if ('error' in m) p.reject(new Error(m.error));
      else p.resolve({ action: m.action, ms: m.ms });
    });
    w.on('error', (e) => console.error(`[bot thread ${this.name}] error:`, e));
    w.on('exit', (code) => {
      const lost = [...this.waiting.values()];
      this.waiting.clear();
      for (const p of lost) p.reject(new Error(`bot thread ${this.name} exited (${code})`));
      if (this.closing) return;
      console.error(`[bot thread ${this.name}] exited with code ${code}; starting a new one`);
      this.worker = this.spawn();
    });
    return w;
  }

  post(id: number, req: BotRequest, p: Waiting): void {
    this.waiting.set(id, p);
    this.worker.postMessage({ id, req });
  }

  async close(): Promise<void> {
    this.closing = true;
    await this.worker.terminate();
  }
}

export function threadRunner(threads: { readonly fast: number; readonly slow: number }): BotRunner {
  const url = new URL('./botWorker.mjs', import.meta.url);
  const lanes: Record<Lane, Thread[]> = {
    fast: Array.from({ length: Math.max(1, threads.fast) }, (_, i) => new Thread(`fast-${i}`, url)),
    slow: Array.from({ length: Math.max(1, threads.slow) }, (_, i) => new Thread(`slow-${i}`, url)),
  };
  let nextId = 1;
  return {
    decide(req) {
      const lane = lanes[laneFor(req.botType)];
      let t = lane[0]!;
      for (const u of lane) if (u.waiting.size < t.waiting.size) t = u;
      const id = nextId++;
      return new Promise<BotReply>((resolve, reject) => t.post(id, req, { resolve, reject }));
    },
    async close() {
      await Promise.all([...lanes.fast, ...lanes.slow].map((t) => t.close()));
    },
  };
}

// The server's runner, from the environment.
export function runnerFromEnv(env: NodeJS.ProcessEnv = process.env): BotRunner {
  const n = (v: string | undefined, d: number): number => {
    const x = Number(v);
    return v !== undefined && v !== '' && Number.isFinite(x) && x >= 0 ? Math.floor(x) : d;
  };
  const fast = n(env.BOT_THREADS_FAST, 1);
  const slow = n(env.BOT_THREADS_SLOW, 2);
  if (env.BOT_THREADS === 'inline' || fast === 0) return inlineRunner();
  return threadRunner({ fast, slow });
}
