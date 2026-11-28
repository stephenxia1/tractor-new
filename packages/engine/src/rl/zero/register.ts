// Installs the PPO research agent trained from zero as the `rl-zero` bot,
// and the same agent with a later checkpoint's weights as `rl-zero-soft10k`.
//
// Import this once, for its side effect, from any Node entry point that
// plays games (the ws server, offline matches):
//
//   import '@tractor/engine/rl/zero/register';
//
// Separate from `bot.ts` because loading weights needs `node:fs`, while
// `bot.ts` is reachable from the web app's client bundle. Selecting
// `rl-zero` without this import throws with that instruction.

import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { registerZeroAgent, registerZeroSearchAgent, registerZeroSoftAgents } from '../../bot';

import { makeZeroAgent, makeZeroSearchAgent } from './agent';
import { DEFAULT_SEARCH, type SearchConfig } from './search';

// TRACTOR_ZERO_WEIGHTS points at another export's directory (tests, a
// checkpoint being tried out); unset, the weights shipped beside this file.
const weightsDir = process.env.TRACTOR_ZERO_WEIGHTS || undefined;
registerZeroAgent(makeZeroAgent({ weightsDir }));

// `rl-zero-search`. Its cost is linear in worlds x top-k; the defaults are
// the setting the research evaluation measured (8 worlds, top 3, searched
// below 0.99 confidence), overridable without a new bot type.
const envNum = (name: string, fallback: number): number => {
  const raw = process.env[name];
  const n = raw === undefined || raw === '' ? NaN : Number(raw);
  return Number.isFinite(n) && n >= 0 ? n : fallback;
};
const search: SearchConfig = {
  worlds: Math.max(1, Math.floor(envNum('TRACTOR_ZERO_SEARCH_WORLDS', DEFAULT_SEARCH.worlds))),
  topK: Math.max(2, Math.floor(envNum('TRACTOR_ZERO_SEARCH_TOP_K', DEFAULT_SEARCH.topK))),
  extraTricks: Math.floor(envNum('TRACTOR_ZERO_SEARCH_EXTRA_TRICKS', DEFAULT_SEARCH.extraTricks)),
  confident: envNum('TRACTOR_ZERO_SEARCH_CONFIDENT', DEFAULT_SEARCH.confident),
};
registerZeroSearchAgent(makeZeroSearchAgent({ weightsDir, search }));

// `rl-zero-soft10k` and `rl-zero-soft10k-search`: the research run
// zero2-c1e4-soft-long at step 10000, exported into ./soft10k
// (`python -m tractor.export_ts <checkpoint> .../rl/zero/soft10k`). Same
// networks and search as rl-zero; only the weights differ. The two share
// one load (weights are cached per directory), about 44 MB.
// TRACTOR_ZERO_SOFT_WEIGHTS overrides the directory, as above.
const softDir =
  process.env.TRACTOR_ZERO_SOFT_WEIGHTS || join(dirname(fileURLToPath(import.meta.url)), 'soft10k');
registerZeroSoftAgents(
  makeZeroAgent({ weightsDir: softDir }),
  makeZeroSearchAgent({ weightsDir: softDir, search }),
);
