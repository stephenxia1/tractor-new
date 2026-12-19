// Entry point of a bot thread (botThreads.ts). Node 20 does not run a
// worker's TypeScript through tsx when given `--import tsx`, so this plain
// module loads botWorker.ts with tsx's own API.
import { tsImport } from 'tsx/esm/api';

await tsImport('./botWorker.ts', import.meta.url);
