// Who a human seat is, for ratings and player counts: their nickname, so
// the same name played from different browsers or devices (each with its
// own session token) counts as one player. Names match ignoring case and
// surrounding or repeated spaces. A seat recorded without a name (casual
// hands before 2026-12-17) falls back to its browser's id.
//
// Keys are short hashes, like browser ids, so names never appear as keys.
import { createHash } from 'node:crypto';

export function normalizeName(name: string): string {
  return name.normalize('NFKC').trim().replace(/\s+/g, ' ').toLowerCase();
}

export function humanKey(seat: { readonly player: string; readonly name?: string }): string {
  const name = seat.name === undefined ? '' : normalizeName(seat.name);
  if (name === '') return seat.player;
  return createHash('sha256').update(`tractor-name:${name}`).digest('hex').slice(0, 12);
}
