// The bots' fixed ratings (ratings.ts), from duplicate-deal matches
// between the lobby's bots: research/src/eloMatch.ts, fitted by least
// squares with the smart bots smart-v18, smart-v34 and smart-v35
// averaging 2000. PLACEHOLDER until the baseline fit lands.
export const BOT_RATINGS: Readonly<Record<string, { rating: number; low: number; high: number }>> = {};

// The defenders' own edge, in levels a hand, and the spread of a hand's
// levels around what the ratings expect (both from the same fit).
export const DEFEND = 0;
export const HAND_SD = 1.3;
