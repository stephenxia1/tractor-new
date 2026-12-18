// The bots' fixed ratings (ratings.ts), from duplicate-deal matches between
// the lobby's bots on 2026-12-18: research/src/eloMatch.ts, 12,900 deals
// (a game's first hand, both teams at level 2, each bot declaring and
// burying for itself), fitted by least squares with smart-v18, smart-v34
// and smart-v35 averaging 2000. 95% intervals from a bootstrap over deals.
//
// Every non-anchor bot played all three anchors: 1000 deals per anchor
// pair, 600 per RL policy bot, 300 per search bot. One number per bot is
// an approximation: rl-zero-main2 beats smart-v35 by 0.25 levels a hand
// (the fit agrees) but smart-v18 and smart-v34 by only 0.35 (the fit says
// 0.46). `random` was fitted apart: its 1.3-1.6 level losses are past where
// the linear scale holds, and it is placed from its mean result against
// the anchors. Only ranked hands are rated, and ranked tables seat only
// rl-zero-main2 and the three smart bots.
export const BOT_RATINGS: Readonly<Record<string, { rating: number; low: number; high: number }>> = {
  'rl-zero-main2': { rating: 2389, low: 2364, high: 2418 },
  'rl-zero-soft10k-search': { rating: 2199, low: 2166, high: 2235 },
  'rl-zero-search': { rating: 2159, low: 2122, high: 2193 },
  'rl-v2': { rating: 2142, low: 2116, high: 2168 },
  'smart-v35': { rating: 2142, low: 2130, high: 2153 },
  'rl-zero-soft10k': { rating: 2129, low: 2107, high: 2158 },
  'rl-zero': { rating: 2121, low: 2097, high: 2150 },
  'smart-v18': { rating: 1929, low: 1919, high: 1939 },
  'smart-v34': { rating: 1929, low: 1918, high: 1941 },
  random: { rating: 615, low: 579, high: 651 },
};

// The defenders' own edge, in levels a hand (each way: defenders expect
// 1.22 levels more than attackers in a game's first hand, where the first
// declaration decides the landlord), and the spread of a hand's levels
// around what the ratings expect (both from the same fit).
export const DEFEND = 0.61;
export const HAND_SD = 0.974;
