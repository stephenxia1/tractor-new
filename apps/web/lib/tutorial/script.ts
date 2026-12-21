// The tutorial, beat by beat (2026-12-21). It plays the scripted hand
// (hand.ts) on the real table and explains it in short boxes pointing at
// the part of the screen that matters: the goal first, then one rule per
// trick, and only what a first hand needs. (Declaring trump yourself,
// burying the kitty, throws, the level table: left for later.)
//
// Beats run in order. 'say': a box with a Next button. 'auto': the next
// `count` scripted events, `pace` ms apart (other players' plays). 'you':
// the next event is your play; the box tells you what to click and waits.
// 'advance': waits for you to press the table's own "Next trick" button.
// Targets are data-tut names in RoomScreen: table, hand, actions, trump,
// meter, points, seat-N, play-N.
import { EVENTS, FINAL_POINTS } from './hand';
import { KITTY_POINTS, replay } from './game';

export type Coach = {
  readonly target: string | null;
  readonly title: string;
  readonly text: string;
};

export type Beat =
  | { readonly kind: 'say'; readonly coach: Coach; readonly button?: string }
  | { readonly kind: 'auto'; readonly count: number; readonly pace: number }
  | { readonly kind: 'you'; readonly coach: Coach; readonly hint: string }
  | { readonly kind: 'advance'; readonly coach: Coach }
  | { readonly kind: 'end'; readonly coach: Coach };

// The tricks: the index of each one's first play and of the advance after it.
const SETUP = 4; // Cal declares, the lockout ends, Cal takes and buries the kitty
export const TRICKS: ReadonlyArray<{ readonly start: number; readonly advance: number }> = (() => {
  const out: Array<{ start: number; advance: number }> = [];
  let start = SETUP;
  EVENTS.forEach((e, i) => {
    if (i >= SETUP && e.k === 'advance') {
      out.push({ start, advance: i });
      start = i + 1;
    }
  });
  return out;
})();

// Your team's points once trick `k` (0-based) has been cleared.
export const pointsAfter = (k: number): number => replay(TRICKS[k]!.advance + 1).currentHand!.attackerPoints;

const LAST = TRICKS.length - 1;
const lastTrick = TRICKS[LAST]!;
// Plays in the last trick before yours.
const LAST_BEFORE_YOU = EVENTS.slice(lastTrick.start, lastTrick.advance).findIndex((e) => e.s === 0);

const say = (target: string | null, title: string, text: string, button?: string): Beat => ({
  kind: 'say',
  coach: { target, title, text },
  ...(button !== undefined ? { button } : {}),
});
const auto = (count: number, pace: number): Beat => ({ kind: 'auto', count, pace });
const you = (title: string, text: string, hint: string): Beat => ({
  kind: 'you',
  coach: { target: 'hand', title, text },
  hint,
});
const next = (text = 'Click Next trick to clear the table.'): Beat => ({
  kind: 'advance',
  coach: { target: 'actions', title: 'Next trick', text },
});

export const BEATS: ReadonlyArray<Beat> = [
  say(
    null,
    'Let’s play Tractor',
    'Tractor is a card game for two teams of two. In each hand, one team tries to win 80 points and the other team tries to stop them. Let’s play one hand together: you make the plays, and we’ll explain each one.',
    'Start',
  ),
  say('table', 'The table', 'You play with Partner, against Ben and Cal. Turns go in this order: you, Ben, Partner, Cal, then back to you.'),
  say('hand', 'Your cards', 'These are your 25 cards, sorted by suit.'),

  auto(1, 500),
  say('play-3', 'Trump', 'While the cards were dealt, Cal showed a 2♥. That makes hearts the trump suit for this hand. You’ll see what trump does in a moment.'),
  auto(3, 400),
  say('seat-3', 'Two teams', 'Cal (marked 庄) is the landlord and plays first. Cal and Ben defend. You and Partner attack: your team tries to win points.'),
  say('meter', 'Points', 'Only three kinds of card are worth points: a 5 is worth 5, and a 10 or a King is worth 10. Your team needs 80. This bar shows your team’s points.'),

  // Trick 1: follow suit.
  auto(1, 700),
  you('Follow suit', 'Cal leads the A♣. You must play a club if you have one. Click your 6♣, then press Play.', 'You have a club, so you must play it: click the 6♣, then Play.'),
  auto(2, 900),
  say('play-3', 'The highest card wins', 'Cal’s ace is the highest club, so Cal wins the trick. Only points your team wins count, so Ben’s 10♣ is lost to you.'),
  next(),

  // Trick 2: trump in.
  auto(1, 700),
  you('Trump beats everything', 'Cal leads the K♣, worth 10. You have no clubs left, so you may play any card, even a trump. Trumps (marked with a crown) beat every other suit. Play your 3♥.', 'Play the 3♥, one of your trumps.'),
  auto(2, 900),
  say('play-0', 'You win!', `Your little 3♥ beats every club, so your team wins the trick and its ${pointsAfter(1)} points. Partner saw you winning and added a 10♣. Tip: give points when your side is winning the trick.`),
  say('trump', 'This hand’s trumps', 'The trumps are every heart, every 2 (R = 2), and the jokers. Together they count as one suit.'),
  say('hand', 'Your trumps', 'Your trumps sit at the right end of your hand, weakest to strongest. Your 2s are trumps here, not clubs or diamonds.'),
  next(),

  // Trick 3: a pair.
  you('Pairs', 'You won, so you lead. You can lead one card, or a pair: two identical cards. Click both A♠, then press Play.', 'Lead your pair: click both A♠, then Play.'),
  auto(3, 900),
  say('play-0', 'Pairs beat pairs', `A pair can only be beaten by a higher pair, and no pair of spades beats two aces. Everyone had to play two spades, and Partner added the K♠ and 10♠. Your team has ${pointsAfter(2)} points.`),
  next(),

  // Trick 4: a tractor.
  you('Tractors', 'Two pairs in a row make a tractor, the move the game is named for. Lead your 7♦ 7♦ 8♦ 8♦.', 'Click all four: 7♦ 7♦ 8♦ 8♦, then Play.'),
  auto(3, 900),
  say('play-0', 'Another win', `Only a higher tractor could beat yours. Cal had to play diamonds, so his K♦ is yours too. Your team has ${pointsAfter(3)} points.`),
  next(),

  // The rest of the hand, quickly; then the last trick.
  say('meter', 'Skipping ahead', 'The rest of the hand works the same way, so let’s skip to the last trick.'),
  auto(lastTrick.start - TRICKS[4]!.start, 90),
  say('meter', 'One trick left', `Your team has ${pointsAfter(LAST - 1)} points, already 80 or more. One trick to go.`),
  auto(LAST_BEFORE_YOU, 800),
  you('The last trick', 'Ben leads the 8♠. Play your last card, the 9♠.', 'Play your last card, the 9♠.'),
  say('play-0', 'Last trick won', 'Your 9♠ is the highest spade, so you win the last trick. That earns a bonus: the kitty, the 8 cards Cal set aside at the start of the hand.'),
  next('Click Next trick to finish the hand.'),
  say('points', 'The kitty bonus', `The kitty held ${KITTY_POINTS} points. Because your team won the last trick, they count double: ${2 * KITTY_POINTS} more.`),
  say('meter', 'You win the hand', `Your team finished with ${FINAL_POINTS} points. That’s 80 or more, so your team wins the hand.`),
  say('seat-0', 'Levels', 'Winning moves your team up a level, from 2 to 3 (next to your name). Teams climb from 2 to Ace; the first team to win a hand while defending at Ace wins the game.'),
  {
    kind: 'end',
    coach: {
      target: null,
      title: 'You know the basics',
      text: 'Follow suit, trump when you can’t, give points to your side, and aim for 80. The rest, like declaring trump yourself, you’ll pick up as you play.',
    },
  },
];
