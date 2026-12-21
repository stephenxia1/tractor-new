'use client';
// The tutorial (2026-12-21): the basic rules in short steps, told through
// one scripted hand (lib/tutorial.ts). Readability first: one idea a step,
// a few short sentences, and the cards themselves.
import Link from 'next/link';
import { Fragment, useCallback, useEffect, useState } from 'react';
import { isTrump, sumPoints } from '@tractor/engine';
import { CardBackSvg, CardSvg } from '../../components/Cards';
import { cardLabel } from '../../lib/cards';
import {
  LEVEL_TABLE,
  NAME,
  ON_YOUR_TEAM,
  STEPS,
  TRUMP,
  handBefore,
  parseCards,
  playOrderFrom,
  type Trick,
  type Visual,
  type Who,
} from '../../lib/tutorial';

// Card names in the text (A♣, 10♦, 2♥) in their suit's colour.
function Rich({ text }: { text: string }) {
  const parts = text.split(/((?:10|[2-9JQKA])[♠♥♦♣])/g);
  return (
    <>
      {parts.map((p, i) =>
        /[♥♦]$/.test(p) && i % 2 === 1 ? (
          <span key={i} className="tut-red">
            {p}
          </span>
        ) : (
          <Fragment key={i}>{p}</Fragment>
        ),
      )}
    </>
  );
}

function Cards({
  codes,
  trump,
  size,
  highlight = [],
}: {
  codes: ReadonlyArray<string>;
  trump: boolean;
  size?: 'small';
  highlight?: ReadonlyArray<string>;
}) {
  const cards = parseCards(codes);
  // Highlight as many copies of each card as listed.
  const left = [...highlight];
  return (
    <span className="tut-cards" role="img" aria-label={cards.map(cardLabel).join(' ')}>
      {cards.map((c, i) => {
        const j = left.indexOf(codes[i]!);
        if (j >= 0) left.splice(j, 1);
        return <CardSvg key={i} card={c} size={size} trump={trump && isTrump(c, TRUMP)} selected={j >= 0} />;
      })}
    </span>
  );
}

function Seats() {
  return (
    <div className="tut-seats" aria-label="Partner across from you, opponents on your left and right">
      <span className="tut-seat mine top">Partner</span>
      <span className="tut-seat theirs left">Left</span>
      <span className="tut-felt" />
      <span className="tut-seat theirs right">Right</span>
      <span className="tut-seat mine bottom">You</span>
    </div>
  );
}

function Name({ who }: { who: Who }) {
  return <span className={`tut-seat ${ON_YOUR_TEAM[who] ? 'mine' : 'theirs'}`}>{NAME[who]}</span>;
}

// A trick as a list in play order: who played what, and who won (with
// the points, when they go to your team).
function TrickView({ trick, leadOnly }: { trick: Trick; leadOnly: boolean }) {
  const order = playOrderFrom(trick.leader);
  const points = sumPoints(order.flatMap((w) => parseCards(trick.plays[w])));
  const ours = ON_YOUR_TEAM[trick.winner] && points > 0;
  return (
    <div className="tut-trick">
      {order.map((w, i) => {
        const shown = !leadOnly || i === 0;
        const won = !leadOnly && w === trick.winner;
        return (
          <div key={w} className={`tut-play${won ? ' won' : ''}`}>
            <Name who={w} />
            {shown ? (
              <Cards codes={trick.plays[w]} trump size="small" />
            ) : (
              <span className="muted">{w === 'you' ? 'your turn' : '…'}</span>
            )}
            <span className="tut-tags">
              {i === 0 && <span className="tut-tag">leads</span>}
              {won && <span className="tut-tag win">{ours ? `wins +${points} points` : 'wins'}</span>}
            </span>
          </div>
        );
      })}
    </div>
  );
}

function Score({ points }: { points: number }) {
  const pct = Math.min(100, (points / 160) * 100);
  return (
    <div className="tut-score">
      <div className="tut-score-text">
        Your team: <strong>{points}</strong> points <span className="muted">(80 to win)</span>
      </div>
      <div className="tut-meter" aria-hidden>
        <div className="tut-meter-fill" style={{ width: `${pct}%` }} />
        <div className="tut-meter-goal" />
      </div>
    </div>
  );
}

function VisualView({ v }: { v: Visual }) {
  switch (v.kind) {
    case 'seats':
      return <Seats />;
    case 'cards':
      return (
        <div className="tut-groups">
          {v.groups.map((g, i) => (
            <figure key={i} className="tut-group">
              <Cards
                codes={g.cards}
                trump={v.trump === true}
                size={g.cards.length > 4 ? 'small' : undefined}
                highlight={g.highlight}
              />
              <figcaption>{g.label}</figcaption>
            </figure>
          ))}
        </div>
      );
    case 'backs':
      return (
        <figure className="tut-group">
          <span className="tut-cards tut-fan">
            {Array.from({ length: v.count }, (_, i) => (
              <CardBackSvg key={i} size="small" />
            ))}
          </span>
          <figcaption>{v.label}</figcaption>
        </figure>
      );
    case 'hand':
      return (
        <div className="tut-hand">
          <Cards codes={v.cards} trump size="small" highlight={v.highlight} />
        </div>
      );
    case 'lead':
      return (
        <>
          <TrickView trick={v.trick} leadOnly />
          <div className="tut-hand">
            <div className="tut-hand-label">Your cards</div>
            <Cards codes={handBefore(v.trick)} trump size="small" highlight={v.highlight} />
          </div>
        </>
      );
    case 'trick':
      return (
        <>
          <TrickView trick={v.trick} leadOnly={false} />
          <Score points={v.trick.score} />
        </>
      );
    case 'score':
      return <Score points={v.points} />;
    case 'levels':
      return (
        <table className="tut-levels">
          <thead>
            <tr>
              <th>Attackers’ points</th>
              <th>Result</th>
            </tr>
          </thead>
          <tbody>
            {LEVEL_TABLE.map((r) => (
              <tr key={r.range} className={r.from <= v.points && v.points <= r.to ? 'here' : ''}>
                <td>{r.range}</td>
                <td>{r.result}</td>
              </tr>
            ))}
          </tbody>
        </table>
      );
  }
}

function stepFromHash(): number {
  const m = /^#(\d+)$/.exec(window.location.hash);
  const n = m === null ? 1 : Number(m[1]);
  return Math.min(Math.max(n, 1), STEPS.length) - 1;
}

export default function TutorialPage() {
  const [i, setI] = useState(0);
  const last = i === STEPS.length - 1;

  useEffect(() => setI(stepFromHash()), []);

  const go = useCallback((n: number) => {
    const next = Math.min(Math.max(n, 0), STEPS.length - 1);
    setI(next);
    window.history.replaceState(null, '', `#${next + 1}`);
    window.scrollTo({ top: 0 });
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent): void => {
      if (e.key === 'ArrowRight') go(i + 1);
      if (e.key === 'ArrowLeft') go(i - 1);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [i, go]);

  const step = STEPS[i]!;
  return (
    <main className="tut">
      <div className="tut-top">
        <Link href="/">← Home</Link>
        <span className="muted">
          Step {i + 1} of {STEPS.length}
        </span>
      </div>
      <div className="tut-progress" aria-hidden>
        <div style={{ width: `${((i + 1) / STEPS.length) * 100}%` }} />
      </div>

      <h1 className="tut-title">{step.title}</h1>
      <div className="tut-text">
        {step.text.map((t, k) => (
          <p key={k}>
            <Rich text={t} />
          </p>
        ))}
      </div>
      {step.visual !== undefined && (
        <div className="tut-visual">
          <VisualView v={step.visual} />
        </div>
      )}

      <div className="tut-nav">
        <button className="subtle" onClick={() => go(i - 1)} disabled={i === 0}>
          Back
        </button>
        {last ? (
          <Link className="tut-done" href="/">
            Start playing
          </Link>
        ) : (
          <button className="primary" onClick={() => go(i + 1)} autoFocus>
            Next
          </button>
        )}
      </div>
    </main>
  );
}
