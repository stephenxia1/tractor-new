'use client';
// The tutorial (2026-12-21, after the user's feedback): one scripted hand
// played on the real table, with short boxes pointing at what matters as
// the plays happen. lib/tutorial/script.ts has the story.
import Link from 'next/link';
import { useState } from 'react';
import type { Card } from '@tractor/engine';
import { Coach } from '../../components/Coach';
import { sameCards } from '../../lib/tutorial/cards';
import { BEATS } from '../../lib/tutorial/script';
import { partOf, useTutorial } from '../../lib/tutorial/useTutorial';
import { RoomScreen } from '../room/[code]/RoomClient';

// Beats with a box, for the "n / total" counter.
const SHOWN = BEATS.filter((b) => b.kind !== 'auto').length;

export default function TutorialPage() {
  const t = useTutorial();
  const [picked, setPicked] = useState<ReadonlyArray<Card>>([]);
  const b = t.beat;
  const shownSoFar = BEATS.slice(0, t.beatIndex + 1).filter((x) => x.kind !== 'auto').length;
  const progress = `${shownSoFar} / ${SHOWN}`;

  let coach: JSX.Element | null = null;
  if (b?.kind === 'say') {
    coach = (
      <Coach {...b.coach} progress={progress}>
        <button className="primary" onClick={t.next} autoFocus>
          {b.button ?? 'Next'}
        </button>
      </Coach>
    );
  } else if (b?.kind === 'advance') {
    coach = <Coach {...b.coach} progress={progress} />;
  } else if (b?.kind === 'you') {
    // Follow the picking: once the right cards are picked, point at Play.
    const ready = picked.length > 0 && sameCards(picked, t.expected);
    const wrong = picked.length > 0 && !partOf(picked, t.expected);
    coach = ready ? (
      <Coach target="actions" title={b.coach.title} text="Now press Play." progress={progress} />
    ) : (
      <Coach
        {...b.coach}
        progress={progress}
        hint={
          wrong
            ? 'That isn’t the card for this step. Click it again, just above your hand, to take it back.'
            : t.hint
        }
      />
    );
  } else if (b?.kind === 'end') {
    coach = (
      <Coach {...b.coach} progress={progress}>
        <Link className="coach-link primary" href="/">
          Play a game
        </Link>
        <button onClick={t.restart}>Play the tutorial again</button>
      </Coach>
    );
  }

  return (
    <>
      <RoomScreen
        state={t.ws}
        send={t.send}
        code="tutorial"
        mode="tutorial"
        highlight={b?.kind === 'you' ? t.expected : undefined}
        onSelection={setPicked}
      />
      {coach}
    </>
  );
}
