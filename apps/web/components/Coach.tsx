'use client';
// A tutorial box over the live table (2026-12-21): a ring around the part
// of the screen it talks about (an element with data-tut="<target>"), the
// rest dimmed, and the text beside it. The ring and the dimming let clicks
// through, so the table stays usable. With no target, a box in the middle.
import { Fragment, useEffect, useState, type ReactNode } from 'react';

type Box = { top: number; left: number; width: number; height: number };

function sameBox(a: Box | null, b: Box | null): boolean {
  if (a === null || b === null) return a === b;
  return a.top === b.top && a.left === b.left && a.width === b.width && a.height === b.height;
}

// Card names in the text (A♣, 10♦, 2♥) in their suit's colour.
export function SuitText({ text }: { text: string }) {
  const parts = text.split(/((?:10|[2-9JQKA])[♠♥♦♣])/g);
  return (
    <>
      {parts.map((p, i) =>
        i % 2 === 1 && /[♥♦]$/.test(p) ? (
          <span key={i} className="coach-red">
            {p}
          </span>
        ) : (
          <Fragment key={i}>{p}</Fragment>
        ),
      )}
    </>
  );
}

export function Coach({
  target,
  title,
  text,
  hint,
  progress,
  children,
}: {
  target: string | null;
  title: string;
  text: string;
  hint?: string | null;
  // e.g. "5 / 38"
  progress?: string;
  // Buttons.
  children?: ReactNode;
}) {
  const [box, setBox] = useState<Box | null>(null);
  const [view, setView] = useState({ w: 1024, h: 768 });

  useEffect(() => {
    if (target === null) {
      setBox(null);
      return;
    }
    const find = (): Element | null => document.querySelector(`[data-tut="${target}"]`);
    find()?.scrollIntoView({ block: 'center', behavior: 'smooth' });
    // Follow the target as the table changes and the page scrolls.
    let raf = 0;
    const tick = (): void => {
      const r = find()?.getBoundingClientRect() ?? null;
      const b = r === null ? null : { top: r.top, left: r.left, width: r.width, height: r.height };
      setBox((prev) => (sameBox(prev, b) ? prev : b));
      setView((v) => (v.w === window.innerWidth && v.h === window.innerHeight ? v : { w: window.innerWidth, h: window.innerHeight }));
      raf = requestAnimationFrame(tick);
    };
    tick();
    return () => cancelAnimationFrame(raf);
  }, [target]);

  const PAD = 6;
  const narrow = view.w < 640;
  const width = Math.min(380, view.w - 24);
  let style: React.CSSProperties;
  if (box === null) {
    style = { top: '50%', left: '50%', transform: 'translate(-50%, -50%)', width };
  } else if (narrow) {
    // Phones: at the top or bottom edge, away from the target.
    const targetLow = box.top + box.height / 2 > view.h / 2;
    style = targetLow ? { top: 12, left: 12, right: 12 } : { bottom: 12, left: 12, right: 12 };
  } else {
    const below = view.h - (box.top + box.height) > 220 || box.top < 220;
    const left = Math.max(12, Math.min(box.left, view.w - width - 12));
    style = below
      ? { top: Math.min(box.top + box.height + PAD + 10, view.h - 200), left, width }
      : { bottom: view.h - box.top + PAD + 10, left, width };
  }

  return (
    <div className="coach" aria-live="polite">
      {box === null ? (
        <div className="coach-backdrop" />
      ) : (
        <div
          className="coach-ring"
          style={{
            top: box.top - PAD,
            left: box.left - PAD,
            width: box.width + 2 * PAD,
            height: box.height + 2 * PAD,
          }}
        />
      )}
      <div className="coach-bubble" style={style} role="dialog" aria-label={title}>
        {progress !== undefined && <div className="coach-progress">{progress}</div>}
        <div className="coach-title">{title}</div>
        <p className="coach-text">
          <SuitText text={text} />
        </p>
        {hint !== undefined && hint !== null && (
          <p className="coach-hint">
            <SuitText text={hint} />
          </p>
        )}
        {children !== undefined && <div className="coach-buttons">{children}</div>}
      </div>
    </div>
  );
}
