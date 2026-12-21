'use client';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { useEffect, useState } from 'react';
import { RANKED_DISCLAIMER } from '../lib/ranked';

const STORAGE_KEY = 'tractor:nickname';

export default function HomePage() {
  const router = useRouter();
  const [nick, setNick] = useState('');
  const [code, setCode] = useState('');

  useEffect(() => {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved !== null) setNick(saved);
  }, []);

  function go(target: string) {
    if (nick.trim() === '') return;
    localStorage.setItem(STORAGE_KEY, nick.trim());
    router.push(`/room/${target}`);
  }

  function playRanked() {
    if (nick.trim() === '') return;
    localStorage.setItem(STORAGE_KEY, nick.trim());
    router.push('/ranked');
  }

  function createRoom() {
    const newCode = Math.random().toString(36).slice(2, 6).toUpperCase();
    go(newCode);
  }

  function joinRoom() {
    const c = code.trim().toUpperCase();
    if (c === '') return;
    go(c);
  }

  return (
    <div className="center">
      <h1 className="h1">Tractor</h1>
      <p className="muted">Play 升级 / 拖拉机 in your browser.</p>
      <Link className="tut-link" href="/tutorial">
        New to Tractor? Learn to play in a short tutorial →
      </Link>

      <label>
        <div>Nickname</div>
        <input
          type="text"
          value={nick}
          onChange={(e) => setNick(e.target.value)}
          maxLength={32}
          placeholder="Your name"
        />
      </label>

      <button className="primary" onClick={playRanked} disabled={nick.trim() === ''}>
        Play ranked
      </button>
      <p className="muted ranked-note">{RANKED_DISCLAIMER}</p>

      {/* Secondary: a room of your own, with the seats and bots you choose. */}
      <div className="custom-game">
        <button className="subtle" onClick={createRoom} disabled={nick.trim() === ''}>
          Custom game
        </button>
        <div className="custom-join">
          <span>or join a room:</span>
          <input
            type="text"
            value={code}
            onChange={(e) => setCode(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') joinRoom();
            }}
            maxLength={8}
            placeholder="code"
            aria-label="Room code"
            style={{ textTransform: 'uppercase' }}
          />
          <button className="subtle" onClick={joinRoom} disabled={nick.trim() === '' || code.trim() === ''}>
            Join
          </button>
        </div>
        <Link href="/stats">Results and ratings →</Link>
      </div>
    </div>
  );
}
