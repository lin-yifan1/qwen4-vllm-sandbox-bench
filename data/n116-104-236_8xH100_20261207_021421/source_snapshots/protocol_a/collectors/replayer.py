#!/usr/bin/env python3
"""
Deterministic Container-Free Trajectory Replayer (`collectors/replayer.py`).

Used in `exp01c_mock_replay_c16` and `exp01d_mock_replay_c32`:
Reads `replay_corpus_part*.jsonl.gz` captured during a live Harbor run (`exp01a`/`exp01b`),
groups LLM turns by `session_id`, and replays each multi-turn session against `recorder.py`'s
proxy endpoint while replacing real Docker container execution pauses with exact async
`asyncio.sleep(pause_ms_since_prev_turn / 1000.0)` waits — with ZERO Docker sandboxes running.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import gzip
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from aiohttp import ClientSession, ClientTimeout, TCPConnector


def load_sessions(corpus_dir: Path) -> List[List[Dict[str, Any]]]:
    shard_paths = sorted(glob.glob(str(corpus_dir / "replay_corpus_part*.jsonl.gz")))
    if not shard_paths:
        raise FileNotFoundError(f"No replay_corpus_part*.jsonl.gz found in {corpus_dir}")

    by_session: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    first_send_ns: Dict[str, int] = {}
    for sp in shard_paths:
        with gzip.open(sp, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                sid = str(rec["session_id"])
                by_session[sid].append(rec)
                ts = int(rec.get("t_send_mono_ns", 0))
                if sid not in first_send_ns or ts < first_send_ns[sid]:
                    first_send_ns[sid] = ts

    sessions: List[List[Dict[str, Any]]] = []
    for sid in sorted(by_session, key=lambda s: first_send_ns.get(s, 0)):
        turns = sorted(by_session[sid], key=lambda r: (int(r.get("turn_idx", 0)), int(r.get("t_send_mono_ns", 0))))
        sessions.append(turns)
    return sessions


async def run_single_session(
    client: ClientSession,
    proxy_base: str,
    turns: List[Dict[str, Any]],
    sem: asyncio.Semaphore,
    stats: Dict[str, int],
) -> None:
    async with sem:
        session_id = str(turns[0]["session_id"])
        for idx, turn in enumerate(turns):
            pause_ms = float(turn.get("pause_ms_since_prev_turn", 0.0))
            if idx > 0 and pause_ms > 0:
                await asyncio.sleep(min(pause_ms / 1000.0, 300.0))

            endpoint = turn.get("endpoint", "/v1/chat/completions")
            body = dict(turn["request_body"])
            headers = {"x-session-id": session_id, "Content-Type": "application/json"}
            url = f"{proxy_base.rstrip('/')}{endpoint}"

            try:
                async with client.post(url, headers=headers, data=json.dumps(body, ensure_ascii=False).encode("utf-8")) as resp:
                    if body.get("stream"):
                        async for _ in resp.content.iter_any():
                            pass
                    else:
                        await resp.read()
                    if resp.status == 200:
                        stats["ok_turns"] += 1
                    else:
                        stats["err_turns"] += 1
            except Exception:
                stats["err_turns"] += 1
        stats["completed_sessions"] += 1


async def async_main(args: argparse.Namespace) -> None:
    sessions = load_sessions(Path(args.corpus_dir))
    print(
        f"[replayer] Loaded {len(sessions)} multi-turn sessions ({sum(len(s) for s in sessions)} total LLM turns) "
        f"from {args.corpus_dir}; replaying with concurrency={args.concurrency} -> {args.proxy_url}",
        flush=True,
    )
    sem = asyncio.Semaphore(args.concurrency)
    stats = {"completed_sessions": 0, "ok_turns": 0, "err_turns": 0}
    connector = TCPConnector(limit=0)
    timeout = ClientTimeout(total=1800, connect=30, sock_read=1800)

    t0 = time.monotonic()
    async with ClientSession(connector=connector, timeout=timeout) as client:
        tasks = [asyncio.create_task(run_single_session(client, args.proxy_url, s, sem, stats)) for s in sessions]
        await asyncio.gather(*tasks)
    elapsed = time.monotonic() - t0
    print(
        f"[replayer] Done in {elapsed:.1f}s: sessions={stats['completed_sessions']}, "
        f"ok_turns={stats['ok_turns']}, err_turns={stats['err_turns']}",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Container-free multi-turn trajectory replayer")
    p.add_argument("--corpus-dir", required=True, help="Path to exp01a/b output dir containing replay_corpus_part*.jsonl.gz")
    p.add_argument("--proxy-url", default="http://127.0.0.1:18800", help="Recorder proxy base URL")
    p.add_argument("--concurrency", type=int, required=True, help="Max concurrent sessions in flight")
    args = p.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
