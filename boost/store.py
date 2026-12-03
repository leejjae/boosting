"""Small persistence helpers: a thread-safe sqlite key-value cache for forward results, atomic JSON writes."""
import hashlib
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, ensure_ascii=False, sort_keys=True).encode())
        h.update(b'\x00')
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1) + '\n')
    tmp.replace(path)


def append_jsonl(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as f:
        f.write(json.dumps(value, ensure_ascii=False) + '\n')


class KV:
    """Forward results keyed by sha(prompt, answers): a re-run (or a resumed run) never repeats a forward."""

    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False, timeout=60)
        self._db.execute('PRAGMA journal_mode=WAL')
        self._db.execute('CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT)')
        self._db.commit()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def get(self, key):
        with self._lock:
            row = self._db.execute('SELECT v FROM kv WHERE k = ?', (key,)).fetchone()
            if row is None:
                self.misses += 1
                return None
            self.hits += 1
            return json.loads(row[0])

    def put(self, key, value):
        with self._lock:
            self._db.execute('INSERT OR REPLACE INTO kv (k, v) VALUES (?, ?)', (key, json.dumps(value)))
            self._db.commit()

    def get_or(self, key, fn):
        v = self.get(key)
        if v is None:
            v = fn()
            self.put(key, v)
        return v
