"""Episodic Buffer — staging de memórias antes de consolidar.

Eventos ficam aqui temporariamente antes de decidir se viram
memória semântica permanente. Persiste em SQLite leve.

Filosofia:
- Toda interação entra aqui primeiro
- Só vira memória semântica após validação
- Expira automaticamente se não for consolidado
- Preserva o contexto emocional do momento
"""

from __future__ import annotations

import sqlite3
import time
import json
from pathlib import Path
from typing import List, Dict, Any

_DB_PATH = Path("data/episodic.db")
_EXPIRY_SECONDS = 60 * 60 * 24 * 3  # 3 dias — eventos não consolidados expiram
_MAX_PENDING = 200                    # máximo de eventos pendentes


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_DB_PATH))
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def _init() -> None:
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS episodes (
                id          TEXT PRIMARY KEY,
                timestamp   INTEGER NOT NULL,
                user_input  TEXT NOT NULL,
                response    TEXT NOT NULL,
                emotions    TEXT,
                intent      TEXT,
                focus       TEXT,
                salience    REAL DEFAULT 0.5,
                consolidated INTEGER DEFAULT 0,
                expires_at  INTEGER NOT NULL
            )
        """)
        conn.commit()


_init()


def add_episode(
    episode_id: str,
    user_input: str,
    response: str,
    emotions: Dict[str, float] | None = None,
    intent: str = "",
    focus: str = "",
    salience: float = 0.5,
) -> None:
    """Adiciona evento ao buffer episódico."""
    with _connect() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO episodes
            (id, timestamp, user_input, response, emotions,
             intent, focus, salience, consolidated, expires_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
        """, (
            episode_id,
            int(time.time()),
            user_input,
            response,
            json.dumps(emotions or {}),
            intent,
            focus,
            salience,
            int(time.time()) + _EXPIRY_SECONDS,
        ))
        conn.commit()


def get_pending(limit: int = 20) -> List[Dict[str, Any]]:
    """Retorna episódios não consolidados ordenados por salience."""
    with _connect() as conn:
        rows = conn.execute("""
            SELECT id, timestamp, user_input, response,
                   emotions, intent, focus, salience
            FROM episodes
            WHERE consolidated = 0
              AND expires_at > ?
            ORDER BY salience DESC, timestamp DESC
            LIMIT ?
        """, (int(time.time()), limit)).fetchall()

    return [
        {
            "id": r[0],
            "timestamp": r[1],
            "user_input": r[2],
            "response": r[3],
            "emotions": json.loads(r[4] or "{}"),
            "intent": r[5],
            "focus": r[6],
            "salience": r[7],
        }
        for r in rows
    ]


def mark_consolidated(episode_id: str) -> None:
    """Marca episódio como consolidado na memória semântica."""
    with _connect() as conn:
        conn.execute(
            "UPDATE episodes SET consolidated = 1 WHERE id = ?",
            (episode_id,)
        )
        conn.commit()


def purge_expired() -> int:
    """Remove episódios expirados. Retorna quantos foram removidos."""
    with _connect() as conn:
        cursor = conn.execute(
            "DELETE FROM episodes WHERE expires_at <= ?",
            (int(time.time()),)
        )
        conn.commit()
        return cursor.rowcount


def compute_salience(
    user_input: str,
    response: str,
    emotions: Dict[str, float],
) -> float:
    """Calcula importância do episódio para decidir se deve consolidar.

    Fatores:
    - Comprimento do input (mais longo = mais substancial)
    - Emoção dominante (estados extremos = mais memorável)
    - Presença de fatos pessoais
    """
    score = 0.3  # base

    # Comprimento — mais substancial
    words = len(user_input.split())
    if words >= 10:
        score += 0.2
    elif words >= 5:
        score += 0.1

    # Emoção extrema — mais memorável
    if emotions:
        max_deviation = max(
            abs(v - 0.5) for v in emotions.values()
        )
        score += max_deviation * 0.3

    # Fatos pessoais — alta salience
    personal_markers = [
        "meu ", "minha ", "me chamo", "meu nome", "eu trabalho",
        "eu moro", "eu gosto", "eu odeio", "eu tenho",
        "cachorro", "gato", "namorad", "família",
    ]
    combined = f"{user_input} {response}".lower()
    if any(m in combined for m in personal_markers):
        score += 0.25

    return min(1.0, round(score, 3))