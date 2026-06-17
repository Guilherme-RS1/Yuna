"""Serviço de persistência SQLite para o estado emocional da Yuna.

Este módulo fornece funções simples para inicializar o banco de dados,
carregar o estado atual das emoções e salvar alterações. O banco de
dados é armazenado em ``data/emotions.db`` na raiz do projeto.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Dict, Any

from yuna.core.constants import EMOTIONS, BASELINE_EMOTION_VALUE

_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "emotions.db"


def _connect() -> sqlite3.Connection:
    """Abre uma conexão SQLite com suporte a WAL e isolamento contra travamentos."""
    # Garante a existência do diretório data/
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    # timeout=10 evita exceções imediatas se outra thread estiver escrevendo
    conn = sqlite3.connect(str(_DB_PATH), timeout=10.0)
    
    # Ativa Write-Ahead Logging para permitir leituras e escritas concorrentes sem locks insolúveis
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_db() -> None:
    """Cria a tabela ``emotions`` caso ainda não exista e garante uma linha."""
    with _connect() as conn:
        cur = conn.cursor()
        columns = ", ".join([f"{e} REAL" for e in EMOTIONS])
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS emotions (
                id INTEGER PRIMARY KEY,
                {columns},
                last_interaction_timestamp INTEGER
            )
            """
        )
        cur.execute("SELECT COUNT(*) FROM emotions WHERE id = 1")
        exists = cur.fetchone()[0]
        if not exists:
            placeholders = ", ".join(["?" for _ in EMOTIONS]) + ", ?"
            values = [BASELINE_EMOTION_VALUE for _ in EMOTIONS]
            values.append(int(time.time()))
            cur.execute(
                f"INSERT INTO emotions (id, {', '.join(EMOTIONS)}, last_interaction_timestamp) "
                f"VALUES (1, {placeholders})",
                values,
            )
        conn.commit()


def load_state() -> Dict[str, Any]:
    """Carrega o estado emocional e o timestamp da última interação."""
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute(
            f"SELECT {', '.join(EMOTIONS)}, last_interaction_timestamp FROM emotions WHERE id = 1"
        )
        row = cur.fetchone()
        if row is None:
            init_db()
            return load_state()
        *emotion_vals, ts = row
        emotions = dict(zip(EMOTIONS, emotion_vals))
        return {"emotions": emotions, "last_interaction_timestamp": ts}


def save_state(emotions: Dict[str, float], timestamp: int) -> None:
    """Persiste o dicionário de emoções e o timestamp fornecido."""
    with _connect() as conn:
        cur = conn.cursor()
        set_clause = ", ".join([f"{e} = ?" for e in EMOTIONS]) + ", last_interaction_timestamp = ?"
        values = [emotions[e] for e in EMOTIONS]
        values.append(timestamp)
        cur.execute(
            f"UPDATE emotions SET {set_clause} WHERE id = 1",
            values,
        )
        conn.commit()