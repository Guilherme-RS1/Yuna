"""Dicionário fonético persistente — fonte de verdade final."""

from __future__ import annotations

import json
import re as _re
import re
from pathlib import Path
from typing import cast

_DICT_PATH = Path("data/phonetic_dict.json")
_CANDIDATES_PATH = Path("data/phonetic_candidates.json")
_PENDING_PATH = Path("data/phonetic_pending.json")

# Threshold de ocorrências para virar candidato
THRESHOLD = 5

# Mapa de letras para soletramento pt-BR
LETTER_MAP = {
    "A": "á", "B": "bê", "C": "cê", "D": "dê",
    "E": "é", "F": "éfe", "G": "gê", "H": "agá",
    "I": "í", "J": "jota", "K": "cá", "L": "éli",
    "M": "ême", "N": "êni", "O": "ó", "P": "pê",
    "Q": "quê", "R": "érri", "S": "ésse", "T": "tê",
    "U": "u", "V": "vê", "W": "dâblio", "X": "xis",
    "Y": "ípsilon", "Z": "zê",
}

# Palavras comuns do português para ignorar
_STOPWORDS = {
    "de", "da", "do", "em", "no", "na", "um", "uma", "que",
    "com", "por", "para", "como", "mas", "ou", "se", "ele",
    "ela", "eu", "tu", "você", "nós", "isso", "aqui", "ali",
}

# Palavras portuguesas comuns que o Edge TTS já pronuncia bem
_PT_COMMON = {
    "agora", "então", "quando", "porque", "também", "muito", "mais",
    "menos", "como", "para", "isso", "aqui", "ali", "ainda", "já",
    "não", "sim", "mas", "por", "sem", "com", "uma", "uns", "umas",
    "você", "ele", "ela", "nós", "eles", "elas", "meu", "minha",
    "seu", "sua", "este", "essa", "esse", "aquele", "aquela",
    "brasileiro", "brasileira", "brasileiros", "política", "conversa",
    "pessoa", "diferente", "quando", "dormir", "cinema", "negócio",
    "obrigado", "vamos", "nunca", "sempre", "talvez", "depois",
    "antes", "durante", "enquanto", "caminho", "estrada", "frente",
    "outros", "todas", "todos", "cada", "outro", "outra", "preciso",
    "importante", "aprender", "melhorando", "galera", "viajando",
    "comigo", "humano", "existo", "responder", "boneco", "usuário",
    "zoando", "falando", "tentando", "parecendo", "deveria", "errada",
    "aparece", "correto", "engraçado", "trocadilho", "fenômeno",
    "retribuindo", "pronuncia", "igualzinho", "balança", "grudada",
    "careta", "repita", "repete", "chego", "bonitinho", "praiano",
    "fedendo", "quentinho", "cheirosinho", "certinho", "gringa",
    "fonética", "linguagem", "irônica", "demais", "cumprimenta",
    "pobres", "negócios", "caminhãozão", "estudei", "pesquisar",
    "amora", "kika", "luna", "nina", "maya", "bella",
    "entendi", "confirma", "rejeita", "repetir", "tchau", "boa", "beleza",
    "obrigado", "valeu", "ótimo", "certo", "bom", "mal", "sim", "não",
}

# Padrões que indicam palavra estrangeira ou problemática
_FOREIGN_PATTERNS = [
    r'^[A-Z]{2,5}$',           # siglas: JWT, TTS, GTA
    r'[A-Z][a-z]+[A-Z]',       # camelCase: GitHub, YouTube, WhatsApp
    r'[a-z]+[A-Z]',            # camelCase invertido
    r'(ck|sh|th|wh|ph)$',      # terminações inglesas
    r'(tion|sion|ness|ing)$',  # sufixos ingleses
    r'^(mc|mac|van|von)',       # prefixos estrangeiros
]

def _load(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_dict() -> dict[str, str]:
    # Cast para garantir que o MyPy reconheça o tipo correto do dicionário fonético
    return cast(dict[str, str], _load(_DICT_PATH))


def load_candidates() -> dict[str, int]:
    return _load(_CANDIDATES_PATH)


def load_pending() -> dict[str, dict]:
    return _load(_PENDING_PATH)


def save_dict(data: dict) -> None:
    _save(_DICT_PATH, data)


def save_candidates(data: dict) -> None:
    _save(_CANDIDATES_PATH, data)


def save_pending(data: dict) -> None:
    _save(_PENDING_PATH, data)


def _is_sigla(word: str) -> bool:
    """Detecta siglas puras: 2-5 chars, tudo maiúsculo, sem vogais consecutivas."""
    clean = re.sub(r'[^A-Z]', '', word.upper())
    return 2 <= len(clean) <= 5 and word == word.upper() and word.isalpha()


def _is_relevant(word: str) -> bool:
    clean = _re.sub(r'[^a-zA-ZÀ-ÿ]', '', word)

    if len(clean) < 3:
        return False

    # Checa em lowercase — ignora capitalização de início de frase
    if clean.lower() in _PT_COMMON:
        return False

    # Palavras totalmente minúsculas curtas
    if clean.islower() and len(clean) <= 7:
        return False

    # Verifica padrões de palavra estrangeira
    for pattern in _FOREIGN_PATTERNS:
        if _re.search(pattern, clean):
            return True

    if not clean[0].isupper() and any(c.isupper() for c in clean[1:]):
        return True

    if clean[0].isupper() and len(clean) >= 5:
        if clean.lower() not in _PT_COMMON:
            return True

    return False


def spell_out(word: str) -> str:
    """Soletra sigla em pt-BR."""
    clean = re.sub(r'[^A-Za-z]', '', word).upper()
    return " ".join(LETTER_MAP.get(c, c) for c in clean)


def apply(text: str) -> str:
    """Aplica dicionário fonético ao texto. O(n) por palavras da frase."""
    phonetic = load_dict()
    if not phonetic:
        return text

    # Tokeniza preservando pontuação
    tokens = re.findall(r"[\w']+|[^\w\s]|\s+", text)
    result = []
    for token in tokens:
        clean_token = re.sub(r'[^a-zA-ZÀ-ÿ]', '', token)
        # Lookup case-insensitive
        found = None
        for key in phonetic:
            if key.lower() == clean_token.lower():
                found = phonetic[key]
                break
        if found:
            result.append(found)
        else:
            result.append(token)

    return "".join(result)


def track(text: str) -> None:
    """Rastreia palavras relevantes e incrementa contadores."""
    candidates = load_candidates()
    pending = load_pending()
    phonetic = load_dict()

    words = re.findall(r'\b[a-zA-ZÀ-ÿ]+\b', text)

    promoted = []

    for word in words:
        # Ignora se já está no dicionário ou pendente
        if any(k.lower() == word.lower() for k in phonetic):
            continue
        if any(k.lower() == word.lower() for k in pending):
            continue
        if not _is_relevant(word):
            continue

        # Normaliza capitalização para a forma original
        key = word
        candidates[key] = candidates.get(key, 0) + 1

        if candidates[key] >= THRESHOLD:
            promoted.append(key)
            del candidates[key]

    save_candidates(candidates)

    # Processa promovidos
    if promoted:
        _promote_to_pending(promoted, pending)


def _promote_to_pending(words: list[str], pending: dict) -> None:
    """Move palavras para revisão pendente com sugestão fonética."""
    from yuna.services.phonetic import generator
    for word in words:
        if word in pending:
            continue
        suggestion = generator.generate(word)
        pending[word] = {
            "sugestao": suggestion,
            "status": "pendente",
        }
        print(f"\n  [FONÉTICA] nova palavra para revisão: {word} → {suggestion}")
    save_pending(pending)