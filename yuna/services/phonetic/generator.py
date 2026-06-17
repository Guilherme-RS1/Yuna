"""Geracao de fonetica: heuristica local primeiro, LLM como fallback."""

from __future__ import annotations

from yuna.services.phonetic.dictionary import _is_sigla, spell_out


_LLM_SYSTEM = """Voce e especialista em fonetica brasileira.
Gere a pronuncia em portugues brasileiro da palavra abaixo,
exatamente como um brasileiro falaria naturalmente.

REGRAS:
- Use apenas letras e acentos do portugues.
- Represente a silaba tonica com acento agudo quando ajudar.
- Escreva como soa, nao como se le em ingles.
- Considere como a comunidade gamer/tech brasileira fala.
- Prefira pronuncia brasileira comum, curta e sem sotaque de gringo.
- Nao adicione "i", "di", "ti" ou vogal final se brasileiros normalmente nao falam assim.
- Se a palavra for nome de jogo, veiculo, software ou marca, preserve o som reconhecivel.
- Responda APENAS com a pronuncia, nada mais.

Exemplos:
GitHub -> GuitHub
Twitch -> Tuitch
Discord -> Discord
Warudo -> Uarudo
Cheetos -> Xitos
Zenless -> Zenles
Genshin -> Guenchin
Buzzard -> Bazard
Trevor -> Trevor
YouTube -> Iutubi"""


def generate(word: str) -> str:
    """Gera sugestao fonetica para uma palavra."""
    if _is_sigla(word):
        return spell_out(word)

    try:
        from yuna.services.llm import invoke
        result = invoke(word, system=_LLM_SYSTEM)
        result = result.strip().split("\n")[0].strip()
        if result and _is_valid_suggestion(word, result):
            return result
    except Exception as e:
        print(f"  [FONETICA] LLM falhou: {e}")

    return word


def _is_valid_suggestion(word: str, suggestion: str) -> bool:
    if len(suggestion) >= max(12, len(word) * 3):
        return False
    if any(marker in suggestion for marker in ("\n", "\r", ":", "->", "=>")):
        return False
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZÀ-ÿ '-")
    return all(char in allowed for char in suggestion)
