"""Carregamento de variáveis de ambiente para o projeto YUNA.

Este módulo utiliza ``python-dotenv`` para ler o arquivo ``.env`` na
raiz do repositório e disponibiliza as variáveis como atributos de um
objeto simples. Caso a biblioteca não esteja instalada, o módulo ainda
funciona usando ``os.getenv`` sem levantar exceções.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

try:
    # ``load_dotenv`` está disponível no pacote ``python-dotenv``.
    from dotenv import load_dotenv

    # Carrega o .env localizado na raiz do projeto.
    _env_path = Path(__file__).resolve().parents[2] / ".env"
    load_dotenv(dotenv_path=_env_path)
except Exception:  # pragma: no cover – fallback caso o pacote não exista
    # Se ``python-dotenv`` não estiver instalado, simplesmente ignoramos.
    pass


def get_env(key: str, default: str | None = None) -> str | None:
    """Retorna o valor de uma variável de ambiente.

    ``key`` é o nome da variável. Se a variável não existir, será
    retornado ``default``. O retorno é sempre ``str`` ou ``None``.
    """

    return os.getenv(key, default)


def as_dict() -> Dict[str, str]:
    """Converte todas as variáveis de ambiente carregadas em um dicionário.

    Apenas as variáveis que já estavam definidas no ``.env`` (ou no
    ambiente) são incluídas. Essa função pode ser útil para depuração ou
    para passar a configuração completa a outros componentes.
    """

    # ``os.environ`` já contém as variáveis carregadas pelo ``load_dotenv``.
    return dict(os.environ)
