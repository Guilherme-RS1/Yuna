"""Grounding Service for visual element detection.

Este módulo implementa o ``GroundingService``, responsável por detectar
elementos de UI em imagens capturadas pelo ``VisionDaemon``.

.. note::
    Esta é uma implementação **stub**. Os modelos de detecção (ex: GroundingDINO,
    SAM) foram removidos pois dependiam de GPU local e não estavam sendo usados.
    Para ativar a detecção real, implemente ``detect_elements`` com o backend
    desejado (cloud API ou modelo local) e remova o retorno de lista vazia.

Regras do ``.clinerules`` seguidas:

* **Strict Typing** – todas as funções possuem *type hints*.
* **Pathlib** – manipulação de caminhos usa ``pathlib.Path``.
* **Documentação** – cada classe e método possui docstring explicativa.
* **Resiliência (Anti‑Crash)** – blocos ``try/except`` evitam que exceções
  quebrem a thread principal; erros são enviados ao bus de observabilidade.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from yuna.observability.bus import emit


class GroundingService:
    """Serviço responsável por detectar elementos de UI em imagens.

    .. note::
        Atualmente retorna lista vazia (stub). Para habilitar detecção real,
        implemente o corpo de :meth:`detect_elements` com um backend de visão.
    """

    def __init__(self) -> None:
        # Timestamp da última chamada a ``detect_elements`` (para monitoramento).
        self.last_used_timestamp: float = time.time()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def detect_elements(self, image_path: Path) -> List[Dict[str, Any]]:
        """Detecta elementos de UI na imagem especificada.

        Parameters
        ----------
        image_path: Path
            Caminho absoluto ou relativo da imagem a ser processada.

        Returns
        -------
        List[Dict[str, Any]]
            Lista de dicionários no formato ``{"label": str,
            "box": List[int], "confidence": float}``.

        .. note::
            Implementação stub — retorna lista vazia até que um backend
            de detecção real seja integrado.
        """
        self.last_used_timestamp = time.time()
        try:
            if not Path(image_path).is_file():
                return []
            # TODO: integrar backend de detecção de elementos (cloud ou local).
            return []
        except Exception as exc:
            emit(
                event_type="error",
                source=self.__class__.__name__,
                data={"message": str(exc), "image_path": str(image_path)},
            )
            return []


__all__ = ["GroundingService"]

# ------------------------------------------------------------------
# Helper for location queries (used by the event‑driven architecture)
# ------------------------------------------------------------------
def _detect_label(service: "GroundingService", label: str, image_path: Path) -> Optional[Tuple[int, int]]:
    """Detect a specific *label* in *image_path* using ``service``.

    Returns the centre ``(x, y)`` of the bounding box if the label is found,
    otherwise ``None``. This helper is kept outside the class to avoid adding
    public methods that are not part of the original API.
    """
    elements = service.detect_elements(image_path)
    target = label.lower()
    for elem in elements:
        elem_label = str(elem.get("label", "")).lower()
        if elem_label == target:
            box = elem.get("box", [])
            if len(box) == 4:
                x_center = (box[0] + box[2]) // 2
                y_center = (box[1] + box[3]) // 2
                return x_center, y_center
    return None

# ------------------------------------------------------------------
# Event handling – listen for REQUEST_GROUNDING and emit results
# ------------------------------------------------------------------
from yuna.observability.bus import register_handler, REQUEST_GROUNDING, GROUNDING_RESULT_READY  # noqa: E402

def _request_grounding_handler(evt: dict) -> None:
    """Handle ``REQUEST_GROUNDING`` events.

    Expected payload: ``{"label": <str>}``. The handler loads the latest
    screenshot (``data/latest_screenshot.png``) and, if a label is provided,
    runs the grounding detection. The result is emitted via
    ``GROUNDING_RESULT_READY``.
    """
    if evt.get("event") != REQUEST_GROUNDING:
        return
    data = evt.get("data", {}) or {}
    label = data.get("label")
    if not label:
        return
    screenshot_path = Path("data/latest_screenshot.png")
    if not screenshot_path.is_file():
        return
    service = GroundingService()
    result = _detect_label(service, label, screenshot_path)
    if result is None:
        return
    x, y = result
    emit(event_type=GROUNDING_RESULT_READY, source="GroundingService", data={"label": label, "x": x, "y": y})

# Register the handler when the module is imported.
register_handler(_request_grounding_handler)
