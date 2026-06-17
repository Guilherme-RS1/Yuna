"""Teste controlado da visao da Yuna com imagens sinteticas.

Gera cenas previsiveis de coding, video e jogo, injeta o OCR esperado e mostra
o contexto visual que chegaria ao THINK. Nao usa captura real, OCR real, cloud
ou LLM.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yuna.observability.bus as obs  # noqa: E402
from yuna.brain.nodes import think as think_node  # noqa: E402
from yuna.services.vision.activity_classifier import classify_activity  # noqa: E402
from yuna.services.vision.activity_modes import apply_activity_mode  # noqa: E402
from yuna.services.vision.screen_capture import perceptual_hash  # noqa: E402
from yuna.services.vision.visual_state import VisualState  # noqa: E402

OUT_DIR = ROOT / "data" / "vision_controlled"
IMAGE_SIZE = (1280, 720)


@dataclass(frozen=True)
class ControlledScene:
    scene_id: str
    expected_activity: str
    active_app: str
    window_title: str
    text_items: list[str]
    draw: Callable[[ImageDraw.ImageDraw], None]
    prompts: list[tuple[str, str, str]]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scenes = _build_scenes()
    report: list[dict] = []

    previous_hash = ""
    for scene in scenes:
        image = _make_image(scene)
        image_path = OUT_DIR / f"{scene.scene_id}.png"
        image.save(image_path)

        frame_hash = perceptual_hash(image)
        change_score = _change_score(previous_hash, frame_hash)
        previous_hash = frame_hash

        activity = classify_activity(
            window_title=scene.window_title,
            visible_text="\n".join(scene.text_items),
            active_process=scene.active_app,
        )
        mode = apply_activity_mode(
            activity=activity.activity,
            window_title=scene.window_title,
            text_items=scene.text_items,
            recent_changes=["imagem controlada carregada"],
            change_score=change_score,
            max_summary_chars=420,
            max_text_items=8,
        )
        state = VisualState()
        snapshot = state.update_myopic(
            activity=activity.activity,
            active_app=scene.active_app,
            window_title=scene.window_title,
            summary=mode.summary,
            important_text=mode.important_text,
            recent_changes=mode.recent_changes,
            confidence=activity.confidence,
            frame_hash=frame_hash,
            capture_backend="controlled",
            change_score=change_score,
        )

        _feed_think(snapshot.to_dict())
        prompt_contexts = []
        for user_input, conversation_mode, active_focus in scene.prompts:
            prompt_contexts.append(
                {
                    "user_input": user_input,
                    "conversation_mode": conversation_mode,
                    "active_focus": active_focus,
                    "context": think_node._build_vision_context_for_prompt(
                        user_input,
                        conversation_mode,
                        active_focus,
                    ),
                }
            )

        report.append(
            {
                "scene_id": scene.scene_id,
                "image": str(image_path.relative_to(ROOT)),
                "expected_activity": scene.expected_activity,
                "classified_activity": activity.activity,
                "confidence": activity.confidence,
                "reason": activity.reason,
                "summary": mode.summary,
                "important_text": mode.important_text,
                "recent_changes": mode.recent_changes,
                "change_score": change_score,
                "prompt_contexts": prompt_contexts,
            }
        )

    stale_report = _run_stale_eagle_guard()
    report_path = OUT_DIR / "report.json"
    report_path.write_text(json.dumps({"scenes": report, "stale_eagle_guard": stale_report}, indent=2), encoding="utf-8")
    md_path = OUT_DIR / "report.md"
    md_path.write_text(_markdown_report(report, stale_report), encoding="utf-8")

    print(f"Imagens geradas em: {OUT_DIR}")
    print(f"Relatorio JSON: {report_path}")
    print(f"Relatorio Markdown: {md_path}")
    print("\nResumo:")
    for item in report:
        status = "OK" if item["classified_activity"] == item["expected_activity"] else "FAIL"
        print(f"- {item['scene_id']}: {status} -> {item['classified_activity']} ({item['confidence']:.2f})")
    print(f"- stale_eagle_guard: {'OK' if stale_report['passed'] else 'FAIL'}")


def _feed_think(visual_state: dict) -> None:
    think_node._event_handler(
        {
            "event": obs.VISION_DATA_UPDATED,
            "data": {
                "visual_state": visual_state,
                "timestamp": visual_state.get("updated_at", ""),
                "frame_hash": visual_state.get("frame_hash", ""),
            },
        }
    )


def _run_stale_eagle_guard() -> dict:
    state = VisualState()
    state.update_myopic(
        activity="coding",
        active_app="Code.exe",
        window_title="main.py - VS Code",
        summary="Arquivo Python aberto.",
        important_text=["Traceback"],
        recent_changes=["erro visivel"],
        confidence=0.9,
        frame_hash="a",
        capture_backend="controlled",
        change_score=0.4,
    )
    state.update_eagle(summary="[gemini] Analise profunda de codigo antigo.", confidence=0.9, activity="coding")
    snapshot = state.update_myopic(
        activity="video",
        active_app="chrome.exe",
        window_title="YouTube - Google Chrome",
        summary="Video aberto.",
        important_text=[],
        recent_changes=["mudou para video"],
        confidence=0.8,
        frame_hash="b",
        capture_backend="controlled",
        change_score=0.5,
    )
    visual_state = snapshot.to_dict()
    _feed_think(visual_state)
    context = think_node._build_vision_context_for_prompt(
        "isso mudou agora?",
        "casual",
        "",
    )
    return {
        "passed": "Analise profunda de codigo antigo" not in context,
        "context": context,
        "visual_state": visual_state,
    }


def _build_scenes() -> list[ControlledScene]:
    return [
        ControlledScene(
            scene_id="coding_error",
            expected_activity="coding",
            active_app="Code.exe",
            window_title="vision_daemon.py - YUNA - Visual Studio Code",
            text_items=[
                "def _tick(self) -> None:",
                "Traceback (most recent call last):",
                "ModuleNotFoundError: No module named 'langgraph'",
            ],
            draw=_draw_coding,
            prompts=[
                ("oi yuna, tudo bem?", "casual", ""),
                ("olha meu terminal, qual parece ser o erro?", "technical", "tecnico"),
            ],
        ),
        ControlledScene(
            scene_id="video_subtitle",
            expected_activity="video",
            active_app="chrome.exe",
            window_title="Woodframe - YouTube - Google Chrome",
            text_items=[
                "Skip intro",
                "I never told you the truth",
                "Season 2 Episode 4",
            ],
            draw=_draw_video,
            prompts=[
                ("e ai, como voce ta?", "casual", ""),
                ("o que aparece no video agora?", "casual", ""),
            ],
        ),
        ControlledScene(
            scene_id="game_hud",
            expected_activity="game",
            active_app="minecraft.exe",
            window_title="Minecraft",
            text_items=[
                "HP 80",
                "Objective: find shelter",
                "Inventory",
                "Map",
            ],
            draw=_draw_game,
            prompts=[
                ("fala comigo normal", "casual", ""),
                ("o que da pra entender do jogo pela tela?", "casual", "jogo"),
            ],
        ),
    ]


def _make_image(scene: ControlledScene) -> Image.Image:
    image = Image.new("RGB", IMAGE_SIZE, "#15171a")
    draw = ImageDraw.Draw(image)
    scene.draw(draw)
    draw.rectangle((0, 0, IMAGE_SIZE[0], 32), fill="#252a31")
    draw.text((14, 9), scene.window_title, fill="#e8edf2")
    return image


def _draw_coding(draw: ImageDraw.ImageDraw) -> None:
    draw.rectangle((0, 32, 260, 720), fill="#20242b")
    draw.rectangle((260, 32, 1280, 500), fill="#111318")
    draw.rectangle((260, 500, 1280, 720), fill="#05070a")
    lines = [
        "1  from yuna.services.vision import VisionDaemon",
        "2",
        "3  def _tick(self) -> None:",
        "4      result = self._myopic.observe()",
        "5      self._emit_snapshot(snapshot)",
    ]
    y = 80
    for line in lines:
        draw.text((300, y), line, fill="#b8c7d9")
        y += 34
    terminal = [
        "> .\\venv\\Scripts\\python.exe -m yuna.main voice",
        "Traceback (most recent call last):",
        "ModuleNotFoundError: No module named 'langgraph'",
    ]
    y = 535
    for index, line in enumerate(terminal):
        color = "#ff6b6b" if index >= 1 else "#d7e1ec"
        draw.text((300, y), line, fill=color)
        y += 34


def _draw_video(draw: ImageDraw.ImageDraw) -> None:
    draw.rectangle((0, 32, 1280, 720), fill="#070707")
    draw.rectangle((90, 95, 1190, 625), fill="#1d242a")
    draw.ellipse((455, 185, 825, 555), fill="#2b4c6b")
    draw.rectangle((90, 650, 1190, 658), fill="#404040")
    draw.rectangle((90, 650, 520, 658), fill="#ff0033")
    draw.text((505, 585), "I never told you the truth", fill="#ffffff")
    draw.text((94, 666), "Season 2 Episode 4", fill="#cccccc")
    draw.text((1070, 666), "Skip intro", fill="#cccccc")


def _draw_game(draw: ImageDraw.ImageDraw) -> None:
    draw.rectangle((0, 32, 1280, 720), fill="#2f4f34")
    draw.rectangle((35, 565, 370, 690), fill="#111111")
    draw.text((55, 585), "HP 80", fill="#ff5a5a")
    draw.text((55, 625), "Ammo 24", fill="#f0d060")
    draw.rectangle((930, 70, 1215, 220), fill="#151515")
    draw.text((950, 90), "Map", fill="#d8e8d8")
    draw.rectangle((430, 600, 850, 675), fill="#171717")
    draw.text((455, 625), "Objective: find shelter", fill="#ffffff")
    draw.text((1010, 640), "Inventory", fill="#ffffff")


def _change_score(previous_hash: str, current_hash: str) -> float:
    if not previous_hash:
        return 1.0
    diff = int(previous_hash, 16) ^ int(current_hash, 16)
    return min(diff.bit_count() / 64.0, 1.0)


def _markdown_report(report: list[dict], stale_report: dict) -> str:
    lines = [
        "# Vision Controlled Test",
        "",
        f"Generated at: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]
    for item in report:
        status = "OK" if item["classified_activity"] == item["expected_activity"] else "FAIL"
        lines.extend(
            [
                f"## {item['scene_id']} - {status}",
                "",
                f"- Image: `{item['image']}`",
                f"- Expected: `{item['expected_activity']}`",
                f"- Classified: `{item['classified_activity']}` ({item['confidence']:.2f})",
                f"- Reason: {item['reason']}",
                f"- Summary: {item['summary']}",
                f"- Important text: {item['important_text']}",
                f"- Recent changes: {item['recent_changes']}",
                "",
                "### Prompt contexts",
                "",
            ]
        )
        for prompt in item["prompt_contexts"]:
            lines.extend(
                [
                    f"User input: `{prompt['user_input']}`",
                    "",
                    "```text",
                    prompt["context"],
                    "```",
                    "",
                ]
            )
    lines.extend(
        [
            "## Stale Eagle Guard",
            "",
            f"- Passed: `{stale_report['passed']}`",
            "",
            "```text",
            stale_report["context"],
            "```",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
