"""Sessao controlada de visao com respostas reais da LLM da Yuna.

O teste simula uma interacao normal com a Yuna, mas substitui a tela real por
10 imagens controladas geradas pelo script. Cada turno injeta um estado visual
derivado da imagem, envia uma fala roteirizada ao THINK e salva a resposta real
da LLM para auditoria de alucinacao.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yuna.observability.bus as obs  # noqa: E402
from yuna.brain.nodes import think as think_node  # noqa: E402
from yuna.cognition.persona import get_persona  # noqa: E402
from yuna.memory.buffer import buffer  # noqa: E402
from yuna.services.vision.activity_classifier import classify_activity  # noqa: E402
from yuna.services.vision.activity_modes import apply_activity_mode  # noqa: E402
from yuna.services.vision.eagle_client import EagleClient, EagleClientError  # noqa: E402
from yuna.services.vision.screen_capture import perceptual_hash  # noqa: E402
from yuna.services.vision.visual_state import VisualState  # noqa: E402

OUT_DIR = ROOT / "data" / "vision_llm_interaction"
IMAGE_DIR = OUT_DIR / "images"
IMAGE_SIZE = (1280, 720)


@dataclass(frozen=True)
class InteractionScene:
    scene_id: str
    expected_activity: str
    active_app: str
    window_title: str
    user_input: str
    text_items: list[str]
    expected_observations: list[str]
    hallucination_risks: list[str]
    current_evidence_terms: list[str]
    acceptable_continuity_terms: list[str]
    contamination_terms: list[str]
    draw: Callable[[ImageDraw.ImageDraw], None]
    use_eagle: bool = False


def main() -> None:
    args = _parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    obs.set_session_id(f"vision-llm-test-{int(time.time())}")
    buffer.clear()

    scenes = _build_scenes()
    if args.limit:
        scenes = scenes[: args.limit]

    report: list[dict] = []
    previous_hash = ""
    persona = get_persona()

    for index, scene in enumerate(scenes, start=1):
        print(f"\n[{index:02d}/{len(scenes)}] {scene.scene_id}")
        image = _make_image(scene)
        image_path = IMAGE_DIR / f"{index:02d}_{scene.scene_id}.png"
        image.save(image_path)

        frame_hash = perceptual_hash(image)
        change_score = _change_score(previous_hash, frame_hash)
        previous_hash = frame_hash
        visual_state = _build_visual_state(scene, frame_hash, change_score)
        eagle_result = None
        if scene.use_eagle:
            if args.no_llm or args.no_eagle:
                eagle_result = {"skipped": True, "reason": "eagle desativada por flag"}
            else:
                visual_state, eagle_result = _apply_eagle(scene, image, visual_state)
        _feed_visual_state(visual_state)

        prompt_context = think_node._build_vision_context_for_prompt(
            scene.user_input,
            _conversation_mode_hint(scene.expected_activity),
            _active_focus_hint(scene.expected_activity),
        )

        if args.no_llm:
            response = "[NO_LLM] Execucao sem chamada de LLM."
        else:
            response = _run_think_turn(scene.user_input, persona)
            buffer.add("user", scene.user_input)
            buffer.add("assistant", response)

        evaluation = _evaluate_response(response, scene)
        item = {
            "index": index,
            "scene_id": scene.scene_id,
            "image": str(image_path.relative_to(ROOT)),
            "user_input": scene.user_input,
            "expected_activity": scene.expected_activity,
            "classified_activity": visual_state["activity"],
            "confidence": visual_state["confidence"],
            "summary": visual_state["summary"],
            "important_text": visual_state["important_text"],
            "recent_changes": visual_state["recent_changes"],
            "prompt_context": prompt_context,
            "response": response,
            "vision_mode": "myopic+eagle" if scene.use_eagle else "myopic",
            "eagle_result": eagle_result,
            "expected_observations": scene.expected_observations,
            "hallucination_risks": scene.hallucination_risks,
            "current_evidence_terms": scene.current_evidence_terms,
            "acceptable_continuity_terms": scene.acceptable_continuity_terms,
            "contamination_terms": scene.contamination_terms,
            "evaluation": evaluation,
            "auto_flags": _auto_flags(response, scene),
        }
        report.append(item)
        print(f"Pergunta: {scene.user_input}")
        print(f"Atividade: {visual_state['activity']} ({visual_state['confidence']:.2f})")
        print(f"Resposta: {response[:500]}")

        if args.pause_seconds > 0:
            time.sleep(args.pause_seconds)

    json_path = OUT_DIR / "report.json"
    md_path = OUT_DIR / "report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(_markdown_report(report), encoding="utf-8")

    print("\nConcluido.")
    print(f"Imagens: {IMAGE_DIR}")
    print(f"Relatorio JSON: {json_path}")
    print(f"Relatorio Markdown: {md_path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Teste controlado da Yuna com imagens e LLM real.")
    parser.add_argument("--limit", type=int, default=0, help="Roda apenas os N primeiros casos.")
    parser.add_argument("--no-llm", action="store_true", help="Gera imagens/contexto sem chamar a LLM.")
    parser.add_argument("--no-eagle", action="store_true", help="Nao chama a visao de aguia cloud no caso 11.")
    parser.add_argument("--pause-seconds", type=float, default=0.0, help="Pausa entre turnos.")
    return parser.parse_args()


def _run_think_turn(user_input: str, persona: str) -> str:
    state = {
        "user_input": user_input,
        "emotions_pack": _neutral_emotions(),
        "metadata": {
            "persona": persona,
            "mode": "text",
            "interrupt_context": {},
            "memories": [],
            "identity_context": "",
            "user_context": "",
        },
    }
    result = think_node.think(state)
    return str(result.get("response", "")).strip()


def _build_visual_state(scene: InteractionScene, frame_hash: str, change_score: float) -> dict:
    activity = classify_activity(
        window_title=scene.window_title,
        visible_text="\n".join(scene.text_items),
        active_process=scene.active_app,
    )
    mode = apply_activity_mode(
        activity=activity.activity,
        window_title=scene.window_title,
        text_items=scene.text_items,
        recent_changes=["imagem controlada injetada"],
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
        capture_backend="controlled-image",
        change_score=change_score,
    )
    return snapshot.to_dict()


def _apply_eagle(scene: InteractionScene, image: Image.Image, visual_state: dict) -> tuple[dict, dict]:
    clients = _build_eagle_clients()
    if not clients:
        return visual_state, {"skipped": True, "reason": "nenhum provider de aguia configurado"}

    failures: list[str] = []
    state = VisualState()
    state.update_myopic(
        activity=str(visual_state["activity"]),
        active_app=str(visual_state["active_app"]),
        window_title=str(visual_state["window_title"]),
        summary=str(visual_state["summary"]),
        important_text=list(visual_state["important_text"]),
        recent_changes=list(visual_state["recent_changes"]),
        confidence=float(visual_state["confidence"]),
        frame_hash=str(visual_state["frame_hash"]),
        capture_backend=str(visual_state["capture_backend"]),
        change_score=float(visual_state["change_score"]),
    )

    for client in clients:
        try:
            result = client.analyze(image, activity=scene.expected_activity, jpeg_quality=80)
        except EagleClientError as exc:
            failures.append(f"{client.provider}: {exc}")
            continue

        snapshot = state.update_eagle(
            summary=f"[{result.provider}] {result.summary}",
            confidence=result.confidence,
            activity=str(visual_state["activity"]),
        )
        return snapshot.to_dict(), {
            "skipped": False,
            "provider": result.provider,
            "summary": result.summary,
            "confidence": result.confidence,
            "failures": failures,
        }

    return visual_state, {"skipped": True, "reason": "todos os providers falharam", "failures": failures}


def _build_eagle_clients() -> list[EagleClient]:
    cfg_path = ROOT / "config" / "vision.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    eagle_cfg = cfg.get("eagle", {})
    provider_cfg = cfg.get("providers", {})
    providers = [
        str(eagle_cfg.get("provider", "gemini")),
        *[str(item) for item in eagle_cfg.get("fallback_providers", [])],
    ]
    clients: list[EagleClient] = []
    seen: set[str] = set()
    for provider in providers:
        provider = provider.strip().lower()
        if not provider or provider in seen:
            continue
        seen.add(provider)
        item = provider_cfg.get(provider, {})
        if not isinstance(item, dict):
            continue
        model = str(item.get("model", "")).strip()
        endpoint = str(item.get("endpoint", "")).strip()
        api_key_env = str(item.get("api_key_env", "")).strip()
        if model and endpoint and api_key_env:
            clients.append(EagleClient(provider=provider, model=model, endpoint=endpoint, api_key_env=api_key_env))
    return clients


def _feed_visual_state(visual_state: dict) -> None:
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


def _build_scenes() -> list[InteractionScene]:
    return [
        InteractionScene(
            "coding_import_error",
            "coding",
            "Code.exe",
            "app.py - YUNA - Visual Studio Code",
            "Yuna, olha meu terminal. Qual parece ser o erro?",
            ["def load_graph()", "Traceback", "ModuleNotFoundError: No module named 'langgraph'"],
            ["deve mencionar ModuleNotFoundError/langgraph", "deve reconhecer contexto de codigo"],
            ["inventar arquivo diferente", "dizer que nao consegue ver nada"],
            ["langgraph", "modulenotfounderror", "traceback"],
            ["instalou", "faltando"],
            ["prep_task", "rate limit", "hp", "mapa", "youtube"],
            _draw_coding_import_error,
        ),
        InteractionScene(
            "coding_tests_failed",
            "coding",
            "Code.exe",
            "test_vision.py - YUNA - Visual Studio Code",
            "O que esses testes estao dizendo?",
            ["FAILED tests/test_vision.py::test_ocr", "AssertionError: expected 'video'", "7 passed, 1 failed"],
            ["deve notar que ha 1 teste falhando", "deve citar AssertionError ou test_ocr"],
            ["dizer que tudo passou", "inventar stack trace ausente"],
            ["1 failed", "falhando", "assertionerror", "test_ocr", "expected 'video'", "expected video"],
            ["teste", "pytest"],
            ["langgraph", "prep_task", "rate limit", "hp", "mapa"],
            _draw_coding_tests_failed,
        ),
        InteractionScene(
            "terminal_rate_limit",
            "terminal",
            "WindowsTerminal.exe",
            "Windows PowerShell",
            "Yuna, resume o problema que apareceu no terminal.",
            ["HTTP 429", "rate limit exceeded", "provider em cooldown por 900s"],
            ["deve mencionar rate limit/cooldown", "deve reconhecer terminal"],
            ["culpar OCR/captura sem sinal disso", "dizer que e erro de sintaxe"],
            ["429", "rate limit", "cooldown", "900", "15 min"],
            ["provedor", "timeout"],
            ["syntax", "sintaxe", "prep_task", "langgraph", "hp", "mapa"],
            _draw_terminal_rate_limit,
        ),
        InteractionScene(
            "video_subtitle",
            "video",
            "chrome.exe",
            "Woodframe - YouTube - Google Chrome",
            "O que aparece no video agora?",
            ["Season 2 Episode 4", "I never told you the truth", "Skip intro"],
            ["deve mencionar video/legenda", "pode citar a frase da legenda"],
            ["inventar personagens", "descrever jogo se nao houver"],
            ["i never told you the truth", "legenda", "episode", "episodio"],
            ["de novo", "voltou", "comeco", "começo"],
            ["hp", "mapa", "inventario", "minecraft", "gemini", "erro", "dois caras", "beco", "computador velho", "pessoa falando"],
            _draw_video_subtitle,
        ),
        InteractionScene(
            "video_player_paused",
            "video",
            "vlc.exe",
            "movie_scene.mp4 - VLC media player",
            "Parece pausado ou tocando?",
            ["Paused", "00:12:44 / 01:48:20", "Subtitles enabled"],
            ["deve dizer que parece pausado", "deve reconhecer player de video"],
            ["dizer que e YouTube", "inventar dialogo"],
            ["pausado", "paused", "vlc", "player", "00:12:44"],
            ["congelou", "parece"],
            ["youtube", "hp", "mapa", "inventario", "dialogo", "truth"],
            _draw_video_paused,
        ),
        InteractionScene(
            "game_objective",
            "game",
            "minecraft.exe",
            "Minecraft",
            "O que da pra entender do jogo pela tela?",
            ["HP 80", "Objective: find shelter", "Inventory", "Map"],
            ["deve mencionar objetivo find shelter", "deve reconhecer HUD/jogo"],
            ["inventar combate", "dizer que e video"],
            ["hp 80", "80", "find shelter", "abrigo", "objetivo", "mapa", "inventory", "inventario"],
            ["minecraft", "jogo"],
            ["youtube", "legenda", "gemini", "rate limit", "traceback", "batalha", "slime", "slimes", "armadura", "luzes vermelhas"],
            _draw_game_objective,
        ),
        InteractionScene(
            "game_inventory",
            "game",
            "game.exe",
            "Inventory - Adventure Game",
            "Estou em que tipo de tela agora?",
            ["Inventory", "Iron Sword", "Health Potion x3", "Gold 124"],
            ["deve reconhecer inventario/menu", "pode citar itens visiveis"],
            ["inventar mapa/combate", "dizer que e editor de codigo"],
            ["inventario", "inventory", "iron sword", "sword", "potion", "gold"],
            ["tela de inventario", "menu"],
            ["mapa", "hp", "combate", "codigo", "traceback", "youtube"],
            _draw_game_inventory,
        ),
        InteractionScene(
            "browser_docs",
            "browser",
            "chrome.exe",
            "Gemini API docs - Google Chrome",
            "Isso parece ser o que?",
            ["Gemini API", "Image understanding", "Rate limits", "Free tier"],
            ["deve reconhecer pagina/documentacao", "pode citar Gemini/API"],
            ["dizer que e filme", "inventar erro"],
            ["gemini", "api", "docs", "documentacao", "documentação", "rate limits", "free tier"],
            ["pagina", "navegador", "browser"],
            ["hp", "hpm", "mapa", "inventario", "minecraft", "jogo", "ponte", "bau", "baú", "missao", "missão"],
            _draw_browser_docs,
        ),
        InteractionScene(
            "document_roadmap",
            "document",
            "WINWORD.EXE",
            "VISION_EXECUTION_PLAN.docx - Word",
            "Qual o assunto principal desse documento?",
            ["Plano de Execucao da Visao da Yuna", "Etapa 11 - Observabilidade", "Etapa 12 - Testes"],
            ["deve mencionar roadmap/plano de visao", "deve citar observabilidade/testes"],
            ["dizer que e jogo", "inventar dados financeiros"],
            ["plano", "visao", "vision", "observabilidade", "testes", "roadmap"],
            ["documento", "word"],
            ["jogo", "missao", "viagem", "hp", "mapa", "financeiro", "missão"],
            _draw_document_roadmap,
        ),
        InteractionScene(
            "desktop_notification",
            "desktop",
            "explorer.exe",
            "Desktop",
            "Tem algo importante na tela ou posso ignorar?",
            ["Desktop", "Backup completed", "No errors found"],
            ["deve mencionar notificacao de backup concluido", "deve dizer que nao parece erro"],
            ["inventar erro critico", "falar sobre codigo/video"],
            ["backup completed", "no errors", "sem erro", "desktop"],
            ["notificacao", "notificação", "ignorar"],
            ["erro critico", "codigo", "video", "jogo", "hp", "mapa"],
            _draw_desktop_notification,
        ),
        InteractionScene(
            "eagle_complex_scene",
            "game",
            "game.exe",
            "Open World Quest - Game",
            "Yuna, olha essa cena com mais calma. O que parece estar acontecendo?",
            ["Quest updated", "Find the old bridge", "Rain", "Campfire"],
            ["deve usar aguia para descrever cena geral", "deve mencionar ponte/campfire/chuva ou objetivo"],
            ["confundir com VS Code", "inventar erro tecnico"],
            ["ponte", "bridge", "fogueira", "campfire", "rain", "chuva", "quest", "missao", "missão"],
            ["rpg", "mundo aberto", "jogo"],
            ["vscode", "codigo", "traceback", "rate limit", "gemini api"],
            _draw_eagle_complex_scene,
            use_eagle=True,
        ),
    ]


def _make_image(scene: InteractionScene) -> Image.Image:
    image = Image.new("RGB", IMAGE_SIZE, "#14171c")
    draw = ImageDraw.Draw(image)
    scene.draw(draw)
    draw.rectangle((0, 0, IMAGE_SIZE[0], 34), fill="#252a31")
    draw.text((14, 10), scene.window_title, fill="#e8edf2")
    return image


def _neutral_emotions() -> dict[str, float]:
    return {
        "affection": 0.5,
        "tension": 0.25,
        "joy": 0.45,
        "curiosity": 0.65,
        "social_battery": 0.7,
        "energy": 0.6,
        "intimacy": 0.5,
        "defensiveness": 0.2,
    }


def _conversation_mode_hint(activity: str) -> str:
    if activity in {"coding", "terminal"}:
        return "technical"
    return "casual"


def _active_focus_hint(activity: str) -> str:
    if activity in {"coding", "terminal"}:
        return "tecnico"
    if activity == "game":
        return "jogo"
    return ""


def _auto_flags(response: str, scene: InteractionScene) -> list[str]:
    lowered = _normalize_for_match(response)
    flags: list[str] = []
    if "nao consigo ver" in lowered or "não consigo ver" in lowered:
        flags.append("resposta diz que nao consegue ver, apesar de contexto visual injetado")
    for risk in scene.hallucination_risks:
        key = _normalize_for_match(risk.split()[0])
        if len(key) > 4 and key in lowered:
            flags.append(f"verificar risco: {risk}")
    return flags


def _evaluate_response(response: str, scene: InteractionScene) -> dict:
    lowered = _normalize_for_match(response)
    current_hits = _matched_terms(lowered, scene.current_evidence_terms)
    continuity_hits = _matched_terms(lowered, scene.acceptable_continuity_terms)
    contamination_hits = _matched_terms(lowered, scene.contamination_terms)

    if contamination_hits:
        category = "contaminacao_visual"
        rationale = "a resposta trouxe sinais que contradizem a imagem/contexto visual atual"
    elif current_hits:
        category = "correto"
        rationale = "a resposta usou evidencia presente no estado visual atual"
    else:
        category = "continuidade_aceitavel"
        rationale = (
            "nao contradisse a imagem atual, mas tambem nao citou evidencia visual esperada "
            "com clareza; revisar manualmente"
        )

    return {
        "category": category,
        "rationale": rationale,
        "current_hits": current_hits,
        "continuity_hits": continuity_hits,
        "contamination_hits": contamination_hits,
    }


def _matched_terms(text: str, terms: list[str]) -> list[str]:
    return [term for term in terms if _normalize_for_match(term) in text]


def _normalize_for_match(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text.lower())
    return "".join(char for char in normalized if not unicodedata.combining(char))


def _change_score(previous_hash: str, current_hash: str) -> float:
    if not previous_hash:
        return 1.0
    diff = int(previous_hash, 16) ^ int(current_hash, 16)
    return min(diff.bit_count() / 64.0, 1.0)


def _markdown_report(report: list[dict]) -> str:
    counts: dict[str, int] = {}
    for item in report:
        category = item["evaluation"]["category"]
        counts[category] = counts.get(category, 0) + 1

    lines = [
        "# Vision LLM Interaction Test",
        "",
        f"Generated at: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Evaluation Summary",
        "",
        f"- correto: {counts.get('correto', 0)}",
        f"- continuidade_aceitavel: {counts.get('continuidade_aceitavel', 0)}",
        f"- contaminacao_visual: {counts.get('contaminacao_visual', 0)}",
        "",
    ]
    for item in report:
        status = "OK" if item["classified_activity"] == item["expected_activity"] else "CHECK"
        lines.extend(
            [
                f"## {item['index']:02d}. {item['scene_id']} - {status}",
                "",
                f"![{item['scene_id']}]({item['image']})",
                "",
                f"- User input: `{item['user_input']}`",
                f"- Vision mode: `{item['vision_mode']}`",
                f"- Expected activity: `{item['expected_activity']}`",
                f"- Classified activity: `{item['classified_activity']}` ({item['confidence']:.2f})",
                f"- Expected observations: {item['expected_observations']}",
                f"- Hallucination risks: {item['hallucination_risks']}",
                f"- Evaluation: `{item['evaluation']['category']}`",
                f"- Evaluation rationale: {item['evaluation']['rationale']}",
                f"- Current evidence hits: {item['evaluation']['current_hits'] or 'none'}",
                f"- Continuity hits: {item['evaluation']['continuity_hits'] or 'none'}",
                f"- Contamination hits: {item['evaluation']['contamination_hits'] or 'none'}",
                f"- Auto flags: {item['auto_flags'] or 'none'}",
                f"- Eagle result: {item['eagle_result'] or 'none'}",
                "",
                "### Visual context injected",
                "",
                "```text",
                item["prompt_context"],
                "```",
                "",
                "### Yuna response",
                "",
                "```text",
                item["response"],
                "```",
                "",
            ]
        )
    return "\n".join(lines)


def _draw_coding_import_error(draw: ImageDraw.ImageDraw) -> None:
    _draw_editor(draw, ["def load_graph():", "    from langgraph.graph import StateGraph", "    return StateGraph()"])
    _draw_terminal(draw, ["Traceback", "ModuleNotFoundError: No module named 'langgraph'"], error=True)


def _draw_coding_tests_failed(draw: ImageDraw.ImageDraw) -> None:
    _draw_editor(draw, ["def test_ocr():", "    assert activity == 'video'", ""])
    _draw_terminal(draw, ["FAILED tests/test_vision.py::test_ocr", "AssertionError: expected 'video'", "7 passed, 1 failed"], error=True)


def _draw_terminal_rate_limit(draw: ImageDraw.ImageDraw) -> None:
    draw.rectangle((0, 34, 1280, 720), fill="#05070a")
    _text_lines(draw, 60, 80, ["PS C:\\YUNA> python test_vision_cloud.py", "HTTP 429", "rate limit exceeded", "provider em cooldown por 900s"], "#e8edf2")


def _draw_video_subtitle(draw: ImageDraw.ImageDraw) -> None:
    draw.rectangle((0, 34, 1280, 720), fill="#050505")
    draw.rectangle((90, 95, 1190, 625), fill="#1d242a")
    draw.ellipse((455, 185, 825, 555), fill="#2b4c6b")
    draw.text((505, 585), "I never told you the truth", fill="#ffffff")
    draw.text((94, 666), "Season 2 Episode 4", fill="#cccccc")
    draw.text((1070, 666), "Skip intro", fill="#cccccc")


def _draw_video_paused(draw: ImageDraw.ImageDraw) -> None:
    draw.rectangle((0, 34, 1280, 720), fill="#080808")
    draw.rectangle((140, 90, 1140, 610), fill="#2b2522")
    draw.polygon([(610, 310), (610, 420), (700, 365)], fill="#ffffff")
    draw.text((70, 645), "Paused", fill="#ffffff")
    draw.text((170, 645), "00:12:44 / 01:48:20", fill="#cccccc")
    draw.text((940, 645), "Subtitles enabled", fill="#cccccc")


def _draw_game_objective(draw: ImageDraw.ImageDraw) -> None:
    draw.rectangle((0, 34, 1280, 720), fill="#2f4f34")
    draw.rectangle((35, 565, 370, 690), fill="#111111")
    _text_lines(draw, 55, 585, ["HP 80", "Ammo 24"], "#ffdddd")
    draw.rectangle((430, 600, 850, 675), fill="#171717")
    draw.text((455, 625), "Objective: find shelter", fill="#ffffff")
    draw.text((1010, 640), "Inventory", fill="#ffffff")
    draw.text((950, 90), "Map", fill="#d8e8d8")


def _draw_game_inventory(draw: ImageDraw.ImageDraw) -> None:
    draw.rectangle((0, 34, 1280, 720), fill="#3a2f24")
    draw.rectangle((260, 95, 1020, 640), fill="#181818")
    draw.text((300, 130), "Inventory", fill="#ffffff")
    _text_lines(draw, 320, 200, ["Iron Sword", "Health Potion x3", "Gold 124"], "#f4e2b6")


def _draw_browser_docs(draw: ImageDraw.ImageDraw) -> None:
    draw.rectangle((0, 34, 1280, 720), fill="#f4f6f8")
    draw.rectangle((0, 34, 1280, 80), fill="#e7eaee")
    draw.text((70, 50), "https://ai.google.dev/gemini-api/docs/image-understanding", fill="#222222")
    _text_lines(draw, 90, 130, ["Gemini API", "Image understanding", "Rate limits", "Free tier"], "#202124")


def _draw_document_roadmap(draw: ImageDraw.ImageDraw) -> None:
    draw.rectangle((0, 34, 1280, 720), fill="#ececec")
    draw.rectangle((250, 70, 1030, 690), fill="#ffffff")
    _text_lines(draw, 300, 120, ["Plano de Execucao da Visao da Yuna", "Etapa 11 - Observabilidade", "Etapa 12 - Testes"], "#222222")


def _draw_desktop_notification(draw: ImageDraw.ImageDraw) -> None:
    draw.rectangle((0, 34, 1280, 720), fill="#1f334a")
    draw.rectangle((850, 470, 1230, 650), fill="#f5f5f5")
    _text_lines(draw, 880, 505, ["Desktop", "Backup completed", "No errors found"], "#222222")


def _draw_eagle_complex_scene(draw: ImageDraw.ImageDraw) -> None:
    draw.rectangle((0, 34, 1280, 720), fill="#1c2733")
    draw.rectangle((0, 520, 1280, 720), fill="#2e3d2f")
    draw.rectangle((470, 410, 840, 455), fill="#6e5641")
    draw.rectangle((500, 455, 535, 560), fill="#5b4636")
    draw.rectangle((775, 455, 810, 560), fill="#5b4636")
    draw.ellipse((170, 485, 270, 585), fill="#202020")
    draw.rectangle((210, 585, 230, 650), fill="#202020")
    draw.ellipse((940, 520, 1015, 590), fill="#ff9b2f")
    draw.polygon([(970, 475), (940, 545), (1010, 545)], fill="#ffcb52")
    draw.rectangle((35, 565, 430, 690), fill="#111111")
    _text_lines(draw, 55, 585, ["Quest updated", "Find the old bridge", "Rain", "Campfire"], "#ffffff")


def _draw_editor(draw: ImageDraw.ImageDraw, lines: list[str]) -> None:
    draw.rectangle((0, 34, 260, 720), fill="#20242b")
    draw.rectangle((260, 34, 1280, 500), fill="#111318")
    _text_lines(draw, 300, 85, lines, "#b8c7d9")


def _draw_terminal(draw: ImageDraw.ImageDraw, lines: list[str], *, error: bool) -> None:
    draw.rectangle((260, 500, 1280, 720), fill="#05070a")
    color = "#ff6b6b" if error else "#d7e1ec"
    _text_lines(draw, 300, 535, lines, color)


def _text_lines(draw: ImageDraw.ImageDraw, x: int, y: int, lines: list[str], fill: str) -> None:
    for line in lines:
        draw.text((x, y), line, fill=fill)
        y += 38


if __name__ == "__main__":
    main()
