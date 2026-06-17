import time
import os
import sys
import base64
from io import BytesIO
from datetime import datetime

# Garante que o Python consiga encontrar o pacote yuna no diretório atual
sys.path.append(os.getcwd())

try:
    import pyautogui
    from PIL import Image
    from langchain_core.messages import HumanMessage
    from langchain_openai import ChatOpenAI
    from yuna.core.config import get_env
except ImportError as e:
    print(f"❌ Erro ao importar dependências: {e}")
    sys.exit(1)

# Configurações do Teste
NUM_FRAMES = 15
INTERVALO_SEGUNDOS = 4.0
MODELO_OPENROUTER = "nvidia/nemotron-nano-12b-v2-vl:free"
PROMPT_VISAO = "Descreva os elementos visuais importantes nesta tela de forma resumida, focando na interface, textos legíveis e contexto da ação."

def capturar_tela_base64() -> str:
    """Captura a tela, redimensiona e converte direto para Base64."""
    img = pyautogui.screenshot()
    # O redimensionamento (1280x720) é vital para não estourar o limite de tokens da API
    img = img.resize((1280, 720), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=80) # JPEG é mais leve para a rede que PNG
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

def executar_benchmark():
    api_key = get_env("OPENROUTER_API_KEY")
    if not api_key:
        print("❌ ERRO: OPENROUTER_API_KEY não encontrada no arquivo .env!")
        return

    print("=" * 70)
    print(" ☁️  YUNA CLOUD VISION BENCHMARK (OpenRouter / Gemini 1.5 Flash)")
    print(f" 🎯 Meta: {NUM_FRAMES} capturas | ⏱️ Intervalo: {INTERVALO_SEGUNDOS}s (Respeitando 15 RPM)")
    print("=" * 70 + "\n")

    # Inicializa o cliente LLM (Idêntico ao que a Yuna usa no llm.py)
    chat = ChatOpenAI(
        model=MODELO_OPENROUTER,
        openai_api_key=api_key,
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.2,
        max_tokens=300 # Limita o tamanho da resposta para ser rápida e barata
    )

    tempos_latencia = []
    tokens_totais_entrada = 0
    tokens_totais_saida = 0

    tempo_inicio_total = time.time()

    for i in range(1, NUM_FRAMES + 1):
        inicio_frame = time.time()
        print(f"📸 [FRAME {i:02d}/{NUM_FRAMES}] {datetime.now().strftime('%H:%M:%S')}")
        
        # 1. Captura
        t_cap = time.time()
        b64_img = capturar_tela_base64()
        tempo_captura = time.time() - t_cap

        # 2. Monta o payload multimodal
        mensagem = HumanMessage(
            content=[
                {"type": "text", "text": PROMPT_VISAO},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}}
            ]
        )

        # 3. Chamada de Rede (API)
        t_api = time.time()
        try:
            resposta = chat.invoke([mensagem])
            # Extração de Metadados (Tokens)
            metadata = resposta.response_metadata
            token_usage = metadata.get("token_usage", {})
            t_in = token_usage.get("prompt_tokens", 0)
            t_out = token_usage.get("completion_tokens", 0)
            
            tokens_totais_entrada += t_in
            tokens_totais_saida += t_out
            conteudo_visao = resposta.content
            
        except Exception as e:
            conteudo_visao = f"FALHA NA API: {e}"
            t_in, t_out = 0, 0
            
        tempo_api = time.time() - t_api
        tempos_latencia.append(tempo_api)

        # 4. Exibição do Log Detalhado
        print(f"   ├─ ⏱️ Tempos   -> Captura: {tempo_captura*1000:.1f}ms | Latência API: {tempo_api:.2f}s")
        print(f"   ├─ 🪙 Tokens   -> Entrada (Img+Prompt): {t_in} | Saída (Desc): {t_out}")
        print("   └─ 👁️ O que a Yuna 'viu':\n")
        
        # Imprime o texto com margem para facilitar a leitura
        linhas_resposta = conteudo_visao.strip().split('\n')
        for linha in linhas_resposta:
            print(f"      {linha}")
        print("-" * 70)

        # 5. Controle de Cadência (Rate Limit de 15 RPM = 4 segundos cravados por ciclo)
        tempo_decorrido = time.time() - inicio_frame
        tempo_espera = INTERVALO_SEGUNDOS - tempo_decorrido
        if tempo_espera > 0 and i < NUM_FRAMES:
            time.sleep(tempo_espera)

    # Resumo Final
    tempo_total = time.time() - tempo_inicio_total
    latencia_media = sum(tempos_latencia) / len(tempos_latencia) if tempos_latencia else 0

    print("\n" + "=" * 70)
    print(" 📊 RELATÓRIO FINAL DO BENCHMARK NA NUVEM")
    print("=" * 70)
    print(f" ⏱️ Tempo total de execução: {tempo_total:.2f}s")
    print(f" ⚡ Latência Média da API:   {latencia_media:.2f}s por frame")
    print(f" 🪙 Tokens Totais Consumidos: {tokens_totais_entrada} (Entrada) + {tokens_totais_saida} (Saída)")
    
    # Custo estimado no OpenRouter para Gemini 1.5 Flash ($0.075 / 1M input e $0.30 / 1M output)
    custo_in = (tokens_totais_entrada / 1_000_000) * 0.075
    custo_out = (tokens_totais_saida / 1_000_000) * 0.30
    custo_total = custo_in + custo_out
    
    print(f" 💸 Custo Estimado (USD):    ${custo_total:.6f}")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    executar_benchmark()