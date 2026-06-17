# Plano de Execucao da Visao da Yuna

Este documento e a referencia operacional para implementar a nova arquitetura de visao da Yuna. Ele deve ser lido antes de cada task relacionada a `yuna/services/vision`, `yuna/brain/nodes/think.py`, `config/vision.yaml` ou integracoes de contexto visual.

## 1. Entendimento do Objetivo

A Yuna e uma IA full-duplex, autonoma e conversacional. O foco principal dela e manter uma conversa natural no estilo bate e volta, sem travar a resposta esperando percepcao visual. A visao precisa rodar em paralelo, alimentar um estado visual vivo e permitir que a Yuna tenha consciencia constante do que esta acontecendo na tela.

O usuario quer que a Yuna consiga:

- observar codigo no VS Code e entender arquivo ativo, erros, terminal, trechos relevantes e mudancas;
- acompanhar videos, series e filmes com nocao de cena, legenda, player e mudancas visuais;
- observar jogos, entender HUD, menus, objetivos, combate, mapa, inventario e mudancas de contexto;
- comentar naturalmente sobre o que percebe, sem depender de gatilhos diretos do usuario;
- manter baixa latencia de voz, mesmo com visao ativa;
- usar nuvem gratuita quando necessario, porque nao ha budget para API paga;
- evitar modelos VLM locais pesados, porque testes com Qwen3-VL consumiram cerca de 80% da RX 7600 e tornaram o uso inviavel.

## 2. Estado Atual do Projeto

O comando correto para iniciar o modo voz no ambiente atual e:

```powershell
.\venv\Scripts\python.exe -u -m yuna.main voice
```

O comando `python -m yuna.main voice` usando o Python global falhou por falta de dependencias como `langgraph`.

Arquivos relevantes ja existentes:

- `yuna/main.py`: inicia `audio_loop`, compila o grafo, cria `VisionDaemon` e mantem o loop de voz.
- `yuna/services/vision/vision_daemon.py`: daemon de visao atual, baseado em screenshot, OpenRouter e eventos.
- `yuna/services/vision/grounding_service.py`: servico de grounding ja existente.
- `yuna/services/vision/window_utils.py`: utilitario de janela ativa.
- `yuna/brain/nodes/think.py`: ja possui cache em memoria para eventos `VISION_DATA_UPDATED` e `GROUNDING_RESULT_READY`.
- `yuna/observability/bus.py`: ja possui eventos de visao e grounding.
- `config/vision.yaml`: configuracao atual da visao.
- `logs/vision.log`: log especifico da visao.

Problemas observados:

- `VisionDaemon` atual usa `pyautogui.screenshot()`, que falhou no ambiente de teste com `screen grab failed`.
- OpenRouter ja bateu rate limit gratuito (`free-models-per-day` e `free-models-per-min`).
- O daemon atual mistura captura local, chamada cloud, logica de modo e emissao de contexto em uma classe grande.
- A visao atual pode poluir logs e contexto se o provider cloud falhar repetidamente.
- A arquitetura desejada precisa reduzir lixo no prompt e entregar somente contexto visual compacto e relevante.

## 3. Decisao Arquitetural

A arquitetura correta sera composta por camadas independentes:

1. Captura local continua.
2. Visao miope local continua.
3. Estado visual compacto.
4. Classificador de atividade.
5. Visao de aguia cloud com budget gratuito.
6. Integracao passiva no pensamento da Yuna.

Regra central:

```text
A visao roda sempre em background.
A conversa nunca espera a visao.
O prompt recebe apenas resumo visual compacto e diffs relevantes.
```

## 4. Definicoes Importantes

### 4.1 Visao Miope

Visao local, barata e frequente. Ela deve rodar a cada X segundos independentemente do usuario falar.

Responsabilidades:

- capturar tela ou regioes relevantes;
- detectar janela ativa e processo ativo;
- fazer OCR local;
- detectar mudancas entre frames;
- resumir texto visivel;
- reconhecer tipo de atividade;
- atualizar estado visual compacto.

Ela nao deve:

- chamar VLM local pesado;
- enviar OCR bruto para o prompt;
- bloquear o pipeline de audio;
- depender de fala do usuario para rodar.

### 4.2 Visao de Aguia

Visao cloud, mais profunda, usada com cuidado por limite gratuito.

Responsabilidades:

- interpretar cenas complexas;
- entender layout, objetos, situacao geral, jogo, video ou contexto visual nao textual;
- validar ou enriquecer o estado miope;
- processar mosaicos de frames em vez de frames isolados quando fizer sentido.

Ela nao deve:

- rodar a cada poucos segundos;
- ser condicao para a Yuna responder;
- bater rate limit sem cooldown;
- despejar descricoes longas no prompt.

### 4.3 Estado Visual Compacto

O produto final da visao deve ser um JSON pequeno, estavel e util.

Formato alvo:

```json
{
  "schema_version": 1,
  "activity": "coding",
  "active_app": "VS Code",
  "window_title": "vision_daemon.py - YUNA",
  "summary": "Editor aberto em modulo de visao; terminal mostra erro recorrente de captura.",
  "important_text": [
    "def _capture_screen",
    "screen grab failed"
  ],
  "recent_changes": [
    "terminal recebeu novo erro",
    "arquivo ativo continua vision_daemon.py"
  ],
  "eagle_summary": "Ultima analise profunda confirmou que o problema principal e captura de tela.",
  "confidence": 0.82,
  "updated_at": "2026-06-10T00:00:00"
}
```

## 5. Providers Cloud Gratuitos

Decisao inicial:

- principal: Gemini API, por suportar imagem e video em free tier;
- fallback experimental: Groq vision;
- OpenRouter: manter apenas como fallback, porque o limite gratuito ja foi atingido no projeto.

Observacao: limites gratuitos mudam com frequencia. Antes de implementar chamadas novas, verificar documentacao oficial atualizada.

Status em 2026-06-10: implementado suporte multi-provider em `eagle_client.py`. O Gemini usa `generateContent` com imagem inline; Groq usa endpoint OpenAI-compatible com `image_url` base64 e JSON mode; OpenRouter usa endpoint OpenAI-compatible como ultimo fallback. O `VisionDaemon` agora monta a cadeia `gemini -> groq -> openrouter` a partir de `config/vision.yaml` e tenta o proximo provider quando o anterior falha. Fontes verificadas: Gemini Image Understanding, Groq Vision Docs, OpenRouter Image Inputs e OpenRouter FAQ de free models/rate limit.

## 6. Conflito Com Regras Antigas

`.clinerules` ainda contem uma regra antiga dizendo que o contexto visual deve ser persistido em arquivo de texto. O estado atual do codigo ja migrou parte disso para eventos e cache em memoria.

Para esta nova fase, a regra operacional sera:

- comunicacao entre servicos em runtime: usar `observability.bus`;
- estado visual atual: manter em memoria no processo;
- snapshots/debug: podem ser gravados em `data/` quando ajudarem auditoria ou testes;
- prompt da Yuna: receber texto compacto vindo do cache, nao OCR bruto e nao arquivo despejado.

Se houver conflito durante implementacao, priorizar desacoplamento por eventos e baixa latencia.

Status em 2026-06-10: conflito resolvido. `.clinerules` agora define `Event-Driven Context` e proibe arquivo como canal principal de contexto visual. Diretrizes permanentes de personalidade pertencem exclusivamente a `yuna/cognition/`; `yuna/brain/prompts.py` foi removido para evitar duplicacao de persona. A unica persistencia visual restante e `data/latest_screenshot.png`, permitida como snapshot/debug e insumo tecnico do grounding.

## 7. Plano de Execucao

### Etapa 0 - Auditoria Inicial

Objetivo: confirmar o estado real antes de editar.

Tarefas:

- ler `yuna/services/vision/vision_daemon.py` inteiro;
- ler `yuna/services/vision/grounding_service.py` inteiro;
- ler `yuna/brain/nodes/think.py` inteiro;
- ler `yuna/observability/events.py` e `yuna/observability/bus.py`;
- ler `config/vision.yaml`;
- mapear onde a visao escreve em disco, emite eventos ou injeta prompt;
- registrar problemas atuais antes de refatorar.

Saida esperada:

- lista curta dos pontos de acoplamento;
- lista dos eventos existentes;
- decisao se sera refatoracao incremental ou substituicao parcial do daemon.

### Etapa 1 - Configuracao Nova da Visao

Objetivo: transformar `config/vision.yaml` em configuracao de arquitetura, nao so modelo cloud.

Campos planejados:

```yaml
capture:
  enabled: true
  backend: mss
  interval_seconds: 1.0
  resize_width: 1280
  resize_height: 720

myopic:
  enabled: true
  interval_seconds: 1.0
  ocr_enabled: true
  max_text_items: 12
  min_change_score: 0.05

activity:
  enabled: true

eagle:
  enabled: true
  provider: gemini
  min_interval_seconds: 180
  cooldown_seconds: 600
  daily_budget: 40
  mosaic_frames: 6
  fallback_provider: groq
```

Regras:

- todos os defaults devem ser seguros;
- se chave cloud faltar, o sistema deve continuar com visao miope;
- se captura falhar, emitir evento de degradacao e tentar novamente depois.

### Etapa 2 - Captura Local Robusta

Objetivo: substituir ou encapsular captura com `mss`, evitando dependencia primaria de `pyautogui.screenshot()`.

Status em 2026-06-10: implementada a camada `screen_capture.py` com backend `auto`, tentativa primaria via `mss`, fallback via `pyautogui`, hash perceptual simples e persistencia controlada do ultimo PNG. No sandbox do Codex ambos os backends falham por falta de sessao grafica (`BitBlt` e `screen grab failed`), mas o daemon trata a falha sem derrubar a Yuna. A validacao real precisa ser feita no desktop do usuario.

Tarefas:

- criar helper de captura em `yuna/services/vision/screen_capture.py`;
- usar `mss` como backend principal;
- manter fallback para `pyautogui` se fizer sentido;
- reduzir imagem para tamanho configurado;
- calcular hash e hash perceptual simples;
- salvar `data/latest_screenshot.png` apenas para debug e grounding;
- nunca deixar falha de screenshot derrubar o daemon.

Saida esperada:

- funcao ou classe pequena, testavel e isolada;
- smoke test de captura;
- erro de captura com cooldown de log para nao poluir terminal.

### Etapa 3 - Estado Visual Compacto

Objetivo: criar uma estrutura unica para o estado visual vivo.

Status em 2026-06-10: implementado `visual_state.py` com `VisualSnapshot` e `VisualState` thread-safe. O estado agora sanitiza listas, deduplica textos, limita tamanho de campos, preserva `active_app`, `capture_backend`, `change_score`, timestamps e resumo de aguia. O `think.py` passou a tratar `visual_state` estruturado como contrato principal e usa `description` apenas como fallback.

Tarefas:

- criar `yuna/services/vision/visual_state.py`;
- definir `TypedDict` ou `dataclass` para estado visual;
- incluir campos: activity, active_app, window_title, summary, important_text, recent_changes, eagle_summary, confidence, timestamps;
- proteger estado compartilhado com `threading.Lock`;
- oferecer metodos `update_myopic`, `update_eagle`, `snapshot`;
- garantir que `snapshot` retorne copia, nao referencia mutavel.

Saida esperada:

- estado visual em memoria, pequeno e seguro para threads;
- nenhum consumidor precisa conhecer detalhes de OCR, cloud ou captura.

### Etapa 4 - Visao Miope Local

Objetivo: criar a camada que roda sempre e produz consciencia basica.

Status em 2026-06-10: implementado `myopic_vision.py` com `MyopicVisionService`. O daemon agora delega a camada local para esse servico, que captura frame, persiste screenshot para debug/grounding, controla intervalo de OCR, detecta mudanca visual por hash perceptual, le janela/processo ativo, classifica atividade e produz resumo compacto sem LLM. O processo ativo usa `psutil` via `window_utils.get_active_process_name()` com fallback silencioso para titulo da janela.

Tarefas:

- criar ou extrair `MyopicVisionService`;
- capturar frame em intervalo fixo configuravel;
- detectar app ativo e titulo da janela;
- aplicar OCR local quando disponivel;
- filtrar OCR ruim;
- reduzir texto repetido;
- detectar mudancas relevantes;
- gerar resumo curto baseado em regras, sem LLM;
- atualizar `VisualState`;
- emitir evento `VISION_DATA_UPDATED` com contexto compacto.

Heuristicas iniciais:

- se app ativo contem `Code`, `VS Code`, `Cursor` ou extensoes `.py`, atividade = `coding`;
- se titulo contem navegador, YouTube, Netflix, Prime, player ou video, atividade = `video`;
- se app esta em fullscreen e OCR tem HUD/menus ou titulo de jogo, atividade = `game`;
- se terminal visivel contem `Traceback`, `ERROR`, `failed`, `ModuleNotFoundError`, marcar como texto importante;
- descartar OCR que repete exatamente o estado anterior.

Saida esperada:

- Yuna recebe contexto visual atual mesmo sem aguia;
- prompt nao recebe OCR bruto;
- consumo de GPU permanece baixo.

### Etapa 5 - Classificador de Atividade

Objetivo: adaptar a leitura visual ao que o usuario esta fazendo.

Status em 2026-06-10: classificador fortalecido com scoring por processo ativo, titulo de janela e OCR resumido. Categorias cobertas: `coding`, `video`, `game`, `browser`, `terminal`, `document`, `desktop`. Conteudo de video dentro de navegador agora e classificado como `video`, nao apenas `browser`. O resultado inclui `scores` por categoria, confianca e motivo para facilitar observabilidade e ajuste fino.

Tarefas:

- criar `yuna/services/vision/activity_classifier.py`;
- classificar `coding`, `browser`, `video`, `game`, `terminal`, `document`, `desktop`;
- basear classificacao em titulo de janela, processo ativo, OCR e mudanca visual;
- retornar tambem confianca e motivo;
- usar essa classificacao para escolher crops, resumo e politica da aguia.

Saida esperada:

- VS Code prioriza editor, terminal e erros;
- video prioriza legenda, titulo, cena e player;
- jogo prioriza HUD, menus, objetivos e mudancas rapidas.

### Etapa 6 - Politica de Budget da Aguia

Objetivo: permitir cloud gratuita sem estourar limite.

Status em 2026-06-10: budget finalizado com politicas por atividade em `config/vision.yaml`. `EagleBudget` agora aplica `min_interval_seconds`, `min_change_score` e `cost` por `coding`, `terminal`, `video`, `game`, `browser`, `document` e `desktop`, alem de registrar uso diario por atividade em `data/vision_budget.json`. Chamadas forçadas ignoram intervalo/mudanca, mas ainda respeitam budget diario e cooldown de rate limit.

Tarefas:

- criar `yuna/services/vision/eagle_budget.py`;
- controlar chamadas por dia, por minuto e cooldown;
- persistir contadores simples em `data/vision_budget.json`;
- se bater erro 429, ativar cooldown longo;
- permitir provider fallback se principal falhar;
- expor decisao: `can_call(provider, activity, change_score)`.

Politica inicial:

- coding: minimo 5 minutos entre chamadas, exceto mudanca visual forte;
- video: minimo 3 minutos, preferir mosaico;
- game: minimo 2 minutos, se houver mudanca alta;
- desktop geral: minimo 5 minutos;
- erro 429: cooldown de 10 a 30 minutos.

Saida esperada:

- nenhuma tempestade de requests;
- log claro de por que a aguia rodou ou foi pulada;
- uso gratuito previsivel.

### Etapa 7 - Cliente Cloud de Aguia

Objetivo: implementar provider cloud com retorno estruturado.

Status em 2026-06-10: cliente cloud completado em `eagle_client.py` com suporte a mosaico temporal de frames (`make_mosaic`), provider principal Gemini e fallbacks Groq/OpenRouter. As respostas agora passam por parsing JSON, normalizacao, deduplicacao de listas, limite de tamanho e clamp de `confidence` entre 0 e 1. Se o provider retornar texto nao-JSON, o cliente degrada para um resumo curto em vez de propagar erro. O `VisionDaemon` mantem um buffer de frames configurado por `eagle.mosaic_frames`, envia esse mosaico para a aguia, tenta providers em cadeia e registra rate limit sem interromper a visao miope.

Tarefas:

- criar `yuna/services/vision/eagle_client.py`;
- provider principal: Gemini;
- fallback: Groq se configurado;
- manter OpenRouter como opcional;
- enviar imagem ou mosaico com prompt curto;
- pedir JSON estrito;
- validar resposta;
- truncar e normalizar resumo antes de atualizar estado visual;
- nunca propagar excecao para o daemon.

Prompt alvo da aguia:

```text
Analise a tela para uma assistente full-duplex. Responda apenas JSON.
Foque no que mudou, no que e util para conversa e no que a pessoa esta fazendo.
Nao descreva detalhes irrelevantes.
```

Campos esperados:

```json
{
  "activity": "coding",
  "scene_summary": "...",
  "important_objects": ["..."],
  "important_text": ["..."],
  "user_context": "...",
  "risks_or_errors": ["..."],
  "confidence": 0.8
}
```

### Etapa 8 - Refatorar VisionDaemon

Objetivo: transformar o daemon atual em orquestrador leve das camadas de visao.

Status em 2026-06-10: refatoracao concluida. `VisionDaemon` ficou responsavel pelo loop da thread, carga de configuracao, chamada da visao miope, atualizacao do `VisualState` e emissao do snapshot compacto. A responsabilidade de buffer de frames, agendamento da aguia, thread cloud, fallback entre providers, cooldown por rate limit e desativacao por chave ausente foi extraida para `eagle_vision.py` em `EagleVisionService`. Com isso, falhas cloud continuam isoladas da captura local e da conversa full-duplex.

Tarefas:

- manter `VisionDaemon` como thread daemon principal;
- remover logica pesada e repetitiva da classe;
- usar `Event.wait(timeout)` em vez de `time.sleep` puro;
- integrar captura, miope, classificador, budget e aguia;
- emitir eventos compactos;
- garantir `stop()` limpo;
- reduzir spam de logs;
- preservar compatibilidade com `main.py`.

Saida esperada:

- daemon nao bloqueia voz;
- falha cloud nao mata visao local;
- falha local nao mata Yuna;
- estado visual segue atualizado quando possivel.

### Etapa 9 - Integracao no THINK

Objetivo: melhorar como a Yuna usa contexto visual.

Status em 2026-06-10: integracao refinada em `think.py`. O contexto visual nao entra mais sempre como bloco detalhado `CONTEXTO VISUAL`. Agora existe uma politica em duas camadas: `PERCEPCAO VISUAL PASSIVA`, curta e instruida a nao ser mencionada sem necessidade, e `PERCEPCAO VISUAL ATUAL`, detalhada apenas quando o usuario pergunta algo visual, quando ha mudanca visual relevante, quando uma referencia ambigua pode depender da aguia ou quando a conversa tecnica/jogo combina com a atividade detectada. Contexto velho so e enviado se o usuario pedir algo visual, com aviso explicito de desatualizacao.

Tarefas:

- revisar cache atual em `think.py`;
- garantir que o prompt receba no maximo um bloco curto;
- incluir TTL: se visao estiver velha, dizer que contexto visual esta desatualizado;
- incluir `activity` e `recent_changes`;
- nao injetar listas longas;
- ajustar comportamento para a Yuna comentar naturalmente, mas sem forcar observacoes a toda resposta.

Exemplo de bloco no prompt:

```text
CONTEXTO VISUAL ATUAL:
- Atividade: coding
- App: VS Code
- Resumo: usuario esta editando vision_daemon.py; terminal mostra erro screen grab failed.
- Mudancas recentes: novo erro repetido no terminal.
- Confianca: 0.82
```

Saida esperada:

- Yuna usa visao quando ajuda;
- nao repete contexto visual em toda fala;
- nao alucina sobre imagem antiga.

### Etapa 10 - Modos Especificos

Objetivo: melhorar comportamento por atividade.

Status em 2026-06-10: modos especificos implementados em `activity_modes.py` e integrados na visao miope. A camada local agora resume `coding/terminal`, `video` e `game` com prioridades diferentes antes de atualizar o `VisualState`: codigo prioriza editor, terminal, erros e simbolos; video prioriza titulo, legenda, player e mudanca de cena; jogo prioriza HUD, objetivo, menu, mapa e inventario. O classificador tambem foi ampliado com mais sinais de VS Code, players/streaming e jogos.

#### Coding

- priorizar texto de editor, terminal e problemas;
- detectar traceback, erro de dependencia, erro de teste;
- resumir arquivo ativo;
- nao mandar todo codigo visivel para prompt.

#### Video

- priorizar legenda e mudanca de cena;
- gerar mosaico de frames para aguia;
- resumir cena atual e ultima mudanca;
- evitar narrar cada frame.

#### Game

- priorizar HUD, texto de missao, inventario, minimapa e menus;
- detectar combate, morte, loading, pausa e cutscene;
- usar aguia em mosaico quando mudanca visual for alta;
- manter resumo curto.

### Etapa 11 - Observabilidade

Objetivo: conseguir debugar a visao sem poluir conversa.

Status em 2026-06-10: observabilidade completada para os pontos criticos. A visao agora emite eventos para captura OK/falha, OCR iniciado/OK/falha, mudanca de atividade, aguia solicitada/pulada/atualizada, provider usado e rate limit. Os payloads de skip da aguia incluem motivo, atividade, `change_score` e se foi chamada forcada. `logs/vision.log` recebe logs de captura em debug, mudanca de atividade em info, provider usado em info, falhas/rate limit de provider e erros de captura/OCR sem derrubar o fluxo.

Eventos desejados:

- `VISION_CAPTURE_OK`
- `VISION_CAPTURE_ERROR`
- `VISION_OCR_STARTED`
- `VISION_OCR_OK`
- `VISION_OCR_ERROR`
- `VISION_MYOPIC_UPDATED`
- `VISION_ACTIVITY_CHANGED`
- `VISION_EAGLE_REQUESTED`
- `VISION_EAGLE_SKIPPED`
- `VISION_EAGLE_UPDATED`
- `VISION_EAGLE_PROVIDER_USED`
- `VISION_PROVIDER_RATE_LIMITED`

Tarefas:

- definir eventos no local correto do projeto;
- padronizar payloads;
- registrar latencia e motivo da decisao;
- manter logs em `logs/vision.log`;
- evitar imprimir erro repetido no terminal principal.

### Etapa 12 - Testes e Smoke Tests

Objetivo: garantir que a Yuna sobe e que a visao nao quebra o full-duplex.

Status em 2026-06-10: testes pequenos adicionados em `tests/test_vision_modes.py` e `tests/test_vision_observability.py`. Eles validam modos especificos de coding/video/game, eventos de provider usado, bloqueio cloud por budget, rate limit/fallback esgotado e eventos de OCR com engine fake. Smoke do `voice` continua validando inicializacao ate `Yuna online`; timeout curto e esperado porque o loop de voz fica ativo.

Testes minimos:

- import de todos os modulos novos;
- instanciar `VisualState`;
- classificar atividade com exemplos de titulo/OCR;
- budget nega chamadas repetidas;
- daemon inicia e para sem travar;
- `think.py` injeta contexto curto.

Comandos planejados:

```powershell
.\venv\Scripts\python.exe -m pytest
.\venv\Scripts\python.exe -m yuna.main voice
```

Se `pytest` nao existir ou nao houver suite consolidada, usar smoke tests pequenos com `python -c`.

## 8. Sequencia Recomendada de Implementacao

Ordem que devo seguir:

1. Auditar codigo atual.
2. Atualizar `config/vision.yaml`.
3. Criar captura local robusta.
4. Criar `VisualState`.
5. Criar classificador de atividade.
6. Criar servico miope local.
7. Criar budget da aguia.
8. Criar cliente cloud da aguia.
9. Refatorar `VisionDaemon`.
10. Ajustar `think.py`.
11. Adicionar observabilidade.
12. Rodar smoke tests.
13. Testar comportamento real em `voice`.

## 9. Criterios de Sucesso

A implementacao sera considerada bem sucedida quando:

- `voice` iniciar sem erro critico;
- a Yuna continuar respondendo sem aumento perceptivel de latencia;
- a visao local atualizar em background;
- o prompt receber contexto visual compacto;
- a cloud nao for chamada em loop;
- rate limit gerar cooldown, nao spam;
- em VS Code, Yuna perceber arquivo/erro/terminal;
- em video, Yuna perceber legenda/cena em resumo;
- em jogo, Yuna perceber HUD/menu/situacao geral;
- falha de captura, OCR ou cloud nao derrubar a sessao.

## 10. Checklist Para Cada Task

Antes de editar:

- ler o arquivo inteiro que sera modificado;
- procurar funcao/classe equivalente ja existente;
- verificar constantes e eventos existentes;
- manter escopo pequeno.

Durante a edicao:

- usar `threading`, nao `asyncio`;
- proteger estado mutavel com `Lock`;
- usar `pathlib.Path`;
- evitar OCR bruto no prompt;
- evitar chamadas cloud sem budget;
- evitar prints repetitivos em loop.

Depois da edicao:

- rodar import/smoke test do modulo;
- verificar logs;
- testar que `VisionDaemon.stop()` encerra;
- garantir que o modo voz ainda sobe;
- registrar no final o que foi feito e o que ficou pendente.

## 11. Pendencias Conhecidas

- Confirmar qual OCR local sera usado inicialmente.
- Confirmar se `mss` ja esta instalado no venv ou se precisara entrar em `requirements.txt`.
- Chave Gemini ja existe no `.env` como `GEMINI_API_KEY`; nao duplicar nem registrar o valor em logs/documentos.
- Validar limites atuais do Gemini antes da implementacao cloud.
- Verificar se `grounding_service.py` atual ainda deve ser mantido ou isolado para fase posterior.
- Resolver divergencia entre `.clinerules` antiga e arquitetura event-driven atual.

## 12. Nota Para Continuidade

Se eu retomar esta implementacao em outra sessao, devo comecar lendo este arquivo, depois auditar os arquivos listados na Etapa 0. O objetivo nao e criar uma visao perfeita de primeira; e montar uma base robusta, barata, continua e compacta, que possa evoluir sem destruir a latencia full-duplex da Yuna.
