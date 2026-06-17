Preparação (Sempre antes de qualquer Task)
"Por favor, revise o arquivo .clinerules antes de começar. A nossa arquitetura é estritamente desacoplada. Toda nova implementação deve respeitar a estrutura de threads e evitar asyncio. Se precisar de uma nova funcionalidade, verifique primeiro a existência de um service ou helper similar."

**Etapa 1**: Sensor de Legenda (PaddleOCR)
Prompt: "Inicie a implementação do módulo yuna/services/vision/ocr_service.py. O objetivo é ler texto de uma área fixa da tela usando paddleocr. O módulo deve ser uma classe OCRService que roda em uma thread dedicada e atualiza um buffer de memória interno. Não integre com nada ainda, apenas crie o serviço que retorna o texto lido da área configurável no config.yaml. Respeite o strict typing e o uso de pathlib."


**Etapa 2**: Daemon Local (Ollama + Qwen2-VL)
Prompt: "Crie o arquivo yuna/services/vision/vision_daemon.py. Este é um serviço independente que utiliza o cliente do Ollama para processar screenshots via qwen2-vl-2b. Ele deve rodar em uma thread daemon separada. O serviço deve capturar a tela, enviar para o Ollama e salvar o resultado textual em data/vision_context.txt (use o arquivo de configuração para o path). Certifique-se de que o loop tenha um time.sleep configurável para não consumir 100% da CPU."

**Etapa 3**: Integração Passiva (Injeção no Prompt)
Prompt: "Agora vamos integrar o contexto visual no nosso fluxo de pensamento. Modifique o arquivo yuna/brain/llm.py (ou onde o prompt da Yuna é montado). Crie uma função _get_vision_context() que lê o arquivo vision_context.txt de forma resiliente (usando try/except para o caso do arquivo não existir). Injete o conteúdo retornado desta função dentro do system_prompt da Yuna. Garanta que o fluxo de pensamento da Yuna não seja interrompido se a leitura do arquivo falhar."

**Etapa 3.5**: Camada de Grounding (DINO + SAM - Opcional)
Prompt: "Vamos adicionar uma camada de precisão. Crie yuna/services/vision/grounding_service.py. Este módulo deve encapsular a lógica de detecção de objetos/texto via Grounding DINO + SAM. Importante: este módulo deve ser carregado sob demanda (lazy loading) para não carregar a GPU desnecessariamente. Crie um método detect_elements(image_path) que retorna uma lista estruturada de objetos detectados."

**Etapa 4**: Lógica de Trigger (Modo Águia)
Prompt: "Implemente a lógica de Trigger para o 'Modo Águia'. No vision_daemon.py, crie uma estrutura que analisa o texto de resposta local. Se for detectada uma necessidade de maior precisão (ex: pergunta técnica, erro de compilação, ou pedido do usuário), a classe deve disparar uma chamada de API (OpenAI/Claude) para uma análise detalhada. O resultado desta chamada deve sobrescrever o vision_context.txt com um contexto mais rico. Mantenha o desacoplamento: o sistema de decisão de trigger deve ser interno ao daemon."

**Etapa 5**: Ajuste de Imersão (Refinamento)
Prompt: "Refine o system_prompt da Yuna em yuna/brain/prompts.py. Atualize as diretrizes da personagem para que ela utilize o 'Contexto Visual' de forma natural durante o roleplay. Adicione exemplos no prompt sobre como ela deve comentar sobre o que vê na tela (filmes, código, jogos). Certifique-se de que ela não pareça um robô, mas uma companheira. Ajuste o tom de voz para ser mais informal e engajado com as observações visuais."


Na Etapa 1 (Legenda): Não espere inteligência. Espere precisão de transcrição. Se ela ler errado, ajuste o OCR. O sucesso aqui é a Yuna saber o que está escrito na área da legenda sem falhas constantes.

Na Etapa 2 (Daemon Local): Não espere lógica profunda. Espere descrição de cena. Se ela disser "estou vendo pixels", ajuste o prompt do modelo. O sucesso aqui é ela identificar corretamente os aplicativos ou tipos de jogo.

Na Etapa 3 (Integração): O sucesso aqui é a ausência de atraso no áudio. A Yuna deve continuar conversando com a mesma latência de antes; o contexto visual é apenas "tempero" no prompt.

Na Etapa 3.5 (Grounding): O sucesso aqui é a acurácia de coordenadas. Se ela errar o local do botão, o sistema de segmentação precisa de calibração. Aqui a visão deixa de ser passiva e se torna ativa.

Na Etapa 4 (Trigger): O sucesso aqui é a eficiência de custos. Se você notar que está gastando muita API para perguntas bobas, você precisa ajustar o "nível de corte" (o que o daemon deve resolver sozinho e o que deve disparar a API).

Na Etapa 5 (Imersão): O sucesso aqui é o "Factor Wow". Quando você esquecer que ela é uma IA porque ela comentou algo que você acabou de ver na tela sem que você precisasse perguntar nada.

**Fase 1**: Migração do I/O para Eventos (Bus)
"Cline, iniciaremos a refatoração da arquitetura de visão da Yuna para um modelo baseado em eventos.

Objetivo: Remover a dependência de arquivos em disco (vision_context.txt e grounding_results.txt) para a comunicação entre serviços.

Instruções Técnicas:

No yuna/observability/bus.py, defina novos tipos de eventos: VISION_DATA_UPDATED e GROUNDING_RESULT_READY.

Altere o VisionDaemon: ele deve parar de escrever em vision_context.txt. Em vez disso, ele deve publicar um evento no bus.py contendo o novo contexto visual.

Altere o GroundingService: ao finalizar uma detecção, ele deve publicar um evento no bus.py com o payload de resultados, em vez de sobrescrever grounding_results.txt.

Atualize o nó think.py: ele deve se inscrever no bus. Quando um evento for recebido, ele deve atualizar um cache interno (em memória) que o nó THINK consulta.

Esperado: O sistema não deve mais realizar I/O de disco para comunicação entre visão e pensamento. A latência deve cair. O VisionDaemon e o GroundingService devem se tornar 'produtores' puros.

Revisão: Ao final, liste quais arquivos foram alterados e confirme que não há mais comandos write() ou open(..., 'w') direcionados a arquivos .txt de contexto ou resultados."

**Fase 2**: Orquestração Cognitiva (Lógica do Trigger)
"Cline, agora vamos centralizar a inteligência de decisão (Trigger).

Objetivo: Mover a lógica de 'quando usar o Grounding' do VisionDaemon para o nó THINK.

Instruções Técnicas:

Remova toda a lógica de tomada de decisão (threshold/trigger) de dentro do yuna/services/vision/vision_daemon.py. O Daemon deve apenas processar visão, não decidir nada.

No arquivo yuna/brain/nodes/think.py, implemente a inteligência de trigger. O nó THINK deve analisar o input do usuário. Se for detectada a necessidade de localização precisa, o nó THINK deve disparar um evento REQUEST_GROUNDING no bus.

O GroundingService deve ouvir exclusivamente o evento REQUEST_GROUNDING para iniciar seu processamento.

Esperado: O VisionDaemon torna-se um sensor passivo. O nó THINK assume o papel de 'orquestrador', decidindo com base no input se a GPU deve ser acionada.

Revisão: Verifique se o VisionDaemon não contém mais referências a lógica de decisão ou análise de intenção do usuário."

**Fase 3**: Homeostase e Ciclo de Vida da GPU
"Cline, fase final de integração com a homeostase e gestão de recursos.

Objetivo: Fazer a visão 'sentir' o estado da Yuna e otimizar VRAM.

Instruções Técnicas:

No yuna/services/vision/vision_daemon.py, adicione uma lógica que ajusta o intervalo de captura (time.sleep) consultando o PsycheEngine. Energia baixa = captura menos frequente.

No yuna/services/vision/grounding_service.py, implemente um ResourceMonitor (thread dedicada). Se o last_used_timestamp for maior que 300 segundos (5 minutos), execute unload_models() e torch.cuda.empty_cache().

Certifique-se de que, se uma nova requisição chegar, os modelos sejam recarregados via lazy loading (já existente).

Esperado: A Yuna deve consumir menos recursos quando estiver ociosa e adaptar sua taxa de processamento visual ao seu 'humor'/energia.

Revisão: Teste se, ao ficar 5 minutos sem consultas de localização, o console imprime o log de descarregamento dos modelos da GPU."

Dica importante para o Cline:
Ao passar cada prompt, adicione esta frase ao final:
"Se durante a refatoração você perceber que alguma dependência de threading ou estrutura de caminhos (pathlib) será quebrada, pare e me pergunte antes de prosseguir."