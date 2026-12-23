# Arquitetura e estado de implementação

EcoCode AI é principalmente uma Skill: análise semântica e formulação de otimizações são tarefas conduzidas pelo agente sobre o repositório e suas ferramentas disponíveis. Os scripts fornecidos cobrem apenas tarefas onde uma pequena ferramenta determinística evita estimativas inventadas.

| Módulo | Estado | O que existe |
| --- | --- | --- |
| Semantic Engine | Parcial, conduzido pelo agente | Procedimento para mapear contratos, chamadores, efeitos e critérios de qualidade; não há parser universal. |
| Static Analyzer | Parcial, conduzido pelo agente | Heurísticas na Skill e nas referências; não há análise estática automática multilinguagem. |
| Hardware Profiler | Implementado para Linux básico | `scripts/detect_environment.py` identifica CPU/arquitetura, RAM, ferramentas de GPU e RAPL disponíveis. GPU e VRAM detalhadas dependem das ferramentas do fornecedor. |
| Energy Profiler | Implementado experimentalmente para Linux | `scripts/measure.py` lê contadores Linux powercap/RAPL antes e depois do processo. O valor é do domínio de hardware, não atribuído ao processo. |
| Memory Intelligence | Parcial | O runner amostra RSS da árvore de processos visível em `/proc`; a Skill guia análise de alocação, retenção, pressão e caches. Não há detector universal de vazamentos. |
| Optimization Engine | Conduzido pelo agente | Fluxo e padrões documentados; não há reescrita automática nem otimizações aplicadas sem revisão contextual. |
| Validation Engine | Parcial | O runner coleta medições repetidas. Testes funcionais, critérios de aceitação e validação visual usam ferramentas do projeto; não há comparador universal automático. |
| Isolamento de experimentos | Experimental | O runner exige um preflight bubblewrap, namespaces, tmpfs limitado e limites de CPU, memória virtual, tempo e processos. Se o host/container bloqueia namespaces, ele para antes de iniciar a carga. Isso não substitui revisão de código nem isolamento por VM/container dedicado para código hostil. |
| Windows/macOS e telemetria GPU | Planejado | A detecção e captura de energia do pacote são Linux-only. NVML/ROCm e telemetria de VRAM não são implementados pelo runner. |

## Fronteiras

O detector informa capacidades conhecidas, não cria um perfil de desempenho. O medidor não instrumenta funções, amostra CPU/RSS da árvore visível, pode perder processos curtos e não garante que o comando representa a carga real. A potência média é derivada do delta de joules do domínio de pacote dividido pelo tempo; não é uma leitura instantânea nem atribuição ao processo. O domínio RAPL pode incluir atividade de outros processos. Energia por operação/frame só é calculada quando o usuário fornece a contagem por execução.

Nenhum diretório vazio simula um módulo implementado. Extensões devem adicionar adaptadores e testes reais antes de mudar estes rótulos.
