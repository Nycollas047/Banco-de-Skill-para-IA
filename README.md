**Português** · [English](README.en.md)

# Banco de Skill para IA

Skills para assistentes de IA, parte de um projeto de pesquisa para estudar português e código.
Uma **skill** é uma pasta com um arquivo `SKILL.md`: instruções (e às vezes programas) que a IA segue em um tipo de tarefa.

## Baixar a versão mais nova

| Quero | Faça |
| --- | --- |
| Só a `visual-inference-analyzer` **5.16.0**, pronta para instalar | [**Baixar o `.zip`**](https://github.com/Nycollas047/Banco-de-Skill-para-IA/raw/main/downloads/visual-inference-analyzer-5.16.0.zip) |
| Todas as skills | **Code → Download ZIP**, ou `git clone https://github.com/Nycollas047/Banco-de-Skill-para-IA.git` |

Depois siga o guia [**Instalar e usar**](docs/instalacao.md).

## Catálogo

| Skill | Use quando quiser | Exemplo de pedido | O que foi conferido |
| --- | --- | --- | --- |
| [`visual-inference-analyzer`](docs/via.md) (VIA 5.16.0) | Analisar ou comparar imagens, vídeo, áudio, FPS e HDR | "Compare estas duas capturas e diga o que mudou" | Testes automatizados. Parte das funções é experimental ([limites](docs/via.md#limites)) |
| [`lexical-text-decomposer`](skills/lexical-text-decomposer/SKILL.md) | Estudar um texto palavra por palavra, ou um código token por token | "Decomponha: O banco fica perto do banco." | Execuções manuais registradas; contador de palavras e tokens com testes |
| [`eco-code-ai`](skills/eco-code-ai/README.md) | Fazer um software gastar menos recursos sem perder qualidade | "Onde este código desperdiça memória?" | 26 testes dos scripts, com detector de desperdício em Python; a medição de comandos exige Linux e bubblewrap |
| [`intelligent-file-architect`](skills/intelligent-file-architect/README.md) | Organizar e renomear arquivos, com registro e desfazer | "Mostre o plano para organizar esta pasta" | 56 testes, em Linux. Protege projetos de código e aceita um mapa de pastas feito pelo conteúdo. Mexe só nos arquivos soltos (subpastas com `--recursive`); `undo` desfaz a última execução |
| [`universal-development-resource-scout`](skills/universal-development-resource-scout/README.md) | Procurar e comparar bibliotecas e recursos, sem baixar nada | "Ache uma biblioteca leve de imagem em Rust" | 42 testes sem rede |
| [`skill-pointer`](skills/skill-pointer/SKILL.md) | Saber qual skill usar em cada fase e quando parar | "Quais skills uso neste projeto?" | Inventário com testes. Em 24 cenários, dois modelos escolheram certo com e sem ela ([medição](skills/skill-pointer/evaluations/how-to-measure.md)) |
| [`multi-screen-design`](skills/multi-screen-design/README.md) | Desenvolver para portáteis, TV, ultrawide, telas redondas e painéis diferentes | "Meu HUD feito em 1080p fica legível no Steam Deck?" | 11 testes das contas e dos dados. Sem teste em aparelho real |
| [`polyglot-ideation`](skills/polyglot-ideation/README.md) | Ter ideias para um projeto pensando em vários idiomas, e escolher quais aplicar | "Pense em outros idiomas: como testar este shader?" | 4 testes do registro de ideias. Ganho de qualidade não medido |
| [`realtime-3d-pipeline`](skills/realtime-3d-pipeline/SKILL.md) | Planejar e otimizar 3D em tempo real com orçamento de hardware: 34 técnicas em ordem | "Meu jogo engasga numa GPU de 4 GB. O que faço primeiro?" | Só o formato. Não aplicada nem medida em projeto real |
| [`universal-knowledge-researcher`](skills/universal-knowledge-researcher/README.md) | Investigar um problema com fontes, cruzar evidências e apontar o que falta saber | "Pesquise por que meu jogo em Vulkan engasga e mostre as fontes" | 11 testes do script; 8 cenários rodados pelo próprio autor (3 parciais) |

```
skill-pointer (escolhe)
 ├─▶ visual-inference-analyzer              imagem, vídeo, áudio
 ├─▶ lexical-text-decomposer                texto e código
 ├─▶ eco-code-ai                            desempenho e energia
 ├─▶ intelligent-file-architect             arquivos e pastas
 ├─▶ universal-development-resource-scout   bibliotecas e recursos
 ├─▶ multi-screen-design                    telas, escala e layout
 ├─▶ polyglot-ideation                      ideias em vários idiomas
 ├─▶ realtime-3d-pipeline                   3D em tempo real
 └─▶ universal-knowledge-researcher         pesquisa com fontes e evidências
```

## Aberto para contribuir: extrator de movimento

A [VIA Movimento](skills/visual-inference-analyzer/lab/movimento/README.md) transforma vídeo em animação para bonecos 3D. **Ela funciona em parte**, e deixo aberta para quem quiser melhorar:
meu orçamento e meu conhecimento técnico são limitados, e a compreensão multimodal dos modelos atuais ainda está longe do que esse trabalho pede.

O que funciona, o que falha (com números) e onde ajudar: [**como contribuir**](skills/visual-inference-analyzer/lab/movimento/CONTRIBUIR.md).

## O que há em cada pasta

```
skills/     as skills, uma pasta por skill
modelos/    ponto de partida para uma skill nova
scripts/    banco.py: cria, valida e empacota
downloads/  pacote pronto para instalar
docs/       guias em português e inglês
```

## Guias

- [Instalar e usar](docs/instalacao.md)
- [Guia da VIA](docs/via.md)
- [Criar uma skill](docs/criar-skill.md)

As instruções dentro de cada skill (o que a IA lê) não foram traduzidas: estão em português, em inglês ou nos dois.

## Licença

[MIT](LICENSE): qualquer pessoa pode usar, copiar, modificar e redistribuir, mantendo o aviso de copyright e da licença.
