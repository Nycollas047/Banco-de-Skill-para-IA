# VIA 4 — arquitetura

```
cli.py                  lê os argumentos, monta o plano, despacha
  |
  +-- capabilities/registry.py   o que existe, o que cada item exige, o que foi selecionado
  |
  +-- pipeline/images.py         uma imagem por vez
  |      +-- steps.py            um executor por capacidade (importa o analisador só quando roda)
  |      +-- pairs.py            B visto a partir de A (alinhamento, verdict)
  |      +-- artifacts.py        mapas PNG (só carregado se pedidos)
  |              +-- visualization/  colormaps e mapas com legenda
  |
  +-- analyzers/*                algoritmos
  |
  +-- pipeline/output.py         JSON, relatório de evidências, resumo ou texto
```

## Ordem de execução por imagem
| Estágio | Capacidades |
|---|---|
| `always` | `input_quality` |
| `features` (usam gradientes compartilhados) | `spatial`, `sharpness`, `photometric`, `neutral_sample`, `roi` |
| liberação de memória | gradientes, Laplaciano, máscara de detalhe |
| `post` | `color`, `hdr`, `registration`, `fidelity`, `edge`, `frequency`, `regions` (os quatro opcionais usam o par alinhado e o verdict) |

`multiscene` roda depois de todas as imagens (`batch`). `fps`, `radiograph` e `temporal` têm entrada própria.

## Como adicionar uma capacidade
1. Escrever o algoritmo em `analyzers/`.
2. Registrar em `CAPABILITIES`: entradas, saídas, requisitos, custo, limitações e `runner`.
3. Capacidade por imagem: criar `run_<nome>(ctx)` em `pipeline/steps.py`. A posição no registry é a ordem.
4. Capacidade com novo tipo de entrada: acrescentar o tipo em `INPUT_KINDS`, `plan()`, no schema e no `cli.py`.
5. Testar e rodar a comparação diferencial.

## O que o registry ainda não faz
- Não escolhe ferramentas a partir de uma pergunta em linguagem natural: quem escolhe é o modelo ou o usuário.
- Não estima tempo nem memória; `cost_tier` é relativo.
- `optional_heavy` e requisitos `binary:` existem no contrato, mas nenhuma capacidade atual os usa.
