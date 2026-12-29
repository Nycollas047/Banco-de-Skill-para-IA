# Pasta organizada e checklist

Para trabalho com mais de um problema, captura ou mudança. O estado fica em arquivos, então trocar de chat ou de modelo não perde o fio.

## Como as partes se encaixam

```
analise-via/
  LEIA-PRIMEIRO.md     onde paramos, próximo passo, tabela de cenas (gerado)
  estado.json          memória da ferramenta; não editar
  00-antes/            como o projeto estava
    capturas/          sol.png, noite.png...
    telemetria/        CSV e JSON
    ETAPA.md           checklist e anotações (gerado)
  provas/              cópia do arquivo que fechou cada item
  01-cor-e-luz/        uma etapa por mudança, com as MESMAS cenas
    comparacao/        contra a etapa anterior
```

## Uso

```bash
python3 scripts/workspace.py start analise-via --name "Meu jogo" --style low_poly --goal "o que a pessoa quer"
python3 scripts/workspace.py next analise-via
```

`next` mostra **um** passo e o comando dele. Faça, rode `next` de novo. Os outros comandos aparecem quando chega a hora.

## Os passos

| Etapa 00 | Quem confere |
|---|---|
| cenas capturadas | arquivos |
| cada captura aberta e descrita | texto por cena |
| problemas por importância | texto |
| cada problema registrado como item | lista de itens |

| Etapas 01 em diante | Quem confere |
|---|---|
| plano: problema, mudança, risco, verificação | texto |
| aprovação da pessoa | texto com as palavras dela; não se pula |
| todas as cenas da etapa 00 capturadas de novo | arquivos |
| mesmo tamanho | arquivos |
| comparação feita depois das capturas | arquivos |
| cada captura aberta, olhando onde mudou | texto por cena |
| o que piorou? | texto |
| desempenho medido como antes | arquivos |
| resumo | texto |

- Passo conferido por arquivo não se marca à mão.
- Trocar uma captura reabre o passo de olhar. Mudar o plano cancela a aprovação.
- Para pular: `skip PASTA passo --note "motivo"` ou `skip PASTA cena:neve --note "motivo"`. O motivo aparece na página.
- Nenhum comando apaga ou substitui arquivo.

## Um item por problema

Para não resolver um de cinco e dizer que terminou. Registre **todos** antes de corrigir qualquer um.

```bash
python3 scripts/workspace.py item analise-via add "P0: o chão some perto da água" "P1: o contorno do personagem pisca"
python3 scripts/workspace.py item analise-via fixed i01 --note "o que foi mudado"
python3 scripts/workspace.py item analise-via verify i01 --proof teste.txt --note "o que a prova mostra"
python3 scripts/workspace.py items analise-via      # tudo o que há e o que falta
python3 scripts/workspace.py finish analise-via     # relatório final; recusa enquanto faltar algo
```

```
aberto ──fixed──► corrigido ──verify (arquivo feito depois)──► conferido
   │                  │
   └──── defer / dismiss (com as palavras da pessoa) ──► adiado / descartado        reopen ──► aberto
```

| Regra | Como é conferida |
|---|---|
| Um item por problema, com `P0`, `P1` ou `P2` | texto; repetido é recusado |
| Em projeto com capturas, só corrigir depois da aprovação | etapa e aprovação registradas |
| Fechar exige prova feita depois da correção | data do arquivo; captura da etapa 00 é recusada |
| Deixar para depois ou "não é defeito" é decisão da pessoa | `--reason` e `--person` |
| Com item aberto, `next` não diz que acabou e `finish` recusa | estado dos itens |

`--check "como conferir"` anota o teste esperado de um item.

Tarefa só de código, sem capturas:

```bash
python3 scripts/workspace.py start correcoes --name "Relato de campo" --goal "o que a pessoa quer" --only-items
```

## Recurso protegido (otimização)

Antes de otimizar, nomeie o que não pode sumir e a cena da etapa 00 onde aparece:

```bash
python3 scripts/workspace.py protect analise-via "reflexo na água" --scene lago
# depois da mudança, com a cena capturada de novo:
python3 scripts/workspace.py kept analise-via "reflexo na água" --note "continua igual: conferi na captura nova"
# se foi retirado ou reduzido, só com as palavras da pessoa:
python3 scripts/workspace.py kept analise-via "reflexo na água" --removed --note "reflexo desligado no preset baixo" --person "pode tirar no preset baixo"
```

Cada etapa seguinte ganha o passo `protegidos`, que não se pula. Captura nova pede olhar de novo. A ferramenta não
reconhece o reflexo: ela obriga a olhar e registra quem decidiu.

**Aceitar uma otimização:** o log de frametime melhorou **e** a comparação das capturas não mostrou perda de detalhe
nem alerta novo que o olho confirme. Uma diferença grande na imagem não diz sozinha se algo foi removido: abra e olhe.
Uma mudança por etapa, para a diferença medida ter um dono só.

## Vários agentes

Os comandos do workspace entram numa fila (arquivo `.trava`), então dois agentes não gravam um por cima do outro. A
trava vale para uma pasta no mesmo computador; em pasta de rede ela pode não funcionar. O caminho no Windows não foi
testado. Ainda assim, prefira um agente que registra e os outros só medindo, cada um com o seu `--out-dir`, e um agente
diferente do que corrigiu conferindo a prova.

## Trabalho antigo espalhado

```bash
python3 scripts/workspace.py import analise-via antes=via-baseline "cor e luz"=via-etapa1 "hud"=via-etapa2
python3 scripts/workspace.py compare analise-via --stage 1
```

Copia as capturas (`captures_clean`, `capturas` ou `captures`, a primeira que existir) e a telemetria. Os originais ficam onde estão.

## Limite

A ferramenta não sabe se um texto é verdadeiro nem se a prova mostra aquele problema: um agente pode escrever que olhou sem olhar, inventar uma aprovação ou usar um arquivo qualquer. Ela também não obriga ninguém a usá-la. Só deixa tudo registrado para a pessoa conferir.
