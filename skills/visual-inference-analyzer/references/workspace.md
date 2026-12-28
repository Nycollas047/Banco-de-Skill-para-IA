# Pasta organizada e checklist

Para trabalho com mais de uma captura ou mais de uma mudança. O estado fica em arquivos, então trocar de chat ou de modelo não perde o fio.

## Como as partes se encaixam

```
analise-via/
  LEIA-PRIMEIRO.md     onde paramos, próximo passo, tabela de cenas (gerado)
  estado.json          memória da ferramenta; não editar
  00-antes/            como o projeto estava
    capturas/          sol.png, noite.png...
    telemetria/        CSV e JSON
    ETAPA.md           checklist e anotações (gerado)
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

## Trabalho antigo espalhado

```bash
python3 scripts/workspace.py import analise-via antes=via-baseline "cor e luz"=via-etapa1 "hud"=via-etapa2
python3 scripts/workspace.py compare analise-via --stage 1
```

Copia as capturas (`captures_clean`, `capturas` ou `captures`, a primeira que existir) e a telemetria. Os originais ficam onde estão.

## Limite

A ferramenta não sabe se um texto é verdadeiro: um agente pode escrever que olhou sem olhar, ou inventar uma aprovação. Ela só deixa isso registrado para a pessoa conferir.
