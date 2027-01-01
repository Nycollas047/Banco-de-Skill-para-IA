# Leia primeiro (para o modelo que vai trabalhar com isto)

Você vai dar movimento a um personagem de jogo. **Não escreva ângulo, tempo nem árvore de decisão.** Você escolhe com palavras e o
programa faz as contas, monta a árvore e mostra um vídeo.

```
pedido.json (palavras) ─► programa ─► clipes + árvore + vídeo + RECIBO.md ─► você confere ─► só então o mod
```

## Se você roda programas

```
cd programa
pip install -r requirements.txt
python via_mov.py pedir ../exemplos/guarda.json --saida ../saida
```

1. Leia o `MENU.md`: são as únicas palavras que existem.
2. Copie um arquivo de `exemplos/`, troque as palavras e rode.
3. Leia o `RECIBO.md`. Ele diz o que cada palavra virou e que outras opções havia.
4. Erro? A mensagem traz a lista do que serve. Troque a palavra e rode de novo. Não edite o programa.
5. Mostre o vídeo à pessoa. **Só com o "sim" dela** rode de novo com `--mod`.

## Se você só conversa

Use o `PROMPT-PARA-COLAR.md`: devolva só o `pedido.json`, e a pessoa roda.

## Editar uma animação que já existe

```
python via_mov.py mudar andar_normal "braços mais altos" "mais lento" --saida ../saida
```

Uma frase por mudança. O original fica intacto. Se ficou pior, mude a frase e rode de novo.

## O que NÃO fazer

- Não abra nem edite o `.animation.json` de um mod pronto. Ele é o resultado, não a fonte: mude o pedido e gere outro.
- Não invente situação, campo ou clipe fora do `MENU.md`.
- Não diga que funciona no jogo. Diga que a prévia ficou pronta e que falta abrir no jogo.
- Antes de a pessoa instalar qualquer mod, lembre-a de copiar os mundos.

## O que isto não faz

- Não cria comportamento novo no jogo (quem decide atacar ou andar é o próprio jogo); só escolhe o que o corpo mostra.
- Dedos aparecem no manequim, não no boneco de blocos.
