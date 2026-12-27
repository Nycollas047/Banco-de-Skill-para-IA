# Guia de cores (`--palette`)

Experimental. Propõe cores vizinhas para sombra, tons médios e áreas claras, mais um acento, em valores que um
shader usa sem mudar o brilho. Não reconhece objetos, não edita o shader e não prevê a emoção de quem joga.

## Como as partes se encaixam

```
sua imagem ─┐
referência ─┼→ harmony (matiz por área) → color_guide (cores e o que falta) → tabela, prévia e prancha
mood, cor ──┘
```

| Arquivo | Faz |
|---|---|
| `analyzers/harmony.py` | matiz e força da cor em OKLCH; famílias de 60°; acento |
| `color_guide.py` | cores por área, diferenças, prévia e texto |
| `pipeline/palette.py` | comando; `visualization/color_sheet.py` desenha a prancha |

## Regras

1. **De onde vem a cor**, nesta ordem: referência, `--base-color`, cor que a cena já tem, mood.
2. **Ambiente em cores vizinhas.** Sem referência, a sombra anda até 30° para o azul e a luz até 30° para o amarelo
   (costume de pintura). Alguns moods fixam a cor da sombra ou da luz.
3. **Contraste só no foco.** O acento é uma cor afastada. Não aparece se o contraste já está entre sombra e luz.
4. **Brilho fica como está.** Os valores têm luminância 1: `nova = valor * dot(cor_antiga, vec3(0.2126, 0.7152, 0.0722))`,
   em cor linear.
5. **O acento e as fontes de luz são protegidos na prévia**, porque a tinta do ambiente não chega neles.

## O que tem estudo e o que é costume

| Afirmação usada | Base |
|---|---|
| Harmonia sobe com matizes parecidos; pares complementares não ganharam bônus; cor contrastante ajudou só a figura | estudo: Schloss e Palmer, 48 pessoas, pares de quadrados ([artigo](https://pmc.ncbi.nlm.nih.gov/articles/PMC3037488)) |
| Saturação e brilho pesam na emoção; mais saturação, mais agitação; mais brilho, mais prazer | estudo: Valdez e Mehrabian, 1994 ([resumo](https://pubmed.ncbi.nlm.nih.gov/7996122/)) |
| Agitação cresce de azul e verde para vermelho; matiz, saturação e brilho interagem | estudo: Wilms e Oberfeld, 62 pessoas ([resumo](https://pubmed.ncbi.nlm.nih.gov/28612080/)) |
| Cinza com tristeza, laranja e amarelo com alegria, vermelho com raiva e com amor | estudo: Jonauskaite e outros, 4.598 pessoas, 30 países ([artigo](https://biopen.bi.no/bi-xmlui/bitstream/11250/2761614/1/Jonauskaite_etal_2020_PsychScience.pdf)). Usou **nomes** de cores |
| Azul como solidão, violeta como sonho, âmbar como abrigo, luz quente com sombra fria | costume de pintura e cinema |
| Acento em até 10% da tela | costume de composição |

Os estudos discordam em pontos: em 1994, verde ficou entre os matizes mais agitados; em 2018, o vermelho. Por isso o
guia não transforma matiz em emoção por conta própria.

## Calibração

Um teste: shader de Minecraft feito por outro modelo de IA (versões A e B), seis cenas, comparado com capturas do
Elden Ring. Imagens de terceiros, fora do repositório. "Distância" é quantos graus, em média, a cor teria de girar para
igualar a distribuição da referência.

| Cena | A | B | B com as cores da referência (prévia) | B só com mood (prévia) |
|---|---|---|---|---|
| dia | 21 | 16 | 4 | 54 |
| entardecer | 83 | 72 | 14 | 33 |
| noite | 15 | 14 | 7 | 11 |
| chuva | 104 | 81 | 27 | 62 |
| caverna | 71 | 61 | 16 | 57 |
| vilarejo | 65 | 62 | 18 | 63 |

- **É prévia sobre a captura, não resultado no jogo.** Chegar perto da referência usando as cores dela é esperado: o
  teste mostra que a conta funciona, não que o gosto está certo.
- **Só com mood não garante semelhança.** No dia piorou, porque "melancólico" não é o clima daquela referência.
- A parte quase preta mudou no máximo 0,3 ponto percentual. No shader B, mexer em cor e brilho juntos a levou de 1,7% para 16,9%
  na caverna, na medição que veio com o teste.
- Dois erros achados olhando a prévia e corrigidos: a árvore dourada ficava azul à noite e a fogueira ficava verde.
- Os valores de mood foram ajustados nessas mesmas imagens, por um modelo de IA. Falta testar em outros jogos e com pessoas.

## Limites

- Cor do pixel mistura objeto, luz e correção. Uma tinta forte sobre bloco laranja não vira a cor da tabela.
- Referência cheia de personagens dá a cor deles. Prefira uma em que o lugar ocupe a tela.
- OKLab é um espaço de cor publicado por Björn Ottosson; só a fórmula e as constantes são usadas.
