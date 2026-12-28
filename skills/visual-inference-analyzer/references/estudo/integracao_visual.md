# Quando a cena parece errada e ninguém sabe dizer o quê

Resumo do estudo feito por Nyck e Claude em 28/12/2026, a partir de Digimon World: Reloaded (modelos 3D sobre mapas repintados). Versão longa: artigo
"Integração visual, sombra e desconforto em jogos".

## Ordem de investigação

1. **Pergunte o que a pessoa sente:** confusão, estranheza, cansaço visual ou enjoo. São fenômenos diferentes.
2. **Declare o estilo.** Beleza e legibilidade são qualidades separadas: estilo próprio não é defeito.
3. Siga a tabela de cima para baixo e pare na primeira causa que explica o que ela descreveu.

| Pergunta | Ferramenta | Certeza máxima |
|---|---|---|
| O personagem toca o chão? | `scene_tools.py contact`; sombra fraca em vídeo: `ground` | provável |
| Ele recebe a luz do lugar? | objeto branco no personagem contra o chão, em dois horários ([decisões](./project_decisions.md)) | provável |
| Tudo usa a mesma câmera? | `perspective.py` ([guia](./perspective_guide.md)) | medido, se `camera.state` for `found` |
| Ele se destaca do fundo? | `--regions` | medido |
| O acabamento dos dois combina? | `scene_tools.py match`, `detail` | provável |
| Há listras ou excesso de detalhe médio? | `--analyzers all,frequency` | hipótese |
| A câmera balança ou os quadros são irregulares? | `--video`, `--fps-csv` | hipótese sobre enjoo |

4. Procure uma explicação alternativa: mais de uma luz, céu nublado, escolha artística, compressão.
5. Proponha **um** ajuste para testar primeiro.

## O que a pesquisa sustenta

| Ideia | Apoio | Fonte |
|---|---|---|
| Sombra e luz refletida no chão dizem se algo toca o piso | mais firme: experimento com 22 pessoas | [Madison e colegas](https://link.springer.com/content/pdf/10.3758%2FBF03194461.pdf) |
| A sombra não precisa ser realista | firme no mesmo estudo; em realidade estendida, só 6 pessoas | [Sombras em realidade estendida](https://ar5iv.arxiv.org/html/2201.01889) |
| Misturar níveis de realismo causa estranheza | 4 de 4 estudos da revisão, sobretudo com figuras humanas | [Kätsyri e colegas](https://pmc.ncbi.nlm.nih.gov/articles/PMC4392592/) |
| "Quase humano" sempre incomoda | fraco: 1 de 8 | a mesma revisão |
| Borrar muito a imagem incomoda | padrões abstratos, 61 estudantes; não eram jogos | [Juricevic e colegas](https://pmc.ncbi.nlm.nih.gov/articles/PMC2941908) |
| Existe campo de visão seguro contra enjoo | sem apoio: um experimento achou o contrário do esperado | [de Vries e colegas](https://www.ieda.ust.hk/dfaculty/so/pdf/Pages89-95-VIMS2007.pdf) |

As páginas foram lidas por extração automática. Confira o original antes de citar um número.

## O que foi visto em Digimon World: Reloaded

- De dia e ao entardecer, a sombra do personagem segue a direção da sombra pintada.
- À noite, ela escurece o chão cerca de 8%; a da palmeira pintada, 36% a 45%.
- Entre o entardecer e a noite, a proporção de vermelho para azul da areia muda 3,5 vezes; a do tênis branco, 1,2 vez.
- **Hipótese mais forte:** o personagem quase não recebe a cor da luz do lugar. Falta testar mudando uma coisa por vez, com jogadores.

Material: vídeo comprimido, um jogo. Testado, não validado.

## Nunca diga

- que mediu o vale da estranheza;
- que uma imagem parada causa enjoo;
- que um defeito veio do uso de IA;
- que contraste alto significa boa integração.

Se o mal-estar da pessoa for físico, a recomendação é parar de jogar; se persistir, procurar um profissional de saúde.
