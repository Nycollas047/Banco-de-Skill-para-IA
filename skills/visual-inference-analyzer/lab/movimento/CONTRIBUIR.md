**Português** · [English](CONTRIBUTING.en.md)

# O extrator de movimento funciona em parte. Está aberto para você melhorar.

Ele transforma vídeo comum, de uma câmera só, em animação para bonecos 3D. Ainda não é confiável para uso sem conferência.

## Por que estou abrindo

Cheguei até onde consegui sozinho. O que falta pede coisas que não tenho:

- **Orçamento**: para mais testes, equipamento e uso de modelos.
- **Conhecimento técnico**: este tipo de trabalho pede formação em captura de movimento que eu não tenho.
- **Modelos atuais**: a compreensão multimodal das IAs ainda está longe do que esta tarefa exige sem um bom conhecimento técnico de quem conduz.
- **Gente para gravar**: falta alguém para filmar os testes comigo.

Se você tem alguma dessas coisas, a sua ajuda vale muito. O código é [MIT](../../../../LICENSE).

## O que funciona e o que falha

Os erros são em graus e vêm de **personagens 3D filmados por câmera simulada**, onde a resposta certa é conhecida. Em gente de verdade não há número ainda.

| Parte | Situação | Erro medido |
| --- | --- | --- |
| Pernas andando, de lado | funciona | 4 a 10°; casaco comprido no escuro, 13° |
| Pernas andando, de frente | não é medido: completado com o andar comum | avisa no clipe |
| Pernas agachando, chutando ou soltas | em parte | 8 a 16° |
| Braços à vista | em parte | 6° andando, 13° em personagens de fora, 21° em gestos |
| Braço ou perna tapados | falha | até 31° na perna; andando, o braço é completado com o do outro lado |
| Cabeça até 60° da câmera | funciona | 6° |
| Cabeça de perfil | em parte | 12° |
| Rosto escondido | falha, com aviso | 26° |
| Tronco torcendo | falha | 10 a 20° |
| Pulo | a queda bate com a gravidade | 10,1 e 10,3 m/s² em dois pulos reais (o certo é 9,8) |
| Godot 4.6 | abre, anda, corre, pula e cai em ragdoll | vértice fora do lugar até 2,9 mm |
| Virar andando no Godot | o pé patina | 13 a 19 cm/s |
| Unity e Unreal | nunca testado | – |
| Mod de Minecraft | **não use**: uma versão deu errado, causa desconhecida | – |

## Onde a ajuda rende mais

1. **Gravações com resposta conhecida**: a mesma pessoa filmada de frente e de lado ao mesmo tempo, ou vídeo junto de captura de movimento, com licença livre. É o que mais falta.
2. **Giro do tronco**: a imagem confunde ombro estreito com peito girado. O que já foi tentado e falhou está em [HISTORICO.md](HISTORICO.md), na parte "Pernas e tronco".
3. **Membro tapado**: juntar duas câmeras, ou um modelo que complete o que não se vê.
4. **Abrir os braços de frente para a câmera**: hoje pode sair pior que o modelo de pontos sozinho.
5. **Testar no Unity e no Unreal.**

## Como rodar

```bash
cd skills/visual-inference-analyzer/lab/movimento
python -m pip install numpy Pillow pytest ai-edge-litert onnxruntime opencv-python onnx h5py    # e mais FFmpeg e npm instalados
python obter_modelos.py          # baixa os modelos para a pasta modelos/
python -m pytest -q testes
```

Os testes do Godot só rodam com `GODOT=/caminho/do/godot`. Uso: [COMO-USAR.md](COMO-USAR.md). Plano: [ROADMAP.md](ROADMAP.md).

## Ao mandar uma mudança

- Meça antes e depois com `prova_de_captura.py` ou `prova_de_cabeca.py`, e confira num movimento que você **não** usou no ajuste.
- Conte também o que piorou.
- Não envie vídeo de outra pessoa, nem modelo ou arquivo de jogo sem licença para isso. Licenças em uso: [LICENCAS.md](LICENCAS.md).
- Dúvida ou ideia: abra uma [issue](https://github.com/Nycollas047/Banco-de-Skill-para-IA/issues).
