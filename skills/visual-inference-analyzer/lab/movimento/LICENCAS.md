# Dependências do laboratório

| Item | Uso | Licença | No repositório? |
| --- | --- | --- | --- |
| Modelos `face_landmark.tflite` e `face_detection_short_range.tflite` (pacote npm `@mediapipe/face_mesh` 0.4.1633559619) | rosto | Apache-2.0 (declarada no pacote) | não, baixados por `obter_modelos.py` |
| Modelo `hand_landmark_full.tflite` (pacote npm `@mediapipe/hands` 0.4.1675469240) | pontos da mão | Apache-2.0 (declarada no pacote) | não, baixado por `obter_modelos.py` |
| Modelo `pose_landmark_full.tflite` (pacote npm `@mediapipe/pose` 0.5.1675469404) | pontos do corpo | Apache-2.0 (declarada no pacote) | não, idem |
| Modelo `pose_landmark_heavy.tflite` (mesmo pacote `@mediapipe/pose`) | pontos do corpo, versão pesada | Apache-2.0 (declarada no pacote) | não, idem |
| Detector `pose_detection.tflite` (mesmo pacote `@mediapipe/pose`) | achar pessoas | Apache-2.0 (declarada no pacote) | não, idem |
| Detector `yolox_tiny.onnx` (publicação 0.1.1rc0 de Megvii-BaseDetection/YOLOX) | achar pessoas | Apache-2.0 | não, baixado por `obter_modelos.py` |
| Malha `base.obj`, `rig.game_engine.json`, `weights.game_engine.json` (MPFB, commit 113dd36) | corpo do manequim `--desenho malha`, rosto e mãos (`.glb` exportado leva a malha das mãos, CC0) | CC0 (`LICENSE.ASSETS.md`); o código do MPFB é GPL e não é usado | não, baixado por `obter_modelos.py` |
| `onnxruntime` 1.30.0 | roda o YOLOX em CPU | MIT | não (opcional) |
| `ai-edge-litert` 2.5.1 | roda os modelos em CPU | Apache-2.0 | não (opcional) |
| `opencv-python` | alinhar o rosto de blocos (`rosto_blocos.py`) | Apache-2.0 (a partir da 4.5) | não (opcional) |
| NumPy, Pillow | contas e desenho | BSD-3, MIT-CMU | não |
| FFmpeg | ler e gravar vídeo | LGPL/GPL conforme a compilação | não (programa externo) |

## Rosto

- `face_attention.tflite` (Face Mesh com atenção, MediaPipe, Google): Apache-2.0. A tabela de índices de `malha_fina.py` e as três
  operações refeitas em NumPy seguem o que o MediaPipe publica (Apache-2.0); o código é próprio.
- Formas de expressão (`expressoes/*.target.gz`, MakeHuman/MPFB): CC0 1.0. Só os dados; o código GPL do MPFB não entra.
- Nenhum desses arquivos vai para o repositório: `obter_modelos.py` os baixa e confere.

## Curvas de andar (`marcha.py`)

Valores médios arredondados por nós a partir de descrições públicas de marcha normal (quadril de cerca de +30° a -10°; joelho com 15 a 20° no apoio e
60° no balanço; apoio em 60% do ciclo; sola uns 20° erguida no toque e uns 60° com o calcanhar no alto ao sair): PMC555760, tabela 3, e os resumos de marcha normal da Universidade do Missouri. São números, não gráficos copiados.
