# Abrir no Godot

1. Baixe o Godot 4.4 ou mais novo (grátis, godotengine.org; a versão comum, sem .NET).
2. Em **Importar**, escolha o arquivo `project.godot` desta pasta.
3. Aperte **F5**.

| Tecla | O que faz |
|---|---|
| WASD ou setas | andar |
| Shift | correr |
| Espaço | pular no lugar |
| 1 a 9 | gestos |
| R | solta o corpo (ragdoll); R de novo levanta |
| arrastar o mouse, roda | câmera |

`personagem.glb` tem todas as animações e abre também no Blender, Unity e Unreal. `animacoes.json` diz a velocidade de cada andar: use a
mesma no seu jogo, senão o pé patina. `teste.gd` joga sozinho: `godot --headless --fixed-fps 60 -s teste.gd`.
