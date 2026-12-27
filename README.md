# Banco de Skill para IA

Uma gaveta de skills para assistentes de IA, parte de um projeto de pesquisa para estudar português e código.
Uma **skill** é uma pasta com um arquivo `SKILL.md`: instruções que a IA segue em um tipo de tarefa.

## Catálogo

| Skill | Use quando quiser | Avaliação |
| --- | --- | --- |
| [`lexical-text-decomposer`](skills/lexical-text-decomposer/SKILL.md) | Estudar um texto palavra por palavra, ou um código token por token (com confirmação) | Execuções manuais registradas |
| [`visual-inference-analyzer`](skills/visual-inference-analyzer/SKILL.md) | Analisar ou comparar imagens (jogos, fotos, arte, interfaces), vídeo e áudio (experimental), ler direção de arte e receber sugestões visuais (experimental), FPS por CSV, HDR e radiografias como referência de tons, sem diagnóstico ([guia](skills/visual-inference-analyzer/COMO_USAR.txt)) | Testes automatizados dos scripts |
| [`eco-code-ai`](skills/eco-code-ai/SKILL.md) | Fazer um software gastar menos energia e recursos sem perder qualidade ([guia](skills/eco-code-ai/README.md)) | Testes dos scripts e casos para revisão humana |
| [`intelligent-file-architect`](skills/intelligent-file-architect/SKILL.md) | Organizar, renomear e criar estruturas de pastas, com registro e desfazer. **Cuidado:** `organize` também tira arquivos das subpastas; veja o plano antes ([guia](skills/intelligent-file-architect/README.md)) | Testes automatizados (29, em Linux) |
| [`universal-development-resource-scout`](skills/universal-development-resource-scout/SKILL.md) | Procurar e comparar bibliotecas, SDKs, repositórios e imagens, olhando licença e segurança, sem baixar nada ([guia](skills/universal-development-resource-scout/README.md)). **Falha conhecida:** o script só funciona com `--format json` | Testes automatizados sem rede (34) |
| [`skill-pointer`](skills/skill-pointer/SKILL.md) | Saber qual skill usar em cada fase de um projeto e quando parar | Cenários esperados, sem resultado registrado |

```
skill-pointer (escolhe)
 ├─▶ lexical-text-decomposer      texto e código
 ├─▶ visual-inference-analyzer    imagens
 ├─▶ eco-code-ai                  desempenho e energia
 ├─▶ intelligent-file-architect   arquivos e pastas
 └─▶ universal-development-resource-scout   bibliotecas e recursos
```

## Começar

- [**Instalar e usar**](docs/instalacao.md): app do Claude, Claude Code ou Codex.
- [**Criar uma skill**](docs/criar-skill.md): do modelo até o catálogo.

## O que há em cada pasta

```
skills/     as skills, uma pasta por skill
modelos/    ponto de partida para uma skill nova
scripts/    banco.py: cria, valida e empacota
docs/       guias de uso
```

## Licença

[MIT](LICENSE): qualquer pessoa pode usar, copiar, modificar e redistribuir, mantendo o aviso de copyright e da licença.
