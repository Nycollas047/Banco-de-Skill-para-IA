# Polyglot Ideation

Pensa um problema em vários idiomas, junta as ideias, escolhe as melhores e diz como aplicar no projeto.

- [Instruções para a IA](SKILL.md)
- [Exemplo de registro](evaluations/example-shader.json): um shader inspirado em Dark Souls 3.

```
python scripts/ideas.py report evaluations/example-shader.json --top 3
python -m unittest discover -s tests
```

## Limites

- Não há medição de que as ideias ficam melhores; há pesquisa sobre variedade, em outro tipo de tarefa.
- O exemplo mostra o fluxo. Foi escrito por um único modelo que conhecia o objetivo, então não serve de prova.
- As notas são julgamento de quem preenche; o script só faz a conta.
