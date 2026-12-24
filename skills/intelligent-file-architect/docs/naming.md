# Nomenclatura

`normalize_filename()` aplica NFC, troca caracteres incompatíveis entre Windows/POSIX por `_`, normaliza espaços e separadores e preserva a extensão. Não adiciona categorias, períodos, versões ou descrições inferidas. A rotina é opt-in no MVP; a organização inicial não renomeia arquivos.

Exemplos:

| Entrada | Saída |
| --- | --- |
| ` Ata reunião final?.pdf ` | `Ata_reunião_final_.pdf` |
| `CON.txt` | `_CON.txt` |
| `relatório.xlsx` | `relatório.xlsx` |

Colisões após normalização devem ser detectadas pelo chamador e preservadas; o helper não escolhe um nome alternativo silenciosamente.
