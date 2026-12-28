#!/usr/bin/env python3
"""Ferramenta do banco de skills. Usa apenas a biblioteca padrão do Python.

  python scripts/banco.py validar
  python scripts/banco.py novo nome-da-skill
  python scripts/banco.py empacotar nome-da-skill
"""
import re
import subprocess
import sys
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
SKILLS = RAIZ / "skills"
NOME_VALIDO = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")


def ler_campos(cabecalho):
    """Lê os campos do cabeçalho, inclusive texto em várias linhas (> ou |)."""
    campos = {}
    chave = None
    for linha in cabecalho.splitlines():
        achado = re.match(r"([\w-]+):[ \t]*(.*)$", linha)
        if achado:
            chave, valor = achado.group(1), achado.group(2).strip()
            campos[chave] = "" if re.fullmatch(r"[>|][+-]?", valor) else valor
        elif chave and linha[:1] in (" ", "\t"):
            campos[chave] = f"{campos[chave]} {linha.strip()}".strip()
    return campos


def problemas(pasta):
    """Devolve a lista de problemas de uma skill (vazia = ok)."""
    arquivo = pasta / "SKILL.md"
    if not arquivo.is_file():
        return ["falta o arquivo SKILL.md"]
    bloco = re.match(r"---\n(.*?)\n---\n", arquivo.read_text(encoding="utf-8-sig"), re.S)
    if not bloco:
        return ["SKILL.md precisa começar com o cabeçalho entre linhas ---"]
    campos = ler_campos(bloco.group(1))
    nome = campos.get("name", "").strip("\"' ")
    descricao = campos.get("description", "").strip()
    erros = []
    if nome != pasta.name:
        erros.append(f"name '{nome}' é diferente do nome da pasta '{pasta.name}'")
    if not NOME_VALIDO.fullmatch(nome) or len(nome) > 64:
        erros.append("name: use minúsculas, números e hífens (até 64 caracteres)")
    if not descricao:
        erros.append("falta a description")
    elif len(descricao) > 1024:
        erros.append("description passa de 1024 caracteres")
    return erros


def validar():
    pastas = sorted(p for p in SKILLS.iterdir() if p.is_dir())
    falhas = 0
    for pasta in pastas:
        erros = problemas(pasta)
        falhas += bool(erros)
        print(f"{'ERRO' if erros else 'ok  '} {pasta.name}")
        for erro in erros:
            print(f"       - {erro}")
    print(f"{len(pastas)} skill(s), {falhas} com problema")
    return 1 if falhas else 0


def novo(nome):
    if not NOME_VALIDO.fullmatch(nome) or len(nome) > 64:
        sys.exit("Nome inválido: use minúsculas, números e hífens, ex.: resumo-de-atas")
    destino = SKILLS / nome
    if destino.exists():
        sys.exit(f"Já existe: skills/{nome}")
    modelo = (RAIZ / "modelos" / "skill" / "SKILL.md").read_text(encoding="utf-8")
    destino.mkdir(parents=True)
    (destino / "SKILL.md").write_text(modelo.replace("__NOME__", nome), encoding="utf-8")
    print(f"Criada: skills/{nome}/SKILL.md")


def empacotar(nome):
    pasta = SKILLS / nome
    if not NOME_VALIDO.fullmatch(nome) or not pasta.is_dir():
        sys.exit(f"Skill não encontrada: {nome}")
    erros = problemas(pasta)
    if erros:
        sys.exit("Corrija antes de empacotar:\n- " + "\n- ".join(erros))
    saida = RAIZ / "dist" / f"{nome}.zip"
    saida.parent.mkdir(exist_ok=True)
    proprio = pasta / "tools" / "package_skill.py"
    if proprio.is_file():  # a skill decide o que vai no pacote (ex.: deixar os testes de fora)
        if subprocess.run([sys.executable, str(proprio), str(saida)]).returncode:
            sys.exit("O empacotador da skill falhou.")
        print(f"Pacote criado: dist/{nome}.zip")
        return
    with zipfile.ZipFile(saida, "w", zipfile.ZIP_DEFLATED) as pacote:
        for arquivo in sorted(pasta.rglob("*")):
            gerado = any(p in ("__pycache__", ".pytest_cache") or p.endswith(".egg-info") for p in arquivo.parts)
            if arquivo.is_file() and arquivo.name != ".DS_Store" and not gerado:
                pacote.write(arquivo, arquivo.relative_to(SKILLS).as_posix())
    print(f"Pacote criado: dist/{nome}.zip")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["validar"]:
        sys.exit(validar())
    elif len(args) == 2 and args[0] == "novo":
        novo(args[1])
    elif len(args) == 2 and args[0] == "empacotar":
        empacotar(args[1])
    else:
        sys.exit(__doc__)
