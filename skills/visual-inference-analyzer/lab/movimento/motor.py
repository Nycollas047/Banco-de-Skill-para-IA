"""Leva o personagem e suas animações para um motor de jogo: um projeto do Godot pronto para abrir, e um `.glb` que os outros motores também leem.

    clipes do banco ─► personagem.glb (todas as animações) + animacoes.json (repete? a que velocidade? para que serve?) ─► projeto Godot

A velocidade de cada andar é medida no próprio personagem, no pé que está no chão. Com outra, ele patina.
"""
import json
import shutil
from pathlib import Path

import numpy as np

import acabamento
import corpo3d

AQUI = Path(__file__).parent / "godot"
PAPEIS = ("parado", "andar", "correr", "pular", "gesto")


def papel(clipe):
    """O uso no jogo, pelo que o clipe diz de si: parado, andar, correr, pular ou gesto."""
    diz = " ".join((clipe["nome"], *clipe.get("serve_para", []))).lower()
    if clipe["ciclo"]:
        v = clipe.get("velocidade_m_s", 0)
        return "parado" if v < 0.1 else "correr" if "corr" in diz or v > 2.2 else "andar"
    return "pular" if "pul" in diz else "gesto"


def velocidade(caminho, nome):
    """m/s do chão debaixo do pé apoiado, no arquivo pronto."""
    a = acabamento.Animacao(caminho, nome)
    return float(np.linalg.norm(acabamento.apoios(a, a.mundo()[1])[2]))


def projeto(corpo, pedidos, pasta, fps=30):
    """`pedidos` = [(papel ou None, clipe)]. Um clipe por papel de movimento (o primeiro vale); gestos, quantos quiser."""
    pasta, usados, lista, ficha = Path(pasta), set(), [], {}
    for p, c in pedidos:
        p = p or papel(c)
        if p not in PAPEIS:
            raise SystemExit(f"papel desconhecido: {p} (servem {', '.join(PAPEIS)})")
        if p != "gesto" and p in usados:
            p = "gesto"                                                     # segundo andar, segundo pulo: fica numa tecla de número
        usados.add(p)
        if c["nome"] in ficha:
            raise SystemExit(f"{c['nome']} foi pedido duas vezes")
        lista.append((c["nome"], {"corpo": c}))
        ficha[c["nome"]] = {"papel": p, "ciclo": bool(c["ciclo"]) and p != "gesto", "velocidade": 0.0, "serve_para": c.get("serve_para", [])}
    if "parado" not in usados or "andar" not in usados:
        raise SystemExit("o projeto precisa de pelo menos um clipe parado e um andar que repetem")
    shutil.copytree(AQUI, pasta, dirs_exist_ok=True)
    arquivo = corpo3d.gravar_glb(corpo, pasta / "personagem.glb", clipes=lista, fps=fps)
    for n, f in ficha.items():
        if f["papel"] in ("andar", "correr", "pular"):                       # pé apoiado não patina
            acabamento.gravar(acabamento.acabar(arquivo, n, "pe")[0], arquivo, trocar=True)
        if f["papel"] in ("andar", "correr"):
            f["velocidade"] = round(velocidade(arquivo, n), 3)
    (pasta / "animacoes.json").write_text(json.dumps(ficha, ensure_ascii=False, indent=1), encoding="utf-8")
    return pasta, ficha
