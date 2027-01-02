"""Monta o mod a partir de capturas prontas, por uma receita. EXPERIMENTAL.

    python mod.py RECEITA.json --saida DIR

Receita: {"nome", "titulo", "entidades": {"x_palco": MOVIMENTO | [MOVIMENTO, ...],
                                          "x_vivo": {"parado": MOVIMENTO, "anda": MOVIMENTO, "ataque": MOVIMENTO}}}
MOVIMENTO: {"corpo": PASTA, "q": [de, ate]?, "vaivem": true?, "ciclo": true?, "boca": PASTA?, "boca_q": [de, ate]?,
            "boca_forca": 1.0?}
PASTA é a saída do capturar.py (captura.npz) ou do pos_processo.py (movimento_limpo.npz). A boca pode vir de outro
trecho: ela é esticada para durar o mesmo que o corpo. É montagem, e o relato diz de onde veio cada parte.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # os módulos atuais ficam na pasta de cima
import argparse
import json
from pathlib import Path

import numpy as np

import minecraft as mc


def movimento(m):
    """(rotações, deslocamentos, fps, piscada ou None) de um MOVIMENTO."""
    pasta = Path(m["corpo"])
    livre = (pasta / "captura.npz").is_file()
    npz = np.load(pasta / ("captura.npz" if livre else "movimento_limpo.npz"))
    fps = float(npz["fps"]) if "fps" in npz.files else float(m.get("fps", 30))
    c = slice(*m.get("q", (None, None)))
    rot = mc.rotacoes(npz["pontos33"][c])
    F = len(rot)
    boca = piscada = None
    fonte = npz if livre and "rosto_boca" in npz.files and not m.get("boca") else None
    if m.get("boca"):
        fonte = np.load(Path(m["boca"]) / "captura.npz")
    if fonte is not None:
        b = fonte["rosto_boca"][slice(*(m.get("boca_q", (None, None)) if m.get("boca") else (c.start, c.stop)))]
        if np.isfinite(b).mean() > 0.5:
            ok = np.isfinite(b)
            b = np.interp(np.arange(len(b)), np.nonzero(ok)[0], b[ok])
            boca = np.interp(np.linspace(0, len(b) - 1, F), np.arange(len(b)), b) * float(m.get("boca_forca", 1.0))
        if not m.get("boca"):
            p = (fonte["rosto_palpebra_e"][c] + fonte["rosto_palpebra_d"][c]) / 2
            piscada = np.nan_to_num(p) if np.isfinite(p).mean() > 0.6 else None
    cabeca = None                                              # do próprio trecho, nunca do rosto emprestado
    if livre and "rosto_virar" in npz.files:
        cabeca = np.stack([npz[f"rosto_{n}"][c] for n in ("virar", "erguer", "tombar")], 1)
    if boca is not None or cabeca is not None:
        rot = mc.por_rosto(rot, np.zeros(F) if boca is None else boca, cabeca)
    if livre:                                                  # sem chão: fica no lugar, com o pé mais baixo em y = 0
        desl = np.zeros((F, 3))
        desl[:, 1] = [-min(mc.cantos(mc.montar(r), n)[:, 1].min() for n in ("canela_d", "canela_e")) for r in rot]
    else:
        P = npz["depois"][c]
        ossos = json.loads((pasta / "pos_processo.json").read_text(encoding="utf-8"))["ossos_m"]
        desl, _ = mc.deslocamentos(rot, ((P[:, 6] + P[:, 7]) / 2)[:, [0, 2]], ossos["coxa"] + ossos["canela"])
    if m.get("vaivem"):
        rot, desl = rot + rot[-2:0:-1], np.concatenate((desl, desl[-2:0:-1]))
        piscada = None
    elif m.get("ciclo"):
        emenda = min(int(0.5 * fps), F // 5)
        i, j = mc.melhor_ciclo(rot, 0, F, max(emenda + 2, min(int(2.5 * fps), F // 2)), emenda)
        rot, desl = mc.fechar(rot[i:j], desl[i:j], emenda)
        piscada = None
    return rot, desl, fps, piscada


def emendar(partes, emenda=5):
    """Junta movimentos em sequência, misturando `emenda` quadros em cada junção, e fecha em ciclo."""
    rot, desl = list(partes[0][0]), np.array(partes[0][1])
    for r, d, *_ in partes[1:]:
        for k in range(emenda):
            w = (k + 1) / (emenda + 1)
            i = len(rot) - emenda + k
            rot[i] = mc._misturar(rot[i], r[0], w * w * (3 - 2 * w))
            desl[i] = (1 - w) * desl[i] + w * d[0]
        rot, desl = rot + list(r), np.concatenate((desl, d))
    return mc.fechar(rot, desl, emenda)


def montar(receita, pasta):
    """Grava o .mcaddon, o .icmod e mod.json. Devolve {entidade: animação(ões)}."""
    animacoes, piscadas, fontes = {}, [], {}
    for nome, e in receita["entidades"].items():
        if isinstance(e, list) or "corpo" in e:
            lista = e if isinstance(e, list) else [e]
            partes = [movimento(m) for m in lista]
            fps = partes[0][2]
            if len(partes) > 1:
                rot, desl = emendar(partes)
                pisca = None
            else:
                rot, desl, _, pisca = partes[0]
                if not lista[0].get("vaivem") and not lista[0].get("ciclo"):
                    (rot, desl), pisca = mc.fechar(rot, desl, max(2, min(int(0.5 * fps), len(rot) // 5))), None
            animacoes[nome] = mc.animacao(rot, desl, fps, piscada=pisca)
            if pisca is not None:
                piscadas.append(nome)
        else:
            animacoes[nome] = {}
            for p in ("parado", "anda", "ataque"):
                rot, desl, fps, _ = movimento(e[p])
                animacoes[nome][p] = mc.animacao(rot, desl, fps, ciclo=p != "ataque")
        fontes[nome] = e
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    pacotes = mc.arquivos(animacoes, receita.get("velocidade", 0.14), receita["titulo"], receita["nome"], piscadas)
    mc.empacotar(pacotes, pasta, receita["nome"], receita["titulo"],
                 "".join(f"/summon via:{n}\n" for n in animacoes))
    (pasta / "mod.json").write_text(json.dumps({"fontes": fontes, "estimativa": True}, ensure_ascii=False, indent=1), encoding="utf-8")
    return animacoes


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("receita")
    a.add_argument("--saida", required=True)
    a = a.parse_args(argv)
    receita = json.loads(Path(a.receita).read_text(encoding="utf-8"))
    montar(receita, a.saida)
    import previa_mod
    previa_mod.gravar(Path(a.saida) / f"{receita['nome']}.mcaddon", Path(a.saida) / "previa.mp4")
    print(f"pronto: {a.saida}/{receita['nome']}.icmod, .mcaddon e previa.mp4")


if __name__ == "__main__":
    main()
