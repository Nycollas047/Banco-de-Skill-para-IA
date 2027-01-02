#!/usr/bin/env python3
"""Confere o rastreio contra juntas marcadas à mão (usado no anime, onde não há outra referência).

    python conferir_marcas.py tomadas/anime_amv.json VIDEO --saida PASTA --modelos modelos

Mede, por tomada: distância de cada junta marcada, quantas caem a menos de 20% do tamanho de referência, trocas
de lado, se a nota de visibilidade do modelo separa acerto de erro, e a conferência da VIA pelos pixels.
Os números valem contra a marca de uma pessoa (ou do assistente), não contra a verdade.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # os módulos atuais ficam na pasta de cima

import argparse
import json
from pathlib import Path

import numpy as np

ACERTO = 0.2                     # fração do tamanho de referência da tomada
PARES = {11: 12, 13: 14, 15: 16, 23: 24, 25: 26, 27: 28}
PARES.update({b: a for a, b in PARES.items()})
LIGACOES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
            (24, 26), (26, 28), (0, 11), (0, 12)]


def errar(pontos, marcas, ref, lados):
    """[(junta, erro_px, acertou, trocado)]. Sem `lados`, vale o ponto mais perto do par."""
    linhas = []
    for nome, alvo in marcas.items():
        j = int(nome)
        proprio = float(np.linalg.norm(pontos[j][:2] - alvo))
        outro = float(np.linalg.norm(pontos[PARES[j]][:2] - alvo)) if j in PARES else np.inf
        erro = proprio if lados else min(proprio, outro)
        trocado = bool(lados and outro <= ACERTO * ref < proprio)
        linhas.append((j, erro, erro <= ACERTO * ref, trocado))
    return linhas


def resumir(linhas):
    if not linhas:
        return None
    erros = [e for _, e, _, _ in linhas]
    return {"marcas": len(linhas), "acertos": sum(a for _, _, a, _ in linhas),
            "erro_mediano_px": round(float(np.median(erros)), 1), "trocas_de_lado": sum(t for *_, t in linhas)}


def _caixa_das_marcas(marcas):
    p = np.array([v for m in marcas for v in m["pontos"].values()], float)
    (x0, y0), (x1, y1) = p.min(0), p.max(0)
    return ((x0 + x1) / 2, (y0 + y1) / 2, 1.4 * max(x1 - x0, y1 - y0))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tomadas")
    p.add_argument("video")
    p.add_argument("--saida", required=True)
    p.add_argument("--modelos", default=str(Path(__file__).resolve().parents[1] / "modelos"))
    a = p.parse_args(argv)
    from PIL import Image, ImageDraw

    import detector
    import esqueleto as es
    import malha
    import medidas as md
    import rastreio
    import saida
    import testemunha
    import varios
    especificacao = json.loads(Path(a.tomadas).read_text(encoding="utf-8"))
    det = detector.DetectorYolox(a.modelos)
    modelo = rastreio.Modelo("corpo", a.modelos, "heavy")
    boneco = es.Boneco(malha.Molde(a.modelos), "anime")
    relato, cenas, visibilidade = {}, [], {"acerto": [], "erro": []}
    for tomada in especificacao["tomadas"]:
        quadros, fps, _ = rastreio.ler_video(a.video, tomada["de_s"], tomada["ate_s"])
        achados = det.caixas(Image.fromarray(quadros[0]))
        partidas = {"automatico": None, "alvo_marcado": _caixa_das_marcas(tomada["marcas"])}
        if achados:
            x0, y0, x1, y1 = max((c for _, c in achados), key=lambda c: (c[2] - c[0]) * (c[3] - c[1]))
            partidas["automatico"] = ((x0 + x1) / 2, (y0 + y1) / 2, 1.25 * max(x1 - x0, y1 - y0))
        marcas = {min(int(round((m["t_s"] - tomada["de_s"]) * fps)), len(quadros) - 1): m["pontos"]
                  for m in tomada["marcas"]}
        resultados, medidas = {}, {}
        for modo, inicio in partidas.items():
            res = rastreio.rastrear(modelo, quadros, inicio=inicio)
            if tomada.get("vista"):
                res = [md.corrigir_lados(r, tomada["vista"])[0] for r in res]
            linhas = []
            for k, pontos in marcas.items():
                if res[k]["presenca"] < 0.5:      # sem corpo no quadro marcado: conta como erro
                    linhas += [(int(j), float(tomada["ref_px"]), False, False) for j in pontos]
                    continue
                novas = errar(res[k]["pontos"], pontos, tomada["ref_px"], tomada["lados"])
                linhas += novas
                for j, _, acertou, _ in novas:
                    visibilidade["acerto" if acertou else "erro"].append(float(res[k]["visivel"][j]))
            resultados[modo], medidas[modo] = res, resumir(linhas)
        res = resultados["alvo_marcado"]
        novos = varios.quadros_novos(quadros)
        trilha = {k: r for k, r in enumerate(res) if r["presenca"] >= 0.5 and k in novos}
        via = varios.calibrar(quadros, trilha, sorted(novos))
        relato[tomada["nome"]] = {**medidas, "quadros": len(quadros), "desenhos_novos": len(novos),
                                  "sem_corpo": int(sum(r["presenca"] < 0.5 for r in res)),
                                  "via": {k: v for k, v in (via or {}).items() if k != "sobra_por_quadro_px"}}
        print(tomada["nome"], json.dumps(medidas, ensure_ascii=False))
        print(testemunha.linha(tomada["nome"], via))
        rotacoes, anterior = [], None
        for r in res:
            mundo = md.alinhar_no_plano(r["mundo"], r["pontos"][:33, :2].astype(float))
            anterior = boneco.rotacoes(mundo, r["visivel"], anterior, 0.35)
            rotacoes.append(anterior)
        cenas += [(tomada["nome"], quadros[k], res[k], marcas.get(k), rotacoes[k], k) for k in range(len(quadros))]

    corpos = [boneco.partes(boneco.posar(c[4])[0], c[2]["visivel"]) if c[2]["presenca"] >= 0.5 else [] for c in cenas]
    v = np.concatenate([q.reshape(-1, 3) for partes in corpos for _, _, q, _ in partes])
    altura = 480
    escala = min((es.PAINEL[0] / 2 - 8) / float(np.abs(v[:, [0, 2]]).max()), (altura - 60) / float(-v[:, 1].min()))

    def desenhar(i):
        nome, quadro, r, marca, _, k = cenas[i]
        foto = Image.fromarray(quadro).copy()
        d = ImageDraw.Draw(foto)
        if r["presenca"] >= 0.5:
            pts = r["pontos"][:33, :2]
            for m, n in LIGACOES:
                visto = min(r["visivel"][m], r["visivel"][n]) >= 0.5
                d.line([tuple(pts[m]), tuple(pts[n])], fill=(0, 255, 0) if visto else (150, 150, 150), width=3)
        for x, y in (marca or {}).values():
            d.ellipse([x - 5, y - 5, x + 5, y + 5], outline=(255, 230, 0), width=2)
        d.text((8, 6), f"{nome} · quadro {k}", fill=(255, 255, 0), font=saida.fonte(16, True))
        tela = Image.new("RGB", (foto.width + 2 * es.PAINEL[0], altura), saida.FUNDO)
        tela.paste(foto, (0, (altura - foto.height) // 2))
        for n, vista in enumerate(("frente", "lado")):
            tela.paste(es.painel(corpos[i], f"anime · {vista}", vista, escala, altura),
                       (foto.width + n * es.PAINEL[0], 0))
        return tela

    pasta = Path(a.saida)
    pasta.mkdir(parents=True, exist_ok=True)
    com_marca = [i for i, c in enumerate(cenas) if c[3]]
    saida.gravar_video(pasta / "anime.mp4", desenhar, len(cenas), 10.0)
    folha = Image.new("RGB", (desenhar(0).width, altura * len(com_marca)))
    for n, i in enumerate(com_marca):
        folha.paste(desenhar(i), (0, n * altura))
    folha.save(pasta / "marcados.png")
    relato["visibilidade_mediana"] = {k: round(float(np.median(v)), 2) if v else None for k, v in visibilidade.items()}
    (pasta / "marcas.json").write_text(json.dumps(relato, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(relato["visibilidade_mediana"]), f"saída em {pasta}")
    return relato


if __name__ == "__main__":
    main()
