"""Régua para comparar modelos de pontos: folhas às cegas, com erros plantados para testar quem julga.

  python gabarito.py montar VIDEO --folhas DIR --chave ARQUIVO.json [--de S --ate S] [--quadros 24]
  python gabarito.py apurar ARQUIVO.json VEREDITO.json

Quem julga (um agente ou uma pessoa) vê o quadro limpo e dois esqueletos, A e B, sem saber qual é qual.
Alguns membros são tirados do lugar de propósito: se o julgador não os marcar como errados, o julgamento
dele vale pouco. A chave fica fora da pasta das folhas.

VEREDITO.json: {"1": {"A": {"amarelo": "certo", "azul": "errado", "rosa": "nao_da", "verde": "certo"},
                      "B": {...}}, "2": {...}}
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # os módulos atuais ficam na pasta de cima
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import rastreio
import saida
import varios
from detector import DetectorYolox

MODELOS = ("full", "heavy")
# cor na folha → (junta inicial, do meio, final). Braços e pernas esquerdos e direitos da própria pessoa.
MEMBROS = {"amarelo": (11, 13, 15), "azul": (12, 14, 16), "rosa": (23, 25, 27), "verde": (24, 26, 28)}
CORES = {"amarelo": (255, 225, 0), "azul": (0, 200, 255), "rosa": (255, 60, 220), "verde": (60, 255, 90)}
LADO = 400


def altura(r):
    return varios.medida(r)[0]


def casar(a, b):
    """O esqueleto de `b` que é a mesma pessoa que `a`, ou None."""
    centro = varios.medida(a)[1]
    perto = [(float(np.linalg.norm(varios.medida(r)[1] - centro)), i) for i, r in enumerate(b)]
    if not perto:
        return None
    dist, i = min(perto)
    return b[i] if dist < 0.5 * altura(a) else None


def escolher(pares, quantos, folga=8):
    """Metade dos quadros em que os modelos mais discordam, metade espalhada pelo trecho."""
    quadros = sorted(pares)

    def discorda(k):
        a, b = pares[k]
        return float(np.linalg.norm(a["pontos"][11:29, :2] - b["pontos"][11:29, :2], axis=1).mean()) / altura(a)

    def longe(k, ja):
        return all(abs(k - j) >= folga for j in ja)

    escolhidos = {}
    for k in sorted(quadros, key=discorda, reverse=True):
        if len(escolhidos) >= quantos // 2:
            break
        if longe(k, escolhidos):
            escolhidos[k] = "discordam"
    for k in [quadros[int(i)] for i in np.linspace(0, len(quadros) - 1, quantos * 3)]:
        if len(escolhidos) >= quantos:
            break
        if longe(k, escolhidos):
            escolhidos[k] = "espalhado"
    return dict(sorted(escolhidos.items()))


def estragar(pontos, membro, tamanho, rng):
    """Tira do lugar o meio e a ponta de um membro, o bastante para qualquer olho atento notar."""
    fora = pontos.copy()
    _, meio, fim = MEMBROS[membro]
    angulo = rng.uniform(0, 2 * np.pi)
    passo = 0.3 * tamanho * np.array([np.cos(angulo), np.sin(angulo)])
    fora[meio, :2] += passo * 0.7
    fora[fim, :2] += passo
    return fora


def painel(quadro, canto, lado, pontos=None):
    recorte = Image.fromarray(quadro).crop((int(canto[0]), int(canto[1]), int(canto[0] + lado), int(canto[1] + lado)))
    img = recorte.resize((LADO, LADO), Image.BICUBIC)
    if pontos is None:
        return img
    d = ImageDraw.Draw(img)
    p = (pontos[:, :2] - canto) * (LADO / lado)
    d.line([tuple(p[i]) for i in (11, 12, 24, 23, 11)], fill=(255, 255, 255), width=1)
    for nome, juntas in MEMBROS.items():
        d.line([tuple(p[i]) for i in juntas], fill=CORES[nome], width=3)
        for i in juntas:
            d.ellipse([*(p[i] - 4), *(p[i] + 4)], fill=CORES[nome])
    return img


def montar(a):
    quadros, fps, _ = rastreio.ler_video(a.video, a.de, a.ate)
    h, w = quadros[0].shape[:2]
    detector = DetectorYolox(a.modelos)
    por_modelo = {}
    for nome in MODELOS:
        trilhas, _, _ = varios.seguir_caixas(quadros, detector, rastreio.Modelo("corpo", a.modelos, nome), 2, 60)
        por_modelo[nome] = {}
        for t in trilhas:
            for k, r in t.items():
                por_modelo[nome].setdefault(k, []).append(r)
    pares = {}
    for k, lista in por_modelo["full"].items():
        maior = max(lista, key=altura)
        outro = casar(maior, por_modelo["heavy"].get(k, []))
        if outro:
            pares[k] = (maior, outro)
    if not pares:
        raise SystemExit("Nenhum quadro em que os dois modelos achem a mesma pessoa.")

    rng = np.random.default_rng(a.semente)
    escolhidos = escolher(pares, a.quadros)
    ids = list(range(1, len(escolhidos) + 1))
    plantar = {int(i): (str(rng.choice(["A", "B"])), str(rng.choice(list(MEMBROS))))
               for i in rng.choice(ids, min(a.pegadinhas, len(ids)), replace=False)}
    chave, linhas = {}, []
    for i, (k, origem) in zip(ids, escolhidos.items()):
        ordem = list(MODELOS) if rng.random() < 0.5 else list(MODELOS)[::-1]
        dois = dict(zip(MODELOS, pares[k]))
        todos = np.concatenate([r["pontos"][11:29, :2] for r in pares[k]] + [pares[k][0]["pontos"][:1, :2]])
        lado = float(max(np.ptp(todos[:, 0]), np.ptp(todos[:, 1]))) * 1.35
        canto = (todos.min(0) + todos.max(0)) / 2 - lado / 2
        linha = Image.new("RGB", (LADO * 3 + 20, LADO + 30), saida.FUNDO)
        d = ImageDraw.Draw(linha)
        linha.paste(painel(quadros[k], canto, lado), (0, 30))
        d.text((8, 4), f"quadro {i} (limpo)", fill="white", font=saida.fonte(20, True))
        for j, (letra, modelo) in enumerate(zip("AB", ordem), start=1):
            r = dois[modelo]
            pontos = r["pontos"]
            if plantar.get(i, ("", ""))[0] == letra:
                pontos = estragar(pontos, plantar[i][1], altura(r), rng)
            linha.paste(painel(quadros[k], canto, lado, pontos), (j * (LADO + 10), 30))
            d.text((j * (LADO + 10) + 8, 4), f"{i}{letra}", fill="white", font=saida.fonte(20, True))
        linhas.append(linha)
        vistos = {m: {nome: bool(all(dois[m]["visivel"][j] >= 0.5 and 0 <= dois[m]["pontos"][j, 0] < w
                                      and 0 <= dois[m]["pontos"][j, 1] < h for j in juntas))
                      for nome, juntas in MEMBROS.items()} for m in MODELOS}
        chave[str(i)] = {"q": int(k), "t": round(a.de + k / fps, 2), "origem": origem,
                         "A": ordem[0], "B": ordem[1], "plantado": plantar.get(i), "visto": vistos}

    folhas = Path(a.folhas)
    folhas.mkdir(parents=True, exist_ok=True)
    for n in range(0, len(linhas), 4):
        grupo = linhas[n:n + 4]
        folha = Image.new("RGB", (grupo[0].width, sum(x.height + 8 for x in grupo)), (90, 90, 100))
        for j, x in enumerate(grupo):
            folha.paste(x, (0, j * (x.height + 8)))
        folha.save(folhas / f"folha_{n // 4 + 1:02d}.png")
    Path(a.chave).parent.mkdir(parents=True, exist_ok=True)
    Path(a.chave).write_text(json.dumps(chave, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(chave)} quadros, {len(plantar)} pegadinhas, {(len(linhas) + 3) // 4} folhas")


def apurar(chave, veredito):
    """Conta acertos por modelo e quantas pegadinhas o julgador pegou. Membros plantados ficam fora da comparação."""
    fora = {m: {"certo": 0, "errado": 0, "nao_da": 0, "errado_dito_visivel": 0, "visivel_julgado": 0}
            for m in MODELOS}
    pegas, plantadas = 0, 0
    for i, c in chave.items():
        for letra in "AB":
            modelo = c[letra]
            for membro in MEMBROS:
                nota = veredito.get(i, {}).get(letra, {}).get(membro)
                if c.get("plantado") and list(c["plantado"]) == [letra, membro]:
                    plantadas += 1
                    pegas += nota == "errado"
                    continue
                if nota not in ("certo", "errado", "nao_da"):
                    continue
                fora[modelo][nota] += 1
                if c["visto"][modelo][membro] and nota != "nao_da":
                    fora[modelo]["visivel_julgado"] += 1
                    fora[modelo]["errado_dito_visivel"] += nota == "errado"
    return {"pegadinhas_pegas": pegas, "pegadinhas": plantadas, "modelos": fora}


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = a.add_subparsers(dest="comando", required=True)
    m = sub.add_parser("montar")
    m.add_argument("video")
    m.add_argument("--folhas", required=True)
    m.add_argument("--chave", required=True)
    m.add_argument("--modelos", default=str(Path(__file__).resolve().parents[1] / "modelos"))
    m.add_argument("--de", type=float, default=0.0)
    m.add_argument("--ate", type=float)
    m.add_argument("--quadros", type=int, default=24)
    m.add_argument("--pegadinhas", type=int, default=6)
    m.add_argument("--semente", type=int, default=7)
    n = sub.add_parser("apurar")
    n.add_argument("chave")
    n.add_argument("veredito")
    a = a.parse_args(argv)
    if a.comando == "montar":
        montar(a)
    else:
        ler = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
        print(json.dumps(apurar(ler(a.chave), ler(a.veredito)), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
