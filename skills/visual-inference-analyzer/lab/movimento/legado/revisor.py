"""Folhas para o revisor (um agente ou uma pessoa) julgar apoio e membros, com contexto no tempo e lupas.

  python revisor.py montar VIDEO --folhas DIR --chave ARQUIVO.json --quadros 8,32,80 --chao TOMADAS.json [--de S --ate S]
  python revisor.py apurar ARQUIVO.json VEREDITO.json DADOS.json

As instruções de quem julga estão em revisor/INSTRUCOES.md. DADOS.json é o varios_dados.json da mesma leitura.
Alguns membros são tirados do lugar de propósito; a chave fica fora da pasta das folhas.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # os módulos atuais ficam na pasta de cima
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import chao
import gabarito
import rastreio
import saida
import varios
from detector import Detector, DetectorYolox

PAINEL, GRANDE, LUPA, PASSO = 520, 780, 156, 4
MOMENTOS_DA_LUPA = (-4, -2, 0, 2, 4)
# ponta → (juntas que dão o centro da lupa, cor do membro, nome no varios_dados.json)
PONTAS = {"mao_amarela": ((15, 17, 19), "amarelo", "mão E"), "mao_azul": ((16, 18, 20), "azul", "mão D"),
          "pe_rosa": ((29, 31), "rosa", "pé E"), "pe_verde": ((30, 32), "verde", "pé D")}


def _recorte(quadro, centro, lado, tamanho):
    x, y = centro - lado / 2
    return Image.fromarray(quadro).crop((int(x), int(y), int(x + lado), int(y + lado))).resize((tamanho, tamanho),
                                                                                               Image.BICUBIC)


def clarear(img):
    """Levanta as sombras, para roupa escura contra fundo escuro."""
    return img.point([round(255 * (v / 255) ** 0.6) for v in range(256)] * 3)


def com_grade(quadro, camera, matriz, linhas):
    """O quadro com a grade de perspectiva e o horizonte por cima."""
    img = Image.fromarray(quadro).copy()
    chao.desenhar(ImageDraw.Draw(img, "RGBA"), camera, matriz, 1.0, linhas, img.width)
    return np.asarray(img)


def folha(quadros, trilha, k, rotulo, estragado=None, rng=None, grade=None):
    """Uma folha: contexto em três momentos; o mesmo recorte limpo e com linhas, lado a lado; lupas das pontas."""
    r = trilha[k]
    p = r["pontos"][:33, :2]
    dentro = lambda q: min(max(q, 0), len(quadros) - 1)
    centro, lado = (p.min(0) + p.max(0)) / 2, float(np.ptp(p, axis=0).max()) * 1.4
    tronco = float(np.linalg.norm((p[11] + p[12]) / 2 - (p[23] + p[24]) / 2))
    lado_lupa = max(1.1 * tronco, 0.18 * lado)
    meio_y = 30 + PAINEL + 30
    lupas_y = meio_y + GRANDE + 8
    img = Image.new("RGB", (3 * PAINEL, lupas_y + 2 * (LUPA + 28)), saida.FUNDO)
    d = ImageDraw.Draw(img)
    fonte = saida.fonte(20, True)
    for j, (passo, nome) in enumerate(zip((-PASSO, 0, PASSO), ("4 quadros antes", "quadro julgado",
                                                               "4 quadros depois"))):
        img.paste(_recorte(quadros[dentro(k + passo)], centro, lado, PAINEL), (j * PAINEL, 30))
        d.text((j * PAINEL + 8, 4), f"{rotulo} · {nome}" if j == 1 else nome, fill="white", font=fonte)
    pontos = r["pontos"]
    if estragado:
        pontos = gabarito.estragar(pontos, estragado, varios.medida(r)[0], rng)
    grande = quadros[k] if grade is None else com_grade(quadros[k], *grade)
    img.paste(clarear(_recorte(grande, centro, lado, GRANDE)), (0, meio_y))
    img.paste(gabarito.painel(grande, centro - lado / 2, lado, pontos).resize((GRANDE, GRANDE), Image.BICUBIC),
              (GRANDE, meio_y))
    d.text((8, meio_y - 26), "quadro julgado, clareado, com a grade do piso" if grade else
           "quadro julgado, clareado · SEM GRADE neste trecho", fill="white", font=fonte)
    d.text((GRANDE + 8, meio_y - 26), "o mesmo, com as linhas do programa", fill="white", font=fonte)
    for i, (nome, (juntas, _, _)) in enumerate(PONTAS.items()):
        meio = p[list(juntas)].mean(0)                       # recorte fixo na cena: a ponta é que se move
        x, y = (i % 2) * GRANDE, lupas_y + (i // 2) * (LUPA + 28)
        d.text((x + 8, y + 2), nome.replace("_", " ").replace("mao", "mão").replace("pe ", "pé ")
               + "  (quadros -4, -2, julgado, +2, +4)", fill="white", font=saida.fonte(16, True))
        for j, passo in enumerate(MOMENTOS_DA_LUPA):
            img.paste(clarear(_recorte(quadros[dentro(k + passo)], meio, lado_lupa, LUPA - 4)),
                      (x + j * LUPA + 2, y + 24))
        d.rectangle([x + 2 * LUPA, y + 22, x + 3 * LUPA - 1, y + 24 + LUPA - 3], outline="white", width=2)
    return img


def montar(a):
    especificacao = json.loads(Path(a.chao).read_text(encoding="utf-8"))
    quadros, fps, _ = rastreio.ler_video(a.video, a.de, a.ate)
    cobertura = chao.cobertura(especificacao, a.de, fps, len(quadros))
    if chao.faltando(cobertura, a.de, fps):
        raise SystemExit(f"Trechos (s) sem grade e sem motivo: {chao.faltando(cobertura, a.de, fps)}\n{varios.SEM_CHAO}")
    trilhas, _, _ = varios.seguir_caixas(quadros, DetectorYolox(a.modelos),
                                         rastreio.Modelo("corpo", a.modelos, "heavy"), 2, 60,
                                         rosto=Detector(a.modelos))
    grades, _ = chao.preparar(quadros, especificacao, a.de, fps, trilhas)
    linhas = {}
    rng = np.random.default_rng(a.semente)
    pedidos = [int(x) for x in a.quadros.split(",")]
    rng.shuffle(pedidos)                                  # fora de ordem: o julgador não segue a história
    plantar = {int(i): str(rng.choice(list(gabarito.MEMBROS)))
               for i in rng.choice(len(pedidos), min(a.pegadinhas, len(pedidos)), replace=False)}
    folhas, chave = Path(a.folhas), {}
    folhas.mkdir(parents=True, exist_ok=True)
    for i, k in enumerate(pedidos):
        vivas = [t for t in trilhas if k in t]
        if not vivas:
            continue
        rotulo = f"{i + 1:02d}"
        grade = None
        if k in grades:
            camera, matriz = grades[k]
            linhas.setdefault(id(camera), chao.linhas_da_grade(camera, longe=10.0))
            grade = (camera, matriz, linhas[id(camera)])
        elif cobertura[k] == "grade":
            raise SystemExit(f"A grade não saiu no quadro {k}: confira as marcas da tomada.")
        folha(quadros, max(vivas, key=lambda t: varios.medida(t[k])[0]), k, rotulo, plantar.get(i), rng, grade) \
            .save(folhas / f"folha_{rotulo}.png")
        chave[rotulo] = {"q": k, "plantado": plantar.get(i)}
    Path(a.chave).parent.mkdir(parents=True, exist_ok=True)
    Path(a.chave).write_text(json.dumps(chave, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(chave)} folhas, {sum(bool(v['plantado']) for v in chave.values())} pegadinhas")


def apurar(chave, veredito, dados):
    """Cruza o veredito com o que o programa marcou. Membros plantados ficam fora da comparação."""
    linhas = [x for p in dados["pessoas"] for x in p["quadros"]]
    pegas, plantadas, apoio, membros = 0, 0, {}, {}
    for rotulo, c in chave.items():
        v = veredito.get(rotulo, {})
        x = max((x for x in linhas if x["q"] == c["q"]), key=lambda x: x["altura_px"])
        for ponta, (_, _, nome) in PONTAS.items():
            par = f"{x['contatos'][nome]['estado']} × {v.get('apoio', {}).get(ponta)}"
            apoio[par] = apoio.get(par, 0) + 1
        for cor, nome in zip(("amarelo", "azul", "rosa", "verde"), ("braco_esq", "braco_dir", "perna_esq", "perna_dir")):
            nota = v.get("membros", {}).get(cor)
            if c["plantado"] == cor:
                plantadas += 1
                pegas += nota == "errado"
                continue
            par = f"{x['membros'][nome]['estado']} × {nota}"
            membros[par] = membros.get(par, 0) + 1
    return {"pegadinhas_pegas": pegas, "pegadinhas": plantadas,
            "apoio (programa × revisor)": dict(sorted(apoio.items())),
            "membros (programa × revisor)": dict(sorted(membros.items()))}


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = a.add_subparsers(dest="comando", required=True)
    m = sub.add_parser("montar")
    m.add_argument("video")
    m.add_argument("--folhas", required=True)
    m.add_argument("--chave", required=True)
    m.add_argument("--quadros", required=True, help="números de quadro separados por vírgula")
    m.add_argument("--chao", required=True, help="obrigatório: tomadas com a grade (as mesmas do varios.py)")
    m.add_argument("--modelos", default=str(Path(__file__).resolve().parents[1] / "modelos"))
    m.add_argument("--de", type=float, default=0.0)
    m.add_argument("--ate", type=float)
    m.add_argument("--pegadinhas", type=int, default=6)
    m.add_argument("--semente", type=int, default=11)
    n = sub.add_parser("apurar")
    for nome in ("chave", "veredito", "dados"):
        n.add_argument(nome)
    a = a.parse_args(argv)
    if a.comando == "montar":
        montar(a)
    else:
        ler = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
        print(json.dumps(apurar(ler(a.chave), ler(a.veredito), ler(a.dados)), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
