"""Folhas para um agente (ou pessoa) conferir um clipe contra o vídeo, e a versão corrigida que sai do veredito.

    revisar: clipe + vídeo ─► folhas/ (o agente vê) + _interno/chave.json (o agente não vê)
    apurar:  chave + veredito.json ─► o agente merece confiança? ─► NOME_revisado.json

Quem julga segue o AGENTE.md. O código ajuda de três jeitos: escolhe os quadros mais suspeitos, planta erros de resposta
conhecida (um membro do boneco girado de propósito) e só aceita correção de quem achou esses erros e soube desfazê-los.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import clipe as cl
import saida

# parte na folha → (junta, {ângulo do veredito: (junta, ângulo)}, ossos, juntas do corpo nos 33 pontos). Cor, e não lado:
# quem olha a imagem confunde esquerda e direita.
PARTES = {
    "tronco": ({a: ("coluna", a) for a in ("inclina", "tomba", "gira")}, ("corpo",), (11, 12, 23, 24)),
    "cabeca": ({a: ("cabeca", a) for a in ("inclina", "tomba", "gira")}, ("cabeca", "mandibula"), (0, 7, 8)),
    **{f"braco_{cor}": ({"frente": (f"braco_{l}", "frente"), "abre": (f"braco_{l}", "abre"), "dobra": (f"cotovelo_{l}", "dobra")},
                        (f"braco_{l}", f"antebraco_{l}"), p) for cor, l, p in (("amarelo", "e", (13, 15)), ("azul", "d", (14, 16)))},
    **{f"perna_{cor}": ({"frente": (f"perna_{l}", "frente"), "abre": (f"perna_{l}", "abre"), "dobra": (f"joelho_{l}", "dobra")},
                        (f"coxa_{l}", f"canela_{l}"), p) for cor, l, p in (("rosa", "e", (25, 27)), ("verde", "d", (26, 28)))}}
CORES = {"corpo": (120, 128, 140), "cabeca": (205, 180, 150), "mandibula": (180, 155, 128),
         "braco_e": (255, 225, 0), "braco_d": (0, 190, 255), "coxa_e": (255, 70, 215), "coxa_d": (50, 235, 90)}
CORES.update({b: tuple(int(x * 0.72) for x in CORES[a]) for a, b in (("braco_e", "antebraco_e"), ("braco_d", "antebraco_d"),
                                                                    ("coxa_e", "canela_e"), ("coxa_d", "canela_d"))})
GRANDE, PEQUENO = 520, 250
VISIVEL = 3.5            # pixels de bloco (o boneco tem 32): erro plantado menor que isto na tela não é justo cobrar
MINIMO = 2 / 3           # fração dos erros plantados que o agente precisa achar, e saber desfazer


# ---------------------------------------------------------------- clipe ↔ vídeo

def quadro_do_video(clipe, t):
    """O quadro do trecho capturado que corresponde ao instante `t`, mesmo se o clipe foi acelerado à mão."""
    o = clipe["origem"]
    return int(round(o["quadro"] + np.clip(t / clipe["duracao_s"], 0, 1) * o["quadros"]))


def como_a_camera_viu(pose, giro):
    """A pose do clipe (sempre de frente) girada de volta para o lado de onde o vídeo foi filmado."""
    r, d = pose
    a = np.radians(giro)
    g = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    return {n: g @ m for n, m in r.items()}, g @ d


def suspeitas(clipe, npz, tempos):
    """{t: (nota, motivo)}: onde o erro é mais provável, pelo que o código já sabe. A nota só ordena; não é medida."""
    import minecraft as mc
    fps = float(npz["fps"])
    rot = mc.rotacoes(npz["pontos33"])
    sobra = npz["via_sobra"] if "via_sobra" in npz.files else None
    o, fora = clipe["origem"], {}
    for t in tempos:
        k = min(quadro_do_video(clipe, t), len(rot) - 1)
        limpo, _ = como_a_camera_viu(cl.para_rotacoes(cl.avaliar(clipe, t)[0]), o["giro_camera"])
        notas = []
        for parte, (_, ossos, pontos) in PARTES.items():
            osso = ossos[-1] if parte != "cabeca" else "cabeca"
            giro = np.degrees(np.arccos(np.clip((np.trace(limpo[osso].T @ rot[k][osso]) - 1) / 2, -1, 1)))
            notas.append((giro / 45, f"{parte}: o clipe se afastou {giro:.0f}° da captura"))
            peso = float(npz["pesos"][k][list(pontos)].min())
            notas.append((1 - peso, f"{parte}: pouco visto no vídeo"))
            if sobra is not None and np.isfinite(sobra[k][list(pontos)]).any():
                s = float(np.nanmax(sobra[k][list(pontos)]))
                notas.append((s / 0.15, f"{parte}: a VIA viu os pixels andarem diferente do ponto"))
        fora[float(t)] = max(notas)
    return fora


def escolher(clipe, npz, quantas):
    """Metade dos instantes nos mais suspeitos, metade espalhada: só suspeitos esconderia o erro que o código não vê."""
    dura = clipe["duracao_s"]
    tempos = np.linspace(0, dura, max(quantas * 4, 12), endpoint=not clipe["ciclo"])
    nota = suspeitas(clipe, npz, tempos)
    folga, sai = dura / (quantas * 2), {}
    for t in sorted(nota, key=lambda t: -nota[t][0]):
        if len(sai) < quantas // 2 and all(abs(t - x) >= folga for x in sai):
            sai[t] = nota[t][1]
    for t in np.linspace(0, dura, quantas * 3, endpoint=not clipe["ciclo"]):
        if len(sai) < quantas and all(abs(t - x) >= folga * 0.9 for x in sai):
            sai[float(t)] = "espalhado"
    return dict(sorted(sai.items()))


# ---------------------------------------------------------------- erros plantados

def _pontas(v, giro, ossos):
    import minecraft as mc
    P = mc.montar(*como_a_camera_viu(cl.para_rotacoes(v), giro))
    meio = mc.cantos(P, "corpo").mean(0)
    return np.concatenate([mc.cantos(P, o) for o in ossos]) - (0 if ossos == ("corpo",) else meio)


def plantar(v, giro, rng, ja=()):
    """(pose com um membro girado, {"parte", "angulo", "graus"}), com um erro que aparece na vista da câmera.

    `ja` = partes já usadas: o erro muda de parte, para o agente não aprender onde procurar."""
    opcoes = []
    for parte, (angulos, ossos, _) in PARTES.items():
        ponta = ossos[-1:] if parte != "cabeca" else ("cabeca",)
        antes = _pontas(v, giro, ponta)
        for a, curva in angulos.items():
            lim = cl.LIMITES[curva[0].split("_")[0]][curva[1]]
            for graus in (-40, 40):
                w = v.copy()
                w[cl.COLUNA[curva]] += graus
                if lim[0] <= w[cl.COLUNA[curva]] <= lim[1]:
                    if np.linalg.norm((_pontas(w, giro, ponta) - antes)[:, :2], axis=1).mean() > VISIVEL:
                        opcoes.append((parte, a, graus, w))
    if not opcoes:
        return v, None
    partes = sorted({o[0] for o in opcoes} - set(ja)) or sorted({o[0] for o in opcoes})
    parte = partes[rng.integers(len(partes))]
    o = [o for o in opcoes if o[0] == parte]
    parte, a, graus, w = o[rng.integers(len(o))]
    return w, {"parte": parte, "angulo": a, "graus": graus}


# ---------------------------------------------------------------- folhas

def _recorte(quadro, caixa, tamanho, clarear=False):
    im = Image.fromarray(quadro).crop(tuple(int(x) for x in caixa)).resize((tamanho, tamanho), Image.BICUBIC)
    return im.point([round(255 * (x / 255) ** 0.7) for x in range(256)] * 3) if clarear else im


def folha(rotulo, quadros, k, caixa, pose, salto=3):
    from previa_mod import desenhar
    img = Image.new("RGB", (3 * GRANDE, 60 + PEQUENO + GRANDE + 30), saida.FUNDO)
    d = ImageDraw.Draw(img)
    f = saida.fonte(18, True)
    for j, p in enumerate((-2 * salto, -salto, 0, salto, 2 * salto)):
        x = j * (PEQUENO + 20)
        img.paste(_recorte(quadros[int(np.clip(k + p, 0, len(quadros) - 1))], caixa, PEQUENO), (x, 30))
        d.text((x + 4, 5), "julgado" if p == 0 else f"{abs(p)} quadro{'s' * (abs(p) > 1)} {'antes' if p < 0 else 'depois'}", fill="white", font=f)
    y = 60 + PEQUENO
    img.paste(_recorte(quadros[k], caixa, GRANDE, True), (0, y + 28))
    for j, yaw in ((1, 0), (2, 75)):
        img.paste(desenhar(pose, 0, yaw, (GRANDE, GRANDE), 12.5, cores=CORES), (j * GRANDE, y + 28))
    for j, nome in enumerate((f"folha {rotulo} · vídeo", "boneco visto pela câmera", "o mesmo boneco, de lado")):
        d.text((j * GRANDE + 8, y + 3), nome, fill="white", font=f)
    return img


def tira(clipe, quantas=10):
    """O clipe sozinho, sem nome nem vídeo: serve para saber se o movimento se explica."""
    from previa_mod import desenhar
    img = Image.new("RGB", (5 * 300, 4 * 330), saida.FUNDO)
    d = ImageDraw.Draw(img)
    for i in range(quantas):
        t = clipe["duracao_s"] * i / (quantas if clipe["ciclo"] else quantas - 1)
        pose = cl.para_rotacoes(cl.avaliar(clipe, t)[0])
        x, y = (i % 5) * 300, (i // 5) * 660
        for j, yaw in enumerate((0, 75)):
            img.paste(desenhar(pose, 0, yaw, (296, 326), 8.5, cores=CORES), (x, y + j * 330))
        d.text((x + 6, y + 4), f"{i + 1} · {t:.2f} s", fill="white", font=saida.fonte(16, True))
    return img


def revisar(clipe, interno, pasta, quantas=8, plantados=4, semente=7, quadros=None):
    """Grava as folhas do clipe. `interno` = pasta da captura dele (captura.npz e captura.json)."""
    if "origem" not in clipe:
        raise SystemExit("este clipe não veio de vídeo (ou é antigo): não há com o que comparar. Extraia de novo")
    interno, pasta = Path(interno), Path(pasta)
    npz = np.load(interno / "captura.npz")
    if quadros is None:
        import rastreio
        c = json.loads((interno / "captura.json").read_text(encoding="utf-8"))
        quadros, *_ = rastreio.ler_video(c["video"], c["de_s"], c["ate_s"])
    px, pesos, o = npz["pontos_px"], npz["pesos"], clipe["origem"]
    rng = np.random.default_rng(semente)
    instantes = escolher(clipe, npz, quantas)
    ordem = list(instantes)
    rng.shuffle(ordem)                                          # fora de ordem: quem julga não segue a história
    com_erro = set(rng.choice(len(ordem), min(plantados, len(ordem)), replace=False).tolist())
    folhas, chave = pasta / "folhas", {}
    folhas.mkdir(parents=True, exist_ok=True)
    (pasta / "_interno").mkdir(exist_ok=True)
    for velha in folhas.glob("*.png"):
        velha.unlink()
    tira(clipe).save(folhas / "00_leitura.png")
    for i, t in enumerate(ordem):
        rotulo, k = f"{i + 1:02d}", min(quadro_do_video(clipe, t), len(quadros) - 1)
        v = cl.avaliar(clipe, t)[0]
        plantado = None
        if i in com_erro:
            v, plantado = plantar(v, o["giro_camera"], rng, [c["plantado"]["parte"] for c in chave.values() if c["plantado"]])
        vistos = px[k][pesos[k] > 0] if (pesos[k] > 0).sum() > 5 else px[k]
        lo, hi = vistos.min(0), vistos.max(0)
        meio, lado = (lo + hi) / 2, float((hi - lo).max()) * 1.3
        caixa = (*(meio - lado / 2), *(meio + lado / 2))
        folha(rotulo, quadros, k, caixa, como_a_camera_viu(cl.para_rotacoes(v), o["giro_camera"]),
              1 if len(quadros) < 30 else 3).save(folhas / f"{rotulo}.png")
        chave[rotulo] = {"t": round(t, 3), "quadro": k, "motivo": instantes[t], "plantado": plantado}
    (pasta / "_interno" / "chave.json").write_text(json.dumps({"clipe": clipe["nome"], "folhas": chave}, ensure_ascii=False, indent=1),
                                                   encoding="utf-8")
    return chave


# ---------------------------------------------------------------- veredito

def _sinal(angulo, parte, giro):
    """O agente diz tomba e gira pelo lado da IMAGEM; no clipe é o lado do personagem."""
    return float(np.sign(np.cos(np.radians(giro))) or 1) if parte in ("tronco", "cabeca") and angulo != "inclina" else 1.0


def conferir_veredito(chave, veredito):
    erros = [f"falta a folha {r}" for r in chave if r not in veredito]
    for r, v in veredito.items():
        if r not in chave:
            continue
        erros += [f"folha {r}: falta '{p}'" for p in PARTES if p not in v]
        for p, x in v.items():
            if p not in PARTES:
                erros.append(f"folha {r}: '{p}' não existe; use {', '.join(PARTES)}")
            elif isinstance(x, dict):
                erros += [f"folha {r}, {p}: '{a}' não serve; use {', '.join(PARTES[p][0])}" for a in x if a not in PARTES[p][0]]
            elif x not in ("certo", "nao_da"):
                erros.append(f"folha {r}, {p}: '{x}' não serve; use certo, nao_da ou {{ângulo: graus}}")
    return erros


def apurar(chave, veredito, clipe):
    """(relato, clipe revisado ou None). Sem erros plantados achados, nenhuma correção é aceita."""
    giro = clipe["origem"]["giro_camera"]
    plantados = [(r, c["plantado"]) for r, c in chave.items() if c["plantado"]]
    achou = [(r, p) for r, p in plantados if isinstance(veredito[r][p["parte"]], dict)]
    desfez = [r for r, p in achou if veredito[r][p["parte"]].get(p["angulo"], 0) * _sinal(p["angulo"], p["parte"], giro) * p["graus"] < 0]
    notas, pontos = {"certo": 0, "errado": 0, "nao_da": 0}, {}
    for r, c in chave.items():
        for parte, x in veredito[r].items():
            fora = (c["plantado"] or {}).get("parte")
            # tronco girado de propósito leva cabeça e braços junto: o que se disser deles ali não vale
            if parte not in PARTES or parte == fora or (fora == "tronco" and not parte.startswith("perna")):
                continue
            notas["errado" if isinstance(x, dict) else x] += 1
            for a, curva in PARTES[parte][0].items():
                g = float(x.get(a, 0)) * _sinal(a, parte, giro) if isinstance(x, dict) else 0.0     # sem ver, não muda
                pontos.setdefault(curva, {})[c["t"]] = g
    n = len(plantados)
    aceito = n > 0 and len(achou) >= MINIMO * n and len(desfez) >= MINIMO * n
    relato = {"clipe": clipe["nome"], "plantados": n, "achados": len(achou), "com_o_lado_certo": len(desfez),
              "aceito": bool(aceito), "notas": notas, "leitura": veredito.get("leitura"),
              "correcoes": {f"{j}.{a}": {str(t): round(g) for t, g in sorted(p.items()) if g} for (j, a), p in pontos.items()
                            if any(p.values())}}
    if not aceito or not relato["correcoes"]:
        return relato, None
    novo = json.loads(json.dumps(clipe))
    novo["nome"] += "_revisado"
    for (j, a), p in pontos.items():
        if not any(p.values()):
            continue
        ts = sorted(p)
        lim = cl.LIMITES[j.split("_")[0]][a]
        for pose in novo["poses"]:
            soma = float(np.interp(pose["t"], ts, [p[t] for t in ts], period=clipe["duracao_s"] if clipe["ciclo"] else None))
            valor = int(round(np.clip(pose.get(j, {}).get(a, 0) + soma, *lim)))
            pose.setdefault(j, {})[a] = valor
    novo["fonte"] = clipe.get("fonte", "") + " · corrigido pelo veredito de um agente (estimativa, não medida)"
    return relato, novo


def em_texto(r):
    linhas = [f"{r['clipe']}: o agente achou {r['achados']} de {r['plantados']} erros plantados e soube desfazer {r['com_o_lado_certo']}",
              f"  partes julgadas: {r['notas']['certo']} certas, {r['notas']['errado']} erradas, {r['notas']['nao_da']} sem como ver"]
    if r["leitura"]:
        linhas.append(f"  o que o movimento parece, sem ver o nome: {r['leitura']}")
    if not r["aceito"]:
        linhas.append("  NÃO ACEITO: quem não acha erro conhecido não serve para corrigir. Nada foi mudado")
    linhas += [f"  {c}: " + ", ".join(f"{g:+d}° em {t} s" for t, g in p.items()) for c, p in r["correcoes"].items()]
    return "\n".join(linhas)
