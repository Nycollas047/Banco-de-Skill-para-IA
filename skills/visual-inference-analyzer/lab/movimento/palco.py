"""O palco: o personagem sobre um chão de verdade, com régua, sombra, marca de contato e a física conferida. EXPERIMENTAL.

    poses (clipe ou .glb) ─► altura de cada sola, centro de massa ─► o que toca, o que flutua, o que afunda, com que gravidade cai
                                                                 └► vídeo: piso de 50 em 50 cm, parede com régua, sombra que some no ar

Sem isto uma animação errada passa por boa: num fundo vazio não se vê pé flutuando nem pulo de astronauta.

O que é medido aqui é a ANIMAÇÃO, não a pessoa filmada. O centro de massa usa as frações de massa de tabela (Winter), iguais para todo mundo.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import clipe as cl
import corpo3d as c3
import malha
import mao3d
import saida

G = 9.81
TOCA, AFUNDA = 0.012, -0.015            # m: até aqui a sola encosta; abaixo disto ela entrou no chão
VOO = 0.10                              # s: menos que isto sem tocar é tremor, não voo
# segmento: (fração da massa, osso de cima, osso de baixo, onde fica o centro entre os dois)
MASSAS = [(0.081, "head", "head", 0.0), (0.497, "pelvis", "neck_01", 0.5)] + [
    (m, f"{a}_{s}", f"{b}_{s}", u) for s in "lr" for m, a, b, u in ((0.028, "upperarm", "lowerarm", 0.44), (0.016, "lowerarm", "hand", 0.43),
    (0.006, "hand", "middle_01", 0.5), (0.100, "thigh", "calf", 0.43), (0.0465, "calf", "foot", 0.43), (0.0145, "foot", "ball", 0.5))]


class Cena:
    """Poses quadro a quadro e o que elas fazem com o chão (y = 0). `anda` = m/s do chão sob um ciclo que anda no lugar."""

    def __init__(self, c, poses, fps, anda=0.0, rostos=None):
        self.c, self.fps, self.anda, self.rostos = c, fps, anda, rostos
        self.R, self.T = (np.array([p[i] for p in poses]) for i in (0, 1))
        N = c3.N
        self.massa = sum(m * (self.T[:, N[a]] * (1 - u) + self.T[:, N[b]] * u) for m, a, b, u in MASSAS) / sum(m for m, *_ in MASSAS)
        self.massa[:, 1] += 0.10 * sum(m for m, a, *_ in MASSAS if a == "head")      # a massa da cabeça fica acima da junta dela
        lado = {s: np.nonzero(c.pesos[:, [N[f"foot_{s}"], N[f"ball_{s}"]]].sum(1) > 0.5)[0] for s in "lr"}
        self.sola = np.zeros((len(self.R), 2))                                  # altura do ponto mais baixo de cada pé
        self.onde = np.zeros((len(self.R), 2, 3))
        for k in range(len(self.R)):
            for i, s in enumerate("lr"):
                v = c._pele(self.R[k], self.T[k], c.v[lado[s]], c.pesos[lado[s]])
                j = int(v[:, 1].argmin())
                self.sola[k, i], self.onde[k, i] = v[j, 1], v[j]

    @classmethod
    def de_clipes(cls, c, clipes, fps=30, voltas=1):
        t = np.arange(max(2, int(round(c3.duracao(clipes) * fps * voltas)))) / fps
        v = c3.juntar(clipes, t)
        return cls(c, [c.posar(x) for x in v], fps, clipes["corpo"].get("velocidade_m_s", 0.0) * c.perna / 0.75 if clipes["corpo"]["ciclo"] else 0.0, v)

    def voos(self):
        """[(primeiro, último quadro)] em que nenhum pé toca."""
        ar = np.concatenate(([0], (self.sola.min(1) > TOCA).astype(int), [0]))
        p = np.flatnonzero(np.diff(ar))
        return [(a, b - 1) for a, b in zip(p[::2], p[1::2]) if (b - a) / self.fps >= VOO]

    def fisica(self):
        """Relatório: contato, afundamento, flutuação e a gravidade com que o corpo cai em cada voo."""
        baixo, voos, ruim = self.sola.min(1), [], []
        for a, b in self.voos():
            k = np.arange(a, b + 1)
            t = k / self.fps
            x = np.polyfit(t - t.mean(), self.massa[k, 1], 2) if len(k) >= 4 else (0, 0, 0)
            g, subiu = -2 * x[0], float(self.sola[k].min(1).max())
            inteiro = a > 0 and b < len(baixo) - 1
            voos.append({"de_s": round(a / self.fps, 2), "dura_s": round(len(k) / self.fps, 2), "pe_sobe_cm": round(100 * subiu, 1),
                         "queda_m_s2": round(float(g), 1), "parece": "fora do trecho" if not inteiro else "gravidade da Terra" if 0.75 * G < g < 1.25 * G else
                         "flutua: cai devagar demais" if g <= 0.75 * G else "cai rápido demais"})
            if inteiro and not 0.75 * G < g < 1.25 * G:
                ruim.append(f"voo em {a / self.fps:.2f} s: queda de {g:.1f} m/s², e a da Terra é {G}")
        if baixo.min() < AFUNDA:
            ruim.append(f"o pé entra {-100 * baixo.min():.1f} cm no chão em {int((baixo < AFUNDA).sum())} quadro(s)")
        no_voo = np.zeros(len(baixo), bool)
        for a, b in self.voos():
            no_voo[a:b + 1] = True
        solto = (baixo > TOCA) & ~no_voo
        if solto.any():
            ruim.append(f"{int(solto.sum())} quadro(s) soltos do chão sem ser pulo")
        desl = []
        for i in (0, 1):                                                        # pé que encosta e continua andando sobre o chão
            toca = self.sola[:, i] < TOCA
            x = self.T[:, c3.N["ball_" + "lr"[i]]][:, [0, 2]] + (0, self.anda) * (np.arange(len(toca)) / self.fps)[:, None]
            d = np.linalg.norm(np.diff(x, axis=0), axis=1)[toca[1:] & toca[:-1]]
            if len(d):
                desl.append(float(d.mean() * self.fps))
        return {"quadros": len(baixo), "toca_o_chao": f"{np.mean(baixo < TOCA):.0%}", "afunda_cm": round(float(max(0, -100 * baixo.min())), 1), "voos": voos,
                "pe_apoiado_desliza_cm_s": round(100 * float(np.mean(desl)), 1) if desl else None, "problemas": ruim}

    # ------------------------------------------------------------ desenho

    def quadro(self, k, virado=-60.0, tamanho=(720, 720), titulo=""):
        """Um quadro do palco. `virado` = para onde o personagem olha (0 para a câmera, 90 para a direita da tela)."""
        c, (w, h) = self.c, tamanho
        v = c.v
        if self.rostos is not None:
            p_ = c3.pesos_das_formas(self.rostos[k])
            v = v + sum((p_[n] * d for n, d in c.formas if p_[n]), np.zeros_like(v))
        v = c._pele(self.R[k], self.T[k], v, c.pesos)
        g = malha.girar_em((0, 1.0, 0), np.radians(virado))
        olho, f, desce = np.array((0.0, 1.35, 4.6)), 1.3 * min(w, h), np.radians(6.0)
        cam = np.array([[1, 0, 0], [0, -np.cos(desce), -np.sin(desce)], [0, np.sin(desce), -np.cos(desce)]])
        ver = lambda x: (np.asarray(x, float) - olho) @ cam.T
        tela = lambda q: q[..., :2] / np.maximum(q[..., 2:], 0.05) * f + (w / 2, h * 0.32)
        im = Image.new("RGB", tamanho, (58, 64, 74))
        d = ImageDraw.Draw(im)
        fundo = -2.0
        poli = lambda pts, cor: d.polygon([tuple(q) for q in tela(ver(pts))], fill=cor)
        reta = lambda a, b, cor, l=1: d.line([tuple(q) for q in tela(ver([a, b]))], fill=cor, width=l)
        poli([(-6, 0, fundo), (6, 0, fundo), (6, 0, 3.6), (-6, 0, 3.6)], (92, 96, 102))
        corre = g @ (0, 0, -1.0) * self.anda * k / self.fps                      # o chão passa por baixo de quem anda no lugar
        for x in np.arange(-6, 6.01, 0.5) + corre[0] % 0.5:
            reta((x, 0, fundo), (x, 0, 3.6), (118, 123, 130))
        for z in np.arange(fundo, 3.6, 0.5) + corre[2] % 0.5:
            if z <= 3.6:
                reta((-6, 0, z), (6, 0, z), (118, 123, 130))
        fonte = saida.fonte(max(11, h // 52))
        for y in np.arange(0.5, 2.6, 0.5):
            reta((-6, y, fundo), (6, y, fundo), (78, 85, 97), 1)
            q = tela(ver((-1.55, y, fundo)))
            d.text((q[0], q[1]), f"{y:.1f} m".replace(".", ","), fill=(150, 158, 170), font=fonte, anchor="lb")
        reta((-6, 0, fundo), (6, 0, fundo), (150, 156, 166), 2)
        # sombra: escura e pequena com o pé no chão, clara e larga no ar
        sombra = Image.new("L", tamanho, 0)
        ds = ImageDraw.Draw(sombra)
        for i, s in enumerate("lr"):
            m = (self.T[k, c3.N[f"foot_{s}"]] + self.T[k, c3.N[f"ball_{s}"]]) / 2
            u, alto = self.R[k, c3.N[f"foot_{s}"]] @ (0, 0, 1.0), max(0.0, self.sola[k, i])
            u = np.array((u[0], 0, u[2])) / max(np.hypot(u[0], u[2]), 1e-6)
            e, a = np.array((u[2], 0, -u[0])), np.linspace(0, 2 * np.pi, 28)
            r = 1 + 2.2 * alto
            pts = np.array((m[0], 0, m[2])) + np.cos(a)[:, None] * u * 0.15 * r + np.sin(a)[:, None] * e * 0.07 * r
            ds.polygon([tuple(q) for q in tela(ver(pts @ g.T))], fill=int(150 * np.exp(-alto * 5)))
        im.paste((20, 22, 26), (0, 0), sombra)
        q = ver(v @ g.T)
        lista = [(m, x) for l in c.pecas.values() for m, x in l]
        tri = np.vstack([mao3d.triangulos(x) for _, x in lista])
        cor = np.vstack([np.repeat(np.array(c.cores[m], float)[None], len(mao3d.triangulos(x)), 0) for m, x in lista])
        t2 = tela(q)
        a, b, e = (t2[tri[:, i]] for i in range(3))
        vira = (b[:, 0] - a[:, 0]) * (e[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (e[:, 0] - a[:, 0]) < 0
        tri, cor = tri[vira], cor[vira]
        _, n, dono = mao3d.rasterizar(t2, q[:, 2] * f, mao3d.normais(q, np.vstack([x for _, x in lista])), tri, tamanho)
        A, m = np.asarray(im).astype(float).copy(), dono >= 0
        luz = np.clip(n[m] @ (np.array((-0.45, -0.65, -0.6)) / 0.994), 0, 1)
        A[m] = cor[dono[m]] * (0.42 + 0.62 * luz)[:, None]
        im = Image.fromarray(np.clip(A, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        for i in (0, 1):                                                         # marca em cada pé: toca, no ar, dentro do chão
            x = self.onde[k, i] @ g.T
            alto = self.sola[k, i]
            cor = (80, 220, 120) if AFUNDA <= alto < TOCA else (245, 90, 80) if alto < AFUNDA else (250, 205, 70)
            p = tela(ver((x[0], 0, x[2])))
            if alto >= TOCA:
                d.line([tuple(p), tuple(tela(ver(x)))], fill=cor, width=2)
            d.ellipse((p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4), fill=cor)
        voo = next(((a, b) for a, b in self.voos() if a <= k <= b), None)
        texto = f"no ar: {100 * self.sola[k].min():.0f} cm" if voo else "no chão" if self.sola[k].min() < TOCA else f"solto: {100 * self.sola[k].min():.0f} cm"
        d.text((14, h - 14), texto, fill=(250, 205, 70) if voo else (80, 220, 120) if texto == "no chão" else (245, 90, 80), font=saida.fonte(h // 34, True), anchor="lb")
        if titulo:
            d.text((14, 12), titulo, fill=(240, 242, 246), font=saida.fonte(h // 38, True))
        return im

    def rastro(self, k, tamanho=(720, 150)):
        """Altura do centro de massa e da sola ao longo do tempo; nos voos, a parábola da gravidade de verdade por cima."""
        w, h = tamanho
        im = Image.new("RGB", tamanho, (28, 31, 38))
        d, f = ImageDraw.Draw(im), saida.fonte(13)
        n, y = len(self.R), np.column_stack((self.massa[:, 1], self.sola.min(1)))
        teto = max(1.35, float(y.max()) * 1.08)
        px = lambda i, v: (44 + i * (w - 58) / max(n - 1, 1), h - 22 - v / teto * (h - 40))
        d.line([px(0, 0), px(n - 1, 0)], fill=(120, 126, 136))
        for v, nome in ((0, "chão"), (1, "1 m")):
            d.text((6, px(0, v)[1]), nome, fill=(150, 158, 170), font=f, anchor="lm")
        for a, b in self.voos():
            d.rectangle((px(a, 0)[0], 16, px(b, 0)[0], h - 22), fill=(52, 50, 38))
            t = (np.arange(a, b + 1) - (a + b) / 2) / self.fps
            m, r = self.massa[a:b + 1, 1], np.column_stack((np.ones_like(t), t))
            z = r @ np.linalg.lstsq(r, m + G / 2 * t ** 2, rcond=None)[0] - G / 2 * t ** 2
            d.line([px(i, v) for i, v in zip(range(a, b + 1), z)], fill=(250, 205, 70), width=6)
        for j, cor in ((0, (110, 180, 255)), (1, (80, 220, 120))):
            d.line([px(i, v) for i, v in enumerate(y[:, j])], fill=cor, width=2)
        d.line([px(k, 0), px(k, teto)], fill=(235, 238, 244))
        d.text((w - 12, h - 4), "azul: centro de massa · verde: sola · amarelo: queda com gravidade da Terra", fill=(150, 158, 170), font=f, anchor="rb")
        return im

    def gravar(self, destino, virado=-60.0, titulo=""):
        def pinta(k):
            im = Image.new("RGB", (720, 870))
            im.paste(self.quadro(k, virado, titulo=titulo), (0, 0))
            im.paste(self.rastro(k), (0, 720))
            return im
        saida.gravar_video(destino, pinta, len(self.R), self.fps)
        return Path(destino)


def assentar(c, clipe, fps=60, forcar=False):
    """(clipe, [o que mudou]): pé apoiado fica num ponto só, e no voo o centro de massa cai a 9,81 m/s².

    Mexe só no quadril (`sobe` e `frente`); nenhum ângulo muda. Voo com queda muito longe da gravidade só é corrigido com `forcar`: pode ser câmera
    lenta ou estilo, e quem decide é a pessoa. O tempo no ar é mantido, e a altura se ajusta a ele."""
    if clipe["ciclo"]:
        return clipe, ["ciclo que anda no lugar: use o acabamento (`acabar`), que prende o pé contra o chão que corre"]
    t = np.arange(int(round(clipe["duracao_s"] * fps)) + 1) / fps
    v = c3.juntar({"corpo": clipe}, t)
    sobe, frente, feito = cl.COLUNA["quadril", "sobe"], cl.COLUNA["quadril", "frente"], []
    antes = Cena(c, [c.posar(x) for x in v], fps)
    f0, voos = antes.fisica(), antes.voos()
    for passada in range(2):
        cena = antes if not passada else Cena(c, [c.posar(x) for x in v], fps)
        for (a, b), q in zip(voos, f0["voos"]):
            if a == 0 or b == len(t) - 1 or not (forcar or 0.5 * G < q["queda_m_s2"] < 1.6 * G):
                continue
            a, b = a - 1, b + 1                                                  # do último toque ao primeiro
            k, m = np.arange(a, b + 1), cena.massa[:, 1]
            s = (k - a) / fps
            quer = np.interp(k, (a, b), m[[a, b]]) + G / 2 * s * ((b - a) / fps - s)
            v[k, sobe] = np.clip(v[k, sobe] + (quer - m[k]) / c.perna, 0, 2)
        toca = cena.sola < TOCA
        pe = np.stack([cena.T[:, c3.N[f"ball_{s}"], 2] for s in "lr"], 1)
        erro, peso = np.zeros(len(t)), np.zeros(len(t))
        for i in (0, 1):
            p = np.flatnonzero(np.diff(np.concatenate(([0], toca[:, i].astype(int), [0]))))
            for a, b in zip(p[::2], p[1::2]):
                erro[a:b] += np.median(pe[a:b, i]) - pe[a:b, i]
                peso[a:b] += 1
        com = np.flatnonzero(peso)
        if len(com):
            v[:, frente] += np.interp(np.arange(len(t)), com, erro[com] / peso[com]) / c.perna
    v = np.clip(v, *np.array([cl.LIMITES[j.split("_")[0]][a] for j, a in cl.CURVAS]).T)
    poses, _ = cl.poses_chave(v, fps, False)
    poses = [{**p, "t": min(p["t"], clipe["duracao_s"])} for p in poses if p["t"] <= clipe["duracao_s"] + 0.5 / fps]
    novo = {**clipe, "poses": poses}
    f1 = Cena.de_clipes(c, {"corpo": novo}, fps).fisica()
    for q in f0["voos"]:
        perto = min(f1["voos"], key=lambda r: abs(r["de_s"] - q["de_s"]), default=None)
        if perto and abs(perto["queda_m_s2"] - q["queda_m_s2"]) > 0.2:
            feito.append(f"voo em {q['de_s']} s: queda de {q['queda_m_s2']} para {perto['queda_m_s2']} m/s²")
    if f0["pe_apoiado_desliza_cm_s"] and f1["pe_apoiado_desliza_cm_s"] is not None:
        feito.append(f"pé apoiado deslizava {f0['pe_apoiado_desliza_cm_s']} cm/s; agora {f1['pe_apoiado_desliza_cm_s']}")
    novo["avisos"] = [*clipe.get("avisos", []), *(f"palco: {x}" for x in feito)]
    return novo, feito + [f"continua errado: {p}" for p in f1["problemas"]]


def de_glb(c, caminho, nome):
    """Cena de um .glb NOSSO (mesmo esqueleto), para ver o que o `acabar` fez."""
    import acabamento
    a = acabamento.Animacao(caminho, nome)
    nomes = [n.get("name") for n in a.g["nodes"]][:len(c3.OSSOS)]
    if nomes != c3.OSSOS:
        raise SystemExit("o palco só abre .glb com o nosso esqueleto (feito por corpo3d)")
    R, T = a.mundo()
    n = len(c3.OSSOS)
    return Cena(c, list(zip(acabamento._rot(R[:, :n]), T[:, :n])), acabamento.FPS)


def relatorio(cena):
    return json.dumps(cena.fisica(), ensure_ascii=False, indent=1)
