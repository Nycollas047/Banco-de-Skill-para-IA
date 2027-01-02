"""O personagem inteiro em 3D: corpo, rosto e mãos da mesma malha humana (MakeHuman/MPFB, CC0), separados ou juntos. EXPERIMENTAL.

    clipe do corpo ─┐
    clipe do rosto ─┼─► curvas ─► um esqueleto só ─► partes pedidas ─► .glb (ossos, pele, formas do rosto, animação)
    clipe das mãos ─┘

Todo arquivo leva o MESMO esqueleto, com os mesmos nomes de osso; muda só a pele que vai junto. Por isso o `rosto.glb` de hoje encaixa no
`corpo.glb` de ontem, e a emenda não aparece (os vértices da borda são os mesmos, com o mesmo peso e a mesma luz).
Eixos do arquivo: metros, Y para cima, o personagem olha para +Z, a esquerda DELE é +X.

O que o clipe não traz e este arquivo completa: o giro do tornozelo (a sola procura o chão, dentro do limite do corpo), a divisão do giro do
tronco entre as três vértebras e a subida da clavícula com o braço.
"""
import functools
import json
from pathlib import Path

import numpy as np
from PIL import Image

import clipe as cl
import face3d
import glb
import malha
import mao3d
import maos
import medidas as md
import saida

PARTES = ("corpo", "rosto", "maos")
PAI = {"Root": None, "pelvis": "Root", "spine_01": "pelvis", "spine_02": "spine_01", "spine_03": "spine_02", "neck_01": "spine_03", "head": "neck_01",
       "eye_l": "head", "eye_r": "head"}
for _s in "lr":
    PAI.update({f"clavicle_{_s}": "spine_03", f"upperarm_{_s}": f"clavicle_{_s}", f"lowerarm_{_s}": f"upperarm_{_s}", f"hand_{_s}": f"lowerarm_{_s}",
                **{f"{d}_0{i}_{_s}": f"{d}_0{i - 1}_{_s}" if i > 1 else f"hand_{_s}" for d in mao3d.DEDOS for i in (1, 2, 3)},
                f"thigh_{_s}": "pelvis", f"calf_{_s}": f"thigh_{_s}", f"foot_{_s}": f"calf_{_s}", f"ball_{_s}": f"foot_{_s}"})
OSSOS = list(PAI)
N = {n: i for i, n in enumerate(OSSOS)}
LADO = {"d": "r", "e": "l"}
VIRA = np.diag((-1.0, 1.0, -1.0))                 # boneco de blocos (olha para -Z) ↔ esta malha (olha para +Z)
GOLA = (0.3, 0.5)                                 # onde o rosto se separa do corpo (fração do pescoço) e quanto a gola desce na frente
LABIOS = (0.0, 6.6, 1.3, 0.26, 0.1)             # na malha, em decímetros: centro x e y, z mínimo, meia largura e meia altura
BAIXO = np.array((0, -1.0, 0))
RELAXADA = {"polegar": 0.15, "indicador": 0.18, "medio": 0.22, "anelar": 0.26, "mindinho": 0.3}
TORNOZELO = (-45.0, 20.0)                         # graus: ponta do pé para baixo, para cima
CLAVICULA = 1 / 3                                 # de cada 3° de braço erguido, 1° é da cintura do ombro (ritmo escapuloumeral)
CORES = {"pele": (206, 176, 156), "labio": (184, 122, 112), "sobrancelha": (104, 78, 64), "roupa": (104, 128, 158), "olho": (232, 230, 226), "dente": (226, 220, 206), "lingua": (150, 70, 74)}


def formas_do_rosto():
    """[(nome, [(curva, sinal)], {forma: quanto})]: cada uma vira uma forma (shape key) do arquivo."""
    sai = []
    for (j, a), (mais, menos) in face3d.RECEITA.items():
        sai.append((f"{j}_{a}", (j, a), 1, mais))
        if menos:
            sai.append((f"{j}_{a}_menos", (j, a), -1, menos))
    return sai


def pesos_das_formas(curvas):
    """{nome da forma: valor} de um instante. Piscar os dois olhos e fechar um só usam as mesmas formas: vale a maior."""
    c = cl.rosto_de(curvas)
    fecha = c.get(("olhos", "fecha"), 0.0)
    for l in "de":
        c[f"olho_{l}", "fecha"] = max(fecha, c.get((f"olho_{l}", "fecha"), 0.0))
    return {nome: max(0.0, s * c.get(curva, 0.0)) for nome, curva, s, _ in formas_do_rosto()}


def borda_lisa(v, faces, ponto, normal, eixo, onde):
    """[face] acima do plano, com os vértices da fronteira trazidos ao longo do `eixo` até ele: a emenda sai reta, e não em dentes de serra."""
    acima = (v[faces].mean(1) - ponto) @ normal > 0
    fronteira = np.intersect1d(np.unique(faces[onde & acima]), np.unique(faces[onde & ~acima]))
    v[fronteira] -= ((v[fronteira] - ponto) @ normal / (eixo @ normal))[:, None] * eixo
    return acima


class Corpo3D:
    """`v` (V, 3) em metros no descanso; `pesos` (V, ossos); `juntas` (ossos, 3); `pecas` = {parte: [(material, quads)]}."""

    def __init__(self, pasta):
        pasta = Path(pasta)
        falta = [n for n in ("base.obj", "rig.game_engine.json", "weights.game_engine.json") if not (pasta / n).is_file()]
        if falta:
            raise SystemExit(f"Falta a malha em {pasta} ({', '.join(falta)}). Rode: python obter_modelos.py {pasta}")
        self._pasta = str(pasta)
        rosto, (v, corpo, cubos, pesos) = face3d.Rosto3D(pasta), mao3d._dados(str(pasta))
        V, v = len(v), v.copy()
        olhos = {s: q for s, (_, q) in zip("lr", rosto.quads[1:3])}
        v[np.unique(np.vstack((corpo, *olhos.values())))] = malha.Molde(pasta).v * (1.0, -1.0, -1.0)      # o mesmo manequim neutro de malha.py
        rig = json.loads((pasta / "rig.game_engine.json").read_text(encoding="utf-8"))
        rig = rig.get("bones", rig)
        junta = np.array([cubos.get(rig[n]["head"].get("cube_name"), np.zeros(3)) if n in rig else rosto.centro_olho[n[-1]] for n in OSSOS])

        W = np.zeros((V, len(OSSOS)))
        for n, lista in pesos.items():
            for k, x in lista:
                W[int(k), N.get(n, N["pelvis"])] += x
        so = lambda n: np.eye(len(OSSOS))[N[n]]
        for _, q in rosto.quads[3:]:                                     # dentes e língua vão com a cabeça
            W[np.unique(q)] = so("head")
        anel = {}                                                        # íris e pupila: discos presos ao osso do olho
        for s, q in olhos.items():
            W[np.unique(q)] = so(f"eye_{s}")
            for pts, cor in rosto._iris(s, (0.0, 0.0)):
                anel.setdefault(cor, []).append(np.arange(len(v) + 3, len(v) - 1, -1))      # a face olha para fora
                v, W = np.vstack((v, pts)), np.vstack((W, np.repeat(so(f"eye_{s}")[None], 4, 0)))
        W[W.sum(1) == 0, N["pelvis"]] = 1
        W /= W.sum(1, keepdims=True)
        quem, quanto = glb.maiores_pesos(W)                              # quatro ossos por vértice, como no arquivo: o que se vê aqui é o que ele traz
        W = np.zeros_like(W)
        np.add.at(W, (np.arange(len(W))[:, None], quem), quanto)

        soma = lambda nomes: W[:, [N[n] for n in nomes]].sum(1)
        pescoco, cabeca = junta[N["neck_01"]], junta[N["head"]]
        e_mao = np.zeros(len(corpo), bool)
        for s in "lr":                                                   # a manga acaba no punho; a gola, no meio do pescoço e mais baixa na frente
            eixo = md.unit(junta[N[f"hand_{s}"]] - junta[N[f"lowerarm_{s}"]])
            membro = soma([n for n in OSSOS if n.endswith(f"_{s}") and n.startswith(("lowerarm", "hand", *mao3d.DEDOS))])[corpo].mean(1) > 0.5
            e_mao |= membro & borda_lisa(v, corpo, junta[N[f"hand_{s}"]] - 0.15 * eixo, eixo, eixo, membro)
        eixo = md.unit(cabeca - pescoco)
        perto_do_pescoco = (np.abs(v[corpo][:, :, 0].mean(1)) < 1.1) & ~e_mao
        e_rosto = perto_do_pescoco & borda_lisa(v, corpo, pescoco + GOLA[0] * (cabeca - pescoco), md.unit(eixo + (0, 0, GOLA[1])), eixo, perto_do_pescoco)
        perto = lambda alvo: ((rosto.cor[corpo].mean(1) - face3d.PELE) @ (alvo - face3d.PELE)) / np.sum((alvo - face3d.PELE) ** 2)
        pelo = e_rosto & (perto(face3d.SOBRANCELHA) > 0.3) & (v[corpo][:, :, 1].mean(1) > rosto.centro_olho["l"][1])
        meio = v[corpo].mean(1)
        labio = e_rosto & (meio[:, 2] > LABIOS[2]) & ((meio[:, 0] / LABIOS[3]) ** 2 + ((meio[:, 1] - LABIOS[1]) / LABIOS[4]) ** 2 < 1)
        self.pecas = {"corpo": [("roupa", corpo[~e_mao & ~e_rosto])], "maos": [("pele", corpo[e_mao])],
                      "rosto": [("pele", corpo[e_rosto & ~pelo & ~labio]), ("labio", corpo[labio]), ("sobrancelha", corpo[pelo]),
                                ("olho", np.vstack(list(olhos.values()))), ("dente", np.vstack([q for t, q in rosto.quads if t == "dente"])),
                                ("lingua", rosto.quads[-1][1]), *((f"iris_{i}", np.array(q)) for i, q in enumerate(anel.values()))]}
        self.cores = {**CORES, **{f"iris_{i}": c for i, c in enumerate(anel)}}
        cru, faces_corpo = v[:V], corpo

        chao = v[np.unique(faces_corpo), 1].min()
        para = lambda p: (p - (0, chao, 0)) / 10                       # decímetros → metros, pé no chão
        self.v, self.juntas, self.pesos = para(v), para(junta), W
        self.juntas[N["Root"]] = 0
        self.formas = []
        for nome, _, _, receita in formas_do_rosto():
            d = np.zeros_like(self.v)
            d[:len(cru)] = sum(k * rosto.formas[f] for f, k in receita.items()) / 10
            self.formas.append((nome, d))
        self.altura = float(np.ptp(self.v[np.unique(faces_corpo), 1]))
        self.sola = np.nonzero(soma(["foot_l", "foot_r", "ball_l", "ball_r"])[:len(cru)] > 0.5)[0]
        self.perna = float(np.mean([self.juntas[N[f"thigh_{s}"], 1] for s in "lr"]))
        self._descanso()

    def _descanso(self):
        """O giro que leva cada osso da pose da malha (braços meio abertos) à pose zero do clipe: braço e perna para baixo, palma para a coxa."""
        j = lambda n: self.juntas[N[n]]
        self.A, self.eixos_da_mao, self.dedos = {n: np.eye(3) for n in OSSOS}, {}, {}
        for l, s in LADO.items():
            braco = malha.giro_minimo(j(f"lowerarm_{s}") - j(f"upperarm_{s}"), BAIXO)
            self.A[f"upperarm_{s}"] = braco
            self.A[f"lowerarm_{s}"] = malha.giro_minimo(braco @ (j(f"hand_{s}") - j(f"lowerarm_{s}")), BAIXO) @ braco
            E = mao3d.carregar(l, self._pasta).eixos
            zero = np.column_stack(((0, 0, 1.0), BAIXO, (1.0 if l == "d" else -1.0, 0, 0)))       # polegar à frente, dedos para baixo, palma para a coxa
            self.eixos_da_mao[l], self.A[f"hand_{s}"] = E, zero @ E.T
            perna = malha.giro_minimo(j(f"foot_{s}") - j(f"thigh_{s}"), BAIXO)
            self.A[f"thigh_{s}"] = self.A[f"calf_{s}"] = perna

    def rotacoes(self, curvas):
        """(ossos, 3, 3): quanto cada osso gira no mundo em relação ao descanso da malha."""
        bloco = {n: VIRA @ r @ VIRA for n, r in cl.para_rotacoes(curvas)[0].items()}
        g = lambda junta: {a: float(curvas[cl.COLUNA[junta, a]]) for a in cl.LIMITES[junta.split("_")[0]]}
        R = {n: np.eye(3) for n in OSSOS}
        tronco, cabeca = bloco["corpo"], bloco["cabeca"]
        for i, n in enumerate(("spine_01", "spine_02", "spine_03")):
            R[n] = parte_do_giro(tronco, (i + 1) / 3)
        R["neck_01"] = tronco @ parte_do_giro(tronco.T @ cabeca, 0.5)
        R["head"] = cabeca
        olhar = g("olhos")
        a, b = np.radians((olhar["lado"] * face3d.OLHO_MAX[0], -olhar["alto"] * face3d.OLHO_MAX[1]))
        R["eye_l"] = R["eye_r"] = cabeca @ malha.girar_em((0, 1.0, 0), a) @ malha.girar_em((1.0, 0, 0), b)
        for l, s in LADO.items():
            braco = bloco[f"braco_{l}"]
            sobe = tronco.T @ braco @ BAIXO                              # para onde o braço aponta, visto pelo tronco
            na_malha = self.A[f"upperarm_{s}"].T @ BAIXO                 # na malha o braço já está meio aberto: dali a clavícula sobe ou desce
            passa = CLAVICULA * (np.arccos(np.clip(-sobe[1], -1, 1)) - np.arccos(np.clip(-na_malha[1], -1, 1)))
            fora = 1.0 if l == "e" else -1.0
            R[f"clavicle_{s}"] = tronco @ malha.girar_em((0, 0, 1.0), fora * passa)
            R[f"upperarm_{s}"] = braco @ self.A[f"upperarm_{s}"]
            R[f"lowerarm_{s}"] = bloco[f"antebraco_{l}"] @ self.A[f"lowerarm_{s}"]
            E, A = self.eixos_da_mao[l], self.A[f"hand_{s}"]
            mao = bloco[f"antebraco_{l}"] @ A @ E @ maos.eixos_do_punho(g(f"punho_{l}")) @ E.T
            R[f"hand_{s}"] = mao
            dedos = mao3d.carregar(l, self._pasta).rotacoes(curvas)
            for d, nome in enumerate(mao3d.DEDOS):
                for i in range(3):
                    R[f"{nome}_0{i + 1}_{s}"] = mao @ E @ dedos[1 + 3 * d + i] @ E.T
            for n, o in (("thigh", "coxa"), ("calf", "canela")):
                R[f"{n}_{s}"] = bloco[f"{o}_{l}"] @ self.A[f"{n}_{s}"]
            R[f"foot_{s}"] = tornozelo(bloco[f"canela_{l}"]) @ malha.girar_em((1.0, 0, 0), -np.radians(curvas[cl.COLUNA[f"pe_{l}", "ponta"]]))
            z = R[f"foot_{s}"] @ (0, 0, 1.0)                              # calcanhar no alto com a ponta empurrando o chão: os dedos dobram e ficam planos
            sobe = -np.degrees(np.arctan2(z[1], np.hypot(z[0], z[2])))
            empurra = np.clip((65 - curvas[cl.COLUNA[f"joelho_{l}", "dobra"]]) / 20, 0, 1) if curvas[cl.COLUNA[f"pe_{l}", "ponta"]] < -2 else 0
            R[f"ball_{s}"] = R[f"foot_{s}"] @ malha.girar_em((1.0, 0, 0), -np.radians(np.clip(sobe, 0, 50) * empurra))
        return np.array([R[n] for n in OSSOS])

    def posar(self, curvas):
        """(rotações, posições dos ossos): com a sola mais baixa no chão, mais o que o quadril do clipe sobe ou anda."""
        R = self.rotacoes(curvas)
        T = np.zeros_like(self.juntas)
        T[N["pelvis"]] = self.juntas[N["pelvis"]]
        for n, i in N.items():
            if PAI[n] not in (None, "Root"):
                p = N[PAI[n]]
                T[i] = T[p] + R[p] @ (self.juntas[i] - self.juntas[p])
        q = lambda a: float(curvas[cl.COLUNA["quadril", a]])
        sola = self._pele(R, T, self.v[self.sola], self.pesos[self.sola])[:, 1].min()
        T[1:] += np.array((q("lado"), q("sobe"), q("frente"))) * self.perna - (0, sola, 0)
        return R, T

    def _pele(self, R, T, v, pesos):
        sai = np.zeros_like(v)
        for b in range(len(OSSOS)):
            k = np.nonzero(pesos[:, b] > 1e-6)[0]
            if len(k):
                sai[k] += pesos[k, b:b + 1] * ((v[k] - self.juntas[b]) @ R[b].T + T[b])
        return sai

    def deformar(self, curvas):
        """Os vértices na pose, com a expressão do rosto."""
        v, w = self.v.copy(), pesos_das_formas(curvas)
        for nome, d in self.formas:
            if w[nome]:
                v += w[nome] * d
        return self._pele(*self.posar(curvas), v, self.pesos)


def parte_do_giro(R, quanto):
    """Uma fração da rotação R, em volta do mesmo eixo."""
    q = glb.quat(R)
    q = q if q[3] >= 0 else -q
    s = np.linalg.norm(q[:3])
    return np.eye(3) if s < 1e-9 else malha.girar_em(q[:3] / s, 2 * np.arctan2(s, q[3]) * quanto)


def tornozelo(canela):
    """O pé segue a canela no giro e no tombo, e nivela a sola até onde o tornozelo deixa."""
    frente = canela @ (0, 0, 1.0)
    alto = np.degrees(np.arctan2(frente[1], np.hypot(frente[0], frente[2])))    # > 0: a canela foi para a frente do joelho, a ponta sobe
    return canela @ malha.girar_em((1.0, 0, 0), np.radians(np.clip(alto, -TORNOZELO[1], -TORNOZELO[0])))


# ---------------------------------------------------------------- separar e juntar

def juntar(clipes, t):
    """Curvas (len(t), todas): cada parte do corpo vem do seu clipe. `clipes` = {"corpo": clipe, "rosto": clipe ou None, "maos": clipe ou None}.

    Clipe que repete dá a volta; o que não repete segura a última pose. Mão sem clipe fica relaxada, e não esticada."""
    v = cl.avaliar(clipes["corpo"], t)
    for (j, _), i in cl.COLUNA.items():
        parte = "rosto" if j.split("_")[0] in cl.ROSTO else "maos" if j.split("_")[0] in cl.MAOS else None
        if parte and clipes.get(parte):
            v[:, i] = 0
    for parte, grupo in (("rosto", cl.ROSTO), ("maos", cl.MAOS)):
        if clipes.get(parte):
            x = cl.avaliar(clipes[parte], t)
            i = [k for (j, _), k in cl.COLUNA.items() if j.split("_")[0] in grupo]
            v[:, i] = x[:, i]
    for l in set("de") - set(cl.tem_mao(clipes.get("maos") or clipes["corpo"])):
        for a, x in RELAXADA.items():
            v[:, cl.COLUNA[f"mao_{l}", a]] = x
    return v


def duracao(clipes):
    """Segundos da animação junta: ninguém é cortado. Corpo que repete dá voltas inteiras até o gesto mais comprido acabar."""
    corpo = clipes["corpo"]
    longa = max(c["duracao_s"] for c in clipes.values() if c)
    return float(np.ceil(longa / corpo["duracao_s"] - 0.02) * corpo["duracao_s"]) if corpo["ciclo"] else longa


def instantes(clipes, fps):
    dura = duracao(clipes)
    return np.linspace(0, dura, max(2, int(round(dura * fps)) + 1))


# ---------------------------------------------------------------- arquivo

def gravar_glb(c, caminho, partes=PARTES, clipes=None, fps=30):
    """As `partes` pedidas, cada uma um objeto com nome, no esqueleto comum, e a animação se houver `clipes` (ver `juntar`).

    Uma lista [(nome, clipes), ...] põe várias animações no mesmo arquivo, como os motores de jogo esperam."""
    P, todas = glb.Pacote(), np.vstack([q for l in c.pecas.values() for _, q in l])
    luz, (ossos, pesos) = mao3d.normais(c.v, todas), glb.maiores_pesos(c.pesos)        # a normal é a do corpo inteiro: a emenda não aparece
    nos = [{"name": n, "translation": (c.juntas[i] - (c.juntas[N[PAI[n]]] if PAI[n] else 0)).astype(float).tolist(),
            **({"children": f} if (f := [N[x] for x in OSSOS if PAI[x] == n]) else {})} for n, i in N.items()]
    materiais, malhas, nomes = [], [], [n for n, _ in c.formas]
    for parte in partes:
        usa, prims = np.unique(np.vstack([q for _, q in c.pecas[parte]])), []
        novo = np.full(len(c.v), -1)
        novo[usa] = np.arange(len(usa))
        atrib = {"POSITION": P.por(c.v[usa], "VEC3", 5126, 34962, True), "NORMAL": P.por(luz[usa], "VEC3", 5126, 34962),
                 "JOINTS_0": P.por(ossos[usa], "VEC4", 5121, 34962), "WEIGHTS_0": P.por(pesos[usa], "VEC4", 5126, 34962)}
        alvos = [{"POSITION": P.por(d[usa], "VEC3", 5126, 34962, True)} for _, d in c.formas] if parte == "rosto" else []
        for material, q in c.pecas[parte]:
            if material not in materiais:
                materiais.append(material)
            prims.append({"attributes": atrib, "indices": P.por(novo[mao3d.triangulos(q)].ravel(), "SCALAR", 5123, 34963),
                          "material": materiais.index(material), **({"targets": alvos} if alvos else {})})
        malhas.append({"name": parte, "primitives": prims, **({"weights": [0.0] * len(alvos), "extras": {"targetNames": nomes}} if alvos else {})})
        nos.append({"name": parte, "mesh": len(malhas) - 1, "skin": 0})
    cor = lambda m: [*((np.array(c.cores[m]) / 255) ** 2.2).round(4).tolist(), 1]
    g = {"asset": {"version": "2.0", "generator": "VIA Movimento (malha CC0 do MakeHuman)"}, "scene": 0,
         "scenes": [{"nodes": [N["Root"], *range(len(OSSOS), len(nos))]}], "nodes": nos, "meshes": malhas,
         "materials": [{"name": m, "pbrMetallicRoughness": {"baseColorFactor": cor(m), "metallicFactor": 0, "roughnessFactor": 0.3 if m.startswith(("olho", "iris")) else 0.7},
                        "doubleSided": m.startswith("iris")} for m in materiais],
         "skins": [{"joints": list(range(len(OSSOS))), "inverseBindMatrices": P.por(glb.inversas(c.juntas), "MAT4"), "skeleton": N["Root"]}]}
    varias = clipes if isinstance(clipes, list) else [("+".join(dict.fromkeys(x["nome"] for x in clipes.values() if x)), clipes)] if clipes else []
    for titulo, juntos in varias:
        t = instantes(juntos, fps)
        curvas = juntar(juntos, t)
        poses = [c.posar(v) for v in curvas]
        R, T = np.array([r for r, _ in poses]), np.array([x[N["pelvis"]] for _, x in poses])
        tempo, um, canais, amostras = P.por(t, "SCALAR", 5126, None, True), P.por(t[:1], "SCALAR", 5126, None, True), [], []

        def canal(no, caminho_, valores, tipo, parado=False):
            amostras.append({"input": um if parado else tempo, "output": P.por(valores[:1] if parado else valores, tipo), "interpolation": "LINEAR"})
            canais.append({"sampler": len(amostras) - 1, "target": {"node": no, "path": caminho_}})
        for n, i in N.items():
            if n == "Root":
                continue
            local = R[:, N[PAI[n]]].transpose(0, 2, 1) @ R[:, i]
            canal(i, "rotation", glb.quats(local), "VEC4", np.abs(local - local[0]).max() < 1e-6)
        canal(N["pelvis"], "translation", T, "VEC3")
        if "rosto" in partes:
            w = np.array([[pesos_das_formas(v)[n] for n in nomes] for v in curvas])
            canal(len(OSSOS) + list(partes).index("rosto"), "weights", w.reshape(-1, 1), "SCALAR")
        g.setdefault("animations", []).append({"name": titulo, "samplers": amostras, "channels": canais})
    return P.gravar(caminho, g)


# ---------------------------------------------------------------- ver

def desenhar(c, curvas, virado=0.0, tamanho=(420, 560), partes=PARTES, fundo=(24, 26, 32), inclina=0.0, foco=None, lado=None):
    """Imagem do personagem. `virado` = graus que ele gira para a esquerda dele; `foco` = (x, y, z do centro, metros na vertical); `lado` = "r" ou "l" mostra só essa metade."""
    w, h = tamanho
    *meio, alto = foco or (0, 0.5 * c.altura, 0, 1.18 * c.altura)
    k = h / alto
    v = c.deformar(curvas) - meio
    a = np.radians(virado)
    M = malha.girar_em((1.0, 0, 0), np.radians(inclina)) @ malha.girar_em((0, 1.0, 0), a)
    p = v @ M.T * (1, -1, -1)                                            # tela: x direita, y para baixo, z para longe
    lista = [(m, mao3d.triangulos(q)) for parte in partes for m, q in c.pecas[parte]]
    tri = np.vstack([q for _, q in lista])
    cor = np.vstack([np.repeat(np.array(c.cores[m], float)[None], len(q), 0) for m, q in lista])
    n = mao3d.normais(p, np.vstack([q for parte in partes for _, q in c.pecas[parte]]))
    frente = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])[:, 2] < 0
    if lado:
        frente &= (c.v[tri[:, 0], 0] > 0) == (lado == "l")
    tri, cor = tri[frente], cor[frente]
    prof, normal, dono = mao3d.rasterizar(p[:, :2] * k + (w / 2, h / 2), p[:, 2] * k, n, tri, tamanho)
    return maos.iluminar(prof, normal, k * 0.18, np.where(dono[..., None] >= 0, cor[np.maximum(dono, 0)], 0), fundo)


def gravar_previa(c, caminho, clipes, fps=24, minimo_s=4.0):
    """Vídeo: corpo de frente e de lado no palco (chão, régua e contato), rosto e mãos de perto, acompanhando a pose."""
    import palco
    dura = duracao(clipes)
    n = max(2, int(round(dura * fps)))
    voltas = max(1, int(np.ceil(minimo_s / dura))) if clipes["corpo"]["ciclo"] else 1
    curvas = juntar(clipes, np.arange(n) / fps)
    cena = palco.Cena.de_clipes(c, clipes, fps)
    prontos = {}

    def pinta(k):
        k %= n
        if k not in prontos:
            v = curvas[k]
            R, T = c.posar(v)
            im = Image.new("RGB", (1160, 560), (24, 26, 32))
            q = min(k, len(cena.R) - 1)
            im.paste(cena.quadro(q, 0, (680, 680)).crop((170, 120, 510, 680)), (0, 0))
            im.paste(cena.quadro(q, -90, (680, 680)).crop((170, 120, 510, 680)), (340, 0))
            olha = np.degrees(np.arctan2(R[N["head"]][0, 2], R[N["head"]][2, 2]))
            im.paste(desenhar(c, v, -olha, (480, 280), ("rosto",), foco=(*(T[N["head"]] + R[N["head"]] @ (0, 0.07, 0.03)), 0.3)), (680, 0))
            for i, s in enumerate("rl"):
                p = T[N[f"hand_{s}"]] + (T[N[f"middle_02_{s}"]] - T[N[f"hand_{s}"]]) * 0.8
                im.paste(desenhar(c, v, 90 if s == "r" else -90, (240, 280), ("maos",), foco=(*p, 0.28), lado=s), (680 + 240 * i, 280))
            prontos[k] = im
        return prontos[k]
    saida.gravar_video(caminho, pinta, n * voltas, fps)
    return Path(caminho)


@functools.lru_cache(maxsize=2)
def carregar(pasta):
    return Corpo3D(pasta)
