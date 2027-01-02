"""Manequim com a malha humana base do MPFB/MakeHuman (CC0), deformada a partir dos 33 pontos.

Como as partes se encaixam:
    base.obj (vértices e quadriláteros) + rig (marcadores de junta) + pesos (quanto cada osso move cada vértice)
      → Molde(): carrega uma vez e junta dedos na mão e ponta do pé no pé
      → Molde.deformar(): um movimento por osso, dos 33 pontos; cada vértice mistura os ossos que o seguram
      → Molde.corpo(): mesmas "partes" do manequim em blocos, então o desenho e as vistas não mudam

Só os ARQUIVOS DE DADOS do MPFB são usados (CC0, baixados por obter_modelos.py); o código dele (GPL) não.

É um desenho, não uma medida do corpo: as proporções de espessura são as da malha, o giro de braço e perna
sobre o próprio eixo é deduzido da dobra do cotovelo e do joelho (braço esticado = palpite) e a
profundidade continua estimada. Um corpo realista NÃO melhora o rastreio.
"""
import json
from pathlib import Path

import numpy as np

import medidas as md
import volumes

FRENTE = np.array([0.0, 0.0, -1.0])      # no espaço de descanso já convertido (x direita da tela, y baixo, z longe)
CIMA = np.array([0.0, -1.0, 0.0])
ALTURA_NO_TRONCO = {"pelvis": 0.0, "spine_01": 0.2, "spine_02": 0.55, "spine_03": 0.9}
PARTE = {"pelvis": "bacia", "spine_01": "cintura", "spine_02": "peito", "spine_03": "peito",
         "neck_01": "pescoco", "head": "cabeca"}
for _lado, _s in (("l", "e"), ("r", "d")):
    PARTE.update({f"clavicle_{_lado}": "peito", f"upperarm_{_lado}": f"braco_{_s}",
                  f"lowerarm_{_lado}": f"antebraco_{_s}", f"hand_{_lado}": f"mao_{_s}",
                  f"thigh_{_lado}": f"coxa_{_s}", f"calf_{_lado}": f"canela_{_s}", f"foot_{_lado}": f"pe_{_s}"})


def base_de(direcao, referencia, reserva=CIMA):
    """Matriz com colunas [lado, referência, direção], ortonormal e sem espelho."""
    d = md.unit(direcao)
    for r in (referencia, reserva, np.array([1.0, 0.0, 0.0])):
        y = np.asarray(r, float) - d * (np.asarray(r, float) @ d)
        if np.linalg.norm(y) > 1e-6:
            break
    y = md.unit(y)
    return np.column_stack((np.cross(y, d), y, d))


def giro_minimo(a, b):
    """A menor rotação que leva a direção `a` à direção `b`."""
    a, b = md.unit(a), md.unit(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.9999:
        eixo = md.unit(np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0]))
        return 2 * np.outer(eixo, eixo) - np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def girar_em(eixo, angulo):
    x, y, z = md.unit(eixo)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angulo) * k + (1 - np.cos(angulo)) * (k @ k)


def largura_da_mao(indicador, mindinho, antebraco):
    """(0–1, direção) da largura da mão: do mindinho para o indicador.

    Só o que está no plano da imagem serve (a profundidade desses pontos é inventada pelo modelo), e só quando os
    dois dedos estão afastados na imagem: mão vista de perfil ou de ponta não diz nada. A direção devolta é
    perpendicular ao antebraço."""
    d = np.asarray(indicador, float) - np.asarray(mindinho, float)
    plano = np.array([d[0], d[1], 0.0])
    esperado = 0.45 * np.linalg.norm(antebraco)               # a palma tem cerca de metade do antebraço
    conf = float(np.clip(np.linalg.norm(plano) / max(esperado, 1e-9), 0.0, 1.0))
    eixo = md.unit(antebraco)
    perp = plano - eixo * (plano @ eixo)
    if np.linalg.norm(perp) < 1e-9:
        return 0.0, eixo
    conf *= float(np.clip(np.linalg.norm(perp) / max(np.linalg.norm(plano), 1e-9) / 0.5, 0.0, 1.0))
    return conf, md.unit(perp)


def peso_da_dobra(seno):
    """0 com o membro quase esticado (a dobra não diz nada), 1 quando dobrado."""
    t = min(max((seno - 0.15) / 0.35, 0.0), 1.0)
    return t * t * (3 - 2 * t)


class Molde:
    def __init__(self, pasta):
        pasta = Path(pasta)
        vertices, faces, cubos, grupo = [], {}, {}, None
        with open(pasta / "base.obj", encoding="utf-8") as arquivo:
            for texto in arquivo:
                t = texto.split()
                if not t:
                    continue
                if t[0] == "v":
                    vertices.append([float(x) for x in t[1:4]])
                elif t[0] == "g":
                    grupo = t[1]
                elif t[0] == "f":
                    faces.setdefault(grupo, []).append([int(x.split("/")[0]) - 1 for x in t[1:]])
        v = np.array(vertices) * (1.0, -1.0, -1.0)        # y para baixo e frente para quem olha (giro, sem espelho)
        for nome, lista in faces.items():
            if nome.startswith("joint-"):
                cubos[nome] = v[np.unique(np.array(lista))].mean(0)
        quads = faces["body"] + faces.get("helper-l-eye", []) + faces.get("helper-r-eye", [])
        usados, quads = np.unique(np.array(quads), return_inverse=True)
        self.quads = quads.reshape(-1, 4)
        self.v = v[usados]
        self.olhos = np.zeros(len(self.quads), bool)
        self.olhos[len(faces["body"]):] = True
        novo = {int(antigo): i for i, antigo in enumerate(usados)}

        rig = json.loads((pasta / "rig.game_engine.json").read_text(encoding="utf-8"))
        rig = rig.get("bones", rig)
        self.junta = {nome: cubos[b["head"]["cube_name"]] for nome, b in rig.items()
                      if isinstance(b, dict) and b.get("head", {}).get("cube_name") in cubos}
        self.ponta = {nome: cubos[b["tail"]["cube_name"]] for nome, b in rig.items()
                      if isinstance(b, dict) and b.get("tail", {}).get("cube_name") in cubos}

        pesos = json.loads((pasta / "weights.game_engine.json").read_text(encoding="utf-8"))["weights"]
        self.ossos = sorted(PARTE)
        w = np.zeros((len(self.v), len(self.ossos)))
        for nome, lista in pesos.items():
            osso = self._dono(nome)
            coluna = self.ossos.index(osso)
            for indice, peso in lista:
                if int(indice) in novo:
                    w[novo[int(indice)], coluna] += peso
        soma = w.sum(1)
        for nome, mascara in (("head", self.olhos),):     # os olhos não estão nos pesos: vão com a cabeça
            for i in np.unique(self.quads[mascara]):
                w[i] = 0
                w[i, self.ossos.index(nome)] = 1
        soma = w.sum(1)
        w[soma == 0, self.ossos.index("pelvis")] = 1
        self.pesos = w / w.sum(1, keepdims=True)
        dominante = self.pesos.argmax(1)
        self.osso_da_face = self._dividir_por_membro(dominante)

        self._alisar_peito(dominante)

        cabeca = self.v[dominante == self.ossos.index("head")]
        orelhas = (cabeca[cabeca[:, 0].argmax()] + cabeca[cabeca[:, 0].argmin()]) / 2
        orelhas[0] = 0.0
        meio = cabeca[np.abs(cabeca[:, 0]) < 0.1]
        self.orelhas, self.nariz = orelhas, meio[meio[:, 2].argmin()]
        self.largura_cabeca = float(np.ptp(cabeca[:, 0])) * 0.92   # os pontos das orelhas ficam um pouco para dentro

    def _dividir_por_membro(self, dominante):
        """A que osso cada face pertence (decide a cor). No ombro e no quadril o corte é um plano na junta, para
        a borda sair lisa; dentro do membro vale o osso de maior peso."""
        total = self.pesos[self.quads].sum(1)                       # faces × ossos
        meio = self.v[self.quads].mean(1)
        dono = total.argmax(1)
        for lado in "lr":
            for raiz, fim, cadeia, torso in (("upperarm", "lowerarm", ("upperarm", "lowerarm", "hand"), "spine_03"),
                                             ("thigh", "calf", ("thigh", "calf", "foot"), "pelvis")):
                colunas = [self.ossos.index(f"{n}_{lado}") for n in cadeia]
                eixo = md.unit(self.junta[f"{fim}_{lado}"] - self.junta[f"{raiz}_{lado}"])
                passou = (meio - self.junta[f"{raiz}_{lado}"]) @ eixo > (0.15 if raiz == "upperarm" else 0.45)
                perto = total[:, colunas].sum(1) > 0.4
                no_membro = np.isin(dono, colunas)
                dono[perto & passou & ~no_membro] = colunas[0]
                dono[no_membro & ~passou] = self.ossos.index(torso)
        dono[self.olhos] = self.ossos.index("head")
        return [self.ossos[i] for i in dono]

    def _alisar_peito(self, dominante, voltas=500):
        """Manequim neutro: a frente do peito vira uma superfície lisa esticada a partir da borda da região
        (sai o volume e os mamilos; a topologia e a quantidade de vértices não mudam)."""
        a = self.quads[~self.olhos]
        pares = np.concatenate([a[:, [i, (i + 1) % 4]] for i in range(4)])
        pares = np.unique(np.sort(pares, 1), axis=0)
        de, para = np.concatenate((pares, pares[:, ::-1])).T
        grau = np.bincount(de, minlength=len(self.v)).clip(1)
        base, topo = self.junta["spine_02"][1], self.junta["upperarm_l"][1]       # y cresce para baixo
        alto = base - topo
        tronco = np.isin(dominante, [self.ossos.index(n) for n in ("spine_02", "spine_03")])
        alvo = (tronco & (self.v[:, 2] < self.junta["spine_02"][2] - 0.25)
                & (self.v[:, 1] < base - 0.05 * alto) & (self.v[:, 1] > topo + 0.08 * alto)
                & (np.abs(self.v[:, 0]) < abs(self.junta["upperarm_l"][0]) * 1.05))
        for _ in range(voltas):
            media = np.column_stack([np.bincount(de, self.v[para, c], len(self.v)) / grau for c in range(3)])
            self.v[alvo] = media[alvo]

    @staticmethod
    def _dono(nome):
        lado = nome[-1]
        if nome.startswith(("thumb", "index", "middle", "ring", "pinky")):
            return f"hand_{lado}"
        if nome.startswith("ball"):
            return f"foot_{lado}"
        return nome if nome in PARTE else "pelvis"

    def movimentos(self, p, visto):
        """{osso: (M, origem no descanso, origem no quadro)}: ponto' = destino + M (ponto − origem).

        `visto` é o peso (0–1) de cada ponto do corpo. O giro de um osso sobre o próprio eixo não aparece na
        imagem: vem da dobra do cotovelo ou do joelho quando há dobra, e senão de uma referência fixa (a frente
        do peito, a direção do pé). Antes isso era escolhido por um sim/não (`visto[15]`, `.all()`), e o osso
        girava 120° num quadro sempre que a confiança do punho ou do pé piscava. Agora é misturado pelo peso:
        confiança pela metade dá metade de cada referência."""
        j, mov = self.junta, {}
        quadril, ombros = (p[23] + p[24]) / 2, (p[11] + p[12]) / 2
        q0 = (j["thigh_l"] + j["thigh_r"]) / 2
        s0 = (j["upperarm_l"] + j["upperarm_r"]) / 2
        g = float(np.linalg.norm(ombros - quadril) / np.linalg.norm(s0 - q0))   # px por unidade da malha
        sobe = md.unit(ombros - quadril)
        lado_o, lado_q = md.unit(p[11] - p[12]), md.unit(p[23] - p[24])
        larg_o = np.clip(np.linalg.norm(p[11] - p[12]) / (g * np.linalg.norm(j["upperarm_l"] - j["upperarm_r"])), .85, 1.15)
        larg_q = np.clip(np.linalg.norm(p[23] - p[24]) / (g * np.linalg.norm(j["thigh_l"] - j["thigh_r"])), .85, 1.15)
        descanso = md.triedro(s0 - q0, j["upperarm_l"] - j["upperarm_r"])

        def tronco(t):
            alvo = md.triedro(ombros - quadril, lado_q * (1 - t) + lado_o * t)
            escala = np.diag((g * (larg_q * (1 - t) + larg_o * t), g, g))
            return alvo @ escala @ descanso.T, q0 + (s0 - q0) * t, quadril + (ombros - quadril) * t

        for osso, t in ALTURA_NO_TRONCO.items():
            mov[osso] = tronco(t)
        peito = md.triedro(ombros - quadril, lado_o)
        frente_peito, frente_bacia = peito[:, 2], md.triedro(ombros - quadril, lado_q)[:, 2]

        def mapear(mv, ponto):
            return mv[2] + mv[0] @ (ponto - mv[1])

        def osso(nome, h0, t0, u0, h, t, u, limites=(0.65, 1.45)):
            comprimento = np.clip(np.linalg.norm(t - h) / np.linalg.norm(t0 - h0), limites[0] * g, limites[1] * g)
            alvo = base_de(t - h, u)
            origem = base_de(t0 - h0, u0)
            mov[nome] = (alvo @ np.diag((g, g, comprimento)) @ origem.T, h0, h)
            return alvo @ origem.T

        for lado, i in (("l", 0), ("r", 1)):
            ombro, cotovelo, punho = p[11 + i], p[13 + i], p[15 + i]
            indicador, mindinho = p[19 + i], p[17 + i]
            raiz = mapear(mov["spine_03"], j[f"clavicle_{lado}"])
            osso(f"clavicle_{lado}", j[f"clavicle_{lado}"], j[f"upperarm_{lado}"], FRENTE, raiz, ombro, frente_peito,
                 (0.4, 1.8))

            a0, b0, c0 = j[f"upperarm_{lado}"], j[f"lowerarm_{lado}"], j[f"hand_{lado}"]
            cima_u, cima_f = md.unit(cotovelo - ombro), md.unit(punho - cotovelo)
            dobra = cima_f - cima_u * (cima_f @ cima_u)             # o cotovelo dobra para a frente do braço
            w = peso_da_dobra(np.linalg.norm(dobra)) * float(visto[15 + i])
            frente = md.unit(dobra) * w + md.unit(frente_peito - cima_u * (frente_peito @ cima_u) + sobe * 0.2) * (1 - w)
            u0 = base_de(b0 - a0, FRENTE)[:, 1]
            u = base_de(cotovelo - ombro, frente, sobe)[:, 1]
            osso(f"upperarm_{lado}", a0, b0, u0, ombro, cotovelo, u)
            v0 = giro_minimo(b0 - a0, c0 - b0) @ u0
            v = giro_minimo(cima_u, cima_f) @ u

            k0 = (j[f"index_01_{lado}"] + j[f"pinky_01_{lado}"]) / 2
            largura0 = md.unit(j[f"index_01_{lado}"] - j[f"pinky_01_{lado}"])
            fim = (indicador + mindinho) / 2
            r = base_de(punho - cotovelo, v, sobe) @ base_de(c0 - b0, v0).T
            mao_vista = float(np.min(visto[[15 + i, 17 + i, 19 + i]]))
            conf_largura, quer = largura_da_mao(indicador, mindinho, punho - cotovelo)
            mao_vista *= conf_largura
            if mao_vista > 0:                                       # metade do giro da mão passa ao antebraço
                eixo = cima_f
                atual = r @ largura0
                atual = md.unit(atual - eixo * (atual @ eixo))
                angulo = np.arctan2(np.cross(atual, quer) @ eixo, atual @ quer)
                v = girar_em(eixo, mao_vista * np.clip(angulo, -2.1, 2.1) / 2) @ v
            r = osso(f"lowerarm_{lado}", b0, c0, v0, cotovelo, punho, v)
            levado = r @ largura0                                  # a mão como o antebraço a carrega, sem vê-la
            largura = mao_vista * quer + (1 - mao_vista) * levado
            osso(f"hand_{lado}", c0, k0, largura0, punho,
                 mao_vista * fim + (1 - mao_vista) * (punho + r @ (k0 - c0) * g), largura, (0.8, 1.2))

            quad, joelho, tornozelo = p[23 + i], p[25 + i], p[27 + i]
            calcanhar, ponta = p[29 + i], p[31 + i]
            a0, b0, c0 = j[f"thigh_{lado}"], j[f"calf_{lado}"], j[f"foot_{lado}"]
            coxa, canela = md.unit(joelho - quad), md.unit(tornozelo - joelho)
            dobra = canela - coxa * (canela @ coxa)                 # o joelho dobra para trás: a frente é o oposto
            w = peso_da_dobra(np.linalg.norm(dobra)) * float(visto[27 + i])
            pe_visto = float(np.min(visto[[29 + i, 31 + i]]))
            dica = pe_visto * (ponta - calcanhar) + (1 - pe_visto) * frente_bacia
            dica = md.unit(dica - coxa * (dica @ coxa))
            frente = -md.unit(dobra) * w + dica * (1 - w)
            u0 = base_de(b0 - a0, FRENTE)[:, 1]
            u = base_de(joelho - quad, frente, frente_bacia)[:, 1]
            osso(f"thigh_{lado}", a0, b0, u0, quad, joelho, u)
            v0 = giro_minimo(b0 - a0, c0 - b0) @ u0
            v = giro_minimo(coxa, canela) @ u
            osso(f"calf_{lado}", b0, c0, v0, joelho, tornozelo, v)
            osso(f"foot_{lado}", c0, self.ponta[f"ball_{lado}"], CIMA, tornozelo, ponta, joelho - tornozelo, (0.75, 1.3))

        lado = md.unit(p[7] - p[8])
        frente = p[0] - (p[7] + p[8]) / 2
        frente = md.unit(frente - lado * (frente @ lado))
        cima = np.cross(frente, lado)
        frente0 = self.nariz - self.orelhas
        frente0[0] = 0
        frente0 = md.unit(frente0)
        lado0 = np.array([1.0, 0.0, 0.0])
        origem = np.column_stack((lado0, np.cross(frente0, lado0), frente0))
        cabeca = np.clip(np.linalg.norm(p[7] - p[8]) / (g * self.largura_cabeca), 0.9, 1.25)
        mov["head"] = (np.column_stack((lado, cima, frente)) @ origem.T * g * cabeca, self.orelhas, (p[7] + p[8]) / 2)
        pescoco = mapear(mov["spine_03"], j["neck_01"])
        osso("neck_01", j["neck_01"], j["head"], FRENTE, pescoco, mapear(mov["head"], j["head"]), frente_peito,
             (0.5, 1.6))
        return mov

    def deformar(self, p, visto):
        """Os vértices no quadro: mistura linear dos movimentos dos ossos, pelos pesos."""
        saida = np.zeros_like(self.v)
        mov = self.movimentos(p, visto)
        for coluna, nome in enumerate(self.ossos):
            usados = np.nonzero(self.pesos[:, coluna])[0]
            m, origem, destino = mov[nome]
            saida[usados] += self.pesos[usados, coluna, None] * (destino + (self.v[usados] - origem) @ m.T)
        return saida

    def corpo(self, p, visto, dentro=None):
        """O mesmo formato de `volumes.corpo`; `marcas=None` avisa que as faces já saem viradas para fora."""
        p, _ = volumes.cabeca_no_limite(p)
        v = self.deformar(p, visto)
        ombros, quadril = (p[11] + p[12]) / 2, (p[23] + p[24]) / 2
        eixos = md.triedro(ombros - quadril, p[11] - p[12], 1.0)
        torso = bool(visto[[11, 12]].all() or visto[[11, 12, 23, 24]].sum() >= 3)
        bacia = bool(visto[[23, 24]].any())
        cabeca = bool(visto[[0, 7, 8]].sum() >= 2)
        regra = {"peito": torso, "cintura": bacia, "bacia": bacia, "cabeca": cabeca, "olho": cabeca,
                 "pescoco": cabeca and torso}
        for nome, (i, k, _, _) in volumes.CILINDROS.items():
            regra[nome] = bool(visto[i] and visto[k])
        for nome, (punho, indicador, _) in volumes.MAOS.items():
            regra[nome] = bool(visto[punho] and visto[indicador])
        for nome, (tornozelo, _, ponta) in volumes.PES.items():
            regra[nome] = bool(visto[tornozelo] and visto[ponta])
        grupos = {}
        for f, osso in enumerate(self.osso_da_face):
            grupos.setdefault("olho" if self.olhos[f] else PARTE[osso], []).append(f)
        partes = []
        for nome, faces in grupos.items():
            chave = "cabeca" if nome == "olho" else nome
            if dentro is not None and not regra[nome] and not dentro[list(volumes.PONTOS_DA_PARTE[chave])].any():
                continue
            partes.append((nome, regra[nome], v[self.quads[faces]], None))
        return partes, ((ombros + quadril) / 2, eixos, float(np.linalg.norm(ombros - quadril)))
