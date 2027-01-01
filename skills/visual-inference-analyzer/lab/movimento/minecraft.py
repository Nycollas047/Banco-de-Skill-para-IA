"""Leva o movimento limpo (pos_processo.py) a um zumbi do Minecraft Bedrock. EXPERIMENTAL.

    movimento_limpo.npz ─► quadros (rotação de cada osso de bloco) ─► animação .json
                                                                   └► pacote de recursos + de comportamento
                                                                        ├► .mcaddon  (Bedrock comum)
                                                                        └► .icmod    (Inner Core / Horizon)

    python minecraft.py PASTA_DO_POS --saida DIR --fps 29.97 [--de-quadro N] [--ate-quadro N]

O corpo de blocos é o do zumbi, com joelho e cotovelo (o do jogo não dobra). A textura é a do próprio jogo, só
citada pelo caminho: nenhum arquivo da Mojang vai no pacote. O que o rig não tem se perde: mão, dedos, pé, coluna
que dobra. `ler_animacao` lê o .json de volta e `pontos_do_rig` refaz a pose, para conferir e para a prévia.

Eixos. Laboratório: x direita da imagem, y para baixo, z para longe. Aqui ("mundo"): y para cima, o corpo olha para
-z, x para a direita DELE. Arquivo do Bedrock: x espelhado, rotação em graus (-x, -y, z), ordem Z·Y·X.
"""
import argparse
import json
import uuid
import zipfile
from pathlib import Path

import numpy as np

import malha
import medidas as md

PERNA = 12.0             # altura do quadril do zumbi, em pixels de bloco (16 = 1 m do jogo)
# O cotovelo gira na quina de trás e o joelho na da frente: assim a fresta da dobra fica fechada do lado de fora.
# osso: (pai, pivô no mundo, caixa (origem, tamanho) no mundo, uv, espelhada)
OSSOS = {
    "raiz": (None, (0, 12, 0), None, None, False),
    "corpo": ("raiz", (0, 12, 0), ((-4, 12, -2), (8, 12, 4)), (16, 16), False),
    "cabeca": ("corpo", (0, 24, 0), ((-4, 26, -4), (8, 6, 8)), (0, 0), False),
    "mandibula": ("cabeca", (0, 26, 2), ((-4, 24, -4), (8, 2, 8)), (0, 0), False),
    "olho_d": ("cabeca", (2, 27.5, -4), ((1.5, 27, -4.06), (1, 1, 0.05)), None, False),
    "olho_e": ("cabeca", (-2, 27.5, -4), ((-2.5, 27, -4.06), (1, 1, 0.05)), None, False),
    "braco_d": ("corpo", (5, 22, 0), ((4, 18, -2), (4, 6, 4)), (40, 16), False),
    "antebraco_d": ("braco_d", (6, 18, 2), ((4, 12, -2), (4, 6, 4)), (40, 22), False),
    "braco_e": ("corpo", (-5, 22, 0), ((-8, 18, -2), (4, 6, 4)), (40, 16), True),
    "antebraco_e": ("braco_e", (-6, 18, 2), ((-8, 12, -2), (4, 6, 4)), (40, 22), True),
    "coxa_d": ("raiz", (1.9, 12, 0), ((-0.1, 6, -2), (4, 6, 4)), (0, 16), False),
    "canela_d": ("coxa_d", (1.9, 6, -2), ((-0.1, 0, -2), (4, 6, 4)), (0, 22), False),
    "coxa_e": ("raiz", (-1.9, 12, 0), ((-3.9, 6, -2), (4, 6, 4)), (0, 16), True),
    "canela_e": ("coxa_e", (-1.9, 6, -2), ((-3.9, 0, -2), (4, 6, 4)), (0, 22), True),
}
OLHOS = ("olho_d", "olho_e")
BOCA_GRAUS, CRANIO_GRAUS = 26.0, 14.0      # com a boca toda aberta: a mandíbula desce e o resto da cabeça sobe
ESCURO, CLARO = (9, 12), (4, 30)           # pixels da textura do jogo: olho preto (dentro da boca) e cinza claro (pupila)
QUEIXO = -6.0            # graus: com a altura vinda da imagem, o nariz fica abaixo das orelhas em quem olha reto; medido na
                         # garagem contra os 468 pontos do rosto (-9° contra -4°). Uma pessoa só.


def para_o_mundo(pontos33):
    """Laboratório → mundo: meia-volta, sem espelhar (determinante +1)."""
    return np.asarray(pontos33, float) * (-1.0, -1.0, 1.0)


def _base(baixo, frente):
    """Rotação que leva (0,-1,0) a `baixo` e põe (0,0,-1) o mais perto possível de `frente`."""
    y = -md.unit(baixo)
    z = -(frente - y * (frente @ y))
    z = md.unit(z)
    return np.column_stack((np.cross(y, z), y, z))


def euler(r):
    """(x, y, z) em graus com r = Rz · Ry · Rx."""
    y = np.arcsin(np.clip(-r[2, 0], -1, 1))
    return np.degrees([np.arctan2(r[2, 1], r[2, 2]), y, np.arctan2(r[1, 0], r[0, 0])])


def de_euler(graus):
    (a, b, c) = np.radians(graus)
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    return rz @ ry @ rx


def cabeca_do_rosto(virar, erguer, tombar):
    """Rotação da cabeça no mundo a partir dos ângulos do rosto.py (graus)."""
    a, b, c = np.radians((erguer, virar, tombar))
    rx = np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, -np.sin(b)], [0, 1, 0], [np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    d = np.diag((-1.0, -1.0, 1.0))
    return d @ rz @ ry @ rx @ d


def por_rosto(rot, boca, cabeca=None):
    """As poses com a boca aberta: `boca` (F,) de 0 a 1; NaN vale fechada. `cabeca` (F, 3) = virar, erguer, tombar em
    graus: onde o rosto foi medido ele manda na cabeça, com passagem suave para o rastreio do corpo onde não foi."""
    import esqueleto
    b = np.nan_to_num(np.asarray(boca, float))
    peso, cheia = np.zeros(len(rot)), None
    if cabeca is not None:
        ok = np.isfinite(cabeca).all(1)
        if ok.sum() >= 3:
            cheia = np.stack([np.interp(np.arange(len(ok)), np.nonzero(ok)[0], cabeca[ok, i]) for i in range(3)], 1)
            peso = np.convolve(np.pad(ok.astype(float), 3, mode="edge"), np.ones(7) / 7, "valid")
    saida = []
    for k, (r, x) in enumerate(zip(rot, b)):
        r = dict(r)
        if peso[k] > 0:
            r["cabeca"] = esqueleto._slerp(r["cabeca"], cabeca_do_rosto(*cheia[k]), float(peso[k]))
        r["cabeca"] = r["cabeca"] @ de_euler((CRANIO_GRAUS * x, 0, 0))
        r["mandibula"] = r["cabeca"] @ de_euler((-(BOCA_GRAUS + CRANIO_GRAUS) * x, 0, 0))
        r["olho_d"] = r["olho_e"] = r["cabeca"]
        saida.append(r)
    return saida


def rotacoes(pontos33):
    """[{osso: rotação global}] por quadro. A direção vem dos pontos; o giro do membro, da dobra quando há dobra."""
    mundo, saida, frente_ant = para_o_mundo(pontos33), [], {}
    for p in mundo:
        r = {}
        quadril, ombros = (p[23] + p[24]) / 2, (p[11] + p[12]) / 2
        lado_q = md.unit(p[24] - p[23])                                   # para a direita dele (+x)
        lado_o = md.unit(p[12] - p[11])
        cima = md.unit(ombros - quadril)
        r["raiz"] = np.eye(3)
        r["corpo"] = _base(-cima, np.cross(cima, lado_o))
        frente_bacia = md.unit(np.cross((0.0, 1.0, 0.0), lado_q))
        frente_peito = -r["corpo"][:, 2]
        orelhas = (p[7] + p[8]) / 2
        olhar, lado_c = md.unit(p[0] - orelhas), md.unit(p[8] - p[7])
        cab = _base(-np.cross(lado_c, olhar), olhar)
        baixa = de_euler((-QUEIXO, 0, 0))
        r["cabeca"] = cab @ baixa
        for s, i in (("e", 0), ("d", 1)):
            for a, b, j, sinal, reserva in (("braco", "antebraco", (11, 13, 15), 1, frente_peito),
                                            ("coxa", "canela", (23, 25, 27), -1, frente_bacia)):
                u, v = md.unit(p[j[1] + i] - p[j[0] + i]), md.unit(p[j[2] + i] - p[j[1] + i])
                dobra = sinal * (v - u * (v @ u))                         # cotovelo para a frente, joelho para trás
                w = np.clip((np.linalg.norm(dobra) - 0.15) / 0.35, 0, 1)
                # a frente de reserva acompanha o membro: braço esticado para a frente tem a "frente" para cima
                reserva = malha.giro_minimo(-cima if sinal > 0 else (0.0, -1.0, 0.0), u) @ reserva
                u_ant, antes = frente_ant.get(a + s, (u, reserva))
                antes = malha.giro_minimo(u_ant, u) @ antes
                f = w * md.unit(dobra) + (1 - w) * md.unit(0.9 * antes + 0.1 * reserva) if w > 0 else \
                    md.unit(0.9 * antes + 0.1 * reserva)
                frente_ant[a + s] = (u, md.unit(f))
                r[f"{a}_{s}"] = _base(u, f)
                r[f"{b}_{s}"] = _base(v, malha.giro_minimo(u, v) @ r[f"{a}_{s}"] @ (0.0, 0.0, -1.0))
        r["mandibula"] = r["olho_d"] = r["olho_e"] = r["cabeca"]
        saida.append(r)
    return saida


def montar(rot, raiz=(0.0, 0.0, 0.0)):
    """{osso: (rotação global, pivô no mundo)} da pose, com a raiz deslocada."""
    saida = {}
    for n, (pai, pivo, *_ ) in OSSOS.items():
        if pai is None:
            saida[n] = (rot[n], np.array(pivo, float) + raiz)
        else:
            rp, pp = saida[pai]
            saida[n] = (rot[n], pp + rp @ (np.array(pivo, float) - OSSOS[pai][1]))
    return saida


def cantos(pose, n):
    """Os 8 cantos da caixa do osso `n` no mundo."""
    o, t = (np.array(v, float) for v in OSSOS[n][2])
    c = o + t * np.array([[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)])
    r, p = pose[n]
    return p + (c - OSSOS[n][1]) @ r.T


def deslocamentos(rot, quadril_m, perna_m):
    """(F, 3) da raiz em pixels de bloco. Lado e frente: o que o ator balançou, sem o avanço constante (esse é da
    velocidade da entidade). Altura: a que deixa o ponto mais baixo das pernas no chão. Devolve também o avanço
    (m/s do jogo por quadro) que foi tirado."""
    k = PERNA / perna_m
    q = np.asarray(quadril_m, float) * k
    t = np.arange(len(q))
    reta = np.polyfit(t, q[:, 1], 1)
    d = np.zeros((len(q), 3))
    d[:, 0] = -(q[:, 0] - np.polyval(np.polyfit(t, q[:, 0], 1), t))       # direita da imagem = esquerda dele
    d[:, 2] = q[:, 1] - np.polyval(reta, t)
    for i, r in enumerate(rot):
        pose = montar(r)
        d[i, 1] = -min(cantos(pose, n)[:, 1].min() for n in ("canela_d", "canela_e"))
    return d, -reta[0] / 16.0


def _misturar(a, b, w):
    """Pose entre `a` e `b` (w = 1 é b), osso a osso."""
    import esqueleto
    return {n: esqueleto._slerp(a[n], b[n], w) for n in a}


def fechar(rot, desl, emenda):
    """Ciclo sem salto: os últimos `emenda` quadros passam aos poucos para os que vêm antes do primeiro."""
    F = len(rot) - emenda
    rot2, d2 = list(rot[emenda:]), np.array(desl[emenda:])
    for k in range(emenda):
        w = (k + 1) / (emenda + 1)
        w = w * w * (3 - 2 * w)
        i = F - emenda + k
        rot2[i] = _misturar(rot[F + k], rot[k], w)
        d2[i] = (1 - w) * np.asarray(desl[F + k]) + w * np.asarray(desl[k])
    return rot2, d2


def melhor_ciclo(rot, de, ate, minimo, emenda):
    """(início, fim) do trecho de pelo menos `minimo` quadros cujas pontas mais se parecem, em pose e em velocidade."""
    v = np.array([np.concatenate([(r[n] @ (0, -1.0, 0)) for n in OSSOS if n != "raiz"]) for r in rot])
    melhor = None
    for i in range(de, ate - minimo):
        for j in range(i + minimo, ate):
            if j + emenda > ate:
                break
            erro = np.sqrt(((v[i:i + emenda] - v[j:j + emenda]) ** 2).mean())
            if melhor is None or erro < melhor[0]:
                melhor = (erro, i, j + emenda)
    return melhor[1], melhor[2]


def animacao(rot, desl, fps, ciclo=True, piscada=None, tempo=None):
    """O dicionário de uma animação do Bedrock: um quadro-chave por quadro, em ciclo (ou uma vez só).
    `piscada` (F,) de 0 a 1 (1 = fechado) encolhe as pupilas; sem ela quem pisca é `animacao_do_olhar`."""
    F, linhas = len(rot), {n: {} for n in OSSOS}
    ant = {}
    for k in range(F + 1):                                                # o último repete o primeiro: fecha o ciclo
        r, t = rot[k % F if ciclo else min(k, F - 1)], f"{k / fps:.4f}"
        for n, (pai, *_ ) in OSSOS.items():
            if n == "raiz" or n in OLHOS:
                continue
            x, y, z = euler(r[pai].T @ r[n])
            e = np.array([x, y, z])
            if n in ant:                                                  # a escrita mais perto do quadro anterior
                outras = [e, np.array([x + 180, 180 - y, z + 180])]
                outras = [o + 360 * np.round((ant[n] - o) / 360) for o in outras]
                e = min(outras, key=lambda o: np.abs(o - ant[n]).sum())
            ant[n] = e
            linhas[n][t] = [round(float(-e[0]), 2), round(float(-e[1]), 2), round(float(e[2]), 2)]
        d = desl[k % F] if ciclo else desl[min(k, F - 1)]
        linhas["raiz"][t] = [round(float(-d[0]), 3), round(float(d[1]), 3), round(float(d[2]), 3)]
    ossos = {n: {"rotation": v} for n, v in linhas.items() if n != "raiz" and n not in OLHOS}
    ossos["raiz"] = {"position": linhas["raiz"]}
    if piscada is not None:
        alto = {f"{k / fps:.4f}": [1, round(float(1 - 0.95 * np.nan_to_num(piscada[k % F])), 2), 1] for k in range(F + 1)}
        ossos.update({n: {"scale": alto} for n in OLHOS})
    return {"loop": ciclo, "anim_time_update": tempo or "query.anim_time + query.delta_time * variable.via_ritmo", "animation_length": round(F / fps, 4), "bones": ossos}


def ler_animacao(anim):
    """Relê a animação do arquivo: [({osso: rotação global}, deslocamento)] por quadro-chave."""
    tempos = list(anim["bones"]["raiz"]["position"])
    saida = []
    for t in tempos:
        r = {"raiz": np.eye(3)}
        for n, (pai, *_ ) in OSSOS.items():
            if n in OLHOS:
                r[n] = r[pai]
            elif n != "raiz":
                a = anim["bones"][n]["rotation"][t]
                r[n] = r[pai] @ de_euler((-a[0], -a[1], a[2]))
        d = anim["bones"]["raiz"]["position"][t]
        saida.append((r, np.array([-d[0], d[1], d[2]])))
    return saida


def faces(n):
    """{face: {"uv", "uv_size"}} de um pedaço de braço ou perna, recortado do membro inteiro da textura do jogo.

    Com a uv em caixa, a tampa do pedaço de baixo cai no meio da manga: a ponta da mão saía azul no jogo."""
    if n in OLHOS:
        return {k: {"uv": list(CLARO), "uv_size": [1, 1]} for k in ("north", "south", "east", "west", "up", "down")}
    if n in ("cabeca", "mandibula"):
        linha, alto = (8, 6) if n == "cabeca" else (14, 2)
        f = {k: {"uv": [u, linha], "uv_size": [8, alto]} for k, u in (("east", 0), ("north", 8), ("west", 16), ("south", 24))}
        escuro = {"uv": list(ESCURO), "uv_size": [1, 1]}
        f["up"] = {"uv": [8, 0], "uv_size": [8, 8]} if n == "cabeca" else escuro
        f["down"] = escuro if n == "cabeca" else {"uv": [16, 0], "uv_size": [8, 8]}
        return f
    (_, (w, h, d)), (u, v), espelho = OSSOS[n][2:]
    de_cima, base = v < 20, 16                                            # v do topo do membro inteiro na textura
    lado = base + d if de_cima else base + d + h
    f = {"east": (u, lado, d, h), "north": (u + d, lado, w, h), "west": (u + d + w, lado, d, h),
         "south": (u + 2 * d + w, lado, w, h)}
    emenda = (u + d, base + d + h - 1, w, 1) if de_cima else (u + d, base + d + h, w, 1)   # tampa interna: cor da junta
    f["up"] = (u + d, base, w, d) if de_cima else emenda
    f["down"] = emenda if de_cima else (u + d + w, base, w, d)
    if espelho:
        f["east"], f["west"] = f["west"], f["east"]
        f = {k: (a + c, b, -c, e) for k, (a, b, c, e) in f.items()}
    return {k: {"uv": [a, b], "uv_size": [c, e]} for k, (a, b, c, e) in f.items()}


def geometria():
    """O zumbi com joelho e cotovelo, no formato do Bedrock."""
    ossos = []
    for n, (pai, pivo, caixa, uv, espelho) in OSSOS.items():
        o = {"name": n, "pivot": [-pivo[0], pivo[1], pivo[2]]}
        if pai:
            o["parent"] = pai
        if caixa:
            (x, y, z), t = caixa
            cubo = {"origin": [round(-(x + t[0]), 3), y, z], "size": list(t), "uv": list(uv) if n == "corpo" else faces(n)}
            o["cubes"] = [cubo]
        ossos.append(o)
    return {"format_version": "1.12.0", "minecraft:geometry": [{
        "description": {"identifier": "geometry.via.zumbi", "texture_width": 64, "texture_height": 32,
                        "visible_bounds_width": 4, "visible_bounds_height": 3.5, "visible_bounds_offset": [0, 1.25, 0]},
        "bones": ossos}]}


def animacao_do_olhar(pisca=True, segue=True):
    """Soma-se às outras: a cabeça e as pupilas vão para quem a entidade olha (o jogo dá o alvo), e ela pisca."""
    lado = "math.clamp(query.target_y_rotation / 40.0, -1.0, 1.0) * -0.5"
    alto = "math.clamp(query.target_x_rotation / 40.0, -1.0, 1.0) * -0.3"
    ossos = {"cabeca": {"rotation": ["query.target_x_rotation * 0.7", "query.target_y_rotation * 0.7", 0.0]}}
    for n in OLHOS:
        ossos[n] = {"position": [lado, alto, 0.0]}
        if pisca:
            ossos[n]["scale"] = [1.0, "math.mod(query.life_time, 3.7) < 0.14 ? 0.05 : 1.0", 1.0]
    if not segue:                                       # o clipe decide para onde olhar (relógio, trás); aqui só pisca
        ossos = {n: {"scale": ossos[n]["scale"]} for n in OLHOS}
    return {"loop": True, "bones": ossos}


def controlador(nome):
    """Troca sozinho: parado ↔ anda, e ataque quando o jogo manda atacar."""
    ataca = {"ataque": "variable.attack_time > 0.0"}
    return {f"controller.animation.via.{nome}": {"initial_state": "parado", "states": {
        "parado": {"animations": ["parado"], "transitions": [ataca, {"anda": "query.modified_move_speed > 0.1"}], "blend_transition": 0.2},
        "anda": {"animations": ["anda"], "transitions": [ataca, {"parado": "query.modified_move_speed < 0.05"}], "blend_transition": 0.2},
        "ataque": {"animations": ["ataque"], "transitions": [{"parado": "query.all_animations_finished"}], "blend_transition": 0.15}}}}


def _entidade_cliente(nome, partes=("",), pisca=True, segue=True):
    return {"format_version": "1.10.0", "minecraft:client_entity": {"description": {
        "identifier": f"via:{nome}", "materials": {"default": "zombie"},
        "textures": {"default": "textures/entity/zombie/zombie"}, "geometry": {"default": "geometry.via.zumbi"},
        "animations": ({"atuacao": f"animation.via.{nome}"} if partes == ("",) else
                       {**{p: f"animation.via.{nome}.{p}" for p in partes}, "atuacao": f"controller.animation.via.{nome}"})
        | {"olhar": "animation.via.so_pisca" if not segue else "animation.via.olhar" if pisca else "animation.via.olhar_sem_piscar"},
        "scripts": {"animate": ["atuacao", "olhar"]},
        "render_controllers": ["controller.render.via_zumbi"],
        "spawn_egg": {"base_color": "#3B6B2F" if nome.endswith("_palco") else "#7A2020", "overlay_color": "#9FD38A"}}}}


def _entidade_servidor(nome, velocidade):
    comuns = {
        "minecraft:collision_box": {"width": 0.6, "height": 1.95}, "minecraft:physics": {},
        "minecraft:health": {"value": 20, "max": 20}, "minecraft:nameable": {}, "minecraft:persistent": {},
        "minecraft:type_family": {"family": ["via", "mob"]},
        "minecraft:behavior.look_at_player": {"priority": 8, "look_distance": 12.0, "probability": 1.0}}
    if nome.endswith("_palco"):                                             # parado, só atua: para olhar de perto
        comuns["minecraft:pushable"] = {"is_pushable": False, "is_pushable_by_piston": False}
        comuns["minecraft:damage_sensor"] = {"triggers": {"cause": "all", "deals_damage": False}}
        comuns["minecraft:movement"] = {"value": 0.0}
    else:
        comuns.update({
            "minecraft:type_family": {"family": ["via", "zombie", "undead", "monster", "mob"]},
            "minecraft:movement": {"value": velocidade}, "minecraft:movement.basic": {}, "minecraft:jump.static": {},
            "minecraft:navigation.walk": {"avoid_water": True}, "minecraft:attack": {"damage": 3},
            "minecraft:pushable": {"is_pushable": True, "is_pushable_by_piston": True},
            "minecraft:behavior.float": {"priority": 0},
            "minecraft:behavior.hurt_by_target": {"priority": 1},
            "minecraft:behavior.nearest_attackable_target": {"priority": 2, "must_see": True, "entity_types": [
                {"filters": {"test": "is_family", "subject": "other", "value": "player"}, "max_dist": 24}]},
            "minecraft:behavior.melee_attack": {"priority": 3, "speed_multiplier": 1.0, "track_target": True},
            "minecraft:behavior.random_stroll": {"priority": 6, "speed_multiplier": 1.0}})
    return {"format_version": "1.16.0", "minecraft:entity": {
        "description": {"identifier": f"via:{nome}", "is_spawnable": True, "is_summonable": True,
                        "is_experimental": False}, "components": comuns}}


def _manifesto(nome, descricao, tipo, semente, depende=None):
    u = lambda s: str(uuid.uuid5(uuid.NAMESPACE_URL, f"via-movimento/{semente}/{s}"))
    m = {"format_version": 2,
         "header": {"name": nome, "description": descricao, "uuid": u(tipo), "version": [1, 5, 0],
                    "min_engine_version": [1, 16, 0]},
         "modules": [{"type": tipo, "uuid": u(tipo + "-modulo"), "version": [1, 5, 0]}]}
    if depende:
        m["dependencies"] = [{"uuid": u(depende), "version": [1, 5, 0]}]
    return m


NOMES = {"zumbi_palco": "Zumbi VIA (parado, atua)", "zumbi_vivo": "Zumbi VIA (anda e ataca)",
         "estalador_palco": "Estalador VIA (parado, atua)", "estalador_vivo": "Estalador VIA (anda e ataca)"}


def arquivos(animacoes, velocidade, titulo, semente, piscadas=(), controles_prontos=None, nomes=None, olha_sozinho=()):
    """{"recursos"|"comportamento": {caminho: conteúdo}} dos dois pacotes.

    `animacoes` = {entidade: animação} ou {entidade: {"parado", "anda", "ataque"}}; nome terminado em _palco fica
    parado. `piscadas` = entidades cuja animação já traz a piscada do vídeo. `controles_prontos` = {entidade:
    controlador} feito pela árvore de decisão (arvore.py); `velocidade` pode ser um número por entidade. `olha_sozinho` = entidades
    em que o clipe decide o olhar: a cabeça não segue o jogador."""
    nomes = nomes or {n: NOMES.get(n, n.replace("_", " ").capitalize()) for n in animacoes}
    j = lambda v: json.dumps(v, ensure_ascii=False, indent=1)
    textos = "".join(f"entity.via:{n}.name={t}\nitem.spawn_egg.entity.via:{n}.name=Gerar {t}\n" for n, t in nomes.items())
    todas = {"animation.via.olhar": animacao_do_olhar(), "animation.via.olhar_sem_piscar": animacao_do_olhar(False),
             "animation.via.so_pisca": animacao_do_olhar(segue=False)}
    controles, partes = {}, {}
    for n, a in animacoes.items():
        if "bones" in a:
            todas[f"animation.via.{n}"], partes[n] = a, ("",)
        else:
            todas.update({f"animation.via.{n}.{p}": x for p, x in a.items()})
            controles.update(controles_prontos[n] if controles_prontos and n in controles_prontos else controlador(n))
            partes[n] = tuple(a)
    rec = {"manifest.json": j(_manifesto(titulo, "Movimento extraído de vídeo (recursos)", "resources", semente)),
           "models/entity/via_zumbi.geo.json": j(geometria()),
           "animations/via_zumbi.animation.json": json.dumps({"format_version": "1.8.0", "animations": todas}, separators=(",", ":")),
           "render_controllers/via_zumbi.render_controllers.json": j({"format_version": "1.8.0", "render_controllers": {
               "controller.render.via_zumbi": {"geometry": "Geometry.default", "materials": [{"*": "Material.default"}],
                                               "textures": ["Texture.default"]}}}),
           "texts/languages.json": j(["en_US", "pt_BR"]), "texts/en_US.lang": textos, "texts/pt_BR.lang": textos}
    if controles:
        rec["animation_controllers/via.animation_controllers.json"] = j({"format_version": "1.10.0", "animation_controllers": controles})
    com = {"manifest.json": j(_manifesto(titulo, "Movimento extraído de vídeo (comportamento)", "data", semente,
                                         "resources"))}
    for n in nomes:
        cliente = _entidade_cliente(n, partes[n], n not in piscadas, n not in olha_sozinho)
        cliente["minecraft:client_entity"]["description"]["scripts"]["initialize"] = [
            "variable.via_ritmo = math.random(0.9, 1.1);"]         # cada um no seu ritmo: iguais, pareciam clones
        rec[f"entity/{n}.entity.json"] = j(cliente)
        com[f"entities/{n}.json"] = j(_entidade_servidor(n, velocidade[n] if isinstance(velocidade, dict) else velocidade))
    return {"recursos": rec, "comportamento": com}


def empacotar(pacotes, pasta, nome, titulo, leia):
    pasta = Path(pasta)
    with zipfile.ZipFile(pasta / f"{nome}.mcaddon", "w", zipfile.ZIP_DEFLATED) as z:
        for p, conteudo in pacotes.items():
            for c, v in conteudo.items():
                z.writestr(f"{nome}_{p}/{c}", v)
    with zipfile.ZipFile(pasta / f"{nome}.icmod", "w", zipfile.ZIP_DEFLATED) as z:
        onde = {"recursos": "resource", "comportamento": "behavior"}
        for p, conteudo in pacotes.items():
            for c, v in conteudo.items():
                z.writestr(f"{nome}/minecraft_packs/{onde[p]}/{nome}/{c}", v)
        z.writestr(f"{nome}/build.config", json.dumps({
            "defaultConfig": {"buildType": "develop", "api": "CoreEngine", "libraryDir": "lib/",
                              "resourcePacksDir": "minecraft_packs/resource/",
                              "behaviorPacksDir": "minecraft_packs/behavior/"},
            "buildDirs": [], "resources": [],
            "compile": [{"path": "main.js", "sourceType": "mod"}]}, indent=1))
        z.writestr(f"{nome}/main.js", "// As entidades e a animacao estao em minecraft_packs/.\n")
        z.writestr(f"{nome}/mod.info", json.dumps({"name": titulo, "author": "VIA Movimento", "version": "1.2",
                                                    "description": "Zumbi com movimento extraido de video"}))
        z.writestr(f"{nome}/config.json", json.dumps({"enabled": True}))
        z.writestr(f"{nome}/LEIA.txt", leia)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("pos", help="pasta com movimento_limpo.npz e pos_processo.json")
    a.add_argument("--saida", required=True)
    a.add_argument("--fps", type=float, required=True)
    a.add_argument("--de-quadro", type=int, default=0)
    a.add_argument("--ate-quadro", type=int)
    a.add_argument("--nome", default="zumbi_via")
    a.add_argument("--titulo", default="Zumbi VIA Movimento")
    a = a.parse_args(argv)
    npz = np.load(Path(a.pos) / "movimento_limpo.npz")
    ossos = json.loads((Path(a.pos) / "pos_processo.json").read_text(encoding="utf-8"))["ossos_m"]
    corte = slice(a.de_quadro, a.ate_quadro)
    P = npz["depois"][corte]
    rot = rotacoes(npz["pontos33"][corte])
    desl, avanco = deslocamentos(rot, ((P[:, 6] + P[:, 7]) / 2)[:, [0, 2]], ossos["coxa"] + ossos["canela"])
    ms = avanco * a.fps
    emenda = int(round(0.5 * a.fps))
    i, j = melhor_ciclo(rot, 0, len(rot), int(2.5 * a.fps), emenda)
    animacoes = {"zumbi_palco": animacao(*fechar(rot, desl, emenda), a.fps),
                 "zumbi_vivo": animacao(*fechar(rot[i:j], desl[i:j], emenda), a.fps)}
    # velocidade do atributo: chute que precisa de conferência no jogo (o jogo não a dá em m/s). Com 0,096 a entidade
    # girou e não saiu do lugar na gravação de teste, daí o mínimo.
    velocidade = round(float(np.clip(np.sqrt(max(ms, 0.05) / 43.0), 0.14, 0.25)), 3)
    nao_medido = json.loads((Path(a.pos) / "pos_processo.json").read_text(encoding="utf-8")).get(
        "nao_medido", ["rodada antiga: não diz o que foi conferido"])
    for falta in nao_medido:
        print(f"ATENÇÃO, o mod sai sem esta prova: {falta}")
    pacotes = arquivos(animacoes, velocidade, a.titulo, a.nome)
    pasta = Path(a.saida)
    pasta.mkdir(parents=True, exist_ok=True)
    relato = {"nao_medido": nao_medido, "avanco_do_ator_m_s_do_jogo": round(float(ms), 2), "atributo_de_velocidade": velocidade,
              "palco_s": animacoes["zumbi_palco"]["animation_length"],
              "vivo_s": animacoes["zumbi_vivo"]["animation_length"], "vivo_quadros": [a.de_quadro + i, a.de_quadro + j]}
    (pasta / "minecraft.json").write_text(json.dumps(relato, ensure_ascii=False, indent=1), encoding="utf-8")
    (pasta / "animacoes.json").write_text(json.dumps(animacoes), encoding="utf-8")
    empacotar(pacotes, pasta, a.nome, a.titulo,
              "Ovos: 'Zumbi VIA (parado, atua)' e 'Zumbi VIA (anda e ataca)'.\n"
              "Comandos: /summon via:zumbi_palco   /summon via:zumbi_vivo\n")
    print(json.dumps(relato, ensure_ascii=False))
    return rot, desl, animacoes


if __name__ == "__main__":
    main()
