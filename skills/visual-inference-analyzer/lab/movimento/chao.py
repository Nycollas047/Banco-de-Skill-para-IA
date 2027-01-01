"""Horizonte, grade no chão e altura acima do piso, para uma tomada de câmera quase nivelada.

Como as partes se encaixam:
    marcas num quadro de referência (retas e uma altura conhecida)
      → calibrar(): horizonte, rumo da grade, altura da câmera (usa o analisador de perspectiva da VIA)
      → acompanhar(): como o chão se move na tela do quadro de referência para os outros
      → grade, horizonte e altura de pés, mãos e quadril acima do piso

O que é medido e o que é suposto:
- horizonte e rumo saem das retas marcadas;
- a escala em metros vem de UMA altura informada (uma pessoa ou um objeto), que é uma suposição;
- a lente (focal) é informada; errar nela muda as distâncias para o fundo, pouco as alturas;
- uma imagem só não diz a distância de quem está no ar: a altura vale no plano vertical do ponto de apoio
  informado (`plano`), e erra se a pessoa estiver bem à frente ou atrás dele.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import juntas
import piso

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "scripts"))
from via import perspective  # noqa: E402
from via.analyzers import optical_flow  # noqa: E402
from via.analyzers.registration import (  # noqa: E402
    _fit_homography, _params, _source_coordinates, estimate_similarity, warp_to_reference,
)


class Camera:
    """Câmera nivelada (com um pouco de giro) sobre um chão plano. Pixels do quadro de referência ↔ metros."""

    def __init__(self, largura, altura, horizonte_y, giro, focal, altura_m, rumo):
        self.cx, self.hy, self.f, self.h = largura / 2, float(horizonte_y), float(focal), float(altura_m)
        self.giro, self.rumo = float(giro), float(rumo)
        c, s = np.cos(self.giro), np.sin(self.giro)
        self.r = np.array([[c, -s], [s, c]])

    def nivelar(self, pontos):
        """Tira o giro da câmera: depois disso o horizonte é a linha y = horizonte."""
        return (np.asarray(pontos, float) - (self.cx, self.hy)) @ self.r + (self.cx, self.hy)

    def inclinar(self, pontos):
        return (np.asarray(pontos, float) - (self.cx, self.hy)) @ self.r.T + (self.cx, self.hy)

    def do_chao(self, x, z):
        """Metros no chão (x para a direita, z para longe) → pixels."""
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        return self.inclinar(np.stack((self.cx + self.f * x / z, self.hy + self.f * self.h / z), axis=-1))

    def distancia(self, ponto):
        """Distância (z, em metros) de um ponto da tela que está NO CHÃO; None no horizonte ou acima."""
        v = self.nivelar(ponto)[1] - self.hy
        return float(self.f * self.h / v) if v > 1 else None

    def altura(self, ponto, z):
        """Metros acima do chão de um ponto da tela, supondo que ele está à distância `z`."""
        return float(self.h - (self.nivelar(ponto)[..., 1] - self.hy) * z / self.f)

    def de_profundidade(self, ponto, z):
        return float(z)                                       # câmera nivelada: distância e profundidade coincidem

    def no_espaco(self, pontos, distancia, profundidade):
        """(direita, acima do piso, para longe) em metros. Direita e altura saem do plano vertical à `distancia`
        (um número, ou um por ponto); "para longe" sai da profundidade estimada de cada ponto."""
        p, z = self.nivelar(pontos), np.asarray(distancia, float)
        longe = np.broadcast_to(np.asarray(profundidade, float), p.shape[:-1])
        return np.stack(((p[..., 0] - self.cx) * z / self.f, self.h - (p[..., 1] - self.hy) * z / self.f, longe), -1)

    def abaixo(self, ponto, z):
        """(altura acima do piso, pixel do chão na vertical abaixo) de um ponto visto à distância `z`."""
        chao = self.inclinar((self.nivelar(ponto)[0], self.hy + self.f * self.h / z))
        return self.altura(ponto, z), chao

    def horizonte(self):
        return self.inclinar(np.array([[0.0, self.hy], [2 * self.cx, self.hy]]))


def calibrar(quadro, marcas):
    """Quadro de referência (RGB) e marcas em porcentagem → (Camera, relato).

    marcas: {"linhas": {"x": [[x1,y1,x2,y2],...], "up": [...]}, "focal_larguras": 0.81,
             "referencia": {"pe": [x,y], "topo": [x,y], "metros": 1.7}, "plano": [x,y] (ponto no chão do movimento)}
    """
    alt, larg = quadro.shape[:2]
    if "piso" in marcas or "pessoas" in marcas:             # câmera inclinada ou multidão: ver piso.py
        return piso.calibrar(larg, alt, marcas)
    luma = np.asarray(Image.fromarray(quadro).convert("L").resize((larg * 2, alt * 2), Image.LANCZOS), np.float32) / 255
    out = perspective.solve(luma, {"lines": marcas["linhas"]}, reach=6.0)
    x, cima = out["directions"].get("x", {}), out["directions"].get("up", {})
    if x.get("state") not in ("converges", "loose"):
        raise SystemExit("As retas 'x' não se encontram num ponto de fuga: marque 3 ou mais retas paralelas da cena.")
    pv = out["_h"]["x"][:2] / out["_h"]["x"][2] / 2            # de volta à escala do quadro
    giro = 0.0
    if "up" in out["_h"] and cima.get("state") in ("parallel", "converges", "loose"):
        v = out["_h"]["up"]
        d = v[:2] / v[2] / 2 - (larg / 2, alt / 2) if abs(v[2]) > 1e-9 else v[:2].copy()
        d = d if d[1] > 0 else -d
        giro = float(np.arctan2(-d[0], d[1]))
    f = marcas.get("focal_larguras", 0.85) * larg
    # horizonte: a altura do ponto de fuga depois de tirar o giro
    c, s = np.cos(giro), np.sin(giro)
    rel = pv - (larg / 2, alt / 2)
    plano_x, plano_y = rel @ np.array([[c, -s], [s, c]])
    camera = Camera(larg, alt, alt / 2 + plano_y, giro, f, 1.0, np.arctan2(plano_x, f))
    pct = np.array([larg / 100, alt / 100])
    ref = marcas["referencia"]
    horizonte_retas = camera.hy
    if isinstance(ref, list) and len(ref) > 1:
        # duas alturas conhecidas resolvem o horizonte e a câmera; o giro sai do horizonte até o ponto de fuga
        a, b = [], []
        for r in ref:
            pe, topo = np.array(r["pe"]) * pct, np.array(r["topo"]) * pct
            a.append([pe[1] - topo[1], r["metros"]])
            b.append(r["metros"] * pe[1])
        h, hy = np.linalg.lstsq(np.array(a), np.array(b), rcond=None)[0]
        giro = float(np.arctan2(hy - pv[1], pv[0] - larg / 2)) if abs(pv[0] - larg / 2) > 1 else 0.0
        giro = giro if abs(giro) < np.pi / 2 else float(giro - np.sign(giro) * np.pi)
        camera = Camera(larg, alt, hy, giro, f, h, np.arctan2(pv[0] - larg / 2, f))
    else:
        ref = ref[0] if isinstance(ref, list) else ref
        pe, topo = (camera.nivelar(np.array(ref[k]) * pct)[1] for k in ("pe", "topo"))
        if not (pe > camera.hy and pe > topo):
            raise SystemExit("A referência precisa ter o pé abaixo do horizonte e abaixo do topo.")
        camera.h = float(ref["metros"] * (pe - camera.hy) / (pe - topo))
    if camera.h <= 0:
        raise SystemExit("As referências dão uma câmera abaixo do chão: confira os pontos marcados.")
    usadas = marcas["referencia"] if isinstance(marcas["referencia"], list) else [marcas["referencia"]]
    relato = {"horizonte_y_pct": round(100 * camera.hy / alt, 1),
              "horizonte_so_pelas_retas_y_pct": round(100 * horizonte_retas / alt, 1), "giro_graus": round(float(np.degrees(giro)), 2),
              "rumo_graus": round(float(np.degrees(camera.rumo)), 1), "altura_camera_m": round(camera.h, 2),
              "desacordo_retas_graus": x.get("disagreement_deg"),
              "supostos": f"focal {f / larg:.2f} larguras; alturas de {' e '.join(str(r['metros']) for r in usadas)} m; câmera nivelada"}
    return camera, relato


def acompanhar(quadros, referencia, de, ate, camera, caixas=None, ignorar_abaixo=0.88, perdoa=15):
    """{quadro: matriz 3×3 que leva pixels do quadro de referência ao quadro}, e o erro de cada passo.

    O passo de um quadro ao seguinte segue a textura abaixo do horizonte, fora das caixas de pessoas e da faixa de
    legenda. Sozinho ele acumula erro e a grade escorrega do piso, então onde há juntas visíveis cada quadro é
    preso a elas (`juntas.encaixar`). Sem junta por mais de `perdoa` quadros seguidos o acompanhamento para
    daquele lado: os quadros ficam FORA do resultado (sem chão), em vez de receber uma grade inventada.
    """
    alt, larg = quadros[0].shape[:2]
    cinza = {k: np.asarray(Image.fromarray(quadros[k]).convert("L"), np.float32) / 255 for k in range(de, ate + 1)}
    grade = optical_flow.grid_points(larg, alt, 14)[0]
    meio = camera.inclinar((camera.cx, camera.hy))
    horizonte_de = lambda m: transferir(m, meio)[1]
    linhas = juntas.amostras(linhas_da_grade(camera, longe=10.0))
    fundo = lambda m: horizonte_de(m) + 0.05 * alt
    presa = juntas.tem_juntas(cinza[referencia], linhas, (caixas or {}).get(referencia, []), fundo(np.eye(3)))
    inicial = np.eye(3)
    if presa:
        m = juntas.encaixar(cinza[referencia], inicial, linhas, (caixas or {}).get(referencia, []), fundo(inicial))
        inicial = inicial if m is None else m
    matrizes, erros = {referencia: inicial}, {}
    sorte = np.random.default_rng(0)
    for passo in (1, -1):
        k, atual, espera = referencia, inicial, {}
        while de <= k + passo <= ate:
            a, b = k, k + passo
            usar = (grade[:, 1] > horizonte_de(atual) - 0.12 * alt) & (grade[:, 1] < ignorar_abaixo * alt)
            for x0, y0, x1, y1 in (caixas or {}).get(a, []):
                usar &= ~((grade[:, 0] > x0 - 8) & (grade[:, 0] < x1 + 8) & (grade[:, 1] > y0 - 8) & (grade[:, 1] < y1 + 8))
            m, erro = passo_entre(cinza[a], cinza[b], grade[usar], sorte)
            atual, k = m @ atual, b
            erros[b] = erro
            if not presa:
                matrizes[b] = atual
                continue
            preso = juntas.encaixar(cinza[b], atual, linhas, (caixas or {}).get(b, []), fundo(atual))
            erro["na_junta"] = preso is not None
            if preso is None:
                espera[b] = atual
                if len(espera) > perdoa:
                    break
            else:
                atual = matrizes[b] = preso
                matrizes.update(espera)
                espera = {}
    return matrizes, erros


def passo_entre(a, b, pontos, sorte):
    """Homografia (RANSAC) de um quadro ao seguinte; identidade se não houver pontos bastantes."""
    if len(pontos) >= 12:
        fluxo, ok = optical_flow.track(optical_flow.pyramid(a), optical_flow.pyramid(b), pontos)
        p, q = pontos[ok].astype(float), (pontos[ok] + fluxo[ok]).astype(float)
        if len(p) >= 12:
            melhor = None
            for _ in range(250):
                i = sorte.choice(len(p), 4, replace=False)
                m = _fit_homography(p[i], q[i])
                if m is None:
                    continue
                dentro = np.linalg.norm(transferir(m, p) - q, axis=1) < 1.2
                if melhor is None or dentro.sum() > melhor.sum():
                    melhor = dentro
            if melhor is not None and melhor.sum() >= 12:
                m = _fit_homography(p[melhor], q[melhor])
                if m is not None:
                    erro = np.linalg.norm(transferir(m, p[melhor]) - q[melhor], axis=1)
                    return m, {"pontos": int(melhor.sum()), "de": int(len(p)), "px": round(float(np.median(erro)), 2)}
    return np.eye(3), {"pontos": 0, "de": int(len(pontos)), "px": None}


def ligar(a, b, pontos):
    """Matriz que leva pixels do quadro `a` ao quadro `b` de OUTRA tomada no mesmo lugar, ou None.

    Primeiro um encaixe de escala, giro e deslocamento da VIA; depois um ajuste pelos pontos do chão.
    Só aceita se os pontos concordarem: outra posição de câmera devolve None.
    """
    s = estimate_similarity(a, b)
    if not s.get("succeeded") or s["ncc"] < 0.5:
        return None
    alt, larg = a.shape
    p = _params(s["scale"], s["rotation_deg"], *s["shift_xy"])
    xs, ys = np.meshgrid(np.linspace(0, larg - 1, 5), np.linspace(0, alt - 1, 5))
    de = np.stack((xs.ravel(), ys.ravel()), 1)
    para = np.stack(_source_coordinates(p, (larg, alt), de[:, 0], de[:, 1]), 1)
    grosso = _fit_homography(de, para)
    alinhado, _ = warp_to_reference(b, s)
    fino, erro = passo_entre(a, alinhado.astype(np.float32), pontos, np.random.default_rng(0))
    if erro["px"] is None or erro["pontos"] < 0.35 * erro["de"]:
        return None
    return grosso @ fino


def transferir(m, pontos):
    p = np.asarray(pontos, float)
    h = p @ m[:2, :2].T + m[:2, 2]
    w = p @ m[2, :2] + m[2, 2]
    return h / np.where(np.abs(w) < 1e-9, 1e-9, w)[..., None]


def linhas_da_grade(camera, passo=0.5, meia_largura=6.0, perto=0.8, longe=14.0):
    """Polilinhas (pixels da referência) da grade no chão, alinhada ao rumo das retas marcadas."""
    if hasattr(camera, "linhas"):
        return camera.linhas(passo, longe)
    s, c = np.sin(camera.rumo), np.cos(camera.rumo)
    eixos = (np.array([s, c]), np.array([c, -s]))       # ao longo das retas, e perpendicular
    centro = np.array([0.0, 4.0])
    saida = []
    for eixo, outro in (eixos, eixos[::-1]):
        for i in np.arange(-24, 24 + 1e-9):
            t = np.linspace(-14, 14, 281)[:, None]
            pts = centro + outro * i * passo + eixo * t
            vale = (pts[:, 1] >= perto) & (pts[:, 1] <= longe) & (np.abs(pts[:, 0]) <= meia_largura)
            if vale.sum() > 1:
                saida.append(camera.do_chao(pts[vale, 0], pts[vale, 1]))
    return saida


def desenhar(d, camera, matriz, escala, linhas, largura_tela):
    """Grade e horizonte no quadro atual. `escala` leva pixels do vídeo à tela."""
    for linha in linhas:
        # ponto que, no quadro atual, ficou atrás da câmera (peso <= 0) riscaria o céu: a linha é cortada ali
        frente = np.asarray(linha, float) @ matriz[2, :2] + matriz[2, 2] > 0.2
        q = transferir(matriz, linha) * escala
        for trecho in np.split(np.arange(len(q)), np.flatnonzero(np.diff(frente.astype(np.int8))) + 1):
            if len(trecho) > 1 and frente[trecho[0]]:
                d.line([tuple(map(float, p)) for p in q[trecho]], fill=(90, 235, 255, 95), width=1)
    a, b = transferir(matriz, camera.horizonte()) * escala
    u = (b - a) / max(b[0] - a[0], 1e-6)
    d.line([tuple(a - u * (a[0])), tuple(a + u * (largura_tela - a[0]))], fill=(255, 225, 60, 230), width=2)


def apoio(camera, matriz, marcas, largura, altura):
    """Distância, em metros, do plano em que o movimento acontece (ponto no chão informado nas marcas)."""
    return camera.distancia(np.array(marcas["plano"]) * (largura / 100, altura / 100))


PARTES = {"pé E": (27, 29, 31), "pé D": (28, 30, 32), "mão E": (15, 19), "mão D": (16, 20), "quadril": (23, 24)}


def altura_de(camera, matriz, z, p):
    """(metros acima do chão, ponto na tela, ponto do chão abaixo na tela) de um ponto qualquer da pessoa."""
    h, chao = camera.abaixo(transferir(np.linalg.inv(matriz), p), z)
    return h, p, transferir(matriz, chao)


def alturas(camera, matriz, z, r, visto, pontos3d=None):
    """{parte: (metros acima do chão, ponto na tela, ponto do chão abaixo na tela)} das partes vistas.

    Pé usa o ponto mais baixo (tornozelo, calcanhar ou ponta); mão e quadril, a média. Com `pontos3d`, pé e mão
    são medidos à própria distância (`distancia_do_ponto`), não no plano do tronco.
    """
    volta = np.linalg.inv(matriz)
    saida = {}
    for nome, indices in PARTES.items():
        vistos = [i for i in indices if visto[i]]
        if not vistos:
            continue
        p = r["pontos"][vistos, :2]
        baixo = int(np.argmax(p[:, 1]))
        p = p[baixo] if nome.startswith("pé") else p.mean(0)
        distancia = z
        if pontos3d is not None and nome != "quadril":
            alvo = pontos3d[vistos][baixo] if nome.startswith("pé") else pontos3d[vistos].mean(0)
            distancia = float(distancia_do_ponto(camera, matriz, z, pontos3d[[23, 24]].mean(0), alvo))
        ref = transferir(volta, p)
        h, chao = camera.abaixo(ref, distancia)
        saida[nome] = (h, p, transferir(matriz, chao))
    return saida


TRONCO_POR_ALTURA = 0.29   # do quadril aos ombros, em fração da altura da pessoa (proporção usada como suposição)


def cobertura(especificacao, inicio_s, fps, n):
    """Por quadro: "grade", o motivo declarado para não ter grade, ou None (falta)."""
    estado = [None] * n
    indice = lambda t: int(round((t - inicio_s) * fps))
    for chave, lista in (("sem_chao", especificacao.get("sem_chao", [])), ("tomadas", especificacao.get("tomadas", []))):
        for t in lista:
            if chave == "sem_chao" and not str(t.get("motivo", "")).strip():
                raise SystemExit("Todo trecho em 'sem_chao' precisa de um motivo.")
            for k in range(max(0, indice(t["de_s"])), min(n - 1, indice(t["ate_s"])) + 1):
                estado[k] = "grade" if chave == "tomadas" else t["motivo"]
    return estado


def faltando(estado, inicio_s, fps):
    """Trechos sem grade e sem motivo, em segundos do vídeo original."""
    trechos = []
    for k, e in enumerate(estado):
        if e is None:
            if trechos and trechos[-1][1] == k - 1:
                trechos[-1][1] = k
            else:
                trechos.append([k, k])
    return [(round(inicio_s + a / fps, 3), round(inicio_s + b / fps, 3)) for a, b in trechos]


def preparar(quadros, especificacao, inicio_s, fps, trilhas):
    """{quadro: (camera, matriz)} das tomadas calibradas e um relato por tomada.

    Os tempos da especificação são do vídeo original; `inicio_s` é onde a leitura começou. As pessoas seguidas
    são tiradas dos pontos usados para acompanhar o chão.
    """
    alt, larg = quadros[0].shape[:2]
    n = len(quadros)
    indice = lambda t: int(round((t - inicio_s) * fps))
    caixas = {}
    for t in trilhas:
        for k, r in t.items():
            p = r["pontos"][:33, :2]
            caixas.setdefault(k, []).append((*p.min(0), *p.max(0)))
    cinza = lambda k: np.asarray(Image.fromarray(quadros[k]).convert("L"), np.float32) / 255
    saida, relatos, prontas = {}, [], []
    for i, t in enumerate(especificacao["tomadas"]):
        ref, de, ate = indice(t["quadro_s"]), max(0, indice(t["de_s"])), min(n - 1, indice(t["ate_s"]))
        prontas.append(None)
        if not (de <= ref <= ate):
            continue
        if "mesma_camera_de" in t:
            base = prontas[t["mesma_camera_de"]]
            if base is None:
                continue
            camera, base_ref, relato = base[0], base[1], {"calibracao": f"herdada da tomada {t['mesma_camera_de']}"}
            grade = optical_flow.grid_points(larg, alt, 14)[0]
            usar = (grade[:, 1] > camera.hy) & (grade[:, 1] < 0.88 * alt)
            for x0, y0, x1, y1 in caixas.get(base_ref, []):
                usar &= ~((grade[:, 0] > x0 - 8) & (grade[:, 0] < x1 + 8) & (grade[:, 1] > y0 - 8) & (grade[:, 1] < y1 + 8))
            ligacao = ligar(cinza(base_ref), cinza(ref), grade[usar])
            if ligacao is None:
                relatos.append({"tomada": t["nome"], "erro": "não encaixa na tomada de origem: marque-a à parte"})
                continue
        else:
            camera, relato = calibrar(quadros[ref], t)
            ligacao = np.eye(3)
        prontas[i] = (camera, ref)
        if t.get("camera_segue"):
            # A câmera anda junto com a pessoa, na mesma altura e inclinação: a calibração vale direto em cada
            # quadro. Acompanhar o piso aqui faria as alturas serem calculadas da posição onde a câmera já não está.
            matrizes, erros = {k: np.eye(3) for k in range(de, ate + 1)}, {}
            relato["camera_segue"] = "declarado: grade presa à câmera, não aos ladrilhos; distância vale por quadro"
        else:
            matrizes, erros = acompanhar(quadros, ref, de, ate, camera, caixas)
        for k, m in matrizes.items():
            saida[k] = (camera, m @ ligacao)
        px = [e["px"] for e in erros.values() if e["px"] is not None]
        relato.update(tomada=t["nome"], quadros=[de, ate], passos_sem_pontos=len(erros) - len(px),
                      erro_mediano_px=round(float(np.median(px)), 2) if px else None,
                      presa_nas_juntas=any("na_junta" in e for e in erros.values()),
                      quadros_sem_grade=(ate - de + 1) - len(matrizes))
        relatos.append(relato)
    return saida, relatos


def distancia_do_ponto(camera, matriz, z, centro, pontos):
    """Distância horizontal de cada ponto do corpo: a do tronco (`z`) mais quanto ele está à frente ou atrás.

    `centro` (o quadril) e `pontos` são (x, y, fundo) em pixels do vídeo. Sem isto, o pé que vai para trás
    aparece mais alto na tela e sai como se estivesse no ar. Depende da profundidade estimada pelo modelo.
    """
    volta = np.linalg.inv(matriz)
    centro = np.asarray(centro, float)
    profundidade = z / camera.de_profundidade(transferir(volta, centro[:2]), 1.0)

    def longe(p):
        p = np.asarray(p, float)
        ref = transferir(volta, p[..., :2])
        return camera.no_espaco(ref, z, profundidade * (1 + p[..., 2] / camera.f))[..., 2]
    return np.maximum(z + longe(pontos) - longe(centro), 0.3)


def para_o_piso(camera, matriz, z, centro, escala=1.0):
    """Função que leva o corpo desenhado na tela (x, y e fundo estimado) a metros alinhados ao piso.

    Saída (direita, para BAIXO com o piso em 0, para longe), a mesma orientação da tela. `z` é a distância
    horizontal da pessoa, `centro` um ponto dela na tela do vídeo, `escala` o quanto a tela ampliou o vídeo.
    Com `centro` em (x, y, fundo), cada ponto usa a própria distância (`distancia_do_ponto`); só com (x, y),
    todos ficam no plano vertical à distância `z`.
    """
    volta = np.linalg.inv(matriz)
    centro = np.asarray(centro, float)
    profundidade = z / camera.de_profundidade(transferir(volta, centro[:2]), 1.0)

    def converter(pontos):
        p = np.asarray(pontos, float)[..., :3] / escala
        distancia = distancia_do_ponto(camera, matriz, z, centro, p) if centro.size == 3 else z
        ref = transferir(volta, p[..., :2])
        metros_ = camera.no_espaco(ref, distancia, profundidade * (1 + p[..., 2] / camera.f))
        return metros_ * (1, -1, 1)
    return converter


def distancias(trilha, pontos3d, visto, camera_por_quadro, altura_pessoa, janela=4, tronco=TRONCO_POR_ALTURA):
    """{quadro: metros até a pessoa}, pelo tamanho do tronco na tela (vale no ar também), com mediana móvel."""
    cruas = {}
    for k, p in pontos3d.items():
        if k not in camera_por_quadro or not (visto[k][[23, 24]].any() and visto[k][[11, 12]].any()):
            continue
        ombros, quadril = (p[11] + p[12])[:2] / 2, (p[23] + p[24])[:2] / 2
        px = np.linalg.norm((p[11] + p[12]) / 2 - (p[23] + p[24]) / 2)
        if px > 5:
            camera, matriz = camera_por_quadro[k]
            meio = transferir(np.linalg.inv(matriz), (ombros + quadril) / 2)
            cruas[k] = camera.de_profundidade(meio, camera.f * tronco * altura_pessoa / px)
    return {k: float(np.median([cruas[j] for j in range(k - janela, k + janela + 1) if j in cruas])) for k in cruas}


def limite_do_chao(camera, matriz, r, visto):
    """Maior distância em que nenhum pé fica abaixo do piso: a do ponto do chão sob o pé mais baixo na tela."""
    volta = np.linalg.inv(matriz)
    limites = []
    for nome, indices in PARTES.items():
        vistos = [i for i in indices if nome.startswith("pé") and visto[i]]
        if vistos:
            p = r["pontos"][vistos, :2]
            z = camera.distancia(transferir(volta, p[np.argmax(p[:, 1])]))
            if z is not None:
                limites.append(z)
    return min(limites) if limites else None


def tronco_da_referencia(camera, matriz, pe, pontos3d, altura_pessoa):
    """Proporção do tronco medida na própria pessoa em pé da calibração; None se sair do que um corpo tem.

    `pe` está nas coordenadas do quadro de referência; `pontos3d`, nas do quadro medido."""
    distancia = camera.distancia(pe)
    if distancia is None:
        return None
    p = pontos3d
    ombros, quadril = (p[11] + p[12]) / 2, (p[23] + p[24]) / 2
    meio = transferir(np.linalg.inv(matriz), (ombros + quadril)[:2] / 2)
    profundidade = distancia / camera.de_profundidade(meio, 1.0)
    razao = float(np.linalg.norm(ombros - quadril) * profundidade / (camera.f * altura_pessoa))
    return razao if 0.22 <= razao <= 0.38 else None


def metros(v):
    return f"{v:.2f}".replace(".", ",") + " m"


def grafico(serie, k, largura, altura=170, maximo=2.0, tomada=None, quem=""):
    """Altura do quadril e do pé mais baixo ao longo da tomada em que o quadro `k` está.

    `serie` = {quadro: (quadril, pé)}; `tomada` = (primeiro, último) quadro, para não emendar duas pessoas."""
    from PIL import ImageDraw
    import saida
    img = Image.new("RGB", (largura, altura), saida.FUNDO)
    d = ImageDraw.Draw(img)
    fonte = saida.fonte(16)
    d.text((14, 6), "altura acima do chão (estimada)" + (f" · {quem}" if quem else ""), fill=(225, 228, 238), font=saida.fonte(18, True))
    d.text((420, 8), "quadril", fill=(255, 196, 30), font=fonte)
    d.text((500, 8), "pé mais baixo", fill=(90, 235, 255), font=fonte)
    if k not in serie:
        d.text((14, 70), "sem chão calibrado ou sem pessoa medida neste quadro", fill=(150, 155, 170), font=fonte)
        return img
    primeiro, ultimo = tomada or (min(serie), max(serie))
    da_tomada = [j for j in serie if primeiro <= j <= ultimo]
    de, ate = min(da_tomada), max(da_tomada)
    x = lambda q: 60 + (largura - 80) * (q - de) / max(ate - de, 1)
    y = lambda v: altura - 14 - (altura - 50) * min(max(v, 0), maximo) / maximo
    for v in (0, 0.5, 1.0, 1.5, 2.0):
        d.line([(60, y(v)), (largura - 20, y(v))], fill=(70, 74, 90) if v else (170, 175, 190), width=1)
        d.text((14, y(v) - 9), metros(v), fill=(150, 155, 170), font=saida.fonte(13))
    for indice, cor in ((0, (255, 196, 30)), (1, (90, 235, 255))):
        anterior = None
        for q in range(de, ate + 1):
            v = serie.get(q, (None, None))[indice]
            if v is None:
                anterior = None
                continue
            if anterior:
                d.line([anterior, (x(q), y(v))], fill=cor, width=3)
            anterior = (x(q), y(v))
    d.line([(x(k), 34), (x(k), altura - 8)], fill=(255, 255, 255), width=1)
    return img
