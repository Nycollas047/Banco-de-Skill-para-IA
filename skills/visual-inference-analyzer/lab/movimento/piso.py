"""Chão com a câmera inclinada: a grade sai das juntas do piso (duas direções em ângulo reto).

Como as partes se encaixam:
    linhas do piso em duas direções → dois pontos de fuga → lente e inclinação da câmera
    + uma altura conhecida (uma pessoa em pé) → altura da câmera
    → mesma interface de chao.Camera (grade, distância, altura acima do piso)

Supõe piso plano, as duas direções em ângulo reto e o centro óptico no meio do quadro. "Distância" é a
horizontal, sobre o piso: o corpo em pé é tratado como um plano vertical a essa distância.
"""
import numpy as np


class CameraInclinada:
    """`base` = colunas e1, e2 (no chão) e n (para cima), em coordenadas da câmera (x direita, y baixo, z frente)."""

    def __init__(self, largura, altura, focal, base, altura_m):
        self.larg, self.alt, self.f, self.h = largura, altura, float(focal), float(altura_m)
        self.c = np.array([largura / 2, altura / 2])
        self.cx, self.rumo = largura / 2, 0.0
        self.base = np.asarray(base, float)
        self.e1, self.e2, self.n = self.base.T
        g = np.array([0.0, 0.0, 1.0]) - self.n[2] * self.n     # para a frente, rente ao piso
        self.g = g / np.linalg.norm(g)
        a, b = self.horizonte()
        self.hy = float((a[1] + b[1]) / 2)
        self.ladrilho, self.deslocamento = None, (0.0, 0.0)  # lado do piso e posição das juntas, quando medidos

    def raio(self, ponto):
        p = (np.asarray(ponto, float) - self.c) / self.f
        return np.concatenate((p, np.ones(p.shape[:-1] + (1,))), axis=-1)

    def projetar(self, x):
        x = np.asarray(x, float)
        return x[..., :2] / x[..., 2:] * self.f + self.c

    def inclinar(self, pontos):
        return np.asarray(pontos, float)

    def horizonte(self):
        """Dois pontos (nas bordas do quadro) da linha do horizonte."""
        saida = []
        for x in (0.0, float(self.larg)):
            px = (x - self.c[0]) / self.f
            py = -(self.n[0] * px + self.n[2]) / self.n[1]
            saida.append((x, py * self.f + self.c[1]))
        return np.array(saida)

    # "Distância" aqui é a horizontal (sobre o piso). Uma pessoa em pé ocupa um plano vertical a essa distância;
    # com a câmera inclinada, a profundidade ao longo do eixo muda da cabeça aos pés e não serve.
    def distancia(self, ponto):
        """Distância horizontal (m) do ponto do chão que aparece neste pixel; None no horizonte ou acima."""
        r = self.raio(ponto)
        desce = float(self.n @ r)
        return float(self.g @ r * -self.h / desce) if desce < -1e-6 else None

    def de_profundidade(self, ponto, z):
        """Distância horizontal de um ponto visto em `ponto` à profundidade `z` (ao longo do eixo da câmera)."""
        return float(z * (self.g @ self.raio(ponto)))

    def _no_plano(self, ponto, distancia):
        r = self.raio(ponto)
        return r * distancia / float(self.g @ r)

    def altura(self, ponto, distancia):
        """Metros acima do piso de um ponto da tela, no plano vertical a essa distância."""
        return float(self.n @ self._no_plano(ponto, distancia) + self.h)

    def abaixo(self, ponto, distancia):
        """(altura acima do piso, pixel do chão na vertical abaixo)."""
        x = self._no_plano(ponto, distancia)
        altura = float(self.n @ x + self.h)
        return altura, self.projetar(x - altura * self.n)

    def linhas(self, passo=0.5, longe=10.0):
        origem = -self.h * self.n
        passo = self.ladrilho or passo                        # com o piso medido, a grade cai sobre as juntas
        longe = min(longe, 6.0)                               # mais longe as linhas viram borrão
        t = np.linspace(-12, 12, 481)[:, None]
        saida = []
        for eixo, outro, fase in ((self.e1, self.e2, self.deslocamento[0]), (self.e2, self.e1, self.deslocamento[1])):
            for i in np.arange(-24, 25):
                pts = origem + outro * (fase + i * passo) + eixo * t
                vale = (pts[:, 2] > 0.3) & (pts[:, 2] < longe)
                if vale.sum() > 1:
                    px = self.projetar(pts[vale])
                    dentro = (np.abs(px - self.c) < (self.larg, self.alt)).all(axis=1)
                    if dentro.sum() > 1:
                        saida.append(px[dentro])
        return saida


def _fuga(linhas, centro, escala):
    """Ponto de fuga (homogêneo, relativo ao centro) de duas ou mais retas [(p0, p1), ...] em pixels."""
    m = []
    for a, b in linhas:
        a, b = (np.asarray(a) - centro) / escala, (np.asarray(b) - centro) / escala
        reta = np.cross([*a, 1.0], [*b, 1.0])
        m.append(reta / np.linalg.norm(reta[:2]) * np.linalg.norm(b - a))
    v = np.linalg.svd(np.array(m))[2][-1]
    return np.array([v[0] * escala, v[1] * escala, v[2]])


def _juntas(camera, piso, pct):
    """(lado do piso em m ou None, deslocamento das juntas) a partir das retas marcadas, que são juntas."""
    lados, fases = [], []
    for chave, outro in (("a", camera.e2), ("b", camera.e1)):
        pos = []
        for reta in piso[chave]:
            v = []
            for p in (np.array(reta[:2]) * pct, np.array(reta[2:]) * pct):
                r = camera.raio(p)
                if camera.n @ r < -1e-6:                        # o ponto do piso que aparece ali
                    v.append(float(outro @ (r * -camera.h / (camera.n @ r))))
            if v:
                pos.append(float(np.mean(v)))
        pos.sort()
        fases.append(pos[0] if pos else 0.0)
        lados += [d for d in np.diff(pos) if d > 0.1]        # a mesma junta marcada duas vezes não conta
    if not lados:
        return None, (0.0, 0.0)
    menor = min(lados)
    lado = float(np.mean([d / round(d / menor) for d in lados]))  # juntas puladas contam como vários pisos
    return lado, tuple(fases)


def calibrar(largura, altura, marcas):
    """marcas: {"piso": {"a": [[x1,y1,x2,y2],...], "b": [...]}, "referencia": {"pe", "topo", "metros"}}, em %."""
    pct = np.array([largura / 100, altura / 100])
    centro = np.array([largura / 2, altura / 2])
    piso = marcas["piso"]
    if len(piso["a"]) < 2 or len(piso["b"]) < 2:
        raise SystemExit("O piso precisa de duas ou mais retas em cada direção.")
    fugas = [_fuga([(np.array(l[:2]) * pct, np.array(l[2:]) * pct) for l in piso[k]], centro, largura) for k in "ab"]
    a, b = fugas
    produto = -(a[:2] @ b[:2]) / (a[2] * b[2]) if abs(a[2] * b[2]) > 1e-12 else -1.0
    if "focal_larguras" in marcas:
        f = marcas["focal_larguras"] * largura
    elif produto > 0:
        f = float(np.sqrt(produto))
    else:
        raise SystemExit("As retas do piso não dão uma lente possível: confira as marcas ou informe focal_larguras.")
    direcoes = [np.array([v[0] / f, v[1] / f, v[2]]) for v in fugas]
    e1, e2 = (d / np.linalg.norm(d) for d in direcoes)
    desvio = float(np.degrees(np.arcsin(abs(e1 @ e2))))
    e2 = e2 - (e1 @ e2) * e1
    e2 /= np.linalg.norm(e2)
    n = np.cross(e1, e2)
    pe = (np.array(marcas["referencia"]["pe"]) * pct - centro) / f
    topo = (np.array(marcas["referencia"]["topo"]) * pct - centro) / f
    pe, topo = np.array([*pe, 1.0]), np.array([*topo, 1.0])
    if n @ pe > 0:                                          # o chão fica abaixo da câmera
        e2, n = -e2, -n
    chao_pe = pe / -(n @ pe)                                # com a câmera a 1 m do chão
    u, v = np.cross(topo, chao_pe), np.cross(topo, n)
    alto = -(u @ v) / (v @ v)                               # altura da pessoa nessa escala
    if alto <= 0:
        raise SystemExit("A referência precisa ter o topo acima do pé.")
    h = marcas["referencia"]["metros"] / alto
    camera = CameraInclinada(largura, altura, f, np.stack((e1, e2, n), 1), h)
    camera.ladrilho, camera.deslocamento = _juntas(camera, piso, pct)
    relato = {"modelo": "câmera inclinada", "focal_larguras": round(f / largura, 2),
              "focal_equivalente_mm": round(float(43.27 * f / np.hypot(largura, altura))),
              "inclinacao_graus": round(float(np.degrees(np.arcsin(-n[2]))), 1),
              "giro_graus": round(float(np.degrees(np.arctan2(n[0], -n[1]))), 1),
              "altura_camera_m": round(float(h), 2), "desvio_do_angulo_reto_graus": round(desvio, 1),
              "supostos": f"altura de referência {marcas['referencia']['metros']} m; piso plano em ângulo reto"}
    if camera.ladrilho:
        relato["lado_do_piso_m"] = round(camera.ladrilho, 2)
    if marcas.get("verticais"):
        erros = []
        for l in marcas["verticais"]:
            p0, p1 = np.array(l[:2]) * pct - centro, np.array(l[2:]) * pct - centro
            fuga = f * n[:2] - p0 * n[2]                     # direção, na tela, para o ponto de fuga vertical
            d = p1 - p0
            erros.append(np.degrees(np.arccos(min(1.0, abs(d @ fuga) / np.linalg.norm(d) / np.linalg.norm(fuga)))))
        relato["erro_das_verticais_graus"] = round(float(np.median(erros)), 1)
    return camera, relato
