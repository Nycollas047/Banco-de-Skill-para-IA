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

    def no_espaco(self, pontos, distancia, profundidade):
        """(direita, acima do piso, para longe) em metros. "Para cima" é a normal do piso, não a vertical da tela.

        Direita e altura saem do plano vertical à `distancia` (um número, ou um por ponto: ver
        `chao.distancia_do_ponto`). A `profundidade` não entra neles, porque o erro de profundidade num raio que
        desce vira erro de altura. "Para longe" usa a `profundidade` estimada de cada ponto
        ao longo do eixo da câmera: é o que endireita quem está em pé sob uma câmera inclinada."""
        r = self.raio(pontos)
        x = r * (np.asarray(distancia, float) / (r @ self.g))[..., None]
        longe = np.asarray(profundidade, float) * (r @ self.g)
        return np.stack((x @ np.cross(-self.n, self.g), x @ self.n + self.h, longe), -1)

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
        # mais longe as linhas viram borrão; com lente fechada o chão visível começa longe, e o limite acompanha
        perto = self.distancia(np.array([self.c[0], self.alt], float))
        longe = min(longe, max(6.0, 3 * perto) if perto else 6.0)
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


PESSOA_MEDIANA_M = 1.65   # suposição para quando só há anônimos no quadro


def ajustar_pessoas(caixas):
    """Caixas (x0, y0, x1, y1) em pixels de pessoas em pé → (y do horizonte, altura da câmera em alturas de pessoa,
    resíduo relativo). Numa câmera quase nivelada a altura na tela cresce em linha reta com a descida do pé:
    altura_px = (y_pé − y_horizonte) × altura_da_pessoa / altura_da_câmera. O ajuste ignora quem foge da reta."""
    p = np.array([[c[3], c[3] - c[1]] for c in caixas], float)
    if len(p) < 6:
        raise SystemExit("São precisas 6 ou mais pessoas em pé, de corpo inteiro e a distâncias diferentes.")
    dy = p[None, :, 0] - p[:, None, 0]                       # Theil–Sen: a mediana das retas entre pares
    pares = np.triu(np.abs(dy) > 0.03 * p[:, 0].max(), 1)
    if not pares.any():
        raise SystemExit("As pessoas marcadas estão todas à mesma distância.")
    k = float(np.median((p[None, :, 1] - p[:, None, 1])[pares] / dy[pares]))
    if k <= 0:
        raise SystemExit("A altura na tela não cresce com a proximidade: confira as caixas.")
    yh = float(np.median(p[:, 0] - p[:, 1] / k))
    return yh, 1 / k, float(np.median(np.abs(p[:, 1] - k * (p[:, 0] - yh)) / p[:, 1]))


VARIACAO_ACEITA = 0.12          # das alturas estimadas em torno da mediana
PERTO_LONGE_ACEITO = 1.18       # quanto a altura estimada pode mudar do terço de perto ao terço de longe


def calibrar(largura, altura, marcas):
    """marcas: {"piso": {"a": [[x1,y1,x2,y2],...], "b": [...]}, "referencia": {"pe", "topo", "metros"}}, em %.

    Com uma reta só em "b" (faixa de pedestre: a linha onde as listras acabam), supõe a câmera sem giro: o
    horizonte passa deitado pelo ponto de fuga de "a". Sem ninguém de altura conhecida, "altura_camera_m" serve no
    lugar de "referencia".

    Multidão: "pessoas": [[x0,y0,x1,y1],...] (caixas de corpo inteiro, em %) dá o horizonte e a altura da câmera,
    supondo que a pessoa do meio mede "altura_pessoa_m" (1.65). Com listras, o horizonte passa pelo ponto de fuga
    delas; sem retas em "a", a grade segue a câmera e "focal_larguras" é obrigatório."""
    pct = np.array([largura / 100, altura / 100])
    centro = np.array([largura / 2, altura / 2])
    piso = {"a": [], "b": [], **marcas.get("piso", {})}
    caixas = [np.array(c, float) * [*pct, *pct] for c in marcas.get("pessoas", [])]
    yh_pessoas = ajustar_pessoas(caixas) if caixas else None
    so_pessoas = bool(caixas) and len(piso["a"]) < 2
    if not so_pessoas and (len(piso["a"]) < 2 or len(piso["b"]) < 1):
        raise SystemExit('O piso precisa de duas ou mais retas em "a" e ao menos uma em "b".')
    retas = {k: [(np.array(l[:2]) * pct, np.array(l[2:]) * pct) for l in piso[k]] for k in "ab"}
    sem_giro = False
    if so_pessoas:
        if "focal_larguras" not in marcas:
            raise SystemExit("Só com pessoas a lente não sai do quadro: informe focal_larguras.")
        fugas = None
        produto = -1.0
    else:
        a = _fuga(retas["a"], centro, largura)
        if len(retas["b"]) == 1:
            p, q = (ponto - centro for ponto in retas["b"][0])
            if abs(a[2]) < 1e-9 or abs(q[1] - p[1]) < 1e-9:
                raise SystemExit("Com uma reta só em \"b\", as retas de \"a\" precisam convergir e a de \"b\" subir.")
            va = a[:2] / a[2]
            giro = 0.0                                         # inclinação do horizonte: dy/dx
            if yh_pessoas and abs(va[0]) > 1:
                giro = (va[1] - (yh_pessoas[0] - centro[1])) / va[0]
            sem_giro = not yh_pessoas
            t = (va[1] + giro * (p[0] - va[0]) - p[1]) / ((q[1] - p[1]) - giro * (q[0] - p[0]))
            b = np.array([*(p + (q - p) * t), 1.0])
        else:
            b = _fuga(retas["b"], centro, largura)
        fugas = [a, b]
        produto = -(a[:2] @ b[:2]) / (a[2] * b[2]) if abs(a[2] * b[2]) > 1e-12 else -1.0
    if "focal_larguras" in marcas:
        f = marcas["focal_larguras"] * largura
    elif produto > 0:
        f = float(np.sqrt(produto))
    else:
        raise SystemExit("As retas do piso não dão uma lente possível: confira as marcas ou informe focal_larguras.")
    if fugas is None:                                      # nivelada de lado: a grade segue a câmera
        sobe = (yh_pessoas[0] - centro[1]) / f
        e1, e2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, sobe, 1.0]) / np.hypot(sobe, 1.0)
        desvio = 0.0
    else:
        direcoes = [np.array([v[0] / f, v[1] / f, v[2]]) for v in fugas]
        e1, e2 = (d / np.linalg.norm(d) for d in direcoes)
        desvio = float(np.degrees(np.arcsin(abs(e1 @ e2))))
        e2 = e2 - (e1 @ e2) * e1
        e2 /= np.linalg.norm(e2)
    n = np.cross(e1, e2)

    def raio(p):
        return np.array([*(p - centro) / f, 1.0])

    if "referencia" in marcas:
        pares = [(raio(np.array(marcas["referencia"]["pe"]) * pct), raio(np.array(marcas["referencia"]["topo"]) * pct),
                  marcas["referencia"]["metros"])]
    else:
        metros = marcas.get("altura_pessoa_m", PESSOA_MEDIANA_M)
        pares = [(raio(np.array([(c[0] + c[2]) / 2, c[3]])), raio(np.array([(c[0] + c[2]) / 2, c[1]])), metros)
                 for c in caixas]
    embaixo = pares[0][0] if pares else raio(retas["a"][0][0])  # sem pessoas: o fim de uma reta está no chão
    if n @ embaixo > 0:                                     # o chão fica abaixo da câmera
        e2, n = -e2, -n
    alturas, longes = [], []
    for pe, topo, metros in pares:
        if n @ pe >= -1e-6:                                 # pé no horizonte ou acima: não serve
            continue
        chao_pe = pe / -(n @ pe)                            # com a câmera a 1 m do chão
        u, v = np.cross(topo, chao_pe), np.cross(topo, n)
        alto = -(u @ v) / (v @ v)                           # altura da pessoa nessa escala
        if alto > 0:
            alturas.append(metros / alto)
            longes.append(float(np.linalg.norm(chao_pe - (n @ chao_pe) * n)))
    if "referencia" in marcas:
        if not alturas:
            raise SystemExit("A referência precisa ter o pé abaixo do horizonte e o topo acima do pé.")
        h = alturas[0]
        suposto = f"altura de referência {marcas['referencia']['metros']} m; piso plano em ângulo reto"
    elif caixas:
        if len(alturas) < 6:
            raise SystemExit("Menos de 6 pessoas ficam com o pé abaixo do horizonte: confira as caixas.")
        h = float(np.median(alturas))
        suposto = f"pessoa mediana de {metros} m; piso plano"
        if fugas is None:
            suposto += "; câmera sem giro; grade alinhada à câmera, não ao piso; lente informada"
    else:
        h = marcas["altura_camera_m"]
        suposto = f"câmera a {h} m do chão; piso plano em ângulo reto"
    if sem_giro:
        suposto += "; câmera sem giro"
    camera = CameraInclinada(largura, altura, f, np.stack((e1, e2, n), 1), h)
    if fugas is not None and marcas.get("juntas", True):   # "juntas": false = as retas só dão a direção
        camera.ladrilho, camera.deslocamento = _juntas(camera, piso, pct)
    relato = {"modelo": "câmera inclinada", "focal_larguras": round(f / largura, 2),
              "focal_equivalente_mm": round(float(43.27 * f / np.hypot(largura, altura))),
              "inclinacao_graus": round(float(np.degrees(np.arcsin(-n[2]))), 1),
              "giro_graus": round(float(np.degrees(np.arctan2(n[0], -n[1]))), 1),
              "altura_camera_m": round(float(h), 2), "desvio_do_angulo_reto_graus": round(desvio, 1),
              "supostos": suposto}
    if camera.ladrilho:
        relato["lado_do_piso_m"] = round(camera.ladrilho, 2)
    if caixas and "referencia" not in marcas:
        # coerência: a altura estimada de cada um não pode variar muito nem depender da distância. Pega caixas
        # erradas e gente sentada; NÃO pega o corte igual das pernas de todos (a câmera sai alta sem aviso).
        estimada = np.array([metros * h / x for x in alturas])[np.argsort(longes)]
        terco = max(2, len(estimada) // 3)
        relato["pessoas"] = {"usadas": len(estimada),
                             "variacao_da_altura_pct": round(float(100 * np.median(np.abs(estimada - metros)) / metros)),
                             "perto_m": round(float(np.median(estimada[:terco])), 2),
                             "longe_m": round(float(np.median(estimada[-terco:])), 2)}
        razao = np.median(estimada[:terco]) / np.median(estimada[-terco:])
        if (np.median(np.abs(estimada - metros)) / metros > VARIACAO_ACEITA
                or not 1 / PERTO_LONGE_ACEITO <= razao <= PERTO_LONGE_ACEITO):
            raise SystemExit(f"Grade recusada: as alturas das pessoas não batem com este chão ({relato['pessoas']}). "
                             "Confira as caixas (pés escondidos, gente sentada) ou declare o trecho em sem_chao.")
    if marcas.get("verticais"):
        erros = []
        for l in marcas["verticais"]:
            p0, p1 = np.array(l[:2]) * pct - centro, np.array(l[2:]) * pct - centro
            fuga = f * n[:2] - p0 * n[2]                     # direção, na tela, para o ponto de fuga vertical
            d = p1 - p0
            erros.append(np.degrees(np.arccos(min(1.0, abs(d @ fuga) / np.linalg.norm(d) / np.linalg.norm(fuga)))))
        relato["erro_das_verticais_graus"] = round(float(np.median(erros)), 1)
    return camera, relato
