"""Confiança por braço e perna: diz quando um membro não deve ser usado, e por quê.

Só marca; os pontos crus não mudam. Estados: estimado, baixa_confianca (visto, mas com sinal de erro) e nao_sei
(encoberto ou fora do quadro). "estimado" quer dizer que nenhum sinal disparou, não que o ponto está certo.

Os limites saíram do ruído de um homem parado no vídeo de parkour (quadros 165-228, ~97 px; percentil 99:
pulo 0,10, comprimento 0,15, discordância 0,23 da altura do tronco), com folga por cima. Um vídeo só.
"""
import numpy as np

MEMBROS = {"braco_esq": (11, 13, 15), "braco_dir": (12, 14, 16),
           "perna_esq": (23, 25, 27), "perna_dir": (24, 26, 28)}
ROTULOS = {"braco_esq": "braço E", "braco_dir": "braço D", "perna_esq": "perna E", "perna_dir": "perna D"}
PARES = (("braco_esq", "braco_dir"), ("perna_esq", "perna_dir"))
PULO = 0.2              # desvio do meio do caminho entre o quadro anterior e o seguinte, em troncos
COMPRIMENTO = 0.25      # diferença do tamanho do osso 3D para a mediana da pessoa, em fração
DISCORDANCIA = 0.3      # distância entre os dois modelos de pontos, em troncos
TROCA_GANHO = 0.6       # trocar esquerda/direita precisa reduzir o deslocamento a menos disto
TROCA_MINIMO = 0.12     # deslocamento médio por junta, em troncos, abaixo do qual não se fala em troca


def _tronco(p):
    return float(np.linalg.norm((p[11] + p[12]) / 2 - (p[23] + p[24]) / 2))


def _troncos(trilha):
    """Altura do tronco por quadro; nunca menor que 60% da mediana (tronco inclinado para a câmera encurta)."""
    t = {k: _tronco(r["pontos"][:, :2]) for k, r in trilha.items()}
    piso = 0.6 * float(np.median(list(t.values()))) if t else 0.0
    return {k: max(v, piso, 1e-6) for k, v in t.items()}


def trocas(trilha):
    """Quadros em que braços ou pernas parecem ter trocado de lado: {quadro: {membros}}. Marca antes e depois."""
    troncos, achado = _troncos(trilha), {}
    for k, r in trilha.items():
        if k - 1 not in trilha:
            continue
        p, a = r["pontos"][:, :2], trilha[k - 1]["pontos"][:, :2]
        for esq, dir_ in PARES:
            juntas = list(zip(MEMBROS[esq][1:], MEMBROS[dir_][1:]))
            fica = sum(np.linalg.norm(p[i] - a[i]) + np.linalg.norm(p[j] - a[j]) for i, j in juntas)
            troca = sum(np.linalg.norm(p[i] - a[j]) + np.linalg.norm(p[j] - a[i]) for i, j in juntas)
            if fica / 4 > TROCA_MINIMO * troncos[k] and troca < TROCA_GANHO * fica:
                for q in (k - 1, k):
                    achado.setdefault(q, set()).update((esq, dir_))
    return achado


def estados(trilha, largura, altura, segunda=None):
    """{quadro: {membro: (estado, [motivos])}}. `segunda` = {quadro: pontos do outro modelo}, opcional."""
    troncos, lados = _troncos(trilha), trocas(trilha)
    ossos = [par for a, b, c in MEMBROS.values() for par in ((a, b), (b, c))]
    mediana = {(i, j): float(np.median([np.linalg.norm(r["mundo"][i] - r["mundo"][j]) for r in trilha.values()]))
               for i, j in ossos}
    saida = {}
    for k, r in trilha.items():
        p, t = r["pontos"][:, :2], troncos[k]
        saida[k] = {}
        for nome, (a, b, c) in MEMBROS.items():
            fora = [j for j in (b, c) if not (0 <= p[j, 0] < largura and 0 <= p[j, 1] < altura)]
            if fora:
                saida[k][nome] = ("nao_sei", ["fora do quadro"])
                continue
            if nome in r.get("coberta", ()):
                saida[k][nome] = ("nao_sei", ["coberta"])
                continue
            if min(r["visivel"][b], r["visivel"][c]) < 0.5:
                saida[k][nome] = ("nao_sei", ["encoberto"])
                continue
            motivos = []
            if k - 1 in trilha and k + 1 in trilha:          # posição em relação à raiz: a câmera se anula
                antes, depois = trilha[k - 1]["pontos"][:, :2], trilha[k + 1]["pontos"][:, :2]
                meio = {j: ((antes[j] - antes[a]) + (depois[j] - depois[a])) / 2 for j in (b, c)}
                if max(np.linalg.norm((p[j] - p[a]) - meio[j]) for j in (b, c)) > PULO * t:
                    motivos.append("pulo")
            for i, j in ((a, b), (b, c)):
                if mediana[i, j] > 0 and abs(np.linalg.norm(r["mundo"][i] - r["mundo"][j]) / mediana[i, j] - 1) \
                        > COMPRIMENTO:
                    motivos.append("comprimento")
                    break
            if segunda is not None and k in segunda \
                    and max(np.linalg.norm(p[j] - segunda[k][j, :2]) for j in (b, c)) > DISCORDANCIA * t:
                motivos.append("modelos discordam")
            if nome in lados.get(k, ()):
                motivos.append("troca de lados")
            saida[k][nome] = ("baixa_confianca" if motivos else "estimado", motivos)
    return saida


def para_velocidade(est, k, nome):
    """Velocidade e aceleração em `k` usam os vizinhos: os três quadros precisam estar estimados."""
    return all(q in est and est[q][nome][0] == "estimado" for q in (k - 1, k, k + 1))


CORES = {"estimado": (80, 190, 110), "baixa_confianca": (240, 150, 40), "nao_sei": (110, 112, 125)}


def faixa(serie, k, largura, altura, fonte):
    """Imagem com uma linha por membro ao longo do vídeo. `serie` = {quadro: {membro: (estado, motivos)}}."""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (largura, altura), (22, 24, 32))
    d = ImageDraw.Draw(img)
    total = max(serie, default=0) + 1
    esquerda, direita = 90, largura - 330
    passo = altura / len(MEMBROS)
    for i, nome in enumerate(MEMBROS):
        y0, y1 = int(i * passo) + 2, int((i + 1) * passo) - 2
        d.text((10, y0), ROTULOS[nome], fill=(220, 222, 230), font=fonte)
        for q, membros in serie.items():
            x0 = esquerda + (direita - esquerda) * q / total
            d.rectangle([x0, y0, max(x0 + 1, esquerda + (direita - esquerda) * (q + 1) / total), y1],
                        fill=CORES[membros[nome][0]])
        if k in serie:
            estado, motivos = serie[k][nome]
            texto = "ok" if estado == "estimado" else ", ".join(motivos)
            d.text((direita + 12, y0), texto[:38], fill=CORES[estado], font=fonte)
    x = esquerda + (direita - esquerda) * (k + .5) / total
    d.line([x, 0, x, altura], fill=(255, 255, 255), width=2)
    return img
