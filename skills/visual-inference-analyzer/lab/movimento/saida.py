"""Desenha o resultado: vídeo de análise, folha de quadros e dados. Só Pillow e FFmpeg."""
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from medidas import unit

FUNDO = (18, 20, 26)
CORES_EIXO = ((255, 90, 90), (80, 220, 120), (90, 160, 255))
ROTULO = {"estimado": ("ESTIMADO (3D de uma câmera só)", (120, 220, 140)),
          "baixa_confianca": ("BAIXA CONFIANÇA", (255, 180, 60)),
          "nao_sei": ("NÃO SEI (não detectado)", (255, 90, 90))}
CAMERA = np.eye(3)
DE_CIMA = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
DE_LADO = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
LARGURA, ALTURA = 720, 1280


def fonte(tamanho, negrito=False):
    nome = "DejaVuSans-Bold.ttf" if negrito else "DejaVuSans.ttf"
    for caminho in (nome, f"/usr/share/fonts/truetype/dejavu/{nome}"):
        try:
            return ImageFont.truetype(caminho, tamanho)
        except OSError:
            continue
    return ImageFont.load_default(tamanho)


def esfera(d, m, rastro, eixo_giro, vel, fraca, cx, cy, r, vista):
    """Esfera em grade presa ao triedro `m`: ela gira junto com a parte do corpo."""
    m = vista @ m

    def tela(v):
        return (cx + r * v[0], cy + r * v[1])

    def linha(pontos, cor, largura, tracejada=False):
        for i in range(len(pontos) - 1):
            if tracejada and i % 2:
                continue
            atras = (pontos[i][2] + pontos[i + 1][2]) / 2 > 0
            c = tuple(int(a * .3 + b * .7) for a, b in zip(cor, FUNDO)) if atras else cor
            d.line([tela(pontos[i]), tela(pontos[i + 1])], fill=c, width=largura)

    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(70, 74, 90), width=2)
    voltas = np.linspace(0, 2 * np.pi, 49)
    for lat in (-60, -30, 0, 30, 60):
        a = np.radians(lat)
        linha([m @ [np.cos(a) * np.cos(t), np.sin(a), np.cos(a) * np.sin(t)] for t in voltas], (150, 155, 175), 1, fraca)
    for lon in range(0, 180, 30):
        a = np.radians(lon)
        linha([m @ [np.sin(t) * np.cos(a), np.cos(t), np.sin(t) * np.sin(a)] for t in voltas], (150, 155, 175), 1, fraca)
    if len(rastro) > 1:
        linha([vista @ v for v in rastro], (255, 200, 60), 4)
    for i, (cor, nome) in enumerate(zip(CORES_EIXO, "XYZ")):
        v = m[:, i] * 1.22
        linha([v * 0, v], cor, 6, fraca)
        p = tela(v)
        d.ellipse([p[0] - 7, p[1] - 7, p[0] + 7, p[1] + 7], fill=cor)
        d.text((p[0] + 8, p[1] - 12), nome, font=fonte(18, True), fill=cor)
    if vel > 60:
        n = vista @ eixo_giro
        a = unit(np.cross(n, [0, 0, 1] if abs(n[2]) < .9 else [1, 0, 0]))
        b = np.cross(n, a)
        arco = [(a * np.cos(t) + b * np.sin(t)) * 1.08 for t in np.linspace(0, np.radians(min(vel / 2, 270)), 24)]
        linha(arco, (255, 255, 255), 3)
        ponta = np.array(tela(arco[-1]))
        t = unit(ponta - np.array(tela(arco[-3])))
        q = np.array([-t[1], t[0]])
        d.polygon([tuple(ponta + t * 14), tuple(ponta + q * 8), tuple(ponta - q * 8)], fill=(255, 255, 255))


def recorte_fixo(resultados, largura, altura, proporcao=720 / 520):
    """Um recorte único para o vídeo todo, para o movimento não ser escondido por um recorte que segue."""
    pts = np.concatenate([r["pontos"][:33] for r in resultados if r["presenca"] >= 0.5] or [resultados[0]["pontos"]])
    lo = np.maximum(np.percentile(pts, 0.5, axis=0) - 80, 0)
    hi = np.minimum(np.percentile(pts, 99.5, axis=0) + 80, [largura, altura])
    cx, cy = (lo + hi) / 2
    cw = max(hi[0] - lo[0], (hi[1] - lo[1]) * proporcao)
    ch = cw / proporcao
    x0, y0 = cx - cw / 2, cy - ch / 2
    if cw <= largura:                       # cabendo no quadro, não deixa faixa preta
        x0 = min(max(x0, 0), largura - cw)
    if ch <= altura:
        y0 = min(max(y0, 0), altura - ch)
    return (x0, y0, x0 + cw, y0 + ch)


def original(quadro, resultado, ligacoes, caixa, tamanho=(720, 520)):
    imagem = Image.fromarray(quadro).copy()
    d = ImageDraw.Draw(imagem)
    if resultado["presenca"] >= 0.5:
        p, vis = resultado["pontos"], resultado["visivel"]
        for cadeia in ligacoes:
            for a, b in zip(cadeia, cadeia[1:]):
                cor = (120, 255, 120) if min(vis[a], vis[b]) >= 0.5 else (255, 150, 40)
                d.line([tuple(p[a]), tuple(p[b])], fill=cor, width=3)
        for i in sorted({i for c in ligacoes for i in c}):
            d.ellipse([p[i][0] - 4, p[i][1] - 4, p[i][0] + 4, p[i][1] + 4], fill=(255, 255, 255))
    return imagem.crop(tuple(int(v) for v in caixa)).resize(tamanho, Image.BILINEAR)


def gravar_video(caminho, desenhar, total, fps):
    """Grava no tamanho do primeiro quadro desenhado (em pé ou deitado; lados pares)."""
    primeiro = desenhar(0)
    if not shutil.which("ffmpeg"):                                    # sem FFmpeg sai um GIF, mais pesado e com menos quadros
        passo = max(1, round(fps / 12))
        quadros = [desenhar(k).convert("P", palette=Image.ADAPTIVE) for k in range(0, total, passo)]
        gif = str(caminho).rsplit(".", 1)[0] + ".gif"
        quadros[0].save(gif, save_all=True, append_images=quadros[1:], duration=int(1000 * passo / fps), loop=0)
        print(f"sem FFmpeg nesta máquina: a prévia saiu em {gif}")
        return
    proc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{primeiro.width}x{primeiro.height}", "-r", f"{fps:.6f}", "-i", "-",
                             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(caminho)],
                            stdin=subprocess.PIPE)
    for k in range(total):
        proc.stdin.write((primeiro if k == 0 else desenhar(k)).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise SystemExit("FFmpeg não conseguiu gravar o vídeo.")


def folha(caminho, desenhar, indices):
    """Grade de 16 quadros que mantém a proporção do desenho."""
    primeiro = desenhar(indices[0])
    w = 640 if primeiro.width > primeiro.height else 360
    h = round(w * primeiro.height / primeiro.width)
    colunas = 3 if w == 640 else 4
    linhas = (len(indices) + colunas - 1) // colunas
    imagem = Image.new("RGB", (w * colunas, h * linhas), FUNDO)
    for i, k in enumerate(indices):
        imagem.paste(desenhar(k).resize((w, h), Image.LANCZOS), ((i % colunas) * w, (i // colunas) * h))
    imagem.save(caminho)
