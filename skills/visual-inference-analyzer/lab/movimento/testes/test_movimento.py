"""Testes do laboratório de movimento. Usam dados sintéticos: não precisam dos modelos nem de vídeo de ninguém.

Rodar, a partir de lab/movimento:  python -m pytest -q testes
Eles conferem a conta e o desenho. NÃO dizem se o rastreio acerta em vídeo real.
"""
import os
import json
import shutil
import subprocess
import sys
import functools
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "legado")]
import chao  # noqa: E402
import camera  # noqa: E402
import coerencia
import confianca  # noqa: E402
import roupa  # noqa: E402
import testemunha  # noqa: E402
import contato  # noqa: E402
import curvas  # noqa: E402
import juntas  # noqa: E402
import lente  # noqa: E402
import limpeza  # noqa: E402
import malha  # noqa: E402
import medidas as md  # noqa: E402
import esfera as mv  # noqa: E402
import piso  # noqa: E402
import rastreio  # noqa: E402
import varios  # noqa: E402
import volumes  # noqa: E402
import via_normal  # noqa: E402


def rot(eixo, graus):
    x, y, z = md.unit(eixo)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    a = np.radians(graus)
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * (k @ k)


def mao_sintetica(mao="esquerda"):
    """Mão aberta, palma para a câmera, dedos para cima. Polegar à esquerda se for a mão esquerda."""
    lado = -1.0 if mao == "esquerda" else 1.0
    p = np.zeros((21, 3))
    for base, x in zip((5, 9, 13, 17), (0.3, 0.0, -0.15, -0.3)):
        for j in range(4):
            p[base + j] = (lado * x, -(1.0 + 0.3 * j), 0)
    for j in range(1, 5):
        p[j] = (lado * (0.3 + 0.15 * j), -0.25 * j, 0)
    return p


@pytest.mark.parametrize("mao", ["esquerda", "direita"])
def test_palma_para_a_camera_tem_z_negativo_nas_duas_maos(mao):
    t = md.triedro_mao(mao_sintetica(mao), mao)
    assert t[:, 2] == pytest.approx([0, 0, -1], abs=1e-6)
    assert t[:, 1] == pytest.approx([0, -1, 0], abs=1e-6)


def test_o_triedro_acompanha_uma_rotacao_conhecida():
    r = rot([1, 2, 0.5], 70)
    a = md.triedro_mao(mao_sintetica(), "esquerda")
    b = md.triedro_mao(mao_sintetica() @ r.T, "esquerda")
    assert b == pytest.approx(r @ a, abs=1e-6)
    assert md.giro(a, b)[1] == pytest.approx(70, abs=1e-6)


def test_alinhar_no_plano_desfaz_a_rotacao_do_recorte():
    p = mao_sintetica()
    girado = p @ rot([0, 0, 1], 55).T
    assert md.alinhar_no_plano(girado, p[:, :2] * 100 + 300) == pytest.approx(p, abs=1e-6)


def test_suavizar_mantem_triedros_ortogonais_e_o_sentido():
    base = md.triedro_mao(mao_sintetica(), "esquerda")
    serie = np.array([rot([0, 1, 0], 4 * k) @ base for k in range(20)])
    lisa = md.suavizar_triedros(serie)
    for m, l in zip(serie, lisa):
        assert l @ l.T == pytest.approx(np.eye(3), abs=1e-6)
        assert np.sign(np.linalg.det(l)) == np.sign(np.linalg.det(m))


def test_salto_tira_a_confianca_dos_vizinhos_tambem():
    base = np.eye(3)
    serie = [base] * 10 + [rot([0, 1, 0], 150)] * 10
    estado = md.estados(np.ones(20), md.saltos(serie), np.zeros(20, bool))
    assert [i for i, e in enumerate(estado) if e == "baixa_confianca"] == list(range(7, 14))


def test_sem_deteccao_e_nao_sei():
    assert md.estados(np.array([1.0, 0.1]), np.zeros(2), np.zeros(2, bool)) == ["estimado", "nao_sei"]


def test_velocidade_usa_o_tempo_real_e_nao_a_posicao_na_lista():
    serie = [rot([0, 0, 1], g) for g in (0, 10, 20, 30, 40)]
    igual, _ = md.velocidade_angular(serie, np.arange(5) / 10, janela=1)
    espacado, _ = md.velocidade_angular(serie, np.arange(5) / 5, janela=1)
    assert igual[2] == pytest.approx(100)
    assert espacado[2] == pytest.approx(50)


def test_quadros_repetidos_saem_da_conta():
    a, b = np.zeros((8, 8), np.uint8), np.full((8, 8), 30, np.uint8)
    assert md.quadros_unicos([a, a, b, b, b, a]) == [0, 2, 5]


def corpo_falso(invertido):
    pontos = np.zeros((33, 2))
    pontos[:, 0] = 100
    for i in range(11, 33, 2):   # de costas, o lado esquerdo aparece à esquerda na imagem
        pontos[i], pontos[i + 1] = (80, i * 10), (120, i * 10)
        if invertido:
            pontos[i], pontos[i + 1] = pontos[i + 1].copy(), pontos[i].copy()
    mundo = np.zeros((33, 3))
    mundo[:, 2] = 0.1
    return {"pontos": pontos, "mundo": mundo, "visivel": np.ones(33), "presenca": 1.0, "lateral": 0.0}


def test_lados_trocados_sao_corrigidos_e_a_profundidade_espelhada():
    novo, corrigido = md.corrigir_lados(corpo_falso(True), "costas")
    assert corrigido
    assert novo["pontos"][11][0] < novo["pontos"][12][0]
    assert novo["pontos"][23][0] < novo["pontos"][24][0]
    assert novo["mundo"][11][2] == pytest.approx(-0.1)


def test_quando_os_lados_estao_certos_nada_muda():
    original = corpo_falso(False)
    novo, corrigido = md.corrigir_lados(original, "costas")
    assert not corrigido and novo is original


class _Falso:
    """Imita o intérprete: devolve como ponto 0 o centro da mancha branca do recorte."""

    def set_tensor(self, _, x):
        ys, xs = np.nonzero(x[0, :, :, 0] > 0.5)
        self.achado = (xs.mean() + 0.5, ys.mean() + 0.5)

    def invoke(self):
        pass

    def get_tensor(self, i):
        if i in ("Identity", "Identity_3"):
            v = np.zeros(63, np.float32)
            if i == "Identity":
                v[:2] = self.achado
            return v
        return np.ones(1, np.float32)


@pytest.mark.parametrize("angulo", [0, 37, 90, -120])
def test_ponto_no_recorte_girado_volta_para_o_lugar_certo(angulo):
    img = np.zeros((600, 400, 3), np.uint8)
    img[295:306, 245:256] = 255
    m = rastreio.Modelo.__new__(rastreio.Modelo)
    m.tipo, m.lado_px, m.it, m.entrada = "mao", 224, _Falso(), 0
    m.saidas = {n: n for n in ("Identity", "Identity_1", "Identity_2", "Identity_3")}
    r = m.rodar(Image.fromarray(img), (200, 300), 260, angulo)
    assert r["pontos"][0] == pytest.approx([250.5, 300.5], abs=1.0)


def cena_sintetica(tipo, n=24):
    """Quadros lisos e resultados inventados, só para exercitar medidas e desenho."""
    quadros = [np.full((480, 270, 3), 40 + k, np.uint8) for k in range(n)]
    resultados = []
    for k in range(n):
        if tipo == "mao":
            mundo = mao_sintetica() @ rot([0, 1, 0], 3 * k).T
            pontos = mundo[:, :2] * 60 + (135, 340)
        else:
            mundo = np.random.RandomState(1).uniform(-0.4, 0.4, (33, 3))
            pontos = mundo[:, :2] * 200 + (135, 240)
        total = 21 if tipo == "mao" else 33
        extra = np.r_[pontos, pontos[:2]] if tipo == "corpo" else pontos
        resultados.append({"pontos": extra, "mundo": mundo, "visivel": np.ones(total), "presenca": 1.0, "lateral": 0.0})
    return quadros, resultados


@pytest.mark.parametrize("tipo", ["mao", "corpo"])
def test_medidas_resumo_e_desenho_rodam_ate_o_fim(tipo, tmp_path):
    quadros, resultados = cena_sintetica(tipo)
    unicos = list(range(len(quadros)))
    m = mv.medir(tipo, resultados, unicos, 30.0)
    desenhar = mv.montar_desenho(tipo, quadros, resultados, unicos, m, 30.0)
    mv.sd.folha(tmp_path / "f.png", desenhar, [0, 5, 11])
    dados = mv.resumo(tipo, m, len(quadros), unicos, 30.0)
    assert Image.open(tmp_path / "f.png").size == (1440, 640)
    assert len(dados["por_quadro"]) == 24 and set(dados["estados"]) == {"estimado", "baixa_confianca", "nao_sei"}
    if shutil.which("ffmpeg"):
        mv.sd.gravar_video(tmp_path / "v.mp4", desenhar, len(quadros), 30.0)
        lidos, fps, fator = rastreio.ler_video(tmp_path / "v.mp4")
        assert len(lidos) == 24 and fps == pytest.approx(30) and fator == 1.0


def test_junta_fora_do_quadro_nao_conta_como_vista():
    r = corpo_falso(False)
    r["dentro"] = np.ones(33, bool)
    assert mv.visto(r, 25)
    r["dentro"][25] = False
    assert not mv.visto(r, 25)


def _esqueleto(cx, cy, altura, incl=0.0, presenca=1.0, visivel=1.0):
    """Resultado falso com o tronco e a altura pedidos; incl em graus (0 = em pé)."""
    p = np.zeros((39, 3))
    a = np.radians(incl)
    cima = np.array([np.sin(a), -np.cos(a)])
    for i in range(33):
        p[i, :2] = (cx, cy)
    p[0, :2] = (cx, cy) + cima * altura / 2
    p[[11, 12], :2] = (cx, cy) + cima * altura * 0.3
    p[[27, 28], :2] = (cx, cy) - cima * altura / 2
    return {"pontos": p, "presenca": presenca, "visivel": np.full(33, visivel)}


def test_corte_so_quando_a_imagem_muda_de_vez():
    import varios
    escuro = np.full((64, 64, 3), 30, np.uint8)
    claro = np.full((64, 64, 3), 220, np.uint8)
    assert varios.cortes([escuro, escuro + 1, claro, claro]) == [False, False, True, False]


@pytest.mark.parametrize("args,motivo", [
    (dict(altura=200), None),
    (dict(altura=30), "pequena demais"),
    (dict(altura=200, incl=170), "deitada ou invertida"),
    (dict(altura=200, presenca=0.2), "sem pessoa"),
    (dict(altura=200, visivel=0.1), "tronco encoberto"),
])
def test_motivo_de_recusa(args, motivo):
    import varios
    r = _esqueleto(100, 200, **args)
    assert varios.motivo_recusa(r, 480, 854, 60, 60) == motivo


def test_mesma_pessoa_depende_da_distancia_entre_quadris():
    import varios
    a = _esqueleto(100, 200, 200)
    assert varios.mesma_pessoa(a, _esqueleto(120, 200, 200))
    assert not varios.mesma_pessoa(a, _esqueleto(200, 200, 200))


def test_curva_parte_onde_nao_houve_deteccao():
    partes = list(mv.trechos(np.arange(6.0), np.arange(6), [False, False, True, True, False, False],
                                    0, 0, 1.0, 10, 5.0))
    assert [len(x) for x in partes] == [2, 2]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="sem FFmpeg")
def test_video_e_folha_seguem_o_formato_do_desenho(tmp_path):
    import saida
    desenhar = lambda k: Image.new("RGB", (1280, 720))
    saida.gravar_video(tmp_path / "v.mp4", desenhar, 2, 30)
    saida.folha(tmp_path / "f.png", desenhar, [0, 1, 0])
    assert (tmp_path / "v.mp4").stat().st_size > 0
    assert Image.open(tmp_path / "f.png").size == (640 * 3, 360)


def test_corte_entre_tomadas_parecidas_e_achado_pelo_pico():
    import varios
    rng = np.random.default_rng(1)
    a, b = (rng.integers(0, 256, (36, 64, 3), dtype=np.uint8) for _ in range(2))   # mesmo histograma
    assert varios.cortes([a] * 6 + [b] * 6) == [False] * 6 + [True] + [False] * 5


def test_coerencia_entre_esqueleto_e_caixa():
    import varios
    r = _esqueleto(100, 200, 200)
    assert varios.coerente(r, [50, 90, 150, 310])
    assert not varios.coerente(r, [300, 90, 400, 310])      # caixa de outra pessoa
    assert not varios.coerente(r, [0, 0, 800, 800])         # esqueleto minúsculo para a caixa


def test_iou_de_caixas():
    from detector import iou
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 0, 30, 10]) == 0.0
    assert round(iou([0, 0, 10, 10], [5, 0, 15, 10]), 3) == 0.333


def test_membro_estragado_sai_do_lugar_e_o_resto_fica():
    import gabarito
    p = _esqueleto(100, 200, 200)["pontos"]
    fora = gabarito.estragar(p, "amarelo", 200, np.random.default_rng(0))
    assert np.linalg.norm(fora[15, :2] - p[15, :2]) == pytest.approx(60)
    assert np.array_equal(np.delete(fora, [13, 15], 0), np.delete(p, [13, 15], 0))


def test_apuracao_separa_pegadinha_da_comparacao():
    import gabarito
    visto = {m: {n: True for n in gabarito.MEMBROS} for m in gabarito.MODELOS}
    chave = {"1": {"A": "full", "B": "heavy", "plantado": ["B", "azul"], "visto": visto}}
    tudo_certo = {n: "certo" for n in gabarito.MEMBROS}
    r = gabarito.apurar(chave, {"1": {"A": {**tudo_certo, "rosa": "errado"}, "B": {**tudo_certo, "azul": "errado"}}})
    assert (r["pegadinhas_pegas"], r["pegadinhas"]) == (1, 1)
    assert r["modelos"]["full"]["errado_dito_visivel"] == 1
    assert r["modelos"]["heavy"] == {"certo": 3, "errado": 0, "nao_da": 0, "errado_dito_visivel": 0,
                                     "visivel_julgado": 3}


def _manequim(torcer=0.0):
    """33 pontos de alguém em pé, de frente. `torcer` gira só os quadris em torno do eixo vertical (graus)."""
    p = np.zeros((33, 3))
    pares = {7: (20, 40, 0), 11: (50, 100, 0), 13: (70, 170, 0), 15: (80, 235, 0), 17: (86, 255, 0),
             19: (80, 258, 0), 23: (25, 220, 0), 25: (28, 320, 0), 27: (30, 410, 0), 29: (30, 425, 5),
             31: (34, 428, -35)}
    for i, (x, y, z) in pares.items():
        p[i] = (x, y, z)
        p[i + 1] = (-x, y, z)
    p[0] = (0, 45, -30)
    meio = (p[23] + p[24]) / 2
    for i in (23, 24):
        p[i] = meio + rot((0, 1, 0), torcer) @ (p[i] - meio)
    return p


def test_vistas_de_lado_e_de_cima_giram_sem_espelhar():
    import volumes
    for tipo in ("lado", "cima"):
        assert np.linalg.det(volumes.girar_para(np.eye(3), tipo)) == pytest.approx(1)


def test_so_as_faces_de_frente_sao_desenhadas_em_qualquer_ordem_dos_cantos():
    import volumes
    x, y, z = np.eye(3)
    cubo = np.array(volumes.bloco(volumes.tampa(-y, x, z, 1, 1), volumes.tampa(y, x, z, 1, 1), 1, 1))
    for quads in (cubo, cubo[:, ::-1]):
        faces, luz = volumes.faces_de_frente(quads)
        assert len(faces) == 1 and np.allclose(faces[0][:, 2], -1) and 0 <= luz[0] <= 1


def test_torcao_do_tronco_separa_o_peito_da_bacia():
    import volumes

    def lados(p):
        partes = {n: q for n, _, q, _ in volumes.corpo(p, np.ones(33, bool))[0]}
        return {n: np.ptp(np.array(partes[n]).reshape(-1, 3)[:, 2]) for n in ("peito", "bacia")}

    reto, torto = lados(_manequim()), lados(_manequim(40))
    assert torto["peito"] == pytest.approx(reto["peito"], abs=1)
    assert torto["bacia"] > reto["bacia"] + 15


def test_parte_nao_vista_fica_em_arame_e_o_manequim_desenha():
    import volumes
    from PIL import ImageDraw
    visto = np.ones(33, bool)
    visto[25:33] = False
    pessoa = volumes.corpo(_manequim() + (200, 0, 0), visto)
    partes = {n: v for n, v, _, _ in pessoa[0]}
    assert partes["peito"] and partes["coxa_e"] is False and partes["braco_d"]
    img = Image.new("RGB", (400, 460))
    volumes.pintar(ImageDraw.Draw(img, "RGBA"), [pessoa], lambda q: q.copy())
    assert np.asarray(img).any()
    assert volumes.vista(pessoa, "lado", 300, 240, "lado").size == (300, 240)
    assert volumes.vista(None, "cima", 300, 240, "cima").size == (300, 240)


def _pose(pontos, presenca=1.0, visivel=None):
    return {"pontos": pontos, "presenca": presenca, "visivel": np.ones(33) if visivel is None else visivel}


def test_close_recusa_o_boneco_pequeno_e_aceita_o_corpo_que_sai_do_quadro():
    import enquadramento as enq
    caixa = (100, 0, 500, 480)
    grande = _manequim() * 3 + (300, -20, 0)                  # ombros dentro, quadril e pernas abaixo da borda
    miniatura = _manequim() * .5 + (300, 100, 0)              # inteiro em cima do rosto
    assert enq.cortada_embaixo(caixa, 480) and not enq.cortada_embaixo((100, 0, 500, 400), 480)
    assert enq.aceita_cortada(_pose(grande), caixa, 640, 480)
    assert not enq.aceita_cortada(_pose(miniatura), caixa, 640, 480)
    assert not enq.aceita_cortada(_pose(grande, presenca=.2), caixa, 640, 480)


def test_plano_vem_do_que_aparece():
    import enquadramento as enq
    visto = np.ones(33, bool)
    assert enq.plano(visto, 400, 120) == "corpo inteiro"
    assert enq.plano(visto, 80, 120) == "longe"
    visto[25:] = False
    assert enq.plano(visto, 400, 120) == "meio corpo"
    visto[23:] = False
    assert enq.plano(visto, 400, 120) == "close"


def test_fora_do_quadro_nao_e_desenhado_e_encoberto_fica_em_arame():
    import volumes
    visto = np.ones(33, bool)
    visto[13:] = False                                        # só cabeça e ombros
    dentro = visto.copy()
    dentro[13] = True                                         # cotovelo esquerdo no quadro, mas não visto
    partes = {n: v for n, v, _, _ in volumes.corpo(_manequim(), visto, dentro)[0]}
    assert partes["cabeca"] and partes["peito"] and partes["braco_e"] is False
    assert "bacia" not in partes and "coxa_e" not in partes and "braco_d" in partes


# --- chão e horizonte --------------------------------------------------------------------------------

def _camera_reta():
    return chao.Camera(largura=854, altura=480, horizonte_y=245.0, giro=0.0, focal=690.0, altura_m=0.91, rumo=0.7)


def test_chao_ponto_do_piso_volta_com_altura_zero():
    c = _camera_reta()
    p = c.do_chao(0.8, 4.0)
    assert c.distancia(p) == pytest.approx(4.0, rel=1e-6)
    assert c.altura(p, 4.0) == pytest.approx(0.0, abs=1e-9)


def test_chao_altura_sobe_na_tela_e_horizonte_vale_a_altura_da_camera():
    c = _camera_reta()
    assert c.altura(np.array([100.0, 245.0]), 6.0) == pytest.approx(0.91)
    assert c.altura(np.array([427.0, 245.0 - 690.0 / 5.0]), 5.0) == pytest.approx(1.91)


def test_chao_nivelar_e_inclinar_sao_inversos():
    c = chao.Camera(854, 480, 245.0, 3.0, 690.0, 0.91, 0.7)
    p = np.array([[12.0, 30.0], [800.0, 460.0]])
    assert np.allclose(c.inclinar(c.nivelar(p)), p)


def test_chao_alturas_de_pe_no_chao_e_quadril_um_metro_acima():
    c = _camera_reta()
    z = 5.0
    r = {"pontos": np.zeros((33, 3))}
    visto = np.zeros(33, bool)
    base = c.hy + c.f * c.h / z
    for i, (x, m) in {27: (400, 0.0), 29: (400, 0.0), 31: (410, 0.0), 23: (400, 1.0), 24: (420, 1.0)}.items():
        r["pontos"][i, :2] = (x, base - c.f * m / z)
        visto[i] = True
    partes = chao.alturas(c, np.eye(3), z, r, visto)
    assert partes["pé E"][0] == pytest.approx(0.0, abs=1e-6)
    assert partes["quadril"][0] == pytest.approx(1.0, abs=1e-6)
    assert "pé D" not in partes and "mão E" not in partes
    assert partes["quadril"][2][1] == pytest.approx(base, abs=1e-6)


def test_chao_transferir_translada_e_grade_fica_abaixo_do_horizonte():
    m = np.array([[1.0, 0, 7], [0, 1, -3], [0, 0, 1]])
    assert np.allclose(chao.transferir(m, [[1.0, 2.0]]), [[8.0, -1.0]])
    linhas = chao.linhas_da_grade(_camera_reta(), longe=10.0)
    assert linhas
    assert all((np.asarray(l)[:, 1] > 245.0).all() for l in linhas)


def test_chao_calibrar_com_duas_alturas_recupera_horizonte_e_camera(monkeypatch):
    c = _camera_reta()
    def marca(x, z, metros):
        pe = np.array([427 + (x - 427), c.hy + c.f * c.h / z])
        topo = pe - (0, c.f * metros / z)
        return {"pe": (pe / (854, 480) * 100).tolist(), "topo": (topo / (854, 480) * 100).tolist(), "metros": metros}
    fuga = [427 + 690.0 * 1.04, c.hy]                                  # ponto de fuga no horizonte
    monkeypatch.setattr(chao.perspective, "solve", lambda *a, **k: {
        "directions": {"x": {"state": "converges", "disagreement_deg": 0.0}},
        "_h": {"x": np.array([2 * fuga[0], 2 * fuga[1], 1.0])}})   # a foto é analisada ampliada 2×
    marcas = {"linhas": {"x": [], "up": []}, "focal_larguras": 690.0 / 854,
              "referencia": [marca(600, 8.0, 1.7), marca(400, 3.0, 0.72)], "plano": [50, 90]}
    camera, _ = chao.calibrar(np.zeros((480, 854, 3), np.uint8), marcas)
    assert camera.hy == pytest.approx(245.0, abs=0.5)
    assert camera.h == pytest.approx(0.91, abs=0.01)


# --- malha humana -------------------------------------------------------------------------------------

def test_malha_base_e_giro_minimo_sao_rotacoes():
    for m in (malha.base_de((0.0, 3.0, 1.0), (1.0, 0.0, 0.0)), malha.giro_minimo((0, 1, 0), (1, 1, 0)),
              malha.giro_minimo((0, 1, 0), (0, -1, 0)), malha.girar_em((0, 0, 1), 0.7)):
        assert np.allclose(m @ m.T, np.eye(3), atol=1e-9)
        assert np.linalg.det(m) == pytest.approx(1.0)
    assert np.allclose(malha.giro_minimo((0, 1, 0), (1, 1, 0)) @ (0, 1, 0), md.unit((1, 1, 0)))


def test_malha_dobra_pequena_nao_conta():
    assert malha.peso_da_dobra(0.05) == 0.0
    assert malha.peso_da_dobra(0.9) == 1.0


def test_faces_orientadas_respeitam_a_ordem_dos_cantos():
    frente = np.array([[[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]], float)     # lado de fora para quem olha
    assert len(volumes.faces_de_frente(frente, True)[0]) == 1
    assert len(volumes.faces_de_frente(frente[:, ::-1], True)[0]) == 0


@pytest.fixture(scope="module")
def molde():
    pasta = Path(__file__).resolve().parents[1] / "modelos"
    if not (pasta / "base.obj").is_file():
        pytest.skip("malha do MPFB não baixada: rode obter_modelos.py")
    return malha.Molde(pasta)


def _pose_em_pe():
    p = np.zeros((33, 3))
    for i, x in ((0, 1.0), (1, -1.0)):
        p[11 + i], p[13 + i], p[15 + i] = (x * 52, -150, 0), (x * 62, -62, 0), (x * 70, 5, -30)
        p[17 + i], p[19 + i] = (x * 74, 30, -28), (x * 72, 30, -46)
        p[23 + i], p[25 + i], p[27 + i] = (x * 27, 0, 0), (x * 29, 120, -40), (x * 30, 236, 0)
        p[29 + i], p[31 + i] = (x * 30, 254, 12), (x * 34, 258, -42)
    p[0], p[7], p[8] = (0, -202, -34), (22, -208, 0), (-22, -208, 0)
    return p


def test_malha_ossos_chegam_nas_juntas_medidas(molde):
    p = _pose_em_pe()
    mov = molde.movimentos(p, np.ones(33, bool))
    for osso, junta, ponto in (("upperarm_l", "upperarm_l", 11), ("lowerarm_l", "lowerarm_l", 13),
                               ("lowerarm_l", "hand_l", 15), ("thigh_r", "thigh_r", 24),
                               ("calf_r", "calf_r", 26), ("calf_r", "foot_r", 28)):
        m, origem, destino = mov[osso]
        assert np.allclose(destino + m @ (molde.junta[junta] - origem), p[ponto], atol=2.0), (osso, junta)


def test_malha_nao_espelha_e_tem_as_partes(molde):
    partes, (_, eixos, _) = molde.corpo(_pose_em_pe(), np.ones(33, bool))
    meio = {nome: quads.reshape(-1, 3).mean(0) for nome, _, quads, marcas in partes if marcas is None}
    assert meio["braco_e"][0] > 0 > meio["braco_d"][0]     # de frente, o lado esquerdo da pessoa fica à direita
    assert meio["cabeca"][1] < meio["peito"][1] < meio["coxa_e"][1] < meio["canela_e"][1]
    assert eixos[2, 2] < 0                                 # peito virado para a câmera
    assert len(molde.quads) == 13378 + 140


def _andando(n=8):
    """Pessoa sintética de frente, deslocando 2 px por quadro, com pernas e braços separados."""
    base = np.zeros((33, 2))
    base[:, :] = (100, 100)
    for i, xy in {11: (120, 100), 12: (80, 100), 13: (135, 140), 14: (65, 140), 15: (140, 180), 16: (60, 180),
                  23: (115, 180), 24: (85, 180), 25: (130, 240), 26: (70, 240), 27: (140, 300), 28: (60, 300)}.items():
        base[i] = xy
    mundo = np.c_[base - 100, np.zeros(33)] / 200
    return {k: {"pontos": base + (2 * k, 0), "mundo": mundo.copy(), "visivel": np.ones(33)} for k in range(n)}


def _estados(t, **kw):
    return confianca.estados(t, 640, 480, **kw)


def test_movimento_limpo_fica_todo_estimado():
    est = _estados(_andando())
    assert {e for q in est.values() for e, _ in q.values()} == {"estimado"}
    assert confianca.para_velocidade(est, 3, "perna_esq")
    assert not confianca.para_velocidade(est, 0, "perna_esq")          # sem vizinho anterior


def test_membro_encoberto_ou_fora_do_quadro_e_nao_sei():
    t = _andando()
    t[3]["visivel"][27] = 0.1
    t[4]["pontos"][15] = (900, 180)
    est = _estados(t)
    assert est[3]["perna_esq"] == ("nao_sei", ["encoberto"])
    assert est[4]["braco_esq"] == ("nao_sei", ["fora do quadro"])


def test_pulo_de_um_tornozelo_marca_so_o_membro_e_bloqueia_a_velocidade_vizinha():
    t = _andando()
    t[4]["pontos"][27] += (60, -40)
    est = _estados(t)
    assert est[4]["perna_esq"][0] == "baixa_confianca" and "pulo" in est[4]["perna_esq"][1]
    assert est[4]["perna_dir"][0] == "estimado" and est[4]["braco_esq"][0] == "estimado"
    assert not confianca.para_velocidade(est, 5, "perna_esq")


def test_troca_de_lados_marca_as_duas_pernas():
    t = _andando()
    for k in range(4, 8):
        p = t[k]["pontos"]
        p[[25, 26, 27, 28]] = p[[26, 25, 28, 27]]
    lados = confianca.trocas(t)
    assert lados == {3: {"perna_esq", "perna_dir"}, 4: {"perna_esq", "perna_dir"}}
    assert "troca de lados" in _estados(t)[4]["perna_dir"][1]


def test_osso_que_muda_de_tamanho_e_modelos_que_discordam():
    t = _andando()
    t[2]["mundo"][15] += (0.3, 0.3, 0)
    outro = {k: r["pontos"].copy() for k, r in t.items()}
    outro[5][16] += (0, 50)
    est = _estados(t, segunda=outro)
    assert est[2]["braco_esq"][1] == ["comprimento"]
    assert est[5]["braco_dir"][1] == ["modelos discordam"]


def _cena_com_camera(n=10, pe_anda=0):
    """Textura que desliza 3 px por quadro e uma pessoa colada nela; `pe_anda` move o pé esquerdo por conta própria."""
    ruido = np.random.default_rng(1).integers(0, 255, (90, 120), np.uint8)
    fundo = np.asarray(Image.fromarray(ruido).resize((480, 360), Image.BICUBIC))
    quadros = [np.repeat(np.roll(fundo, 3 * k, axis=1)[..., None], 3, axis=2) for k in range(n)]
    trilha = {}
    for k in range(n):
        r = _andando(1)[0]
        r["pontos"] = r["pontos"] + (60 + 3 * k, 0)
        for i in (29, 31):
            r["pontos"][i] = (200 + 3 * k + pe_anda * k, 300)
        for i in (30, 32):
            r["pontos"][i] = (120 + 3 * k, 300)
        for i, j in ((17, 15), (19, 15), (18, 16), (20, 16)):
            r["pontos"][i] = r["pontos"][j]
        trilha[k] = r
    return quadros, trilha


def test_pe_que_anda_com_a_camera_esta_parado_e_pe_que_se_move_esta_solto():
    quadros, t = _cena_com_camera(pe_anda=12)
    membros = [confianca.estados(t, 480, 360)]
    est = contato.estados(quadros, [t], membros)[0]
    assert est[5]["pé D"] == ("parado", None)
    assert est[5]["pé E"] == ("solto", None)


def test_parada_curta_demais_nao_conta_e_membro_encoberto_e_nao_sei():
    d = {k: {"pé E": (0.02 if 3 <= k <= 4 else 0.5, 1.0 if 3 <= k <= 4 else 30.0)} for k in range(1, 10)}
    assert contato.parados(d, {k: None for k in range(10)}, "pé E")[0] == set()
    quadros, t = _cena_com_camera()
    t[5]["visivel"][27] = 0.1
    est = contato.estados(quadros, [t], [confianca.estados(t, 480, 360)])[0]
    assert est[5]["pé E"] == ("nao_sei", None)


def test_superficie_marcada_vem_antes_do_chao_e_sem_calibracao_nao_ha_nome():
    grade = (None, np.eye(3))
    mesa = [("mesa", np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float))]
    assert contato.superficie(np.array([5.0, 5.0]), grade, mesa, 0.7) == "mesa"
    assert contato.superficie(np.array([50.0, 5.0]), grade, mesa, 0.1) == "chão"
    assert contato.superficie(np.array([50.0, 5.0]), grade, mesa, 0.9) is None
    assert contato.superficie(np.array([5.0, 5.0]), None, mesa, 0.0) is None


def test_camera_parada_e_mexendo_e_trecho_curto_se_junta():
    valores = [None] + [0.0] * 60 + [0.01] * 60 + [0.0] * 5 + [0.01] * 40
    t = camera.trechos(valores, 30.0)
    assert [x["camera"] for x in t] == ["parada", "mexendo"]
    quadros, pessoa = _cena_com_camera(pe_anda=0)
    d = camera.deslocamentos(quadros, [pessoa])
    assert abs(np.median(d[1:]) - 3 / 480) < 0.001


def test_flecha_de_reta_e_de_curva():
    y, x = np.mgrid[0:200, 0:200].astype(float)
    reta = np.clip((x - 100) * 60 + 128, 0, 255)
    curva = np.clip((x - 100 - 4 * (1 - ((y - 100) / 90) ** 2)) * 60 + 128, 0, 255)
    assert lente.flecha(reta, (100, 10), (100, 190))[0] < 0.3
    assert abs(lente.flecha(curva, (100, 10), (100, 190))[0] - 4) < 0.6


# ---------------------------------------------------------------- grade obrigatória e câmera inclinada

def _camera_sintetica():
    """Câmera a 1,5 m, olhando 20° para baixo e virada 30° em relação às juntas do piso."""
    f, h, baixo, vira = 700.0, 1.5, np.radians(20), np.radians(30)
    n = np.array([0.0, -np.cos(baixo), -np.sin(baixo)])
    frente = np.array([0.0, -np.sin(baixo), np.cos(baixo)])
    direita = np.array([1.0, 0.0, 0.0])
    e1 = np.cos(vira) * direita + np.sin(vira) * frente
    e2 = np.cross(n, e1)
    return piso.CameraInclinada(480, 850, f, np.stack((e1, e2, n), 1), h), (direita, frente, n)


def _marcas_sinteticas(cam, eixos, lado=0.45):
    direita, frente, n = eixos
    origem = -cam.h * n + 2.5 * frente
    pct = np.array([4.8, 8.5])
    no_piso = lambda a, b: list(cam.projetar(origem + a * cam.e1 + b * cam.e2) / pct)
    marcas = {"piso": {"a": [no_piso(-0.6, i * lado) + no_piso(0.6, i * lado) for i in (-1, 0, 1)],
                       "b": [no_piso(i * lado, -0.6) + no_piso(i * lado, 0.6) for i in (-1, 0, 1)]}}
    pe = cam.projetar(-cam.h * n + 3.0 * frente) / pct
    topo = cam.projetar(-cam.h * n + 3.0 * frente + 1.7 * n) / pct
    marcas["referencia"] = {"pe": list(pe), "topo": list(topo), "metros": 1.7}
    return marcas


def test_piso_recupera_lente_altura_inclinacao_e_lado_do_ladrilho():
    cam, eixos = _camera_sintetica()
    achada, relato = piso.calibrar(480, 850, _marcas_sinteticas(cam, eixos))
    assert abs(achada.f - 700) < 1 and abs(achada.h - 1.5) < 0.005
    assert abs(relato["inclinacao_graus"] - 20) < 0.2 and relato["lado_do_piso_m"] == 0.45


def test_alturas_de_uma_pessoa_em_pe_com_a_camera_inclinada():
    cam, (_, frente, n) = _camera_sintetica()
    base = -cam.h * n + 3.0 * frente
    for altura in (0.0, 0.9, 1.7):
        ponto = cam.projetar(base + altura * n)
        assert abs(cam.altura(ponto, cam.distancia(cam.projetar(base))) - altura) < 1e-6
    assert abs(cam.distancia(cam.projetar(base)) - 3.0) < 1e-6
    assert cam.distancia((240, cam.hy - 40)) is None


def test_o_pe_nunca_fica_abaixo_do_piso():
    cam, (_, frente, n) = _camera_sintetica()
    r = {"pontos": np.zeros((39, 5))}
    visto = np.zeros(33, bool)
    visto[[27, 29, 31]] = True
    r["pontos"][[27, 29, 31], :2] = cam.projetar(-cam.h * n + 3.0 * frente)
    assert abs(chao.limite_do_chao(cam, np.eye(3), r, visto) - 3.0) < 1e-6


def test_trecho_sem_grade_so_com_motivo_declarado():
    esp = {"tomadas": [{"de_s": 1.0, "ate_s": 2.0}], "sem_chao": [{"de_s": 0.0, "ate_s": 0.5, "motivo": "sem piso"}]}
    estado = chao.cobertura(esp, 0.0, 10.0, 30)
    assert estado[0] == "sem piso" and estado[15] == "grade" and estado[25] is None
    assert chao.faltando(estado, 0.0, 10.0) == [(0.6, 0.9), (2.1, 2.9)]
    with pytest.raises(SystemExit):
        chao.cobertura({"sem_chao": [{"de_s": 0, "ate_s": 1, "motivo": " "}]}, 0.0, 10.0, 30)


def test_sem_tomadas_o_programa_se_recusa_antes_de_abrir_o_video():
    with pytest.raises(SystemExit) as erro:
        varios.main(["nao-existe.mp4", "--saida", "x"])
    assert "obrigatória" in str(erro.value)


# ---------------------------------------------------------------- etapa 6: curvas de um salto

def _dados_de_um_salto(g=9.81, fps=30.0):
    """Pessoa em pé, agacha, sai do chão com a velocidade de um voo de 12 quadros, amortece e volta."""
    voo = 12 / fps
    alturas = [1.0] * 15 + list(np.linspace(1.0, 0.8, 8)) + list(np.linspace(0.8, 1.0, 6))[1:]
    alturas += [1.0 + g * t * (voo - t) / 2 + 0.06 for t in (np.arange(1, 12) / fps)]
    alturas += list(np.linspace(1.0, 0.85, 7)) + list(np.linspace(0.85, 1.0, 8)) + [1.0] * 10
    membro = {"estado": "estimado"}
    linhas = [{"q": k, "membros": {"perna_esq": membro, "perna_dir": membro},
               "juntas_graus": {n: 5.0 for n in ("joelho_e", "joelho_d", "quadril_e", "quadril_d")},
               "chao": {"alturas_m": {"centro de massa": float(h)}, "tronco_graus": 3.0}}
              for k, h in enumerate(alturas)]
    return {"fps": fps, "pessoas": [{"quadros": linhas}]}


def test_salto_sintetico_e_achado_e_confere_com_a_gravidade():
    s, voos, saltos = curvas.analisar(_dados_de_um_salto())
    assert len(voos) == 1 and saltos[0]["confere_com_a_gravidade"]
    assert abs(saltos[0]["g_medido"] - 9.81) < 1.0
    assert 0.18 <= saltos[0]["agachou_m"] <= 0.22 and 0.13 <= saltos[0]["afundou_na_chegada_m"] <= 0.17


def test_subida_lenta_nao_passa_como_voo_e_sem_altura_o_programa_para():
    _, _, saltos = curvas.analisar(_dados_de_um_salto(g=3.0))
    assert not saltos or not saltos[0]["confere_com_a_gravidade"]
    dados = _dados_de_um_salto()
    for x in dados["pessoas"][0]["quadros"]:
        x.pop("chao")
    with pytest.raises(SystemExit):
        curvas.analisar(dados)


def test_perna_sem_confianca_vira_buraco_na_curva():
    dados = _dados_de_um_salto()
    dados["pessoas"][0]["quadros"][5]["membros"]["perna_esq"] = {"estado": "nao_sei"}
    s, _, _ = curvas.analisar(dados)
    assert np.isnan(s["joelho_e"][5]) and not np.isnan(s["joelho_d"][5])
    assert curvas.grafico(s, [], []).size[0] == 1280


def test_centro_de_massa_de_um_boneco_em_pe_fica_perto_do_quadril():
    p = np.zeros((33, 2))
    alturas = {0: 160, 11: 140, 12: 140, 13: 110, 14: 110, 15: 85, 16: 85, 23: 90, 24: 90, 25: 50, 26: 50, 27: 8, 28: 8}
    for i, h in alturas.items():
        p[i] = (0, 200 - h)
    assert 90 <= 200 - varios.centro_de_massa(p)[1] <= 105


def test_no_voo_confirmado_os_pes_saem_como_soltos():
    dados = _dados_de_um_salto()
    pessoa = dados["pessoas"][0]
    apoio = {"estado": "apoiado", "superficie": "chão"}
    for x in pessoa["quadros"]:
        x["contatos"] = {"pé E": dict(apoio), "pé D": dict(apoio)}
    contatos = [{x["q"]: {"pé E": ("apoiado", "chão"), "pé D": ("apoiado", "chão")} for x in pessoa["quadros"]}]
    varios.soltar_no_voo(dados["pessoas"], contatos, dados["fps"])
    soltos = [x["q"] for x in pessoa["quadros"] if x["contatos"]["pé E"]["estado"] == "solto"]
    assert 8 <= len(soltos) <= 13 and contatos[0][soltos[0]]["pé D"] == ("solto", None)
    assert pessoa["quadros"][0]["contatos"]["pé E"]["estado"] == "apoiado"


def _multidao(altura_camera=2.1, horizonte=460.0, f=350.0, distancias=(3, 4, 5, 6, 8, 10, 12, 15)):
    """Caixas (em %) de pessoas de 1,65 m num quadro 480×854 com a câmera sem giro e quase nivelada."""
    sobe = (horizonte - 427) / f
    frente, n = np.array([0.0, sobe, 1.0]) / np.hypot(sobe, 1), np.array([0.0, -1.0, sobe]) / np.hypot(sobe, 1)
    projetar = lambda x: x[:2] / x[2] * f + (240, 427)
    caixas = []
    for i, d in enumerate(distancias):
        pe = -altura_camera * n + d * frente + [(-1) ** i * 0.3 * (i % 3), 0, 0]
        (x, y1), (_, y0) = projetar(pe), projetar(pe + 1.65 * n)
        caixas.append([(x - 12) / 4.8, y0 / 8.54, (x + 12) / 4.8, y1 / 8.54])
    return caixas


def test_a_altura_das_pessoas_da_o_horizonte_e_a_altura_da_camera():
    cam, relato = piso.calibrar(480, 854, {"pessoas": _multidao(), "focal_larguras": 350 / 480})
    assert abs(cam.hy - 460) < 3
    assert abs(cam.h - 2.1) < 0.05
    assert abs(relato["pessoas"]["perto_m"] - relato["pessoas"]["longe_m"]) < 0.03
    with pytest.raises(SystemExit):                          # sem listras, a lente tem de ser informada
        piso.calibrar(480, 854, {"pessoas": _multidao()})


def test_grade_de_multidao_e_recusada_quando_as_alturas_nao_batem():
    caixas = _multidao()
    for c, k in zip(caixas, (1, 0.6, 1.35, 0.7, 1, 1.4, 0.65, 1.3)):   # sentados, crianças, caixas erradas
        c[1] = c[3] - k * (c[3] - c[1])
    with pytest.raises(SystemExit):
        piso.calibrar(480, 854, {"pessoas": caixas, "focal_larguras": 0.73})


def test_limite_conhecido_pes_cortados_de_todos_passam_sem_aviso():
    """A conferência é de coerência: se todos perdem a mesma fração das pernas, a câmera sai alta e nada acusa."""
    caixas = _multidao()
    for c in caixas:
        c[3] -= 0.3 * (c[3] - c[1])
    cam, relato = piso.calibrar(480, 854, {"pessoas": caixas, "focal_larguras": 350 / 480})
    assert cam.h > 2.2 and relato["pessoas"]["variacao_da_altura_pct"] < 3


def test_uma_caixa_ruim_nao_arrasta_o_ajuste():
    caixas = _multidao()
    caixas[2][3] -= 0.5 * (caixas[2][3] - caixas[2][1])
    cam, _ = piso.calibrar(480, 854, {"pessoas": caixas, "focal_larguras": 350 / 480})
    assert abs(cam.h - 2.1) < 0.15 and abs(cam.hy - 460) < 15


def test_distancia_pelo_pe_so_nas_tomadas_que_pedem():
    esp = {"tomadas": [{"de_s": 1.0, "ate_s": 2.0, "pe_no_chao": True}, {"de_s": 3.0, "ate_s": 4.0}]}
    assert varios.pe_no_chao(esp, 1.5)
    assert not varios.pe_no_chao(esp, 2.5) and not varios.pe_no_chao(esp, 3.5)


def _piso_com_juntas():
    """(câmera, imagem de um piso claro com juntas escuras sobre as linhas da grade dela)."""
    from PIL import ImageDraw, ImageFilter
    c = _camera_sintetica()[0]
    linhas = chao.linhas_da_grade(c, longe=10.0)
    grande = Image.new("L", (int(c.larg) * 3, int(c.alt) * 3), 190)
    d = ImageDraw.Draw(grande)
    for linha in linhas:
        d.line([tuple(map(float, p)) for p in linha * 3], fill=70, width=5)
    img = grande.filter(ImageFilter.GaussianBlur(1.5)).resize((int(c.larg), int(c.alt)), Image.LANCZOS)
    return c, np.asarray(img, np.float32) / 255, juntas.amostras(linhas)


def _deslocado(cinza, m):
    """O mesmo piso visto depois que a tela se mexeu pela matriz `m` (referência → quadro)."""
    alt, larg = cinza.shape
    q = Image.fromarray(np.uint8(cinza * 255))
    volta = np.linalg.inv(m)
    volta /= volta[2, 2]
    return np.asarray(q.transform((larg, alt), Image.PERSPECTIVE, tuple(volta.ravel()[:8]), Image.BICUBIC,
                                  fillcolor=190), np.float32) / 255


def test_grade_se_prende_na_junta_partindo_de_um_palpite_errado():
    c, cinza, grade = _piso_com_juntas()
    horizonte = chao.transferir(np.eye(3), c.inclinar((c.cx, c.hy)))[1] + 0.05 * cinza.shape[0]
    certo = np.array([[1.004, 0.006, 3.0], [-0.005, 0.997, -2.0], [0, 0, 1.0]])
    quadro = _deslocado(cinza, certo)
    preso = juntas.encaixar(quadro, np.eye(3), grade, [], horizonte)
    assert preso is not None
    vistos = grade[0][grade[0][:, 1] > cinza.shape[0] * 0.6]
    erro = np.linalg.norm(chao.transferir(preso, vistos) - chao.transferir(certo, vistos), axis=1)
    assert np.median(erro) < 0.8


def test_so_prende_onde_ha_juntas():
    c, cinza, grade = _piso_com_juntas()
    horizonte = c.inclinar((c.cx, c.hy))[1] + 0.05 * cinza.shape[0]
    ruido = np.random.default_rng(1).normal(0.5, 0.1, cinza.shape).astype(np.float32)
    assert juntas.tem_juntas(cinza, grade, [], horizonte)
    assert not juntas.tem_juntas(ruido, grade, [], horizonte)
    assert juntas.encaixar(np.full(cinza.shape, 0.5, np.float32), np.eye(3), grade, [], horizonte) is None


def test_grade_nao_escorrega_e_para_quando_o_piso_some():
    c, cinza, _ = _piso_com_juntas()
    sorte = np.random.default_rng(2)
    textura = sorte.normal(0, 0.02, cinza.shape).astype(np.float32)
    mov = lambda k: np.array([[1.0, 0, 1.5 * k], [0, 1.0, -0.7 * k], [0, 0, 1.0]])
    quadros = [np.repeat(np.uint8(np.clip(_deslocado(np.clip(cinza + textura, 0, 1), mov(k)), 0, 1) * 255)[..., None],
                         3, axis=2) for k in range(10)]
    quadros += [np.full_like(quadros[0], 128)] * 8 + quadros[-1:] * 2
    matrizes, _ = chao.acompanhar(quadros, 0, 0, len(quadros) - 1, c, perdoa=5)
    assert set(matrizes) == set(range(10))
    ponto = np.array([[cinza.shape[1] / 2, cinza.shape[0] * 0.8]])
    assert np.linalg.norm(chao.transferir(matrizes[9], ponto) - chao.transferir(mov(9), ponto)) < 1.5


@pytest.mark.parametrize("escala", [1.0, 1.5])
def test_vista_de_lado_desconta_a_inclinacao_da_camera(escala):
    cam, (direita, frente, n) = _camera_sintetica()
    pe = -cam.h * n + 3.0 * frente
    alturas_m = np.array([0.0, 0.9, 1.7])
    tela = np.array([cam.projetar(pe + a * n) for a in alturas_m])
    fundo = np.array([(pe + a * n)[2] for a in alturas_m])          # profundidade ao longo do eixo da câmera
    base = (pe + 0.9 * n)[2]
    pontos = np.column_stack((tela, (fundo - base) * cam.f)) * escala
    pontos[:, 2] = (fundo / base - 1) * cam.f * escala              # mesma convenção do z do corpo: em pixels
    converter = chao.para_o_piso(cam, np.eye(3), 3.0, tela[1], escala)
    m = converter(pontos)
    assert np.allclose(-m[:, 1], alturas_m, atol=0.01)              # em pé no piso, e y positivo é para baixo
    assert np.ptp(m[:, 2]) < 0.01                                   # pessoa na vertical: mesma distância de cima a baixo
    assert np.ptp(tela[:, 1]) > 0 and np.ptp(fundo) > 0.3           # na câmera ela estava inclinada
    pontos[:, 2] += 0.1 * cam.f * escala                            # erro de profundidade não mexe na altura
    assert np.allclose(-converter(pontos)[:, 1], alturas_m, atol=0.01)


def _tronco_em(x, y, tronco=100.0, graus=0.0):
    r = {"pontos": np.zeros((39, 5))}
    a = np.radians(graus)
    r["pontos"][[23, 24], :2] = (x, y)
    r["pontos"][[11, 12], :2] = (x + tronco * np.sin(a), y - tronco * np.cos(a))
    return r


def test_limpeza_tira_o_salto_isolado_e_nao_o_mortal():
    parado = {k: _tronco_em(200, 500) for k in range(30)}
    parado[10] = _tronco_em(200, 500, tronco=270)
    parado[20] = _tronco_em(200, 500, graus=85)
    assert limpeza.saltos_isolados(parado) == [10, 20]
    mortal = {k: _tronco_em(200, 500, graus=24.0 * k) for k in range(30)}          # uma volta a cada meio segundo
    assert limpeza.saltos_isolados(mortal) == []
    deitando = {k: _tronco_em(200, 500, tronco=100 - 2 * k, graus=3.0 * k) for k in range(30)}
    assert limpeza.saltos_isolados(deitando) == []


def test_limpeza_tira_a_trilha_repetida_e_mantem_vizinho_de_verdade():
    longa = {k: _tronco_em(200, 500) for k in range(20)}
    repetida = {k: _tronco_em(205, 520, tronco=118) for k in range(9)}             # mesmos ombros, outro quadril
    vizinha = {k: _tronco_em(260, 500) for k in range(20)}
    ficam, relato = limpeza.limpar([repetida, longa, vizinha], vida_minima=8)
    assert [len(t) for t in ficam] == [20, 20] and relato["repetido"] == 9 and relato["trilhas_descartadas"] == 1
    assert len(repetida) == 9                                                      # a entrada não muda


def test_a_pessoa_principal_nao_muda_dentro_da_tomada():
    def pessoa(altura):
        r = {"pontos": np.zeros((39, 5)), "visivel": np.ones(33)}
        r["pontos"][:33, 0] = 200
        r["pontos"][:33, 1] = np.linspace(100, 100 + altura, 33)
        return r
    perto = {k: pessoa(300 if k != 3 else 40) for k in range(6)}             # some de tamanho num quadro
    longe = {k: pessoa(100) for k in range(12)}
    corte = [k == 6 for k in range(12)]
    foco = varios.principais([longe, perto], corte, 480, 850)
    assert [foco[k] for k in range(12)] == [1] * 6 + [0] * 6
    medidas = {(0, k): None for k in range(12)}                              # só a de longe tem os pés no chão
    assert set(varios.principais([longe, perto], corte, 480, 850, medidas).values()) == {0}


def test_limpeza_pega_o_salto_logo_depois_de_um_buraco():
    t = {k: _tronco_em(200, 500) for k in (0, 1, 2, 8, 10, 11, 12, 13)}
    t[8] = _tronco_em(200, 500, graus=80)
    assert limpeza.saltos_isolados(t) == [8]


def _cabeca_em(frente, cima=0.28, lado=0.0):
    """33 pontos em pé, tronco de 100 px (y para baixo, peito para -z), orelhas no deslocamento pedido da base."""
    p = np.zeros((33, 3))
    p[11], p[12], p[23], p[24] = (30, 0, 0), (-30, 0, 0), (15, 100, 0), (-15, 100, 0)
    peito = md.triedro(np.array((0.0, -100, 0)), p[11] - p[12])[:, 2]
    orelhas = np.array((lado * 100, -(volumes.PESCOCO_BASE + cima) * 100, 0)) + peito * frente * 100
    p[7], p[8] = orelhas + (8, 0, 0), orelhas - (8, 0, 0)
    p[0] = orelhas + peito * 10
    return p, peito


def test_cabeca_dentro_do_alcance_nao_muda():
    p, _ = _cabeca_em(0.05)
    saida, desvio = volumes.cabeca_no_limite(p)
    assert desvio == 0 and np.allclose(saida, p)


def test_cabeca_jogada_para_a_frente_volta_so_em_profundidade():
    p, peito = _cabeca_em(0.30)
    saida, desvio = volumes.cabeca_no_limite(p)
    d = (saida[7] + saida[8]) / 2 - (saida[11] + saida[12]) / 2 + (0, volumes.PESCOCO_BASE * 100, 0)
    assert desvio > 0.1
    assert np.degrees(np.arctan2(d @ peito, -d[1])) <= volumes.PESCOCO_FRENTE[1] + 0.5
    assert np.allclose(saida[:, :2], p[:, :2])               # na imagem nada se move
    assert np.allclose(saida[0] - saida[7], p[0] - p[7])     # a direção do rosto é a mesma
    assert np.allclose(saida[11:], p[11:])                   # só a cabeça


def test_de_perfil_a_cabeca_para_a_frente_e_o_que_se_ve():
    p, _ = _cabeca_em(0.30)
    perfil = p[:, [2, 1, 0]] * (-1, 1, 1)                    # o mesmo corpo girado 90°: "frente" vira x da imagem
    saida, desvio = volumes.cabeca_no_limite(perfil)
    assert desvio == 0 and np.allclose(saida, perfil)


def test_distancia_nunca_passa_da_do_pe_no_piso(monkeypatch):
    """Tronco que diz "mais longe que o pé" poria o pé abaixo do piso: vale o pé."""
    p, _ = _cabeca_em(0.05)
    trilha = {0: {"pontos": np.c_[p[:, 0] + 200, p[:, 1] + 100, p[:, 2]], "mundo": p / 100,
                  "visivel": np.ones(33), "presenca": np.ones(33)}}
    usadas = []
    monkeypatch.setattr(chao, "preparar", lambda *a: ({0: (None, np.eye(3))}, []))
    monkeypatch.setattr(chao, "distancias", lambda *a, **k: {0: 2.7})
    monkeypatch.setattr(chao, "limite_do_chao", lambda *a: 2.5)
    monkeypatch.setattr(chao, "alturas", lambda camera, matriz, z, *a: usadas.append(z) or {})
    monkeypatch.setattr(chao, "altura_de", lambda camera, matriz, z, ponto: (0.9, 0.0))
    medidas = varios.medir_chao([np.zeros((400, 400, 3), np.uint8)], [trilha], {}, 0.0, 30.0)[2]
    assert usadas == [2.5] and medidas[0, 0][0] == 2.5


# --- roupa: silhueta sintética ---------------------------------------------------------------

def _pessoa_com_silhueta(desenho):
    """Pessoa em pé num recorte 256×256 igual à imagem; `desenho(d)` pinta a silhueta."""
    p = np.zeros((33, 3))
    pontos = {0: (128, 40), 11: (148, 70), 12: (108, 70), 23: (142, 130), 24: (114, 130), 25: (142, 175),
              26: (114, 175), 27: (142, 220), 28: (114, 220)}
    for i, (x, y) in pontos.items():
        p[i, :2] = x, y
    mascara = Image.new("L", (256, 256), 0)
    desenho(ImageDraw.Draw(mascara))
    return {"pontos": p, "mundo": p / 100, "visivel": np.ones(33), "presenca": 1.0,
            "silhueta": (np.asarray(mascara), np.eye(2), np.zeros(2))}


def _duas_pernas(d):
    d.rectangle([105, 30, 151, 130], fill=255)
    d.rectangle([134, 130, 150, 225], fill=255)
    d.rectangle([106, 130, 122, 225], fill=255)


def _manto(d):
    d.polygon([(128, 25), (200, 230), (56, 230)], fill=255)


def test_perna_a_mostra_continua_vista():
    trilha = {k: _pessoa_com_silhueta(_duas_pernas) for k in range(9)}
    assert roupa.cobertas(trilha) == {}


def test_manto_tira_as_pernas_das_medidas_e_da_o_motivo():
    trilha = {k: _pessoa_com_silhueta(_manto) for k in range(9)}
    contagem = roupa.marcar([trilha])
    assert contagem["perna_esq"] == contagem["perna_dir"] == 9
    assert trilha[4]["visivel"][[25, 26, 27, 28]].max() == 0 and trilha[4]["visivel"][[11, 23, 24]].min() == 1
    estados = confianca.estados(trilha, 256, 256)
    assert estados[4]["perna_esq"] == ("nao_sei", ["coberta"])
    assert estados[4]["braco_esq"] != ("nao_sei", ["coberta"])


def test_um_quadro_solto_nao_marca_e_deitado_nao_e_julgado():
    trilha = {k: _pessoa_com_silhueta(_duas_pernas) for k in range(9)}
    trilha[4] = _pessoa_com_silhueta(_manto)
    assert roupa.cobertas(trilha) == {}
    deitado = _pessoa_com_silhueta(_manto)
    deitado["pontos"] = deitado["pontos"][:, [1, 0, 2]]      # o corpo na horizontal da imagem
    assert roupa.cobertas({k: deitado for k in range(9)}) == {}


def test_atraso_do_tecido_e_recuperado_e_ruido_nao_vira_atraso():
    t = np.arange(150) / 30
    ombros = np.sin(2 * np.pi * 1.0 * t)
    tecido = np.sin(2 * np.pi * 1.0 * (t - 0.2)) * 0.5
    achado = roupa.atraso(ombros, tecido, 30)
    assert achado is not None and achado[0] == pytest.approx(0.2, abs=0.04) and achado[1] > 0.9
    assert roupa.atraso(ombros, np.random.default_rng(1).normal(size=150), 30) is None


def test_atraso_zero_do_tecido_nao_vira_numero():
    assert "não deu para medir" in roupa.frase_do_atraso((0.0, 0.9), 60)
    assert "não deu para medir" in roupa.frase_do_atraso((1 / 60, 0.9), 60)
    assert "não deu para medir" in roupa.frase_do_atraso(None, 60)
    assert "0.20 s de atraso" in roupa.frase_do_atraso((0.2, 0.8), 30)


def test_linha_da_grade_atras_da_camera_nao_risca_o_ceu():
    class Camera:
        def horizonte(self):
            return np.array(((0.0, 50.0), (200.0, 50.0)))

    matriz = np.array(((1.0, 0, 0), (0, 1.0, 0), (0, -0.004, 1.0)))    # quem está abaixo de y=250 fica "atrás"
    tela = Image.new("RGB", (200, 400))
    linha = np.stack((np.full(50, 100.0), np.linspace(60, 390, 50)), axis=1)
    chao.desenhar(ImageDraw.Draw(tela, "RGBA"), Camera(), matriz, 1.0, [linha], 200)
    assert not np.asarray(tela)[:40].any()


def test_camera_que_segue_usa_a_mesma_calibracao_em_todos_os_quadros():
    quadros = [np.zeros((1276, 720, 3), np.uint8)] * 4
    tomada = {"nome": "andando", "de_s": 0, "ate_s": 1, "quadro_s": 0, "camera_segue": True, "juntas": False,
              "focal_larguras": 2.25, "piso": {"a": [[2.1, 67.4, 33.3, 48.6], [69.1, 47.6, 97.2, 61.1]],
                                               "b": [[4, 93, 40, 93], [60, 80, 96, 80]]},
              "referencia": {"pe": [53.5, 98.0], "topo": [47.0, 44.8], "metros": 1.8}}
    grades, relatos = chao.preparar(quadros, {"tomadas": [tomada]}, 0.0, 30.0, [])
    assert sorted(grades) == [0, 1, 2, 3]
    assert all(np.array_equal(m, np.eye(3)) for _, m in grades.values())
    assert "lado_do_piso_m" not in relatos[0] and "camera_segue" in relatos[0]


def test_filtro_ligando_nao_e_corte_mas_outra_cena_e():
    sorte = np.random.default_rng(3)
    cena = np.kron(sorte.integers(40, 180, (18, 32)), np.ones((10, 10))).astype(float)
    outra = np.kron(sorte.integers(40, 180, (18, 32)), np.ones((10, 10))).astype(float)
    rgb = lambda x: np.repeat(np.clip(x, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    filtro = varios.cortes([rgb(cena)] * 3 + [rgb(cena * 0.55 + 10)] * 3)
    assert not any(filtro)
    assert varios.cortes([rgb(cena)] * 3 + [rgb(outra * 0.55 + 10)] * 3)[3]


def test_quadro_repetido_nao_faz_a_camera_parecer_parada():
    sorte = np.random.default_rng(4)
    fundo = np.kron(sorte.integers(0, 255, (60, 90)), np.ones((8, 8))).astype(np.uint8)
    quadros = [np.repeat(fundo[:360, 4 * (k // 2):4 * (k // 2) + 640, None], 3, axis=2) for k in range(12)]
    v = camera.deslocamentos(quadros, [], None, 30.0)
    assert all(x is None for x in v[1::2])                # ímpares repetem o anterior
    medidos = [x for x in v[2::2] if x is not None]
    assert medidos and np.median(medidos) == pytest.approx(2 / 640, rel=0.25)


def test_vista_declarada_desfaz_a_troca_e_marca_o_quadro():
    certo, trocado = corpo_falso(False), corpo_falso(True)
    trilhas = [{0: certo, 1: trocado, 40: corpo_falso(True)}]
    esp = {"tomadas": [{"de_s": 0, "ate_s": 1, "vista": "costas"}]}
    assert varios.corrigir_vista(trilhas, esp, 0.0, 30.0) == 1
    assert trilhas[0][1]["lados_corrigidos"] and trilhas[0][0] is certo
    assert trilhas[0][1]["pontos"][11][0] < trilhas[0][1]["pontos"][12][0]
    assert "lados_corrigidos" not in trilhas[0][40]       # fora da tomada declarada nada muda
    assert trocado["pontos"][11][0] > trocado["pontos"][12][0]   # o observado continua intacto
    assert varios.vista_de({"sem_chao": [{"de_s": 2, "ate_s": 3, "vista": "costas"}]}, 0.0, 30.0, 75) == "costas"


def _pernas_andando(trocados=(), cruza=False):
    """Pernas vistas de costas, alternando em altura; `trocados` = quadros com os rótulos das pernas invertidos."""
    trilha = {}
    for k in range(40):
        p = np.zeros((33, 3))
        p[[11, 12], :2] = [[80, 100], [120, 100]]
        p[[23, 24], :2] = [[88, 200], [112, 200]]
        fase = 2 * np.pi * k / 20 + np.pi / 2
        xe, xd = 88.0, 112.0
        if cruza:                                       # passo cruzado breve: os pés se cruzam e voltam
            entra = max(0, 20 - abs(k - 20) * 2)
            xe, xd = 88 + entra, 112 - entra
        for j, x, sinal in ((25, (88 + xe) / 2, 1), (27, xe, 1), (26, (112 + xd) / 2, -1), (28, xd, -1)):
            alto = 260 if j < 27 else 320
            p[j, :2] = [x, alto + sinal * 15 * np.sin(fase)]
        r = {"pontos": p, "mundo": np.zeros((33, 3)), "visivel": np.ones(33)}
        if k in trocados:
            r = md.trocar_pares(r, md.PARES_DA_PERNA)
        trilha[k] = r
    return trilha


def test_pernas_trocadas_sao_achadas_so_onde_trocaram():
    trocados = {5, 6, 7, 18, 30, 31}
    trilha = _pernas_andando(trocados)
    assert md.pernas_trocadas(trilha, {k: "costas" for k in trilha}) == trocados
    assert md.pernas_trocadas(trilha, {}) == set()      # sem vista declarada nada muda


def test_passo_cruzado_lento_nao_e_desfeito():
    trilha = _pernas_andando(cruza=True)
    assert md.pernas_trocadas(trilha, {k: "costas" for k in trilha}) == set()


def test_pernas_trocadas_desde_o_comeco_sao_achadas_pela_vista():
    trilha = _pernas_andando(set(range(0, 8)))
    assert md.pernas_trocadas(trilha, {k: "costas" for k in trilha}) == set(range(0, 8))


def test_filtro_de_profundidade_tira_o_pulo_e_poupa_o_movimento_rapido():
    trilha = {}
    for k in range(30):
        mundo = np.zeros((33, 3))
        mundo[27, 2] = mundo[29, 2] = 0.45 if k == 10 else 0.05     # pulo de um quadro
        mundo[15, 2] = 0.06 * min(k, 20)                              # soco: rápido, num sentido só
        trilha[k] = {"mundo": mundo}
    fora = md.picos_de_profundidade(trilha, set(range(30)))
    assert list(fora) == [10]
    assert fora[10][27, 2] == pytest.approx(0.05) and fora[10][29, 2] == pytest.approx(0.05)
    assert fora[10][15, 2] == pytest.approx(0.6)
    assert trilha[10]["mundo"][27, 2] == pytest.approx(0.45)        # o observado continua intacto


def test_caixa_declarada_e_interpolada_e_so_vale_no_trecho():
    esp = {"sem_chao": [{"de_s": 1, "ate_s": 3, "alvo": [[1.0, 10, 20, 30, 40], [2.0, 20, 20, 40, 40]]}]}
    meio = varios.caixas_declaradas(esp, 0.0, 30.0, 45, 1000, 500)
    assert len(meio) == 1 and meio[0] == pytest.approx([150, 100, 350, 200])
    assert varios.caixas_declaradas(esp, 0.0, 30.0, 75, 1000, 500) == []
    assert varios.caixas_declaradas({}, 0.0, 30.0, 45, 1000, 500) == []


def test_coerencia_avisa_pernas_trocadas_e_fica_quieta_na_marcha_limpa():
    vistas = {k: "costas" for k in range(60)}
    limpa = coerencia.medir(_pernas_andando(), vistas)
    assert limpa["pernas_cruzadas"] == [] and limpa["saltos_de_profundidade"] == []
    assert coerencia.resumo("P1", limpa) is None
    trocada = coerencia.medir(_pernas_andando(trocados=(20, 21)), vistas)
    assert trocada["pernas_cruzadas"] and "cruzadas" in coerencia.resumo("P1", trocada)
    assert coerencia.medir({k: v for k, v in list(_pernas_andando().items())[:5]}, vistas) is None


def _pele(dx=0, dy=0, seed=3):
    """Textura de pouco contraste, como pele (dobras grandes e poros), deslocada de (dx, dy) pixels."""
    rng = np.random.default_rng(seed)
    soma = 0.0
    for lado in ((15, 20), (45, 60), (180, 240)):
        ruido = Image.fromarray(rng.integers(0, 256, lado, dtype=np.uint8)).resize((480, 360), Image.Resampling.BICUBIC)
        soma = soma + np.asarray(ruido, np.float32) - 128
    base = 150 + soma * 0.06
    img = np.roll(base, (dy, dx), (0, 1)).round().astype(np.uint8)
    return np.repeat(img[:, :, None], 3, 2)


def test_testemunha_acha_o_deslocamento_conhecido_em_pouco_contraste():
    pontos = np.array([[x, y] for x in range(140, 341, 40) for y in range(120, 241, 40)], float)
    pares = testemunha.comparar([_pele(), _pele(6, -4)], {0: pontos, 1: pontos + (6, -4)})
    par = pares[1]
    assert par["ok"].mean() > 0.6
    assert np.median(np.linalg.norm(par["pixel"][par["ok"]] - (6, -4), axis=1)) < 0.3
    r = testemunha.resumir(pares, 100.0)
    assert r["sobra_mediana_px"] < 0.3 and r["quadros_para_olhar"] == []


def test_testemunha_acusa_ponto_que_anda_com_a_imagem_parada():
    pontos = np.array([[x, y] for x in range(140, 341, 40) for y in range(120, 241, 40)], float)
    pares = testemunha.comparar([_pele(), _pele()], {0: pontos, 1: pontos + (12, 0)})
    r = testemunha.resumir(pares, 100.0)
    assert r["ruido_parado_mediana_px"] == pytest.approx(12, abs=0.5) and r["quadros_para_olhar"] == [1]
    assert testemunha.quietos(pares) == [1]
    assert testemunha.piso(pares, {1: 5.0}) is None


def test_corpo_inferido_respeita_os_ossos_e_nao_inventa_perna():
    import corpo
    olho, frente = np.zeros(3), np.array([0.0, 0.0, 1.0])
    mao = np.array([0.25, 0.35, 0.35])
    j = corpo.inferir(olho, frente, {"dir": mao}, {})
    assert "cotovelo_dir" in j and "cotovelo_esq" not in j and not any(n.startswith("joelho") for n in j)
    assert abs(np.linalg.norm(j["cotovelo_dir"] - j["ombro_dir"]) - corpo.BRACO) < 1e-6
    assert abs(np.linalg.norm(mao - j["cotovelo_dir"]) - corpo.ANTEBRACO) < 1e-6
    assert j["ombro_dir"][0] > j["ombro_esq"][0]


def test_quadril_vai_ate_onde_a_perna_alcanca_e_mao_longe_leva_o_tronco():
    import corpo
    olho, frente = np.zeros(3), np.array([0.0, 0.0, 1.0])
    em_pe = corpo.inferir(olho, frente, {}, {})
    sentado = corpo.inferir(olho, frente, {}, {"esq": [-0.1, 0.75, 0.75], "dir": [0.1, 0.75, 0.75]})
    assert sentado["quadril_esq"][2] > em_pe["quadril_esq"][2] + 0.05      # pé longe à frente: o quadril vai até ele
    assert sentado["joelho_esq"][2] > sentado["quadril_esq"][2]
    longe = corpo.inferir(olho, frente, {"dir": [0.2, 0.3, 1.0]}, {})
    assert longe["pescoco"][2] > em_pe["pescoco"][2] + 0.1


def test_camera_da_primeira_pessoa_mede_um_deslocamento_conhecido():
    import pov
    r = np.random.default_rng(3)
    base = sum(np.asarray(Image.fromarray(r.integers(0, 255, (360 // n, 640 // n), np.uint8)).resize((640, 360), Image.BICUBIC),
                          np.float32) for n in (4, 16, 48)) / 3
    a = np.repeat(base[..., None], 3, 2).astype(np.uint8)
    b = np.roll(a, (40, -24), (0, 1))
    m = pov.camera(a, b, [])
    assert m is not None and abs(m["dx"] + 24) < 0.5 and abs(m["dy"] - 40) < 0.5 and abs(m["giro"]) < 0.1


def test_distancia_pela_mao_marcada_e_ponto_3d_olhando_para_baixo():
    import pov
    mao = {"pontos": None, "marca": [[100, 100], [100, 20]]}
    z, origem = pov.distancia_da_mao(mao, 500)
    assert origem == "marca" and abs(z - 500 * pov.PUNHO_DEDO_M / 80) < 1e-9
    p = pov.ponto_3d(640, 360, 1.0, 500, (1280, 720), 90)      # centro da imagem, olhando para o chão
    assert np.allclose(p, [0, 1, 0], atol=1e-9)


def test_dual_quaternion_mantem_o_raio_numa_torcao_que_a_mistura_simples_esmaga():
    import esqueleto as es
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    anel = np.column_stack((np.zeros(24), np.cos(a), np.sin(a)))          # anel em volta do eixo x, meio a meio
    pesos = np.full((24, 2), 0.5)
    r = np.array([np.eye(3), es.matriz(np.r_[np.cos(np.radians(75)), np.sin(np.radians(75)), 0, 0])])   # 150° em x
    t = np.zeros((2, 3))
    raio = lambda v: float(np.linalg.norm(v[:, 1:], axis=1).mean())
    assert abs(raio(es.dual_quaternion(anel, pesos, r, t)) - 1.0) < 1e-9
    assert raio(es.mistura_linear(anel, pesos, r, t)) < 0.3


def test_quaternio_e_euler_voltam_a_mesma_rotacao():
    import esqueleto as es
    r = np.random.default_rng(7)
    for _ in range(50):
        q = r.normal(size=4)
        m = es.matriz(q)
        assert np.allclose(es.matriz(es.quaternio(m)), m, atol=1e-9)
        z, x, y = np.radians(es.euler_zxy(m))
        rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
        rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
        ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
        assert np.allclose(rz @ rx @ ry, m, atol=1e-7)


def test_boneco_padrao_nao_estica_e_o_bvh_volta_igual(molde, tmp_path):
    import esqueleto as es
    b = es.Boneco(molde, "anime")
    repouso = {n: np.eye(3) for n in b.ossos}
    v, _ = b.posar(repouso, chao=False)
    assert np.allclose(v + b.junta["pelvis"], b.v, atol=1e-9)
    r = np.random.default_rng(5)
    poses = [{n: es.matriz(np.r_[1.0, r.normal(scale=0.3, size=3)]) for n in b.ossos} for _ in range(4)]
    tamanho = lambda p: np.array([np.linalg.norm(p[n] - p[es.PAIS[n]]) for n in b.ossos[1:]])
    base = tamanho(b.posar(repouso)[1])
    assert all(np.allclose(tamanho(b.posar(q)[1]), base) for q in poses)
    es.gravar_bvh(tmp_path / "a.bvh", b, poses, 30)
    nomes, _, _, lidos = es.ler_bvh(tmp_path / "a.bvh")
    _, p = b.posar(poses[2])
    assert np.allclose(lidos[2], [es._C @ p[n] * es.METROS_POR_UNIDADE * 100 for n in nomes], atol=0.01)


def test_marcas_conta_acerto_troca_de_lado_e_aceita_qualquer_lado_quando_nao_se_sabe():
    import conferir_marcas as gb
    pontos = np.zeros((33, 2))
    pontos[11], pontos[12] = (100, 100), (200, 100)
    com_lado = gb.errar(pontos, {"11": (198, 100)}, ref=50, lados=True)
    sem_lado = gb.errar(pontos, {"11": (198, 100)}, ref=50, lados=False)
    assert com_lado[0][2:] == (False, True)          # errou, e porque o lado veio trocado
    assert sem_lado[0][2:] == (True, False) and sem_lado[0][1] == 2.0
    assert gb.resumir(com_lado + sem_lado) == {"marcas": 2, "acertos": 1, "erro_mediano_px": 50.0, "trocas_de_lado": 1}


def test_vista_declarada_por_trecho_dentro_de_uma_mesma_grade():
    import varios
    esp = {"tomadas": [{"de_s": 0.0, "ate_s": 10.0}], "vistas": [{"de_s": 5.0, "ate_s": 8.0, "vista": "costas"}]}
    assert varios.vista_de(esp, 0.0, 10.0, 60) == "costas"
    assert varios.vista_de(esp, 0.0, 10.0, 20) is None


def test_acordo_tela_3d_vale_de_frente_e_de_costas():
    """No 3D do modelo, z menor = mais perto da câmera, qualquer que seja o lado para onde a pessoa olha."""
    trilha = _pernas_andando()
    for k, r in trilha.items():
        fase = 2 * np.pi * k / 20 + np.pi / 2
        r["mundo"][27, 2], r["mundo"][28, 2] = -0.2 * np.sin(fase), 0.2 * np.sin(fase)   # pé mais baixo = mais perto
    for vista in ("costas", "frente"):
        assert coerencia.medir(trilha, {k: vista for k in trilha})["acordo_tela_3d"] > 0.9, vista


def test_pes_contra_a_grade_separa_profundidade_certa_de_invertida():
    class Piso:                                  # câmera de brinquedo: quanto mais baixo na tela, mais perto
        def distancia(self, ponto):
            return float(1000 / ponto[1])

    def trilha(sinal):
        saida = {}
        for k in range(20):
            p, m = np.zeros((33, 2)), np.zeros((33, 3))
            ye, yd = (400, 300) if k % 2 else (300, 400)
            p[[29, 31]], p[[30, 32]] = [100, ye], [140, yd]
            fundo = (1000 / ye - 1000 / yd) / 2
            m[[29, 31], 2], m[[30, 32], 2] = sinal * fundo, -sinal * fundo
            saida[k] = {"pontos": p, "mundo": m, "visivel": np.ones(33)}
        return saida

    grades = {k: (Piso(), np.eye(3)) for k in range(20)}
    certa = coerencia.contra_o_chao(trilha(1), range(20), grades)
    assert (certa["erro_mediano_m"], certa["um_pe_a_frente"], certa["lado_certo"]) == (0.0, 20, 20)
    assert coerencia.contra_o_chao(trilha(-1), range(20), grades)["lado_certo"] == 0
    assert coerencia.contra_o_chao(trilha(1), range(5), grades) is None


def test_pe_que_vai_para_tras_continua_no_piso():
    """Pessoa andando: cada pé à sua distância. Calcular tudo no plano do tronco fazia o de trás flutuar."""
    cam, (direita, frente, n) = _camera_sintetica()
    base = -cam.h * n + 3.0 * frente
    corpo = np.array([base + 0.9 * n - 0.1 * direita, base + 0.9 * n + 0.1 * direita,      # quadris
                      base + 0.4 * frente - 0.1 * direita, base - 0.4 * frente + 0.1 * direita])   # pés no piso
    tela = cam.projetar(corpo)
    quadril = corpo[:2].mean(0)
    pontos = np.column_stack((tela, (corpo[:, 2] / quadril[2] - 1) * cam.f))          # z em pixels, como no corpo
    centro = pontos[:2].mean(0)
    so_plano = chao.para_o_piso(cam, np.eye(3), 3.0, centro[:2])(pontos)
    assert -so_plano[2, 1] > 0.15 and -so_plano[3, 1] < -0.15      # o de trás flutua, o da frente afunda
    com_fundo = chao.para_o_piso(cam, np.eye(3), 3.0, centro)(pontos)
    assert np.abs(com_fundo[2:, 1]).max() < 0.03
    assert np.allclose(-com_fundo[:2, 1], 0.9, atol=0.03)
    for i in (2, 3):
        d = chao.distancia_do_ponto(cam, np.eye(3), 3.0, centro, pontos[i])
        assert abs(cam.altura(tela[i], d)) < 0.03


def test_palito_tem_pernas_e_pes_como_o_manequim():
    p = np.zeros((33, 3))
    p[[11, 12], :2], p[[23, 24], :2] = [[120, 100], [80, 100]], [[112, 200], [88, 200]]
    p[[0, 7, 8], :2] = [[100, 60], [115, 62], [85, 62]]
    p[0, 2] = -20
    for i in (13, 15, 17, 19, 14, 16, 18, 20, 25, 27, 29, 31, 26, 28, 30, 32):
        p[i] = (130 if i % 2 else 70, 140 + i * 6, i % 3)
    partes, (_, _, tronco) = volumes.palito(p, np.ones(33, bool))
    nomes = {n for n, *_ in partes}
    assert {"coxa_e", "canela_e", "pe_e", "coxa_d", "canela_d", "pe_d", "peito", "bacia", "cabeca"} <= nomes
    assert nomes <= set(volumes.PONTOS_DA_PARTE) and tronco == 100


def _andar_sintetico(semente=0, quadros=90, h=1.6, parado=0):
    """Pessoa vindo em direção à câmera, com resposta conhecida, e o que o rastreio entregaria dela: raios com
    ruído e profundidade errada, com o joelho jogado para trás e para a frente como o modelo faz."""
    import pos_processo as pp
    sorte = np.random.default_rng(semente)
    coxa, canela, passo, ciclo = 0.42, 0.41, 0.55, 32        # metros, metros, comprimento e quadros da passada
    V = np.zeros((quadros, pp.J, 3))
    apoio = np.zeros((quadros, 2), bool)
    for k in range(quadros):
        longe = 4.5 - passo * 2 / ciclo * k                   # o quadril vem a velocidade constante
        quadril_y = 0.90 + 0.015 * np.cos(4 * np.pi * k / ciclo)
        for coluna, (lado, x) in enumerate((("E", 0.1), ("D", -0.1))):
            fase = (k / ciclo + 0.5 * coluna) % 1.0
            if k >= quadros - parado:                         # no fim, parado em pé
                pe_y, apoio[k, coluna] = 0.07, True
                pe_z = longe = 4.5 - passo * 2 / ciclo * (quadros - parado)
                quadril_y = 0.07 + coxa + canela - 0.002
            elif fase < 0.55:                                   # apoio: o pé fica parado no piso
                inicio = k - fase * ciclo
                pe_z = 4.5 - passo * 2 / ciclo * inicio - 0.55 * passo
                pe_y, apoio[k, coluna] = 0.07, True
            else:                                             # balanço: vai do apoio anterior ao próximo
                s = (fase - 0.55) / 0.45
                inicio = k - fase * ciclo
                de = 4.5 - passo * 2 / ciclo * inicio - 0.55 * passo
                pe_z = de - 2 * passo * (1 - np.cos(np.pi * s)) / 2
                pe_y = 0.07 + 0.18 * np.sin(np.pi * s)
            i = pp.LADOS[lado]
            quadril, pe = np.array([x, quadril_y, longe]), np.array([x, pe_y, pe_z])
            d = min(np.linalg.norm(pe - quadril), coxa + canela - 1e-3)
            u = (pe - quadril) / np.linalg.norm(pe - quadril)
            pe = quadril + u * d
            a = (coxa ** 2 - canela ** 2 + d ** 2) / (2 * d)
            f = np.array([0.0, 0.0, -1.0])                    # de frente para a câmera
            f = f - u * (f @ u)
            V[k, i["quadril"]], V[k, i["tornozelo"]] = quadril, pe
            V[k, i["joelho"]] = quadril + u * a + f / np.linalg.norm(f) * np.sqrt(max(coxa ** 2 - a * a, 0))
            V[k, i["calcanhar"]] = pe + (0.0, -0.05, 0.05)
            V[k, i["ponta"]] = pe + (0.0, -0.05, -0.14)
        for j, x, y in ((0, 0.18, 1.42), (1, -0.18, 1.42), (2, 0.24, 1.14), (3, -0.24, 1.14),
                        (4, 0.25, 0.9), (5, -0.25, 0.9), (pp.CABECA, 0.0, 1.62)):
            V[k, j] = (x, y + quadril_y - 0.90, longe)
    raios = np.stack((V[..., 0] / V[..., 2], h + (V[..., 1] - h) / V[..., 2]), -1)
    raios += sorte.normal(0, 0.002, raios.shape)
    quadril_z = V[:, [pp.QUADRIL_E, pp.QUADRIL_D], 2].mean(1)
    fundo = V[..., 2] - quadril_z[:, None] + sorte.normal(0, 0.05, V.shape[:2])
    onda = np.sin(2 * np.pi * np.arange(quadros) / 45)[:, None]
    for lado, sinal in (("E", 1.0), ("D", -0.4)):                   # o defeito: joelho fora do lugar no fundo
        fundo[:, pp.LADOS[lado]["joelho"]] += sinal * (0.14 + 0.04 * onda[:, 0])
    z = quadril_z + sorte.normal(0, 0.04, quadros)
    e = dict(raios=raios, vistos=np.ones((quadros, pp.J)), h=h, fundo_rel=fundo, z=z, apoio=apoio)
    return e, V


def test_pos_processo_recupera_o_joelho_sem_esticar_a_perna_que_dobra():
    import pos_processo as pp
    e, V = _andar_sintetico(quadros=130, parado=40)
    antes = pp.inicial(e["raios"], e["fundo_rel"], e["z"], e["h"])
    depois, ossos, calibrados = pp.resolver(e["raios"], e["vistos"], e["h"], e["fundo_rel"], e["z"], e["apoio"])

    def dobra(P):
        return np.concatenate([180 - pp._angulo(P[:, l["quadril"]], P[:, l["joelho"]], P[:, l["tornozelo"]])
                               for l in pp.LADOS.values()])
    assert calibrados >= 15
    real = dobra(V)
    assert np.median(np.abs(dobra(depois) - real)) < 0.6 * np.median(np.abs(dobra(antes) - real))
    assert np.linalg.norm(depois - V, axis=2).mean() < np.linalg.norm(antes - V, axis=2).mean()
    assert np.percentile(dobra(depois), 98) > 0.6 * np.percentile(real, 98)   # a passada continua dobrando
    assert abs(ossos["coxa"] - 0.42) < 0.05 and abs(ossos["canela"] - 0.41) < 0.05


def test_pos_processo_resolve_o_sistema_em_banda():
    import pos_processo as pp
    sorte = np.random.default_rng(1)
    F, n = 6, pp.J * 3
    A = np.zeros((F * n, F * n))
    for k in range(F - 2):
        J_ = sorte.normal(size=(2 * n, 3 * n))
        A[k * n:(k + 3) * n, k * n:(k + 3) * n] += J_.T @ J_
    H = np.zeros((F, 3, n, n))
    for k in range(F):
        for o in range(3):
            if k + o < F:
                H[k, o] = A[(k + o) * n:(k + o + 1) * n, k * n:(k + 1) * n]
    g = sorte.normal(size=(F, n))
    x = pp._resolver_banda(H, g, 0.5)
    assert np.allclose((A + 0.5 * np.eye(F * n)) @ x.reshape(-1), g.reshape(-1), atol=1e-6)


def test_fundo_no_piso_deixa_em_pe_quem_esta_em_pe_sob_camera_inclinada():
    import pos_processo as pp
    cam, (direita, frente, n) = _camera_sintetica()
    base = -cam.h * n + 3.0 * frente
    corpo = np.array([base + a * n + x * direita for a, x in
                      ((0.9, -0.1), (0.9, 0.1), (1.5, 0.0), (0.0, 0.0))])          # quadris, cabeça, pé
    tela = cam.projetar(corpo)
    eixo = corpo[:, 2]
    fator = np.array([cam.raio(p) @ cam.g for p in tela])
    fundo_px = (eixo / eixo[:2].mean() - 1) * cam.f
    quatro = lambda v: np.concatenate((v[:2], v[2:]))[None]
    colunas = [pp.QUADRIL_E, pp.QUADRIL_D, 2, 3]
    F, G = np.zeros((1, pp.J)), np.ones((1, pp.J))
    F[0, colunas], G[0, colunas] = quatro(fundo_px), quatro(fator)
    saida = pp.fundo_no_piso(F, G, np.array([3.0]), cam.f)[0, colunas]
    assert np.abs(fundo_px[2]) > 20                          # no eixo da câmera a cabeça não está à mesma distância
    assert np.abs(saida).max() < 0.02                        # no piso, está


def test_nivelar_modelo_mantem_horizontal_o_olhar_de_quem_encara_a_camera():
    import pos_processo as pp
    import varios
    cam, (direita, frente, n) = _camera_sintetica()
    olhar = np.array([[[0.0, 0.0, 0.0], -frente]])           # horizontal, virado para a câmera, em eixos da câmera
    assert olhar[0, 1, 1] > 0.3                              # na câmera inclinada ele parece ter um componente vertical
    saida = pp.nivelar_modelo(olhar, varios.base_do_piso(cam))[0, 1]
    assert abs(saida[1]) < 1e-9 and saida[2] < -0.9          # no piso é horizontal e aponta para perto


# --- estabilidade temporal ---------------------------------------------------------------------------------

def test_pesos_estaveis_nao_piscam_com_a_confianca_oscilando():
    import estabilidade as st
    F = 40
    conf = np.full((F, 33), 0.9)
    conf[10:30, 15] = 0.5 + 0.04 * np.sin(np.arange(20) * 2.1)       # oscila em volta do corte antigo
    dentro = np.ones((F, 33), bool)
    velho = np.where((conf >= 0.5) & dentro, conf, 0.0)
    novo = st.pesos_estaveis(conf, dentro)
    piscadas = lambda w: int((np.abs(np.diff(w[:, 15] > 0.5, axis=0)) > 0).sum())
    assert piscadas(velho) >= 6                      # o corte duro entrava e saía
    assert piscadas(novo) == 0                                    # não entra nem sai; nas bordas a mediana
    interior = novo[12:28, 15]                                     # escolhe a maioria, então só o meio conta
    assert np.all((interior > 0.3) & (interior < 0.9))


def test_peso_zero_quando_o_modelo_nao_ve_e_fora_do_quadro():
    import estabilidade as st
    conf = np.full((9, 33), 0.9)
    conf[:, 16] = 0.1                                  # encoberto
    dentro = np.ones((9, 33), bool)
    dentro[3:6, 27] = False                            # pé saiu do quadro por 3 quadros
    novo = st.pesos_estaveis(conf, dentro)
    assert np.all(novo[:, 16] == 0.0)
    assert np.all(novo[3:6, 27] == 0.0) and np.all(novo[:3, 27] > 0.5)


def test_suavizar_serie_nao_atrasa_a_linha_e_deixa_o_salto_pela_metade():
    import estabilidade as st
    F = 60
    x = np.zeros((F, 1, 2))
    reta = 0.5 + 0.01 * np.arange(F)
    x[:, 0, 0] = reta
    x[30, 0, 0] += 0.08                                # um salto de um quadro (o "pico" do modelo)
    saida = st.suavizar_serie(x, np.ones((F, 1)))
    assert abs(saida[30, 0, 0] - reta[30]) < 0.04        # pela metade (17/35); o resto é com o resolvedor
    assert abs(saida[30, 0, 0] - reta[30]) > 0.02        # e não some: não é para apagar movimento
    assert np.abs(np.delete(saida[:, 0, 0] - reta, slice(28, 33))).max() < 0.004   # longe do salto, a reta inteira


def test_suavizar_serie_preserva_a_passada_e_aproxima_da_verdade():
    import estabilidade as st
    import pos_processo as pp
    e, V = _andar_sintetico(semente=3, quadros=90)
    verdade = np.stack((V[..., 0] / V[..., 2], e["h"] + (V[..., 1] - e["h"]) / V[..., 2]), -1)
    limpo = st.suavizar_serie(e["raios"], e["vistos"])
    erro = lambda r: np.linalg.norm((r - verdade) * 4.0, axis=2).mean()     # ~cm no plano da câmera
    assert erro(limpo) < erro(e["raios"]) * 0.8
    # a amplitude do balanço do pé (sobe e desce na passada) não pode encolher
    i = pp.LADOS["E"]["tornozelo"]
    sobe = lambda r: np.ptp(r[10:50, i, 1])
    assert abs(sobe(limpo) / sobe(verdade) - 1) < 0.04


def test_suavizar_serie_preenche_buraco_em_linha_reta_e_o_peso_continua_zero():
    import estabilidade as st
    F = 40
    x = np.zeros((F, 2, 1))
    x[:, 0, 0] = 0.3 + 0.004 * np.arange(F)
    pesos = np.ones((F, 2))
    pesos[15:25, 0] = 0.0                               # 10 quadros sem ver a junta 0
    saida = st.suavizar_serie(x, pesos)
    assert np.allclose(saida[:, 0, 0], 0.3 + 0.004 * np.arange(F), atol=0.004)
    assert np.all(saida[:, 1, 0] == 0.0) and np.all(pesos[15:25, 0] == 0.0)   # não mexeu nos pesos


def test_inventado_marca_so_o_que_ficou_sem_ver_por_mais_de_tres_quadros():
    import estabilidade as st
    pesos = np.ones((20, 2))
    pesos[5:8, 0] = 0.0                                  # 3 quadros: conta
    pesos[12, 1] = 0.0                                   # 1 quadro: não conta
    assert st.inventado(pesos)[5:8, 0].all() and not st.inventado(pesos)[:5, 0].any()
    assert not st.inventado(pesos)[:, 1].any()


# --- dedos e continuidade das rotações ---------------------------------------------------------------------

def test_dedos_regiao_centrada_na_palma_e_angulos_de_uma_mao_fechada():
    import dedos
    p = np.zeros((33, 2))
    p[15], p[19], p[17] = (100.0, 100.0), (100.0, 130.0), (120.0, 130.0)   # punho, indicador, mindinho (mão para baixo)
    centro, lado, angulo = dedos.regiao(p, 0)
    assert np.allclose(centro, [111.5, 134.5]) and lado > 60
    assert abs(abs(angulo) - 180) < 45                           # mão para baixo: 180°, como em rastreio.proxima_regiao
    # mão fechada: cada falange dobrada 90° em relação à de trás, no plano x–y
    rel = np.zeros((1, 2, 21, 3))
    for base, a, b, ponta in dedos.DEDOS.values():
        rel[0, 0, base] = (0.0, 1.0, 0.0)
        rel[0, 0, a] = (0.0, 2.0, 0.0)
        rel[0, 0, b] = (1.0, 2.0, 0.0)                     # vira 90° para +x
        rel[0, 0, ponta] = (1.0, 1.0, 0.0)                 # vira 90° de novo
    ang = dedos.angulos(rel, suavize=0)
    assert np.allclose(ang[0, 0, :, 1:], 90.0, atol=1.0)     # 1ª e 2ª dobra de cada dedo
    assert np.all(ang >= 0)                                  # dedo não dobra para trás


def test_dedos_relativos_sao_independentes_do_tamanho_e_do_lugar_da_mao():
    import dedos
    rng = np.random.default_rng(0)
    px = rng.normal(0, 1, (21, 2))
    px = px - px[0]                                           # punho na origem
    px[9] = (0.0, 40.0)                                       # palma de 40 px
    mundo = np.c_[px / 40.0, rng.normal(0, 0.1, 21)]
    maos = dict(px=np.array([[px, px]]), presenca=np.ones((1, 2)), mundo=np.array([[mundo, mundo]]))
    rel = dedos.relativos(maos)
    assert np.allclose(rel[0, 0, 9, :2], (0.0, 1.0)) and np.allclose(rel[0, 0, 0], 0.0)
    # mão duas vezes maior, 100 px mais à direita: igual
    px2 = px * 2 + np.array([100.0, 0.0])
    maos2 = dict(px=np.array([[px2, px2]]), presenca=np.ones((1, 2)), mundo=np.array([[mundo * 2, mundo * 2]]))
    assert np.allclose(dedos.relativos(maos2)[0, 0, :, :2], rel[0, 0, :, :2])


def test_euler_continuo_nao_salta_180_e_representa_a_mesma_rotacao(molde):
    import esqueleto as es
    r = np.random.default_rng(11)
    anterior = None
    for _ in range(300):
        m = es.matriz(r.normal(size=4))
        e = es.euler_zxy_continuo(m, anterior)
        assert np.allclose(es._matriz_zxy(*e), m, atol=1e-6)        # mesma rotação
        if anterior is not None:
            assert np.abs(e - anterior).max() < 180.0 + 1e-6        # nunca o caminho longo
        anterior = e
    # yaw cruzando 180°: contínuo
    seq, anterior = [], None
    for a in range(170, 190):
        anterior = es.euler_zxy_continuo(es.matriz([np.cos(np.radians(a) / 2), 0, 0, np.sin(np.radians(a) / 2)]), anterior)
        seq.append(anterior.copy())
    assert np.all(np.abs(np.diff(np.array(seq)[:, 0])) < 2.0) and seq[-1][0] > 180


def test_suavizar_rotacoes_tira_o_pico_isolado_e_mantem_o_giro_de_verdade(molde):
    import esqueleto as es
    b = es.Boneco(molde, "realista")
    def pose(yaw):
        return {n: (es.matriz([np.cos(np.radians(yaw) / 2), 0, 0, np.sin(np.radians(yaw) / 2)]) if n == "hand_l" else np.eye(3))
                for n in b.ossos}
    giro = [pose(10 * k) for k in range(10)]                      # 10° por quadro: giro de verdade
    pico = [dict(q) for q in giro]
    pico[4]["hand_l"] = pose(150)["hand_l"]                       # um quadro fora do lugar
    limpo = es.suavizar_rotacoes(pico)
    ang = lambda a, c: np.degrees(np.arccos(np.clip((np.trace(a.T @ c) - 1) / 2, -1, 1)))
    assert ang(limpo[4]["hand_l"], limpo[3]["hand_l"]) < 25 < ang(pico[4]["hand_l"], pico[3]["hand_l"])
    assert np.all([ang(limpo[k]["hand_l"], limpo[k - 1]["hand_l"]) < 15 for k in range(1, 9)])   # nenhum salto


def test_osso_de_dedo_dobra_para_a_palma_e_o_bvh_os_carrega(molde, tmp_path):
    import esqueleto as es
    b = es.Boneco(molde, "realista")
    ang = np.zeros((2, 5, 3))
    ang[:, 1] = (40.0, 60.0, 30.0)                                 # indicador dobrado nas duas mãos
    rot = es.rotacoes_dos_dedos(molde, ang)
    assert len(rot) == 30 and all(np.allclose(m @ m.T, np.eye(3), atol=1e-9) for m in rot.values())
    for lado in "lr":
        palma = es.lado_da_palma(molde, lado)
        j, t = molde.junta, molde.ponta
        p0, p1, p2, p3 = j[f"index_01_{lado}"], j[f"index_02_{lado}"], j[f"index_03_{lado}"], t[f"index_03_{lado}"]
        R1, R2, R3 = rot[f"index_01_{lado}"], rot[f"index_02_{lado}"], rot[f"index_03_{lado}"]
        q3 = p0 + R1 @ (p1 - p0) + R1 @ R2 @ (p2 - p1) + R1 @ R2 @ R3 @ (p3 - p2)
        assert (q3 - p3) @ palma > 0.2                             # a ponta foi para o lado da palma
    repouso = [{n: np.eye(3) for n in b.ossos} for _ in range(2)]
    es.gravar_bvh(tmp_path / "d.bvh", b, repouso, 30, dedos=[ang, None])
    nomes, e = es._rotacoes_do_bvh(tmp_path / "d.bvh")
    assert len(nomes) == 50 and "index_01_l" in nomes and "pinky_03_r" in nomes
    assert np.abs(e[0, nomes.index("index_01_l")]).sum() > 1 and np.abs(e[1, nomes.index("index_01_l")]).sum() < 1e-6


def test_giro_do_braco_esticado_nao_pula_quando_a_dobra_do_cotovelo_e_ruido(molde):
    import esqueleto as es
    b = es.Boneco(molde, "realista")
    r = np.random.default_rng(3)
    def corpo(ruido):
        p = _pose_em_pe()
        p[15] = p[13] + (8.0, 60.0, 0.0)                           # braço quase esticado
        p[15] = p[15] + ruido                                      # e o ruído da dobra
        return p
    anterior, giros = None, []
    for k in range(8):
        novo = b.rotacoes(corpo(r.normal(0, 4.0, 3)), None, anterior, 0.0)
        if anterior is not None:
            a = np.degrees(np.arccos(np.clip((np.trace(anterior["upperarm_l"].T @ novo["upperarm_l"]) - 1) / 2, -1, 1)))
            giros.append(a)
        anterior = novo
    assert max(giros) < 30                                          # antes: a direção da dobra (ruído) mandava no giro


def test_perna_nao_vista_nao_dobra_mais_que_a_vista():
    import pos_processo as pp
    e, V = _andar_sintetico(semente=0, quadros=130, parado=40)
    vistos = e["vistos"].copy()
    vistos[40:90, [pp.LADOS["E"]["joelho"], pp.LADOS["E"]["tornozelo"], pp.LADOS["E"]["calcanhar"], pp.LADOS["E"]["ponta"]]] = 0
    # e um fundo absurdamente dobrado nesses quadros, como o modelo inventa
    fundo = e["fundo_rel"].copy()
    fundo[40:90, pp.LADOS["E"]["joelho"]] = -0.35
    P, _, _ = pp.resolver(e["raios"], vistos, e["h"], fundo, e["z"], e["apoio"])
    dE = 180 - pp._angulo(P[:, pp.LADOS["E"]["quadril"]], P[:, pp.LADOS["E"]["joelho"]], P[:, pp.LADOS["E"]["tornozelo"]])
    visto = np.percentile(dE[np.r_[0:40, 90:130]], 98)
    assert np.percentile(dE[40:90], 95) <= visto + 15


def test_boneco_acompanha_virada_brusca_e_perna_fora_do_quadro(molde):
    import esqueleto
    boneco = esqueleto.Boneco(molde)
    dif = lambda a, b: np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))
    a = np.radians(150)
    vira = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    pose = _pose_em_pe()
    antes = boneco.rotacoes(pose)
    virado = pose @ vira.T
    for _ in range(8):
        antes = boneco.rotacoes(virado, np.ones(33), antes)
    livre = boneco.rotacoes(virado)
    assert dif(antes["pelvis"], livre["pelvis"]) < 1 and dif(antes["spine_03"], livre["spine_03"]) < 1

    # perna sem peso, mas já posta pelo pos_processo: o osso aponta para onde os pontos dizem
    visto = np.ones(33)
    visto[25:] = 0
    dobrado = pose.copy()
    dobrado[[27, 29, 31]] += (0, -40, 90)
    r = boneco.rotacoes(dobrado, visto, boneco.rotacoes(pose), resolvido=True)
    quer = dobrado[27] - dobrado[25]
    eixo = r["calf_l"] @ boneco.eixo["calf_l"]
    assert eixo @ quer / np.linalg.norm(quer) > 0.999


def test_minecraft_rotacoes_seguem_os_pontos_e_os_sinais_do_bedrock():
    import minecraft as mc
    p = _pose_em_pe() / 100.0
    parado = mc.rotacoes(p[None])[0]
    frente = p.copy()
    frente[13], frente[15] = p[11] + (0, 0, -0.9), p[11] + (0, 0, -1.8)            # braço esquerdo para a câmera
    r = mc.rotacoes(frente[None])[0]
    assert np.allclose(r["braco_e"] @ (0, -1, 0), (0, 0, -1), atol=1e-6)            # o boneco olha para -z
    anim = mc.animacao([r] * 3, np.zeros((3, 3)), 30)
    assert abs(anim["bones"]["braco_e"]["rotation"]["0.0000"][0] + 90) < 12          # no jogo, braço à frente é x = -90
    lido = mc.ler_animacao(anim)[0][0]
    for n in mc.OSSOS:
        assert np.allclose(lido[n], r[n], atol=2e-3), n
    assert parado["braco_d"][0, 1] < 0 < parado["braco_e"][0, 1]                     # cada braço abre para o seu lado


def test_minecraft_ciclo_fecha_e_pe_fica_no_chao():
    import minecraft as mc
    rot = [mc.rotacoes((_pose_em_pe() / 100.0 + np.sin(k / 7) * 0.05 * np.eye(33)[:, [13, 25, 15]])[None])[0]
           for k in range(60)]
    desl, _ = mc.deslocamentos(rot, np.stack((np.zeros(60), 5 - np.arange(60) * 0.01), 1), 0.83)
    assert all(abs(min(mc.cantos(mc.montar(r, d), n)[:, 1].min() for n in ("canela_d", "canela_e"))) < 1e-9
               for r, d in zip(rot, desl))
    novo, _ = mc.fechar(rot, desl, 12)
    dif = lambda a, b: max(np.degrees(np.arccos(np.clip((np.trace(a[n].T @ b[n]) - 1) / 2, -1, 1))) for n in a)
    assert dif(novo[-1], novo[0]) < 3


def test_minecraft_pacotes_completos(tmp_path):
    import json
    import zipfile
    import minecraft as mc
    rot = mc.rotacoes(np.repeat((_pose_em_pe() / 100.0)[None], 4, 0))
    anim = mc.animacao(rot, np.zeros((4, 3)), 30)
    pac = mc.arquivos({"zumbi_palco": anim, "zumbi_vivo": anim}, 0.1, "T", "t")
    mc.empacotar(pac, tmp_path, "t", "T", "leia")
    with zipfile.ZipFile(tmp_path / "t.mcaddon") as z:
        ler = lambda c: json.loads(z.read(c))
        nomes = z.namelist()
        animacoes = ler("t_recursos/animations/via_zumbi.animation.json")["animations"]
        ossos = {b["name"] for b in ler("t_recursos/models/entity/via_zumbi.geo.json")["minecraft:geometry"][0]["bones"]}
        for n in ("zumbi_palco", "zumbi_vivo"):
            d = ler(f"t_recursos/entity/{n}.entity.json")["minecraft:client_entity"]["description"]
            assert d["identifier"] == ler(f"t_comportamento/entities/{n}.json")["minecraft:entity"]["description"]["identifier"]
            assert set(animacoes[d["animations"]["atuacao"]]["bones"]) <= ossos
        assert ler("t_comportamento/manifest.json")["dependencies"][0]["uuid"] == ler("t_recursos/manifest.json")["header"]["uuid"]
    assert [n for n in nomes if n.endswith(".png")] == ["t_recursos/textures/entity/via_rosto.png"]  # só a paleta nossa, nada da Mojang
    with zipfile.ZipFile(tmp_path / "t.icmod") as z:
        conf = json.loads(z.read("t/build.config"))["defaultConfig"]
        assert any(n.startswith("t/" + conf["resourcePacksDir"]) for n in z.namelist())
        assert any(n.startswith("t/" + conf["behaviorPacksDir"]) for n in z.namelist())


def test_quadros_novos_em_video_escuro_com_pessoa_pequena_e_em_repetido_de_verdade():
    import varios
    rng = np.random.default_rng(0)
    fundo = rng.integers(10, 30, (240, 320, 3)).astype(np.uint8)

    def cena(x):
        q = fundo.copy()
        q[100:180, x:x + 24] = 45
        return q
    escuro = [cena(40 + 2 * k) for k in range(40)]
    assert np.abs(escuro[1].astype(int) - escuro[0]).mean() < 0.5      # a média da tela acharia que nada mudou
    assert len(varios.quadros_novos(escuro)) >= 38
    dobrado = [q for q in escuro for _ in (0, 1)]                      # 60 quadros feitos de 30: metade repete
    assert varios.quadros_novos(dobrado) <= set(range(0, 80, 2))
    assert varios.quadros_novos([fundo] * 20) == {0}


def test_igualar_joelhos_tira_o_desvio_de_um_lado_e_nao_mexe_em_quem_esta_certo():
    import pos_processo as pp
    e, V = _andar_sintetico(quadros=100)
    onde = lambda r: pp.igualar_joelhos(r, e["vistos"], e["h"], e["z"], e["apoio"])
    _, certo = onde(e["raios"])
    assert abs(certo) < 0.012                                          # pernas iguais: quase nada a tirar
    torto = e["raios"].copy()
    torto[:, pp.LADOS["E"]["joelho"], 1] -= 0.03 / V[:, 0, 2]          # joelho esquerdo marcado 3 cm baixo
    novo, achado = onde(torto)
    assert abs(achado - certo - 0.03) < 0.01
    assert abs(onde(novo)[1]) < 1e-3
    mancando = e["raios"].copy()
    mancando[:, pp.LADOS["E"]["joelho"], 1] -= 0.10 / V[:, 0, 2]
    assert onde(mancando)[1] is None                                   # diferença grande não é tratada como erro


def test_perna_medida_pelo_pe_plantado_nao_passa_pelo_joelho():
    import pos_processo as pp
    e, _ = _andar_sintetico(quadros=100)
    d = pp.pernas_plantadas(e["raios"], e["vistos"], e["h"], e["z"], e["apoio"])
    assert abs(np.nanpercentile(d, 75) - 0.83) < 0.03
    assert np.isnan(d[~e["apoio"]]).all()


def test_contato_pelos_pixels_acha_o_passo_lento_em_piso_liso():
    import contato
    rng = np.random.default_rng(1)
    sapato = rng.integers(60, 200, (14, 22)).astype(np.uint8)
    quadros, trilha, grades = [], {}, {}
    for k in range(60):
        anda = 0.5 * np.clip(k - 20, 0, 20)                            # parado, 20 quadros de passo lento, parado
        q = np.full((240, 320), 50.0)
        for x in (100.0, 180.0 + anda):                                # E parado; D anda
            x0, f = int(x), x - int(x)
            q[150:164, x0:x0 + 22] = sapato * (1 - f) + 50 * f
            q[150:164, x0 + 1:x0 + 23] = q[150:164, x0 + 1:x0 + 23] + (sapato - 50.0) * f
        quadros.append(np.repeat(np.clip(q, 0, 255).astype(np.uint8)[..., None], 3, 2))
        p = np.zeros((33, 3))
        p[[11, 12]], p[[23, 24]] = (150, 60, 0), (150, 105, 0)
        p[29, :2], p[31, :2] = (106, 157), (116, 157)
        p[30, :2], p[32, :2] = (186 + anda, 157), (196 + anda, 157)
        p[:, :2] += rng.normal(0, 0.7, (33, 2))                        # o modelo treme mais do que o passo anda
        trilha[k], grades[k] = {"pontos": p}, (None, np.eye(3))
    r = contato.passos_por_pixels(quadros, trilha, grades)
    assert len(r["pé E"][0]) > 50
    assert set(range(3, 18)) <= r["pé D"][0] and set(range(43, 57)) <= r["pé D"][0]
    assert not r["pé D"][0] & set(range(24, 37))


def test_conferencia_que_nao_mediu_nada_e_avisada(capsys):
    import varios
    linha = lambda e: {"contatos": {"pé E": {"estado": e}, "pé D": {"estado": e}}}
    ruim = {"id": 1, "calibragem_via": None, "coerencia": None, "quadros": [linha("nao_sei")] * 10}
    bom = {"id": 2, "calibragem_via": {"cobertura": 0.9}, "coerencia": {"x": 1}, "quadros": [linha("apoiado")] * 10}
    ruim["nao_medido"], bom["nao_medido"] = varios.o_que_nao_mediu(ruim), varios.o_que_nao_mediu(bom)
    assert len(ruim["nao_medido"]) == 3 and bom["nao_medido"] == []
    varios.avisar_nao_medido([ruim, bom])
    assert "ATENÇÃO" in capsys.readouterr().out


def test_minecraft_ponta_da_mao_e_sola_usam_a_tampa_certa_da_textura():
    import minecraft as mc
    for n in ("antebraco_d", "antebraco_e", "canela_d", "canela_e"):
        u = mc.OSSOS[n][3][0]
        f = mc.faces(n)["down"]
        assert min(f["uv"][0], f["uv"][0] + f["uv_size"][0]) == u + 8 and f["uv"][1] == 16      # base do membro inteiro
        assert mc.faces(n)["north"]["uv"][1] == 26                                               # metade de baixo


# ---------------------------------------------------------------- rosto, modo livre e mod com rosto

def _rosto_sintetico(virar=0.0, erguer=0.0, tombar=0.0):
    """Só os pontos que dão a rotação da cabeça, girados de ângulos conhecidos (eixos da imagem)."""
    p = np.zeros((468, 3))
    p[454], p[234], p[152], p[10] = (80, 0, 0), (-80, 0, 0), (0, 100, 0), (0, -100, 0)
    a, b, c = np.radians((erguer, virar, tombar))
    rx = np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, -np.sin(b)], [0, 1, 0], [np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return p @ (rz @ ry @ rx).T


def test_rosto_angulos_da_cabeca_tem_os_sinais_certos():
    import rosto
    le = lambda **k: rosto.angulos_da_cabeca(rosto.rotacao_da_cabeca(_rosto_sintetico(**k)))
    assert np.allclose(le(), 0, atol=1e-6)
    assert abs(le(virar=20)[0] - 20) < 0.5                       # para a esquerda dele = direita da imagem
    assert abs(le(erguer=15)[1] - 15) < 0.5                      # queixo para cima
    assert abs(le(tombar=10)[2] - 10) < 0.5


def test_pupila_segue_a_mancha_escura():
    import rosto
    p = np.zeros((468, 3))
    p[33], p[133] = (100, 100, 0), (160, 100, 0)
    for i in (159, 158, 160):
        p[i] = (130, 88, 0)
    for i in (145, 153, 144):
        p[i] = (130, 112, 0)
    y, x = np.mgrid[:200, :260]
    olho = lambda cx: np.where((x - cx) ** 2 + (y - 100) ** 2 < 81, 20.0, 220.0)
    lados = [rosto.pupila(olho(cx), p, "d") for cx in (118, 130, 142)]
    assert lados[0][0] < -0.5 < abs(lados[1][0]) + 0.4 and abs(lados[1][0]) < 0.1 and lados[2][0] > 0.5
    assert rosto.pupila(np.full((200, 260), 120.0), p, "d") is None      # sem contraste não inventa


def test_rosto_virado_nao_vira_boca_fechada():
    import rosto
    q = np.full((400, 400, 3), 120, np.uint8)
    m = rosto.medir(q, _rosto_sintetico(virar=28, erguer=28) + (200, 200, 0))
    assert m["perfil"] and np.isnan(m["boca_aberta"]) and np.isnan(m["olhar_x"])


def test_vicio_do_joelho_sai_e_a_dobra_grande_fica():
    import capturar
    p = np.repeat(_pose_em_pe()[None] / 100.0, 2, 0)
    dobra = lambda p, k: 180 - np.degrees(np.arccos(np.clip(
        (lambda u, v: u @ v / np.linalg.norm(u) / np.linalg.norm(v))(p[k, 23] - p[k, 25], p[k, 27] - p[k, 25]), -1, 1)))
    p[1, 27] = p[1, 25] + (0, 0.5, 1.0)
    antes = [dobra(p, k) for k in (0, 1)]
    novo = capturar.endireitar_joelhos(p)
    assert abs(antes[0] - dobra(novo, 0) - min(antes[0], 20)) < 0.1 and abs(antes[1] - dobra(novo, 1) - 20) < 0.1
    assert np.allclose(np.linalg.norm(novo[:, 27] - novo[:, 25], axis=1), np.linalg.norm(p[:, 27] - p[:, 25], axis=1))


def test_mod_com_boca_olhos_e_troca_de_estado(tmp_path):
    import json
    import zipfile
    import minecraft as mc
    import mod
    import previa_mod
    pasta = tmp_path / "c"
    pasta.mkdir()
    pontos = np.repeat(_pose_em_pe()[None] / 100.0, 24, 0)
    pontos[:, 15, 1] -= np.linspace(0, 0.3, 24)
    curva = np.linspace(0, 1, 24)
    np.savez(pasta / "captura.npz", pontos33=pontos, pesos=np.ones((24, 33)), fps=30.0, rosto_boca=curva,
             rosto_palpebra_e=np.zeros(24), rosto_palpebra_d=np.zeros(24))
    m = {"corpo": str(pasta)}
    mod.montar({"nome": "t", "titulo": "T", "entidades": {"a_palco": {**m, "vaivem": True},
                "b_vivo": {"parado": {**m, "vaivem": True}, "anda": {**m, "ciclo": True}, "ataque": m}}}, tmp_path)
    with zipfile.ZipFile(tmp_path / "t.mcaddon") as z:
        ler = lambda fim: json.loads(z.read(next(n for n in z.namelist() if n.endswith(fim))))
        animacoes = ler("via_zumbi.animation.json")["animations"]
        ossos = {b["name"] for g in ("zumbi", "rosto") for b in ler(f"via_{g}.geo.json")["minecraft:geometry"][0]["bones"]}
        estados = ler("animation_controllers.json")["animation_controllers"]["controller.animation.via.b_vivo"]["states"]
        cliente = ler("b_vivo.entity.json")["minecraft:client_entity"]["description"]
    for a in animacoes.values():
        assert set(a["bones"]) <= ossos
    assert all(cliente["animations"][p] in animacoes for p in ("parado", "anda", "ataque", "olhar"))
    assert all(set(t) <= set(estados) for e in estados.values() for t in e["transitions"])
    ataque = animacoes["animation.via.b_vivo.ataque"]
    assert ataque["loop"] is False and ataque["bones"]["mandibula"]["rotation"]
    poses = mc.ler_animacao(ataque)
    queixo = lambda r: (r["cabeca"].T @ r["mandibula"] @ (0, 0, -1.0))[1]
    assert abs(queixo(poses[0][0])) < 0.01 and queixo(poses[-1][0]) < -0.5             # a boca abre para baixo
    assert len(previa_mod.ler(tmp_path / "t.mcaddon")) == 4


def test_cabeca_vem_do_rosto_com_os_lados_certos():
    import minecraft as mc
    frente = lambda *a: mc.cabeca_do_rosto(*a) @ (0, 0, -1.0)
    assert np.allclose(mc.cabeca_do_rosto(0, 0, 0), np.eye(3))
    assert frente(30, 0, 0)[0] < -0.4                       # virar para a esquerda dele: -x no mundo
    assert frente(0, 30, 0)[1] > 0.4                        # queixo para cima
    rot = mc.rotacoes(np.repeat(_pose_em_pe()[None] / 100.0, 20, 0))
    c = np.full((20, 3), np.nan)
    c[:10] = (0, 0, 0)
    novo = mc.por_rosto(rot, np.zeros(20), c)
    assert np.allclose(novo[0]["cabeca"], np.eye(3), atol=1e-6) and np.allclose(novo[-1]["cabeca"], rot[-1]["cabeca"])


def test_imagem_manda_no_plano_e_o_modelo_na_profundidade():
    import capturar
    certo = _pose_em_pe() / 100.0
    a = np.radians(12)
    torto = certo.copy()
    torto[:11, 0] += -torto[:11, 1] * np.sin(a) * 0.3        # o 3D do modelo põe a cabeça de lado
    m = capturar.pela_imagem(np.repeat(torto[None], 6, 0), np.repeat((certo[:, :2] * 250 + 300)[None], 6, 0), np.ones((6, 33)))
    desvio = lambda p: p[[7, 8], 0].mean() - p[[11, 12], 0].mean()
    assert abs(desvio(m[0])) < 0.02 < abs(desvio(torto))
    assert np.allclose(m[0, :, 2], torto[:, 2])


# ---------------------------------------------------------------- clipe, limpeza, árvore e banco

import arvore  # noqa: E402
import clipe as cl  # noqa: E402
import via_normal
import via_mov  # noqa: E402

BANCO = via_mov.abrir_banco([])


def _angulos(**k):
    v = np.zeros(len(cl.CURVAS))
    for j, a in k.items():
        for n, x in a.items():
            v[cl.COLUNA[j, n]] = x
    return v


def test_clipe_angulos_tem_o_sentido_que_o_guia_diz():
    aponta = lambda v, osso: cl.para_rotacoes(v)[0][osso] @ (0, -1.0, 0)          # mundo: -z é a frente, +x a direita dele
    for l, s in (("d", 1), ("e", -1)):
        assert aponta(_angulos(**{f"braco_{l}": {"frente": 90}}), f"braco_{l}")[2] < -0.99
        assert aponta(_angulos(**{f"braco_{l}": {"abre": 90}}), f"braco_{l}")[0] * s > 0.99
        assert aponta(_angulos(**{f"cotovelo_{l}": {"dobra": 90}}), f"antebraco_{l}")[2] < -0.99      # mão para a frente
        assert aponta(_angulos(**{f"joelho_{l}": {"dobra": 90}}), f"canela_{l}")[2] > 0.99            # pé para trás
    topo = lambda **k: cl.para_rotacoes(_angulos(coluna=k))[0]["corpo"] @ (0, 1.0, 0)
    assert topo(inclina=30)[2] < -0.4 and topo(tomba=30)[0] < -0.4                                 # frente; esquerda dele
    assert (cl.para_rotacoes(_angulos(cabeca={"gira": 40}))[0]["cabeca"] @ (0, 0, -1.0))[0] < -0.5


def test_clipe_vai_e_volta_das_rotacoes():
    v = np.array([_angulos(coluna={"inclina": 12, "gira": 20, "tomba": -5}, cabeca={"gira": -30}, braco_d={"frente": 70, "abre": 25},
                        cotovelo_d={"dobra": 60}, perna_e={"frente": 30, "gira": 10}, joelho_e={"dobra": 45})] * 3)
    volta = cl.de_rotacoes([cl.para_rotacoes(x)[0] for x in v])
    assert np.abs(volta - v).max() < 1e-6


def test_limpeza_tira_o_tremor_sem_cortar_o_movimento_e_segura_o_que_sumiu():
    """O erro de um quadro só depende do sorteio (uns 7% passam de 10°): vale a mediana de 11 ruídos, e não um sorteio que deu sorte."""
    joelho = []
    for semente in range(11):
        joelho.append(_limpeza_com_ruido(semente))
    assert np.median(joelho) < 8 and max(joelho) < 16                               # segurou, não dobrou a 140


def _limpeza_com_ruido(semente):
    fps, t = 30.0, np.arange(90) / 30
    certo = np.array([_angulos(braco_d={"frente": 60 * np.sin(2 * np.pi * 1.0 * x)}, perna_d={"frente": 20},
                            joelho_d={"dobra": 30}) for x in t])
    sorte, mexe = np.random.default_rng(semente), np.abs(certo).max(0) > 0
    sujo = certo.copy()
    sujo[:, mexe] += sorte.normal(0, 4, (90, int(mexe.sum())))                       # o sorteio não muda se o clipe ganhar outra junta
    sujo[40, cl.COLUNA["braco_d", "frente"]] += 90                                  # um pulo de um quadro
    sujo[70:, cl.COLUNA["joelho_d", "dobra"]] = 140                                 # a perna saiu do quadro: chute do modelo
    rot = [cl.para_rotacoes(v)[0] for v in sujo]
    pesos = {j: np.ones(90) for j in cl.PONTOS}
    pesos["joelho_d"] = (t < 70 / 30).astype(float)
    lisas = cl.limpar_rotacoes(rot, pesos, fps)
    assert cl.tremor(lisas, fps) < 0.35 * cl.tremor(rot, fps)
    v = cl.de_rotacoes(lisas)
    erro = np.abs(v - certo)
    assert erro[:, cl.COLUNA["braco_d", "frente"]].mean() < 3.5                     # o braço ainda vai de -60 a 60
    limpo, conf, avisos = cl.limpar(v, {**pesos, "perna_d": np.zeros(90)}, fps)
    assert conf["perna_d"] == 0 and limpo[:, cl.COLUNA["perna_d", "frente"]].max() == 0 and "perna_d" in avisos[0]
    return erro[:, cl.COLUNA["joelho_d", "dobra"]].max()


def test_poses_chave_sao_poucas_e_refazem_a_curva():
    v = np.array([_angulos(braco_e={"frente": 50 * np.sin(2 * np.pi * k / 60)}, cabeca={"gira": 20}) for k in range(60)])
    poses, dura = cl.poses_chave(v, 30, True)
    c = {"nome": "x", "descricao": "", "serve_para": [], "ciclo": True, "duracao_s": dura, "poses": poses}
    assert len(poses) <= 12 and dura == 2.0
    assert np.abs(cl.avaliar(c, np.arange(60) / 30) - v).max() < 6


def test_conferir_diz_o_que_esta_errado():
    c = {"nome": "x", "descricao": "", "serve_para": [], "ciclo": False, "duracao_s": 1, "poses": [
        {"t": 0, "joelho_d": {"dobra": -20}}, {"t": 0.5, "asa": {"abre": 1}}, {"t": 0.4}]}
    e = " | ".join(cl.conferir(c))
    assert "joelho_d.dobra = -20" in e and "'asa' não existe" in e and "não cresce" in e


def test_banco_que_vem_junto_esta_certo_e_descrito():
    assert len(BANCO) >= 8
    for n, c in BANCO.items():
        assert not cl.conferir(c) and len(c["descricao"]) > 20 and c["serve_para"], n
        if c["ciclo"]:
            fim, inicio = cl.avaliar(c, [c["duracao_s"] - 1e-4, 0.0])
            assert np.abs(fim - inicio).max() < 1, n
    assert 0.5 < BANCO["andar_normal"]["velocidade_m_s"] < BANCO["correr"]["velocidade_m_s"]


def test_espelhar_troca_os_lados():
    c = cl.espelhar(BANCO["golpe_soco"])
    a, b = cl.para_rotacoes(cl.avaliar(BANCO["golpe_soco"], 0.25)[0])[0], cl.para_rotacoes(cl.avaliar(c, 0.25)[0])[0]
    e = np.diag((-1.0, 1, 1))
    assert np.allclose(b["antebraco_e"], e @ a["antebraco_d"] @ e, atol=1e-9)


def _personagens():
    import json
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted((via_mov.AQUI / "personagens").glob("*.json"))]


def test_arvore_escolhe_mistura_e_termina_o_golpe():
    p = next(x for x in _personagens() if x["nome"] == "pessoa")
    oque = lambda **s: arvore.nome_da_folha(arvore.decidir(p["arvore"], s)[0])
    assert oque() == "parado_respira" and oque(andando=1, velocidade=1) == "andar_normal_correr"
    assert oque(atacando=1, andando=1) == "golpe_soco" and oque(morto=1, atacando=1) == "cair_de_joelhos"
    assert arvore.vale("vida < 0.3", {"vida": 0.2}) and arvore.vale("não andando", {})
    toc = arvore.Tocador(p, BANCO)
    toc.passo({"atacando": 1}, 1 / 30)
    for _ in range(8):
        toc.passo({}, 1 / 30)
    assert toc.folha["clipe"] == "golpe_soco"                                       # não corta o soco no meio
    for _ in range(14):
        toc.passo({}, 1 / 30)
    assert toc.folha["clipe"] == "parado_respira"


def test_passagem_entre_clipes_nao_da_salto():
    p = next(x for x in _personagens() if x["nome"] == "pessoa")
    toc, rot = arvore.Tocador(p, BANCO), []
    for k in range(60):
        rot.append(toc.passo({"andando": float(k > 20), "velocidade": 1.0 if k > 20 else 0.0}, 1 / 30)[0])
    giro = lambda a, b: max(np.degrees(np.arccos(np.clip((np.trace(a[n].T @ b[n]) - 1) / 2, -1, 1))) for n in a)
    assert max(giro(a, b) for a, b in zip(rot, rot[1:])) < 25


def test_arvore_errada_e_explicada():
    p = {"nome": "x", "descricao": "", "arvore": {"se": "voando", "entao": {"clipe": "nada"}, "senao": {"clipe": "correr"}}}
    e = " | ".join(arvore.conferir(p, BANCO))
    assert "voando" in e and "'nada' não está no banco" in e


def test_personagem_vira_mod_inteiro(tmp_path, monkeypatch):
    import json
    import zipfile
    monkeypatch.setattr(via_mov, "ver_personagem", lambda *a: None)
    arqs = sorted((via_mov.AQUI / "personagens").glob("*.json"))
    via_mov.montar(arqs, BANCO, tmp_path)
    with zipfile.ZipFile(tmp_path / "via_personagens.mcaddon") as z:
        ler = lambda fim: json.loads(z.read(next(n for n in z.namelist() if n.endswith(fim))))
        anima = ler("via_zumbi.animation.json")["animations"]
        controles = ler("animation_controllers.json")["animation_controllers"]
        for p in _personagens():
            d = ler(f"entity/{p['nome']}.entity.json")["minecraft:client_entity"]["description"]
            estados = controles[f"controller.animation.via.{p['nome']}"]["states"]
            for e in estados.values():
                for x in e["animations"]:
                    assert d["animations"][x if isinstance(x, str) else next(iter(x))] in anima
                assert all(next(iter(t)) in estados for t in e["transitions"])
                assert all(x.count("(") == x.count(")") for t in e["transitions"] for x in t.values())
    andar = anima["animation.via.zumbi.andar_arrastado"]
    assert "query.ground_speed" in andar["anim_time_update"]                        # o passo segue o chão


# ---------------------------------------------------------------- agente revisor e esfera

import agente as ag  # noqa: E402


def _clipe_de_video(tmp_path, giro=0.0, ciclo=False):
    """Um golpe conhecido, com a captura que o teria gerado."""
    import minecraft as mc
    c = {**BANCO["golpe_soco"], "nome": "teste", "origem": {"quadro": 0, "quadros": 17, "giro_camera": giro}}
    pontos = np.random.default_rng(0).normal(0, 0.3, (18, 33, 3))
    (tmp_path / "cap").mkdir()
    np.savez(tmp_path / "cap" / "captura.npz", pontos33=pontos, pesos=np.ones((18, 33)), fps=30.0,
             pontos_px=np.random.default_rng(1).uniform(40, 200, (18, 33, 2)), via_sobra=np.full((18, 33), np.nan))
    return c, [np.zeros((240, 240, 3), np.uint8)] * 18


def _julgar(chave, giro, sabe=True):
    """Veredito de quem acha todos os erros plantados (e sabe, ou não, para que lado desfazer)."""
    v = {"leitura": "soco"}
    for r, c in chave.items():
        v[r] = {p: "certo" for p in ag.PARTES}
        if c["plantado"]:
            p = c["plantado"]
            v[r][p["parte"]] = {p["angulo"]: (-1 if sabe else 1) * p["graus"] * ag._sinal(p["angulo"], p["parte"], giro)}
    return v


@pytest.mark.parametrize("giro", (0.0, 170.0))
def test_agente_bom_corrige_e_agente_ruim_e_recusado(tmp_path, giro):
    c, quadros = _clipe_de_video(tmp_path, giro)
    chave = ag.revisar(c, tmp_path / "cap", tmp_path / "s", quadros=quadros)
    plantados = [x["plantado"]["parte"] for x in chave.values() if x["plantado"]]
    assert len(chave) == 8 and len(plantados) == 4 and len(set(plantados)) == 4       # erros em partes diferentes
    assert len(list((tmp_path / "s" / "folhas").glob("*.png"))) == 9
    v = _julgar(chave, giro)
    relato, novo = ag.apurar(chave, v, c)
    assert relato["aceito"] and novo is None                                          # nada errado além do plantado
    limpa = next(r for r, x in chave.items() if not x["plantado"])
    v[limpa]["braco_amarelo"] = {"abre": 30}
    relato, novo = ag.apurar(chave, v, c)
    antes, depois = (cl.avaliar(x, chave[limpa]["t"])[0][cl.COLUNA["braco_e", "abre"]] for x in (c, novo))
    assert depois > antes and not cl.conferir(novo) and relato["correcoes"]
    for ruim in (_julgar(chave, giro, sabe=False), {**{r: {p: "certo" for p in ag.PARTES} for r in chave}}):
        ruim[limpa]["braco_amarelo"] = {"abre": 30}
        relato, novo = ag.apurar(chave, ruim, c)
        assert not relato["aceito"] and novo is None


def test_agente_sinal_pela_imagem_troca_quando_a_pessoa_esta_de_costas():
    assert ag._sinal("tomba", "tronco", 0) == 1 and ag._sinal("tomba", "tronco", 180) == -1
    assert ag._sinal("inclina", "tronco", 180) == 1 and ag._sinal("abre", "braco_azul", 180) == 1
    # tomba + é para a esquerda dele, que de frente para a câmera é a direita da imagem (a tela desenha -x)
    topo = cl.para_rotacoes(_angulos(coluna={"tomba": 30}))[0]["corpo"] @ (0, 1.0, 0)
    assert -topo[0] > 0.4


def test_agente_veredito_incompleto_ou_inventado_e_explicado():
    chave = {"01": {"t": 0, "plantado": None}}
    e = " | ".join(ag.conferir_veredito(chave, {"01": {**{p: "certo" for p in ag.PARTES}, "tronco": {"abre": 3}, "cabeca": "talvez"}}))
    assert "'abre' não serve" in e and "'talvez' não serve" in e
    assert ag.conferir_veredito(chave, {}) == ["falta a folha 01"]


def test_instante_do_clipe_acha_o_quadro_do_video_mesmo_com_o_tempo_mudado():
    c = {"origem": {"quadro": 10, "quadros": 30}, "duracao_s": 1.0}
    assert ag.quadro_do_video(c, 0.5) == 25 and ag.quadro_do_video({**c, "duracao_s": 4.0}, 2.0) == 25


def test_poses_chave_nao_perdem_o_meio_do_golpe_rapido():
    v = np.array([_angulos(braco_d={"frente": x}) for x in np.interp(np.arange(20), [0, 4, 7, 10, 13, 19], [0, 120, -20, 90, 10, 60])])
    poses, dura = cl.poses_chave(v, 30, False)
    c = {"ciclo": False, "duracao_s": dura, "poses": poses}
    assert np.abs(cl.avaliar(c, np.arange(20) / 30) - v).max() < 15


def test_esfera_de_um_osso_entra_na_previa():
    a, b = (np.asarray(via_mov.painel_da_esfera(BANCO["golpe_soco"], "antebraco_d", t)) for t in (0.0, 0.25))
    assert a.shape == (420, 260, 3) and (a != b).mean() > 0.005


def test_personagem_guardado_junto_dos_clipes_nao_atrapalha_o_banco(tmp_path):
    shutil.copy(via_mov.AQUI / "personagens" / "zumbi.json", tmp_path / "zumbi.json")
    assert "zumbi" not in via_mov.abrir_banco([tmp_path])


# ---------------------------------------------------------------- camadas, colisão, pé preso e câmera do jogo

import camadas as cam  # noqa: E402
import camera_jogo as cj  # noqa: E402
import fisica  # noqa: E402
import solido  # noqa: E402


def test_penetracao_entre_caixas_conhecidas():
    um = lambda x, r=np.eye(3): (np.array([x, 0, 0.0]), r, np.array([1.0, 1, 1]))
    assert solido.penetracao(um(0), um(2.5)) == 0 and abs(solido.penetracao(um(0), um(1.5)) - 0.5) < 1e-9
    import minecraft as mc
    assert abs(solido.penetracao(um(0), um(2.2, mc.de_euler((0, 45, 0)))) - (1 + np.sqrt(2) - 2.2)) < 1e-9


def test_braco_dentro_do_peito_e_afastado_sem_pulo():
    v = np.array([_angulos(braco_e={"frente": 42, "gira": -48 * np.sin(np.pi * k / 29)}, cotovelo_e={"dobra": 98}) for k in range(30)])
    novo, r = solido.afastar(v, 30)
    antes, depois = r["antebraco_e", "corpo"]
    assert antes > 1.5 and depois < 0.3 * antes
    assert np.abs(np.diff(novo - v, axis=0)).max() < 20                                 # desvia aos poucos
    parado = np.array([_angulos()] * 5)
    assert np.allclose(solido.afastar(parado, 30)[0], parado)                           # quem não colide não muda


def test_pe_preso_escorrega_menos_e_a_velocidade_do_clipe_e_a_do_pe():
    c = BANCO["andar_normal"]
    v = cl.avaliar(c, np.arange(60) / 60)
    antes, _ = solido.escorrega(v, 1.0, 1.3)
    depois, vel = solido.escorrega(solido.prender_pes(v, 1.0, 1.3), 1.0, 1.3)
    assert depois < 0.6 * antes and depois < 5 and abs(vel - 1.3) < 0.15


def test_golpe_toca_de_longe_e_atravessa_de_perto():
    x = solido.entre_dois(BANCO["golpe_soco"], BANCO["parado_respira"])
    assert 0.5 < x["atravessa_abaixo_de_m"] <= x["toca_ate_m"] < 1.5


def test_receita_mexe_no_braco_e_na_cabeca_e_as_pernas_continuam():
    c, base = BANCO["correr_olhando_relogio"], BANCO["correr"]
    t = np.arange(0, c["duracao_s"], 1 / 30)
    v, b = cl.avaliar(c, t), cl.avaliar(base, t)
    pernas = [i for (j, _), i in cl.COLUNA.items() if j in ("perna_d", "perna_e", "joelho_d", "joelho_e")]
    assert np.abs(v[:, pernas] - b[:, pernas]).max() < 12                               # só o que prende o pé
    dif = np.abs(v - b)[:, cl.COLUNA["cabeca", "inclina"]]
    assert dif.max() > 20 and dif[:30].max() < 3                                        # olha, e antes do gesto não
    assert not solido.conferir(c) and c["ciclo"] and not cl.conferir(c)
    passo = np.abs(np.diff(np.concatenate([v, v[:1]]), axis=0))[:, [cl.COLUNA["braco_e", "frente"]]]
    assert passo.max() < 35                                                             # entra, sai e fecha sem salto


def test_cabeca_mira_a_mao_e_o_ponto_dado():
    r, d = cl.para_rotacoes(_angulos(braco_e={"frente": 70}))
    frente = lambda m: m @ (0, 0, -1.0)
    assert frente(cam.mirar(r, d, "mao_e"))[0] < -0.05 and frente(cam.mirar(r, d, "mao_e"))[1] < -0.1
    assert frente(cam.mirar(r, d, [3.0, 1.7, 3.0]))[0] > 0.3


def test_receita_errada_e_explicada():
    e = " | ".join(cam.conferir({"nome": "x", "descricao": "", "serve_para": [], "base": "voar", "camadas": [
        {"gesto": "correr", "olhar_para": "lua", "velocidade": 2}]}, BANCO))
    assert "voar" in e and "dura_s" in e and "olhar_para" in e and "'velocidade' não existe" in e


def test_camera_inclinada_mostra_menos_do_que_sobe():
    M = cj.matriz(60, 0)
    assert np.allclose(M @ M.T, np.eye(3)) and np.linalg.det(M) > 0
    assert abs((M @ (0, 1.0, 0))[1] - 0.5) < 1e-9                                        # cos 60
    assert (cj.matriz(0, 90) @ (0, 0, -1.0))[0] > 0.99                                   # virado 90: anda para a direita
    sobe = {**BANCO["parado_respira"], "ciclo": True, "duracao_s": 1.0, "poses": [
        {"t": 0.0, "braco_d": {"abre": 90}}, {"t": 0.5, "braco_d": {"abre": 90, "frente": 1}}]}
    assert set(cj.leitura(sobe, 45, 0)) == set(cj.PONTAS)
    assert cj.leitura(BANCO["acenar"], 0, 0)["mão direita"]["aparece"] > cj.leitura(BANCO["acenar"], 80, 0)["mão direita"]["aparece"] - 0.05


@pytest.mark.parametrize("graus", (20.0, 45.0))
def test_pessoa_em_pe_filmada_de_cima_volta_a_ficar_em_pe(graus):
    import minecraft as mc
    p = np.zeros((1, 33, 3))                                                            # x direita, y baixo, z longe; de frente
    for i, (x, y, z) in {11: (.2, -.5, 0), 12: (-.2, -.5, 0), 23: (.1, 0, 0), 24: (-.1, 0, 0), 13: (.25, -.2, 0), 14: (-.25, -.2, 0),
                         15: (.25, .05, 0), 16: (-.25, .05, 0), 25: (.1, .4, 0), 26: (-.1, .4, 0), 27: (.1, .8, 0), 28: (-.1, .8, 0),
                         0: (0, -.7, -.1), 7: (.07, -.72, 0), 8: (-.07, -.72, 0)}.items():
        p[0, i] = x, y, z
    nivel = cl.nivelar(graus)
    visto = p @ nivel                                                                   # o que a câmera inclinada vê
    inclina = lambda q: cl.de_rotacoes(mc.rotacoes(q))[0][cl.COLUNA["coluna", "inclina"]]
    assert visto[0, 12, 2] < 0                                                          # o alto do corpo fica mais perto
    assert abs(inclina(visto)) > graus - 2 and abs(inclina(visto @ nivel.T)) < 1


def test_conselho_avisa_quando_o_aceno_se_perde_contra_o_corpo():
    c = cj.conselhos(BANCO["acenar"], 45)
    assert any("para a direita" in a and "mão direita" in a and "sem recorte" in a for a in c)
    assert not any("para a esquerda" in a and "mão direita" in a for a in c)


def test_medir_acusa_voo_lento_e_mao_rapida():
    lento = {**BANCO["correr"], "velocidade_m_s": 0.8}
    assert any("flutuar" in a for a in fisica.medir(lento)["avisos"])
    rapido = {**BANCO["golpe_soco"], "duracao_s": 0.2, "poses": [{**p, "t": p["t"] * 0.28} for p in BANCO["golpe_soco"]["poses"]]}
    assert any("boxeador" in a for a in fisica.medir(rapido)["avisos"])


def test_corredor_decide_o_proprio_olhar_no_mod(tmp_path, monkeypatch):
    import json
    import zipfile
    monkeypatch.setattr(via_mov, "ver_personagem", lambda *a: None)
    via_mov.montar([via_mov.AQUI / "personagens" / f"{n}.json" for n in ("corredor", "zumbi")], BANCO, tmp_path)
    with zipfile.ZipFile(tmp_path / "via_personagens.mcaddon") as z:
        ler = lambda fim: json.loads(z.read(next(n for n in z.namelist() if n.endswith(fim))))
        olhar = lambda n: ler(f"entity/{n}.entity.json")["minecraft:client_entity"]["description"]["animations"]["olhar"]
        assert olhar("corredor") == "animation.via.so_pisca" and olhar("zumbi") == "animation.via.olhar"
        assert "cabeca" not in ler("via_zumbi.animation.json")["animations"]["animation.via.so_pisca"]["bones"]


# ---------------------------------------------------------------- rosto: clipe, manequim e expressão

import expressao as ex  # noqa: E402
import malha_fina as mf  # noqa: E402

MODELOS = Path(__file__).resolve().parents[1] / "modelos"
com_rosto = pytest.mark.skipif(not (MODELOS / "face_attention.tflite").is_file() or not (MODELOS / "expressoes").is_dir(),
                               reason="precisa de obter_modelos.py")


def test_rosto_entra_no_corpo_como_camada_e_as_pernas_seguem():
    c, t = BANCO["andar_e_levar_susto"], np.arange(0, 4, 1 / 30)
    v = cl.avaliar(c, t)
    boca, olho = v[:, cl.COLUNA["boca", "abre"]], v[:, cl.COLUNA["olhos", "arregala"]]
    assert boca.max() > 0.4 and olho.max() > 0.8 and boca[:20].max() < 0.02
    assert np.ptp(olho[28:34]) > 0.7                                                    # susto entra em menos de 0,2 s
    perna = cl.COLUNA["perna_d", "frente"]
    assert np.abs(v[:, perna] - cl.avaliar(BANCO["andar_normal"], t)[:, perna]).max() < 12
    assert cl.tem_rosto(c) and not cl.tem_rosto(BANCO["correr"])


def test_espelhar_troca_o_olhar_e_a_sobrancelha():
    c = {"nome": "x", "descricao": "", "serve_para": [], "ciclo": False, "duracao_s": 1, "poses": [
        {"t": 0, "olhos": {"lado": 0.5}, "sobrancelha_d": {"sobe": 1}, "olho_e": {"fecha": 1}}]}
    e = cl.espelhar(c)["poses"][0]
    assert e["olhos"]["lado"] == -0.5 and e["sobrancelha_e"]["sobe"] == 1 and e["olho_d"]["fecha"] == 1


def test_recorte_bilinear_le_o_lugar_certo():
    mapa = np.arange(48 * 48, dtype=np.float32).reshape(48, 48, 1)
    m = np.eye(4)
    m[0, 3], m[1, 3] = 10, 20
    assert np.allclose(mf.recortar(mapa, m, 4, 4)[:, :, 0], mapa[20:24, 10:14, 0])
    p = np.array([[10.0, 20, 0], [30, 20, 0], [20, 15, 0], [20, 25, 0]])
    o = {"left_rotation_idx": 0, "right_rotation_idx": 1, "target_rotation_radians": 0.0, "subset_idxs": [0, 1, 2, 3],
         "output_width": 16, "output_height": 16, "scale_x": 1.0, "scale_y": 1.0}
    assert np.allclose(mf.matriz_do_recorte(p, o) @ (8, 8, 0, 1), (20, 20, 0, 1))


def test_expressao_recupera_a_mistura_e_ignora_giro_de_cabeca():
    sorte = np.random.default_rng(0)
    base = {"mais": sorte.normal(0, 0.01, (len(ex.CURVAS), 468, 3)), "menos": sorte.normal(0, 0.01, (len(ex.CURVAS), 468, 3))}
    boca = [ex.CURVAS.index(c) for c in (("boca", "abre"), ("boca", "bico"))]
    x = ex.resolver(0.7 * base["mais"][boca[0]] + 0.3 * base["mais"][boca[1]], base)
    assert abs(x[boca[0]] - 0.7) < 0.05 and abs(x[boca[1]] - 0.3) < 0.05
    rosto_a = sorte.normal(0, 1, (468, 3))
    import minecraft as mc
    girado = rosto_a @ mc.de_euler((10, 20, 5)) * 1.7 + 4
    assert np.allclose(ex.encaixar(girado, rosto_a), rosto_a)


@com_rosto
def test_manequim_mexe_o_lado_certo():
    import face3d
    c = face3d.Rosto3D(MODELOS)
    d = c.deformar({("sobrancelha_d", "sobe"): 1.0}) - c.v
    quem = np.linalg.norm(d, axis=1) > 0.3 * np.linalg.norm(d, axis=1).max()
    assert c.v[quem, 0].max() < 0.02 and d[quem, 1].mean() > 0                          # x negativo = direita dele; sobe
    a, b = (np.asarray(c.desenhar(x, tamanho=(200, 200))) for x in ({}, {("boca", "abre"): 1.0}))
    assert (a != b).any(2).mean() > 0.01


@com_rosto
def test_expressao_conhecida_do_manequim_volta_pelo_rastreador():
    import face3d
    import rosto
    c, r = face3d.Rosto3D(MODELOS), rosto.Rosto(MODELOS)
    base = ex.fazer_base(MODELOS, r)
    ler = lambda x, g=0.0: r.seguir([np.asarray(c.desenhar(x, g, tamanho=(512, 512)))])[0]["p"]
    neutro = ex.normalizar(ler({}))
    p0 = ex.pose(ler({}), base["neutro"])
    mede = lambda x, g=0.0: dict(zip(ex.CURVAS, ex.resolver(ex.deslocar(ler(x, g), neutro, p0, base), base)))
    assert mede({("boca", "abre"): 0.8}, 8)["boca", "abre"] > 0.55
    assert mede({("boca", "sorri"): 1.0})["boca", "sorri"] > 0.3 > mede({("boca", "sorri"): -1.0})["boca", "sorri"]
    um = mede({("olho_e", "fecha"): 1.0})
    assert um["olho_e", "fecha"] > 0.6 and um["olho_e", "fecha"] > um["olho_d", "fecha"] + 0.3
    parado = mede({}, 8)
    assert max(abs(x) for x in parado.values()) < 0.35


def _curvas(**graus):
    import clipe as cl
    v = np.zeros(len(cl.CURVAS))
    for n, x in graus.items():
        j, a = n.split("__")
        v[cl.COLUNA[j, a]] = x
    return v


def test_blocos_recupera_pose_conhecida():
    """Desenha o boneco em poses conhecidas, com ruído e fundo cinza, e pede os ângulos de volta."""
    import blocos as B
    import clipe as cl
    sorte, quadros, certo = np.random.default_rng(3), [], []
    cam = B.Camera(80, 0.0, 120.0)
    cor = np.full((B.FUNDO + 1, 3), 120.0)
    for i, (*_, c) in enumerate(B.PECAS):
        cor[i * 6:i * 6 + 6] = np.array(B.CORES[c]) * np.array([.9, .9, .6, 1.1, 1, 1])[:, None]
    for k in range(10):
        s = np.sin(k / 9 * np.pi)
        v = _curvas(coluna__inclina=8 + 6 * s, braco_d__frente=70 + 20 * s, braco_e__frente=70 - 30 * s, perna_d__frente=25 * s,
                    perna_e__frente=-20 * s, joelho_e__dobra=25 * s, cabeca__inclina=-10 * s)
        m = B.desenhar(v, cam, 3.0, 60, 75, (120, 140))
        quadros.append((cor[m] + sorte.normal(0, 6, (140, 120, 1))).clip(0, 255).astype(np.uint8))
        certo.append(v)
    livres = [c for c in B.LIVRES if c[1] in ("inclina", "frente", "dobra")]
    saiu, rel, _ = B.seguir(quadros, 0, 86, 75 - 60, 75 + 36, 60, livres=livres, passo_px=1, avisar=lambda *_: None,
                            pose={("braco_d", "frente"): 60, ("braco_e", "frente"): 60})
    for c, folga in ((("coluna", "inclina"), 5), (("perna_d", "frente"), 7), (("perna_e", "frente"), 7), (("cabeca", "inclina"), 9)):
        assert np.median(np.abs(saiu[:, cl.COLUNA[c]] - np.array(certo)[:, cl.COLUNA[c]])) < folga, c
    assert np.median(rel["acordo"]) > 0.6


def test_blocos_acordo_acusa_boneco_fora_do_lugar():
    import blocos as B
    cor = np.array([B.CORES[c] for *_, c in B.PECAS for _ in range(6)] + [(120, 120, 120)] * (B.FUNDO + 1 - 6 * len(B.PECAS)), float)
    cam = B.Camera(0, 0, 120)
    r = B.Rastreador([cor[B.desenhar(_curvas(), cam, 3, 60, 75, (120, 140))].astype(np.uint8)], cam, B.LIVRES, B.custo_de_fundo(), B.CORES, 1)
    certo = np.concatenate(([3, 60, 75], np.zeros(len(B.LIVRES))))
    baixo = certo + np.r_[0, 0, 14, np.zeros(len(B.LIVRES))]
    assert B._acordo(r, 0, certo) > 0.9 and B._acordo(r, 0, baixo) < 0.6


def _rosto_de_blocos(v):
    import clipe as cl
    import previa_mod
    from PIL import Image, ImageDraw
    pele = {"cabeca": (88, 122, 62), "mandibula": (88, 122, 62)}
    im = previa_mod.desenhar(cl.para_rotacoes(v), 0, 0, (640, 640), 60, rosto=v, fundo=Image.new("RGB", (640, 640), (60, 50, 40)),
                             meio=(320, 2000), cores=pele)
    d = ImageDraw.Draw(im)                                     # manchas na testa e no nariz: um rosto liso não dá para seguir
    for x, y, c in ((100, 90, (60, 150, 50)), (300, 110, (120, 150, 90)), (440, 85, (50, 90, 40)), (295, 330, (50, 80, 30)), (520, 120, (110, 140, 100))):
        d.rectangle((x, y, x + 50, y + 30), fill=c)
    return np.asarray(im)


CAIXA_DO_ROSTO = (80, 2000 - 32 * 60, 560, 2000 - 24 * 60)


def test_rosto_de_blocos_resposta_conhecida():
    """Nosso próprio rosto, com expressões conhecidas: a régua devolve sobrancelha, olho, pupila e boca."""
    pytest.importorskip("cv2")
    import rosto_blocos as R
    raiva = dict(sobrancelha_d__dentro=0.8, sobrancelha_e__dentro=0.8, boca__abre=0.25)
    susto = dict(olhos__arregala=0.9, sobrancelha_d__sobe=0.9, sobrancelha_e__sobe=0.9)
    poses = [{}, {}, {}, raiva, susto, dict(olhos__fecha=1.0), dict(olhos__arregala=0.9, olhos__lado=0.9)]
    quadros = [_rosto_de_blocos(_curvas(**p)) for p in poses]
    e, t, d, q = CAIXA_DO_ROSTO
    Hs = [np.array([[(d - e) / (8 * R.L), 0, e], [0, (q - t) / (8 * R.L), t], [0, 0, 1.0]])] * len(poses)
    m, _ = R.medir(quadros, Hs, [0, 1, 2])
    c = R.curvas(m, [0, 1, 2])
    for s in "de":
        assert abs(c[f"sobrancelha_{s}", "dentro"][3] - 0.8) < 0.15 and c[f"sobrancelha_{s}", "dentro"][0] < 0.1
        assert c[f"sobrancelha_{s}", "sobe"][4] > 0.6 and c[f"olho_{s}", "fecha"][5] > 0.85 and c[f"olho_{s}", "fecha"][0] < 0.1
    assert c["olhos", "arregala"][4] > 0.6 and c["olhos", "arregala"][3] < 0.1
    assert c["olhos", "lado"][6] > 0.6 and abs(c["olhos", "lado"][4]) < 0.15
    assert c["boca", "abre"][3] > 0.08 and c["boca", "abre"][0] < 0.03


def test_quadrado_do_rosto_segue_e_da_o_lado_certo():
    cv2 = pytest.importorskip("cv2")
    import rosto_blocos as R
    base = _rosto_de_blocos(_curvas())
    M = cv2.getRotationMatrix2D((320, 320), 8, 1.0)             # anti-horário: o lado esquerdo dele (direita da imagem) sobe
    Hs, nota = R.seguir([base, cv2.warpAffine(base, M, (640, 640))], CAIXA_DO_ROSTO)
    assert Hs[1] is not None and nota[1] > 0.9
    assert abs(R.giro(Hs[1], (640, 640), (R.L, R.L))[2] + 8) < 3


def test_rosto_vai_ao_arquivo_e_volta():
    import clipe as cl
    import minecraft as mc
    v = np.array([_curvas(), _curvas(olhos__arregala=1.0, olhos__lado=0.5, sobrancelha_d__dentro=1.0, sobrancelha_e__sobe=0.5),
                  _curvas(olhos__fecha=1.0)])
    poses = [cl.para_rotacoes(x) for x in v]
    rot, desl = [r for r, _ in poses], np.array([d for _, d in poses])
    a = mc.animacao(rot, desl, 24, False, rosto=v)
    lido = mc.ler_rosto(a)
    for k in range(3):
        for n, (p, g, e) in mc.partes_do_rosto(v[k]).items():
            q = lido[k][n]
            assert np.allclose(q[0], p, atol=2e-3) and abs(q[1] - g) < 0.02 and np.allclose(q[2], e, atol=2e-3)
    assert lido[0]["barra_d"][1] == 0 and lido[1]["barra_d"][1] > 20 and lido[2]["branco_d"][2][1] <= 0.05
    assert not set(mc.animacao(rot, desl, 24, False)["bones"]) & set(mc.PECAS_DO_ROSTO)


def test_de_curvas_faz_ciclo_valido():
    import clipe as cl
    t = np.arange(72) / 24
    v = np.array([_curvas(perna_d__frente=25 * np.sin(2 * np.pi * x), perna_e__frente=-25 * np.sin(2 * np.pi * x)) for x in t])
    c = cl.de_curvas(v + np.random.default_rng(1).normal(0, 1, v.shape) * (np.abs(v).max(0) > 0), 24, "n", "d", ["andar"], ciclo=True)
    assert not cl.conferir(c) and min(abs(c["duracao_s"] - n) for n in (1, 2)) < 0.1


def test_de_curvas_deixa_neutro_o_que_nao_foi_medido():
    import clipe as cl
    v = np.array([_curvas(perna_d__frente=80, braco_d__frente=40)] * 30)
    c = cl.de_curvas(v, 24, "n", "d", ["x"], pesos={"perna_d": np.zeros(30)})
    assert all("perna_d" not in p and p["braco_d"]["frente"] == 40 for p in c["poses"]) and any("perna_d" in a for a in c["avisos"])


def test_limpeza_nao_apaga_gesto_curto():
    """Olho que arregala por 2 s num vídeo de 10 s: a curva é quase toda zero, e o gesto tem de sobrar. O pulo de um quadro, não."""
    import clipe as cl
    y = np.zeros(240)
    y[90:140] = 0.9
    x = cl.alisar(y, np.ones(240), 10.0, 24)
    assert x[100:130].min() > 0.8 and abs(x[:80]).max() < 0.05
    y[200] = 1.0
    assert cl.alisar(y, np.ones(240), 10.0, 24)[200] < 0.5


# ---------------------------------------------------------------- conector, entradas ruins e volta

def _roda(*args):
    import via_mov
    via_mov.main([str(x) for x in args])


def _video(pasta, quadros=30, tamanho=(320, 240), nome="v.mp4"):
    import saida
    from PIL import Image
    saida.gravar_video(pasta / nome, lambda k: Image.new("RGB", tamanho, (40 + 3 * k, 90, 60)), quadros, 30)
    return pasta / nome


@pytest.mark.parametrize("extra, diz", [
    (["--caixa", "a,b,c"], "caixa"), (["--caixa", "50,200,40"], "caixa"), (["--caixa", "5000,20,200"], "caixa"), (["--caixa", "50,20"], "caixa"),
    (["--caixa", "50,20,200", "--nome", "../fora"], "nome"), (["--caixa", "50,20,200", "--de", "2", "--ate", "1"], "Trecho"),
    (["--caixa", "50,20,200", "--de", "50", "--ate", "51"], "quadro"), (["--caixa", "50,20,200", "--ate", "0.3", "--ciclo"], "ciclo"),
    (["--parte", "rosto", "--caixa", "50,20,200,200", "--neutro", "9"], "neutro")])
def test_pedido_ruim_vira_explicacao_e_nao_grava_nada(tmp_path, extra, diz):
    pytest.importorskip("cv2")
    v = _video(tmp_path)
    base = ["blocos", v, "--ate", "0.5", "--nome", "x", "--descricao", "d", "--serve", "a", "--banco", tmp_path / "b"]
    with pytest.raises(SystemExit) as e:
        _roda(*base, *extra)
    assert diz.lower() in str(e.value).lower()
    assert not list(tmp_path.glob("**/*.json"))


def test_rastreio_que_falhou_nao_vira_clipe(tmp_path):
    """Num vídeo sem personagem nenhum o rastreador sempre acha "alguma" pose: antes ela ia para o banco com 0% de acordo."""
    with pytest.raises(SystemExit) as e:
        _roda("blocos", _video(tmp_path, 12), "--ate", "0.4", "--caixa", "160,40,200", "--nome", "x", "--descricao", "d", "--serve", "a", "--banco", tmp_path / "b")
    assert "não encaixou" in str(e.value) and not (tmp_path / "b" / "x.json").exists()
    assert (tmp_path / "b" / "_interno" / "x" / "folha.png").is_file()


def test_caixa_acompanha_video_reduzido(tmp_path, monkeypatch):
    import blocos
    import rastreio
    import via_mov
    monkeypatch.setattr(rastreio, "LADO_MAXIMO", 160)
    visto = {}
    def falso(quadros, k, virado, topo, pe, x, **_):
        visto.update(topo=topo, pe=pe, x=x)
        raise SystemExit("parei")
    monkeypatch.setattr(blocos, "seguir", falso)
    with pytest.raises(SystemExit):
        via_mov.extrair_blocos(_video(tmp_path, 12), 0, 0.4, "x", "d", ["a"], False, tmp_path, [160, 20, 220])
    assert visto == {"topo": 10, "pe": 110, "x": 80}


@pytest.mark.parametrize("args, diz", [(["ver", "nada", "--saida", "s"], "não há clipe"), (["ver", "correr"], "--saida"), (["distancia", "golpe_soco"], "2 nome"),
                                       (["montar", "nao_existe.json", "--saida", "s"], "não encontrado"), (["voltar", "x"], "--banco")])
def test_comando_incompleto_explica(args, diz):
    with pytest.raises(SystemExit) as e:
        _roda(*args)
    assert diz in str(e.value)


def test_clipe_regravado_pode_voltar(tmp_path):
    import clipe as cl
    import via_mov
    c = {**cl.ler(Path(via_mov.__file__).parent / "banco" / "acenar.json"), "nome": "meu"}
    via_mov.gravar_no_banco(c, tmp_path)
    via_mov.gravar_no_banco({**c, "descricao": "segunda"}, tmp_path)
    via_mov.gravar_no_banco({**c, "descricao": "terceira"}, tmp_path)
    via_mov.voltar("meu", tmp_path)
    assert cl.ler(tmp_path / "meu.json")["descricao"] == "segunda"
    via_mov.voltar("meu", tmp_path)
    assert cl.ler(tmp_path / "meu.json")["descricao"] == c["descricao"]
    with pytest.raises(SystemExit):
        via_mov.voltar("meu", tmp_path)


def _varredura(**mais):
    return {"source": {"start_s": 0.0, "end_s": 20.0}, "cuts_s": [5.0, 5.4, 12.0], "dark_s": [[0.0, 1.0]], "frozen_s": [[12.0, 19.0]],
            "still_stretches": [{"start_s": 5.4, "end_s": 12.0}], **mais}


def test_ponte_corta_nos_cortes_e_prefere_camera_parada():
    import ponte
    r = ponte.trechos(_varredura())
    assert [(t["de"], t["ate"]) for t in r] == [(5.44, 11.96), (1.04, 4.96)]          # congelado e curto ficam fora
    assert not r[0]["avisos"] and "câmera" in r[1]["avisos"][0]


def test_ponte_para_se_a_via_mudar_o_formato():
    import ponte
    v = _varredura()
    del v["cuts_s"]
    with pytest.raises(SystemExit) as e:
        ponte.trechos(v)
    assert "cuts_s" in str(e.value)


def test_ponte_so_passa_camera_firme():
    import ponte
    c = lambda g, s="measured": {"state": s, "looks_down_here_deg": g}
    assert ponte.camera_de({"circles": [c(37.8), c(37.7), c(60, "weak")]})["graus"] == 37.8
    assert ponte.camera_de({"circles": [c(20), c(40)]})["graus"] is None
    assert ponte.camera_de({"camera": {"state": "weak", "looks_down_deg": 61}})["graus"] is None
    assert ponte.camera_de({"camera": {"state": "found", "looks_down_deg": 30.0}})["graus"] == 30.0


def test_ponte_com_a_via_de_verdade(tmp_path):
    """O contrato inteiro: a VIA normal varre um vídeo com um corte, e a ponte devolve os dois pedaços."""
    import ponte
    import saida
    from PIL import Image
    if not via_normal.pasta():
        pytest.skip("sem a VIA normal em volta")
    rng = np.random.default_rng(0)
    fundo = [Image.fromarray(rng.integers(0, 255, (18, 32, 3), dtype=np.uint8)).resize((320, 180), Image.BICUBIC) for _ in range(2)]
    def pinta(k):
        im = fundo[k >= 60].copy()
        im.paste((250, 250, 250), (10 + k, 60, 40 + k, 120))
        return im
    saida.gravar_video(tmp_path / "v.mp4", pinta, 120, 30)
    r = ponte.preparar(tmp_path / "v.mp4", tmp_path / "s")
    assert sorted((round(t["de"]), round(t["ate"])) for t in r["trechos"]) == [(0, 2), (2, 4)]
    assert r["contrato"] == "via-ponte/1" and (tmp_path / "s" / "preparo.json").is_file() and r["camera"]["graus"] is None


def test_ponte_provar_nunca_promete_demais():
    import ponte
    import via_mov
    banco = via_mov.abrir_banco([])
    assert all(ponte.provar(c, banco)["veredito"] == "feito_a_mao" for c in banco.values())
    r = banco["correr_olhando_relogio"]                                   # receita com uma parte vinda de vídeo ruim
    suja = {**banco, "correr": {**banco["correr"], "fonte": "vídeo x", "acordo": 0.2}}
    assert ponte.provar(r, suja)["veredito"] == "refazer" and ponte.provar(r)["veredito"] == "olhar_antes_de_usar"
    c = {**banco["acenar"], "fonte": "vídeo x", "avisos": ["acordo com o vídeo: 53% (pior quadro 33%)", "filmado de frente: ...", "perna_d: quase não aparece no vídeo; ficou neutra (..)"]}
    p = ponte.provar(c)
    assert p["veredito"] == "olhar_antes_de_usar" and "como as pernas se mexem" in p["nao_pode_dizer"]
    assert any("perna_d" in x for x in p["precisa_dizer"]) and any("53%" in x for x in p["precisa_dizer"])
    assert ponte.provar({**c, "acordo": 0.3})["veredito"] == "refazer"


def test_chave_desliga_tudo_menos_a_ponte(tmp_path, monkeypatch, capsys):
    import ponte
    monkeypatch.setattr(ponte, "CHAVE", tmp_path / "DESLIGADA")
    _roda("ponte", "desligar")
    with pytest.raises(SystemExit) as e:
        _roda("banco")
    assert "desligada" in str(e.value)
    capsys.readouterr()
    _roda("ponte", "estado")
    import json
    assert json.loads(capsys.readouterr().out)["ligada"] is False
    _roda("ponte", "ligar")
    _roda("banco")


def test_a_via_normal_nao_conhece_o_laboratorio():
    """A volta fácil depende disto: apagar lab/movimento não pode quebrar nada na VIA."""
    import ponte
    via = via_normal.pasta()
    if not via:
        pytest.skip("sem a VIA normal em volta")
    guias = [f for f in (via / "references").rglob("*.md") if "historico" not in f.parts]           # o histórico só conta o que houve
    for f in [via / "SKILL.md", *(via / "scripts").rglob("*.py"), *guias]:
        assert "lab/movimento" not in f.read_text(encoding="utf-8") and "via_mov" not in f.read_text(encoding="utf-8"), f


# ---------------------------------------------------------------- mãos

def test_mao_desenho_e_leitura_se_desfazem():
    """Os 21 pontos desenhados a partir dos números devolvem os mesmos números, nas duas mãos e em qualquer posição."""
    import clipe as cl
    import maos
    import minecraft as mc
    rng, polegar = np.random.default_rng(0), []
    for k in range(60):
        l, v = "de"[k % 2], np.zeros(len(cl.CURVAS))
        x = {n: rng.uniform(0.15, 1) for n in maos.NOMES}
        for n, a in x.items():
            v[cl.COLUNA[f"mao_{l}", n]] = a
        lido = maos.ler(maos.esqueleto(v, l) @ mc.de_euler(rng.uniform(-90, 90, 3)).T * rng.uniform(0.05, 300))
        for n, a in x.items():
            if n == "polegar":
                polegar.append(abs(lido[n] - a))
            else:
                assert abs(lido[n] - a) < 0.12, (n, a, lido[n])
    assert np.mean(polegar) < 0.12                              # quase fechado, a distância já não muda e ele lê 1


def test_punho_vai_e_volta_e_dobra_para_a_palma():
    import maos
    rng, base = np.random.default_rng(1), maos.vista(20, 10, 5)
    for _ in range(100):
        c = dict(dobra=rng.uniform(-75, 75), desvia=rng.uniform(-35, 30), gira=rng.uniform(-170, 170))
        lido = maos.punho(base @ maos.eixos_do_punho(c), base)
        assert all(abs(lido[a] - c[a]) < 1e-6 for a in c)
    assert (maos.eixos_do_punho({"dobra": 40}) @ (0, 1, 0))[2] > 0.6           # Z sai da palma
    assert (maos.eixos_do_punho({"desvia": 20}) @ (0, 1, 0))[0] > 0.3          # X é o lado do polegar


@pytest.mark.skipif(not (Path(__file__).parent.parent / "modelos" / "hand_landmark_full.tflite").is_file(), reason="modelo não baixado")
@pytest.mark.parametrize("simples", (False, True))
def test_mao_resposta_conhecida_no_manequim(simples):
    """A mão do manequim em seis poses, de vários ângulos: o leitor de vídeo tem de dizer qual é."""
    import clipe as cl
    import maos
    import medidas as md
    import rastreio
    m = rastreio.Modelo("mao", Path(__file__).parent.parent / "modelos")
    def pose(*x, garra=0.0):
        v = np.zeros(len(cl.CURVAS))
        for n, a in zip(maos.NOMES, x):
            v[cl.COLUNA["mao_d", n]] = a
        v[cl.COLUNA["mao_d", "garra"]] = garra
        return v
    poses = [pose(0, 0, 0, 0, 0), pose(1, 1, 1, 1, 1), pose(.8, 0, 1, 1, 1), pose(.3, .6, .6, .6, .6, garra=1), pose(.9, 0, 0, 1, 1)]
    certo, rng = 0, np.random.default_rng(5)
    for _ in range(6):
        for i, v in enumerate(poses):
            im = maos.desenhar(v, "d", maos.vista(rng.uniform(-30, 30), rng.uniform(-15, 15), rng.uniform(-25, 25)), (448, 448), simples=simples)
            r = m.rodar(im, (224, 224), 448, 0)
            r = m.rodar(im, *m.proxima_regiao(r))
            x = maos.ler(md.alinhar_no_plano(r["mundo"], r["pontos"]), maos.FOLGA)
            certo += int(np.argmin([sum(abs(x[n] - w[cl.COLUNA["mao_d", n]]) for n in maos.NOMES) for w in poses])) == i
    assert certo >= 25, certo                                                   # de 30


def test_gesto_de_mao_entra_como_camada_nos_dois_lados():
    import camadas
    import clipe as cl
    import via_mov
    banco = via_mov.abrir_banco([])
    for l in "de":
        c = camadas.compor({"nome": "x", "descricao": "d", "serve_para": ["x"], "base": "andar_normal", "voltas": 2,
                            "camadas": [{"gesto": "mao_punho", "em_s": 0.5, "lado": l}]}, banco)
        v = cl.avaliar(c, 0.9)[0]
        outro = "e" if l == "d" else "d"
        assert v[cl.COLUNA[f"mao_{l}", "medio"]] > 0.9 and v[cl.COLUNA[f"mao_{outro}", "medio"]] == 0
        assert cl.tem_mao(c) == [l]


# ---------------------------------------------------------------- pedido em palavras

@functools.lru_cache
def _banco():
    import via_mov
    return via_mov.abrir_banco([])


def test_pedido_vira_arvore_valida_e_recibo():
    import arvore
    import clipe as cl
    import pedido
    banco = _banco()
    for p in pedido.EXEMPLOS.values():
        pers, clipes, recibo = pedido.atender(p, banco)
        assert not arvore.conferir(pers, {**banco, **clipes}) and all(not cl.conferir(c) for c in clipes.values())
        assert len(recibo) >= len(clipes) and all(len(c["poses"]) < 60 for c in clipes.values())
    assert arvore.decidir(pers["arvore"], {"vida": 0, "morto": 1})[0]["clipe"].endswith("morrendo")
    assert arvore.decidir(pers["arvore"], {"andando": 1, "velocidade": 0.5})[0]["clipe"].endswith("andando")
    assert arvore.decidir(pers["arvore"], {})[0]["clipe"].endswith("parado")


@pytest.mark.parametrize("s, acao, clipe", [("andando", "andar", "andar_normal"), ("andando", "Zumbí", "andar_arrastado"), ("Atacar", "um SOCO bem dado", "golpe_soco"),
                                            ("morte", "morrer", "cair_de_joelhos"), ("correndo", "corrida", "correr"), ("parado", "vigiar", "parado_atento"), ("andar", "andar_arrastado", "andar_arrastado")])
def test_pedido_entende_jeitos_de_falar(s, acao, clipe):
    import pedido
    _, _, recibo = pedido.atender({"nome": "x", "quando": {s: acao}}, _banco())
    assert any(f"virou o clipe {clipe}" in r for r in recibo), recibo


@pytest.mark.parametrize("p, diz", [({}, "quando"), ({"nome": "x", "quando": {}}, "quando"), ({"quando": {"parado": "respirar"}}, "nome"),
                                    ({"nome": "x", "quando": {"voando": "andar"}}, "andando"), ({"nome": "x", "quando": {"andando": "golpe_soco"}}, "sair do lugar"),
                                    ({"nome": "x", "quando": {"andando": "xyzw"}}, "andar_normal"), ({"nome": "x", "quando": {"andando": {"rosto": "raiva"}}}, "ação"),
                                    ({"nome": "x", "quando": {"andando": {"acao": "andar", "rosto": "roxo"}}}, "raiva"), ({"nome": "x", "quando": {"andando": {"acao": "andar", "angulo": 3}}}, "os campos são"),
                                    ({"nome": "x", "quando": {"andando": {"acao": "andar", "mude": ["orelha mais alta"]}}}, "braco"), ([1], "pedido")])
def test_pedido_errado_ensina_o_certo(p, diz):
    import pedido
    with pytest.raises(pedido.NaoEntendi) as e:
        pedido.atender(p, _banco())
    assert diz in str(e.value)


def test_pedido_conta_todos_os_erros_de_uma_vez():
    import pedido
    with pytest.raises(pedido.NaoEntendi) as e:
        pedido.atender({"nome": "x", "quando": {"andando": "xyzw", "atacando": {"acao": "soco", "mao": "pe"}}}, _banco())
    assert "andando" in str(e.value) and "atacando, mao" in str(e.value)


@pytest.mark.parametrize("frase, junta, angulo, sinal", [("braço direito mais alto", "braco_d", "frente", 1), ("Braços mais abertos", "braco_e", "abre", 1), ("joelhos mais dobrados", "joelho_d", "dobra", 1),
                                                         ("cabeça mais para a esquerda", "cabeca", "gira", 1), ("tronco mais curvado", "coluna", "inclina", 1), ("mão esquerda mais fechada", "mao_e", "medio", 1),
                                                         ("braço esquerdo mais baixo", "braco_e", "frente", -1), ("mãos mais fechadas", "mao_d", "anelar", 1), ("boca mais aberta", "boca", "abre", 1)])
def test_mudar_com_palavras_mexe_na_junta_certa(frase, junta, angulo, sinal):
    import clipe as cl
    import pedido
    antes = _banco()["andar_normal"]
    depois, feito = pedido.mudar(antes, [frase])
    t = np.linspace(0, antes["duracao_s"], 20)
    d = cl.avaliar(depois, t) - cl.avaliar(antes, t)
    assert np.median(d[:, cl.COLUNA[junta, angulo]]) * sinal > 0.05 and feito and not cl.conferir(depois)
    if junta.startswith("braco_d"):
        assert abs(d[:, cl.COLUNA["braco_e", "frente"]]).max() < 6


def test_mudar_tamanho_momento_e_ritmo():
    import clipe as cl
    import pedido
    c, i = _banco()["golpe_soco"], cl.COLUNA["cabeca", "inclina"]
    dif = lambda f: cl.avaliar(pedido.mudar(c, f)[0], [0.0, c["duracao_s"]])[:, i] - cl.avaliar(c, [0.0, c["duracao_s"]])[:, i]
    assert abs(dif("cabeça mais baixa no fim")[0]) < 2 < 12 < dif("cabeça mais baixa no fim")[1]
    assert dif("cabeça um pouco mais baixa")[0] < dif("cabeça muito mais baixa")[0]
    assert pedido.mudar(c, "mais lento")[0]["duracao_s"] > c["duracao_s"] * 1.2 and pedido.mudar(c, "mais rápido")[0]["duracao_s"] < c["duracao_s"] * 0.85
    with pytest.raises(pedido.NaoEntendi):
        pedido.mudar(c, "braço menos alto")


def test_menu_so_oferece_o_que_o_programa_aceita():
    """Toda palavra do menu tem de funcionar: é a única coisa que o outro modelo vai ler."""
    import pedido
    banco = _banco()
    for s, (_, tipo) in pedido.SITUACOES.items():
        for n, c in banco.items():
            if not n.startswith(("rosto_", "mao_")) and pedido.serve(c, tipo) and not c.get("composto"):
                assert pedido.achar_clipe(n, tipo, banco, s)[0] == n
    texto = pedido.menu(banco)
    for frase in ("braço direito um pouco mais alto", "joelhos mais dobrados no fim", "cabeça mais para a esquerda", "mais lento"):
        assert frase in texto and pedido.mudar(banco["andar_normal"], frase)[1]
    for g in {*pedido.ROSTOS.values(), *pedido.MAOS.values()} - {None}:
        assert g in banco


def test_kit_roda_sozinho_fora_do_repositorio(tmp_path):
    """Como o outro modelo vai receber: zip aberto numa pasta qualquer, sem o resto do laboratório e sem os modelos baixados."""
    import subprocess
    import sys
    import zipfile
    import pedido
    with zipfile.ZipFile(pedido.kit(tmp_path, _banco())) as z:
        z.extractall(tmp_path)
    k = tmp_path / "kit_via_movimento"
    r = subprocess.run([sys.executable, "-I", "-c", "import sys,runpy;sys.path.insert(0,'.');sys.argv=['via_mov.py','pedir','../exemplos/guarda.json','--saida','../saida','--mod'];"
                        "runpy.run_path('via_mov.py',run_name='__main__')"], cwd=k / "programa", capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    assert (k / "saida" / "RECIBO.md").is_file() and (k / "saida" / "guarda.icmod").is_file() and "golpe_soco" in r.stdout
    assert {p.name for p in k.iterdir()} >= {"LEIA-PRIMEIRO.md", "MENU.md", "PROMPT-PARA-COLAR.md", "exemplos", "programa"}


def test_animacao_enxuta_e_a_mesma_e_cabe_na_mao():
    import json
    import clipe as cl
    import minecraft as mc
    c = _banco()["correr"]
    F = 48
    poses = [cl.para_rotacoes(x) for x in cl.avaliar(c, np.arange(F) * c["duracao_s"] / F)]
    cheia = mc.animacao([r for r, _ in poses], np.array([d for _, d in poses]), F / c["duracao_s"])
    magra = mc.enxugar(cheia)
    texto = mc.texto_das_animacoes({"animation.via.x": magra})
    assert json.loads(texto)["animations"]["animation.via.x"]["bones"].keys() == cheia["bones"].keys()
    assert len(texto) < 0.6 * len(json.dumps(cheia)) and max(map(len, texto.splitlines())) < 4000
    a, b = mc.por_quadro(cheia, 30), mc.por_quadro(magra, 30)
    for n, canais in a["bones"].items():
        for canal, v in canais.items():
            assert np.abs(np.array(list(v.values())) - np.array(list(b["bones"][n][canal].values()))).max() < 1.0, (n, canal)


def test_captura_guarda_o_nome_pedido(tmp_path):
    """O laço das medidas de rosto reaproveitava a variável `nome`, e o clipe saía chamado "rosto_expr_..."."""
    import clipe as cl
    F = 24
    pontos = np.repeat(_pose_em_pe()[None] / 100.0, F, 0)
    np.savez(tmp_path / "c.npz", pontos33=pontos, pesos=np.ones((F, 33)), fps=24.0, **{"rosto_expr_boca.abre": np.full(F, 0.4)})
    c, _, _ = cl.de_captura(np.load(tmp_path / "c.npz"), "meu_nome", "d", ["x"])
    assert c["nome"] == "meu_nome" and c["poses"][0]["boca"]["abre"] > 0.3


def test_vista_nao_espelha_a_mao():
    """Mão direita, palma para a câmera, dedos para cima: polegar à direita da imagem. Já saiu trocado uma vez."""
    import maos
    for l, x in (("d", 1), ("e", -1)):
        assert maos.vista(lado=l)[0, 0] * x > 0 and maos.vista(lado=l, palma=False)[0, 0] * x < 0
        assert np.sign(np.linalg.det(maos.vista(20, 10, 5, l))) == x            # os eixos da esquerda são os espelhados


TEM_MALHA = (Path(__file__).parent.parent / "modelos" / "base.obj").is_file()


@pytest.mark.skipif(not TEM_MALHA, reason="malha não baixada")
def test_maos_do_manequim_sao_duas_e_o_espelho_uma_da_outra():
    import clipe as cl
    import mao3d
    import maos
    pasta = str(Path(__file__).parent.parent / "modelos")
    d, e = (mao3d.carregar(l, pasta) for l in "de")
    for m in (d, e):
        lados = {(int(q[i]), int(q[(i + 1) % 4])) for q in m.quads for i in range(4) if q[i] != q[(i + 1) % 4]}
        assert all((b, a) in lados for a, b in lados)                     # malha fechada, sem buraco no antebraço
        assert 1000 < len(m.v) < 3000 and np.allclose(m.pesos.sum(1), 1) and np.allclose(m.p[9], (0, 1, 0), atol=1e-6)
        assert m.p[4, 0] > 0.3 and m.p[17, 0] < 0                         # polegar em +X nas duas
    assert np.abs(d.p - e.p).max() < 0.02
    v = np.zeros(len(cl.CURVAS))                                           # cada osso do dedo aponta para onde o número manda
    for n in maos.NOMES:
        v[cl.COLUNA["mao_d", n]] = 0.7
    alvo, R = maos.esqueleto(v, "d"), d.rotacoes(v)
    for k in range(5):
        for i in range(3):
            a = 1 + 4 * k + i
            osso = R[1 + 3 * k + i] @ (d.p[a + 1] - d.p[a])
            quer = alvo[a + 1] - alvo[a]
            assert osso @ quer / np.linalg.norm(osso) / np.linalg.norm(quer) > 0.9999
    assert d.deformar(v)[:, 1].max() < d.deformar(np.zeros(len(cl.CURVAS)))[:, 1].max() - 0.4


@pytest.mark.skipif(not TEM_MALHA, reason="malha não baixada")
@pytest.mark.parametrize("lado", ("d", "e"))
def test_glb_da_mao_relido_da_a_mesma_malha(tmp_path, lado):
    """Abre o .glb como outro programa abriria, só pelo que está nele, e compara com a nossa deformação."""
    import json
    import struct
    import clipe as cl
    import mao3d
    import maos
    mao = mao3d.carregar(lado, str(Path(__file__).parent.parent / "modelos"))
    c = _banco()["mao_acena"]
    c = c if lado == "d" else cl.espelhar(c)
    b = mao3d.gravar_glb(mao, tmp_path / "m.glb", c).read_bytes()
    magia, versao, total = struct.unpack("<4sII", b[:12])
    n = struct.unpack("<I", b[12:16])[0]
    g, bin_ = json.loads(b[20:20 + n]), b[28 + n:]
    assert magia == b"glTF" and versao == 2 and total == len(b) and len(bin_) == g["buffers"][0]["byteLength"]
    forma = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}
    def ler(i):
        a = g["accessors"][i]
        tipo = {5126: np.float32, 5121: np.uint8, 5123: np.uint16}[a["componentType"]]
        x = np.frombuffer(bin_, tipo, a["count"] * forma[a["type"]], g["bufferViews"][a["bufferView"]]["byteOffset"])
        return x.reshape(a["count"], -1)
    atr = g["meshes"][0]["primitives"][0]["attributes"]
    pos, jun, pes = (ler(atr[k]) for k in ("POSITION", "JOINTS_0", "WEIGHTS_0"))
    inv = ler(g["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    an = g["animations"][0]
    k = 9
    giro = {c_["target"]["node"]: ler(an["samplers"][c_["sampler"]]["output"])[k] for c_ in an["channels"]}
    mundo = {}
    def anda(no, pai):
        x, y, z, w = giro[no]
        m = np.eye(4)
        m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        m[:3, 3] = g["nodes"][no]["translation"]
        mundo[no] = pai @ m
        for f in g["nodes"][no].get("children", ()):
            anda(f, mundo[no])
    anda(0, np.eye(4))
    assert sorted(mundo) == list(range(16))
    h = np.c_[pos, np.ones(len(pos))]
    saiu = sum(pes[:, i:i + 1] * np.einsum("vij,vj->vi", np.array([mundo[j] @ inv[j] for j in range(16)])[jun[:, i]], h)[:, :3] for i in range(4))
    t = ler(an["samplers"][0]["input"])[k, 0]
    v = cl.avaliar(c, float(t))[0]
    punho = maos.eixos_do_punho({a: v[cl.COLUNA[f"punho_{lado}", a]] for a in cl.LIMITES["punho"]})
    espelho = np.array((1 if lado == "d" else -1, 1, 1))
    certo = (mao.deformar(v) - mao.juntas[0]) @ punho.T * espelho * mao.palma / 10
    assert np.abs(saiu - certo).max() < 0.002                                 # 2 mm: o arquivo guarda 4 ossos por vértice
    tri = ler(g["meshes"][0]["primitives"][0]["indices"]).reshape(-1, 3)        # faces para fora: volume positivo
    assert np.einsum("ij,ij->i", pos[tri[:, 0]], np.cross(pos[tri[:, 1]], pos[tri[:, 2]])).sum() > 0
    assert 0.15 < np.ptp(pos[:, 1]) < 0.35                                   # metros: mão e um pedaço do antebraço


# ---------------------------------------------------------------- a porta para a VIA normal

AQUI = Path(__file__).resolve().parents[1]


def _rodar(pasta, *args, **ambiente):
    import os
    amb = {k: v for k, v in os.environ.items() if k not in ("VIA_PASTA", "PYTHONPATH")} | ambiente
    return subprocess.run([sys.executable, "-B", *args], cwd=pasta, env=amb, capture_output=True, text=True)


@pytest.fixture(scope="module")
def sozinha(tmp_path_factory):
    """O laboratório copiado para longe da VIA, como quem baixa só ele."""
    destino = tmp_path_factory.mktemp("longe") / "a" / "b" / "mov"
    shutil.copytree(AQUI, destino, ignore=shutil.ignore_patterns("modelos", "testes", "__pycache__"))
    return destino


def test_so_uma_porta_para_a_via():
    import re
    culpados = [f.name for f in [*AQUI.glob("*.py"), *(AQUI / "legado").glob("*.py")] if f.name != "via_normal.py"
                and re.search(r"^\s*(from via[. ]|import via\b(?!_))|parents\[2\]", f.read_text(encoding="utf-8"), re.M)]
    assert culpados == []


def test_sem_a_via_tudo_abre_e_quem_precisa_dela_explica(sozinha):
    nomes = sorted(f.stem for f in sozinha.glob("*.py"))
    r = _rodar(sozinha, "-c", f"import importlib\nfor n in {nomes!r}: importlib.import_module(n)")
    assert r.returncode == 0 or "pip install" in r.stderr, r.stderr
    r = _rodar(sozinha, "via_mov.py", "menu")
    assert r.returncode == 0
    r = _rodar(sozinha, "-c", "import via_normal; via_normal.optical_flow.track")
    assert r.returncode == 1 and "VIA_PASTA" in r.stderr and "Traceback" not in r.stderr
    r = _rodar(sozinha, "via_mov.py", "ponte", "testar")
    assert r.returncode == 0 and json.loads(r.stdout)["itens"][0]["ok"] is False


def test_via_apontada_de_longe_ou_ao_lado(sozinha):
    import via_normal
    via = via_normal.pasta()
    if not via:
        pytest.skip("sem a VIA normal em volta")
    r = json.loads(_rodar(sozinha, "via_mov.py", "ponte", "testar", VIA_PASTA=str(via)).stdout)
    assert [i["ok"] for i in r["itens"][:3]] == [True] * 3 and r["itens"][2]["item"] == "conta de verdade"
    r = json.loads(_rodar(sozinha, "via_mov.py", "ponte", "testar", VIA_PASTA=str(sozinha)).stdout)
    assert not r["itens"][0]["ok"] and str(sozinha) in r["itens"][0]["diz"]                    # endereço errado não cai em outra VIA calado


def test_via_de_versao_que_nao_combina_e_funcao_que_mudou(sozinha, tmp_path):
    def falsa(nome, versao, fluxo="def grid_points(width, height, step=1): pass\ndef pyramid(luma): pass\ndef track(pyr_a, pyr_b, pontos, initial=0): pass\n"):
        d = tmp_path / nome / "scripts" / "via"
        (d / "analyzers").mkdir(parents=True)
        (d / "__init__.py").write_text(f'__version__ = "{versao}"\n')
        (d / "analyzers" / "__init__.py").write_text("")
        (d / "core.py").write_text("def to_luma(rgb): pass\n")
        (d / "perspective.py").write_text("def solve(luma, spec, reach): pass\n")
        (d / "analyzers" / "optical_flow.py").write_text(fluxo)
        (d / "analyzers" / "registration.py").write_text("def _fit_homography(): pass\n")
        return str(tmp_path / nome)
    pergunta = ("-c", "import via_normal; print(via_normal.conferir())")
    r = _rodar(sozinha, *pergunta, VIA_PASTA=falsa("velha", "4.0.0")).stdout
    assert "4.0.0" in r and "5.14" in r
    r = _rodar(sozinha, *pergunta, VIA_PASTA=falsa("mudada", "5.99.0")).stdout
    assert "track agora recebe" in r and "_params não existe mais" in r and "to_luma" not in r


def test_funcoes_da_via_que_usamos_continuam_la():
    import via_normal
    if not via_normal.pasta():
        pytest.skip("sem a VIA normal em volta")
    assert via_normal.conferir() == []


def test_camera_torta_para_o_lado_volta_a_ficar_de_pe():
    pe = np.array([[0.1, -0.9, 0.0], [0.1, 0.0, 0.2], [0.4, 0.8, -0.1]])
    for graus, tombo in ((0, 20), (35, -15), (-25, 10)):
        visto = pe @ cl.nivelar(graus, tombo)                                 # a câmera vê a cena ao contrário da correção
        assert np.allclose(visto @ cl.nivelar(graus, tombo).T, pe)
    baixo = cl.nivelar(0, 20).T @ (0, 1, 0)                                    # o "para baixo" do mundo, na imagem
    assert np.isclose(np.degrees(np.arctan2(baixo[0], baixo[1])), 20)          # mesmo sinal do roll_deg da VIA


def test_ponte_le_camera_torta_e_chao_em_movimento():
    import ponte
    c = ponte.camera_de({"camera": {"state": "found", "looks_down_deg": 30.0, "roll_deg": 20.0}})
    assert c["usar"].startswith("extrair --inclinacao 30 --tombo 20 ")
    assert "--tombo" not in ponte.camera_de({"camera": {"state": "found", "looks_down_deg": 30.0}})["usar"]           # VIA 5.15: sem roll_deg
    assert "usar" not in ponte.camera_de({"camera": {"state": "found", "looks_down_deg": 84.0, "roll_deg": None}})
    chao = {"kind": "backdrop_layers", "state": "floor_in_depth", "floor": {"horizon_tilt_deg": 12.0, "looks_down_deg_by_field_of_view": {"60": 20.8}}}
    assert ponte.camera_de(chao)["graus"] is None and ponte.camera_de(chao)["tombo"] == -12.0
    assert ponte.camera_de({"kind": "backdrop_layers", "state": "flat_layers"})["graus"] is None


# ---------------------------------------------------------------- personagem 3D inteiro

@pytest.fixture(scope="module")
def corpo3():
    import corpo3d
    if not (MODELOS / "rig.game_engine.json").is_file():
        pytest.skip("sem a malha humana")
    return corpo3d.carregar(str(MODELOS))


def _clipes3():
    import via_mov
    b = via_mov.abrir_banco(None)
    return {"corpo": b["andar_normal"], "rosto": b["rosto_raiva"], "maos": b["mao_punho"]}


def _refazer(caminho, instante):
    """Lê o .glb como um programa qualquer leria: {parte: vértices na pose do quadro `instante`}."""
    import glb
    g, tab = glb.ler(caminho)
    locais = [(np.array(n.get("translation", (0, 0, 0)), float), np.eye(3)) for n in g["nodes"]]
    formas = {}
    a = g["animations"][0]
    for c in a["channels"]:
        s, no = a["samplers"][c["sampler"]], c["target"]["node"]
        x = tab(s["output"])
        k = min(instante, g["accessors"][s["input"]]["count"] - 1)
        if c["target"]["path"] == "rotation":
            locais[no] = (locais[no][0], glb.matriz(x[k]))
        elif c["target"]["path"] == "translation":
            locais[no] = (x[k].astype(float), locais[no][1])
        else:
            formas[no] = x.reshape(g["accessors"][s["input"]]["count"], -1)[k]
    mundo = {}

    def desce(i, T, R):
        t, r = locais[i]
        mundo[i] = (T + R @ t, R @ r)
        for f in g["nodes"][i].get("children", []):
            desce(f, *mundo[i])
    for i in g["scenes"][0]["nodes"]:
        desce(i, np.zeros(3), np.eye(3))
    inv = tab(g["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    sai = {}
    for i, n in enumerate(g["nodes"]):
        if "mesh" in n:
            p = g["meshes"][n["mesh"]]["primitives"][0]
            v = tab(p["attributes"]["POSITION"]).astype(float)
            for w, t in zip(formas.get(i, ()), p.get("targets", ())):
                v = v + w * tab(t["POSITION"])
            ossos, pesos = tab(p["attributes"]["JOINTS_0"]), tab(p["attributes"]["WEIGHTS_0"])
            assert np.allclose(pesos.sum(1), 1, atol=1e-5)
            x = np.zeros_like(v)
            for c in range(4):
                for b in np.unique(ossos[:, c]):
                    k = ossos[:, c] == b
                    T, R = mundo[g["skins"][0]["joints"][b]]
                    x[k] += pesos[k, c:c + 1] * ((v[k] @ inv[b, :3, :3].T + inv[b, :3, 3]) @ R.T + T)
            sai[n["name"]] = x
    return sai, g


def test_personagem_separado_e_junto_sao_o_mesmo(corpo3, tmp_path):
    import corpo3d
    k = _clipes3()
    corpo3d.gravar_glb(corpo3, tmp_path / "i.glb", clipes=k)
    le = corpo3d.instantes(k, 30)
    for q in (0, 9):
        junto, g = _refazer(tmp_path / "i.glb", q)
        certo = corpo3.deformar(corpo3d.juntar(k, le[q:q + 1])[0])
        for parte in corpo3d.PARTES:
            usa = np.unique(np.vstack([x for _, x in corpo3.pecas[parte]]))
            assert np.abs(junto[parte] - certo[usa]).max() < 2e-5                    # metros: o arquivo é o que se vê na prévia
            corpo3d.gravar_glb(corpo3, tmp_path / "p.glb", (parte,), k)
            so, h = _refazer(tmp_path / "p.glb", q)
            assert list(so) == [parte] and np.abs(so[parte] - junto[parte]).max() < 1e-6
            assert [n["name"] for n in h["nodes"][:len(corpo3d.OSSOS)]] == [n["name"] for n in g["nodes"][:len(corpo3d.OSSOS)]] == corpo3d.OSSOS


def test_partes_cobrem_a_malha_sem_repetir_e_a_emenda_encosta(corpo3):
    faces = {p: np.vstack([q for _, q in l]) for p, l in corpo3.pecas.items()}
    todas = np.sort(np.vstack(list(faces.values())), 1)
    assert len(np.unique(todas, axis=0)) == len(todas)
    for parte in ("rosto", "maos"):
        borda = np.intersect1d(faces["corpo"], faces[parte])
        assert len(borda) > 20
        if parte == "rosto":                                                          # a expressão não pode abrir a gola
            assert max(np.linalg.norm(d[borda], axis=1).max() for _, d in corpo3.formas) < 5e-4


def test_cada_parte_segue_o_seu_clipe(corpo3):
    import corpo3d
    k = _clipes3()
    t = np.array([0.1, 0.3])
    v = corpo3d.juntar(k, t)
    for (j, _), i in cl.COLUNA.items():
        dono = "rosto" if j.split("_")[0] in cl.ROSTO else "maos" if j.split("_")[0] in cl.MAOS else "corpo"
        if dono == "maos" and j[-1] not in cl.tem_mao(k["maos"]):
            continue
        assert np.allclose(v[:, i], cl.avaliar(k[dono], t)[:, i])
    so = corpo3d.juntar({"corpo": k["corpo"]}, t)
    assert np.allclose(so[:, cl.COLUNA["mao_d", "medio"]], corpo3d.RELAXADA["medio"])


def test_gesto_mais_comprido_que_o_passo_nao_e_cortado():
    import corpo3d
    passo = {"duracao_s": 1.4, "ciclo": True}
    assert corpo3d.duracao({"corpo": passo}) == 1.4
    assert corpo3d.duracao({"corpo": passo, "maos": {"duracao_s": 7.3, "ciclo": False}}) == pytest.approx(6 * 1.4)
    assert corpo3d.duracao({"corpo": passo, "rosto": None, "maos": {"duracao_s": 0.5, "ciclo": False}}) == 1.4
    assert corpo3d.duracao({"corpo": {"duracao_s": 1.0, "ciclo": False}, "maos": {"duracao_s": 2.0, "ciclo": True}}) == 2.0


def test_pose_zero_e_sentidos_do_personagem(corpo3):
    import corpo3d
    N, z = corpo3d.N, np.zeros(len(cl.CURVAS))

    def com(**k):
        v = z.copy()
        for n, x in k.items():
            v[cl.COLUNA[tuple(n.split("__"))]] = x
        return corpo3.posar(v)
    R, T = com()
    assert T[N["hand_r"], 0] < 0 < T[N["hand_l"], 0]                                   # a esquerda dele é +X
    assert abs(corpo3.deformar(z)[corpo3.sola, 1].min()) < 1e-9 and 1.5 < corpo3.altura < 1.9
    for s, x in (("r", 1), ("l", -1)):                                                 # palma para a coxa
        palma = R[N[f"hand_{s}"]] @ corpo3.eixos_da_mao[{"r": "d", "l": "e"}[s]][:, 2]
        assert palma @ (x, 0, 0) > 0.99
    assert com(braco_d__frente=90)[1][N["hand_r"], 2] > 0.4                              # +Z é a frente
    assert com(braco_e__abre=90)[1][N["hand_l"], 0] > 0.5
    assert com(joelho_d__dobra=90)[1][N["foot_r"], 2] < -0.3
    assert com(cabeca__gira=60)[0][N["head"]][0, 2] * com(cabeca__gira=-60)[0][N["head"]][0, 2] < 0
    R, _ = com(joelho_d__dobra=15)                                                       # dentro do limite do tornozelo, a sola fica plana
    assert abs((R[N["foot_r"]] @ (0, 0, 1))[1]) < 1e-9
    assert com(quadril__sobe=0.5)[1][N["pelvis"], 1] - T[N["pelvis"], 1] == pytest.approx(0.5 * corpo3.perna)


def test_comando_corpo3d_recusa_com_explicacao(corpo3, tmp_path):
    import via_mov
    for alvo, diz in ((["maos=andar_normal"], "não mexe nas mãos"), (["rosto=nada"], "não há clipe"), (["pe=andar_normal"], "use corpo="),
                      (["andar_normal", "corpo=correr"], "duas vezes")):
        with pytest.raises(SystemExit, match=diz):
            via_mov.main(["corpo3d", *alvo, "--saida", str(tmp_path), "--modelos", str(MODELOS)])
    p = via_mov.partes_do_pedido(["maos=mao_punho"], via_mov.abrir_banco(None))
    assert p["corpo"]["duracao_s"] == p["maos"]["duracao_s"] and not p["corpo"]["poses"][0].get("braco_d")


# ---------------------------------------------------------------- pernas de quem anda

def _filmar(clipe, virado, fps=30, dura=2.0, anda=1.0, comeco=0.0, ruido=0.0):
    """Pontos na imagem (720 × 1280, lente 0,72) do boneco andando: 0 = vem para a câmera, 90 = de lado, 180 = vai embora."""
    import minecraft as mc
    rng, px = np.random.default_rng(3), []
    a = np.radians(virado)
    for k in range(int(dura * fps)):
        t = k / fps
        r, d = cl.para_rotacoes(cl.avaliar(clipe, comeco + t)[0])
        P, p = mc.montar(r, d), np.zeros((33, 3))
        ponta = lambda o, q: P[o][1] + P[o][0] @ q
        for l, s, i in (("d", 1, 1), ("e", -1, 0)):
            p[11 + i], p[23 + i] = ponta("corpo", (s * 4, 10, 0)), ponta("corpo", (s * 2, 0, 0))
            p[25 + i] = ponta(f"coxa_{l}", (0, -6, 0))                                # o eixo do joelho do boneco fica na quina; aqui, no meio
            p[27 + i], p[31 + i] = ponta(f"canela_{l}", (0, -6, 2)), ponta(f"canela_{l}", (0, -6, -1))
            p[29 + i] = ponta(f"canela_{l}", (0, -6, 4))
            p[7 + i] = ponta("cabeca", (s * 3, 5, 0))
        p[0] = ponta("cabeca", (0, 5, -5))
        p *= 0.49 / 10                                                       # tronco do boneco = régua
        x, z = -p[:, 0] * np.cos(a) - p[:, 2] * np.sin(a), 4.0 + p[:, 2] * np.cos(a) - p[:, 0] * np.sin(a)
        x, z = x + anda * t * np.sin(a) - (1 if virado == 90 else 0), z - anda * t * np.cos(a) + (1.5 if virado == 180 else 1.5 * (virado == 0)) - 1.5 * (virado == 180)
        f = 0.72 * 1280
        px.append(np.stack((360 + f * x / z, 640 + f * (1.3 - p[:, 1]) / z), 1))
    return np.array(px) + rng.normal(0, ruido, (len(px), 33, 2))


@pytest.mark.parametrize("virado,vista", [(0, "de frente"), (180, "de costas"), (90, "de lado"), (45, "na diagonal")])
def test_ritmo_fase_e_avanco_de_quem_anda(virado, vista):
    """O clipe filmado é outro andar, com outras curvas: serve de resposta conhecida."""
    import marcha
    import via_mov
    andar = via_mov.abrir_banco(None)["andar_normal"]                          # 1,0 s por passada
    for comeco in (0.0, 0.35):
        m = marcha.achar(_filmar(andar, virado, comeco=comeco, ruido=1.0), 30, (720, 1280))
        assert m["vista"] == vista and m["periodo_s"] == pytest.approx(1.0, abs=0.04)
        assert m["avanco_m_s"] is None if virado == 45 else m["avanco_m_s"] == pytest.approx(1.0, abs=0.12)
        t = np.arange(60) / 30
        certo = cl.avaliar(andar, comeco + t)
        cru = np.zeros_like(certo)                                          # o pior caso: perna dura
        novo, avisos = marcha.aplicar(cru, {**m, "avanco_m_s": None}, 30)
        for l in "de":
            for c in ((f"joelho_{l}", "dobra"), (f"perna_{l}", "frente")):
                i = cl.COLUNA[c]
                assert np.abs(novo[:, i] - certo[:, i]).mean() < 0.75 * np.abs(cru[:, i] - certo[:, i]).mean()
                assert np.corrcoef(novo[:, i], certo[:, i])[0, 1] > (0.5 if virado == 180 else 0.75)          # a perna certa, na hora certa
        assert "NÃO são medida" in avisos[0]


def test_marcha_recusa_quem_nao_anda():
    import marcha
    import via_mov
    b = via_mov.abrir_banco(None)
    with pytest.raises(SystemExit, match="ritmo"):
        marcha.achar(_filmar(b["parado_respira"], 0, anda=0, ruido=1.0), 30, (720, 1280))
    with pytest.raises(SystemExit, match="passada inteira"):
        marcha.achar(_filmar(b["andar_normal"], 0, dura=0.7), 30, (720, 1280))
    assert marcha.avanco(_filmar(b["andar_normal"], 0, anda=0), 30, (720, 1280), "de frente") is None           # esteira: não inventa velocidade


def test_ciclo_da_marcha_tem_o_tamanho_da_passada():
    v = np.random.default_rng(1).normal(0, 1, (70, len(cl.CURVAS)))
    c, i = cl.fechar_ciclo(v, 30, quadros=34)
    assert len(c) == 34 and 0 <= i <= 33


def test_andar_medido_de_lado_acerta_mais_que_a_media():
    """A mesma pessoa filmada de lado calibra o vídeo de frente."""
    import marcha
    import via_mov
    andar = via_mov.abrir_banco(None)["andar_normal"]
    d = marcha.medir_andar(_filmar(andar, 90, dura=2.5, ruido=2.0), 30, (1280, 720))
    assert d["perna_vista"] == "direita" or d["perna_vista"] == "esquerda"
    f = np.arange(100) / 100
    certo = cl.avaliar(andar, f)
    q, j = certo[:, cl.COLUNA["perna_d", "frente"]], certo[:, cl.COLUNA["joelho_d", "dobra"]]
    erro = lambda jo, qu: min(np.abs(marcha.curva(jo, f + s) - j).mean() + np.abs(marcha.curva(qu, f + s) - q).mean() for s in f)
    assert erro(d["joelho"], d["quadril"]) < 6 and erro(d["joelho"], d["quadril"]) < 0.6 * erro(marcha.JOELHO, marcha.QUADRIL)
    frente = _filmar(andar, 0, dura=2.0, ruido=1.0)
    novo, avisos = marcha.aplicar(np.zeros((60, len(cl.CURVAS))), marcha.achar(frente, 30, (720, 1280)), 30, d)
    assert "própria pessoa" in avisos[0] and novo[:, cl.COLUNA["joelho_d", "dobra"]].max() > 40
    dois = marcha.juntar_andar([d, {**d, "joelho": [[p, y + 10] for p, y in d["joelho"]]}])
    assert dois["joelho"][3][1] == pytest.approx(d["joelho"][3][1] + 5, abs=0.11) and dois["discordam_graus"] == {"quadril": 0.0, "joelho": 5.0}
    lado = _filmar(andar, 90, dura=2.5, ruido=2.0)
    novo, avisos = marcha.aplicar(np.zeros((75, len(cl.CURVAS))), marcha.achar(lado, 30, (1280, 720)), 30, marcha.deste_video(lado, 30, (1280, 720)))
    v = cl.avaliar(andar, np.arange(75) / 30)
    assert "medidas neste vídeo" in avisos[0]
    for c in (("perna_d", "frente"), ("perna_e", "frente"), ("joelho_d", "dobra"), ("joelho_e", "dobra")):
        assert np.abs(novo[:, cl.COLUNA[c]] - v[:, cl.COLUNA[c]]).mean() < 7
    with pytest.raises(SystemExit, match="cruzar a tela"):
        marcha.medir_andar(frente, 30, (720, 1280))


# ---------------------------------------------------------------- acabamento de uma animação pronta

@pytest.fixture(scope="module")
def andando(corpo3, tmp_path_factory):
    import corpo3d
    import via_mov
    return corpo3d.gravar_glb(corpo3, tmp_path_factory.mktemp("glb") / "a.glb", ("maos",), {"corpo": via_mov.abrir_banco(None)["andar_normal"]})


def test_acabamento_le_a_mesma_pose_que_o_arquivo_tem(andando, corpo3):
    import acabamento
    import corpo3d
    import via_mov
    a = acabamento.Animacao(andando)
    k = {"corpo": via_mov.abrir_banco(None)["andar_normal"]}
    _, T = corpo3.posar(corpo3d.juntar(k, a.tempo[7:8])[0])
    assert a.ciclo and np.abs(a.mundo()[1][7, :len(corpo3d.OSSOS)] - T).max() < 2e-3


def test_pe_preso_desliza_menos_sem_mudar_osso_nem_virar_o_pe(andando):
    import acabamento
    antes = acabamento.Animacao(andando)
    a, recibo = acabamento.acabar(andando, None, "pe")
    e = recibo["escorrega_cm_por_apoio"]
    assert e["depois"] < 0.5 * e["antes"]
    (R0, P0), (R, P) = antes.mundo(), a.mundo()
    for l in "de":
        for x, y in (("coxa", "canela"), ("canela", "pe")):
            d = lambda p: np.linalg.norm(p[:, a.osso[f"{x}_{l}"]] - p[:, a.osso[f"{y}_{l}"]], axis=1)
            assert np.allclose(d(P), d(P0), atol=1e-6)
        assert np.abs(np.abs((R[:, a.osso[f"pe_{l}"]] * R0[:, a.osso[f"pe_{l}"]]).sum(-1)) - 1).max() < 1e-6
    assert np.allclose(P[:, a.osso["cabeca"]], P0[:, a.osso["cabeca"]], atol=1e-9)                # só as pernas
    assert np.allclose(P[0], P[-1], atol=2e-3)                                                    # o ciclo continua fechando


def test_contra_rotacao_completa_ate_o_alvo_e_nao_dobra(andando, tmp_path):
    import acabamento
    a = acabamento.Animacao(andando)
    assert "agora 9°" in acabamento.contra(a, 9.0)
    assert "já gira" in acabamento.contra(a, 9.0)
    _, P = a.mundo()
    x, _ = acabamento.ritmo(a, P)
    k = int(x.argmax())                                                                           # pé esquerdo à frente: ombro direito à frente
    frente, _ = a.frente(P)
    assert (P[k, a.osso["braco_d"]] - P[k, a.osso["braco_e"]]) @ frente > 0


def test_acabamento_guarda_a_animacao_original(andando, tmp_path):
    import acabamento
    import glb
    a, _ = acabamento.acabar(andando, None, "contra=9,inclina,atraso,antecipa,pe")
    destino, nome = acabamento.gravar(a, tmp_path / "b.glb")
    g0, t0 = glb.ler(andando)
    g, t = glb.ler(destino)
    assert g["animations"][0] == g0["animations"][0] and g["nodes"] == g0["nodes"] and g["meshes"] == g0["meshes"]
    assert all(np.array_equal(t(i), t0(i)) for i in range(len(g0["accessors"])))
    b = acabamento.Animacao(destino, nome)
    assert np.abs(b.mundo()[1] - a.mundo()[1]).max() < 1e-5


def test_acabamento_recusa_com_explicacao(andando, tmp_path):
    import acabamento
    (tmp_path / "x.glb").write_bytes(b"nada")
    for f, kw, diz in ((tmp_path / "x.glb", {}, "não consegui ler"), (andando, {"nome": "correr"}, "existem"), (andando, {"efeitos": "voar"}, "não existe"),
                       (andando, {"efeitos": "contra=90"}, "vai de 0")):
        with pytest.raises(SystemExit, match=diz):
            acabamento.acabar(f, **kw)


def test_tornozelo_segue_a_sola_pedida_e_os_dedos_ficam_no_chao(corpo3):
    """Calcanhar que bate e ponta que empurra: o ângulo da sola no boneco é o da curva."""
    import corpo3d
    import marcha
    N, F = corpo3d.N, 40
    m = {"periodo_s": F / 30, "fase0": 0.0, "explica": 1.0, "vista": "de frente", "avanco_m_s": marcha.PASSO_M * 2 * 30 / F}
    v, _ = marcha.aplicar(np.zeros((F, len(cl.CURVAS))), m, 30)
    quer, tem, ponta = marcha.curva(marcha.PE, np.arange(F) / F), [], []
    for x in v:
        R, _ = corpo3.posar(x)
        graus = lambda o: np.degrees(np.arctan2(*(R[N[o]] @ (0, 0, 1))[[1, 2]]))
        tem.append(graus("foot_r"))
        ponta.append(graus("ball_r"))
    assert np.abs(np.array(tem) - quer).max() < 2
    k = int(0.56 * F)                                                     # empurrando: calcanhar bem alto, dedos quase planos
    assert tem[k] < -40 and ponta[k] > tem[k] + 30
    z = np.zeros(len(cl.CURVAS))                                            # quem não mexe no pé continua como era
    R, _ = corpo3.posar(z)
    assert np.allclose(R[N["foot_r"]], R[N["ball_r"]])


def test_sola_medida_de_lado():
    import marcha
    t, px = np.arange(75) / 30, np.zeros((75, 33, 2))
    fase = t / 1.0
    q, j, s = (np.radians(marcha.curva(c, fase)) for c in (marcha.QUADRIL, marcha.JOELHO, marcha.PE))
    q2, j2 = (np.radians(marcha.curva(c, fase + 0.5)) for c in (marcha.QUADRIL, marcha.JOELHO))
    px[:, :, 0], px[:, :, 1] = 200 + 60 * t[:, None], 100
    px[:, 0, 0] += 10
    px[:, [23, 24], 1] = 200
    for i, a, b in ((1, q, j), (0, q2, j2)):
        px[:, 25 + i] = px[:, 23 + i] + 80 * np.stack((np.sin(a), np.cos(a)), 1)
        px[:, 27 + i] = px[:, 25 + i] + 80 * np.stack((np.sin(a - b), np.cos(a - b)), 1)
        px[:, 29 + i] = px[:, 27 + i] + (-5, 10)
        px[:, 31 + i] = px[:, 29 + i] + 40 * np.stack((np.cos(s), -np.sin(s)), 1)
    d = marcha.medir_andar(px, 30, (1280, 720))
    f = np.array([p for p, _ in d["pe"]]) / 100
    assert d["perna_vista"] == "direita" and np.abs(np.array([y for _, y in d["pe"]]) - marcha.curva(marcha.PE, f)).mean() < 5


def test_pulo_de_lado_mede_perna_altura_e_tempo_no_ar():
    import marcha
    import via_mov
    F, t = 60, np.arange(60) / 30
    v = np.zeros((F, len(cl.CURVAS)))
    dobra = 70 * np.exp(-((t - 0.5) / 0.15) ** 2) + 55 * np.exp(-((t - 1.35) / 0.15) ** 2)
    alto = np.clip(0.25 - 4.905 * (t - 0.95) ** 2, 0, None)                         # 25 cm: no ar por 0,45 s
    for l in "de":
        v[:, cl.COLUNA[f"perna_{l}", "frente"]], v[:, cl.COLUNA[f"joelho_{l}", "dobra"]] = dobra / 2, dobra
    v[:, cl.COLUNA["quadril", "sobe"]] = alto / marcha.PERNA_M
    k = {"ciclo": False, "duracao_s": t[-1], "poses": [{"t": float(x), **{j: {a: float(v[i, cl.COLUNA[j, a]])} for j, a in
         (("perna_d", "frente"), ("perna_e", "frente"), ("joelho_d", "dobra"), ("joelho_e", "dobra"), ("quadril", "sobe"))}} for i, x in enumerate(t)]}
    px = _filmar(k, 90, anda=0.0, ruido=1.0)
    m, avisos = marcha.de_lado(px, 30)
    for l in "de":
        assert np.abs(m[f"joelho_{l}", "dobra"] - dobra).mean() < 4 and np.abs(m[f"perna_{l}", "frente"] - dobra / 2).mean() < 3
    voo = m["quadril", "sobe"] * marcha.PERNA_M
    assert voo.max() == pytest.approx(0.25, abs=0.05) and (voo > 0).sum() / 30 == pytest.approx(0.45, abs=0.12)
    assert any("no ar" in a for a in avisos)
    parado = marcha.de_lado(_filmar(via_mov.abrir_banco(None)["parado_respira"], 90, anda=0.0, ruido=2.0), 30)[0]
    assert parado["quadril", "sobe"].max() == 0                                       # tremor não vira pulo
    with pytest.raises(SystemExit, match="perfil"):
        marcha.de_lado(_filmar(k, 0, anda=0.0), 30)


# ---------------------------------------------------------------- palco: chão e gravidade

def _pulo(altura=0.25, g=9.81, fps=60):
    """Clipe de um pulo reto: agacha, sobe `altura` metros caindo a `g`, amortece."""
    import marcha
    voo = 2 * np.sqrt(2 * altura / g)
    dura = 1.0 + voo + 0.8
    t = np.arange(int(dura * fps) + 1) / fps
    v = np.zeros((len(t), len(cl.CURVAS)))
    dobra = 70 * np.exp(-((t - 0.6) / 0.14) ** 2) + 60 * np.exp(-((t - 1.0 - voo - 0.25) / 0.12) ** 2)
    for l in "de":
        v[:, cl.COLUNA[f"perna_{l}", "frente"]], v[:, cl.COLUNA[f"joelho_{l}", "dobra"]] = dobra / 2, dobra
    v[:, cl.COLUNA["quadril", "sobe"]] = np.clip(g / 2 * (t - 1.0) * (1.0 + voo - t), 0, None) / marcha.PERNA_M
    poses, _ = cl.poses_chave(v, fps, False, tolerancia=1.0, por_segundo=60)
    poses = [p for p in poses if p["t"] <= t[-1]]
    return {"formato": cl.FORMATO, "nome": "p", "descricao": "x", "serve_para": ["x"], "ciclo": False, "duracao_s": round(float(t[-1]), 3), "poses": poses}, voo


def test_palco_ve_contato_voo_e_gravidade(corpo3):
    import palco
    k, voo = _pulo()
    f = palco.Cena.de_clipes(corpo3, {"corpo": k}, 60).fisica()
    assert len(f["voos"]) == 1 and f["problemas"] == [] and f["afunda_cm"] < 1
    assert f["voos"][0]["dura_s"] == pytest.approx(voo, abs=0.06) and f["voos"][0]["queda_m_s2"] == pytest.approx(9.81, abs=1.5)               # as pernas ainda esticam no começo do voo
    lua, _ = _pulo(g=3.0)
    f = palco.Cena.de_clipes(corpo3, {"corpo": lua}, 60).fisica()
    assert "flutua" in f["voos"][0]["parece"] and len(f["problemas"]) == 1
    parado = {**k, "duracao_s": 1.0, "poses": [{"t": 0}]}
    assert palco.Cena.de_clipes(corpo3, {"corpo": parado}, 30).fisica()["toca_o_chao"] == "100%"


def test_palco_acusa_pe_dentro_do_chao(corpo3):
    import palco
    R, T = corpo3.posar(np.zeros(len(cl.CURVAS)))
    f = palco.Cena(corpo3, [(R, T - (0, 0.05, 0))] * 10, 30).fisica()
    assert f["afunda_cm"] == pytest.approx(5, abs=0.1) and "entra" in f["problemas"][0]
    im = np.asarray(palco.Cena(corpo3, [(R, T)] * 3, 30).quadro(0, tamanho=(240, 240)))
    assert im.std() > 20                                                              # há cena desenhada


def test_assentar_corrige_a_queda_sem_mexer_nos_angulos(corpo3):
    import palco
    lua, voo = _pulo(g=3.0)
    igual, feito = palco.assentar(corpo3, lua)                                         # longe demais: pode ser estilo, não mexe sozinho
    assert any("continua errado" in x for x in feito)
    certo, _ = palco.assentar(corpo3, lua, forcar=True)
    f = palco.Cena.de_clipes(corpo3, {"corpo": certo}, 60).fisica()
    assert f["voos"][0]["queda_m_s2"] == pytest.approx(9.81, abs=1.2) and f["voos"][0]["dura_s"] == pytest.approx(voo, abs=0.1)
    t = np.linspace(0, lua["duracao_s"], 40)
    i = cl.COLUNA["joelho_d", "dobra"]
    assert np.abs(cl.avaliar(certo, t)[:, i] - cl.avaliar(lua, t)[:, i]).max() < 7        # a folga das poses-chave


def test_gravidade_acha_o_voo_mesmo_com_o_pe_mal_visto():
    import marcha
    t = np.arange(90) / 60
    y = np.zeros(90)
    y[30:57] = -400 * 9.81 / 2 * (t[30:57] - t[29]) * (t[57] - t[30:57])
    w = marcha.no_ar(y + np.random.default_rng(0).normal(0, 0.8, 90), np.arange(33, 70), 60, 400)
    assert abs(w[0] - 29) <= 3 and abs(w[-1] - 57) <= 3
    assert marcha.no_ar(y * 0.4, np.arange(30, 57), 60, 400) is None                     # câmera lenta não passa


def test_nenhum_modulo_do_laboratorio_esconde_outro():
    """Dois arquivos com o mesmo nome em pastas diferentes: o Python abre um e o outro some calado."""
    nomes = [f.stem for d in (AQUI, AQUI / "legado") for f in d.glob("*.py")]
    assert sorted(nomes) == sorted(set(nomes))


# ---------------------------------------------------------------- cabeça rígida e técnicas de pulo

def _cabeca_filmada(virar, erguer, tombar, ruido=1.0, escala=400.0):
    import cabeca as cb
    R = cb.girar(virar, erguer, tombar)
    px = np.zeros((len(R), 33, 2))
    px[:, :11] = escala * np.einsum("nij,kj->nki", R[:, :2], cb.FORMA) + (640, 300)
    return R, px + np.random.default_rng(0).normal(0, ruido, px.shape)


def test_cabeca_de_perfil_sai_pelas_orelhas():
    import cabeca as cb
    t = np.linspace(0, 1, 30)
    R, px = _cabeca_filmada(60 + 60 * t, 20 * np.sin(6 * t), 0 * t)                      # passa do perfil até ver a nuca
    k, tem, escala, _ = cb.encaixar(px[:, :11], np.ones((30, 11)))
    erro = np.degrees(np.arccos(np.clip((cb.olhar(R)[k] * cb.olhar(tem)).sum(1), -1, 1)))
    assert len(k) == 30 and np.median(erro) < 6 and erro.max() < 20 and escala == pytest.approx(400, rel=0.15)
    w = np.ones((30, 11))
    w[:, 8] = 0                                                                          # a orelha direita escondida
    escondida = cb.pontos(tem, px, w, escala)[:, 8]
    certa = 400 * np.einsum("nij,j->ni", R[:, :2], cb.FORMA[8]) + (640, 300)
    assert np.median(np.linalg.norm(escondida - certa, axis=1)) < 0.02 * 400              # 2 cm


def test_cabeca_fora_do_quadro_e_dita_e_nao_medida():
    import cabeca as cb
    t = np.linspace(0, 1, 30)
    _, px = _cabeca_filmada(80 + 10 * t, 0 * t, 0 * t)
    px[10:20, :, 1] -= 2000
    R, como, rel = cb.pelo_video(px, (1280, 720), np.repeat(cb.girar(90, 0, 0)[None], 30, 0))
    assert not como[10:20].any() and como[:10].all() and como[20:].all() and rel["fora_do_quadro"] == pytest.approx(1 / 3, abs=0.01)
    meio = np.degrees(np.arccos(np.clip((cb.olhar(R)[9:20] * cb.olhar(R)[10:21]).sum(1), -1, 1)))
    assert meio.max() < 8 and np.isfinite(R).all()                                        # sem salto no trecho completado
    px[:, :, 1] -= 5000
    assert cb.pelo_video(px, (1280, 720), np.repeat(np.eye(3)[None], 30, 0)) is None


def test_tecnicas_de_pulo_dobram_o_joelho_sem_afundar_nem_soltar_o_pe(corpo3, tmp_path):
    import acabamento as ac
    import corpo3d as c3
    import palco
    k, voo = _pulo()
    f = c3.gravar_glb(corpo3, tmp_path / "p.glb", clipes={"corpo": k}, fps=60)
    def faz(efeitos):
        a, recibo = ac.acabar(f, None, efeitos)
        _, nome = ac.gravar(a, tmp_path / "s.glb")
        cena = palco.de_glb(corpo3, tmp_path / "s.glb", nome)
        return cena, cena.fisica(), recibo["efeitos"]
    antes, fa, _ = faz("pe")
    cena, f2, feito = faz("preparo,pouso,pe")
    q = lambda c: c.T[:, c3.N["pelvis"], 1]
    sai = fa["voos"][0]["de_s"]
    n = int(sai * cena.fps)
    assert "1 pulo" in feito["pouso"] and q(cena)[:n].min() < q(antes)[:n].min() - 0.02
    assert q(cena)[n + int(voo * cena.fps):].min() < q(antes)[n + int(voo * cena.fps):].min() - 0.02
    assert f2["problemas"] == [] and f2["afunda_cm"] < 1 and f2["pe_apoiado_desliza_cm_s"] < 1.5
    cena, f3, feito = faz("pairar,pe")
    assert f3["voos"][0]["dura_s"] > fa["voos"][0]["dura_s"] + 0.05 and "de propósito" in feito["pairar"] and "flutua" in f3["voos"][0]["parece"]
    parado = {**k, "duracao_s": 1.0, "poses": [{"t": 0}, {"t": 0.5, "braco_d": {"frente": 60}}]}
    f = c3.gravar_glb(corpo3, tmp_path / "p.glb", clipes={"corpo": parado}, fps=60)
    assert "nenhum pulo" in faz("pouso")[2]["pouso"]


def test_rede_corrige_a_cabeca_so_quando_os_recortes_concordam():
    import cabeca as cb
    t = np.linspace(0, 1, 60)
    erguer, virar = 25 * np.sin(5 * t), 30 + 60 * t                                      # começa de rosto à vista e termina de perfil
    R = cb.girar(virar, erguer, 0 * t)
    visto = cb.girar(virar, 0.65 * erguer - 8, 0 * t)                                    # o que os pontos fazem: encolhem e têm outro "reto"
    px = np.zeros((60, 33, 2))
    px[:, :11] = 400 * np.einsum("nij,kj->nki", visto[:, :2], cb.FORMA) + (640, 300)
    peito = np.repeat(cb.girar(60, 0, 0)[None], 60, 0)
    nariz = lambda A: np.degrees(np.arccos(np.clip((cb.olhar(A) * cb.olhar(R)).sum(1), -1, 1)))
    so_orelhas, _, rel = cb.pelo_video(px, (1280, 720), peito)
    assert not rel["tem_reto"]
    duvida = np.where(t < 0.5, 3.0, 30.0)
    rede = np.where((t < 0.5)[:, None, None], R, cb.girar(0 * t - 120, 0 * t, 0 * t))    # na segunda metade a rede diz bobagem
    junto, como, rel = cb.pelo_video(px, (1280, 720), peito, rede=(rede, duvida))
    assert rel["tem_reto"] and (como == 2).sum() >= 25 and not (como[t >= 0.5] == 2).any()
    assert np.median(nariz(junto)) < 4 and nariz(junto)[t >= 0.6].max() < nariz(so_orelhas)[t >= 0.6].max() / 2
    mentira, como, _ = cb.pelo_video(px, (1280, 720), peito, rede=(rede, 0 * t + 3))     # confiante e errada: longe das orelhas não vale
    assert not (como[t >= 0.5] == 2).any()


def test_angulos_da_rede_no_combinado_da_cabeca():
    import cabeca as cb
    import rede_cabeca as rc
    z = np.zeros(1)
    assert np.allclose(rc.matriz(z, z, z), np.eye(3))
    assert cb.olhar(rc.matriz(z, z + 20, z))[0, 1] < -0.3                                # queixo para cima = nariz sobe na imagem
    assert cb.olhar(rc.matriz(z + 30, z, z))[0, 0] < -0.4                                # como os autores desenham o eixo do nariz
    R, duvida = rc.media(np.stack([rc.matriz(z + a, z, z) for a in (10, 20, 30)]))
    assert np.allclose(R, rc.matriz(z + 20, z, z), atol=1e-6) and 5 < duvida[0] < 11


@pytest.mark.skipif(not (AQUI / "modelos" / "whenet.onnx").is_file(), reason="sem whenet.onnx")
def test_rede_de_verdade_ve_a_cabeca_do_personagem(corpo3):
    import prova_de_cabeca as pc
    import rede_cabeca as rc
    import corpo3d as c3
    v = pc.movimento(2)[[10, 40, 70]]
    q = [pc._quadro((str(AQUI / "modelos"), x, 0, True)) for x in v]
    meio = [T[c3.N["head"]] + R[c3.N["head"]] @ (0, 0.03, 0.05) for R, T in map(corpo3.posar, v)]           # entre as orelhas, um pouco à frente
    centro = np.array([(p[0], 1 - p[1]) for p in meio]) / [[(pc.LONGE - p[2]) / pc.LONGE] for p in meio] * pc.PX_M + (pc.W / 2, pc.H / 2)
    R, duvida = rc.Rede(AQUI / "modelos").video(q, centro, pc.PX_M)
    e = pc.erro(R, pc.verdade(corpo3, v, 0))
    assert np.median(e) < 15 and (duvida < 7).any() and e[duvida < 7].max() < 20
    _, perdido = rc.Rede(AQUI / "modelos").video(q, centro - (17, 25), pc.PX_M)                # recorte fora do lugar: ela tem de desconfiar
    assert np.median(perdido) > np.median(duvida)


# ---------------------------------------------------------------- roupa larga e luz ruim

def _pessoa_andando(quadros=90, fps=30.0, periodo=1.0, desvio=0.0):
    """(F, 33, 2): alguém andando de lado, com as pernas das curvas comuns; `desvio` = pé direito sempre mais à frente na tela, em pixels."""
    import marcha
    t, px = np.arange(quadros) / fps, np.zeros((quadros, 33, 2))
    px[:, [11, 12]], px[:, [23, 24]] = (0, -100), (0, 0)
    px[:, 0], px[:, [7, 8]] = (20, -140), (0, -140)
    for i, f in ((1, t / periodo), (0, t / periodo + 0.5)):
        h = np.radians(marcha.curva(marcha.QUADRIL, f))
        j = np.radians(marcha.curva(marcha.JOELHO, f))
        px[:, 25 + i] = np.column_stack((np.sin(h), np.cos(h))) * 85 + (desvio * i, 0)
        px[:, 27 + i] = px[:, 25 + i] + np.column_stack((np.sin(h - j), np.cos(h - j))) * 85
        px[:, 29 + i], px[:, 31 + i] = px[:, 27 + i] + (-8, 5), px[:, 27 + i] + (15, 8)
    return px + (0, 300) + np.random.default_rng(4).normal(0, 1.5, px.shape)


def _trocar_pernas(px, quais):
    import marcha
    px = px.copy()
    px[np.ix_(quais, marcha.DIREITA + marcha.ESQUERDA)] = px[np.ix_(quais, marcha.ESQUERDA + marcha.DIREITA)]
    return px


def _rastreio_de(px):
    return [dict(pontos=x.copy(), mundo=np.column_stack((x, np.zeros(33))), visivel=np.ones(33), dentro=np.ones(33, bool), bom=True) for x in px]


def test_pernas_trocadas_voltam_pelo_caminho_que_vinham_fazendo():
    import capturar
    px = _pessoa_andando()
    quais = np.random.default_rng(1).choice(90, 18, replace=False)
    r, troca = capturar.destrocar_pernas(_rastreio_de(_trocar_pernas(px, quais)))
    sobrou = (np.linalg.norm(np.array([x["pontos"] for x in r])[:, 27:29] - px[:, 27:29], axis=2).max(1) > 20).sum()
    assert sobrou <= 2 and abs(int(troca.sum()) - 18) <= 4
    assert np.allclose([x["mundo"][28, 0] for x in r], [x["pontos"][28, 0] for x in r])          # o 3D troca junto
    assert not capturar.destrocar_pernas(_rastreio_de(px))[1].any()                            # vídeo bom: não mexe
    assert capturar.destrocar_pernas(_rastreio_de(px[:3]))[1].sum() == 0


def test_ritmo_arruma_um_passo_inteiro_trocado_e_nao_inventa_outro():
    import marcha
    px = _pessoa_andando()
    passo = _trocar_pernas(px, np.arange(33, 50))                                                      # isto a continuidade não vê
    with pytest.raises(SystemExit):
        marcha.achar(_trocar_pernas(px, np.arange(0, 90, 2)), 30.0)                                    # metade trocada: não dá para saber, recusa
    m = marcha.achar(passo, 30.0)
    assert m["periodo_s"] == pytest.approx(1.0, abs=0.04) and m["explica"] > 0.9 and 0.08 < m["trocadas"] < 0.25
    torto = _pessoa_andando(desvio=-45)                                                                # na diagonal um pé fica sempre à frente na tela
    m = marcha.achar(torto, 30.0)
    assert m["trocadas"] == 0 and m["periodo_s"] == pytest.approx(1.0, abs=0.04)


@pytest.mark.parametrize("tipo", ["larga", "manto"])
def test_roupa_cobre_sem_mover_o_corpo(corpo3, tipo):
    import corpo3d as c3
    import vestir
    v = np.zeros(len(cl.CURVAS))
    v[cl.COLUNA["perna_d", "frente"]], v[cl.COLUNA["joelho_d", "dobra"]] = 25, 40
    p, extra, cor, cor_extra = vestir.vestir(corpo3, v, v, tipo)
    nu = corpo3.deformar(v)
    soma = corpo3.pesos[:, [c3.N[n] for n in ("hand_l", "hand_r", "head", "foot_l", "foot_r")]].sum(1) > 0.99
    assert np.allclose(p[:len(nu)][soma], nu[soma])                                             # mão, rosto e pé ficam onde estavam
    solto = np.linalg.norm(p[:len(nu)] - nu, axis=1)
    assert 0.04 < solto.max() < 0.12 and len(cor) == len(corpo3.pecas["corpo"][0][1]) and len(cor_extra) == len(extra)
    assert (len(extra) > 0) == (tipo == "manto")


def test_luz_ruim_escurece_e_suja():
    import vestir
    im = np.full((120, 200, 3), 140, np.uint8)
    im[40:80, 80:120] = (200, 120, 90)
    assert vestir.iluminar_mal(im, "escura", 0).mean() < 45
    contra = vestir.iluminar_mal(im, "contraluz", 0)
    assert contra[45:75, 85:115].mean() < 0.4 * contra[20:35, 90:110].mean()


def test_clipe_avisa_quando_as_pernas_vieram_trocadas(tmp_path):
    F = 30
    base = {}
    m = np.zeros((33, 3))
    m[[11, 13, 15]], m[[12, 14, 16]] = ((0.18, -0.5, 0), (0.2, -0.25, 0), (0.2, 0, 0)), ((-0.18, -0.5, 0), (-0.2, -0.25, 0), (-0.2, 0, 0))
    m[[23, 25, 27, 29, 31]] = (0.1, 0, 0), (0.1, 0.42, 0), (0.1, 0.84, 0), (0.1, 0.88, 0.04), (0.1, 0.88, -0.12)
    m[[24, 26, 28, 30, 32]] = m[[23, 25, 27, 29, 31]] * (-1, 1, 1)
    m[0], m[7], m[8] = (0, -0.68, -0.1), (0.07, -0.7, 0), (-0.07, -0.7, 0)
    base["pontos33"] = np.repeat(m[None], F, 0)
    for quanto, tem in ((0.2, True), (0.0, False)):
        np.savez(tmp_path / "c.npz", **base, pesos=np.ones((F, 33)), fps=30.0, pernas_trocadas=np.arange(F) < quanto * F)
        k = cl.de_captura(np.load(tmp_path / "c.npz"), "x", "x", ["x"], desviar=False)[0]
        assert any("lado trocado" in a for a in k.get("avisos", [])) == tem


# ---------------------------------------------------------------- braços com corpo (membros.py)

def _bracos_filmados(curvas, virado, ruido=0.01, fundo=0.25):
    """(px, pesos, peito, 3D do modelo): braços conhecidos projetados, e um 3D cuja profundidade é quase só chute."""
    import membros
    import minecraft as mc
    r, F = np.random.default_rng(3), len(curvas["d"])
    peito = np.repeat(mc.de_euler((0, virado, 0))[None], F, 0)
    m = np.zeros((F, 33, 3))                                                                  # eixo do boneco: y para cima
    m[:, 11], m[:, 12], m[:, 23], m[:, 24] = (-0.35, 1, 0), (0.35, 1, 0), (-0.2, 0, 0), (0.2, 0, 0)
    m = np.einsum("fij,fkj->fki", peito, m)
    for l, i, lado in (("e", 0, -1), ("d", 1, 1)):
        u, v = membros._direcoes(curvas[l], lado)
        m[:, 13 + i] = m[:, 11 + i] + np.einsum("fij,fj->fi", peito, u) * membros.BRACO.comum[0]
        m[:, 15 + i] = m[:, 13 + i] + np.einsum("fij,fj->fi", peito, v) * membros.BRACO.comum[1]
    camera = m * (-1, -1, 1)
    px = camera[:, :, :2] * 200 + 400 + r.normal(0, ruido * 200, (F, 33, 2))
    modelo = camera.copy()
    modelo[:, 13:17, 2] += fundo * np.sin(np.arange(F) / 3)[:, None] + r.normal(0, 0.05, (F, 4))
    return px, np.ones((F, 33)), peito, modelo


def _erro_do_braco(a, b, lado):
    import membros
    u, v = membros._direcoes(a, lado), membros._direcoes(b, lado)
    return np.mean([np.degrees(np.arccos(np.clip((x * y).sum(-1), -1, 1))).mean() for x, y in zip(u, v)])


@pytest.mark.parametrize("virado,teto", [(90, 7), (45, 9)])
def test_braco_com_corpo_ignora_a_profundidade_inventada(virado, teto):
    import membros
    t = np.arange(60) / 30
    c = {l: np.column_stack((22 * np.sin(2 * np.pi * t + f), 7 + 0 * t, 0 * t, 20 + 6 * np.sin(2 * np.pi * t + f))) for l, f in (("d", 0), ("e", np.pi))}
    px, w, peito, m = _bracos_filmados(c, virado)
    x, _, ossos = membros.medir(px, w, peito, m, 30.0)
    assert _erro_do_braco(x["d"], c["d"], 1) < teto and _erro_do_braco(x["e"], c["e"], -1) < teto
    assert ossos == pytest.approx(membros.BRACO.comum, rel=0.08)


def test_braco_erguido_nao_e_puxado_para_baixo():
    import membros
    t = np.arange(60) / 30
    alto = np.column_stack((90 + 50 * np.sin(2 * np.pi * t), 8 + 0 * t, 0 * t, 25 + 0 * t))
    px, w, peito, m = _bracos_filmados({"d": alto, "e": alto}, 90)
    x = membros.medir(px, w, peito, m, 30.0)[0]["d"]
    assert _erro_do_braco(x, alto, 1) < 10 and x[:, 0].max() > 125
    assert (x >= membros.BRACO.limite[:, 0] - 4).all() and (x <= membros.BRACO.limite[:, 1] + 4).all()


def test_direcoes_do_braco_sao_as_do_clipe():
    import membros
    import minecraft as mc
    x = np.array([35.0, 20, -15, 50])
    for l, lado in (("d", 1), ("e", -1)):
        v = np.zeros(len(cl.CURVAS))
        for a, y in zip(("frente", "abre", "gira"), x):
            v[cl.COLUNA[f"braco_{l}", a]] = y
        v[cl.COLUNA[f"cotovelo_{l}", "dobra"]] = x[3]
        r = cl.para_rotacoes(v)[0]
        u, w = membros._direcoes(x, lado)
        assert np.allclose(u, r[f"braco_{l}"] @ (0, -1, 0)) and np.allclose(w, r[f"antebraco_{l}"] @ (0, -1, 0))


def _pernas_filmadas(curvas, virado, fundo=0.25):
    """(px, 3D do modelo): agachamento conhecido, com a profundidade do modelo quase só chute."""
    import membros
    import minecraft as mc
    r, F, P = np.random.default_rng(5), len(curvas["d"]), membros.PERNA
    bacia, m = mc.de_euler((0, virado, 0)), np.zeros((F, 33, 3))
    m[:, 11], m[:, 12], m[:, 23], m[:, 24] = (-0.35, 1, 0), (0.35, 1, 0), (-0.2, 0, 0), (0.2, 0, 0)
    for l, i, lado in (("e", 0, -1), ("d", 1, 1)):
        u, v = membros._direcoes(curvas[l], lado, P.dobra)
        m[:, 25 + i] = m[:, 23 + i] + u * P.comum[0]
        m[:, 27 + i] = m[:, 25 + i] + v * P.comum[1]
    m[:, 29:31] = m[:, 31:33] = m[:, 27:29]
    camera = np.einsum("ij,fkj->fki", bacia, m) * (-1, -1, 1)
    modelo = camera.copy()
    modelo[:, 25:29, 2] += fundo * np.sin(np.arange(F) / 3)[:, None] + r.normal(0, 0.05, (F, 4))
    return camera[:, :, :2] * 200 + 400 + r.normal(0, 2, (F, 33, 2)), modelo, np.repeat(bacia[None], F, 0)


@pytest.mark.parametrize("virado", [90, 45])
def test_perna_com_corpo_ignora_a_profundidade_inventada(virado):
    import membros
    t, P = np.arange(60) / 30, membros.PERNA
    b = (1 - np.cos(np.pi * t)) / 2
    c = np.column_stack((80 * b, 8 + 0 * t, 0 * t, 110 * b))
    px, m, bacia = _pernas_filmadas({"d": c, "e": c}, virado)
    x, _, ossos = membros.medir(px, np.ones((60, 33)), bacia, m, 30.0, None, P)
    assert ossos == pytest.approx(P.comum, rel=0.1)
    for l, lado in (("d", 1), ("e", -1)):
        erro = [np.degrees(np.arccos(np.clip((u * v).sum(-1), -1, 1))).mean()
                for u, v in zip(membros._direcoes(x[l], lado, P.dobra), membros._direcoes(c, lado, P.dobra))]
        assert max(erro) < 10, (l, erro)
        assert x[l][:, 3].max() > 95 and x[l][:, 3].min() > -5                                # agacha de verdade e o joelho não dobra para a frente


def test_direcoes_da_perna_sao_as_do_clipe():
    import membros
    x = np.array([40.0, 15, 10, 60])
    for l, lado in (("d", 1), ("e", -1)):
        v = np.zeros(len(cl.CURVAS))
        for a, y in zip(("frente", "abre", "gira"), x):
            v[cl.COLUNA[f"perna_{l}", a]] = y
        v[cl.COLUNA[f"joelho_{l}", "dobra"]] = x[3]
        r = cl.para_rotacoes(v)[0]
        u, w = membros._direcoes(x, lado, membros.PERNA.dobra)
        assert np.allclose(u, r[f"coxa_{l}"] @ (0, -1, 0)) and np.allclose(w, r[f"canela_{l}"] @ (0, -1, 0))


@pytest.mark.parametrize("meia_volta", [False, True])
def test_perna_medida_entra_no_clipe_menos_em_quem_da_meia_volta(meia_volta, tmp_path, monkeypatch):
    import membros
    t, pedidas, medir = np.arange(60) / 30, [], membros.medir
    c = np.column_stack((60 * np.sin(np.pi * t) ** 2, 8 + 0 * t, 0 * t, 90 * np.sin(np.pi * t) ** 2))
    px, m, _ = _pernas_filmadas({"d": c, "e": c}, 90)
    for a, b in ((13, 11), (14, 12), (15, 11), (16, 12)):
        px[:, a], m[:, a] = px[:, b] + (0, 60 if a < 15 else 110), m[:, b] + (0, 0.3 if a < 15 else 0.55, 0)
    if meia_volta:
        g = np.radians(np.linspace(0, 180, 60))
        giro = np.array([[[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]] for a in g])
        m = np.einsum("fij,fkj->fki", giro, m)
    monkeypatch.setattr(membros, "medir", lambda *a: pedidas.append(a[6] if len(a) > 6 else membros.BRACO) or medir(*a))
    np.savez(tmp_path / "c.npz", pontos33=m, pesos=np.ones((60, 33)), pontos_px=px, tempos=t, fps=30.0)
    v = cl.de_captura(np.load(tmp_path / "c.npz"), "x", "x", ["x"], desviar=False)[2]
    assert (membros.PERNA in pedidas) == (not meia_volta)
    if not meia_volta:
        assert abs(v[:, cl.COLUNA["joelho_d", "dobra"]] - c[:len(v), 3]).mean() < 12


def test_balanco_completa_so_o_que_nao_se_ve():
    import marcha
    t = np.arange(90) / 30
    m = {"periodo_s": 1.0, "fase0": 0.0, "vista": "de lado"}
    i = lambda l: cl.COLUNA[f"braco_{l}", "frente"]
    v = np.zeros((90, len(cl.CURVAS)))
    v[:, i("d")] = 20 * np.sin(2 * np.pi * t)
    avisos = marcha.balancar(v, {"braco_d": 1.0, "braco_e": 0.0}, m, 30.0)
    assert len(avisos) == 1 and "tapado" in avisos[0] and np.abs(v[:, i("e")] + v[:, i("d")]).max() < 1.5        # o contrário do outro
    v[:] = 0
    v[:, cl.COLUNA["cotovelo_e", "dobra"]] = 90                                               # segurando o celular
    avisos = marcha.balancar(v, {"braco_d": 1.0, "braco_e": 1.0}, {**m, "vista": "de frente"}, 30.0)
    assert len(avisos) == 1 and "direito" in avisos[0] and np.ptp(v[:, i("d")]) > 28 and not v[:, i("e")].any()
    perna = marcha.curva(marcha.QUADRIL, t)
    assert np.corrcoef(perna, v[:, i("d")])[0, 1] < -0.8                                      # braço ao contrário da perna do mesmo lado


# ---------------------------------------------------------------- motor de jogo

@pytest.fixture(scope="module")
def jogo(corpo3, tmp_path_factory):
    import via_mov
    pasta = tmp_path_factory.mktemp("jogo") / "p"
    via_mov.main(["jogo", "andar_normal", "correr", "acenar", "--saida", str(pasta), "--modelos", str(MODELOS)])
    return pasta


def test_projeto_de_jogo_tem_tudo_e_o_pe_nao_patina(jogo):
    import json as js
    import acabamento as ac
    ficha = js.loads((jogo / "animacoes.json").read_text(encoding="utf-8"))
    assert {f["papel"] for f in ficha.values()} == {"parado", "andar", "correr", "gesto"}              # o parado entrou sozinho
    assert all((jogo / n).is_file() for n in ("project.godot", "cena.tscn", "personagem.gd", "mundo.gd", "teste.gd", "personagem.glb", "LEIA-ME.md"))
    g = ac.Animacao(jogo / "personagem.glb", "andar_normal").g
    assert [a["name"] for a in g["animations"]] and {a["name"] for a in g["animations"]} == set(ficha)  # trocadas no lugar, sem cópias
    for n in ("andar_normal", "correr"):
        a = ac.Animacao(jogo / "personagem.glb", n)
        assert ac.acabar(jogo / "personagem.glb", n, "pe")[1]["escorrega_cm_por_apoio"]["antes"] < 1.0
        assert 0.8 < ficha["andar_normal"]["velocidade"] < ficha["correr"]["velocidade"] < 5 and a.ciclo


def test_jogo_recusa_com_explicacao(corpo3, tmp_path):
    import motor
    import via_mov
    with pytest.raises(SystemExit, match="não há clipe"):
        via_mov.main(["jogo", "nada", "--saida", str(tmp_path), "--modelos", str(MODELOS)])
    with pytest.raises(SystemExit, match="papel desconhecido"):
        via_mov.main(["jogo", "voar=correr", "--saida", str(tmp_path), "--modelos", str(MODELOS)])
    with pytest.raises(SystemExit, match="parado e um andar"):
        motor.projeto(corpo3, [(None, cl.ler(AQUI / "banco" / "acenar.json"))], tmp_path / "x")


def test_varias_animacoes_no_mesmo_arquivo_sao_as_mesmas_de_uma_so(corpo3, tmp_path):
    import acabamento as ac
    import corpo3d as c3
    ler = lambda n: {"corpo": cl.ler(AQUI / "banco" / f"{n}.json")}
    junto = c3.gravar_glb(corpo3, tmp_path / "j.glb", clipes=[("a", ler("andar_normal")), ("b", ler("acenar"))])
    so = c3.gravar_glb(corpo3, tmp_path / "s.glb", clipes=ler("acenar"))
    x, y = ac.Animacao(junto, "b"), ac.Animacao(so)
    assert np.allclose(x.mundo()[1], y.mundo()[1], atol=1e-6)


@pytest.mark.skipif(not os.environ.get("GODOT"), reason="defina GODOT=caminho do Godot 4.4+")
def test_dentro_do_godot_anda_sem_patinar_e_o_ragdoll_assenta(jogo):
    import json as js
    import subprocess
    subprocess.run([os.environ["GODOT"], "--headless", "--import"], cwd=jogo, check=True, capture_output=True, timeout=200)
    r = subprocess.run([os.environ["GODOT"], "--headless", "--fixed-fps", "60", "-s", "teste.gd"], cwd=jogo, capture_output=True, text=True, timeout=300)
    assert "ERROR" not in r.stdout + r.stderr
    d = js.loads((jogo / "teste.json").read_text())
    t = np.array([x["t"] for x in d])
    o = lambda n: np.array([x["o"][n] for x in d])
    m = (t > 2.2) & (t < 4.8)
    for l in "lr":
        b, f = o(f"ball_{l}")[m], o(f"foot_{l}")[m]
        chao = (b[:, 1] < np.percentile(b[:, 1], 5) + 0.004) & (f[:, 1] < np.percentile(f[:, 1], 5) + 0.02)
        v = np.linalg.norm(np.diff(b[:, [0, 2]], axis=0), axis=1) * 60
        assert v[chao[1:] & chao[:-1]].mean() < 0.04                                                    # m/s
    m = (t > 22) & (t < 23.9)
    assert o("pelvis")[m][:, 1].max() < 0.35 and np.ptp(o("pelvis")[m], axis=0).max() < 0.05            # caiu e parou
    osso = np.linalg.norm(o("thigh_l") - o("calf_l"), axis=1)
    assert np.ptp(osso) < 0.03 and o("head")[t > 25.5][:, 1].mean() > 1.4                               # não esticou, e levantou
