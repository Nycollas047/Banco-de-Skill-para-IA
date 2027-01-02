"""VIA Movimento: do vídeo ao boneco animado. A única porta de entrada.

    vídeo ─► achar ─► extrair ─► BANCO (clipes limpos, com descrição) ─► personagem (árvore de decisão) ─► montar ─► jogo

    python via_mov.py achar    VIDEO --saida S                        onde estão os trechos bons (achados.png)
    python via_mov.py extrair  VIDEO --de A --ate B --nome N --descricao "..." --serve andar,zumbi [--ciclo] [--banco DIR]
    python via_mov.py rosto    VIDEO --de A --ate B --nome N --descricao "..." --serve raiva [--neutro S] [--banco DIR]   expressão
    python via_mov.py blocos   VIDEO --parte corpo --caixa X,TOPO,PE --virado 90 ...   personagem de blocos (os outros dois só veem gente)
    python via_mov.py blocos   VIDEO --parte rosto --caixa ESQ,TOPO,DIR,QUEIXO --neutro S ...
    python via_mov.py mao      VIDEO --de A --ate B --nome N --descricao "..." --serve pegar [--lado d]   dedos e punho, de perto
    python via_mov.py andar    VIDEO --de A --ate B --saida meu.json   mede SEU jeito de andar num vídeo de lado (usar em extrair --andar meu.json)
    python via_mov.py acabar   ANIMACAO.glb [--animacao walk] [--efeitos pe,contra=8] --saida S   acabamento numa animação pronta
    python via_mov.py mao3d    [N ...] --saida S                      as duas mãos do manequim em .glb, com ossos e a animação do clipe
    python via_mov.py corpo3d  [corpo=N] [rosto=N] [maos=N] --saida S  personagem 3D inteiro: um .glb junto e um de cada parte, no mesmo esqueleto
    python via_mov.py palco    N [--assentar] [--vista 90] --saida S  o clipe sobre um chão com régua e sombra; confere contato e gravidade
    python via_mov.py jogo     [andar=N] [correr=N] [N ...] --saida S  projeto do Godot pronto para abrir e jogar com esses clipes
    python via_mov.py menu                                            as palavras que `pedir` e `mudar` entendem
    python via_mov.py pedir    PEDIDO.json --saida S [--mod]          do pedido em palavras às animações, à árvore e à prévia
    python via_mov.py mudar    N "braço direito mais alto" ... --saida S   edita um clipe com palavras
    python via_mov.py kit      --saida S                              pacote com tudo para outro modelo trabalhar (Gemini, por exemplo)
    python via_mov.py banco    [--banco DIR]                          lista os clipes e para que servem
    python via_mov.py ver      N [--banco DIR] --saida S              vídeo de um clipe
    python via_mov.py ver      N --camera 45 --saida S                o clipe na câmera do jogo, em quatro direções
    python via_mov.py medir    [N ...]                                velocidade, passo, pé que desliza, partes que se atravessam
    python via_mov.py distancia GOLPE ALVO                            a que distância o golpe encosta sem entrar
    python via_mov.py revisar  N --banco DIR --saida S                folhas para um agente comparar o clipe com o vídeo
    python via_mov.py apurar   N --banco DIR --saida S                lê S/veredito.json e grava N_revisado (.json e .mp4)
    python via_mov.py esfera   VIDEO --parte mao|corpo --nome N --saida S   para onde a mão aponta e em que eixo gira
    python via_mov.py conferir ARQUIVO.json [--banco DIR]             erros de um clipe ou personagem editado à mão
    python via_mov.py voltar   N --banco DIR                          desfaz a última gravação do clipe
    python via_mov.py ponte    estado|testar|preparar|provar|desligar|ligar  conversa com a VIA normal (CONECTORES.md)
    python via_mov.py montar   PERSONAGEM.json ... --saida S [--banco DIR]   mod (.icmod, .mcaddon) e prévia

Cada comando entrega só duas coisas: um .json para editar e um .mp4 para olhar. O resto vai para _interno/.
`ver N --esfera antebraco_d` põe a esfera de um osso ao lado do boneco.
Antes de usar, leia COMO-USAR.md; quem revisa lê o AGENTE.md.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import arvore
import camadas
import clipe as cl
import saida

AQUI = Path(__file__).parent


def abrir_banco(pastas):
    """{nome: clipe} das pastas, na ordem; a pasta dada vence a que vem com o programa."""
    banco, receitas = {}, []
    for p in [AQUI / "banco", *map(Path, pastas or [])]:
        for f in sorted(p.glob("*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            if "arvore" in d:                                               # personagem guardado junto dos clipes
                continue
            if camadas.e_receita(d):
                receitas.append(d)
                continue
            c = cl.ler(f)
            banco[c["nome"]] = c
    for d in receitas:                                                      # depois, porque usam os clipes
        banco[d["nome"]] = camadas.compor(d, banco)
    return banco


def indice(banco):
    """Tabela em Markdown: o que cada clipe é e quando usar."""
    linhas = ["| Clipe | Serve para | O que é | Duração | Anda | Confiança |", "|---|---|---|---|---|---|"]
    for n, c in sorted(banco.items(), key=lambda x: (x[1]["serve_para"], x[0])):
        conf = c.get("confianca")
        fraco = [j for j, v in conf.items() if v < 0.5] if conf else []
        linhas.append(f"| `{n}` | {', '.join(c['serve_para'])} | {c['descricao']} | {c['duracao_s']:.1f} s{' em ciclo' if c['ciclo'] else ''} | "
                      f"{str(c['velocidade_m_s']) + ' m/s' if c.get('velocidade_m_s') else '—'} | "
                      f"{'feito à mão' if not conf else 'fraca em ' + ', '.join(fraco) if fraco else 'boa'} |")
    return "\n".join(linhas) + "\n"


def _quadro(titulo, paineis, rodape=""):
    larg = sum(p.width for p in paineis)
    t = Image.new("RGB", (larg + larg % 2, 480), saida.FUNDO)
    x = 0
    for p in paineis:
        t.paste(p, (x, 30))
        x += p.width
    d = ImageDraw.Draw(t)
    d.text((8, 7), titulo, fill=(240, 240, 245), font=saida.fonte(14, True))
    d.text((8, 458), rodape, fill=(190, 200, 215), font=saida.fonte(13))
    return t


def painel_da_esfera(clipe, osso, t):
    """Esfera presa a um osso: X direita dele, Y para cima (num membro, para a ponta), Z para a frente dele."""
    eixos = np.diag((1.0, 1.0 if osso in ("corpo", "cabeca") else -1.0, -1.0))
    dura, dt = clipe["duracao_s"], 1 / 30
    em = lambda x: cl.para_rotacoes(cl.avaliar(clipe, x)[0])[0][osso] @ eixos
    agora, seguinte = em(t), em(t + dt)
    gira = seguinte @ agora.T
    vel = np.degrees(np.arccos(np.clip((np.trace(gira) - 1) / 2, -1, 1))) / dt
    w = np.array([gira[2, 1] - gira[1, 2], gira[0, 2] - gira[2, 0], gira[1, 0] - gira[0, 1]])
    im = Image.new("RGB", (260, 420), saida.FUNDO)
    d = ImageDraw.Draw(im)
    rastro = [em(x)[:, 1] for x in np.arange(max(0, t - 0.5), t + 1e-6, dt)]
    for cy, nome, vista in ((120, "de frente", np.diag((-1.0, -1.0, 1.0))), (315, "de cima", np.array([[-1.0, 0, 0], [0, 0, -1], [0, -1, 0]]))):
        d.text((130, cy - 108), f"{osso}, {nome}", fill=(200, 205, 215), font=saida.fonte(13), anchor="ma")
        saida.esfera(d, agora, rastro, w / max(np.linalg.norm(w), 1e-9), vel, False, 130, cy, 66, vista)
    d.text((130, 400), f"giro {vel:.0f}°/s", fill=(200, 205, 215), font=saida.fonte(13), anchor="ma")
    return im


def painel_da_mao(clipe, v, lado, tamanho=210):
    """A mão do manequim na pose `v`, vista como no vídeo (ou com a palma para a câmera, se o clipe não veio de um)."""
    import maos
    base = np.array(clipe["vista_da_mao"]) if "vista_da_mao" in clipe else maos.vista(lado=lado)
    punho = {a: v[cl.COLUNA[f"punho_{lado}", a]] for a in cl.LIMITES["punho"]}
    t = Image.new("RGB", (tamanho, 420), saida.FUNDO)
    t.paste(maos.desenhar(v, lado, base @ maos.eixos_do_punho(punho), (tamanho, 420), escala=tamanho / 2.9), (0, 0))
    ImageDraw.Draw(t).text((8, 4), "mão direita" if lado == "d" else "mão esquerda", fill=(200, 205, 215), font=saida.fonte(13))
    return t


def exportar_maos(nomes, banco, pasta, modelos):
    """As duas mãos do manequim em .glb (direita e esquerda), paradas ou com a animação de cada clipe pedido."""
    import mao3d
    if not mao3d.tem_malha(modelos):
        raise SystemExit(f"Falta a malha humana em {modelos}. Rode: python obter_modelos.py {modelos}")
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    banco, lado = abrir_banco(banco), {"d": "direita", "e": "esquerda"}
    for l in "de":
        mao = mao3d.carregar(l, str(modelos))
        print("gravado", mao3d.gravar_glb(mao, pasta / f"mao_{lado[l]}.glb"))
        for n in nomes:
            c = banco[n]
            tem = cl.tem_mao(c)
            if not tem:
                raise SystemExit(f"{n} não mexe nas mãos")
            c = c if l in tem else cl.espelhar(c, n)
            print("gravado", mao3d.gravar_glb(mao, pasta / f"mao_{lado[l]}_{n}.glb", c), "" if l in tem else "(espelhado da outra mão)")


def no_palco(nomes, banco, pasta, modelos, assentar, vista):
    import corpo3d
    import palco
    c, banco, pasta = corpo3d.carregar(str(modelos)), abrir_banco(banco), Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    for n in nomes:
        k = banco[n]
        if assentar:
            k, feito = palco.assentar(c, k, forcar=True)
            k = {**k, "nome": f"{n}_assentado"}
            cl.gravar(k, pasta / f"{k['nome']}.json")
            print("\n".join([f"{k['nome']}:", *(f"  {x}" for x in feito)]))
        cena = palco.Cena.de_clipes(c, {"corpo": k}, 30, max(1, int(np.ceil(3 / k["duracao_s"]))) if k["ciclo"] else 1)
        print(k["nome"], palco.relatorio(cena))
        print("gravado", cena.gravar(pasta / f"{k['nome']}_palco.mp4", vista, k["nome"]))


def medir_andar(videos, de, ate, destino, modelos):
    """O jeito de andar de quem cruza a tela de lado → .json para `extrair --andar`. Com .json no lugar do vídeo, junta medidas."""
    import capturar
    import marcha
    if not ate and not all(v.endswith(".json") for v in videos):
        raise SystemExit("andar precisa de --ate (e --de): o trecho em que a pessoa cruza a tela andando")
    destino = Path(destino)
    if destino.suffix != ".json":
        raise SystemExit("andar: --saida é o arquivo a gravar, terminado em .json")
    if all(v.endswith(".json") for v in videos):
        d = marcha.juntar_andar([ler_andar(v) for v in videos])
    else:
        interno = destino.parent / "_interno" / destino.stem
        capturar.trecho(videos[0], de, ate, interno, modelos, com_rosto=False)
        z = np.load(interno / "captura.npz")
        d = marcha.medir_andar(z["pontos_px"], float(z["fps"]), z["tamanho"])
    destino.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    faixa = lambda n: f"{min(y for _, y in d[n]):.0f}° a {max(y for _, y in d[n]):.0f}°"
    print(f"gravado {destino}: perna {d['perna_vista']}, {d['voltas']} passadas, passo de {d['passo_m']} m ({d['origem_do_passo']}); "
          f"quadril {faixa('quadril')}, joelho {faixa('joelho')}; " + (f"discordam {d['discordam_graus']}" if "discordam_graus" in d else f"espalhamento {d['espalhamento_graus']}"))


def ler_andar(caminho):
    if not caminho:
        return None
    try:
        d = json.loads(Path(caminho).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise SystemExit(f"não consegui ler {caminho}") from None
    if not isinstance(d, dict) or d.get("formato") != "via-andar/1":
        raise SystemExit(f"{caminho} não foi feito pelo comando `andar`")
    return d


def acabar(arquivos, animacao, efeitos, pasta):
    import acabamento
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    for f in arquivos:
        a, recibo = acabamento.acabar(f, animacao, efeitos)
        destino = pasta / Path(f).name
        if destino.resolve() == Path(f).resolve():
            raise SystemExit("a saída é a mesma pasta do original; escolha outra para não perdê-lo")
        _, nome = acabamento.gravar(a, destino)
        print("gravado", destino, "com a animação", nome)
        print(json.dumps(recibo, ensure_ascii=False, indent=1))


def partes_do_pedido(alvos, banco):
    """["andar", "maos=mao_punho"] → {"corpo": clipe, "maos": clipe}. Nome solto vale para o corpo inteiro."""
    sai = {}
    for a in alvos:
        parte, _, nome = a.rpartition("=")
        parte = {"": "corpo", "mãos": "maos", "mao": "maos", "cara": "rosto"}.get(parte, parte)
        if parte not in ("corpo", "rosto", "maos"):
            raise SystemExit(f"'{a}': use corpo=NOME, rosto=NOME ou maos=NOME")
        if nome not in banco:
            raise SystemExit(f"não há clipe chamado {nome}; existem: {', '.join(sorted(banco))}")
        if parte in sai:
            raise SystemExit(f"{parte} foi pedido duas vezes")
        sai[parte] = banco[nome]
    if "rosto" in sai and not cl.tem_rosto(sai["rosto"]):
        raise SystemExit(f"{sai['rosto']['nome']} não mexe no rosto")
    if "maos" in sai and not cl.tem_mao(sai["maos"]):
        raise SystemExit(f"{sai['maos']['nome']} não mexe nas mãos")
    if sai and "corpo" not in sai:                                       # só rosto ou só mãos: o corpo fica parado o tempo do clipe
        base = sai.get("rosto") or sai["maos"]
        sai["corpo"] = {**base, "nome": "parado", "poses": [{"t": 0}]}
    return sai


def exportar_corpo(alvos, banco, pasta, modelos):
    """O personagem 3D: inteiro.glb, corpo.glb, rosto.glb e maos.glb (mesmo esqueleto, mesma animação) e a prévia."""
    import corpo3d
    clipes, c = partes_do_pedido(alvos, abrir_banco(banco)), corpo3d.carregar(str(modelos))
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    for nome, partes in (("inteiro", corpo3d.PARTES), *((p, (p,)) for p in corpo3d.PARTES)):
        print("gravado", corpo3d.gravar_glb(c, pasta / f"{nome}.glb", partes, clipes))
    if clipes:
        sem = [l for l in "de" if l not in cl.tem_mao(clipes.get("maos") or clipes["corpo"])]
        if sem:
            print("  sem dado de dedos:", " e ".join({"d": "mão direita", "e": "mão esquerda"}[l] for l in sem), "→ relaxada (não veio do vídeo)")
        print("gravado", corpo3d.gravar_previa(c, pasta / "previa.mp4", clipes))


JOGO = ("parado_respira", "andar_normal", "correr", "acenar", "golpe_soco", "levar_dano", "cair_de_joelhos")


def exportar_jogo(alvos, banco, pasta, modelos):
    """Projeto do Godot com o personagem. `papel=clipe` escolhe o uso; sem papel, o próprio clipe diz; o que faltar vem do banco do laboratório."""
    import corpo3d
    import motor
    banco, pedidos = abrir_banco(banco), []
    for x in alvos:
        papel, _, nome = x.rpartition("=")
        if nome not in banco:
            raise SystemExit(f"não há clipe {nome}; veja `banco`")
        pedidos.append((papel or None, banco[nome]))
    tem = {p or motor.papel(c) for p, c in pedidos}
    for n in JOGO if not alvos else JOGO[:2]:
        if n in banco and (not alvos or motor.papel(banco[n]) not in tem):
            pedidos.append((None, banco[n]))
    pasta, ficha = motor.projeto(corpo3d.carregar(str(modelos)), pedidos, pasta)
    for n, f in ficha.items():
        print(f"  {f['papel']:7s} {n}" + (f"  {f['velocidade']:.2f} m/s" if f["velocidade"] else ""))
    print("pronto:", pasta, "(abra o project.godot no Godot 4.4 ou mais novo e aperte F5)")


def extrair_mao(video, de, ate, nome, descricao, serve, ciclo, pasta, modelos, lado=None, neutro_s=None, forca=1.0):
    """Vídeo de uma mão de perto → clipe só de dedos e punho, para entrar como camada. Prévia: vídeo | mão do manequim."""
    import maos
    import rastreio
    quadros, fps, _ = rastreio.ler_video(video, de, ate)
    v, pesos, avisos, lado, _, eixos, k0 = maos.capturar(quadros, modelos, lado, neutro=int(round(((de if neutro_s is None else neutro_s) - de) * fps)))
    c = cl.de_curvas(v, fps, nome, descricao, serve, ciclo, forca, f"vídeo {Path(video).name}, {de} a {ate} s (mão)", pesos,
                     [*avisos, "ângulos da mão são estimativa de uma câmera só"])
    c["vista_da_mao"] = [[round(float(x), 3) for x in linha] for linha in eixos[k0]]
    gravar_no_banco(c, pasta)
    o = c["origem"]
    ver_clipe(c, Path(pasta) / f"{nome}.mp4", quadros[o["quadro"]:o["quadro"] + o["quadros"] + 1], None, fps)
    print(f"{nome}: {len(c['poses'])} poses, mão {'direita' if lado == 'd' else 'esquerda'}")
    for a in c["avisos"]:
        print("  atenção:", a)
    return c


def ver_clipe(clipe, destino, quadros=None, bruto=None, fps=30.0, osso=None, cara=None, perto=False):
    """Sempre o mesmo desenho: [vídeo | captura crua] | clipe de frente | clipe de lado. `perto` = só a cabeça."""
    from previa_mod import desenhar
    import minecraft as mc
    dura = clipe["duracao_s"]
    n = max(2, int(round(dura * 30)))
    voltas = max(1, int(np.ceil(4.0 / dura)))

    lados = cl.tem_mao(clipe)
    so_mao = bool(lados) and not any(j not in ("t", *(f"{a}_{l}" for a in cl.MAOS for l in "de")) for p in clipe["poses"] for j in p)

    def pinta(k):
        t = (k % n) / 30
        r, d = cl.para_rotacoes(cl.avaliar(clipe, t)[0])
        v = cl.avaliar(clipe, t)[0]
        paineis, nomes = [], ""
        if quadros is not None:
            i = min(int(t * fps), len(quadros) - 1)
            im = Image.fromarray(quadros[i])
            im.thumbnail((420, 420))
            paineis.append(im)
            nomes = "vídeo | "
            if bruto is not None:
                rb = bruto[min(i, len(bruto) - 1)]
                db = np.array([0, -min(mc.cantos(mc.montar(rb), m)[:, 1].min() for m in ("canela_d", "canela_e")), 0])
                paineis.append(desenhar((rb, db), 0, 0, (240, 420), 10))
                nomes += "cru | "
        paineis += [desenhar((r, d), 0, y, (360, 420) if perto else (240, 420), 32 if perto else 10, rosto=v,
                             meio=(180, 210 + 28 * 32) if perto else None) for y in ((0, 35) if perto else (0, 75))]
        if osso:
            paineis.append(painel_da_esfera(clipe, osso, t))
        if so_mao:
            paineis = paineis[:-2]                                   # a mão de perto não precisa do corpo
        paineis += [painel_da_mao(clipe, v, l, 420 if so_mao else 210) for l in lados]
        if cara:
            paineis.append(cara.desenhar(cl.rosto_de(v), tamanho=(420, 420)))
        return _quadro(f"{clipe['nome']} · {t:.2f} s", paineis, f"{nomes}mão do manequim" if so_mao else f"{nomes}clipe de frente | de lado" + (" | mãos" if lados else ""))
    saida.gravar_video(destino, pinta, n * voltas, 30)


def manequim(modelos, clipe=None):
    """O rosto 3D, ou None se o clipe não usa o rosto ou a malha não foi baixada."""
    if clipe is not None and not cl.tem_rosto(clipe):
        return None
    try:
        import face3d
        return face3d.Rosto3D(modelos)
    except SystemExit as e:
        print("sem o rosto do manequim na prévia:", e)
        return None


def extrair_rosto(video, de, ate, nome, descricao, serve, pasta, modelos, neutro_s=None, forca=1.0):
    """Vídeo de perto → clipe só de rosto e cabeça, para entrar como camada sobre o corpo. Prévia: vídeo | manequim."""
    import rastreio
    import rosto
    quadros, fps, _ = rastreio.ler_video(video, de, ate)
    leituras, medidas, curvas, rel = rosto.capturar(quadros, fps, modelos, neutro_s=None if neutro_s is None else neutro_s - de)
    if not any(k.startswith("expr_") and np.isfinite(x).any() for k, x in curvas.items()):
        raise SystemExit("não deu para medir o rosto neste trecho: " + "; ".join(rel["avisos"]))
    v, pesos = np.zeros((len(quadros), len(cl.CURVAS))), {}
    for (j, a), i in cl.COLUNA.items():
        x = curvas.get(f"expr_{j}.{a}")
        if x is not None:
            v[:, i] = np.nan_to_num(x)
            pesos[j] = np.minimum(pesos.get(j, 1.0), np.isfinite(x).astype(float))
    for a, c, s in (("gira", "virar", 1), ("inclina", "erguer", -1), ("tomba", "tombar", 1)):      # em relação à pose mais comum
        x = curvas[c]
        v[:, cl.COLUNA["cabeca", a]] = s * np.nan_to_num(x - np.nanmedian(x))
        pesos["cabeca"] = np.isfinite(x).astype(float)
    ok = pesos["cabeca"] > 0
    for a in cl.LIMITES["cabeca"]:
        i = cl.COLUNA["cabeca", a]
        v[:, i] = cl.alisar(v[:, i], pesos["cabeca"], cl.CORTE_HZ["cabeca"] / forca, fps)
    for j in cl.JUNTAS:
        pesos.setdefault(j, np.ones(len(quadros)))
    limpo, _, _ = cl.limpar(v, pesos, fps, forca)
    poses, dura = cl.poses_chave(limpo, fps, False)
    c = {"formato": cl.FORMATO, "nome": nome, "descricao": descricao, "serve_para": list(serve), "ciclo": False, "duracao_s": dura,
         "fonte": f"vídeo {Path(video).name}, {de} a {ate} s (rosto)", "estimativa": True, "avisos": rel["avisos"],
         "rosto_medido": round(float(ok.mean()), 2), "velocidade_m_s": 0.0, "poses": poses}
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    gravar_no_banco(c, pasta)
    ver_rosto(c, pasta / f"{nome}.mp4", manequim(modelos), quadros, leituras, float(np.nanmedian(curvas["virar"])),
              float(np.nanmedian(curvas["erguer"])), float(np.nanmedian(curvas["tombar"])))
    print(f"{nome}: {len(poses)} poses, rosto medido em {c['rosto_medido']:.0%} do trecho")
    for a in c["avisos"]:
        print("  atenção:", a)
    return c


def ver_rosto(clipe, destino, cara, quadros=None, leituras=None, virar=0.0, erguer=0.0, tombar=0.0):
    """[vídeo | manequim com as curvas do clipe], lado a lado, na mesma pose de cabeça."""
    n = max(2, int(round(clipe["duracao_s"] * 30)))
    centro, lado = None, None
    if leituras:
        ps = [l["p"][:468, :2] for l in leituras if l]
        lado = float(np.median([np.ptp(p, axis=0).max() for p in ps])) * 1.7
        meio = [((p.min(0) + p.max(0)) / 2) for p in ps]
        ks = [k for k, l in enumerate(leituras) if l]
        centro = np.stack([np.interp(np.arange(len(leituras)), ks, np.array(meio)[:, i]) for i in (0, 1)], 1)

    def pinta(k):
        t = (k % n) / 30
        v = cl.avaliar(clipe, t)[0]
        paineis = []
        if leituras:
            i = min(int(round(t / max(clipe["duracao_s"], 1e-6) * (len(quadros) - 1))), len(quadros) - 1)
            x, y = centro[i] - lado / 2
            paineis.append(Image.fromarray(quadros[i]).crop((int(x), int(y), int(x + lado), int(y + lado))).resize((420, 420)))
        g = lambda a: v[cl.COLUNA["cabeca", a]]
        paineis.append(cara.desenhar(cl.rosto_de(v), virar + g("gira"), erguer - g("inclina"), tombar + g("tomba")))
        fortes = sorted(((abs(x), f"{j}.{a} {x:+.1f}") for (j, a), x in cl.rosto_de(v).items() if abs(x) > 0.15), reverse=True)[:4]
        return _quadro(f"{clipe['nome']} · {t:.2f} s", paineis, " · ".join(x for _, x in fortes) or "neutro")
    saida.gravar_video(destino, pinta, n * max(1, int(np.ceil(4.0 / clipe["duracao_s"]))), 30)


def extrair_blocos(video, de, ate, nome, descricao, serve, ciclo, pasta, caixa, parte="corpo", virado=0.0, neutro_s=None, forca=1.0, bracos=0.0,
                   fundo_da_cor_da_pele=False):
    """Vídeo de personagem de blocos → clipe. Corpo: caixa = (x do quadril, topo da cabeça, pé) no primeiro quadro.
    Rosto: caixa = (esquerda, topo, direita, queixo) no instante neutro. Tudo em pixels do vídeo."""
    import rastreio
    quadros, fps, fator = rastreio.ler_video(video, de, ate)
    caixa = [x * fator for x in caixa]                                       # vídeo grande é reduzido na leitura
    h, w = quadros[0].shape[:2]
    conferir_caixa(caixa, w, h, parte, fator)
    if ciclo and len(quadros) < 0.8 * fps:
        raise SystemExit("Trecho curto demais para um ciclo: dê pelo menos uma passada inteira (perto de 1 s).")
    fonte = f"vídeo {Path(video).name}, {de} a {ate} s (personagem de blocos, {parte})"
    if parte == "rosto":
        import rosto_blocos
        k0 = int(round(((de if neutro_s is None else neutro_s) - de) * fps))
        if not 0 <= k0 < len(quadros):
            raise SystemExit(f"--neutro {neutro_s} fica fora do trecho de {de} a {ate} s.")
        v, pesos, avisos = rosto_blocos.capturar(quadros, caixa, k0)
        visto = float(pesos["cabeca"].mean())
        if visto < ROSTO_MINIMO:
            raise SystemExit(f"Só achei o rosto em {visto:.0%} do trecho; nada foi gravado. Confira a --caixa e o --neutro.")
        folha = None
    else:
        import blocos
        x, topo, pe = caixa
        v, rel, folha = blocos.seguir(quadros, 0, virado, topo, pe, x, pose={(f"braco_{l}", "frente"): bracos for l in "de"},
                                      pele=24.0 if fundo_da_cor_da_pele else 44.0)
        if np.median(rel["acordo"]) < ACORDO_MINIMO:
            arq = gravar_folha(folha, len(quadros), Path(pasta) / "_interno" / nome)
            raise SystemExit(f"O boneco não encaixou no vídeo (acordo {np.median(rel['acordo']):.0%}); nada foi gravado. Veja {arq} e confira a --caixa, o --virado e as cores.")
        pesos, avisos = blocos.confianca(rel)
    return guardar_blocos(v, pesos, avisos, quadros, fps, nome, descricao, serve, ciclo, pasta, forca, fonte, folha,
                          acordo=None if parte == "rosto" else np.median(rel["acordo"]))


ACORDO_MINIMO, ROSTO_MINIMO = 0.25, 0.5      # abaixo disto o rastreio errou de personagem ou de lugar: não vira clipe


def conferir_nome(nome):
    """O nome vira nome de arquivo e de animação: sem barra, espaço ou acento."""
    import re
    if not re.fullmatch(r"[a-z0-9_]{1,60}", nome or ""):
        raise SystemExit(f"--nome '{nome}' não serve: use minúsculas sem acento, números e _ (exemplo: zumbi_anda).")


def conferir_caixa(caixa, w, h, parte, fator=1.0):
    if parte == "rosto":
        e, t, d, q = caixa
        certo, dica = e < d and t < q and d > 0 and q > 0 and e < w and t < h and min(d - e, q - t) >= 40, "ESQ,TOPO,DIR,QUEIXO, com o rosto de 40 pixels ou mais"
    else:
        x, topo, pe = caixa
        certo, dica = 0 <= x < w and topo < pe and pe > 0 and topo < h and pe - topo >= 60, "X,TOPO,PE, com TOPO acima do PE e o corpo de 60 pixels ou mais"
    if not certo or not np.isfinite(caixa).all():
        raise SystemExit(f"--caixa não cabe no vídeo de {w / fator:.0f} × {h / fator:.0f}: use {dica}.")


def gravar_no_banco(clipe, pasta):
    """Grava o clipe e, se já havia um com o mesmo nome, guarda o antigo em _interno/NOME/versoes (comando `voltar`)."""
    pasta, n = Path(pasta), clipe["nome"]
    arq = pasta / f"{n}.json"
    if arq.is_file():
        velhas = pasta / "_interno" / n / "versoes"
        velhas.mkdir(parents=True, exist_ok=True)
        (velhas / f"{len(list(velhas.glob('*.json'))) + 1:03d}.json").write_bytes(arq.read_bytes())
    cl.gravar(clipe, arq)


def voltar(nome, pasta):
    """Põe de volta a versão anterior do clipe. Repetir o comando volta mais uma."""
    pasta = Path(pasta)
    versoes = sorted((pasta / "_interno" / nome / "versoes").glob("*.json"))
    if not versoes:
        raise SystemExit(f"'{nome}' não tem versão anterior em {pasta}")
    clipe = cl.ler(versoes[-1])
    (pasta / f"{nome}.json").write_bytes(versoes[-1].read_bytes())
    versoes[-1].unlink()
    ver_clipe(clipe, pasta / f"{nome}.mp4")
    print(f"{nome}: voltou à versão anterior; restam {len(versoes) - 1}")


def gravar_folha(folha, quadros, pasta):
    """Doze instantes, vídeo | boneco, para olhar antes de confiar."""
    pasta.mkdir(parents=True, exist_ok=True)
    ks = np.linspace(0, quadros - 1, 12).astype(int).reshape(2, 6)
    Image.fromarray(np.concatenate([np.concatenate([np.asarray(folha(k)) for k in f], 1) for f in ks], 0)).save(pasta / "folha.png")
    return pasta / "folha.png"


def guardar_blocos(v, pesos, avisos, quadros, fps, nome, descricao, serve, ciclo, pasta, forca, fonte, folha=None, minimo_s=0.5, acordo=None):
    pasta = Path(pasta)
    (pasta / "_interno" / nome).mkdir(parents=True, exist_ok=True)
    c = cl.de_curvas(v, fps, nome, descricao, serve, ciclo, forca, fonte, pesos, avisos, minimo_s)
    if acordo is not None:
        c["acordo"] = round(float(acordo), 2)
    gravar_no_banco(c, pasta)
    o = c["origem"]
    ver_clipe(c, pasta / f"{nome}.mp4", quadros[o["quadro"]:o["quadro"] + o["quadros"] + 1], None, fps, perto=folha is None)
    print(f"{nome}: {len(c['poses'])} poses")
    if folha:
        print("  olhe antes de usar:", gravar_folha(folha, len(quadros), pasta / "_interno" / nome))
    for a in c["avisos"]:
        print("  atenção:", a)
    return c


def extrair(video, de, ate, nome, descricao, serve, ciclo, pasta, modelos, forca=1.0, inclinacao=0.0, com_maos=False, tombo=0.0, marcha=False, andar=None, perfil=False):
    import capturar
    pasta = Path(pasta)
    interno = pasta / "_interno" / nome
    quadros, *_ = capturar.trecho(video, de, ate, interno, modelos)
    npz = np.load(interno / "captura.npz")
    maos_ = None
    if com_maos:
        import maos
        maos_ = maos.no_corpo(quadros, npz["pontos_px"], npz["pesos"], modelos)
    c, bruto, _ = cl.de_captura(npz, nome, descricao, serve, ciclo, forca, f"vídeo {Path(video).name}, {de} a {ate} s", inclinacao=inclinacao, maos=maos_, tombo=tombo, marcha=marcha or bool(andar), andar=andar, perfil=perfil)
    if perfil and not ciclo:
        import corpo3d
        import palco
        c, feito = palco.assentar(corpo3d.carregar(str(modelos)), c)
        print("\n".join(f"  palco: {x}" for x in feito))
    gravar_no_banco(c, pasta)
    ver_clipe(c, pasta / f"{nome}.mp4", None if ciclo else quadros, None if ciclo else bruto, float(npz["fps"]), cara=manequim(modelos, c))
    print(f"{nome}: {len(c['poses'])} poses, tremor {c['tremor_graus']['video']}° → {c['tremor_graus']['clipe']}°")
    for a in c["avisos"]:
        print("  atenção:", a)
    return c


def roteiro(personagem, banco):
    """[(sinais, segundos)] que passam por todas as folhas da árvore, para a prévia mostrar tudo."""
    partes = []
    for folha, caminho in reversed(arvore.folhas(personagem["arvore"])):
        s = {"vida": 1.0, "velocidade": 0.0}
        for cond, sim in caminho:
            n, op, x = arvore._partes(cond)
            if op == "==":
                s[n] = float(bool(x) == sim)
            else:
                s[n] = x * 1.3 + 0.01 if (op == ">") == sim else x * 0.6
        if "mistura" in folha:
            ps = arvore.pontos(folha)
            s[folha["mistura"]["por"]] = ps[0][0]
            partes += [({**s, folha["mistura"]["por"]: float(v)}, 0.1) for v in np.linspace(ps[0][0], ps[-1][0], 35)]
        else:
            c = banco[folha["clipe"]]
            if c.get("velocidade_m_s"):
                s["velocidade"] = s["velocidade"] if s["velocidade"] > 0.15 else c["velocidade_m_s"]
            partes.append((s, max(1.8, min(3.0, c["duracao_s"])) if c["ciclo"] else c["duracao_s"] + (1.2 if folha is arvore.folhas(personagem["arvore"])[0][0] else -0.04)))
        if arvore.decidir(personagem["arvore"], partes[-1][0])[0] is not folha:
            partes.pop()
    return partes


def ver_personagem(personagem, banco, destino):
    from previa_mod import desenhar
    toc = arvore.Tocador(personagem, banco)
    linha = [s for s, dura in roteiro(personagem, banco) for _ in range(max(1, int(dura * 30)))]

    def pinta(k):
        r, d = toc.passo(linha[k], 1 / 30)
        oque = arvore.nome_da_folha(toc.folha)
        porque = ", ".join(toc.motivo) or "sempre"
        return _quadro(f"{personagem['nome']} → {oque}", [desenhar((r, d), 0, y, (300, 420), 11, rosto=toc.v) for y in (0, 75)],
                       f"porque: {porque} · {linha[k].get('velocidade', 0):.1f} m/s")
    saida.gravar_video(destino, pinta, len(linha), 30)


def montar(arquivos, banco, pasta, nome_mod="via_personagens", titulo="Personagens VIA"):
    """O mod com um mob por personagem (`via:NOME`) e um de exposição (`via:NOME_palco`) que mostra a árvore inteira."""
    import minecraft as mc
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    animacoes, controles, nomes, velocidade, olha_sozinho = {}, {}, {}, {}, []
    for f in arquivos:
        p = json.loads(Path(f).read_text(encoding="utf-8"))
        erros = arvore.conferir(p, banco)
        if erros:
            raise SystemExit(f"{f}:\n  " + "\n  ".join(erros))
        n, usados = p["nome"], {}
        for folha, _ in arvore.folhas(p["arvore"]):
            for c in [folha["clipe"]] if "clipe" in folha else [c for _, c in arvore.pontos(folha)]:
                clipe, mist = banco[c], "mistura" in folha
                F = max(2, int(round(clipe["duracao_s"] * 24)))
                v = cl.avaliar(clipe, np.arange(F + (not clipe["ciclo"])) * clipe["duracao_s"] / F)
                if clipe["ciclo"] and clipe.get("velocidade_m_s", 0) > 0.05 and not clipe.get("composto"):
                    import solido
                    v = solido.prender_pes(v, clipe["duracao_s"], clipe["velocidade_m_s"])
                poses = [cl.para_rotacoes(x) for x in v]
                usados[c + ("_m" if mist else "")] = mc.animacao(
                    [r for r, _ in poses], np.array([d for _, d in poses]), F / clipe["duracao_s"], clipe["ciclo"],
                    tempo=arvore.tempo(clipe, folha if mist else None, banco), rosto=v if cl.tem_rosto(clipe) else None)
        animacoes[n], controles[n], nomes[n] = usados, arvore.controlador(p, banco), p.get("titulo", n.capitalize())
        # atributo do jogo: pela gravação de 01/01, 0,14 deu cerca de 0,55 m/s (v ≈ 28 × atributo²); conferir no jogo
        velocidade[n] = round(float(np.clip(np.sqrt(p.get("velocidade_m_s", 1.0) / 28.0), 0.05, 0.4)), 3)
        toc, rot, desl, rostos = arvore.Tocador(p, banco), [], [], []
        for s, dura in roteiro(p, banco):
            for _ in range(max(1, int(dura * 24))):
                r, d = toc.passo(s, 1 / 24)
                rot.append(r)
                desl.append(d)
                rostos.append(toc.v)
        animacoes[f"{n}_palco"], nomes[f"{n}_palco"] = mc.animacao(rot, np.array(desl), 24, rosto=rostos), nomes[n] + " (mostruário)"
        velocidade[f"{n}_palco"] = 0.1
        olha_sozinho += [f"{n}_palco"] + ([n] if p.get("olha_jogador") is False else [])
        ver_personagem(p, banco, pasta / f"{n}.mp4")
        print(f"{n}: /summon via:{n}   e   /summon via:{n}_palco")
    pacotes = mc.arquivos(animacoes, velocidade, titulo, nome_mod, (), controles, nomes, olha_sozinho)
    mc.empacotar(pacotes, pasta, nome_mod, titulo, "".join(f"/summon via:{n}\n" for n in animacoes))
    return pacotes


def conferir_pedido(a):
    """O que falta no pedido, dito em português antes de começar, e não como erro do Python no meio."""
    quantos = {"achar": 1, "extrair": 1, "rosto": 1, "blocos": 1, "esfera": 1, "ver": 1, "distancia": 2, "revisar": 1, "apurar": 1, "conferir": 1,
               "montar": 1, "voltar": 1, "mao": 1, "mao3d": 0, "andar": 1, "acabar": 1, "palco": 1, "corpo3d": 0, "jogo": 0, "pedir": 1, "mudar": 2, "menu": 0}.get(a.comando, 0)
    if len(a.alvo) < quantos:
        raise SystemExit(f"{a.comando} precisa de {quantos} nome(s) ou arquivo(s) depois do comando; veja via_mov.py --help")
    if a.comando in ("achar", "ver", "esfera", "revisar", "apurar", "montar", "pedir", "mudar", "kit", "mao3d", "corpo3d", "jogo", "andar", "acabar", "palco") and not a.saida:
        raise SystemExit(f"{a.comando} precisa de --saida PASTA")
    if a.comando in ("revisar", "apurar", "voltar") and not a.banco:
        raise SystemExit(f"{a.comando} precisa de --banco PASTA, onde está o clipe")
    if a.comando in ("conferir", "montar", "acabar", "andar"):
        faltam = [f for f in a.alvo if not Path(f).is_file()]
        if faltam:
            raise SystemExit(f"arquivo não encontrado: {', '.join(faltam)}")
    if a.comando in ("ver", "distancia", "medir", "mao3d", "palco"):
        banco = abrir_banco(a.banco)
        faltam = [n for n in a.alvo if n not in banco]
        if faltam:
            raise SystemExit(f"não há clipe chamado {', '.join(faltam)}; existem: {', '.join(sorted(banco))}")


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("comando", choices=("achar", "extrair", "banco", "ver", "medir", "distancia", "revisar", "apurar", "esfera", "rosto", "blocos", "mao", "mao3d", "corpo3d", "jogo", "andar", "acabar", "palco", "pedir", "mudar", "menu", "kit", "conferir", "montar", "voltar", "ponte"))
    a.add_argument("alvo", nargs="*")
    a.add_argument("--banco", action="append", help="pasta com clipes seus (pode repetir); em 'extrair', onde gravar")
    a.add_argument("--saida")
    a.add_argument("--de", type=float, default=0.0)
    a.add_argument("--ate", type=float)
    a.add_argument("--nome")
    a.add_argument("--descricao", default="")
    a.add_argument("--serve", default="")
    a.add_argument("--ciclo", action="store_true", help="movimento que repete (andar, respirar)")
    a.add_argument("--limpeza", type=float, default=1.0, help="2 alisa mais, 0.5 alisa menos (golpe rápido)")
    a.add_argument("--esfera", choices=("corpo", "cabeca", "braco_d", "antebraco_d", "braco_e", "antebraco_e", "coxa_d", "canela_d",
                                         "coxa_e", "canela_e"), help="em 'ver': mostra a esfera deste osso")
    a.add_argument("--camera", type=float, help="em 'ver': graus que a câmera do jogo aponta para baixo (40 a 60 é comum em RPG visto de cima)")
    a.add_argument("--neutro", type=float, help="em 'rosto': segundo do vídeo, dentro do trecho, em que o rosto está relaxado")
    a.add_argument("--inclinacao", type=float, default=0.0, help="em 'extrair': graus que a câmera do VÍDEO aponta para baixo")
    a.add_argument("--tombo", type=float, default=0.0, help="em 'extrair': graus que a câmera do VÍDEO está torta para o lado (roll_deg da VIA)")
    a.add_argument("--marcha", action="store_true", help="em 'extrair': é alguém ANDANDO; completa as pernas no ritmo do vídeo (não use para mancar, correr ou zumbi)")
    a.add_argument("--assentar", action="store_true", help="em 'palco': prende o pé apoiado e faz cair a 9,81 m/s², mesmo um voo que flutua; grava N_assentado")
    a.add_argument("--vista", type=float, default=60.0, help="em 'palco': para onde ele olha (0 a câmera, 90 a direita da tela)")
    a.add_argument("--perfil", action="store_true", help="em 'extrair': filmado de lado, câmera parada, movimento que não é andar (pulo, agachar, parar)")
    a.add_argument("--andar", help="em 'extrair': o .json que o comando `andar` gravou; já liga --marcha")
    a.add_argument("--animacao", help="em 'acabar': qual animação do arquivo, se houver várias")
    a.add_argument("--efeitos", default="", help="em 'acabar': pe, contra, atraso, antecipa, inclina; com =número se quiser")
    a.add_argument("--parte", choices=("mao", "corpo", "rosto"), help="em 'esfera': mao ou corpo; em 'blocos': corpo ou rosto")
    a.add_argument("--caixa", help="em 'blocos': onde ele está no primeiro quadro (rosto: no instante neutro), em pixels do vídeo")
    a.add_argument("--virado", type=float, default=0.0, help="em 'blocos': 0 de frente, 90 andando para a direita da tela, -90 para a esquerda")
    a.add_argument("--bracos", type=float, default=0.0, help="em 'blocos': graus que os braços já estão erguidos para a frente no começo (zumbi: 70)")
    a.add_argument("--fundo-da-cor-da-pele", action="store_true", help="em 'blocos': cenário verde atrás de zumbi verde, por exemplo")
    a.add_argument("--folhas", type=int, default=8, help="em 'revisar': quantos instantes")
    a.add_argument("--lado", choices=("d", "e"), help="em 'mao': mão direita ou esquerda de quem foi filmado")
    a.add_argument("--maos", action="store_true", help="em 'extrair': lê também os dedos (precisa da mão visível; mais lento)")
    a.add_argument("--mod", action="store_true", help="em 'pedir': monta também o mod do Minecraft")
    a.add_argument("--perspectiva", help="em 'ponte preparar': o JSON que scripts/perspective.py imprimiu")
    a.add_argument("--modelos", default=str(AQUI / "modelos"))
    a = a.parse_args(argv)
    import ponte
    ponte.conferir_ligada(a)
    conferir_pedido(a)
    import maos
    maos.PASTA = Path(a.modelos)
    if a.comando == "achar":
        import capturar
        capturar.main(["achar", a.alvo[0], "--saida", a.saida, "--modelos", a.modelos])
    elif a.comando in ("extrair", "rosto", "blocos", "mao"):
        if not (a.nome and a.descricao and a.serve and a.ate):
            raise SystemExit(f"{a.comando} precisa de --ate, --nome, --descricao e --serve: clipe sem descrição ninguém acha depois")
        conferir_nome(a.nome)
        pasta = (a.banco or ["meu_banco"])[0]
        if a.comando == "blocos":
            parte = "rosto" if a.parte == "rosto" else "corpo"
            try:
                caixa = [float(x) for x in (a.caixa or "").split(",") if x]
            except ValueError:
                caixa = []
            if len(caixa) != (4 if parte == "rosto" else 3):
                raise SystemExit("blocos precisa de --caixa: X,TOPO,PE (corpo) ou ESQ,TOPO,DIR,QUEIXO (rosto)")
            extrair_blocos(a.alvo[0], a.de, a.ate, a.nome, a.descricao, a.serve.split(","), a.ciclo, pasta, caixa, parte, a.virado, a.neutro,
                           a.limpeza, a.bracos, a.fundo_da_cor_da_pele)
        elif a.comando == "mao":
            extrair_mao(a.alvo[0], a.de, a.ate, a.nome, a.descricao, a.serve.split(","), a.ciclo, pasta, a.modelos, a.lado, a.neutro, a.limpeza)
        elif a.comando == "rosto":
            extrair_rosto(a.alvo[0], a.de, a.ate, a.nome, a.descricao, a.serve.split(","), pasta, a.modelos, a.neutro, a.limpeza)
        else:
            extrair(a.alvo[0], a.de, a.ate, a.nome, a.descricao, a.serve.split(","), a.ciclo, pasta, a.modelos, a.limpeza, a.inclinacao, a.maos, a.tombo, a.marcha, ler_andar(a.andar), a.perfil)
    elif a.comando == "mao3d":
        exportar_maos(a.alvo, a.banco, a.saida, a.modelos)
    elif a.comando == "corpo3d":
        exportar_corpo(a.alvo, a.banco, a.saida, a.modelos)
    elif a.comando == "jogo":
        exportar_jogo(a.alvo, a.banco, a.saida, a.modelos)
    elif a.comando == "andar":
        medir_andar(a.alvo, a.de, a.ate, a.saida, a.modelos)
    elif a.comando == "acabar":
        acabar(a.alvo, a.animacao, a.efeitos, a.saida)
    elif a.comando == "palco":
        no_palco(a.alvo, a.banco, a.saida, a.modelos, a.assentar, a.vista)
    elif a.comando == "voltar":
        voltar(a.alvo[0], a.banco[0])
    elif a.comando == "ponte":
        ponte.main(a)
    elif a.comando in ("pedir", "mudar", "menu", "kit"):
        import pedido
        pedido.main(a)
    elif a.comando == "banco":
        banco = abrir_banco(a.banco)
        print(indice(banco))
        for p in a.banco or []:
            (Path(p) / "INDICE.md").write_text(indice({n: c for n, c in banco.items() if (Path(p) / f"{n}.json").is_file()}), encoding="utf-8")
    elif a.comando == "ver":
        banco = abrir_banco(a.banco)
        Path(a.saida).mkdir(parents=True, exist_ok=True)
        for n in a.alvo:
            if a.camera is not None:
                import camera_jogo
                camera_jogo.gravar(banco[n], Path(a.saida) / f"{n}.mp4", a.camera)
                print("\n".join([f"{n}, câmera {a.camera:.0f}° para baixo:", *(camera_jogo.conselhos(banco[n], a.camera) or ["  tudo aparece bem"])]))
            else:
                ver_clipe(banco[n], Path(a.saida) / f"{n}.mp4", osso=a.esfera, cara=manequim(a.modelos, banco[n]))
    elif a.comando == "medir":
        import fisica
        banco = abrir_banco(a.banco)
        for n in a.alvo or banco:
            print(fisica.em_texto(n, fisica.medir(banco[n])))
    elif a.comando == "distancia":
        import solido
        banco = abrir_banco(a.banco)
        x = solido.entre_dois(banco[a.alvo[0]], banco[a.alvo[1]])
        print("não chega a tocar" if x is None else f"{a.alvo[0]} toca {a.alvo[1]} até {x['toca_ate_m']} m entre os centros; "
              f"abaixo de {x['atravessa_abaixo_de_m']} m passa por dentro")
    elif a.comando == "revisar":
        import agente
        n, pasta = a.alvo[0], Path(a.banco[0])
        chave = agente.revisar(cl.ler(pasta / f"{n}.json"), pasta / "_interno" / n.split("_revisado")[0], a.saida, a.folhas)
        print(f"{len(chave)} folhas em {a.saida}/folhas. Quem julga lê o AGENTE.md, não abre _interno e grava {a.saida}/veredito.json")
    elif a.comando == "apurar":
        import agente
        n, pasta, s = a.alvo[0], Path(a.banco[0]), Path(a.saida)
        ler = lambda f: json.loads(f.read_text(encoding="utf-8"))
        chave, veredito = ler(s / "_interno" / "chave.json"), ler(s / "veredito.json")
        if chave["clipe"] != n:
            raise SystemExit(f"estas folhas são de '{chave['clipe']}', não de '{n}'")
        erros = agente.conferir_veredito(chave["folhas"], veredito)
        if erros:
            raise SystemExit("veredito.json:\n  " + "\n  ".join(erros))
        relato, novo = agente.apurar(chave["folhas"], veredito, cl.ler(pasta / f"{n}.json"))
        print(agente.em_texto(relato))
        (s / "_interno" / "relato.json").write_text(json.dumps(relato, ensure_ascii=False, indent=1), encoding="utf-8")
        if novo:
            gravar_no_banco(novo, pasta)
            ver_clipe(novo, pasta / f"{novo['nome']}.mp4")
            print(f"gravado {novo['nome']}; o original não mudou")
    elif a.comando == "esfera":
        import esfera
        esfera.main([a.parte or "mao", a.alvo[0], "--saida", a.saida, "--nome", a.nome or a.parte or "mao", "--de", str(a.de), "--modelos", a.modelos,
                     *(["--ate", str(a.ate)] if a.ate else [])])
    elif a.comando == "conferir":
        for f in a.alvo:
            try:
                d = json.loads(Path(f).read_text(encoding="utf-8"))
            except ValueError as e:
                print(f"{f}: não é um .json válido ({e})")
                continue
            erros = arvore.conferir(d, abrir_banco(a.banco)) if "arvore" in d else cl.conferir(d)
            print(f"{f}: " + ("certo" if not erros else "\n  " + "\n  ".join(erros)))
            if not erros and "arvore" in d:
                print("  " + "\n  ".join(arvore.em_texto(d["arvore"])))
    else:
        montar(a.alvo, abrir_banco(a.banco), a.saida)


if __name__ == "__main__":
    main()
