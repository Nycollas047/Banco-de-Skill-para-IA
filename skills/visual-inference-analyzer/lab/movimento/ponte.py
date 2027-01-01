"""Conector entre a VIA normal e a VIA Movimento. A ligação tem um sentido só, de propósito:

    VIA normal ──(JSON que ela já publica)──► ponte ──► VIA Movimento ──► ponte provar ──► o que o agente pode dizer

A VIA normal não sabe que este laboratório existe: apagar a pasta `lab/movimento` desfaz tudo, sem tocar nela.
Se a VIA mudar o formato do JSON, a ponte avisa e para; o laboratório continua funcionando sem ela.

    python via_mov.py ponte estado                                  o que existe, com que prova, e se está ligado
    python via_mov.py ponte preparar VIDEO --saida S [--perspectiva P.json]    a VIA acha os trechos; sai S/preparo.json
    python via_mov.py ponte provar   N ... [--banco DIR]            o que se pode e o que não se pode afirmar do clipe
    python via_mov.py ponte desligar | ligar                        chave geral

Quando usar cada um: CONECTORES.md.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
CONTRATO = "via-ponte/1"
CHAVE = AQUI / "DESLIGADA"
VERSAO_TESTADA = (5, 14)                       # a menor VIA com a varredura que a ponte lê
CAMPOS_DA_VARREDURA = ("source", "cuts_s", "dark_s", "frozen_s", "still_stretches")
MINIMO_S = 1.0                                 # trecho menor que isto não dá para animar

# (recurso, comando, situação, prova, o que falta). "validado" = conferido por pessoa no uso real: hoje, nenhum.
RECURSOS = [
    ("corpo de gente", "extrair", "experimental", "vídeos reais conferidos a olho; agente achou 4 de 4 erros plantados", "gabarito de captura profissional; joelho de frente"),
    ("rosto de gente", "rosto", "experimental", "manequim com resposta conhecida: boca 0,98, sobrancelha 0,6", "pessoa real com instante neutro e boa luz"),
    ("corpo de blocos", "blocos --parte corpo", "experimental", "4 vídeos de um só personagem e pose sintética recuperada", "outro personagem; perna vista de frente"),
    ("rosto de blocos", "blocos --parte rosto", "experimental", "resposta conhecida no próprio boneco e 1 vídeo", "outro personagem e outra pele"),
    ("mãos e dedos", "mao, extrair --maos", "experimental", "manequim: 111 de 120 poses certas; 1 vídeo real conferido a olho", "outra pessoa; mão de costas; gabarito"),
    ("pedido em palavras", "pedir, mudar, kit", "testado", "testes do menu inteiro e do kit fora do repositório", "um modelo menos capaz usando de verdade"),
    ("ações ao mesmo tempo", "receita no banco", "experimental", "medidas de colisão e de pé; conferido a olho", "gesto disparado pelo jogo"),
    ("medidas do clipe", "medir, distancia", "testado", "testes com resposta conhecida", "comparar com movimento medido fora daqui"),
    ("câmera de cima", "ver --camera", "testado", "testes de geometria; câmera medida num jogo", "personagem perto da câmera"),
    ("agente revisor", "revisar, apurar", "experimental", "acha bem, dosa mal a correção", "ele dizer onde a mão está e o código achar o ângulo"),
    ("mod do Minecraft", "montar", "experimental", "a 1.2 funcionou no jogo; a 1.6 DEU ERRADO no jogo do Nyck (01/01), causa não apurada", "saber o que aconteceu; testar num mundo novo, um mob por vez"),
]


def conferir_ligada(a):
    """Para tudo, com explicação, se alguém desligou. Só a própria ponte continua respondendo."""
    if CHAVE.exists() and a.comando != "ponte":
        raise SystemExit(f"A VIA Movimento está desligada ({CHAVE.name}). Para ligar: python via_mov.py ponte ligar")


def pasta_da_via():
    """Onde está a VIA normal: a variável VIA_PASTA ou a skill em volta deste laboratório. None = não achei."""
    for p in ([Path(os.environ["VIA_PASTA"])] if os.environ.get("VIA_PASTA") else [AQUI.parents[1]]):
        if (p / "scripts" / "analyze_visual_inference.py").is_file():
            return p
    return None


def versao_da_via(pasta):
    achado = re.search(r'__version__ = "([\d.]+)"', (pasta / "scripts" / "via" / "__init__.py").read_text(encoding="utf-8"))
    return tuple(int(x) for x in achado.group(1).split(".")) if achado else None


def estado():
    via = pasta_da_via()
    versao = versao_da_via(via) if via else None
    combina = bool(versao) and versao[0] == VERSAO_TESTADA[0] and versao[:2] >= VERSAO_TESTADA
    return {"contrato": CONTRATO, "ligada": not CHAVE.exists(),
            "via_normal": {"encontrada": bool(via), "versao": ".".join(map(str, versao)) if versao else None, "combina": combina,
                           "sem_ela": "achar, extrair e montar continuam; só `ponte preparar` e a conferência pelos pixels param"},
            "modelos_baixados": (AQUI / "modelos").is_dir(),
            "recursos": [dict(zip(("recurso", "comando", "situacao", "prova", "falta"), r)) for r in RECURSOS],
            "leia": "Nada aqui está validado. Trate a saída como rascunho que alguém vai olhar."}


def _menos(intervalos, tirar):
    """Intervalos sem os pedaços `tirar`."""
    for a, b in tirar:
        intervalos = [p for x, y in intervalos for p in ((x, min(y, a)), (max(x, b), y)) if p[1] > p[0]]
    return intervalos


def _sobra(de, ate, intervalos):
    return sum(max(0.0, min(ate, b) - max(de, a)) for a, b in intervalos) / max(ate - de, 1e-9)


def trechos(varredura):
    """Pedaços entre cortes, sem o que é escuro, do mais aproveitável ao menos."""
    falta = [c for c in CAMPOS_DA_VARREDURA if c not in varredura]
    if falta:
        raise SystemExit(f"A varredura da VIA mudou de formato (falta {', '.join(falta)}). A ponte {CONTRATO} não a lê; use `achar` enquanto isso.")
    ini, fim = float(varredura["source"]["start_s"]), float(varredura["source"]["end_s"])
    marcas = [ini, *sorted(c for c in varredura["cuts_s"] if ini < c < fim), fim]
    parada = [(s["start_s"], s["end_s"]) for s in varredura["still_stretches"]]
    sai = []
    for de, ate in _menos(list(zip(marcas, marcas[1:])), varredura["dark_s"]):
        if ate - de < MINIMO_S:
            continue
        congelado = _sobra(de, ate, varredura["frozen_s"])
        if congelado > 0.6:
            continue
        p = _sobra(de, ate, parada)
        avisos = ([f"{congelado:.0%} do trecho tem imagem congelada"] if congelado > 0.1 else []) + \
                 (["a câmera se mexe: não meça deslocamento nem pé no chão"] if p < 0.8 else [])
        sai.append({"de": round(de + 0.04, 2), "ate": round(ate - 0.04, 2), "camera_parada": round(p, 2), "avisos": avisos})
    return sorted(sai, key=lambda t: -(min(t["ate"] - t["de"], 10) * (0.4 + 0.6 * t["camera_parada"])))


def camera_de(perspectiva):
    """{graus, usar} do JSON de scripts/perspective.py, só com círculo medido ou câmera firme."""
    medidos = [c["looks_down_here_deg"] for c in perspectiva.get("circles", []) if c.get("state") == "measured"]
    camera = perspectiva.get("camera", {})
    if medidos:
        medidos.sort()
        graus, origem = medidos[len(medidos) // 2], f"{len(medidos)} círculo(s) no chão"
        if medidos[-1] - medidos[0] > 6:
            return {"graus": None, "motivo": f"os círculos discordam ({medidos[0]:.0f}° a {medidos[-1]:.0f}°)"}
    elif camera.get("state") == "found":
        graus, origem = camera["looks_down_deg"], "arestas retas"
    else:
        return {"graus": None, "motivo": "a perspectiva não trouxe câmera firme; não invente um ângulo"}
    return {"graus": round(graus, 1), "origem": origem, "usar": f"extrair --inclinacao {graus:.0f} · ver N --camera {graus:.0f}"}


def preparar(video, saida, perspectiva=None):
    """Chama a varredura da VIA normal e devolve trechos prontos para os comandos daqui."""
    via, video, saida = pasta_da_via(), Path(video), Path(saida)
    if not video.is_file():
        raise SystemExit(f"Vídeo não encontrado: {video}")
    if not via:
        raise SystemExit("Não achei a VIA normal em volta do laboratório. Aponte com VIA_PASTA=/caminho/da/skill ou use `achar`.")
    saida.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "-B", str(via / "scripts" / "analyze_visual_inference.py"), "--video", str(video.resolve()), "--scan",
                        "--out-dir", str((saida / "_interno").resolve())], capture_output=True, text=True)
    achados = sorted((saida / "_interno").glob("*_varredura.json"), key=lambda p: p.stat().st_mtime)
    if r.returncode or not achados:
        raise SystemExit("A VIA normal não conseguiu varrer o vídeo:\n" + (r.stdout + r.stderr).strip()[-600:])
    varredura = json.loads(achados[-1].read_text(encoding="utf-8"))
    lista = trechos(varredura)
    sai = {"contrato": CONTRATO, "video": str(video), "trechos": lista,
           "camera": camera_de(json.loads(Path(perspectiva).read_text(encoding="utf-8"))) if perspectiva else
           {"graus": None, "motivo": "não medida; se o chão aparece, rode scripts/perspective.py e passe --perspectiva"},
           "folha": next((f for f in varredura.get("files", []) if f.endswith("_trechos.png")), None),
           "avisos": varredura.get("warnings", []),
           "leia": "A VIA diz onde há um trecho contínuo; não diz se há alguém nele. Abra a folha, ou rode `achar`, antes de extrair. "
                   "Corte entre planos parecidos pode passar: se o boneco pular de repente, olhe o vídeo naquele ponto."}
    (saida / "preparo.json").write_text(json.dumps(sai, ensure_ascii=False, indent=1), encoding="utf-8")
    return sai


NUNCA = ["que os ângulos são os do movimento real (são estimativa)", "a força do golpe ou o peso do corpo", "a emoção de quem foi filmado",
         "que ficou bom no jogo, sem alguém abrir o jogo"]


PIOR = ("refazer", "olhar_antes_de_usar", "revisado_por_agente", "feito_a_mao")


def provar(clipe, banco=None):
    """O que o agente pode dizer de um clipe, no mesmo espírito do --answer da VIA. `banco` abre as receitas: a mistura vale o que vale
    a pior das partes."""
    if clipe.get("fonte", "").startswith("receita: "):
        nomes = clipe["fonte"].removeprefix("receita: ").split(" + ")
        partes = [provar(banco[n], banco) if banco and n in banco else {"clipe": n, "veredito": "olhar_antes_de_usar", "precisa_dizer": [f"não achei a parte {n}"]}
                  for n in nomes]
        pior = min(partes, key=lambda p: PIOR.index(p["veredito"]))
        return {"clipe": clipe["nome"], "veredito": pior["veredito"],
                "pode_dizer": [f"dura {clipe['duracao_s']} s", "é uma mistura feita pelo programa de: " + ", ".join(nomes)],
                "nao_pode_dizer": ["que alguém fez estes gestos juntos", *NUNCA], "precisa_dizer": [f"{p['clipe']}: {x}" for p in partes for x in p["precisa_dizer"]],
                "proximo": pior.get("proximo", "conferir as partes")}
    fonte, conf, avisos = clipe.get("fonte", ""), clipe.get("confianca") or {}, list(clipe.get("avisos", []))
    acordo = clipe.get("acordo")
    if acordo is None:
        achado = re.search(r"acordo com o vídeo: (\d+)%", " ".join(avisos))
        acordo = int(achado.group(1)) / 100 if achado else None
    fracas = sorted(j for j, v in conf.items() if v < 0.5)
    neutras = sorted({a.split(":")[0] for a in avisos if "ficou neutra" in a})
    pode = [f"dura {clipe['duracao_s']} s" + (" e repete" if clipe["ciclo"] else ""), f"tem {len(clipe['poses'])} poses editáveis"]
    nao, dizer = list(NUNCA), []
    if not fonte or fonte.startswith("animado à mão"):
        return {"clipe": clipe["nome"], "veredito": "feito_a_mao", "pode_dizer": [*pode, "foi escrito à mão, não veio de vídeo"],
                "nao_pode_dizer": ["que foi capturado de alguém", *NUNCA[1:]], "precisa_dizer": [], "proximo": "ver o .mp4 e ajustar as poses"}
    pode.append(f"foi estimado a partir de: {fonte}")
    if clipe.get("velocidade_m_s"):
        pode.append(f"{clipe['velocidade_m_s']} m/s é a velocidade em que o pé DO CLIPE não escorrega")
    if neutras:
        dizer.append(f"não dava para ver e ficou parado: {', '.join(neutras)}")
    if fracas:
        dizer.append(f"pouco visível no vídeo: {', '.join(fracas)}")
    if any("filmado de frente" in a for a in avisos):
        nao.append("como as pernas se mexem")
    if clipe.get("rosto_medido") is not None and clipe["rosto_medido"] < 0.7:
        dizer.append(f"rosto medido só em {clipe['rosto_medido']:.0%} do trecho")
    if acordo is not None:
        dizer.append(f"o boneco coincide com o vídeo em {acordo:.0%} na pior das três cores; não é erro em graus")
    ruim = (acordo is not None and acordo < 0.4) or len(fracas) > len(conf) / 2 > 0
    revisado = "_revisado" in clipe["nome"]
    return {"clipe": clipe["nome"], "veredito": "refazer" if ruim else "revisado_por_agente" if revisado else "olhar_antes_de_usar",
            "pode_dizer": pode, "nao_pode_dizer": nao, "precisa_dizer": dizer,
            "proximo": "escolher outro trecho ou outro ângulo de câmera" if ruim else
            "mostrar o .mp4 à pessoa" if revisado else "abrir o .mp4 (vídeo | boneco); em dúvida, `revisar` com outro agente"}


def main(a):
    que = a.alvo[0] if a.alvo else "estado"
    if que == "ligar":
        CHAVE.unlink(missing_ok=True)
        print("VIA Movimento ligada")
    elif que == "desligar":
        CHAVE.write_text("Desligada por `via_mov.py ponte desligar`. Para ligar: `via_mov.py ponte ligar`.\n", encoding="utf-8")
        print("VIA Movimento desligada: os outros comandos vão recusar até `ponte ligar`. Nenhum arquivo foi apagado.")
    elif que == "estado":
        print(json.dumps(estado(), ensure_ascii=False, indent=1))
    elif que == "preparar":
        if len(a.alvo) < 2 or not a.saida:
            raise SystemExit("ponte preparar VIDEO --saida PASTA")
        if a.perspectiva and not Path(a.perspectiva).is_file():
            raise SystemExit(f"arquivo não encontrado: {a.perspectiva}")
        print(json.dumps(preparar(a.alvo[1], a.saida, a.perspectiva), ensure_ascii=False, indent=1))
    elif que == "provar":
        import via_mov
        banco = via_mov.abrir_banco(a.banco)
        nomes = a.alvo[1:]
        faltam = [n for n in nomes if n not in banco]
        if not nomes or faltam:
            raise SystemExit(f"ponte provar NOME ...; {'não existe: ' + ', '.join(faltam) if faltam else 'diga o nome do clipe'}")
        print(json.dumps([provar(banco[n], banco) for n in nomes], ensure_ascii=False, indent=1))
    else:
        raise SystemExit(f"ponte não tem '{que}'; use estado, preparar, provar, desligar ou ligar")
