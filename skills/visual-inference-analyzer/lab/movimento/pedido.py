"""O modelo escolhe com palavras; o programa faz o resto. É o caminho para quem não consegue escrever ângulo nem árvore de decisão.

    pedido.json ─► acha o clipe de cada situação ─► põe rosto, mão, força, ritmo e mudanças ─► árvore ─► prévia e RECIBO
                                                                                          (o que foi entendido e o que sobrou de opção)

    {"nome": "guarda", "quando": {
        "parado":   "respirar",
        "andando":  {"acao": "andar", "rosto": "raiva"},
        "atacando": {"acao": "soco", "rosto": "raiva", "mao": "punho", "forca": "forte", "ritmo": "rapido",
                     "mude": ["braço direito um pouco mais alto"]}}}

Nenhum ângulo, nenhuma condição, nenhum tempo. Palavra que o programa não conhece vira uma resposta com as palavras que servem.
"""
import difflib
import json
import re
import unicodedata
import zipfile
from pathlib import Path

import numpy as np

import arvore
import clipe as cl

AQUI = Path(__file__).parent
# situação: (condição da árvore, o que o clipe precisa ser). A ordem é a da árvore: a de cima ganha da de baixo.
SITUACOES = {"morrendo": ("morto", "uma_vez"), "no_ar": ("no_ar", "tanto_faz"), "atacando": ("atacando", "uma_vez"),
             "ferido": ("vida < 0.3", "repete"), "correndo": ("velocidade > 2.0", "anda"), "andando": ("andando", "anda"),
             "vendo_alguem": ("com_alvo", "repete"), "parado": (None, "repete")}
OUTROS_NOMES = {"morto": "morrendo", "morrer": "morrendo", "morte": "morrendo", "pulando": "no_ar", "caindo": "no_ar", "pulo": "no_ar", "ataque": "atacando",
                "atacar": "atacando", "machucado": "ferido", "correr": "correndo", "corrida": "correndo", "andar": "andando", "anda": "andando",
                "alvo": "vendo_alguem", "vendo": "vendo_alguem", "alerta": "vendo_alguem", "parar": "parado", "idle": "parado", "espera": "parado"}
SINONIMOS = {"soco": "golpe", "bater": "golpe", "atacar": "golpe", "ataque": "golpe", "murro": "golpe", "porrada": "golpe", "caminhar": "andar", "caminhada": "andar", "passo": "andar", "mancar": "arrastado",
             "zumbi": "arrastado", "cambalear": "arrastado", "corrida": "correr", "respirar": "respira", "descansar": "respira", "normal": "normal", "idle": "respira",
             "vigiar": "atento", "alerta": "atento", "guarda": "atento", "morrer": "cair", "morte": "cair", "desmaiar": "cair", "tchau": "acenar",
             "apanhar": "dano", "machucar": "dano", "relogio": "relogio", "suor": "suor", "cansado": "suor"}
ROSTOS = {"raiva": "rosto_raiva", "bravo": "rosto_raiva", "susto": "rosto_susto", "medo": "rosto_susto", "surpresa": "rosto_susto", "dor": "rosto_dor",
          "alegria": "rosto_alegria", "feliz": "rosto_alegria", "tristeza": "rosto_tristeza", "triste": "rosto_tristeza", "esforco": "rosto_esforco", "neutro": None}
MAOS = {"punho": "mao_punho", "fechada": "mao_punho", "aberta": "mao_aberta", "aponta": "mao_aponta", "apontar": "mao_aponta", "agarra": "mao_agarra",
        "segurar": "mao_agarra", "garra": "mao_garra", "solta": None, "neutra": None}
FORCAS = {"fraco": 0.7, "normal": 1.0, "forte": 1.3, "exagerado": 1.6}
RITMOS = {"lento": 0.7, "normal": 1.0, "rapido": 1.4}
CAMPOS = ("acao", "rosto", "mao", "forca", "ritmo", "mude")
# parte: [(junta, tem lado?)]; mudança: {junta: (ângulo, sinal)}
PARTES = {"braco": "braco", "cotovelo": "cotovelo", "perna": "perna", "joelho": "joelho", "cabeca": "cabeca", "rosto": "cabeca", "tronco": "coluna", "corpo": "coluna",
          "coluna": "coluna", "mao": "mao", "dedos": "mao", "punho": "punho", "boca": "boca", "olho": "olhos", "olhos": "olhos", "sobrancelha": "sobrancelha"}
MUDANCAS = {"alto": {"braco": ("frente", 1), "perna": ("frente", 1), "cabeca": ("inclina", -1), "sobrancelha": ("sobe", 1)},
            "baixo": {"braco": ("frente", -1), "perna": ("frente", -1), "cabeca": ("inclina", 1), "sobrancelha": ("sobe", -1)},
            "aberto": {"braco": ("abre", 1), "perna": ("abre", 1), "boca": ("abre", 1), "mao": ("*", -1), "olhos": ("arregala", 1)},
            "fechado": {"braco": ("abre", -1), "perna": ("abre", -1), "boca": ("abre", -1), "mao": ("*", 1), "olhos": ("fecha", 1)},
            "dobrado": {"cotovelo": ("dobra", 1), "joelho": ("dobra", 1), "punho": ("dobra", 1), "braco": ("cotovelo", 1), "perna": ("joelho", 1)},
            "esticado": {"cotovelo": ("dobra", -1), "joelho": ("dobra", -1), "punho": ("dobra", -1), "braco": ("cotovelo", -1), "perna": ("joelho", -1), "mao": ("*", -1)},
            "inclinado": {"coluna": ("inclina", 1), "cabeca": ("inclina", 1)}, "reto": {"coluna": ("inclina", -1), "cabeca": ("inclina", -1)},
            "esquerda": {"coluna": ("gira", 1), "cabeca": ("gira", 1)}, "direita": {"coluna": ("gira", -1), "cabeca": ("gira", -1)}}
IGUAIS = {"cima": "alto", "levantado": "alto", "erguido": "alto", "alta": "alto", "altos": "alto", "baixa": "baixo", "abaixado": "baixo", "aberta": "aberto", "abertos": "aberto",
          "afastado": "aberto", "fechada": "fechado", "fechados": "fechado", "junto": "fechado", "dobrada": "dobrado", "flexionado": "dobrado", "esticada": "esticado", "esticados": "esticado",
          "inclinada": "inclinado", "curvado": "inclinado", "reta": "reto", "ereto": "reto", "rapida": "rapido", "devagar": "lento", "lenta": "lento", "intenso": "forte", "leve": "fraco"}
QUANTO = {"pouco": 0.5, "leve": 0.5, "levemente": 0.5, "pouquinho": 0.35, "muito": 1.8, "bem": 1.5, "bastante": 1.6}
PASSO_GRAUS, PASSO = 20.0, 0.35


def simples(texto):
    """Minúsculas, sem acento nem pontuação: "Braço, direito!" → ["braco", "direito"]."""
    t = unicodedata.normalize("NFD", str(texto).lower())
    return re.findall(r"[a-z0-9]+", "".join(c for c in t if unicodedata.category(c) != "Mn"))


class NaoEntendi(SystemExit):
    """Erro que já traz as opções certas: o modelo corrige sem perguntar."""


def escolher(palavra, opcoes, o_que):
    """A opção que a palavra quer dizer, com acento, maiúscula ou erro de digitação; senão, a lista do que serve."""
    p = "_".join(simples(palavra))
    if p in opcoes:
        return opcoes[p]
    for q in simples(palavra):
        if q in opcoes:
            return opcoes[q]
    perto = difflib.get_close_matches(p, list(opcoes), 1, 0.75)
    if perto:
        return opcoes[perto[0]]
    raise NaoEntendi(f"{o_que}: não conheço '{palavra}'. Use uma destas: {', '.join(opcoes)}")


def serve(clipe, tipo):
    anda = clipe.get("velocidade_m_s", 0) > 0.05
    return {"anda": clipe["ciclo"] and anda, "repete": clipe["ciclo"] and not anda, "uma_vez": not clipe["ciclo"], "tanto_faz": True}[tipo]


def achar_clipe(acao, tipo, banco, onde, situacao=""):
    """(nome, outras opções) do clipe que a palavra pede e que serve para a situação."""
    corpo = {n: c for n, c in banco.items() if not n.startswith(("rosto_", "mao_")) and serve(c, tipo)}
    junto = "_".join(simples(acao))
    if junto in corpo:
        return junto, []
    if junto in banco and not junto.startswith(("rosto_", "mao_")):
        raise NaoEntendi(f"{onde}: '{junto}' existe, mas não serve aqui ({_porque(tipo)}). Servem: {', '.join(sorted(corpo))}")
    quer = [SINONIMOS.get(p, p) for p in simples(acao)] + simples(acao)
    notas = {}
    for n, c in corpo.items():
        nome, tags, texto = simples(n.replace("_", " ")), simples(" ".join(c["serve_para"])), simples(c["descricao"])
        nota = sum(3 * (q in nome) + 2 * (q in tags) + (q in texto) for q in quer)
        if nota > 0:                                                  # desempate: o mais comum e o mais simples primeiro
            notas[n] = nota + 0.5 * ("normal" in nome) - 0.1 * len(nome) - (1.5 if c.get("composto") else 0)
    if not notas:
        raise NaoEntendi(f"{onde}: não achei '{acao}' entre os que servem aqui ({_porque(tipo)}). Escolha um: {', '.join(sorted(corpo))}")
    ordem = sorted(notas, key=lambda n: -notas[n])
    return ordem[0], ordem[1:4]


def _porque(tipo):
    return {"anda": "precisa repetir e sair do lugar", "repete": "precisa repetir sem sair do lugar", "uma_vez": "precisa tocar uma vez e acabar", "tanto_faz": "qualquer clipe"}[tipo]


# ---------------------------------------------------------------- mexer nas curvas

def _amostrar(clipe, fps=30):
    F = max(2, int(round(clipe["duracao_s"] * fps)))
    return cl.avaliar(clipe, np.arange(F + (not clipe["ciclo"])) * clipe["duracao_s"] / F), F / clipe["duracao_s"]


def _juntar(clipe, v, fps, **mais):
    """Curvas de volta a um clipe de poucas poses, dentro dos limites do corpo."""
    for (j, a), i in cl.COLUNA.items():
        v[:, i] = np.clip(v[:, i], *cl.LIMITES[j.split("_")[0]][a])
    poses, dura = cl.poses_chave(v, fps, clipe["ciclo"], 4.0)
    c = {**{k: x for k, x in clipe.items() if k not in ("composto", "voltas")}, **mais, "poses": poses, "duracao_s": dura}
    c["velocidade_m_s"] = cl.velocidade(c) if c["ciclo"] and clipe.get("velocidade_m_s", 0) > 0.05 else 0.0
    return c


def _auge(gesto):
    """{coluna: valor} do instante mais forte de um gesto de rosto ou de mão."""
    t, y = cl._matriz(gesto)
    so = [i for (j, _), i in cl.COLUNA.items() if j.split("_")[0] in cl.ROSTO | {"mao"}]
    k = int(np.abs(y[:, so]).sum(1).argmax())
    return {i: y[k, i] for i in so if y[k, i]}


def vestir(clipe, banco, rosto=None, mao=None):
    """O clipe com uma expressão e uma forma de mão mantidas do começo ao fim. O original perde o rosto que tinha."""
    v, fps = _amostrar(clipe)
    if rosto:
        for (j, _), i in cl.COLUNA.items():
            if j.split("_")[0] in cl.ROSTO:
                v[:, i] = 0
        for i, x in _auge(banco[rosto]).items():
            v[:, i] = x
    if mao:
        dois = {**_auge(banco[mao]), **_auge(cl.espelhar(banco[mao]))}
        for i, x in dois.items():
            v[:, i] = x
    return _juntar(clipe, v, fps)


def forca_e_ritmo(clipe, forca=1.0, ritmo=1.0):
    """Mais forte = vai mais longe da pose média; mais rápido = dura menos. As pernas de quem anda não exageram: o pé sairia do chão."""
    v, fps = _amostrar(clipe)
    if forca != 1.0:
        anda = clipe.get("velocidade_m_s", 0) > 0.05
        meio = v.mean(0) if clipe["ciclo"] else v[0]
        for (j, _), i in cl.COLUNA.items():
            t = j.split("_")[0]
            if t not in cl.ROSTO | {"mao", "quadril"} and not (anda and t in ("perna", "joelho")):
                v[:, i] = meio[i] + forca * (v[:, i] - meio[i])
    return _juntar(clipe, v, fps * ritmo)


_VOCABULARIO = {*PARTES, *MUDANCAS, *IGUAIS, *QUANTO, "direito", "direita", "esquerdo", "esquerda", "rapido", "lento", "forte", "fraco"}


def _singular(p):
    """A palavra como o programa a conhece: "dobrados" → "dobrado", "maos" → "mao", "altas" → "alto"."""
    for q in (p, p[:-1] if p.endswith("s") else p):
        if q in _VOCABULARIO:
            return IGUAIS.get(q, q)
    return p


def mudar(clipe, frases):
    """(clipe novo, [o que mudou]) a partir de frases como "braço direito um pouco mais alto no fim"."""
    import solido
    feito = []
    for frase in [frases] if isinstance(frases, str) else frases:
        ps = [_singular(p) for p in simples(frase)]
        if "menos" in ps:
            raise NaoEntendi(f"'{frase}': diga o contrário com 'mais' (em vez de 'menos alto', 'mais baixo')")
        quanto = next((QUANTO[p] for p in ps if p in QUANTO), 1.0)
        geral = [p for p in ps if p in ("rapido", "lento", "forte", "fraco")]
        parte = next((PARTES[p] for p in ps if p in PARTES), None)
        if geral and not parte:
            f = {"rapido": ("ritmo", 1.3), "lento": ("ritmo", 1 / 1.3), "forte": ("forca", 1.25), "fraco": ("forca", 0.8)}[geral[0]]
            x = f[1] ** quanto
            clipe = forca_e_ritmo(clipe, **{f[0]: x})
            feito.append(f"{frase}: {f[0]} × {x:.2f}")
            continue
        como = next((p for p in reversed(ps) if p in MUDANCAS and parte and parte in MUDANCAS[p]), None)
        if not parte or not como:
            servem = ", ".join(sorted(c for c in MUDANCAS if not parte or parte in MUDANCAS[c]))
            raise NaoEntendi(f"'{frase}': não entendi. Fale de {'uma parte (' + ', '.join(sorted(set(PARTES))) + ')' if not parte else ps[0]} e de como ela fica: mais "
                             f"{servem}. Para o clipe todo: mais rápido, lento, forte ou fraco")
        angulo, sinal = MUDANCAS[como][parte]
        if angulo in ("cotovelo", "joelho"):
            parte, angulo = angulo, "dobra"
        com_lado = f"{parte}_d" in cl.JUNTAS
        # direita e esquerda dizem o lado do corpo quando a parte tem par, e a direção quando não tem
        lados = [l for l, n in (("d", ("direito", "direita")), ("e", ("esquerdo", "esquerda"))) if any(x in ps for x in n)] if com_lado else []
        juntas = [f"{parte}_{l}" for l in lados or "de"] if com_lado else [parte]
        v, fps = _amostrar(clipe)
        x = np.linspace(0, 1, len(v))
        onde = next((p for p in ps if p in ("comeco", "inicio", "meio", "fim", "final")), None)
        rampa = lambda a: np.clip(a, 0, 1) ** 2 * (3 - 2 * np.clip(a, 0, 1))
        peso = {None: np.ones(len(v)), "comeco": rampa(1.6 - 3 * x), "meio": np.sin(np.pi * x) ** 2, "fim": rampa(3 * x - 1.4)}[{"inicio": "comeco", "final": "fim"}.get(onde, onde)]
        for j in juntas:
            for a in [n for n in cl.LIMITES["mao"] if n not in ("garra", "abre")] if angulo == "*" else [angulo]:
                unidade = PASSO if j.split("_")[0] in cl.SEM_GRAUS else PASSO_GRAUS
                i = cl.COLUNA[j, a]
                antes = v[:, i].copy()
                v[:, i] = np.clip(antes + sinal * quanto * unidade * peso, *cl.LIMITES[j.split("_")[0]][a])
                andou = float((v[:, i] - antes)[np.abs(v[:, i] - antes).argmax()])
                if angulo != "*" or a == "indicador":
                    feito.append(f"{frase}: {j}.{a} {andou:+.2g}" + (" (já estava no limite do corpo)" if abs(andou) < 0.3 * quanto * unidade else ""))
        if parte in ("braco", "cotovelo", "coluna", "perna", "joelho"):
            v, _ = solido.afastar(v, fps, clipe["ciclo"])
        clipe = _juntar(clipe, v, fps)
    return clipe, feito


# ---------------------------------------------------------------- do pedido ao personagem

def ler_pedido(p):
    """Confere a forma do pedido. Diz todos os erros de uma vez, cada um com o que serve."""
    if not isinstance(p, dict) or "quando" not in p or not isinstance(p["quando"], dict) or not p["quando"]:
        raise NaoEntendi('o pedido é {"nome": "...", "quando": {"parado": "respirar", "andando": "andar"}}')
    nome = "_".join(simples(p.get("nome", "")))[:40]
    if not nome:
        raise NaoEntendi('falta "nome": uma palavra, como "guarda"')
    quando, erros = {}, []
    for s, x in p["quando"].items():
        try:
            chave = escolher(s, {**{n: n for n in SITUACOES}, **OUTROS_NOMES}, "situação")
        except NaoEntendi as e:
            erros.append(str(e))
            continue
        x = {"acao": x} if isinstance(x, str) else x
        if not isinstance(x, dict) or not x.get("acao"):
            erros.append(f'{s}: diga ao menos a ação, como "{s}": "andar"')
            continue
        sobra = [k for k in x if k not in CAMPOS]
        if sobra:
            erros.append(f"{s}: não existe {', '.join(sobra)}; os campos são {', '.join(CAMPOS)}")
            continue
        quando[chave] = x
    if erros:
        raise NaoEntendi("\n".join(erros))
    return nome, p.get("titulo") or nome.replace("_", " ").capitalize(), quando


PADRAO = {"parado": "respirar"}


def atender(p, banco):
    """(personagem, {nome: clipe}, recibo) de um pedido. O recibo diz, linha por linha, o que cada palavra virou."""
    nome, titulo, quando = ler_pedido(p)
    recibo, erros, clipes = [], [], {}
    if "parado" not in quando:
        quando["parado"] = {"acao": PADRAO["parado"]}
        recibo.append("parado: você não disse; usei respirar, porque toda árvore precisa de um caso final")
    for s in SITUACOES:
        if s not in quando:
            continue
        x, tipo = quando[s], SITUACOES[s][1]
        try:
            base, outras = achar_clipe(x["acao"], tipo, banco, s)
            rosto = escolher(x["rosto"], ROSTOS, f"{s}, rosto") if x.get("rosto") else None
            mao = escolher(x["mao"], MAOS, f"{s}, mao") if x.get("mao") else None
            forca = escolher(x["forca"], FORCAS, f"{s}, forca") if x.get("forca") else 1.0
            ritmo = escolher(x["ritmo"], RITMOS, f"{s}, ritmo") if x.get("ritmo") else 1.0
            c = banco[base]
            if rosto or mao or c.get("composto"):
                c = vestir(c, banco, rosto, mao)
            if forca != 1.0 or ritmo != 1.0:
                c = forca_e_ritmo(c, forca, ritmo)
            feito = []
            if x.get("mude"):
                c, feito = mudar(c, x["mude"])
        except NaoEntendi as e:
            erros.append(str(e))
            continue
        n = f"{nome}_{s}"
        clipes[n] = {**c, "nome": n, "descricao": f"{titulo}, {s.replace('_', ' ')}: {c['descricao']}", "serve_para": [s, nome], "fonte": f"receita: {base}"}
        linha = f"{s}: '{x['acao']}' virou o clipe {base}"
        linha += "".join(f", {k} {x[k]}" for k in ("rosto", "mao", "forca", "ritmo") if x.get(k))
        recibo += [linha + (f". Outras que serviam: {', '.join(outras)}" if outras else ""), *(f"   {f}" for f in feito)]
        if mao:
            recibo.append("   a mão aparece no manequim; boneco de blocos (Minecraft) não tem dedos")
    if erros:
        raise NaoEntendi("\n".join(erros))
    no = {"clipe": f"{nome}_parado"}
    for s in reversed(SITUACOES):
        if s in quando and s != "parado":
            no = {"se": SITUACOES[s][0], "entao": {"clipe": f"{nome}_{s}", **({"mistura_s": 0.1} if s in ("atacando", "morrendo") else {})}, "senao": no}
    anda = clipes.get(f"{nome}_andando") or clipes.get(f"{nome}_correndo")
    pers = {"nome": nome, "titulo": titulo, "descricao": p.get("descricao") or f"{titulo}, feito a partir de um pedido em palavras",
            "velocidade_m_s": (anda or {}).get("velocidade_m_s") or 1.0, "mistura_s": 0.2, "arvore": no}
    return pers, clipes, recibo


def menu(banco):
    """As palavras que o programa entende, tiradas do próprio código e do banco."""
    linhas = ["# Menu: as palavras que servem num pedido", "", "| Situação | Quando acontece | Ações que servem |", "|---|---|---|"]
    quando = {"morrendo": "acabou a vida", "no_ar": "sem chão embaixo", "atacando": "o jogo mandou atacar", "ferido": "vida abaixo de 30%", "correndo": "acima de 2 m/s",
              "andando": "está saindo do lugar", "vendo_alguem": "parado com alguém na mira", "parado": "nenhuma das outras"}
    for s, (_, tipo) in SITUACOES.items():
        servem = sorted(n for n, c in banco.items() if not n.startswith(("rosto_", "mao_")) and serve(c, tipo)) if tipo != "tanto_faz" else ["qualquer uma das outras"]
        linhas.append(f"| `{s}` | {quando[s]} | {', '.join(servem)} |")
    linhas += ["", f"- **rosto:** {', '.join(ROSTOS)}", f"- **mao:** {', '.join(MAOS)}", f"- **forca:** {', '.join(FORCAS)}", f"- **ritmo:** {', '.join(RITMOS)}", "",
               "**mude** (e o comando `mudar`) aceita frases com parte, lado, mudança, tamanho e momento:", "",
               f"- partes: {', '.join(sorted(set(PARTES)))}", "- lado: direito, esquerdo (sem lado = os dois)", f"- mudança: mais {', '.join(MUDANCAS)}",
               "- tamanho: um pouquinho, um pouco, bem, muito", "- momento: no começo, no meio, no fim", "- clipe inteiro: mais rápido, mais lento, mais forte, mais fraco", "",
               "Exemplos: `braço direito um pouco mais alto` · `joelhos mais dobrados no fim` · `cabeça mais para a esquerda` · `mais lento`"]
    return "\n".join(linhas) + "\n"


def gravar_atendido(p, banco, saida_):
    """Grava clipes, personagem, recibo e prévia em `saida_`. Devolve (caminho do personagem, recibo, clipes)."""
    import via_mov
    pers, clipes, recibo = atender(p, banco)
    saida_ = Path(saida_)
    saida_.mkdir(parents=True, exist_ok=True)
    for c in clipes.values():
        cl.gravar(c, saida_ / f"{c['nome']}.json")
    tudo = {**banco, **clipes}
    erros = arvore.conferir(pers, tudo)
    if erros:
        raise SystemExit("defeito no programa, não no seu pedido:\n  " + "\n  ".join(erros))
    arq = saida_ / f"personagem_{pers['nome']}.json"
    arq.write_text(json.dumps(pers, ensure_ascii=False, indent=1), encoding="utf-8")
    texto = ["# Recibo", "", *(f"- {r}" if not r.startswith("   ") else f"  - {r.strip()}" for r in recibo), "", "## Árvore (pergunta de cima para baixo)", "",
             *(f"    {x}" for x in arvore.em_texto(pers["arvore"])), "", "Errou alguma escolha? Troque a palavra no pedido e rode de novo. Nada disto foi visto no jogo ainda."]
    (saida_ / "RECIBO.md").write_text("\n".join(texto) + "\n", encoding="utf-8")
    via_mov.ver_personagem(pers, tudo, saida_ / f"{pers['nome']}.mp4")
    return arq, recibo, tudo


RAIZES_DO_KIT = ("via_mov", "pedido", "fisica", "maos", "previa_mod", "camera_jogo", "minecraft", "solido", "esqueleto", "ponte", "mao3d", "corpo3d")


def arquivos_do_kit():
    """Os módulos acima e tudo que eles importam ao abrir. O que só serve para capturar vídeo fica de fora."""
    falta, tem = list(RAIZES_DO_KIT), set()
    while falta:
        m = falta.pop()
        if m not in tem and (AQUI / f"{m}.py").is_file():
            tem.add(m)
            falta += re.findall(r"^(?:import|from) (\w+)", (AQUI / f"{m}.py").read_text(encoding="utf-8"), re.M)
    return sorted(f"{m}.py" for m in tem)


def kit(saida_, banco):
    """Zip que outro modelo usa sem conhecer o projeto: guia curto, menu, exemplos, clipes editáveis e o programa."""
    saida_ = Path(saida_)
    saida_.mkdir(parents=True, exist_ok=True)
    arq, r = saida_ / "kit_via_movimento.zip", "kit_via_movimento/"
    guia = (AQUI / "KIT.md").read_text(encoding="utf-8")
    with zipfile.ZipFile(arq, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(r + "LEIA-PRIMEIRO.md", guia)
        z.writestr(r + "MENU.md", menu(banco))
        z.writestr(r + "PROMPT-PARA-COLAR.md", "Cole isto num modelo que só conversa (sem rodar programa). Ele devolve só o pedido.\n\n---\n\n" + PROMPT + "\n\n" + menu(banco))
        for n, p in EXEMPLOS.items():
            z.writestr(f"{r}exemplos/{n}.json", json.dumps(p, ensure_ascii=False, indent=1))
        for f in arquivos_do_kit():
            z.write(AQUI / f, r + "programa/" + f)
        for d in ("banco", "personagens"):
            for f in sorted((AQUI / d).glob("*.json")):
                z.write(f, f"{r}programa/{d}/{f.name}")
        z.writestr(r + "programa/requirements.txt", "numpy\nPillow\n")
    return arq


EXEMPLOS = {"guarda": {"nome": "guarda", "quando": {"parado": "vigiar", "andando": "andar", "atacando": {"acao": "soco", "rosto": "raiva", "mao": "punho", "forca": "forte"}, "morrendo": "cair"}},
            "zumbi_lento": {"nome": "zumbi lento", "quando": {"parado": "respirar", "andando": {"acao": "zumbi", "rosto": "dor", "mao": "garra", "mude": ["braços mais altos"]},
                                                              "atacando": {"acao": "golpe", "ritmo": "lento", "mao": "garra"}, "morrendo": "cair"}}}
PROMPT = """Você escolhe animações para um personagem. NÃO escreva ângulos, tempos, código nem árvore de decisão: um programa faz isso.
Responda só com um JSON neste formato, usando apenas palavras do menu abaixo:

{"nome": "guarda", "quando": {
  "parado": "parado_atento",
  "andando": {"acao": "andar_normal", "rosto": "raiva"},
  "atacando": {"acao": "golpe_soco", "rosto": "raiva", "mao": "punho", "forca": "forte", "ritmo": "rapido", "mude": ["braço direito um pouco mais alto"]},
  "morrendo": "cair_de_joelhos"}}

Regras: "parado" sempre existe; em cada situação só a "acao" é obrigatória; na dúvida, deixe o campo de fora."""


def main(a):
    import via_mov
    banco = via_mov.abrir_banco(a.banco)
    if a.comando == "menu":
        print(menu(banco))
    elif a.comando == "kit":
        print("gravado", kit(a.saida, banco))
    elif a.comando == "mudar":
        n = a.alvo[0]
        if n not in banco:
            raise SystemExit(f"não há clipe chamado {n}; existem: {', '.join(sorted(banco))}")
        c, feito = mudar(vestir(banco[n], banco) if banco[n].get("composto") else banco[n], a.alvo[1:])
        Path(a.saida).mkdir(parents=True, exist_ok=True)
        via_mov.gravar_no_banco(c, a.saida)
        via_mov.ver_clipe(c, Path(a.saida) / f"{n}.mp4")
        print("\n".join([f"{n}: gravado em {a.saida}; o do banco não mudou", *("  " + f for f in feito)]))
    else:
        try:
            p = json.loads(Path(a.alvo[0]).read_text(encoding="utf-8"))
        except OSError:
            raise SystemExit(f"arquivo não encontrado: {a.alvo[0]}") from None
        except ValueError as e:
            raise SystemExit(f"{a.alvo[0]} não é um JSON válido ({e}). Confira vírgulas e aspas.") from None
        arq, recibo, tudo = gravar_atendido(p, banco, a.saida)
        print("\n".join(recibo))
        print(f"\nveja {Path(a.saida) / (arq.stem.removeprefix('personagem_') + '.mp4')} e RECIBO.md")
        if a.mod:
            via_mov.montar([arq], tudo, a.saida, arq.stem.removeprefix("personagem_"), "Personagem VIA")
