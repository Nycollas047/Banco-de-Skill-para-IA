"""Árvore de decisão: qual clipe toca em cada situação e como um passa para o outro. Não depende de jogo.

Um personagem é um .json:

    {"nome": "estalador", "descricao": "...", "mistura_s": 0.2, "arvore":
        {"se": "atacando",  "entao": {"clipe": "golpe_duplo", "mistura_s": 0.1}, "senao":
        {"se": "andando",   "entao": {"mistura": {"por": "velocidade", "0.3": "andar_arrastado", "1.5": "correr"}},
                            "senao": {"clipe": "parado_espreita"}}}}

Folha "clipe": toca um clipe. Folha "mistura": interpola entre clipes pelo valor de um sinal (andar → correr).
Clipe sem ciclo (golpe, susto) toca até o fim antes de a árvore decidir de novo.

`decidir` responde o que tocar; `Tocador` toca com as passagens; `controlador` traduz para o Minecraft Bedrock.
"""
import numpy as np

import clipe as cl

# sinal: (o que quer dizer, expressão no Minecraft Bedrock, é número?)
SINAIS = {
    "velocidade": ("m/s no chão", "query.ground_speed", True),
    "vida": ("0 a 1", "(query.health / math.max(query.max_health, 1.0))", True),
    "andando": ("está saindo do lugar", "(query.ground_speed > 0.15)", False),
    "atacando": ("o jogo mandou atacar", "(variable.attack_time > 0.0)", False),
    "com_alvo": ("tem alguém na mira", "query.has_target", False),
    "no_ar": ("sem chão embaixo", "!query.is_on_ground", False),
    "morto": ("acabou a vida", "!query.is_alive", False),
}


RITMO = (0.5, 2.0)        # o quanto um clipe de andar pode ser freado ou acelerado para seguir o chão


def _partes(condicao):
    """"vida < 0.3" → ("vida", "<", 0.3); "não andando" → ("andando", "==", 0); "andando" → ("andando", "==", 1)."""
    p = condicao.split()
    if len(p) == 2 and p[0] in ("não", "nao") and p[1] in SINAIS:
        return p[1], "==", 0.0
    if len(p) == 1 and p[0] in SINAIS and not SINAIS[p[0]][2]:
        return p[0], "==", 1.0
    if len(p) == 3 and p[0] in SINAIS and SINAIS[p[0]][2] and p[1] in ("<", ">"):
        return p[0], p[1], float(p[2])
    raise ValueError(f"condição '{condicao}' não serve. Use um de {', '.join(SINAIS)}, com 'não' na frente, "
                     "ou 'velocidade > 1.0' / 'vida < 0.3'")


def vale(condicao, sinais):
    s, op, x = _partes(condicao)
    v = float(sinais.get(s, 1.0 if s == "vida" else 0.0))
    return v < x if op == "<" else v > x if op == ">" else bool(v) == bool(x)


def decidir(no, sinais):
    """(folha, [condições que levaram a ela])."""
    motivo = []
    while "se" in no:
        sim = vale(no["se"], sinais)
        motivo.append(no["se"] if sim else f"não ({no['se']})")
        no = no["entao"] if sim else no["senao"]
    return no, motivo


def folhas(no, caminho=()):
    """[(folha, ((condição, verdadeira?), ...))] na ordem em que a árvore pergunta."""
    if "se" not in no:
        return [(no, caminho)]
    return folhas(no["entao"], (*caminho, (no["se"], True))) + folhas(no["senao"], (*caminho, (no["se"], False)))


def nome_da_folha(f):
    return f["clipe"] if "clipe" in f else "_".join(v for k, v in f["mistura"].items() if k != "por")


def pontos(f):
    """[(valor do sinal, clipe)] em ordem, de uma folha de mistura."""
    return sorted((float(k), v) for k, v in f["mistura"].items() if k != "por")


def conferir(personagem, banco):
    """[erros] da árvore: condição que não existe, clipe que não está no banco, ramo faltando."""
    erros = [f"falta '{c}'" for c in ("nome", "descricao", "arvore") if c not in personagem]
    if erros:
        return erros

    def olhar(no, onde):
        if "se" in no:
            try:
                _partes(no["se"])
            except ValueError as e:
                erros.append(f"{onde}: {e}")
            for r in ("entao", "senao"):
                if r not in no:
                    erros.append(f"{onde}: falta '{r}' em '{no['se']}'")
                else:
                    olhar(no[r], f"{onde} > {no['se']}={r}")
        elif "clipe" in no:
            if no["clipe"] not in banco:
                erros.append(f"{onde}: o clipe '{no['clipe']}' não está no banco ({', '.join(sorted(banco))})")
        elif "mistura" in no and no["mistura"].get("por") in SINAIS and len(no["mistura"]) >= 3:
            for v, c in pontos(no):
                if c not in banco:
                    erros.append(f"{onde}: o clipe '{c}' não está no banco")
                elif not banco[c]["ciclo"]:
                    erros.append(f"{onde}: '{c}' não é ciclo e não pode entrar numa mistura")
        else:
            erros.append(f"{onde}: folha precisa de 'clipe' ou de 'mistura' com 'por' e dois clipes")
    olhar(personagem["arvore"], "árvore")
    return erros


class Tocador:
    """Toca o personagem quadro a quadro: pergunta à árvore, avança o clipe e mistura na passagem."""

    def __init__(self, personagem, banco):
        self.p, self.banco = personagem, banco
        self.folha, self.t, self.antes, self.passagem, self.motivo = None, 0.0, None, 0.0, []

    def _pose(self, folha, t, sinais):
        if "clipe" in folha:
            return cl.avaliar(self.banco[folha["clipe"]], t)[0]
        ps = pontos(folha)
        x = np.clip(float(sinais.get(folha["mistura"]["por"], 0)), ps[0][0], ps[-1][0])
        i = int(np.clip(np.searchsorted([v for v, _ in ps], x, "right") - 1, 0, len(ps) - 2))
        w = (x - ps[i][0]) / (ps[i + 1][0] - ps[i][0])
        # mesma fase nos dois: pé esquerdo com pé esquerdo
        a, b = (cl.avaliar(self.banco[c], t % 1.0 * self.banco[c]["duracao_s"])[0] for _, c in ps[i:i + 2])
        return (1 - w) * a + w * b

    def _avanco(self, folha, dt, sinais):
        """Quanto o clipe anda neste quadro. Quem anda no chão segue a velocidade real, para o pé não patinar."""
        v = float(sinais.get("velocidade", 0))
        if "clipe" in folha:
            c = self.banco[folha["clipe"]]
            return dt * (np.clip(v / c["velocidade_m_s"], *RITMO) if c["velocidade_m_s"] > 0.05 and v > 0 else 1.0)
        ps = pontos(folha)
        x = float(sinais.get(folha["mistura"]["por"], 0))
        passada = np.interp(x, [v for v, _ in ps], [self.banco[c]["velocidade_m_s"] * self.banco[c]["duracao_s"] for _, c in ps])
        return dt * v / passada if passada > 0.05 and v > 0 else dt / np.interp(x, [v for v, _ in ps], [self.banco[c]["duracao_s"] for _, c in ps])

    def passo(self, sinais, dt):
        """(rotações, deslocamento) deste quadro."""
        preso = self.folha is not None and "clipe" in self.folha and not self.banco[self.folha["clipe"]]["ciclo"] \
            and self.t < self.banco[self.folha["clipe"]]["duracao_s"]
        nova, motivo = decidir(self.p["arvore"], sinais)
        if self.folha is None:
            self.folha, self.motivo = nova, motivo
        elif nova is not self.folha and not preso:
            self.antes = (self.folha, self.t)
            self.passagem = self.dura = nova.get("mistura_s", self.p.get("mistura_s", 0.2))
            self.folha, self.t, self.motivo = nova, 0.0, motivo
        self.v = self._pose(self.folha, self.t, sinais)                     # as curvas, para quem desenha o rosto
        r, d = cl.para_rotacoes(self.v)
        if self.antes:
            import esqueleto
            w = 1 - self.passagem / max(self.dura, 1e-6)
            w = w * w * (3 - 2 * w)
            va = self._pose(*self.antes, sinais)
            ra, da = cl.para_rotacoes(va)
            self.v = (1 - w) * va + w * self.v
            r, d = {n: esqueleto._slerp(ra[n], r[n], w) for n in r}, (1 - w) * da + w * d
            self.antes = (self.antes[0], self.antes[1] + self._avanco(self.antes[0], dt, sinais))
            self.passagem -= dt
            if self.passagem <= 0:
                self.antes = None
        self.t += self._avanco(self.folha, dt, sinais)
        return r, d


def _molang(condicao, verdadeira):
    s, op, x = _partes(condicao)
    e = SINAIS[s][1]
    e = f"({e} {op} {x})" if op != "==" else e if x else f"!{e}"
    return e if verdadeira else f"!({e})"


def controlador(personagem, banco):
    """{id: controlador de animação do Bedrock}: um estado por folha; de qualquer estado vai para a folha que a
    árvore escolher. Folha sem ciclo só sai quando termina."""
    fs = folhas(personagem["arvore"])
    nomes, estados = [], {}
    for f, _ in fs:                                                       # a mesma folha pode aparecer em dois ramos
        n = nome_da_folha(f)
        while n in nomes:
            n += "_b"
        nomes.append(n)
    quando = [" && ".join(_molang(c, v) for c, v in caminho) or "1.0" for _, caminho in fs]
    for i, (f, _) in enumerate(fs):
        espera = "query.all_animations_finished && " if "clipe" in f and not banco[f["clipe"]]["ciclo"] else ""
        if "clipe" in f:
            anima = [f["clipe"]]
        else:                                                             # cópia própria, para andar em fase (ver tempo)
            ps, e = pontos(f), SINAIS[f["mistura"]["por"]][1]
            anima = []
            for k, (v, c) in enumerate(ps):
                sobe = f"math.clamp(({e} - {ps[k - 1][0]}) / {round(v - ps[k - 1][0], 4)}, 0.0, 1.0)" if k else None
                desce = f"(1.0 - math.clamp(({e} - {v}) / {round(ps[k + 1][0] - v, 4)}, 0.0, 1.0))" if k < len(ps) - 1 else None
                anima.append({f"{c}_m": " * ".join(x for x in (sobe, desce) if x)})
        estados[nomes[i]] = {
            "animations": anima,
            "transitions": [{nomes[k]: f"{espera}{quando[k]}"} for k in range(len(fs)) if k != i],
            "blend_transition": f.get("mistura_s", personagem.get("mistura_s", 0.2))}
    return {f"controller.animation.via.{personagem['nome']}": {"initial_state": nomes[-1], "states": estados}}


def tempo(clipe, folha=None, banco=None):
    """Expressão do Bedrock que avança o clipe: seguindo o chão se ele anda, no ritmo próprio da entidade se não."""
    if folha:
        ps = pontos(folha)
        (a, ca), (b, cb) = ps[0], ps[-1]
        pa, pb = (banco[c]["velocidade_m_s"] * banco[c]["duracao_s"] for c in (ca, cb))
        if min(pa, pb) > 0.05:
            e = f"math.clamp(({SINAIS[folha['mistura']['por']][1]} - {a}) / {round(b - a, 4)}, 0.0, 1.0)"
            return f"query.anim_time + query.delta_time * {clipe['duracao_s']} * query.ground_speed / ({pa:.3f} + {pb - pa:.3f} * {e})"
    if clipe["velocidade_m_s"] > 0.05:
        return (f"query.anim_time + query.delta_time * math.clamp(query.ground_speed / {clipe['velocidade_m_s']}, "
                f"{RITMO[0]}, {RITMO[1]})")
    return "query.anim_time + query.delta_time * variable.via_ritmo"


def clipes_usados(personagem):
    """Nomes dos clipes da árvore, sem repetir."""
    saida = []
    for f, _ in folhas(personagem["arvore"]):
        for c in [f["clipe"]] if "clipe" in f else [c for _, c in pontos(f)]:
            if c not in saida:
                saida.append(c)
    return saida


def em_texto(no, recuo=0):
    """A árvore em linhas, para ler."""
    e = "  " * recuo
    if "se" not in no:
        return [f"{e}→ {nome_da_folha(no)}" + (f" (mistura por {no['mistura']['por']})" if "mistura" in no else "")]
    return [f"{e}{no['se']}?", *[x for x in em_texto(no["entao"], recuo + 1)], f"{e}senão:", *em_texto(no["senao"], recuo + 1)]
