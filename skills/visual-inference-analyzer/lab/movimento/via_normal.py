"""A única porta da VIA Movimento para a VIA normal. Nenhum outro arquivo daqui importa `via` nem adivinha onde ela está.

Procura, nesta ordem: a variável VIA_PASTA; a skill em volta (laboratório dentro da VIA); uma skill vizinha chamada
visual-inference-analyzer (as duas instaladas lado a lado). Sem nenhuma, o que não depende dela continua funcionando.

`USADAS` é o contrato de dentro: as funções da VIA que este laboratório chama, com os argumentos que passa. `conferir()` diz o que
mudou. Assim uma VIA nova que troque algo avisa aqui, com nome, e não no meio de uma captura.
"""
import functools
import importlib
import inspect
import os
import re
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
NOME = "visual-inference-analyzer"
MINIMA = (5, 14)
# módulo: {função: argumentos que precisam continuar existindo, na ordem em que são passados}
USADAS = {
    "via.core": {"to_luma": ("rgb",)},
    "via.perspective": {"solve": ("luma", "spec", "reach")},
    "via.analyzers.optical_flow": {"grid_points": ("width", "height", "step"), "pyramid": ("luma",), "track": ("pyr_a", "pyr_b", "points", "initial")},
    "via.analyzers.registration": {"_fit_homography": (), "_params": (), "_source_coordinates": (), "estimate_similarity": (), "warp_to_reference": ()},
}


class SemVia(SystemExit):
    """A VIA normal não está ao alcance, ou é uma versão que não combina."""


def pasta():
    """A pasta da VIA normal, ou None."""
    if os.environ.get("VIA_PASTA"):
        candidatas = [Path(os.environ["VIA_PASTA"])]                    # quem aponta escolhe: errado aqui não cai em outra sem avisar
    else:
        candidatas = [AQUI.parents[1], AQUI.parent / NOME, *(p / NOME for p in AQUI.parents[1:4])]
    return next((p for p in candidatas if (p / "scripts" / "via" / "__init__.py").is_file()), None)


def versao(onde=None):
    onde = onde or pasta()
    achado = re.search(r'__version__ = "([\d.]+)"', (onde / "scripts" / "via" / "__init__.py").read_text(encoding="utf-8")) if onde else None
    return tuple(int(x) for x in achado.group(1).split(".")) if achado else None


def combina(v):
    return bool(v) and v[0] == MINIMA[0] and v[:2] >= MINIMA


def script(nome="analyze_visual_inference.py"):
    """Caminho de um comando da VIA normal."""
    onde = pasta()
    if not onde:
        raise SemVia(_falta())
    return onde / "scripts" / nome


def _falta():
    onde = os.environ.get("VIA_PASTA")
    return (f"VIA_PASTA aponta para {onde}, e ali não está a VIA normal." if onde else "Não achei a VIA normal.") + \
        f" Deixe a pasta {NOME} ao lado desta, ou aponte com VIA_PASTA=/caminho/da/skill. Sem ela funcionam: menu, pedir, mudar, kit, ver, medir, " \
        "montar, mao3d, corpo3d e blocos."


@functools.lru_cache
def modulo(nome):
    """Um módulo da VIA normal (`via.analyzers.optical_flow`), ou uma explicação."""
    onde = pasta()
    if not onde:
        raise SemVia(_falta())
    v = versao(onde)
    if not combina(v):
        raise SemVia(f"A VIA em {onde} é a {'.'.join(map(str, v)) if v else 'versão desconhecida'}; este laboratório foi feito para a {MINIMA[0]}.{MINIMA[1]} ou mais nova da série {MINIMA[0]}.")
    lugar = str(onde / "scripts")
    ja = sys.modules.get("via")
    if ja is not None and not str(getattr(ja, "__file__", "")).startswith(lugar):
        raise SemVia(f"Outra cópia da VIA já foi carregada ({ja.__file__}). Rode um comando de cada vez, com uma VIA só.")
    if lugar not in sys.path:
        sys.path.append(lugar)                                          # no fim: um nome igual daqui continua ganhando
    try:
        return importlib.import_module(nome)
    except ImportError as e:
        raise SemVia(f"A VIA em {onde} não tem mais {nome} ({e}). Use outra versão, ou atualize via_normal.py.") from None


class _Preguicoso:
    """Parece o módulo, mas só procura a VIA no primeiro uso: importar um arquivo daqui nunca exige a VIA."""

    def __init__(self, nome):
        self._nome = nome

    def __getattr__(self, atributo):
        if atributo.startswith("__"):                                    # pergunta do Python, não de quem usa
            raise AttributeError(atributo)
        return getattr(modulo(self._nome), atributo)


optical_flow = _Preguicoso("via.analyzers.optical_flow")
perspective = _Preguicoso("via.perspective")
registration = _Preguicoso("via.analyzers.registration")
core = _Preguicoso("via.core")


def conferir():
    """[o que mudou na VIA e quebraria algo aqui]. Vazio = combina."""
    erros = []
    for nome, funcoes in USADAS.items():
        try:
            m = modulo(nome)
        except SemVia as e:
            return [*erros, str(e)]
        for f, args in funcoes.items():
            if not callable(getattr(m, f, None)):
                erros.append(f"{nome}.{f} não existe mais")
                continue
            tem = list(inspect.signature(getattr(m, f)).parameters)
            if tuple(tem[:len(args)]) != args:
                erros.append(f"{nome}.{f} agora recebe ({', '.join(tem)}); aqui se passa ({', '.join(args)}, ...)")
    return erros


def precisa(biblioteca, instalar=None):
    """Importa uma biblioteca opcional ou diz, em português, o que instalar."""
    try:
        return importlib.import_module(biblioteca)
    except ImportError:
        raise SystemExit(f"Falta a biblioteca opcional {biblioteca}: pip install {instalar or biblioteca}") from None
