"""One folder per project, one folder per stage, and one next step at a time.

Made for long jobs, for a chat that was changed half way, and for models that lose track. The state lives in files,
not in the memory of whoever works: ``LEIA-PRIMEIRO.md`` says where things stand and what comes next. Steps that a
file can prove are checked by looking at the file, never by taking somebody's word. Steps that need eyes or a
person's decision ask for a written answer. Nothing is ever deleted, and imports copy.

Each problem found is an *item* of its own, so that fixing one of five cannot pass for the whole job: an item is
closed by a proof file made after the fix, or set aside with the person's own words, and ``finish`` refuses
while one is open.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

from via.core import ValidationError

STATE, README, SHEET = "estado.json", "LEIA-PRIMEIRO.md", "ETAPA.md"
IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_MIN_NOTE = 15
_PLAN = ("problema", "mudanca", "risco", "verificacao")
_TOOL = "python3 scripts/workspace.py"
_PRIORITIES = ("P0", "P1", "P2")
_OPEN = ("aberto", "corrigido")
_CLOSED = ("conferido", "adiado", "descartado")
_LOCK, _LOCK_WAIT_S = ".trava", 120.0  # one command at a time writes the workspace


def _slug(text: str) -> str:
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    plain = re.sub(r"[^a-z0-9]+", "-", plain).strip("-")
    if not plain:
        raise ValidationError("bad_name", "Use um nome com letras ou números.")
    return plain[:60]


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def _note(text: str | None, what: str) -> str:
    text = " ".join((text or "").split())
    if len(text) < _MIN_NOTE:
        raise ValidationError("note_needed", f"{what}: escreva o que foi visto ou decidido em --note (mínimo {_MIN_NOTE} letras). 'ok' não serve.")
    return text


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_inside(root: Path, stages: list[Any]) -> None:
    """A workspace received from someone else must not make VIA write anywhere but inside it."""
    home = root.resolve()
    for stage in stages:
        folder = stage.get("folder") if isinstance(stage, dict) else None
        target = (root / folder).resolve() if isinstance(folder, str) else home
        if target == home or not target.is_relative_to(home):
            raise ValidationError("outside_workspace", f"{STATE} aponta uma etapa para fora de {root}: {folder!r}. Nada foi gravado.")
    for entry in root.rglob("*"):
        if entry.is_symlink() and not entry.resolve().is_relative_to(home):
            raise ValidationError("outside_workspace", f"{entry} é um atalho para fora de {root}. Nada foi gravado.")


def _take(handle: int) -> None:
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _give_back(handle: int) -> None:
    if os.name == "nt":  # closing the file releases the lock elsewhere
        import msvcrt

        with contextlib.suppress(OSError):
            msvcrt.locking(handle, msvcrt.LK_UNLCK, 1)


@contextlib.contextmanager
def locked(root: Path):
    """Hold the workspace for one whole command: agents working at once take turns, so none writes over another."""
    handle = os.open(root / _LOCK, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o666)
    try:
        deadline = time.monotonic() + _LOCK_WAIT_S
        while True:
            try:
                _take(handle)
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise ValidationError("busy", f"Outro comando está usando {root} há mais de {_LOCK_WAIT_S:.0f} s. Espere ele terminar e rode de novo.") from exc
                time.sleep(0.05)
        try:
            yield
        finally:
            _give_back(handle)
    finally:
        os.close(handle)


def _check_state(state: Any) -> None:
    """Refuse a damaged state with a clear message. Records missing from a stage come back empty, so they are asked again."""
    def need(ok: bool) -> None:
        if not ok:
            raise ValueError("bad state")

    need(isinstance(state, dict) and isinstance(state.get("stages"), list) and bool(state["stages"]))
    need(all(isinstance(state.get(k), str) for k in ("name", "goal", "created")))
    for stage in state["stages"]:
        need(isinstance(stage, dict))  # the folder itself is judged by _check_inside
        stage.setdefault("opened", state["created"])
        for key in ("plan", "notes", "skipped", "seen", "scenes_skipped", "kept"):
            need(isinstance(stage.setdefault(key, {}), dict))
    need(isinstance(state.get("protected", []), list))
    for guarded in state.get("protected", []):
        need(isinstance(guarded, dict) and isinstance(guarded.get("name"), str) and isinstance(guarded.get("scene"), str))
    need(isinstance(state.get("items", []), list))
    for item in state.get("items", []):  # ids become file names: nothing else is accepted
        need(isinstance(item, dict) and re.fullmatch(r"i\d{2,4}", item.get("id", "")) is not None)
        need(item.get("status") in _OPEN + _CLOSED and item.get("priority") in _PRIORITIES)
        need(isinstance(item.get("text"), str) and isinstance(item.get("history"), list))


class Workspace:
    def __init__(self, root: Path, state: dict[str, Any]):
        self.root, self.state = root, state

    # -- reading and saving -------------------------------------------------------------------------
    @classmethod
    def open(cls, root: Path) -> "Workspace":
        path = root / STATE
        if not path.is_file():
            raise ValidationError("not_a_workspace", f"{root} não tem {STATE}. Crie com: {_TOOL} start {root} --name \"...\" --style ... --goal \"...\"")
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            _check_state(state)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValidationError("bad_state", f"{path} está danificado. Os arquivos das etapas continuam no lugar; não apague nada.") from exc
        _check_inside(root, state["stages"])
        return cls(root, state)

    def save(self) -> None:
        text = json.dumps(self.state, ensure_ascii=False, indent=2) + "\n"
        temp = self.root / f"{STATE}.{os.getpid()}.tmp"
        temp.write_text(text, encoding="utf-8")
        os.replace(temp, self.root / STATE)
        for index, stage in enumerate(self.state["stages"]):
            (self.folder(index) / SHEET).write_text(self.sheet(index), encoding="utf-8")
        (self.root / README).write_text(self.readme(), encoding="utf-8")

    @property
    def only_items(self) -> bool:
        return bool(self.state.get("only_items"))

    @property
    def items(self) -> list[dict[str, Any]]:
        return self.state.get("items", [])

    def item(self, ident: str) -> dict[str, Any]:
        for found in self.items:
            if found["id"] == ident:
                return found
        raise ValidationError("unknown_item", f"Itens: {', '.join(i['id'] for i in self.items) or 'nenhum'}.")

    def open_items(self) -> list[dict[str, Any]]:
        """Waiting for proof first, then the unfixed ones, most serious first."""
        return sorted((i for i in self.items if i["status"] in _OPEN), key=lambda i: (i["status"] != "corrigido", i["priority"], i["id"]))

    def tally(self) -> str:
        return f"{sum(i['status'] in _CLOSED for i in self.items)} de {len(self.items)} fechados"

    def may_change(self) -> str | None:
        """Why the project may not be changed yet, or None."""
        if self.only_items:
            return None
        if len(self.state["stages"]) == 1:
            return "a etapa 00 só registra como o projeto está. Abra a próxima etapa, escreva o plano e peça a aprovação"
        if any(s["key"] == "aprovacao" and s["status"] == "falta" for s in self.steps()):
            return "a pessoa ainda não aprovou o plano desta etapa"
        return None

    def folder(self, index: int = -1) -> Path:
        return self.root / self.state["stages"][index]["folder"]

    @property
    def stage(self) -> dict[str, Any]:
        return self.state["stages"][-1]

    def scenes(self, index: int = -1) -> dict[str, Path]:
        folder = self.folder(index) / "capturas"
        return {p.stem: p for p in sorted(folder.iterdir()) if p.suffix.lower() in IMAGES} if folder.is_dir() else {}

    def telemetry(self, index: int = -1) -> dict[str, Path]:
        folder = self.folder(index) / "telemetria"
        return {p.name: p for p in sorted(folder.iterdir()) if p.is_file()} if folder.is_dir() else {}

    # -- the checklist --------------------------------------------------------------------------------
    def steps(self, index: int = -1) -> list[dict[str, Any]]:
        """Each step: key, question, state (feito, falta, pulado), what is missing and the command that solves it."""
        stages = self.state["stages"]
        index = index % len(stages)
        stage, first = stages[index], index == 0
        notes, skipped, seen = stage["notes"], stage["skipped"], stage["seen"]
        here = self.scenes(index)
        d = shlex.quote(str(self.root))
        imported = bool(stage.get("imported"))
        out: list[dict[str, Any]] = []

        def step(key: str, text: str, missing: str | None, command: str) -> None:
            if imported and missing and key in ("plano", "aprovacao"):
                skipped_here = "trabalho importado: já estava feito"
                out.append({"key": key, "text": text, "status": "pulado", "missing": "", "command": "", "note": skipped_here})
                return
            status = "pulado" if key in skipped and missing else "falta" if missing else "feito"
            out.append({"key": key, "text": text, "status": status, "missing": missing or "", "command": command,
                        "note": skipped.get(key) if status == "pulado" else notes.get(key, "")})

        def written(key: str, text: str, missing: str, command: str | None = None) -> None:
            step(key, text, None if key in notes else missing, command or f'{_TOOL} done {d} {key} --note "..."')

        def listed() -> None:
            # Workspaces made before items existed keep the steps they had.
            if self.state["format"] >= 2:
                step("itens", "Cada problema encontrado virou um item", None if self.items else "nenhum item ainda (um por problema)",
                     f'{_TOOL} item {d} add "P1: o problema, onde está e como conferir"')

        if self.only_items:
            listed()
            return out
        if first:
            step("cenas", "As cenas de referência foram capturadas", None if here else "nenhuma captura ainda",
                 f"{_TOOL} add {d} PASTA_COM_CAPTURAS")
        else:
            plan = stage.get("plan") or {}
            lacking = [k for k in _PLAN if not plan.get(k)]
            step("plano", "Problema, mudança, risco e verificação estão escritos", f"falta: {', '.join(lacking)}" if lacking else None,
                 f'{_TOOL} plan {d} --problema "..." --mudanca "..." --risco "..." --verificacao "..."')
            written("aprovacao", "A pessoa dona do projeto aprovou", "mostre o plano a ela, espere a resposta e copie as palavras dela. Não altere o jogo antes")
            expected = self.scenes(0)
            absent = [n for n in expected if n not in here and n not in stage["scenes_skipped"]]
            step("cenas", "Todas as cenas de referência foram capturadas de novo", f"faltam {len(absent)}: {', '.join(absent)}" if absent else None,
                 f"{_TOOL} add {d} PASTA_COM_CAPTURAS")
            sizes = []
            for name, path in here.items():
                if name in expected:
                    with Image.open(path) as new, Image.open(expected[name]) as old:
                        if new.size != old.size:
                            sizes.append(f"{name} ({new.width}x{new.height}, era {old.width}x{old.height})")
            step("tamanho", "As capturas têm o mesmo tamanho da etapa 00", f"diferente em {', '.join(sizes)}" if sizes else None,
                 "Capture de novo na mesma resolução; não redimensione.")
            table = self.folder(index) / "comparacao" / "compare.json"
            newest = max((p.stat().st_mtime for p in here.values()), default=0.0)
            stale = "ainda não foi feita" if not table.is_file() else "é mais antiga que as capturas" if table.stat().st_mtime < newest else None
            number = "" if index == len(stages) - 1 else f" --stage {index}"
            step("comparar", "A comparação com a etapa anterior foi feita", stale, f"{_TOOL} compare {d}{number}")
            guarded = self.state.get("protected", [])
            if guarded:
                unlooked = [g["name"] for g in guarded if not self._looked_at(stage, g, here)]
                step("protegidos", "Cada recurso protegido foi olhado na captura nova", f"faltam: {', '.join(unlooked)}" if unlooked else None,
                     f'{_TOOL} kept {d} "{unlooked[0] if unlooked else "NOME"}" --note "o que você vê dele na captura nova"')
        unseen = [n for n in here if n not in seen or seen[n].get("sha") != _digest(here[n])]
        hint = ""
        if unseen and not first:
            hint = self._where(index, unseen[0])
        step("olhar", "Cada captura foi aberta e descrita", f"faltam {len(unseen)}; agora: {unseen[0]}{hint}" if unseen else None if here else "sem capturas",
             f'{_TOOL} see {d} {unseen[0] if unseen else "CENA"} --note "o que você vê, e o que está errado"')
        if first:
            written("achados", "Os problemas foram listados por importância", "junte o que viu e o que a VIA mediu, do mais grave ao mais leve")
            listed()
        else:
            written("piorou", "A pergunta \"o que piorou?\" foi respondida",
                    "toda mudança pode estragar outra coisa: contato com o chão, bordas, cor, leitura, desempenho. Se nada piorou, diga onde procurou")
            before = self.telemetry(index - 1)
            lost = [n for n in before if n not in self.telemetry(index)]
            step("desempenho", "O desempenho foi medido como na etapa anterior", f"faltam: {', '.join(lost[:4])}" if lost else None,
                 f"{_TOOL} add {d} PASTA_COM_TELEMETRIA")
            written("resumo", "O resultado está resumido", "diga o que melhorou, o que piorou e o que fica para depois")
        return out

    @staticmethod
    def _looked_at(stage: dict[str, Any], guarded: dict[str, str], here: dict[str, Path]) -> bool:
        """Confirmed on the capture that is there now: a new capture asks for a new look."""
        record = stage.get("kept", {}).get(guarded["name"])
        path = here.get(guarded["scene"])
        if record is None:
            return False
        return bool(record.get("removed")) or (path is not None and record.get("sha") == _digest(path))

    def _where(self, index: int, scene: str) -> str:
        table = self.folder(index) / "comparacao" / "compare.json"
        if not table.is_file():
            return ""
        from via.analyzers.local_change import sentence

        try:
            rows = json.loads(table.read_text(encoding="utf-8"))["scenes"]
            areas = next(r for r in rows if r["scene"] == scene)["local_changes"]["areas"]
        except (ValueError, KeyError, StopIteration):
            return ""
        return ". Olhe onde " + "; ".join(sentence(a) for a in areas[:3]) if areas else ". Nenhuma área mudou de forma visível"

    def next(self) -> dict[str, Any]:
        steps = self.steps()
        done = sum(s["status"] != "falta" for s in steps)
        todo = next((s for s in steps if s["status"] == "falta"), None)
        base = {"stage": self.stage["folder"], "progress": f"{done} de {len(steps)}"}
        if self.items:
            base["items"] = self.tally()
        if todo is None and self.open_items():
            return {**base, "finished": False, **self._next_item()}
        if todo is None and self.only_items:
            return {**base, "finished": True, "do": "Todos os itens fechados. Rode finish e cole o relatório na resposta.",
                    "command": _here(f'{_TOOL} finish {shlex.quote(str(self.root))}')}
        if todo is None:
            return {**base, "finished": True, "do": "Etapa completa. Mostre o resumo à pessoa e pergunte se há uma próxima etapa.",
                    "command": _here(f'{_TOOL} stage {shlex.quote(str(self.root))} "nome da próxima etapa"')}
        return {**base, "finished": False, "step": todo["key"], "goal": todo["text"], "missing": todo["missing"], "command": _here(todo["command"]),
                "rule": "Faça só este passo. Depois rode 'next' de novo."}

    def _next_item(self) -> dict[str, Any]:
        item, d = self.open_items()[0], shlex.quote(str(self.root))
        head = {"step": item["id"], "goal": f"{item['priority']}: {item['text']}",
                "rule": "Há itens abertos: o trabalho NÃO terminou. Trate só este e rode 'next' de novo."}
        if item["status"] == "corrigido":
            how = f" Como conferir: {item['check']}." if item.get("check") else ""
            return {**head, "missing": f"corrigido, falta a prova: um arquivo feito depois da correção.{how}",
                    "command": _here(f'{_TOOL} item {d} verify {item["id"]} --proof ARQUIVO --note "o que a prova mostra"')}
        blocked = self.may_change()
        if blocked:
            command = f'{_TOOL} stage {d} "nome da próxima etapa"' if len(self.state["stages"]) == 1 else f"{_TOOL} next {d}"
            return {**head, "missing": f"aberto; {blocked}", "command": _here(command)}
        note = "" if self.only_items else " Se a mudança aprovada não cobre este item, abra uma etapa nova."
        return {**head, "missing": f"aberto.{note}", "command": _here(f'{_TOOL} item {d} fixed {item["id"]} --note "o que foi mudado"')}

    def item_lines(self) -> list[str]:
        lines = []
        for item in sorted(self.items, key=lambda i: (i["priority"], i["id"])):
            box = "[x]" if item["status"] in _CLOSED else "[ ]"
            last = item["history"][-1]
            tail = "" if item["status"] == "aberto" else f": {_cell(last['note'])}"
            if item["status"] == "conferido":
                tail += f" (prova: {item['proof']})"
            if item["status"] in ("adiado", "descartado"):
                tail += f" (a pessoa disse: {_cell(last.get('person', ''))})"
            lines.append(f"- {box} **{item['id']} {item['priority']}** {_cell(item['text'])} — *{item['status']}*{tail}")
        return lines

    # -- pages for people ----------------------------------------------------------------------------
    def coverage(self) -> tuple[list[str], list[tuple[str, list[str]]]]:
        stages = range(len(self.state["stages"]))
        names = sorted({n for i in stages for n in self.scenes(i)})
        reference = self.scenes(0)

        def mark(name: str, i: int) -> str:
            if name in self.scenes(i):
                return "sim"
            return "—" if name not in reference else "pulada" if name in self.state["stages"][i]["scenes_skipped"] else "**falta**"

        marks = [(n, [mark(n, i) for i in stages]) for n in names]
        return [s["folder"][:2] for s in self.state["stages"]], marks

    def readme(self) -> str:
        s, now = self.state, self.next()
        style = [] if self.only_items else [f"- **Estilo:** `{s['style']}`"]
        lines = [f"# {s['name']}: leia primeiro", "", f"Página gerada pela VIA em {_now()}. Não edite aqui: ela é refeita a cada passo.", "",
                 f"- **Objetivo:** {s['goal']}", *style, f"- **Etapa atual:** `{now['stage']}` ({now['progress']} passos)", "",
                 "## Próximo passo", ""]
        if now["finished"]:
            lines += [now["do"], ""]
        else:
            lines += [f"**{now['goal']}.** {now['missing'][:1].upper() + now['missing'][1:]}.", ""]
        command = now["command"].replace(_here(_TOOL), _TOOL)
        lines += ["```bash", command, "```", "", "Os comandos partem da pasta da skill. Perdeu o fio? Rode:", "", "```bash", f"{_TOOL} next {shlex.quote(str(self.root))}", "```", ""]
        if self.items:
            lines += [f"## Itens ({self.tally()})", "", *self.item_lines(), ""]
        if self.only_items:
            return "\n".join(lines) + "\n"
        lines += ["## Etapas", "",
                  "| Etapa | Passos | O que mudou | O que piorou |", "|---|---|---|---|"]
        for i, stage in enumerate(s["stages"]):
            steps = self.steps(i)
            done = sum(x["status"] != "falta" for x in steps)
            changed = (stage.get("plan") or {}).get("mudanca") or stage["notes"].get("resumo") or stage["notes"].get("achados") or "—"
            lines.append(f"| [{stage['folder']}](./{stage['folder']}/{SHEET}) | {done} de {len(steps)} | {_cell(changed)} | {_cell(stage['notes'].get('piorou') or ('—' if i == 0 else 'não respondido'))} |")
        heads, marks = self.coverage()
        if marks:
            lines += ["", "## Cenas capturadas em cada etapa", "", "| Cena | " + " | ".join(heads) + " |", "|---|" + "---|" * len(heads)]
            lines += [f"| {name} | " + " | ".join(row) + " |" for name, row in marks]
            lines += ["", "Cena em falta é cena que ninguém conferiu: pode ter quebrado sem aviso. Traço: cena extra, que não está na etapa 00."]
        lines += ["", "## Onde fica cada coisa", "", "| Pasta | Conteúdo |", "|---|---|", "| `NN-nome/capturas/` | imagens, com o mesmo nome em todas as etapas |",
                  "| `NN-nome/telemetria/` | CSV e JSON de desempenho |", "| `NN-nome/comparacao/` | tabela e mapas contra a etapa anterior |",
                  f"| `NN-nome/{SHEET}` | checklist e anotações da etapa |", f"| `{STATE}` | memória da ferramenta; não edite à mão |"]
        return "\n".join(lines) + "\n"

    def sheet(self, index: int) -> str:
        stage = self.state["stages"][index]
        lines = [f"# Etapa {stage['folder']}", "", f"Aberta em {stage['opened']}.", ""]
        if stage.get("plan"):
            words = {"problema": "Problema", "mudanca": "Mudança", "risco": "Risco", "verificacao": "Verificação"}
            lines += ["## Plano", "", *(f"- **{words[k]}:** {stage['plan'].get(k, '')}" for k in _PLAN), ""]
        lines += ["## Checklist", ""]
        for step in self.steps(index):
            box = "[x]" if step["status"] == "feito" else "[ ]"
            tail = f" Falta: {step['missing']}." if step["status"] == "falta" else f" **Pulado:** {step['note']}" if step["status"] == "pulado" else f" {step['note']}" if step["note"] else ""
            lines.append(f"- {box} **{step['text']}.**{tail}")
        if stage["seen"]:
            lines += ["", "## O que foi visto em cada cena", "", "| Cena | Observação |", "|---|---|", *(f"| {n} | {_cell(v['note'])} |" for n, v in sorted(stage["seen"].items()))]
        if stage["scenes_skipped"]:
            lines += ["", "## Cenas não capturadas", "", *(f"- {n}: {why}" for n, why in stage["scenes_skipped"].items())]
        return "\n".join(lines) + "\n"


def _here(command: str) -> str:
    """The same command, runnable from any folder when the skill is not the current one."""
    if Path("scripts/workspace.py").is_file():
        return command
    return command.replace("scripts/workspace.py", shlex.quote(str(Path(__file__).resolve().parents[1] / "workspace.py")))


def _cell(text: str) -> str:
    text = text.replace("|", "/")
    return text if len(text) <= 160 else text[:157] + "..."


def _new_stage(number: int, name: str) -> dict[str, Any]:
    return {"folder": f"{number:02d}-{_slug(name)}", "opened": _now(), "plan": {}, "notes": {}, "skipped": {}, "seen": {}, "scenes_skipped": {}, "kept": {}}


def _make_folders(folder: Path) -> None:
    for name in ("capturas", "telemetria", "comparacao"):
        (folder / name).mkdir(parents=True, exist_ok=True)


def start(root: Path, name: str, goal: str, style: str | None, only_items: bool = False) -> Workspace:
    from via.diagnostics import SUPPORTED_STYLES

    if (root / STATE).exists():
        raise ValidationError("already_exists", f"{root} já existe. Continue com: {_TOOL} next {root}")
    if not only_items and (style not in SUPPORTED_STYLES or style == "auto"):
        raise ValidationError("bad_style", f"Declare o estilo: {', '.join(s for s in SUPPORTED_STYLES if s != 'auto')}.")
    work = Workspace(root, {"format": 2, "name": name.strip(), "goal": _note(goal, "Objetivo"), "style": style, "created": _now(),
                            "stages": [_new_stage(0, "itens" if only_items else "antes")], "items": []})
    if only_items:
        work.state["only_items"] = True
        work.folder().mkdir(parents=True, exist_ok=True)
    else:
        _make_folders(work.folder())
    work.save()
    return work


def add(work: Workspace, sources: list[Path], scene: str | None = None) -> dict[str, Any]:
    """Copy captures and logs into the current stage. A file already there with other content is refused, not replaced."""
    files: list[Path] = []
    for source in sources:
        if source.is_dir():
            files += [p for p in sorted(source.iterdir()) if p.is_file()]
        elif source.is_file():
            files.append(source)
        else:
            raise ValidationError("not_found", f"Não encontrei: {source}")
    if scene and len(files) != 1:
        raise ValidationError("bad_value", "--scene serve para um arquivo por vez.")
    copied, same, ignored, planned = [], [], [], []
    for path in files:
        kind = path.suffix.lower()
        if kind in IMAGES:
            target = work.folder() / "capturas" / (_slug(scene or path.stem).replace("-", "_") + kind)
        elif kind in {".csv", ".json"}:
            target = work.folder() / "telemetria" / path.name
        else:
            ignored.append(path.name)
            continue
        if target.exists() and _digest(target) == _digest(path):
            same.append(target.name)
        elif target.exists() or any(t == target for _, t in planned) or (kind in IMAGES and target.stem in work.scenes()):
            raise ValidationError("already_there", f"{target.name} já existe nesta etapa com outro conteúdo. Nada foi copiado. "
                                  "Abra uma etapa nova, ou mova você mesmo o arquivo antigo.")
        else:
            planned.append((path, target))
    for path, target in planned:
        shutil.copy2(path, target)
        os.utime(target)
        copied.append(target.name)
    repeated = []
    if len(work.state["stages"]) > 1:
        old = work.scenes(-2)
        repeated = [n for n, p in work.scenes().items() if n in old and _digest(p) == _digest(old[n])]
    work.save()
    out = {"copied": copied, "already_there": same, "ignored": ignored}
    if repeated:
        out["warning"] = f"Idênticas à etapa anterior, byte a byte: {', '.join(repeated)}. Confira se foram mesmo capturadas de novo."
    return out


def compare(work: Workspace, index: int | None = None) -> dict[str, Any]:
    from via import batch

    index = len(work.state["stages"]) - 1 if index is None else index
    if not 0 < index < len(work.state["stages"]):
        raise ValidationError("nothing_to_compare", "A etapa 00 é a referência: compare da etapa 01 em diante.")
    if not work.scenes(index):
        raise ValidationError("no_captures", "Esta etapa ainda não tem capturas.")
    out_dir = work.folder(index) / "comparacao"
    result = batch.compare_dirs(work.folder(index - 1) / "capturas", work.folder(index) / "capturas", passthrough=["--same-camera", "--style", work.state["style"]],
                                same_camera=True, scene=None, out_dir=out_dir, auto_regions=False, overwrite=True)
    with contextlib.redirect_stdout(io.StringIO()):  # the table goes to the file; here only what was written
        batch.write_outputs(result, out_dir, False, "pt")
    work.save()
    return {"written": str(out_dir / "compare.md"), "scenes": [r["scene"] for r in result["scenes"]], "not_compared": result["only_before"], "errors": result["errors"]}


def import_old(work: Workspace, stages: list[str]) -> dict[str, Any]:
    """Copy folders of an earlier, unorganised job: NAME=PATH, in order. The first fills stage 00."""
    pairs = []
    for item in stages:
        name, _, path = item.partition("=")
        if not path or not Path(path).is_dir():
            raise ValidationError("bad_value", f"Use NOME=PASTA com uma pasta que exista: {item}")
        _slug(name)
        pairs.append((name, Path(path)))
    if len(work.state["stages"]) > 1 or work.scenes():
        raise ValidationError("not_empty", "A importação só vale para um espaço recém-criado.")
    report = []
    for number, (name, path) in enumerate(pairs):
        if number:
            work.state["stages"].append(_new_stage(number, name))
            _make_folders(work.folder())
        work.stage["imported"] = str(path)
        clean = next((path / n for n in ("captures_clean", "capturas_limpas", "capturas", "captures") if (path / n).is_dir()), path)
        found = add(work, [clean])
        logs = next((path / n for n in ("telemetry", "telemetria") if (path / n).is_dir()), None)
        if logs:
            found["copied"] += add(work, [logs])["copied"]
        report.append({"stage": work.stage["folder"], "from": str(path), "copied": len(found["copied"]), "ignored": found["ignored"]})
    work.save()
    return {"stages": report, "originals": "intactos: tudo foi copiado, nada foi movido nem apagado"}


# -- items: one per problem --------------------------------------------------------------------------


def add_items(work: Workspace, texts: list[str], priority: str | None, check: str | None) -> dict[str, Any]:
    """Register problems. ``P0: text`` sets the priority of one; all or none are added."""
    if not texts:
        raise ValidationError("bad_value", 'Escreva o problema: item PASTA add "P1: o que está errado e onde"')
    if check and len(texts) > 1:
        raise ValidationError("bad_value", "--check vale para um item por vez.")
    known = {" ".join(i["text"].lower().split()) for i in work.items}
    new = []
    for raw in texts:
        match = re.match(r"\s*(P[012])\s*:\s*", raw, re.IGNORECASE)
        level = match.group(1).upper() if match else (priority or "P1")
        text = " ".join((raw[match.end():] if match else raw).split())
        if len(text) < _MIN_NOTE:
            raise ValidationError("note_needed", f'Item curto demais: "{text}". Diga o que está errado e onde '
                                  f"(mínimo {_MIN_NOTE} letras). Nada foi registrado.")
        if " ".join(text.lower().split()) in known:
            raise ValidationError("already_there", f"Item repetido: {text}. Nada foi registrado.")
        known.add(" ".join(text.lower().split()))
        number = len(work.items) + len(new) + 1
        new.append({"id": f"i{number:02d}", "priority": level, "text": text, "check": " ".join((check or "").split()),
                    "status": "aberto", "proof": "", "proof_sha": "",
                    "history": [{"when": _now(), "to": "aberto", "note": text}]})
    work.state.setdefault("items", []).extend(new)
    return {"added": [f"{i['id']} {i['priority']}: {i['text']}" for i in new]}


def _move(item: dict[str, Any], status: str, note: str, **extra: Any) -> None:
    item["status"] = status
    item["history"].append({"when": _now(), "to": status, "note": note, **extra})


def fix_item(work: Workspace, ident: str, note: str | None) -> dict[str, Any]:
    item = work.item(ident)
    if item["status"] != "aberto":
        raise ValidationError("wrong_status", f"{ident} está {item['status']}. Para mexer de novo: item PASTA reopen {ident} --note \"por quê\".")
    blocked = work.may_change()
    if blocked:
        raise ValidationError("too_early", f"Antes de corrigir: {blocked}.")
    _move(item, "corrigido", _note(note, ident))
    item["fixed_at"] = time.time()
    return {"item": f"{ident}: corrigido, ainda não conferido"}


def _check_proof(proof: Path) -> None:
    """A proof has to hold something: a picture that opens, or a file with some text. What it shows is still the reader's to check."""
    if proof.suffix.lower() in IMAGES:
        try:
            with Image.open(proof) as picture:
                picture.verify()
        except Exception as exc:  # Pillow raises many kinds on a broken file
            raise ValidationError("proof_needed", f"{proof.name} não abre como imagem. Capture de novo.") from exc
        return
    with proof.open("rb") as handle:
        head = handle.read(4096)
    if len(b"".join(head.split())) < _MIN_NOTE:
        raise ValidationError("proof_needed", f"{proof.name} tem quase nada dentro (menos de {_MIN_NOTE} letras). Use a saída do teste, a comparação ou a captura nova.")


def _lost_proofs(work: Workspace) -> list[str]:
    """Items closed by a proof that is no longer there, or that changed after it closed the item."""
    home, lost = work.root.resolve(), []
    for item in work.items:
        if item["status"] != "conferido":
            continue
        path = (work.root / str(item.get("proof") or ".")).resolve()
        if not path.is_relative_to(home) or not path.is_file() or _digest(path) != item.get("proof_sha"):
            lost.append(item["id"])
    return lost


def verify_item(work: Workspace, ident: str, proof: Path | None, note: str | None) -> dict[str, Any]:
    """Close an item with a file made after the fix; a copy of it is kept inside the workspace."""
    item = work.item(ident)
    if item["status"] != "corrigido":
        raise ValidationError("wrong_status", f"{ident} está {item['status']}: só se confere o que foi marcado com 'fixed'.")
    text = _note(note, ident)
    if proof is None or not proof.is_file() or proof.stat().st_size == 0:
        raise ValidationError("proof_needed", "--proof precisa de um arquivo com conteúdo: saída de teste, comparação ou captura nova.")
    _check_proof(proof)
    if proof.stat().st_mtime < item.get("fixed_at", 0.0) - 1.0:
        raise ValidationError("old_proof", f"{proof.name} é anterior à correção de {ident}. Rode o teste ou capture de novo e use o arquivo novo.")
    digest = _digest(proof)
    if not work.only_items and digest in {_digest(p) for p in work.scenes(0).values()}:
        raise ValidationError("old_proof", f"{proof.name} é uma captura de ANTES (etapa 00). Capture de novo depois da correção.")
    home = work.root / "provas"
    home.mkdir(exist_ok=True)
    stem = f"{ident}-{_slug(proof.stem)}"
    suffix = re.sub(r"[^a-z0-9.]", "", proof.suffix.lower())[:8]
    target, count = home / (stem + suffix), 1
    while target.exists() and _digest(target) != digest:
        count += 1
        target = home / f"{stem}-{count}{suffix}"
    if not target.exists():
        shutil.copy2(proof, target)
    same = [i["id"] for i in work.items if i["id"] != ident and i.get("proof_sha") == digest]
    item["proof"], item["proof_sha"] = f"provas/{target.name}", digest
    _move(item, "conferido", text)
    out = {"item": f"{ident}: conferido"}
    if same:
        out["warning"] = f"Mesma prova de {', '.join(same)}. Confira se ela mostra também este problema."
    return out


def set_aside(work: Workspace, ident: str, status: str, reason: str | None, person: str | None) -> dict[str, Any]:
    """``adiado`` or ``descartado``: the person decides this, so their words are asked for."""
    item = work.item(ident)
    if item["status"] not in _OPEN:
        raise ValidationError("wrong_status", f"{ident} já está {item['status']}.")
    _move(item, status, _note(reason, "--reason"), person=_note(person, "--person (as palavras da pessoa)"))
    return {"item": f"{ident}: {status}"}


def reopen(work: Workspace, ident: str, note: str | None) -> dict[str, Any]:
    item = work.item(ident)
    if item["status"] == "aberto":
        raise ValidationError("wrong_status", f"{ident} já está aberto.")
    _move(item, "aberto", _note(note, ident))
    item["proof"], item["proof_sha"] = "", ""  # the copy stays in provas/; the history says why
    return {"item": f"{ident}: reaberto"}


def protect(work: Workspace, name: str, scene: str | None) -> dict[str, Any]:
    """Name a feature an optimisation must not lose, and the reference scene where it shows."""
    name = " ".join(name.split())
    scenes = work.scenes(0)
    if len(name) < 3:
        raise ValidationError("bad_value", 'Diga o nome do recurso: protect PASTA "reflexo na água" --scene CENA')
    if scene not in scenes:
        raise ValidationError("unknown_scene", f"--scene precisa ser uma cena da etapa 00, onde o recurso aparece: {', '.join(scenes) or 'nenhuma ainda (use add)'}.")
    if any(g["name"].lower() == name.lower() for g in work.state.get("protected", [])):
        raise ValidationError("already_there", f"Já protegido: {name}.")
    work.state.setdefault("protected", []).append({"name": name, "scene": scene})
    return {"protected": f"{name} (cena {scene})"}


def kept(work: Workspace, name: str, note: str | None, removed: bool, person: str | None) -> dict[str, Any]:
    """Record the look at a protected feature after a change: still there, or given up with the person's words."""
    guarded = next((g for g in work.state.get("protected", []) if g["name"].lower() == " ".join(name.split()).lower()), None)
    if guarded is None:
        raise ValidationError("unknown_item", f"Protegidos: {', '.join(g['name'] for g in work.state.get('protected', [])) or 'nenhum'}.")
    if len(work.state["stages"]) == 1:
        raise ValidationError("wrong_stage", "A etapa 00 é a referência. Abra a próxima etapa, mude e capture de novo.")
    path = work.scenes().get(guarded["scene"])
    record = {"note": _note(note, guarded["name"]), "when": _now()}
    if removed:
        record.update(removed=True, person=_note(person, "--person (as palavras da pessoa)"))
    elif path is None:
        raise ValidationError("no_captures", f"Capture a cena {guarded['scene']} nesta etapa antes de confirmar.")
    else:
        record["sha"] = _digest(path)
    work.stage["kept"][guarded["name"]] = record
    return {"protected": f"{guarded['name']}: {'retirado ou reduzido, com o OK da pessoa' if removed else 'olhado e mantido'}"}


def _protected_lines(work: Workspace) -> list[str]:
    lines = []
    for stage in work.state["stages"]:
        for name, record in stage.get("kept", {}).items():
            verdict = f"retirado ou reduzido com o OK da pessoa (\"{record['person']}\")" if record.get("removed") else "mantido"
            lines.append(f"- {name}, etapa {stage['folder']}: {verdict}: {record['note']}")
    return ["Recursos protegidos:", *lines] if lines else []


def finish(work: Workspace) -> dict[str, Any]:
    """The closing report, refused while anything is open or a step is missing."""
    waiting = [f"{i['id']} ({i['status']}): {i['text']}" for i in work.open_items()]
    if waiting:
        raise ValidationError("items_open", f"NÃO terminou. {len(waiting)} item(ns) sem fechar: " + " | ".join(waiting))
    missing = [s["key"] for s in work.steps() if s["status"] == "falta"]
    if missing:
        raise ValidationError("stage_open", f"NÃO terminou. Faltam os passos: {', '.join(missing)}.")
    lost = _lost_proofs(work)
    if lost:
        raise ValidationError("proof_missing", f"NÃO terminou. A prova sumiu ou mudou em: {', '.join(lost)}. "
                              f"Reabra cada um (item PASTA reopen ID --note ...), confira de novo e rode finish.")
    if work.items:
        lines = [f"Itens: {work.tally()}.", *work.item_lines()]
    else:
        lines = ["Nenhum item registrado. Isso não quer dizer que não haja problema."]
    left = [f"Etapa {s['folder']} foi deixada com passos em falta: {s['notes']['aberta']}" for s in work.state["stages"][:-1] if "aberta" in s["notes"]]
    for extra in (left, _protected_lines(work)):
        if extra:
            lines += ["", *extra]
    return {"report": "\n".join(lines), "do": "Cole o relatório na resposta, com os adiados e descartados."}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="workspace", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)

    def command(name: str, text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=text, description=text)
        p.add_argument("dir", type=Path)
        return p

    p = command("start", "cria a pasta organizada")
    p.add_argument("--name", required=True); p.add_argument("--goal", required=True); p.add_argument("--style")
    p.add_argument("--only-items", action="store_true", help="tarefa sem capturas (só código): apenas a lista de itens")
    p = command("item", "um item por problema: add, fixed, verify, defer, dismiss, reopen")
    p.add_argument("op", choices=("add", "fixed", "verify", "defer", "dismiss", "reopen")); p.add_argument("values", nargs="*", metavar="TEXTO|ID")
    p.add_argument("--priority", choices=_PRIORITIES); p.add_argument("--check", help="como conferir"); p.add_argument("--note")
    p.add_argument("--proof", type=Path); p.add_argument("--reason"); p.add_argument("--person", help="palavras da pessoa")
    command("items", "mostra todos os itens e o que falta")
    command("finish", "relatório final; recusa enquanto houver item ou passo aberto")
    command("next", "mostra só o próximo passo")
    command("status", "mostra o checklist da etapa atual")
    p = command("plan", "escreve problema, mudança, risco e verificação")
    for key in _PLAN:
        p.add_argument(f"--{key}")
    p = command("add", "copia capturas e telemetria para a etapa atual")
    p.add_argument("files", nargs="+", type=Path); p.add_argument("--scene")
    p = command("compare", "compara com a etapa anterior"); p.add_argument("--stage", type=int, help="número da etapa; sem isso, a atual")
    p = command("see", "anota o que foi visto numa cena"); p.add_argument("scene"); p.add_argument("--note")
    p = command("done", "responde a um passo que pede texto"); p.add_argument("step"); p.add_argument("--note")
    p = command("skip", "pula um passo ou uma cena, com motivo"); p.add_argument("step", help="nome do passo, ou cena:NOME"); p.add_argument("--note")
    p = command("stage", "abre a próxima etapa"); p.add_argument("title"); p.add_argument("--unfinished", metavar="MOTIVO", help="abrir mesmo com passos em falta")
    p = command("protect", "recurso que uma otimização não pode perder, e a cena onde aparece")
    p.add_argument("feature", metavar="NOME"); p.add_argument("--scene")
    p = command("kept", "depois da mudança: confirma que o recurso protegido continua lá")
    p.add_argument("feature", metavar="NOME"); p.add_argument("--note"); p.add_argument("--removed", action="store_true", help="foi retirado ou reduzido: só com --person")
    p.add_argument("--person", help="palavras da pessoa")
    p = command("import", "copia pastas de um trabalho antigo"); p.add_argument("stages", nargs="+", metavar="NOME=PASTA")
    args = parser.parse_args(argv)
    try:
        if args.action == "start":
            args.dir.mkdir(parents=True, exist_ok=True)
        with locked(args.dir) if args.dir.is_dir() and (args.action == "start" or (args.dir / STATE).is_file()) else contextlib.nullcontext():
            out = _run(args)
    except (ValidationError, OSError) as exc:
        print(json.dumps({"error": {"code": getattr(exc, "code", "cannot_read"), "message": str(exc)}}, ensure_ascii=False, indent=2))
        return 1
    print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


def _run(args: argparse.Namespace) -> dict[str, Any]:
    if args.action == "start":
        work = start(args.dir, args.name, args.goal, args.style, args.only_items)
        out: dict[str, Any] = {"created": str(args.dir)}
    else:
        work, out = Workspace.open(args.dir), {}
    stage = work.stage
    if work.only_items and args.action in ("plan", "add", "compare", "see", "stage", "import", "done", "protect", "kept"):
        raise ValidationError("only_items", f"Este espaço só tem itens (sem capturas). Use: item, items, next, finish. '{args.action}' não se aplica.")
    if args.action == "item":
        if args.op == "add":
            out = add_items(work, args.values, args.priority, args.check)
        elif len(args.values) != 1:
            raise ValidationError("bad_value", f"item PASTA {args.op} ID (um por vez).")
        elif args.op == "fixed":
            out = fix_item(work, args.values[0], args.note)
        elif args.op == "verify":
            out = verify_item(work, args.values[0], args.proof, args.note)
        elif args.op == "reopen":
            out = reopen(work, args.values[0], args.note)
        else:
            out = set_aside(work, args.values[0], "adiado" if args.op == "defer" else "descartado", args.reason, args.person)
    elif args.action == "protect":
        out = protect(work, args.feature, args.scene)
    elif args.action == "kept":
        out = kept(work, args.feature, args.note, args.removed, args.person)
    elif args.action == "items":
        out = {"summary": work.tally(), "may_say_finished": bool(work.items) and not work.open_items(), "items": work.item_lines()}
    elif args.action == "finish":
        out = finish(work)
    elif args.action == "plan":
        given = {k: _note(getattr(args, k), k) for k in _PLAN if getattr(args, k) is not None}
        if len(work.state["stages"]) == 1:
            raise ValidationError("wrong_stage", "A etapa 00 só registra como o projeto está. Abra a próxima etapa para planejar uma mudança.")
        if given and any(stage["plan"].get(k) not in (None, v) for k, v in given.items()):
            stage["notes"].pop("aprovacao", None)
            out["warning"] = "O plano mudou: a aprovação anterior não vale mais."
        stage["plan"].update(given)
    elif args.action == "add":
        out = add(work, args.files, args.scene)
    elif args.action == "compare":
        out = compare(work, args.stage)
    elif args.action == "see":
        scenes = work.scenes()
        if args.scene not in scenes:
            raise ValidationError("unknown_scene", f"Cenas desta etapa: {', '.join(scenes) or 'nenhuma'}.")
        stage["seen"][args.scene] = {"note": _note(args.note, args.scene), "sha": _digest(scenes[args.scene]), "when": _now()}
    elif args.action == "done":
        texts = {"achados"} if len(work.state["stages"]) == 1 else {"aprovacao", "piorou", "resumo"}
        if args.step not in texts:
            raise ValidationError("not_by_hand", f"'{args.step}' não se marca à mão: a ferramenta confere os arquivos. Com texto: {', '.join(sorted(texts))}.")
        blocked = {"aprovacao": ("plano",), "piorou": ("cenas", "comparar", "olhar", "protegidos"), "resumo": ("piorou",), "achados": ("cenas", "olhar")}[args.step]
        # An approval needs a written plan: a plan that was skipped leaves nothing to approve.
        unmet = ("falta", "pulado") if args.step == "aprovacao" else ("falta",)
        waiting = [s["key"] for s in work.steps() if s["key"] in blocked and s["status"] in unmet]
        if waiting:
            raise ValidationError("too_early", f"Antes de '{args.step}' falta: {', '.join(waiting)}.")
        stage["notes"][args.step] = _note(args.note, args.step)
    elif args.action == "skip":
        kind, _, scene = args.step.partition(":")
        if kind == "cena":
            if scene not in work.scenes(0):
                raise ValidationError("unknown_scene", f"Cenas de referência: {', '.join(work.scenes(0))}.")
            stage["scenes_skipped"][scene] = _note(args.note, scene)
        elif args.step == "protegidos":
            raise ValidationError("cannot_skip", "Recurso protegido não se pula: olhe (kept), ou registre que a pessoa abriu mão (kept --removed --person).")
        elif args.step == "aprovacao":
            raise ValidationError("cannot_skip", "A aprovação da pessoa não se pula.")
        elif args.step == "plano":
            raise ValidationError("cannot_skip", "O plano não se pula: sem ele não há o que a pessoa aprovar.")
        elif args.step not in {s["key"] for s in work.steps()}:
            raise ValidationError("unknown_step", f"Passos: {', '.join(s['key'] for s in work.steps())}.")
        else:
            stage["skipped"][args.step] = _note(args.note, args.step)
    elif args.action == "stage":
        waiting = [s["key"] for s in work.steps() if s["status"] == "falta"]
        if waiting and not args.unfinished:
            raise ValidationError("stage_open", f"A etapa {stage['folder']} ainda tem: {', '.join(waiting)}. Termine, pule com motivo, ou use --unfinished \"motivo\".")
        if waiting:
            stage["notes"]["aberta"] = _note(args.unfinished, "--unfinished")
        work.state["stages"].append(_new_stage(len(work.state["stages"]), args.title))
        _make_folders(work.folder())
    elif args.action == "import":
        out = import_old(work, args.stages)
    if args.action not in ("next", "status", "start", "items", "finish"):
        work.save()
    if args.action == "status":
        out = {"steps": [{k: s[k] for k in ("key", "status", "text", "missing")} for s in work.steps()]}
    out["next"] = work.next()
    return out


if __name__ == "__main__":
    sys.exit(main())
