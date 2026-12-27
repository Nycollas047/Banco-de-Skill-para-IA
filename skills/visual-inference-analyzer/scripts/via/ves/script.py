"""Every sentence shown on screen, in Portuguese, with the evidence behind each number in it.

A number can only reach the screen through :func:`line`, which records where it came from. The manifest
copies those records, so "where does this figure come from?" has an answer for every one of them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

CAUSE_NOTE = "Acontecer ao mesmo tempo não prova a causa."
DECLARED_LABELS = {
    "jogo": "Jogo", "placa": "Placa", "driver": "Driver", "resolucao": "Resolução", "preset": "Preset",
    "gerador_de_quadros": "Geração de quadros",
}


@dataclass(frozen=True)
class Num:
    value: float
    evidence: str
    field: str
    decimals: int = 0

    @property
    def shown(self) -> str:
        return f"{self.value:.{self.decimals}f}".replace(".", ",")


@dataclass(frozen=True)
class Clock:
    """A second of the recording, shown as mm:ss,d. It comes from the frame time stamps."""

    value: float
    evidence: str = "video:pts"
    field: str = "source_s"

    @property
    def shown(self) -> str:
        tenths = int(round(self.value * 10))
        return f"{tenths // 600:02d}:{tenths % 600 // 10:02d},{tenths % 10}"


def line(template: str, **values: Num | Clock) -> dict[str, Any]:
    return {
        "text": template.format(**{key: item.shown for key, item in values.items()}),
        "numbers": [
            {"shown": item.shown, "evidence": item.evidence, "field": item.field, "value": item.value}
            for item in values.values()
        ],
    }


def measurement(report: dict[str, Any], evidence_id: str) -> Any:
    return next((row["value"] for row in report.get("measurements", []) if row["id"] == evidence_id), None)


def _figure(report: dict[str, Any], evidence_id: str, decimals: int = 0) -> Num | None:
    value = measurement(report, evidence_id)
    return None if value is None else Num(float(value), evidence_id, "value", decimals)


_TITLES = {
    "supports": ("Engasgo no log e na imagem", "supports"),
    "contradicts": ("Engasgo só no log", "contradicts"),
    "missing": ("Engasgo no log, sem confirmação no vídeo", "missing"),
    "mark": ("Momento destacado", "plain"),
    "cut": ("Corte de cena na imagem", "plain"),
    "brightness_step": ("Mudança brusca de brilho na imagem", "plain"),
}


def main_event(events: list[dict[str, Any]]) -> dict[str, Any]:
    return next((e for e in events if e["source"] == "log"), events[0])


def segment_text(report: dict[str, Any], events: list[dict[str, Any]], start_s: float, end_s: float) -> dict[str, Any]:
    """Title, tone and lines of one moment. A long frame of the log, if there is one, is what it is about."""
    main = main_event(events)
    title, tone = _TITLES[main["kind"]]
    lines: list[dict[str, Any]] = []
    if main["source"] == "log":
        name = main["evidence"][0]
        event = next(e for e in report["correlations"]["events"] if e["id"] == name)
        frame = Num(event["frametime_ms"], name, "frametime_ms")
        normal = _figure(report, "fps:median_frametime_ms")
        if normal is None:
            lines.append(line("O log registrou um quadro de {ms} ms.", ms=frame))
        else:
            lines.append(line("O log registrou um quadro de {ms} ms (o normal é {normal} ms).", ms=frame, normal=normal))
        margin = Num(event["margin_ms"], name, "margin_ms")
        if main["kind"] == "supports":
            held = Num(event["longest_repeat_run"], name, "longest_repeat_run")
            lines.append(line("A imagem gravada também parou: {n} quadros repetidos (margem ±{m} ms).", n=held, m=margin))
        elif main["kind"] == "contradicts":
            lines.append(line("A gravação não mostra a imagem parada ali (margem ±{m} ms).", m=margin))
        else:
            lines.append(line("Este vídeo não permite confirmar nem descartar (margem ±{m} ms).", m=margin))
        if sum(e["source"] == "log" for e in events) > 1:
            lines.append(line("Há outros engasgos neste trecho: veja o gráfico."))
    elif main["source"] == "image":
        lines.append(line("Detectado só na imagem, pela análise dos quadros."))
    else:
        lines.append(line("Trecho escolhido por quem fez o vídeo."))
    footer = line(CAUSE_NOTE) if main["source"] == "log" else None
    return {
        "title": line(title), "tone": tone, "lines": lines, "footer": footer,
        "when": line("gravação {a} a {b}", a=Clock(start_s), b=Clock(end_s)),
    }


def summary_text(report: dict[str, Any], declared: dict[str, str]) -> dict[str, Any] | None:
    """The closing card: what the whole log says, and what the person declared. None when there is neither."""
    lines: list[dict[str, Any]] = []
    average = _figure(report, "fps:avg_fps", 1)
    if average is not None:
        lines.append(line("FPS médio: {v}", v=average))
        low = _figure(report, "fps:fps_1_pct_low", 1)
        if low is not None:
            lines.append(line("FPS nos piores momentos (1% low): {v}", v=low))
        count, limit = _figure(report, "fps:stutter_count"), _figure(report, "fps:stutter_threshold_ms")
        if count is not None and limit is not None:
            lines.append(line("Engasgos: {n} (quadros acima de {t} ms)", n=count, t=limit))
        sync = report.get("log_sync") or {}
        if sync.get("status") == "synchronized":
            margin = Num(sync["uncertainty_ms"], "log_sync", "uncertainty_ms")
            lines.append(line("Log alinhado ao vídeo por marcas de quem gravou (margem ±{m} ms).", m=margin))
        else:
            lines.append(line("Log sem sincronia com o vídeo: o gráfico não acompanha a gravação."))
        generated = _figure(report, "fps:generated_frame_count")
        if generated is not None:
            lines.append(line("{n} quadros gerados ficaram fora do FPS acima.", n=generated))
    # Typed by a person, not measured: kept apart and said so on screen.
    informed = [f"{DECLARED_LABELS[key]}: {value}" for key, value in declared.items()]
    if not lines and not informed:
        return None
    return {
        "title": line("Resumo da captura"), "lines": lines,
        "declared": informed, "footer": line(CAUSE_NOTE) if average is not None else None,
    }
