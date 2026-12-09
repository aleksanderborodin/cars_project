"""Portable Kiln results sheet for the frozen campaign's measured outcomes."""

from html import escape
from pathlib import Path

from records import read


def results_sheet(archive: Path) -> None:
    report = read(archive / "assessment.json")
    rows = []
    for label, caption in (
        ("parent", "Исходный контроллер"),
        ("grid", "Подбор скорости и усиления"),
        ("mutator", "Эволюция кода"),
    ):
        m = report["metrics"][label]
        if "invalid" in m:
            rows.append(
                (
                    caption,
                    report["freeze"][label]["run_id"],
                    "Ошибка управления",
                    "Нет оценки",
                )
            )
            continue
        rows.append(
            (
                caption,
                report["freeze"][label]["run_id"],
                f"{m['return']:.2f}",
                f"{m['success']:.0%}",
            )
        )

    def table(headers, values):
        return (
            "<table><thead><tr>"
            + "".join("<th>" + escape(x) + "</th>" for x in headers)
            + "</tr></thead><tbody>"
            + "".join(
                "<tr>"
                + "".join("<td>" + escape(str(v)) + "</td>" for v in row)
                + "</tr>"
                for row in values
            )
            + "</tbody></table>"
        )

    conditions = table(["Управление", "Версия", "Средняя награда", "Финиши"], rows)
    diffs = []
    for arm, name in (("parent", "Исходный контроллер"), ("grid", "Подбор параметров")):
        if arm not in report["paired"]:
            diffs.append((name, "Нет оценки", "—", "—"))
            continue
        pair = report["paired"][arm]
        a, b = pair["descriptive_track_bootstrap_95"]
        diffs.append(
            (
                name,
                f"{pair['return_difference']:+.2f}",
                f"[{a:.2f}, {b:.2f}]",
                f"{pair['wins']} / {pair['ties']} / {pair['losses']}",
            )
        )
    differences = table(
        [
            "База сравнения",
            "Разность наград",
            "95% интервал по трассам",
            "Победы / ничьи / потери",
        ],
        diffs,
    )
    rounds = []
    for i in range(1, 21):
        row = read(archive / f"round_{i:02d}" / "outcome.json")
        metric = f"{row['summary']['return']:.2f}" if row["summary"] else row["error"]
        rounds.append((i, row["incumbent_before"], metric, row["hypothesis"]))
    history = table(
        ["Раунд", "Лидер до мутации", "Награда", "Гипотеза автора кода"], rounds
    )
    controls = table(
        ["Целевая скорость", "Усиление руля", "Средняя награда"],
        [
            (c["speed"], c["gain"], f"{c['return']:.2f}")
            for c in read(archive / "grid.json")["cells"]
        ],
    )
    html = f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Эволюция контроллера CarRacing</title><style>
    *{{box-sizing:border-box}}body{{background:white;color:#16130f;font:21px/1.45 'IBM Plex Sans Condensed',Arial,sans-serif;margin:2.5vw;padding:3vw;border:3px solid}}header,th{{font:500 0.75em 'IBM Plex Mono',monospace;text-transform:uppercase;letter-spacing:.06em}}header{{color:#605a52}}h1{{font-size:clamp(34px,4vw,70px);margin:.4em 0}}h2{{margin:1.6em 0 .4em}}table{{border-collapse:collapse;width:100%;border-block:3px solid}}td,th{{padding:10px 8px;text-align:right;border-bottom:1px solid #d1cdc6}}td:first-child,th:first-child{{text-align:left}}details td:last-child{{text-align:left}}td{{font-variant-numeric:tabular-nums}}.primary tr:last-child td:first-child{{color:#a8320a;font-weight:600}}details{{margin:1em 0;overflow:auto}}summary{{cursor:pointer;font-weight:600;padding:12px;background:#f2f1ef}}p{{max-width:80ch}}main{{overflow:auto}}</style>
    <header>KILN · CARRACING · ЭКСПЕРИМЕНТ</header><h1>Эволюция кода водителя</h1><p>Одна линия из 20 предложений Codex. Лучшие версии выбирались по награде на шести учебных трассах. После фиксации версий для трёх контроллеров задана общая панель из 20 трасс разработки.</p>
    <main><h2>Как водители прошли 20 трасс</h2><section class="primary">{conditions}</section><h2>Что добавила эволюция</h2>{differences}</main>
    <p>Интервалы получены повторной выборкой трасс. Одна линия эволюции не позволяет оценить разброс между независимыми запусками.</p>
    <details><summary>Все 20 мутаций на учебной панели</summary>{history}</details><details><summary>Все 20 вариантов обычного подбора</summary>{controls}</details></html>"""
    (archive / "results.html").write_text(html)
