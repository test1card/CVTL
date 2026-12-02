"""Render the verified offline CVTL experiment as a Russian technical report."""

import argparse
import json
import math
import os
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle


WIDTH, HEIGHT = A4
MARGIN = 45
CONTENT = WIDTH - 2 * MARGIN
INK = colors.HexColor("#142738")
MUTED = colors.HexColor("#466172")
TEAL = colors.HexColor("#007A78")
BLUE = colors.HexColor("#24619A")
ORANGE = colors.HexColor("#9C451F")
FAINT = colors.HexColor("#EAF2F4")
GRID = colors.HexColor("#CFDDE2")
WHITE = colors.white


def register_fonts():
    custom = os.environ.get("CVTL_REPORT_FONT_DIR")
    candidates = [
        Path(custom) if custom else Path.home() / "Library" / "Fonts",
        Path("/usr/share/fonts/truetype/dejavu"),
    ]
    for directory in candidates:
        for regular, bold in (("Inter-Regular.ttf", "Inter-Bold.ttf"),
                              ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")):
            if (directory / regular).is_file() and (directory / bold).is_file():
                pdfmetrics.registerFont(TTFont("Report", str(directory / regular)))
                pdfmetrics.registerFont(TTFont("ReportBold", str(directory / bold)))
                pdfmetrics.registerFontFamily("Report", normal="Report", bold="ReportBold")
                return
    raise SystemExit("Укажите CVTL_REPORT_FONT_DIR с Inter или DejaVu Sans")


def label(canvas, x, y, value, *, size=10, color=INK, bold=False, align="left"):
    canvas.setFillColor(color)
    canvas.setFont("ReportBold" if bold else "Report", size)
    method = {
        "left": canvas.drawString, "right": canvas.drawRightString, "center": canvas.drawCentredString,
    }[align]
    method(x, y, str(value))


def paragraph(canvas, top, value, *, x=MARGIN, width=CONTENT, size=10.5, leading=15, color=INK):
    style = ParagraphStyle("text", fontName="Report", fontSize=size, leading=leading,
                           textColor=color, alignment=TA_LEFT, spaceAfter=0)
    item = Paragraph(value, style)
    _, height = item.wrap(width, HEIGHT)
    if top - height < 55:
        raise ValueError(f"Текст выходит за поле страницы: {value[:55]}")
    item.drawOn(canvas, x, top - height)
    return top - height


def title(canvas, number, section, text, subtitle=""):
    canvas.setFillColor(TEAL)
    canvas.rect(MARGIN, HEIGHT - 48, 24, 3, fill=1, stroke=0)
    label(canvas, MARGIN + 34, HEIGHT - 49, section, size=9, color=TEAL, bold=True)
    label(canvas, MARGIN, HEIGHT - 89, text, size=24, bold=True)
    if subtitle:
        paragraph(canvas, HEIGHT - 105, subtitle, size=10.5, color=MUTED)
    canvas.setStrokeColor(GRID)
    canvas.line(MARGIN, 46, WIDTH - MARGIN, 46)
    label(canvas, MARGIN, 28, "CVTL   ·   ВИРТУАЛЬНЫЙ ЭКСПЕРИМЕНТ   ·   12.11.2026", size=7.5, color=MUTED)
    label(canvas, WIDTH - MARGIN, 28, f"{number:02d} / 09", size=7.5, color=MUTED, align="right")


def table(canvas, top, headers, rows, widths, *, size=8.4):
    grid = Table([headers, *rows], colWidths=widths, hAlign="LEFT")
    grid.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Report"),
        ("FONTNAME", (0, 0), (-1, 0), "ReportBold"),
        ("FONTSIZE", (0, 0), (-1, -1), size),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("BACKGROUND", (0, 0), (-1, 0), INK),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [FAINT, WHITE]),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, -1), (-1, -1), .5, GRID),
    ]))
    _, height = grid.wrap(CONTENT, HEIGHT)
    if top - height < 55:
        raise ValueError("Таблица выходит за поле страницы")
    grid.drawOn(canvas, MARGIN, top - height)
    return top - height


def num(value, digits=2):
    if value is None:
        return "—"
    return f"{value:.{digits}f}".replace(".", ",")


def low_high(interval, digits=3):
    return f"{num(interval['lower'], digits)}–{num(interval['upper'], digits)}"


def arrow(canvas, x1, y1, x2, y2, color=MUTED):
    canvas.setStrokeColor(color)
    canvas.setLineWidth(1.1)
    canvas.line(x1, y1, x2, y2)
    angle = math.atan2(y2 - y1, x2 - x1)
    for sign in (-1, 1):
        canvas.line(x2, y2, x2 - 6 * math.cos(angle + sign * .5),
                    y2 - 6 * math.sin(angle + sign * .5))


def box(canvas, x, y, width, height, line1, line2, color=TEAL):
    canvas.setFillColor(FAINT)
    canvas.setStrokeColor(color)
    canvas.setLineWidth(.8)
    canvas.roundRect(x, y, width, height, 5, fill=1, stroke=1)
    label(canvas, x + width / 2, y + height / 2 + 2, line1, bold=True, size=9.2, align="center")
    label(canvas, x + width / 2, y + height / 2 - 12, line2, color=MUTED, size=7.7, align="center")


def smooth(points):
    """Shape-preserving Hermite interpolation in plotted coordinates."""
    slopes = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(points, points[1:])]
    tangents = [slopes[0]]
    for a, b in zip(slopes, slopes[1:]):
        tangents.append(2 * a * b / (a + b) if a * b > 0 else 0)
    tangents.append(slopes[-1])
    for i, ((x0, y0), (x1, y1)) in enumerate(zip(points, points[1:])):
        length = x1 - x0
        for step in range(12):
            t = step / 12
            value = ((2*t**3 - 3*t*t + 1)*y0 + (t**3 - 2*t*t + t)*length*tangents[i]
                     + (-2*t**3 + 3*t*t)*y1 + (t**3 - t*t)*length*tangents[i + 1])
            yield x0 + length*t, min(max(value, min(y0, y1)), max(y0, y1))
    yield points[-1]


def chart(canvas, x, top, width, height, xticks, yticks, series, xname, yname,
          *, log_x=False, log_y=False, interpolate=False, precision=0, y_range=None,
          show_legend=True):
    x_map = math.log10 if log_x else float
    y_map = math.log10 if log_y else float
    left, bottom = x + 42, top - height + 34
    span_x, span_y = width - 56, height - 73
    xmin, xmax = x_map(xticks[0]), x_map(xticks[-1])
    ymin, ymax = map(y_map, y_range or (yticks[0], yticks[-1]))
    scale_x = lambda value: left + (value - xmin) / (xmax - xmin) * span_x
    scale_y = lambda value: bottom + (value - ymin) / (ymax - ymin) * span_y
    label(canvas, left, top - 24, yname, color=MUTED, size=8.5)
    label(canvas, left + span_x, bottom - 27, xname, color=MUTED, size=8.2, align="right")
    for yvalue in yticks:
        ypos = scale_y(y_map(yvalue))
        canvas.setLineWidth(.5)
        canvas.setStrokeColor(GRID)
        canvas.line(left, ypos, left + span_x, ypos)
        tick = f"{yvalue:g}".replace(".", ",") if log_y else num(yvalue, precision)
        label(canvas, left - 6, ypos - 3, tick, size=7.4, color=MUTED, align="right")
    for xvalue in xticks:
        xpos = scale_x(x_map(xvalue))
        label(canvas, xpos, bottom - 13, f"{xvalue:g}".replace(".", ","), size=7.4, color=MUTED, align="center")
    legend_x = left
    for name, points, color in series:
        transformed = [(x_map(a), y_map(b)) for a, b in points]
        drawn = list(smooth(transformed)) if interpolate and len(transformed) > 1 else transformed
        if drawn:
            path = canvas.beginPath()
            path.moveTo(scale_x(drawn[0][0]), scale_y(drawn[0][1]))
            for px, py in drawn[1:]:
                path.lineTo(scale_x(px), scale_y(py))
            canvas.setStrokeColor(color)
            canvas.setLineWidth(1.6)
            canvas.drawPath(path)
        if interpolate or len(points) <= 12:
            canvas.setFillColor(color)
            for px, py in transformed:
                canvas.circle(scale_x(px), scale_y(py), 2.6, fill=1, stroke=0)
        if show_legend:
            canvas.setStrokeColor(color)
            canvas.setLineWidth(1.9)
            canvas.line(legend_x, top - 5, legend_x + 10, top - 5)
            label(canvas, legend_x + 14, top - 8, name, size=7.7, color=MUTED)
            legend_x += pdfmetrics.stringWidth(name, "Report", 7.7) + 27


def percent_range(values):
    return f"{num(100 * min(values), 1)}–{num(100 * max(values), 1)}%"


def overview(canvas, data, masses):
    title(canvas, 1, "ИССЛЕДОВАТЕЛЬСКИЙ ОТЧЁТ", "Виртуальный опыт CVTL")
    label(canvas, MARGIN, HEIGHT - 148, "Оценка хладопроизводительности", size=24, bold=True)
    label(canvas, MARGIN, HEIGHT - 180, "и идентифицируемость параметров", size=24, bold=True)
    paragraph(canvas, HEIGHT - 205,
              "Двухступенчатая криоголовка, замкнутый контур CVTL и медное виртуальное тело. "
              "Вычислительная постановка для обсуждения публикации в криогенном журнале.",
              size=12, leading=18, color=MUTED)
    metrics = [m["metrics"] for m in masses]
    span_ms = 1000 * (max(m["stage2_35_s"] for m in metrics) - min(m["stage2_35_s"] for m in metrics))
    joint = data["posterior"]["joint"]["diagnostics"]
    card_width = (CONTENT - 24) / 3
    cards = [
        (str(len(data["runs"])), "замкнутых прогонов", "Опорные массы и 2 тепловых контроля"),
        (f"{num(span_ms, 1)} мс", "размах времени до 35 К", "для stage2 на измеренных массах"),
        (f"{joint['practical_rank']} из 8", "практический ранг", "совместного холодного баланса"),
    ]
    for i, (value, heading, small) in enumerate(cards):
        x = MARGIN + i * (card_width + 12)
        canvas.setFillColor(FAINT)
        canvas.roundRect(x, 464, card_width, 91, 7, fill=1, stroke=0)
        label(canvas, x + 12, 521, value, size=23, bold=True, color=TEAL)
        label(canvas, x + 12, 500, heading, size=8.5, bold=True)
        paragraph(canvas, 490, small, x=x + 12, width=card_width - 23, size=7.7, leading=10, color=MUTED)
    label(canvas, MARGIN, 425, "Что показала серия", size=15, bold=True)
    y = paragraph(canvas, 407,
                  "<b>1.</b> Известные притоки и теплоёмкости позволяют восстановить средний Q₂ "
                  "по энергобалансу. При неизвестном постоянном притоке определяется его разность "
                  "с постоянной составляющей отвода. Свободный G12 добавляет второе точное вырождение.")
    y = paragraph(canvas, y - 15,
                  "<b>2.</b> Массы сравниваются при разрешении 1 с и 5 мВт. "
                  f"В Парето-наборе {len(data['mass_selection']['pareto_mass_kg'])} из {len(masses)} "
                  "измеренных масс. Изменение массы заметно в температуре чушки. Порог 35 К "
                  "для чушки в этой серии находится за горизонтом прогона.")
    paragraph(canvas, y - 15,
              "<b>3.</b> Проверка 95%-интервалов совместной инверсии выявила смещение при шумной "
              "матрице наблюдений. Точный баланс и совпадение на удержанной траектории "
              "не заменяют проверку калибровки интервалов.")
    canvas.showPage()


def architecture(canvas):
    title(canvas, 2, "МОДЕЛЬ И ПРОГРАММА", "Замкнутый контур и границы",
          "Энтальпия чушки задаёт поток через мост. Энергия двух ветвей измеряется в эмуляторе Keithley.")
    xs = [45, 176, 307, 438]
    for x, names in zip(xs, [("OFHC, H(T)", "виртуальная чушка"), ("M4 и M5", "PI, ограничения, OFF"),
                            ("Keithley A/B", "фактическая энергия"), ("Насадка", "тепловой узел Tf")]):
        box(canvas, x, 621, 112, 49, *names)
    for a, b in zip(xs, xs[1:]):
        arrow(canvas, a + 112, 645, b - 3, 645)
    box(canvas, 438, 551, 112, 42, "Lake Shore 218S", "stage1, stage2, Tf")
    arrow(canvas, 494, 621, 494, 596, BLUE)
    canvas.setStrokeColor(BLUE)
    canvas.line(438, 572, 232, 572)
    arrow(canvas, 232, 572, 232, 618, BLUE)
    for x, names in zip(xs[:3], [("RECORDING", "raw до команды"), ("REPLAY", "OFF и причинность"),
                                ("M8", "отвод по наблюдениям")]):
        box(canvas, x, 506, 112, 42, *names, color=BLUE)
    arrow(canvas, 157, 527, 173, 527, BLUE)
    arrow(canvas, 288, 527, 304, 527, BLUE)
    box(canvas, 438, 506, 112, 42, "Сравнение", "после записи оценки", color=ORANGE)
    arrow(canvas, 420, 527, 435, 527, BLUE)
    label(canvas, 494, 473, "Отдельный эталон Q₂", size=8.3, color=ORANGE, bold=True, align="center")
    arrow(canvas, 494, 480, 494, 503, ORANGE)
    label(canvas, MARGIN, 468, "Тепловая схема", size=15, bold=True)
    box(canvas, 56, 352, 120, 56, "stage1", "C1 = 10 Дж/К")
    box(canvas, 237, 352, 120, 56, "stage2", "C2 = 20 Дж/К")
    box(canvas, 418, 352, 120, 56, "Насадка", "Cf = 5 Дж/К")
    arrow(canvas, 178, 380, 234, 380)
    arrow(canvas, 416, 380, 360, 380)
    label(canvas, 205, 391, "G12 + провод", size=7.3, color=MUTED, align="center")
    label(canvas, 388, 391, "q стыка", size=7.3, color=MUTED, align="center")
    for x, text in [(116, "Q₁ отвод"), (297, "Q₂ отвод")]:
        arrow(canvas, x, 350, x, 316, TEAL)
        label(canvas, x, 303, text, size=8, color=TEAL, align="center")
    for x, text in [(297, "известный приток p"), (478, "энергия A + B")]:
        label(canvas, x, 450, text, size=8, color=ORANGE, align="center")
        arrow(canvas, x, 439, x, 411, ORANGE)
    y = paragraph(canvas, 278,
                  "Проводимость виртуального моста 0,006 Вт/К. Механика стыка насадки использует усадку "
                  "OFHC/304, температурные модули и преднатяг 2500 Н на винт при 300 К. "
                  "Проводимость G = f(T, F)/R300. В модели задано R300 = 2,70 К/Вт. "
                  "В оценке используются 3,0 К/Вт и сценарная полоса 2,25–3,75 К/Вт.")
    y = paragraph(canvas, y - 12,
              "<b>Холодная граница.</b> Складываем балансы stage2 и насадки. Один контактный "
              "поток входит в них с противоположными знаками и сокращается. "
              "Внешние поправки и энергия обеих ветвей остаются в балансе.")
    paragraph(canvas, y - 12,
              "<b>Синтетический отвод, Вт.</b> Q₁ = 1,6 + 0,27(T₁ − 30) + 0,006(T₂ − 15). "
              "Q₂ = 4 + 0,79(T₂ − 20) − 0,005(T₁ − 30). Температуры в кельвинах. "
              "Известные притоки stage2 включают 0,2 Вт внешнего тепла в номинале и провод OFHC.")
    canvas.showPage()


def trajectory(canvas, data, masses, root):
    title(canvas, 3, "ПРОТОКОЛ", "Захолаживание с 300 К",
          "355 полных тактов на каждый прогон. Обе ветви подтверждают OFF. Первичные записи проходят реплей.")
    selected = next(m for m in masses if m["mass_kg"] == 10)
    trace = selected["trajectory"]
    phase = list(zip(trace["time_s"], trace["stage2_k"]))
    xticks = [0, 20, 40, 60, 80, 100, 120, 142]
    chart(canvas, MARGIN, 692, CONTENT, 220, xticks,
          [0, 50, 100, 150, 200, 250, 300], [("stage2, 10 кг", phase, TEAL)],
          "Время, с", "Температура, К", y_range=(0, 305))
    timing = json.loads((root / "runs" / "mass-10" / "comparison.json").read_text())["timing"]
    rows = []
    for row in selected["windows"][::3]:
        rows.append([
            f"{num(row['start_s'], 2)}–{num(row['end_s'], 2)}",
            num(row["stage2_mean_k"], 2), num(row["truth_q2_w"], 4),
            num(row["q2_w"], 4), num(1000 * abs(row["error_w"]), 3),
        ])
    y = table(canvas, 455, ["Окно, с", "Средняя T₂, К", "Эталон Q₂, Вт", "Оценка, Вт", "|Δ|, мВт"],
              rows, [104, 99, 106, 101, 95])
    y = paragraph(canvas, y - 15,
                  "Узлы и тело изотермичны при 300 К. Поток от чушки в первый момент равен нулю. "
                  "Он растёт при падении температуры насадки. В первом опыте тело с эффективной "
                  "массой 2 кг достигло 299,784 К, stage2 достигла 21,633 К.")
    y = paragraph(canvas, y - 13,
              f"<b>Задержки.</b> Из сводки RM-KP взяты 21 мс на I/V каждой ветви и остаток "
              f"до общей медианы 206,8 мс. На 10 кг измерено "
              f"{num(timing['loopback_read_a_to_acquired_ms']['p50'])} мс по медиане "
              f"и {num(timing['loopback_read_a_to_acquired_ms']['p95'])} мс по p95. "
              "Период сценария 400 мс. Апертуры, возраст преобразования и задержка физического "
              "включения мощности требуют отдельных измерений.")
    recorded = json.loads((root / "runs" / "mass-10" / "observations.json").read_text())["rows"]
    origin = recorded[0]["begin_ns"]
    power = [
        (((r["end_ns"] + r["begin_ns"]) / 2 - origin) / 1e9,
         sum(r["heater_energy_j"]) * 1e9 / (r["end_ns"] - r["begin_ns"]))
        for r in recorded
    ]
    chart(canvas, MARGIN, y - 18, CONTENT, 120, xticks, [0, .5, 1, 1.5, 2],
          [("A + B по записанной энергии", power, ORANGE)],
          "Время, с", "Нагрев, Вт", precision=1)
    canvas.showPage()


def mass_page(canvas, data, masses):
    equivalent = data["mass_selection"]["status"] == "equivalent_measured_masses"
    title(canvas, 4, "СРАВНЕНИЕ МАСС",
          "Различия меньше разрешения" if equivalent else "Время и точность по массам",
          "КТС и остальные физические параметры общие. Для выбора массы распространяются ошибки измерений.")
    ms = [r["mass_kg"] for r in masses]
    metrics = [r["metrics"] for r in masses]
    anchors = [1, 2, 5, 10, 20, 50, 100]

    def points(metric, scale=1):
        return [(m, values[metric] * scale) for m, values in zip(ms, metrics) if values[metric] is not None]

    chart(canvas, MARGIN, 690, CONTENT, 161, anchors, [90, 95, 100, 105, 110, 115],
          [("stage2 до 35 К", points("stage2_35_s"), TEAL),
           ("До пригодной оценки", points("accuracy_s"), BLUE)],
          "Масса, кг · логарифмическая ось", "Время, с", log_x=True, interpolate=True)
    chart(canvas, MARGIN, 507, CONTENT, 147, anchors, [0, 5, 10, 15, 20],
          [("Полуширина 95%", points("accuracy_half_width_w", 1000), ORANGE)],
          "Масса, кг · логарифмическая ось", "Ошибка измерений, мВт", log_x=True, interpolate=True)
    rows = [[f"{m:g}", num(t["stage2_35_s"], 3), num(t["accuracy_s"], 3),
             num(1000*t["accuracy_half_width_w"], 2) if t["accuracy_half_width_w"] is not None else "—",
             num(300-t["final_body_k"], 4)]
            for m, t in zip(ms, metrics) if m in anchors]
    y = table(canvas, 349, ["Масса, кг", "До 35 К, с", "До оценки, с", "95%, мВт", "ΔT чушки, К"],
              rows, [83, 100, 113, 100, 109])
    time_band = metrics[0]["time_uncertainty"]["stage2_35_s"]["finite_interval"]
    paragraph(canvas, y - 13,
              "Линии интерполируют измеренные точки. В таблице приведены опорные массы. "
              f"Измерительный 95%-интервал времени до 35 К для 1 кг равен {low_high(time_band)} с. "
              f"В Парето-наборе {len(data['mass_selection']['pareto_mass_kg'])} из {len(masses)} точек "
              "при разрешении 1 с и 5 мВт. Чушка цензурирована на горизонте 142 с. "
              "При G = 0,006 Вт/К энтальпийная нижняя оценка до 35 К составляет около 12,5 ч/кг.")
    canvas.showPage()


def identifiability(canvas, data):
    title(canvas, 5, "ОБРАТНАЯ ЗАДАЧА", "Два точных вырождения",
          "Ранг относится к суммарному холодному балансу. Уравнение stage1 с известным Q₁ здесь не используется.")
    y = paragraph(canvas, 705,
                  "<b>Наблюдение.</b> Средний нагрев P̄ равен Xθ. Столбцы X содержат "
                  "1, T̄₂ − 20, T̄₁ − 30, −1, −(T̄₁ − T̄₂), −q̄пров, ΔT₂/Δt и ΔTf/Δt. "
                  "Вектор θ содержит a, b, c, p, G12, масштаб провода, C2 и Cf.")
    y = paragraph(canvas, y - 11,
                  "<b>Постоянные члены.</b> Общий сдвиг a и p оставляет все наблюдения неизменными. "
                  "<b>Тепловая связь.</b> Изменение G12 компенсируется изменением a, b и c. "
                  "Определяемые комбинации имеют вид a − p − 10G12, b + G12 и c − G12.")
    conditional = data["posterior"]["conditional"]["diagnostics"]
    joint = data["posterior"]["joint"]["diagnostics"]
    chart(canvas, MARGIN, y - 27, CONTENT, 223, list(range(1, 9)), [.01, .1, 1, 10, 100, 1000, 10000],
          [("Известные поправки", list(enumerate(conditional["singular_values"], 1)), BLUE),
           ("Совместная оценка", list(enumerate(joint["singular_values"][:6], 1)), TEAL)],
          "Номер направления SVD", "Сингулярное число · порог 1", log_y=True)
    y -= 265
    y = table(canvas, y, ["Постановка", "Параметры", "Структурный ранг", "Практический ранг"],
              [[name, len(diag["singular_values"]), diag["structural_rank"], diag["practical_rank"]]
               for name, diag in [("Известные поправки", conditional), ("Совместная", joint)]],
              [173, 85, 125, 122])
    delta = data["posterior"]["joint"]["prior_whitened_nulls"]["negative_control_max_delta_w"]
    paragraph(canvas, y - 14,
              f"В отрицательном контроле изменение отклика не превысило {delta:.2e} Вт. "
              "В двух нулевых направлениях апостериорная стандартная неопределённость "
              "в априорно нормированных координатах осталась равна 1. "
              "Независимая оценка p отделит постоянный отвод. Для G12 нужен независимый "
              "тепловой якорь или баланс stage1 с известным Q₁.")
    canvas.showPage()


def posterior_page(canvas, data):
    title(canvas, 6, "БАЙЕСОВСКАЯ ИНВЕРСИЯ", "Что уточнили наблюдения",
          "Гауссовский posterior с общей калибровкой каналов и полной ковариацией окон. 50 кг оставлены для прогноза.")
    q = data["posterior"]
    y = paragraph(canvas, 703,
                  "<b>Модель.</b> Априорно θ имеет независимые гауссовские компоненты с указанными "
                  "средними μ и стандартными отклонениями σ. Условное правдоподобие "
                  "y | X, θ ~ N(Xθ, Σ). Ковариацию Σ оцениваем по совместным возмущениям "
                  "δy − δXμ. Точность posterior равна D⁻² + XᵀΣ⁻¹X при D = diag(σ). "
                  "Решение вычисляется через SVD в априорно нормированных координатах.")
    rows = []
    units = ("Вт", "Вт/К", "Вт/К", "Вт", "Вт/К", "1", "Дж/К", "Дж/К")
    for i, (name, unit) in enumerate(zip(q["joint"]["parameters"], units)):
        joint = q["joint"]["estimate"]
        simple = q["conditional"]["estimate"]
        prior = q["joint"]["prior"]
        rows.append([f"{name}, {unit}", f"{num(prior['mean'][i], 3)} ± {num(prior['sigma'][i], 3)}", num(joint["mean"][i], 4),
                     f"{num(joint['lower'][i], 4)}…{num(joint['upper'][i], 4)}",
                     f"{num(simple['lower'][i], 4)}…{num(simple['upper'][i], 4)}" if i < 3 else "фиксировано"])
    y = table(canvas, y - 15, ["Параметр", "Prior μ ± σ", "Совм. среднее", "Совместный 95%", "Условный 95%"],
              rows, [62, 103, 103, 120, 117], size=8)
    prior = q["joint"]["prior"]
    joint = q["joint"]["estimate"]
    bands = []
    for key, text, color in [("lower", "Нижняя 95%", BLUE), ("mean", "Среднее", TEAL),
                             ("upper", "Верхняя 95%", ORANGE)]:
        normalized = [(post - center) / sd for post, center, sd in
                      zip(joint[key], prior["mean"], prior["sigma"])]
        bands.append((text, list(enumerate(normalized, 1)), color))
    chart(canvas, MARGIN, y - 22, CONTENT, 150, list(range(1, 9)), [-2, -1, 0, 1, 2], bands,
          "Параметры в порядке таблицы", "Отклонение от prior, в единицах σ", y_range=(-2.2, 2.2))
    y = paragraph(canvas, y - 191,
                  "Смещения температуры, масштаба времени и усиления энергии разделяются по общим "
                  "калибровкам и независимым отсчётам. Модель измерений использует 2 мК шума чтения, "
                  "общий сдвиг 5 мК и сдвиг канала 9 мК. Для времени приняты 20 ppm общего масштаба "
                  "и 1 мс на узел. Усиление энергии ветви имеет σ = 0,005/√3, интервал добавляет 0,001.")
    paragraph(canvas, y - 12,
              "Совместный бюджет дополнительно включает теплоёмкости, G12, внешний приток "
              "и геометрию проводника. Неопределённость R300 применяется к контакту и балансу "
              "одного узла. Полный перечень входов, фиксированных условий и корреляций "
              "сохранён в uncertainty.json. Числа относятся к test_only.")
    canvas.showPage()


def coverage_page(canvas, data, control):
    title(canvas, 7, "ПРОВЕРКА ПОКРЫТИЯ", "Шум матрицы меняет вывод",
          "Для каждого режима выполнено 512 синтетических реализаций. Исходные наблюдения изменяются совместно.")
    cov = data["coverage"]
    joint = cov["joint"]
    fixed_truth = joint["noisy_x"]["fixed_truth"]["q2_w"]
    hit_min, hit_max = min(fixed_truth["hits"]), max(fixed_truth["hits"])
    hit_text = str(hit_min) if hit_min == hit_max else f"{hit_min}–{hit_max}"
    names = ("Фиксированный X, prior", "Шумный X, фикс. истина", "Шумный X, prior")
    rows = []
    for i, name in enumerate(names):
        intervals = []
        for mode in ("conditional", "joint"):
            entries = (cov[mode]["fixed_x_prior_predictive"],
                       cov[mode]["noisy_x"]["fixed_truth"], cov[mode]["noisy_x"]["prior_predictive"])
            entry = entries[i]["q2_w"]
            intervals.append(f"{percent_range(entry['fraction'])} · {sum(entry['wilson_contains_0p95'])}/66")
        rows.append([name, *intervals])
    y = table(canvas, 706, ["512 реализаций", "Q₂ · условная оценка", "Q₂ · совместная оценка"],
              rows, [180, 160, 165], size=8.2)
    y = paragraph(canvas, y - 13,
                  "В таблице показаны минимум и максимум покрытия по 66 окнам. После точки "
                  "указано число окон, для которых интервал Wilson 95% включает номинал 95%. "
                  "В совместной оценке на шумной матрице с фиксированной истиной число попаданий "
                  f"по окнам составило <b>{hit_text} "
                  f"из {fixed_truth['trials']}</b>. Верхняя граница Wilson не превысила "
                  f"{num(100*max(fixed_truth['wilson_upper']), 2)}%.")
    plotted = [
        ("Фиксированный X", joint["fixed_x_prior_predictive"], TEAL),
        ("Шумный X · prior", joint["noisy_x"]["prior_predictive"], BLUE),
        ("Шумный X · фикс. истина", joint["noisy_x"]["fixed_truth"], ORANGE),
    ]
    chart(canvas, MARGIN, y - 26, CONTENT, 171, [1, 11, 22, 33, 44, 55, 66], [0, 20, 40, 60, 80, 100],
          [(name, list(enumerate([100*v for v in case["q2_w"]["fraction"]], 1)), color)
           for name, case, color in plotted],
          "Окна обучения · 6 масс × 11", "Покрытие Q₂, %")
    attenuation = ""
    if control:
        noisy = control["noisy_x"]
        fixed = control["exact_x_same_residual"]
        count = fixed["coverage_hits_min_max"]
        attenuation = (
            f" Средние C2 и Cf составили {num(noisy['C2_mean_j_per_k'])} и "
            f"{num(noisy['Cf_mean_j_per_k'])} Дж/К при истине 20 и 5 Дж/К. "
            f"Фиксация точной X при том же остатке дала {count[0]}–{count[1]} "
            f"попаданий из {fixed['trials']}. Диагностический контроль использует известную истину."
        )
    y = paragraph(canvas, y - 208,
                  "При шуме в X остаток коррелирует с регрессорами. Фиксированная ковариация "
                  "оставляет смещение. В контрольных реализациях C2 и Cf занижаются, "
                  "вместе с ними уменьшается оценка Q₂." + attenuation)
    hold = [p["holdout"]["latent_q2_truth_covered"] for p in data["posterior"].values()]
    hold_counts = [f"{sum(h)} из {len(h)}" for h in hold]
    hold_text = (f"{hold_counts[0]} окон для обеих постановок" if hold_counts[0] == hold_counts[1]
                 else f"{hold_counts[0]} и {hold_counts[1]} окон")
    paragraph(canvas, y - 12,
              f"Удержанные 50 кг дали охват эталонного Q₂ в {hold_text}. "
              "Это проверка одной записанной траектории. Для условной noisy-X оценки заметно "
              "умеренное недопокрытие, для совместной оно существенно сильнее. "
              "Номинальные 95% при шумной X не подтверждены во всех окнах обеих постановок.")
    canvas.showPage()


def parasitics(canvas, data, masses):
    title(canvas, 8, "ПАРАЗИТНЫЕ ТЕПЛОПРИТОКИ", "Ватт поправки на ватт Q₂",
          "Ошибка поправки на фиксированных данных и физическое изменение траектории проверены отдельно.")
    p = data["parasitics"]
    cases = p["physical_cases"]
    points = [(c["other_w"], c["stage2_35_s"]) for c in cases]
    chart(canvas, MARGIN, 693, CONTENT, 172, [0, .2, .4], [93, 93.5, 94, 94.5, 95],
          [("Физическое изменение притока, 10 кг", points, ORANGE)],
          "Заданный приток, Вт", "Время stage2 до 35 К, с", precision=1)
    rows = [[num(c["other_w"], 2), num(c["stage2_35_s"], 3), num(c["final_stage2_k"], 3),
             num(c["q2_truth_w"][-1], 3)] for c in cases]
    y = table(canvas, 507, ["Приток, Вт", "До 35 К, с", "Конечная T₂, К", "Поздний Q₂, Вт"],
              rows, [102, 108, 130, 165])
    selected = p["fixed_observation"][-3:]
    rows = [[str(r["request_s"]), num(r["q2_w"], 3), num(r["tolerance_w"], 3),
             num(r["measurement_bound_w"], 3), num(r["available_systematic_w"], 3)] for r in selected]
    y = table(canvas, y - 17, ["Запрос, с", "Q₂, Вт", "Допуск, Вт", "Приборы, Вт", "Остаток, Вт"],
              rows, [92, 88, 94, 109, 122])
    row = selected[-1]
    reference = next(m for m in masses if m["mass_kg"] == 10)
    first = next(w for w in reference["windows"] if w["request_s"] == 98)
    joint = first["joint"]["q2"]["half_width"]
    y = paragraph(canvas, y - 13,
                  "На фиксированной траектории завышение среднего внешнего притока на δp "
                  "завышает Q₂ на δp. В таблице остаток систематического бюджета равен "
                  "допуску max(0,05 Вт, 1% Q₂) за вычетом измерительной границы. "
                  f"Для позднего окна при Q₂ ≈ {num(row['q2_w'], 2)} Вт допустима одиночная "
                  f"аддитивная ошибка до {num(1000*row['available_systematic_w'], 1)} мВт.")
    paragraph(canvas, y - 12,
              "Для проводника локальные чувствительности к относительным A, L и k равны "
              "+q, −q и +q. В позднем окне +2% площади даёт около "
              f"{num(1000*row['wire_shift_q2_w']['area'], 3)} мВт. "
              f"В первом холодном окне 10 кг измерительная полуширина "
              f"{num(1000*first['measurement_only']['half_width'], 1)} мВт, "
              f"а совместный сценарный бюджет даёт {num(joint, 2)} Вт.")
    canvas.showPage()


SOURCES = [
    ("Wirths et al., 2020", "https://doi.org/10.1088/1757-899X/755/1/012042",
     "Связь ступеней в стационарной карте. Опубликованы мощности нагревателей конкретной машины."),
    ("Grossman et al., 2011", "https://doi.org/10.1016/j.cryogenics.2010.12.007",
     "Серии масс и раздельные охлаждение и прогрев для оценки теплопритоков."),
    ("Jagga et al., 2021", "https://doi.org/10.1016/j.cryogenics.2020.103228",
     "Переходная калориметрия, импульсная оценка C и независимая медная масса."),
    ("Dhuley, Fermilab TM-2782-TD", "https://lss.fnal.gov/archive/test-tm/2000/fermilab-tm-2782-td.pdf",
     "Узловая модель захолаживания с материалами, контактами и излучением."),
    ("NIST Monograph 177", "https://doi.org/10.6028/NIST.MONO.177",
     "Упругость меди. Теплоёмкость и проводимость OFHC берутся из каталога NIST."),
    ("NIST, 304 Stainless", "https://trc.nist.gov/cryogenics/materials/304Stainless/304Stainless_rev.htm",
     "Усадка и упругость стали. Выход 293–300 К для модуля покрыт условным удержанием значения."),
    ("Salerno et al., 1994", "https://doi.org/10.1016/0011-2275(94)90142-2",
     "Прижатые контакты с Apiezon в гелиевом диапазоне. Калибровка нашего стыка отсутствует."),
    ("Villaverde et al., 2016", "https://doi.org/10.1371/journal.pcbi.1005153",
     "Структурная идентифицируемость и ранговая проверка динамических моделей."),
    ("Raue et al., 2009", "https://doi.org/10.1093/bioinformatics/btp358",
     "Различение структурной и практической неидентифицируемости."),
    ("Stuart, 2010", "https://doi.org/10.1017/S0962492910000061",
     "Априорная модель, правдоподобие и апостериорный закон в обратной задаче."),
    ("Hines et al., 2014", "https://doi.org/10.1085/jgp.201311116",
     "Апостериорные зависимости и практическая идентифицируемость по временным рядам."),
    ("JCGM 101:2008", "https://www.bipm.org/en/doi/10.59161/jcgm101-2008",
     "Распространение совместных распределений и интервалы покрытия."),
]


def sources_page(canvas, data, replication):
    title(canvas, 9, "ИСТОЧНИКИ И ВОСПРОИЗВЕДЕНИЕ", "Границы вывода",
          "Структура опыта опирается на опубликованные методы. Численные свойства установки остаются синтетическими.")
    y = 702
    for name, url, note in SOURCES:
        y = paragraph(canvas, y, f'<b>{name}.</b> {note} <link href="{url}" color="#24619A">Источник</link>',
                      size=9.1, leading=12.7) - 6
    label(canvas, MARGIN, y - 11, "Что необходимо для физической валидации", size=13, bold=True)
    y = paragraph(canvas, y - 23,
                  "Независимые оценки внешнего притока, G12 и теплоёмкостей, раздельные "
                  "температурные траектории и измерение реального возраста отсчётов. "
                  "Для совместной инверсии нужна модель ошибок в регрессорах с повторной проверкой покрытия.",
                  size=9.3, leading=13)
    label(canvas, MARGIN, y - 20, "Аудит вычислений", size=13, bold=True)
    y = paragraph(canvas, y - 33,
              f"Seed {data['seed']}. Вложенные серии {data['convergence']['nested_draws'][0]} и "
              f"{data['convergence']['nested_draws'][1]} реализаций. 512 проверок покрытия на профиль. "
              "Приборные и параметрические законы перечислены в uncertainty.json. "
              "Результаты, эталоны, сырые записи и их хэши доступны в каталоге серии. "
              "Задержки по сохранённой сводке RM-KP от 11.11.2026. Оборудование в опыте не использовалось.",
              size=9.3, leading=13)
    if replication:
        jammy = replication["platforms"]["jammy"]
        max_delta_ms = 1000 * replication["max_stage2_35_time_difference_s"]
        paragraph(canvas, y - 13,
                  f"<b>Репликация.</b> {jammy['run_count']} замкнутых прогонов повторены "
                  "на Ubuntu 22.04.5 ARM64 в VM с одним loopback-интерфейсом. "
                  f"Максимальная разница времени до 35 К между платформами {num(max_delta_ms, 3)} мс. "
                  "Совпали решение по массам и ранги. На обеих сериях выявлен провал совместной noisy-X калибровки.",
                  size=9.3, leading=13)
    canvas.showPage()


def main():
    parser = argparse.ArgumentParser(description="Собрать PDF по проверенной серии CVTL")
    parser.add_argument("catalog", type=Path)
    args = parser.parse_args()
    data = json.loads((args.catalog / "series-results.json").read_text(encoding="utf-8"))
    if data["schema_version"] != 1 or data["profile"] != "test_only" or data["mass_selection"]["pending_mass_kg"]:
        raise SystemExit("Нужен законченный результат исследовательской серии")
    masses = sorted((r for r in data["runs"] if r["other_w"] == .2), key=lambda r: r["mass_kg"])
    register_fonts()
    target = args.catalog / "CVTL-virtual-experiment.pdf"
    pending = target.with_suffix(".pending.pdf")
    canvas = Canvas(str(pending), pagesize=A4, invariant=1)
    canvas.setTitle("CVTL · Виртуальная оценка хладопроизводительности")
    canvas.setAuthor("Проект CVTL")
    overview(canvas, data, masses)
    architecture(canvas)
    trajectory(canvas, data, masses, args.catalog)
    mass_page(canvas, data, masses)
    identifiability(canvas, data)
    posterior_page(canvas, data)
    control_path = args.catalog / "paired-coverage-control.json"
    control = json.loads(control_path.read_text()) if control_path.is_file() else None
    coverage_page(canvas, data, control)
    parasitics(canvas, data, masses)
    replication_path = args.catalog / "cross-platform.json"
    replication = json.loads(replication_path.read_text()) if replication_path.is_file() else None
    sources_page(canvas, data, replication)
    canvas.save()
    pending.replace(target)
    print(target)


if __name__ == "__main__":
    main()
