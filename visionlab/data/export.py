"""导出：Excel、CSV、PDF 报告与标注图片。"""

from __future__ import annotations

import csv
import shutil
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from ..core.log import log
from ..core.types import TextItem
from ..pipeline.scheme import MODES
from .database import Database, Query

COLUMNS = ["编号", "时间", "项目", "产品型号", "来源", "检测类型", "结果", "耗时(ms)", "缺陷", "测量值", "识别内容", "判定说明", "标注图片"]
WIDTHS = [8, 20, 18, 14, 18, 12, 10, 10, 20, 40, 30, 40, 46]
FILLS = {"NG": PatternFill("solid", fgColor="F8D7D5"), "UNKNOWN": PatternFill("solid", fgColor="FBEBC8")}


def _text(value: str) -> str:
    """识别内容可能以 = + - @ 开头，加前导撇号以免被表格软件当作公式执行。"""
    return "'" + value if value[:1] in ("=", "+", "-", "@", "\t", "\r") else value


def _rows(records: list[dict]):
    for r in records:
        detail = r["detail"]
        yield [r["id"], r["time"][:19], _text(r["project"]), _text(r["product"]), _text(r["source"]), MODES.get(r["mode"], r["mode"]),
               r["verdict"], round(r["duration_ms"], 1), "、".join(d["kind"] for d in r["defects"]),
               "；".join(f"{m['name']}={m['value']:.3f}{m['unit']}" for m in r["measurements"]),
               _text(" | ".join(t["text"] for t in detail.get("texts", []))),
               "；".join(f"{c['name']}:{c['verdict']}{'(' + c['detail'] + ')' if c['detail'] else ''}"
                        for c in detail.get("checks", [])),
               r["annotated"]]


def _sheet(book: Workbook, title: str, headers: list[str], widths: list[int], rows, verdict_col: int = -1) -> None:
    ws = book.create_sheet(title)
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "A2"
    head = []
    for h in headers:
        cell = WriteOnlyCell(ws, h)
        cell.font, cell.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="3B4754")
        cell.alignment = Alignment(vertical="center")
        head.append(cell)
    ws.append(head)
    for row in rows:
        if verdict_col >= 0 and row[verdict_col] in FILLS:
            row = list(row)
            cell = WriteOnlyCell(ws, row[verdict_col])
            cell.fill = FILLS[cell.value]
            row[verdict_col] = cell
        ws.append(row)


def export_excel(path: Path, db: Database, q: Query) -> int:
    records = db.records(q)
    summary = db.summary(q)
    book = Workbook(write_only=True)
    _sheet(book, "检测记录", COLUMNS, WIDTHS, _rows(records), COLUMNS.index("结果"))
    rate = "—" if summary["rate"] is None else f"{summary['rate']:.2%}"
    avg = "—" if summary["avg_ms"] is None else f"{summary['avg_ms']:.1f}"
    _sheet(book, "汇总", ["项目", "数值"], [22, 18], [
        ["检测总数", summary["total"]], ["合格 OK", summary["ok"]], ["不合格 NG", summary["ng"]],
        ["无法判断 UNKNOWN", summary["unknown"]], ["合格率（OK/(OK+NG)）", rate], ["平均耗时(ms)", avg],
        *[[f"缺陷：{k}", n] for k, n in db.defect_counts(q)]])
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)
    return len(records)


def export_csv(path: Path, db: Database, q: Query) -> int:
    records = db.records(q)
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig：Excel 直接双击打开时中文不乱码
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(_rows(records))
    return len(records)


def export_images(folder: Path, db: Database, q: Query) -> tuple[int, int]:
    """复制标注图片，返回（成功数, 缺失数）。"""
    folder.mkdir(parents=True, exist_ok=True)
    copied = missing = 0
    for r in db.records(q):
        if not r["annotated"]:
            continue
        src = Path(r["annotated"])
        if src.exists():
            shutil.copy2(src, folder / f"{r['id']:06d}_{r['verdict']}{src.suffix}")
            copied += 1
        else:
            missing += 1
    return copied, missing


def export_counts(path: Path, db: Database, start: datetime | None = None, end: datetime | None = None) -> int:
    events = db.counts(start, end)
    book = Workbook(write_only=True)
    _sheet(book, "计数明细", ["时间", "项目", "计数器", "方向", "类别", "目标编号"], [22, 18, 14, 10, 14, 10],
           [[e["time"][:23], _text(e["project"]), e["counter"], e["direction"], e["label"], e["track_id"]] for e in events])
    totals: dict[tuple, int] = {}
    for e in events:
        key = (e["counter"], e["direction"], e["label"])
        totals[key] = totals.get(key, 0) + 1
    _sheet(book, "汇总", ["计数器", "方向", "类别", "数量"], [14, 10, 14, 10], [[*k, n] for k, n in sorted(totals.items())])
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)
    return len(events)


def export_texts(path: Path, texts: list[TextItem], source: str) -> None:
    book = Workbook(write_only=True)
    match = {None: "", True: "一致", False: "不一致"}
    _sheet(book, "识别结果", ["序号", "来源", "类型", "内容", "置信度", "编号比对"], [8, 24, 14, 44, 10, 10],
           [[i, _text(source), "文字" if t.kind == "text" else t.kind, _text(t.text), round(t.score, 3), match[t.matched]]
            for i, t in enumerate(texts, 1)])
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)


# —— PDF ——
def _pdf_font() -> str:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.pdfbase.ttfonts import TTFError, TTFont

    if "VisionLab" in pdfmetrics.getRegisteredFontNames():
        return "VisionLab"
    for file in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc",
                 "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"):
        if Path(file).exists():
            try:
                pdfmetrics.registerFont(TTFont("VisionLab", file))
                return "VisionLab"
            except TTFError as exc:
                log.warning("PDF 无法使用字体 %s：%s", file, exc)
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    return "STSong-Light"


def export_pdf(path: Path, db: Database, q: Query, title: str = "质量检测报告", max_images: int = 12) -> None:
    from reportlab.graphics.charts.barcharts import HorizontalBarChart, VerticalBarChart
    from reportlab.graphics.shapes import Drawing, String
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    font = _pdf_font()
    esc = lambda s: str(s).replace("&", "&amp;").replace("<", "&lt;")  # noqa: E731
    body = ParagraphStyle("body", fontName=font, fontSize=9, leading=14, wordWrap="CJK")
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=11, textColor=colors.HexColor("#555555"))
    head = ParagraphStyle("head", parent=body, fontSize=12, leading=18, spaceBefore=10, spaceAfter=5)
    ink, ok_c, ng_c, un_c = (colors.HexColor(c) for c in ("#3b4754", "#4a90e2", "#d9534f", "#8d939c"))

    summary = db.summary(q)
    period = f"{q.start:%Y-%m-%d %H:%M} 至 {q.end:%Y-%m-%d %H:%M}" if q.start and q.end else "全部记录"
    pct = lambda v: "—" if v is None else f"{v:.2%}"  # noqa: E731
    story: list = [Paragraph(esc(title), ParagraphStyle("t", parent=body, fontSize=18, leading=26)),
                   Paragraph(f"统计区间：{period}　　产品型号：{esc(q.product or '全部')}　　生成时间：{datetime.now():%Y-%m-%d %H:%M}", small),
                   Spacer(1, 5 * mm)]

    def grid(data: list[list], widths: list[float]) -> Table:
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), font, 8.5), ("BACKGROUND", (0, 0), (-1, 0), ink),
                               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        return t

    avg = "—" if summary["avg_ms"] is None else f"{summary['avg_ms']:.1f} ms"
    story += [Paragraph("一、汇总", head),
              grid([["检测总数", "合格 OK", "不合格 NG", "无法判断", "合格率", "平均耗时"],
                    [summary["total"], summary["ok"], summary["ng"], summary["unknown"], pct(summary["rate"]), avg]], [29 * mm] * 6),
              Paragraph("合格率 = OK ÷（OK + NG），不含无法判断的产品。所有数据来自软件实际运行记录。", small)]
    if summary["total"] == 0:
        story.append(Paragraph("所选条件下没有检测记录。", body))

    defects = db.defect_counts(q)
    if defects:
        chart = HorizontalBarChart()
        chart.x, chart.y, chart.width, chart.height = 80, 14, 360, 16 * len(defects[:10])
        top = defects[:10][::-1]
        chart.data = [[n for _, n in top]]
        chart.categoryAxis.categoryNames = [k for k, _ in top]
        chart.categoryAxis.labels.fontName = chart.valueAxis.labels.fontName = chart.barLabels.fontName = font
        chart.categoryAxis.labels.fontSize = chart.valueAxis.labels.fontSize = chart.barLabels.fontSize = 8
        chart.valueAxis.valueMin = 0
        chart.valueAxis.valueStep = max(1, -(-max(n for _, n in top) // 6))
        chart.bars[0].fillColor, chart.bars[0].strokeColor = ng_c, None
        chart.barLabelFormat, chart.barLabels.dx = "%d", 9
        d = Drawing(480, chart.height + 22)
        d.add(chart)
        story.append(KeepTogether([Paragraph("二、缺陷分布（处）", head), d]))

    span_days = (q.end - q.start).days if q.start and q.end else 999
    trend = db.trend(q, "hour" if span_days <= 2 else "day")[-31:]
    if trend:
        chart2 = VerticalBarChart()
        chart2.x, chart2.y, chart2.width, chart2.height = 30, 34, 440, 110
        chart2.data = [[t[k] for t in trend] for k in ("ok", "ng", "unknown")]
        chart2.categoryAxis.style = "stacked"
        chart2.categoryAxis.categoryNames = [t["bucket"][5:] + ("时" if len(t["bucket"]) > 10 else "") for t in trend]
        chart2.categoryAxis.labels.angle, chart2.categoryAxis.labels.dy = (45, -14) if len(trend) > 6 else (0, -4)
        chart2.categoryAxis.labels.fontName = chart2.valueAxis.labels.fontName = font
        chart2.categoryAxis.labels.fontSize = chart2.valueAxis.labels.fontSize = 7
        chart2.valueAxis.valueMin = 0
        chart2.barWidth, chart2.groupSpacing = 8, 6
        d = Drawing(480, 170)
        for i, (c, name) in enumerate(((ok_c, "OK"), (ng_c, "NG"), (un_c, "UNKNOWN"))):
            chart2.bars[i].fillColor, chart2.bars[i].strokeColor = c, None
            d.add(String(34 + i * 50, 156, name, fontName=font, fontSize=8, fillColor=c))
        d.add(chart2)
        story.append(KeepTogether([Paragraph("三、产量趋势（件）", head), d]))

    ng = db.records(Query(q.start, q.end, q.product, "NG", q.project), limit=200) if not q.verdict or q.verdict == "NG" else []
    if ng:
        data = [["编号", "时间", "产品", "缺陷", "判定说明"]]
        for r in ng[:40]:
            why = "；".join(f"{c['name']}：{c['detail']}" for c in r["detail"].get("checks", []) if c["verdict"] == "NG")
            data.append([r["id"], r["time"][:19], Paragraph(esc(r["product"]), small),
                         Paragraph(esc("、".join(sorted({x["kind"] for x in r["defects"]})) or "—"), small), Paragraph(esc(why or "—"), small)])
        story += [Paragraph(f"四、不合格明细（最近 {len(data) - 1} 条，共 {summary['ng']} 条）", head),
                  grid(data, [14 * mm, 34 * mm, 26 * mm, 32 * mm, 68 * mm])]
        cells = []
        for r in ng:
            if len(cells) >= max_images:
                break
            if r["annotated"] and Path(r["annotated"]).exists():
                w, h = ImageReader(r["annotated"]).getSize()
                k = min(84 * mm / w, 56 * mm / h)
                cells.append([Image(r["annotated"], w * k, h * k), Paragraph(f"编号 {r['id']}　{r['time'][:19]}", small)])
        if cells:
            story.append(Paragraph("五、不合格图片", head))
            pairs = [cells[i:i + 2] + ([""] if len(cells[i:i + 2]) < 2 else []) for i in range(0, len(cells), 2)]
            story.append(Table(pairs, colWidths=[88 * mm] * 2, style=[("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))

    def footer(canvas, doc) -> None:
        canvas.setFont(font, 8)
        canvas.setFillGray(0.45)
        canvas.drawString(18 * mm, 10 * mm, "VisionLab 智能工业视觉检测系统")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"第 {doc.page} 页")

    path.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                      title=title, author="VisionLab").build(story, onFirstPage=footer, onLaterPages=footer)
