"""Весь пайплайн одним файлом: преобразование базы знаний и оценка эффекта.

    pip install -r requirements.txt
    python rag_pipeline.py                # преобразовать базу, посчитать baseline и все варианты
    python rag_pipeline.py --no-eval      # только преобразование
    python rag_pipeline.py --model intfloat/multilingual-e5-small --reranker none   # другие модели

Нужна только папка data/corpus рядом с этим файлом. Модели скачиваются при первом запуске.
На видеокарте расчёт занимает минуты, на процессоре реранкер работает несколько часов.
Посчитанные векторы и оценки реранкера сохраняются в папку cache/, поэтому повторный запуск
занимает около минуты.
Результаты: data/transformed/ (документы, чанки, глоссарий) и results/ (метрики, сравнение, примеры выдачи).

Библиотеки: Unstructured и PyMuPDF4LLM (чтение документов), LangChain (нарезка baseline),
sentence-transformers (эмбеддер и реранкер), FAISS (векторный индекс), bm25s (поиск по словам),
ranx (метрики). Свой код — только правила преобразования базы знаний.

Вопросы тестового набора записаны в конце файла, перед main().
"""
import argparse, contextlib, hashlib, io, json, math, os, pathlib, pickle, re, statistics, sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import bm25s
import faiss
import numpy as np
import Stemmer
from bs4 import BeautifulSoup, Tag
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ranx import Qrels, Run, evaluate as ranx_evaluate, fuse

ROOT = pathlib.Path(__file__).resolve().parent
CORPUS = ROOT / "data" / "corpus"
os.environ.setdefault("KB_CACHE", str(ROOT / "cache"))    # сюда сохраняются посчитанные векторы и оценки реранкера


# ============================================================================
# Модель документа: блоки и канонический текст с координатами
# ============================================================================

def norm(s: str) -> str:
    s = s.replace("\xa0", " ").replace("\u200b", "").replace("\xad", "")
    s = re.sub(r"\[\s*(?:\d+|[a-zа-я]|уточнить|источник не указан[^\]]*|когда\?|где\?|кто\?|что\?)\s*\]", "", s, flags=re.I)
    s = s.replace("\u0301", "")                      # знаки ударения
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s+([.,;:!?)»])", r"\1", s)          # пробелы перед пунктуацией (следы разметки ссылок)
    s = re.sub(r"([(«])\s+", r"\1", s)
    return s.strip()


@dataclass
class Block:
    kind: str                    # heading | para | li | table_row
    text: str                    # текст блока в каноническом виде
    level: int = 0               # для heading
    path: tuple = ()             # цепочка заголовков, внутри которой лежит блок
    table_id: int = -1           # для table_row
    cells: list = field(default_factory=list)
    is_header: bool = False
    caption: str = ""
    start: int = 0               # диапазон в каноническом тексте
    end: int = 0


@dataclass
class Doc:
    doc_id: str
    title: str
    url: str
    blocks: list
    text: str                    # канонический текст
    fmt: str = "html"


CAPTION_PREFIX = "Таблица. "     # так подпись таблицы записана в форматах без понятия «подпись»


def finalize(doc_id, title, url, raw, fmt="html") -> Doc:
    """Сырые элементы загрузчика -> Doc.

    raw — список словарей: {"kind": "heading", "text", "level"} | {"kind": "para"|"li", "text"}
                           | {"kind": "table", "rows": [(ячейки, это_заголовок)], "caption"}
    Заголовок первого уровня считается названием документа."""
    blocks, path, table_id = [], [], 0
    for i, r in enumerate(raw):
        kind = r["kind"]
        if kind == "heading":
            txt = norm(r["text"])
            if not txt:
                continue
            if r["level"] <= 1:
                title = title or txt
                continue
            while path and path[-1][0] >= r["level"]:
                path.pop()
            path.append((r["level"], txt))
            blocks.append(Block("heading", txt, level=r["level"], path=tuple(t for _, t in path)))
        elif kind in ("para", "li"):
            txt = norm(r["text"])
            if not txt:
                continue
            nxt = raw[i + 1] if i + 1 < len(raw) else None
            if kind == "para" and txt.startswith(CAPTION_PREFIX) and nxt and nxt["kind"] == "table" \
                    and not nxt.get("caption"):
                nxt["caption"] = txt[len(CAPTION_PREFIX):]
                continue
            blocks.append(Block(kind, txt, path=tuple(t for _, t in path)))
        elif kind == "table":
            rows = [([norm(c) for c in cells], hdr) for cells, hdr in r["rows"]]
            rows = [(c, h) for c, h in rows if any(c)]
            if not rows:
                continue
            table_id += 1
            for cells, hdr in rows:
                blocks.append(Block("table_row", " ".join(c for c in cells if c), path=tuple(t for _, t in path),
                                    table_id=table_id, cells=cells, is_header=hdr,
                                    caption=norm(r.get("caption", ""))))
    pos, parts = 0, []
    for b in blocks:
        b.start = pos; b.end = pos + len(b.text)
        parts.append(b.text); pos = b.end + 1
    return Doc(doc_id, title or doc_id, url, blocks, "\n".join(parts), fmt)


# ============================================================================
# Чтение документов готовыми библиотеками (Unstructured, PyMuPDF4LLM)
# ============================================================================

os.environ.setdefault("UNSTRUCTURED_DISABLE_NOTICE", "1")
os.environ.setdefault("SCARF_NO_ANALYTICS", "true")       # без телеметрии библиотеки
os.environ.setdefault("DO_NOT_TRACK", "true")



DROP_SECTIONS = {"примечания", "ссылки", "ссылка", "литература", "см. также", "источники",
                 "комментарии", "сноски"}
DROP_SELECTORS = [
    "style", "script", "sup.reference", "sup.noprint", ".mw-editsection", ".navbox",
    ".reflist", ".references", ".noprint", ".metadata", ".ambox", ".infobox",
    "figure", ".thumb", ".gallery", ".mw-empty-elt", ".hatnote", ".dablink",
    ".ts-Родственные_проекты", ".side-box", ".sistersitebox", ".catlinks", ".toc",
    ".mw-references-wrap", ".ref-info", ".ts-math", "table.vertical-navbox",
]


def _table_rows(tbl: Tag):
    """Разворачивает rowspan/colspan в прямоугольную сетку."""
    grid, pending = [], {}
    for tr in tbl.find_all("tr"):
        if tr.find_parent("table") is not tbl:
            continue
        cells = [c for c in tr.find_all(["th", "td"]) if c.find_parent("tr") is tr]
        if not cells:
            continue
        row, col, it = [], 0, iter(cells)
        is_header = all(c.name == "th" for c in cells)
        cur = next(it, None)
        while cur is not None or col in pending:
            if col in pending:
                txt, left = pending[col]
                row.append(txt)
                if left > 1:
                    pending[col] = (txt, left - 1)
                else:
                    del pending[col]
                col += 1
                continue
            txt = norm(cur.get_text(" "))
            try:
                rs = int(cur.get("rowspan", 1) or 1); cs = int(cur.get("colspan", 1) or 1)
            except ValueError:
                rs = cs = 1
            for _ in range(cs):
                row.append(txt)
                if rs > 1:
                    pending[col] = (txt, rs - 1)
                col += 1
            cur = next(it, None)
        grid.append((row, is_header))
    return grid


def clean_wiki_html(html):
    """Страница Википедии -> (название, HTML только с содержанием статьи).
    Убираются навигация, сноски, врезки и служебные разделы («Примечания», «Ссылки» и т. п.)."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ").strip() if soup.title else ""
    root = soup.select_one(".mw-parser-output") or soup.body or soup
    for sel in DROP_SELECTORS:
        for el in root.select(sel):
            el.decompose()
    for h2 in root.find_all("h2"):
        if norm(h2.get_text(" ")).lower() in DROP_SECTIONS:
            box = h2.parent if h2.parent is not root and "mw-heading" in (h2.parent.get("class") or []) else h2
            for sib in list(box.find_next_siblings()):
                if sib.name == "h2" or (isinstance(sib, Tag) and sib.find("h2") and "mw-heading" in (sib.get("class") or [])):
                    break
                sib.decompose()
            box.decompose()
    for tbl in root.find_all("table"):                 # объединённые ячейки разворачиваются в обычную сетку
        if tbl.find_parent("table") is None:
            cap = tbl.find("caption")
            grid = "".join("<tr>" + "".join(f"<{'th' if hdr else 'td'}>{c}</{'th' if hdr else 'td'}>" for c in cells) + "</tr>"
                           for cells, hdr in _table_rows(tbl))
            flat = BeautifulSoup(f"<table>{grid}</table>", "html.parser")
            if cap and norm(cap.get_text(" ")):
                tbl.insert_before(BeautifulSoup(f"<p>{CAPTION_PREFIX}{norm(cap.get_text(' '))}</p>", "html.parser"))
            tbl.replace_with(flat)
    return title, f"<html><body>{root.decode_contents()}</body></html>"


def table_rows(table_html):
    """HTML таблицы из элемента Unstructured -> [(ячейки, это_шапка)]. Если шапка в файле
    не размечена (Word, ODT), шапкой считается первая строка."""
    tbl = BeautifulSoup(table_html, "html.parser").find("table")
    rows = _table_rows(tbl)
    if rows and not any(h for _, h in rows):
        rows[0] = (rows[0][0], True)
    return rows


def elements(path):
    """Файл -> (элементы Unstructured, название документа, если оно хранится вне текста)."""
    path = pathlib.Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        from unstructured.partition.md import partition_md
        with contextlib.redirect_stdout(io.StringIO()):       # библиотека печатает служебное сообщение об OCR
            import pymupdf4llm
            markdown = pymupdf4llm.to_markdown(str(path), show_progress=False)
        return partition_md(text=markdown), ""
    if ext == ".html":
        from unstructured.partition.html import partition_html
        title, html = clean_wiki_html(path.read_text(encoding="utf-8"))
        return partition_html(text=html), title
    if ext == ".docx":
        from unstructured.partition.docx import partition_docx
        return partition_docx(filename=str(path)), ""
    if ext == ".odt":
        from unstructured.partition.odt import partition_odt
        return partition_odt(filename=str(path)), ""
    if ext == ".md":
        from unstructured.partition.md import partition_md
        return partition_md(filename=str(path)), ""
    from unstructured.partition.text import partition_text
    return partition_text(filename=str(path), encoding="utf-8"), ""


SENTENCE_END = tuple(".!?:;…»)\"")
SKIP = {"Image", "PageBreak", "Header", "Footer", "FigureCaption"}


def load(path):
    """Файл любого поддерживаемого формата -> «сырые» элементы для model.finalize()."""
    els, title = elements(path)
    is_pdf = pathlib.Path(path).suffix.lower() == ".pdf"
    els = [e for e in els if e.category not in SKIP and (e.text or "").strip()]
    raw = [{"kind": "heading", "text": title, "level": 1}] if title else []
    heads = [e for e in els if e.category == "Title"]
    doc_title = heads[0] if heads and not title and els[0] is heads[0] else None
    depth = lambda e: e.metadata.category_depth or 0
    top = min((depth(e) for e in heads if e is not doc_title), default=0)   # самый крупный заголовок раздела
    for e in els:
        if e.category == "Title":
            raw.append({"kind": "heading", "text": e.text, "level": 1 if e is doc_title else 2 + depth(e) - top})
        elif e.category == "ListItem":
            raw.append({"kind": "li", "text": e.text})
        elif e.category == "Table" and e.metadata.text_as_html:
            rows = table_rows(e.metadata.text_as_html)
            last = raw[-1] if raw else None
            if last and last["kind"] == "table" and rows and last["rows"][0] == rows[0]:
                last["rows"] += rows[1:]          # таблица, разорванная переносом страницы
            else:
                raw.append({"kind": "table", "rows": rows, "caption": ""})
        else:
            last = raw[-1] if raw else None
            if is_pdf and last and last["kind"] == "para" and not last["text"].rstrip().endswith(SENTENCE_END):
                last["text"] += " " + e.text      # абзац, разорванный переносом страницы
            else:
                raw.append({"kind": "para", "text": e.text})
    return raw


# ============================================================================
# Загрузка корпуса
# ============================================================================

FORMATS = (".html", ".md", ".txt", ".docx", ".odt", ".pdf")


def load_file(path, doc_id=None, title="", url="") -> Doc:
    path = pathlib.Path(path)
    ext = path.suffix.lower()
    if ext not in FORMATS:
        raise ValueError(f"неподдерживаемый формат: {path.name}")
    return finalize(doc_id or path.stem, title, url, load(path), ext[1:])


def load_corpus(folder=None) -> list[Doc]:
    """Все документы из папки базы знаний. Идентификатор документа — имя файла без расширения,
    название каждый файл несёт в себе."""
    folder = pathlib.Path(folder or CORPUS)
    files = sorted(f for f in folder.iterdir() if f.suffix.lower() in FORMATS)
    return [load_file(f) for f in files]


# ============================================================================
# Baseline: стандартный сплиттер LangChain
# ============================================================================

@dataclass
class Chunk:
    doc_id: str
    text: str                       # то, что индексируется
    spans: list = field(default_factory=list)   # [(start, end)] в каноническом тексте документа
    kind: str = "text"


def baseline_chunks(docs, size=800, overlap=100):
    """Простой RAG: сплошной текст режется стандартным сплиттером LangChain
    (по абзацам, затем по предложениям и словам) на куски до size символов с перекрытием."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, add_start_index=True,
                                              separators=["\n", ". ", " ", ""])
    out = []
    for d in docs:
        for piece in splitter.create_documents([d.text]):
            start = piece.metadata["start_index"]
            out.append(Chunk(d.doc_id, piece.page_content, [(start, start + len(piece.page_content))], "window"))
    return out


# ============================================================================
# Преобразование базы знаний
# ============================================================================

MAX_LEN = 800          # предел тела чанка, символов — как окно baseline, чтобы сравнение было честным
TABLE_LEN = 600        # предел для группы строк таблицы
WIDE_TABLE_COLS = 8    # таблицы шире этого и с 1–3 строками данных разворачиваются по столбцам


@dataclass
class Options:
    header: bool = True
    lead_in: bool = True
    table_kv: bool = True
    glossary: bool = True


@dataclass
class Unit:
    doc_id: str
    path: tuple
    body: str
    spans: list
    kind: str                      # para | list | table
    note: str = ""                 # строка «Сокращения: …»
    header: str = ""
    questions: str = ""            # строка «Вопросы: …» (doc2query)

    @property
    def text(self):
        parts = [p for p in (self.header, self.body, self.note, self.questions) if p]
        return "\n".join(parts)


# ---------- предложения ----------

_ABBR_END = re.compile(r"(?:\b(?:г|гг|т|д|п|пп|ст|руб|млн|млрд|трлн|тыс|др|см|англ|лат|итал|разг|амер|им|н|э|№)\.|\b[А-ЯЁA-Z]\.)$")
_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=[А-ЯЁA-Z«\"(\d])")


def sentence_spans(text):
    cuts, prev = [], 0
    for m in _SENT_SPLIT.finditer(text):
        if _ABBR_END.search(text[prev:m.start()]):
            continue
        cuts.append((prev, m.start())); prev = m.end()
    cuts.append((prev, len(text)))
    return cuts


def split_long(text, start, max_len=MAX_LEN):
    """Абзац -> куски не длиннее max_len по границам предложений. Возвращает [(text, span)]."""
    if len(text) <= max_len:
        return [(text, (start, start + len(text)))]
    out, cur_s, cur_e = [], None, None
    for s, e in sentence_spans(text):
        if cur_s is None:
            cur_s, cur_e = s, e
        elif e - cur_s <= max_len:
            cur_e = e
        else:
            out.append((text[cur_s:cur_e], (start + cur_s, start + cur_e)))
            cur_s, cur_e = s, e
    out.append((text[cur_s:cur_e], (start + cur_s, start + cur_e)))
    return out


# ---------- таблицы ----------

def _header_cells(header_rows):
    if not header_rows:
        return []
    n = max(len(r.cells) for r in header_rows)
    cols = []
    for j in range(n):
        names = []
        for r in header_rows:
            c = r.cells[j] if j < len(r.cells) else ""
            if c and c not in names:
                names.append(c)
        cols.append(" ".join(names))
    return cols


def _row_kv(header, cells):
    parts = []
    for j, v in enumerate(cells):
        if not v:
            continue
        h = header[j] if j < len(header) else ""
        if h.lower().startswith("источник"):
            continue
        parts.append(f"{h}: {v}" if h else v)
    return "; ".join(parts)


def _cell_spans(block):
    spans, cur = [], 0
    for c in block.cells:
        if not c:
            spans.append(None); continue
        i = block.text.find(c, cur)
        if i < 0:
            spans.append(None); continue
        spans.append((block.start + i, block.start + i + len(c))); cur = i + len(c)
    return spans


# ---------- сборка единиц ----------

def build_units(doc, opt: Options):
    """Блоки документа -> самодостаточные фрагменты не длиннее MAX_LEN, не пересекающие границы разделов.

    Абзацы и списки одного раздела склеиваются, пока помещаются в MAX_LEN: так пункт списка
    остаётся рядом с абзацем, на который он ссылается («данной процедуры», «такие счета»)."""
    units, buf, buf_path = [], [], ()
    blocks = doc.blocks

    def flush():
        nonlocal buf
        if buf:
            kind = "list" if any(k == "list" for _, _, k in buf) else "para"
            units.append(Unit(doc.doc_id, buf_path, "\n".join(t for t, _, _ in buf),
                              [s for _, sp, _ in buf for s in sp], kind))
            buf = []

    def add_piece(text, spans, path, kind="para"):
        nonlocal buf_path
        if buf and (path != buf_path or sum(len(t) for t, _, _ in buf) + len(text) > MAX_LEN):
            flush()
        buf_path = path
        buf.append((text, spans, kind))

    def table_unit(path, intro, lines, spans):
        body = (intro + "\n" if intro else "") + "\n".join(lines)
        units.append(Unit(doc.doc_id, path, body, spans, "table"))

    i, lead = 0, None
    while i < len(blocks):
        b = blocks[i]
        nxt = blocks[i + 1] if i + 1 < len(blocks) else None
        if b.kind == "heading":
            flush(); lead = None; i += 1
        elif b.kind == "para":
            is_lead = (opt.lead_in and nxt is not None and nxt.kind in ("li", "table_row")
                       and b.text.rstrip().endswith(":") and len(b.text) <= 300)
            if is_lead:
                lead = b
            else:
                lead = None
                for t, sp in split_long(b.text, b.start):
                    add_piece(t, [sp], b.path)
            i += 1
        elif b.kind == "li":
            j = i
            while j < len(blocks) and blocks[j].kind == "li" and blocks[j].path == b.path:
                j += 1
            pieces = []
            for it in blocks[i:j]:
                pieces.extend(split_long(it.text, it.start))
            lead_text = lead.text if lead is not None else ""
            room = MAX_LEN - len(lead_text)
            group, glen, first = [], 0, True

            def emit():
                nonlocal group, glen, first
                if not group:
                    return
                body = "\n".join("— " + t for t, _ in group)
                spans = [s for _, s in group]
                if lead_text:
                    body = lead_text + "\n" + body
                    if first:
                        spans.append((lead.start, lead.end))
                add_piece(body, spans, b.path, "list")
                group, glen, first = [], 0, False

            for t, sp in pieces:
                if group and glen + len(t) > room:
                    emit()
                group.append((t, sp)); glen += len(t)
            emit()
            lead = None; i = j
        elif b.kind == "table_row":
            flush()
            j = i
            while j < len(blocks) and blocks[j].kind == "table_row" and blocks[j].table_id == b.table_id:
                j += 1
            rows = blocks[i:j]
            k = 0
            while k < len(rows) and rows[k].is_header:
                k += 1
            hdr, data = rows[:k], rows[k:]
            if not hdr and len(rows) > 1:
                hdr, data = rows[:1], rows[1:]
            if not opt.table_kv:
                # таблица остаётся «как есть»: строки ячеек подряд, без подписей столбцов
                lines, spans, n = [], [], 0
                for r in rows:
                    if lines and n + len(r.text) > MAX_LEN:
                        table_unit(b.path, "", lines, spans); lines, spans, n = [], [], 0
                    lines.append(r.text); spans.append((r.start, r.end)); n += len(r.text)
                if lines:
                    table_unit(b.path, "", lines, spans)
            else:
                header = _header_cells(hdr)
                intro = lead.text if lead is not None else (b.caption or "")
                extra = [(r.start, r.end) for r in hdr] + ([(lead.start, lead.end)] if lead is not None else [])
                wide = len(header) > WIDE_TABLE_COLS and len(data) <= 3
                items = []                      # (строка текста, координаты)
                if wide:                        # широкая таблица: одна запись на ячейку
                    for r in data:
                        cs = _cell_spans(r)
                        label = r.cells[0] if r.cells else ""
                        for c in range(1, len(r.cells)):
                            if r.cells[c] and c < len(header) and cs[c]:
                                items.append((f"{label} — {header[c]}: {r.cells[c]}", [cs[c]]))
                else:                           # обычная таблица: одна запись на строку
                    for r in data:
                        items.append((_row_kv(header, r.cells), [(r.start, r.end)]))
                room = TABLE_LEN - len(intro)
                lines, spans, n, first = [], [], 0, True
                for t, sp in items:
                    if lines and n + len(t) > room:
                        table_unit(b.path, intro, lines, spans + (extra if first else []))
                        lines, spans, n, first = [], [], 0, False
                    lines.append(t); spans.extend(sp); n += len(t)
                if lines:
                    table_unit(b.path, intro, lines, spans + (extra if first else []))
            lead = None; i = j
        else:
            i += 1
    flush()
    if opt.header:
        for u in units:
            u.header = ". ".join([doc.title] + ([" / ".join(u.path)] if u.path else [])) + "."
    return units


# ---------- глоссарий ----------

_TOKEN = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+")
_PAREN = re.compile(r"\(([^()]{2,120})\)")
_UPPER = re.compile(r"^[A-ZА-ЯЁ]{2,6}$")
_STOP_ABBR = {"США", "РФ", "СССР", "ЕС", "СНГ", "РАН", "СМИ", "ООО", "АО", "ИП", "НДС", "ВВП", "QR", "SMS", "NFC", "ID", "IT"}


def _expand_by_initials(prefix, abbr):
    toks = list(_TOKEN.finditer(prefix))
    for n in range(len(abbr), len(abbr) + 4):
        if n > len(toks):
            break
        cand = toks[-n:]
        initials = [t.group()[0].upper() for t in cand]
        if initials[0] != abbr[0]:
            continue
        it = iter(initials)
        if all(ch in it for ch in abbr):
            return prefix[cand[0].start():].strip(" «»\"',.")
    return None


def _expand_alias(prefix, alias):
    """Полное название для «(далее — Alias)»: кавычки «…» перед скобкой или фраза от однокоренного слова."""
    m = re.search(r"«([^»]{5,120})»\s*$", prefix)
    if m:
        return m.group(1).strip()
    sent = re.split(r"[.;:!?]\s", prefix)[-1]
    stem = alias.split()[0][:4].lower()
    toks = list(_TOKEN.finditer(sent))
    for t in reversed(toks[-18:]):
        if t.group().lower().startswith(stem):
            return sent[t.start():].strip(" ,")
    return None


def mine_glossary(docs):
    """Возвращает (global_abbr, local_alias).
    global_abbr: {АББР: {doc_id: расшифровка}};  local_alias: {doc_id: [(псевдоним, расшифровка, позиция)]}"""
    g, loc = defaultdict(dict), defaultdict(list)
    for d in docs:
        for b in d.blocks:
            if b.kind == "heading":
                continue
            for m in _PAREN.finditer(b.text):
                inner, prefix = m.group(1).strip(), b.text[:m.start()]
                pos = b.start + m.end()
                if inner.lower().startswith("далее"):
                    names = re.split(r",\s*|\s+или\s+", re.sub(r"^далее\s*[—–-]\s*", "", inner, flags=re.I))
                    for nm in (n.strip(" «»\"") for n in names):
                        if not nm:
                            continue
                        full = _expand_alias(prefix, nm)
                        if not full or full.lower() == nm.lower():
                            continue
                        if _UPPER.match(nm):
                            g[nm].setdefault(d.doc_id, full)
                        elif nm[0].isupper() and " " not in nm:
                            loc[d.doc_id].append((nm, full, pos))
                    continue
                dm = re.match(r"^([A-ZА-ЯЁ]{2,6})\s*[—–-]\s*(.{5,100})$", inner)
                if dm and dm.group(1) not in _STOP_ABBR:
                    g[dm.group(1)].setdefault(d.doc_id, dm.group(2).strip()); continue
                first = inner.split()[0].strip(",") if inner.split() else ""
                if _UPPER.match(first) and first not in _STOP_ABBR:
                    full = _expand_by_initials(prefix, first)
                    if full and len(full) < 120:
                        g[first].setdefault(d.doc_id, full)
    return dict(g), dict(loc)


def _phrase_re(phrase):
    """Регулярное выражение, терпимое к окончаниям: «Агентство по страхованию» ~ «Агентству по страхованию»."""
    toks = _TOKEN.findall(phrase)
    parts = [re.escape(t[:-2] if len(t) > 5 else t) + r"[A-Za-zА-Яа-яЁё]*" for t in toks]
    return re.compile(r"(?<![A-Za-zА-Яа-яЁё])" + r"[^A-Za-zА-Яа-яЁё0-9]+".join(parts), re.I)


def apply_glossary(units, docs, glossary):
    """Дописывает к фрагменту строку «Сокращения: …», если в нём есть сокращение без расшифровки
    или расшифровка без сокращения (запрос агента может прийти в любой из двух форм)."""
    g, loc = glossary
    best = {a: Counter(v.values()).most_common(1)[0][0] for a, v in g.items()}
    abbr_re = {a: re.compile(rf"(?<![A-Za-zА-Яа-яЁё]){re.escape(a)}(?![A-Za-zА-Яа-яЁё])") for a in g}
    full_re = {f: _phrase_re(f) for f in set(best.values()) | {x for v in g.values() for x in v.values()}
               | {f for v in loc.values() for _, f, _ in v}}
    for u in units:
        hay = u.header + "\n" + u.body
        start = min(s for s, _ in u.spans) if u.spans else 0
        notes = []
        for a in g:
            full = g[a].get(u.doc_id, best[a])
            has_abbr, has_full = bool(abbr_re[a].search(hay)), bool(full_re[full].search(hay))
            if has_abbr != has_full:
                notes.append(f"{a} — {full}")
        for alias, full, pos in loc.get(u.doc_id, []):
            alias_re = rf"(?<![A-Za-zА-Яа-яЁё]){re.escape(alias[:-1])}[а-яё]{{0,3}}(?![а-яё])"
            if start >= pos and re.search(alias_re, u.body) and not full_re[full].search(hay):
                item = f"{alias} — {full}"
                if item not in notes:
                    notes.append(item)
        if notes:
            u.note = "Сокращения: " + "; ".join(notes[:6]) + "."
    return units


# ---------- точка входа ----------

def transform(docs, opt: Options | None = None, glossary=None):
    opt = opt or Options()
    units = []
    for d in docs:
        units.extend(build_units(d, opt))
    if opt.glossary:
        apply_glossary(units, docs, glossary or mine_glossary(docs))
    return units


def add_questions(units, generate):
    """doc2query: к каждому чанку дописывается строка с вопросами, на которые он отвечает.
    generate — функция «список текстов -> список списков вопросов» (embed.QuestionGenerator).
    Модель читает чанк вместе с паспортом, чтобы в вопрос попадало название статьи."""
    texts = [(u.header + "\n" + u.body) if u.header else u.body for u in units]
    for u, qs in zip(units, generate(texts)):
        if qs:
            u.questions = "Вопросы: " + " ".join(q if q[-1] in "?.!" else q + "?" for q in qs)
    return units


def to_chunks(units):
    return [Chunk(u.doc_id, u.text, list(u.spans), u.kind) for u in units]


def to_markdown(doc, units):
    """Преобразованный документ в читаемом виде: каждый фрагмент самодостаточен."""
    lines, last = [f"# {doc.title}", ""], None
    for u in (x for x in units if x.doc_id == doc.doc_id):
        if u.path != last:
            if u.path:
                lines += [f"{'#' * (len(u.path) + 1)} {u.path[-1]}", ""]
            last = u.path
        lines.append(u.body)
        if u.note:
            lines.append(f"> {u.note}")
        lines.append("")
    return "\n".join(lines)


# ============================================================================
# Кэш векторов и оценок реранкера
# ============================================================================

class DiskCache:
    def __init__(self, name):
        root = os.environ.get("KB_CACHE")
        self.path = pathlib.Path(root) / (re.sub(r"[^\w.-]+", "_", name) + ".npz") if root else None
        self.data = {}
        if self.path and self.path.exists():
            with np.load(self.path) as z:                    # обычные массивы, без pickle
                self.data = dict(zip(z["keys"].tolist(), z["values"]))
        self.saved = len(self.data)

    @staticmethod
    def key(*parts):
        return hashlib.sha1("\x00".join(parts).encode("utf-8")).hexdigest()

    def save(self):
        if self.path and len(self.data) > self.saved:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "wb") as f:
                np.savez_compressed(f, keys=np.array(list(self.data)),
                                    values=np.array(list(self.data.values()), dtype="float32"))
            self.saved = len(self.data)


# ============================================================================
# Эмбеддер и реранкер (sentence-transformers)
# ============================================================================

DEFAULT_MODEL = "deepvk/USER-bge-m3"
DEFAULT_RERANKER = "BAAI/bge-reranker-v2-m3"
DEFAULT_QGEN = "doc2query/msmarco-russian-mt5-base-v1"
# версии моделей на Hugging Face, с которыми получены результаты; для других моделей берётся последняя
REVISIONS = {"deepvk/USER-bge-m3": "0cc6cfe48e260fb0474c753087a69369e88709ae",
             "BAAI/bge-reranker-v2-m3": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
             "doc2query/msmarco-russian-mt5-base-v1": "a7d5ede00d679dee611a7bd700275fb4f4b8667e"}
PREFIXES = {   # модель: (приставка запроса, приставка документа) — по карточкам моделей
    "intfloat/multilingual-e5-small": ("query: ", "passage: "),
    "intfloat/multilingual-e5-base": ("query: ", "passage: "),
    "intfloat/multilingual-e5-large": ("query: ", "passage: "),
    "sergeyzh/BERTA": ("search_query: ", "search_document: "),
    "ai-forever/FRIDA": ("search_query: ", "search_document: "),
    "deepvk/USER-bge-m3": ("", ""),
    "BAAI/bge-m3": ("", ""),
}


class Embedder:
    def __init__(self, name=DEFAULT_MODEL):
        self.name, self.model = name, None
        self.q_prefix, self.p_prefix = PREFIXES.get(name, ("", ""))
        self.cache = DiskCache("vectors_" + name)

    def encode(self, texts, prefix="", batch=16):
        texts = [prefix + t for t in texts]
        keys = [DiskCache.key(t) for t in texts]
        todo = {k: t for k, t in zip(keys, texts) if k not in self.cache.data}
        if todo:
            if self.model is None:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(self.name, revision=REVISIONS.get(self.name))
            vecs = self.model.encode(list(todo.values()), batch_size=batch, normalize_embeddings=True,
                                     show_progress_bar=False)
            self.cache.data.update(zip(todo, np.asarray(vecs, dtype="float32")))
            self.cache.save()
        return np.stack([self.cache.data[k] for k in keys])

    def passages(self, texts):
        return self.encode(texts, self.p_prefix)

    def queries(self, texts):
        return self.encode(texts, self.q_prefix)


class Reranker:
    """Кросс-энкодер: читает вопрос и чанк вместе и оценивает, отвечает ли чанк на вопрос."""

    def __init__(self, name=DEFAULT_RERANKER, max_length=512):
        self.name, self.max_length, self.model = name, max_length, None
        self.cache = DiskCache("rerank_" + name)

    def score(self, query, texts):
        keys = [DiskCache.key(query, t) for t in texts]
        todo = {k: t for k, t in zip(keys, texts) if k not in self.cache.data}
        if todo:
            if self.model is None:
                from sentence_transformers import CrossEncoder
                self.model = CrossEncoder(self.name, max_length=self.max_length, revision=REVISIONS.get(self.name))
            scores = self.model.predict([(query, t) for t in todo.values()], show_progress_bar=False)
            self.cache.data.update(zip(todo, (float(s) for s in scores)))
        return [float(self.cache.data[k]) for k in keys]


class QuestionGenerator:
    """doc2query (Nogueira et al., 2019, arXiv:1904.08375): модель читает чанк и пишет вопросы,
    на которые он отвечает. Вопросы дописываются к чанку, и запрос, заданный другими словами,
    встречает в индексе похожую формулировку. Поиск лучом (beam search) без случайности:
    при повторном запуске вопросы те же. Сгенерированное хранится в кэше по тексту чанка."""

    def __init__(self, name=DEFAULT_QGEN, n=3, beams=5, max_input=384, max_output=48):
        self.name, self.n, self.beams, self.max_input, self.max_output = name, n, beams, max_input, max_output
        root = os.environ.get("KB_CACHE")
        self.path = pathlib.Path(root) / (re.sub(r"[^\w.-]+", "_", "questions_" + name) + ".json") if root else None
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path and self.path.exists() else {}

    def generate(self, texts, batch=16):
        """Обращение к модели: для каждого текста n вопросов."""
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(self.name, revision=REVISIONS.get(self.name))
        model = AutoModelForSeq2SeqLM.from_pretrained(self.name, revision=REVISIONS.get(self.name)).to(device).eval()
        out = []
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], return_tensors="pt", padding=True, truncation=True, max_length=self.max_input).to(device)
            with torch.no_grad():
                ids = model.generate(**enc, max_length=self.max_output, num_beams=self.beams, num_return_sequences=self.n,
                                     no_repeat_ngram_size=2, early_stopping=True, do_sample=False)
            dec = tok.batch_decode(ids, skip_special_tokens=True)
            out += [dec[j:j + self.n] for j in range(0, len(dec), self.n)]
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        return out

    def __call__(self, texts):
        keys = [DiskCache.key(str(self.n), str(self.beams), t) for t in texts]
        todo = {k: t for k, t in zip(keys, texts) if k not in self.data}
        if todo:
            for k, qs in zip(todo, self.generate(list(todo.values()))):
                self.data[k] = list(dict.fromkeys(" ".join(q.split()) for q in qs if q.strip()))   # без повторов
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        return [self.data[k] for k in keys]


# ============================================================================
# Поиск: FAISS, BM25, слияние списков, реранкер
# ============================================================================

_stemmer = Stemmer.Stemmer("russian")


def tokens(text):
    """Слова и числа в нижнем регистре; слова приводятся к основе, чтобы «вклада» находило «вклад»."""
    return _stemmer.stemWords(re.findall(r"[0-9]+(?:[.,][0-9]+)*|[a-zа-я]+", text.lower().replace("ё", "е")))


class Searcher:
    """Индекс по списку чанков. mode: "dense" — только векторы, "bm25" — только слова, "hybrid" — оба."""

    def __init__(self, chunks, embedder, vectors=None, reranker=None, rerank_depth=20):
        self.chunks, self.emb = chunks, embedder
        self.reranker, self.rerank_depth = reranker, rerank_depth     # reranker: embed.Reranker или None
        P = embedder.passages([c.text for c in chunks]) if vectors is None else vectors
        self.vectors = np.ascontiguousarray(P, dtype="float32")
        self.faiss = faiss.IndexFlatIP(self.vectors.shape[1])       # нормированные векторы: скалярное произведение = косинус
        self.faiss.add(self.vectors)
        self.bm25 = bm25s.BM25()
        self.bm25.index([tokens(c.text) for c in chunks], show_progress=False)

    def _dense(self, queries, depth):
        scores, ids = self.faiss.search(np.ascontiguousarray(self.emb.queries(queries), dtype="float32"), depth)
        return [{str(i): float(s) for i, s in zip(ids[q], scores[q])} for q in range(len(queries))]

    def _bm25(self, queries, depth):
        out = []
        for q in queries:
            ids, scores = self.bm25.retrieve([tokens(q)], k=depth, show_progress=False)
            out.append({str(i): float(s) for i, s in zip(ids[0], scores[0])})
        return out

    def rank(self, queries, mode="dense", rerank=True, top_n=50, depth=100, rrf_k=60):
        """Для каждого запроса — номера чанков по убыванию релевантности.
        mode — как отбираются кандидаты; rerank — пересортировать ли первые из них реранкером."""
        depth = min(depth, len(self.chunks))
        runs = []
        if mode in ("dense", "hybrid"):
            runs.append(Run({f"q{i}": r for i, r in enumerate(self._dense(queries, depth))}))
        if mode in ("bm25", "hybrid"):
            runs.append(Run({f"q{i}": r for i, r in enumerate(self._bm25(queries, depth))}))
        run = runs[0] if len(runs) == 1 else fuse(runs=runs, method="rrf", params={"k": rrf_k})
        ranked = run.to_dict()
        orders = [[int(c) for c, _ in sorted(ranked[f"q{i}"].items(), key=lambda kv: -kv[1])][:top_n]
                  for i in range(len(queries))]
        if self.reranker is not None and rerank:
            orders = [self._rerank(q, o) for q, o in zip(queries, orders)]
            self.reranker.cache.save()
        return orders

    def _rerank(self, query, order):
        """Реранкер читает вопрос и чанк вместе и заново сортирует первые rerank_depth результатов."""
        head, tail = order[:self.rerank_depth], order[self.rerank_depth:]
        scores = self.reranker.score(query, [self.chunks[i].text for i in head])
        return [i for _, i in sorted(zip(scores, head), key=lambda p: -p[0])] + tail

    def search(self, query, k=5, mode="dense", rerank=True):
        """Первые k чанков по запросу: [(место, чанк)]."""
        order = self.rank([query], mode, rerank, top_n=max(k, self.rerank_depth))[0]
        return [(r, self.chunks[i]) for r, i in enumerate(order[:k], 1)]


# ============================================================================
# Оценка: Recall@k и MRR (ranx) по исходным координатам
# ============================================================================

KS = (1, 3, 5)
METRICS = [f"recall@{k}" for k in KS] + ["mrr"]


def _covers(chunk, span, min_share=0.5):
    doc, s, e = span
    if chunk.doc_id != doc:
        return False
    got = sum(max(0, min(e, ce) - max(s, cs)) for cs, ce in chunk.spans)
    return got >= min_share * (e - s)


def evaluate(searcher, questions, mode="dense", rerank=True, top_n=50):
    """Возвращает по строке на вопрос: места верных чанков, Recall@k, обратный ранг, первые пять чанков.

    Для ranx каждое место ответа — отдельный запрос с одним верным документом ("hit"):
    им помечается первый чанк выдачи, покрывающий это место. Recall@k вопроса — среднее
    по его местам, обратный ранг — лучший из них."""
    chunks = searcher.chunks
    orders = searcher.rank([q["question"] for q in questions], mode, rerank, top_n)
    qrels, run, rows = {}, {}, []
    for q, order in zip(questions, orders):
        hop_ranks = []
        for h, hop in enumerate(q["hops"]):
            rank = next((r for r, ci in enumerate(order, 1) if any(_covers(chunks[ci], a["span"]) for a in hop)), None)
            hop_ranks.append(rank)
            key = f"{q['id']}|{h}"
            qrels[key] = {"hit": 1}
            run[key] = {("hit" if r == rank else f"chunk{ci}"): float(len(order) - r) for r, ci in enumerate(order, 1)}
        rows.append({"id": q["id"], "type": q["type"], "question": q["question"], "hop_ranks": hop_ranks,
                     "top": [{"rank": r, "doc": chunks[ci].doc_id, "kind": chunks[ci].kind, "text": chunks[ci].text}
                             for r, ci in enumerate(order[:5], 1)]})
    ranx_run = Run(run)
    ranx_evaluate(Qrels(qrels), ranx_run, METRICS, make_comparable=True)
    scores = ranx_run.scores                      # {метрика: {запрос: значение}}
    for row in rows:
        places = [f"{row['id']}|{h}" for h in range(len(row["hop_ranks"]))]
        for k in KS:
            row[f"recall@{k}"] = sum(float(scores[f"recall@{k}"][p]) for p in places) / len(places)
        row["rr"] = max(float(scores["mrr"][p]) for p in places)
        # сверка с прямым подсчётом по местам чанков
        first = min((r for r in row["hop_ranks"] if r), default=None)
        assert abs(row["rr"] - (1.0 / first if first else 0.0)) < 1e-9
        for k in KS:
            direct = sum(1.0 for r in row["hop_ranks"] if r and r <= k) / len(places)
            assert abs(row[f"recall@{k}"] - direct) < 1e-9
    return rows


def summarize(rows):
    def agg(sel):
        if not sel:
            return None
        m = {"n": len(sel)}
        for k in KS:
            m[f"recall@{k}"] = sum(r[f"recall@{k}"] for r in sel) / len(sel)
        m["mrr"] = sum(r["rr"] for r in sel) / len(sel)
        return m
    out = {"all": agg(rows)}
    for t in sorted({r["type"] for r in rows}):
        out[t] = agg([r for r in rows if r["type"] == t])
    return out


# ============================================================================
# Тестовый набор
# ============================================================================

def bind_questions(docs, questions):
    """Привязывает эталонные фрагменты к координатам: у каждой альтернативы хопа появляется
    span=(doc, start, end). Фрагмент обязан встречаться в документе ровно один раз."""
    by_id = {d.doc_id: d for d in docs}
    errors = []
    for q in questions:
        for hop in q["hops"]:
            for alt in hop:
                text = by_id[alt["doc"]].text
                n = text.count(alt["fragment"])
                if n != 1:
                    errors.append(f"{q['id']}: фрагмент встречается {n} раз в {alt['doc']}: {alt['fragment']!r}")
                    continue
                s = text.index(alt["fragment"])
                alt["span"] = (alt["doc"], s, s + len(alt["fragment"]))
    if errors:
        raise ValueError("Ошибки тестового набора:\n" + "\n".join(errors))
    return questions


QUESTIONS = {}

# набор A (исходные формулировки)
QUESTIONS['questions.jsonl'] = [json.loads(line) for line in r'''
{"id": "q01", "type": "table", "question": "Ключевая ставка Банка России в январе 2015 года", "answer": "17,0 % годовых (действовала с 16.12.2014 по 01.02.2015)", "hops": [[{"doc": "doc13", "fragment": "16.12.2014 — 01.02.2015 17,0 ↗ 6,5"}]]}
{"id": "q02", "type": "table", "question": "Чистая прибыль НСПК за 2020 год", "answer": "8,2 млрд руб.", "hops": [[{"doc": "doc03", "fragment": "2020 22,2 8,2"}]]}
{"id": "q03", "type": "table", "question": "Через какую национальную QR-систему проходит оплата по QR-коду в Индонезии?", "answer": "QRIS", "hops": [[{"doc": "doc02", "fragment": "Индонезия QRIS Более 40 млн торговых точек"}]]}
{"id": "q04", "type": "table", "question": "В каких странах клиент Т-Банка может оплатить покупку по QR-коду за рубежом?", "answer": "Азербайджан, Армения, Вьетнам, Киргизия, Таджикистан", "hops": [[{"doc": "doc02", "fragment": "Т-Банк Азербайджан, Армения, Вьетнам, Киргизия, Таджикистан (5 стран)"}]]}
{"id": "q05", "type": "table", "question": "Сколько символов в номере IBAN для Германии?", "answer": "22", "hops": [[{"doc": "doc17", "fragment": "Германия 22 18n DEkk bbbb bbbb cccc cccc cc"}]]}
{"id": "q06", "type": "table", "question": "Переплата по лизингу и по кредиту при сделке на 1 000 000 руб. с авансом 30 %", "answer": "Лизинг — 519 780,69 руб., кредит — 366 523,95 руб.", "hops": [[{"doc": "doc21", "fragment": "Переплата, руб 519 780,69 366 523,95 0"}]]}
{"id": "q07", "type": "table", "question": "Какая доля микропредприятий не имеет действующих кредитов по опросу НАФИ?", "answer": "76 %", "hops": [[{"doc": "doc27", "fragment": "Действующих кредитов нет 69 76 68 61"}]]}
{"id": "q08", "type": "table", "question": "Дата запуска системы быстрых платежей FPS в Великобритании", "answer": "27 мая 2008 г.", "hops": [[{"doc": "doc02", "fragment": "Великобритания FPS 27 мая 2008 г."}]]}
{"id": "q09", "type": "table", "question": "Объём автокредитов, выданных Росбанком в 2010 году", "answer": "33 388 108,50 тыс. руб.", "hops": [[{"doc": "doc26", "fragment": "3 Росбанк 33 388 108.50 8 581 513.33 289.07"}]]}
{"id": "q10", "type": "table", "question": "Объём вкладов физических лиц в российских банках в 2012 году", "answer": "13 057,6 млрд руб.", "hops": [[{"doc": "doc11", "fragment": "13 057,6"}]]}
{"id": "q11", "type": "abbr", "question": "Ставка страховых взносов банков в фонд обязательного страхования вкладов", "answer": "0,1 % среднего размера страхуемых вкладов за квартал", "hops": [[{"doc": "doc12", "fragment": "Ставка страховых взносов банков в Фонд устанавливается советом директоров Агентства и в настоящее время составляет 0,1 % среднего размера страхуемых вкладов физических лиц в банке за соответствующий квартал"}]]}
{"id": "q12", "type": "abbr", "question": "Через сколько дней Агентство по страхованию вкладов начинает выплаты вкладчикам банка с отозванной лицензией?", "answer": "В течение трёх рабочих дней после подачи документов, но не ранее 14 дней со дня страхового случая", "hops": [[{"doc": "doc12", "fragment": "Выплаты вкладчикам начинаются в течение трех рабочих дней со дня представления вкладчиком в Агентство документов, но не ранее 14 дней со дня наступления страхового случая"}]]}
{"id": "q13", "type": "abbr", "question": "Кто оператор универсального платёжного QR-кода в России?", "answer": "НСПК (Национальная система платёжных карт)", "hops": [[{"doc": "doc02", "fragment": "универсальный платёжный QR-код (УПК), оператором которого выступает НСПК"}]]}
{"id": "q14", "type": "abbr", "question": "Через какой центр проходят внутрироссийские авторизационные запросы по картам Visa?", "answer": "Через операционный и платёжный клиринговый центр (ОПКЦ) НСПК", "hops": [[{"doc": "doc03", "fragment": "через операционный и платёжный клиринговый центр (ОПКЦ) НСПК"}]]}
{"id": "q15", "type": "abbr", "question": "Какие комиссии по банковским картам не учитываются при расчёте полной стоимости кредита?", "answer": "Комиссии за операции в валюте, отличной от валюты счёта; за приостановление операций по карте; за зачисление средств другими кредитными организациями", "hops": [[{"doc": "doc10", "fragment": "комиссии за осуществление операций в валюте, отличной от валюты счёта"}]]}
{"id": "q16", "type": "abbr", "question": "Как называется сервис 3-D Secure у платёжной системы «Мир»?", "answer": "MirAccept", "hops": [[{"doc": "doc24", "fragment": "как MirAccept"}]]}
{"id": "q17", "type": "abbr", "question": "Какому российскому термину соответствует APR?", "answer": "Полная стоимость кредита (ПСК)", "hops": [[{"doc": "doc10", "fragment": "Полная стоимость кредита является аналогом термина annual percentage rate of charge (APR)"}]]}
{"id": "q18", "type": "abbr", "question": "Сколько банков участвует в системе страхования вкладов в России?", "answer": "761 банк (на 19 октября 2018 г.)", "hops": [[{"doc": "doc12", "fragment": "В настоящее время в ССВ входит 761 банк"}]]}
{"id": "q19", "type": "context", "question": "Застрахованы ли вклады на предъявителя?", "answer": "Нет, вклады на предъявителя не подлежат страхованию", "hops": [[{"doc": "doc12", "fragment": "Вклады на предъявителя."}]]}
{"id": "q20", "type": "context", "question": "Размер комиссии при мобильном эквайринге", "answer": "2,5—3 %", "hops": [[{"doc": "doc01", "fragment": "При этом размер комиссии составляет 2,5—3 %"}]]}
{"id": "q21", "type": "context", "question": "Операции на какую сумму банк обязан проверять в рамках финансового мониторинга по расчётному счёту?", "answer": "Все операции на суммы свыше 600 000 рублей", "hops": [[{"doc": "doc14", "fragment": "операции на суммы, превышающие 600 000 рублей"}]]}
{"id": "q22", "type": "context", "question": "В каких случаях держатель карты может оспорить платёж через чарджбэк?", "answer": "Товар не получен; получен не тот или бракованный товар без возврата денег; списана сумма больше цены; ошибочное или повторное списание", "hops": [[{"doc": "doc23", "fragment": "товар или услуга были оплачены, но не были получены;"}]]}
{"id": "q23", "type": "context", "question": "Что означает пометка OUR в международном банковском переводе?", "answer": "Все комиссии оплачивает отправитель платежа", "hops": [[{"doc": "doc15", "fragment": "Пометка OUR (наша комиссия) означает, что расходы по оплате всех комиссий будет нести отправитель платежа"}]]}
{"id": "q24", "type": "context", "question": "Кто отвечает за операцию по украденной карте, если интернет-магазин не поддерживает 3-D Secure?", "answer": "Продавец (торгово-сервисное предприятие)", "hops": [[{"doc": "doc24", "fragment": "финансовую ответственность за операции по украденным картам несёт продавец"}]]}
{"id": "q25", "type": "context", "question": "Как рассчитывается лимит овердрафта авансом?", "answer": "L = S(a) / 3, где S(a) — месячный кредитовый оборот по расчётному счёту за вычетом предстоящих платежей по кредитам", "hops": [[{"doc": "doc06", "fragment": "L = S (a) / 3 где: ML — Расчётный лимит овердрафта; S (а) — месячный кредитовый оборот по расчётному счету клиента за вычетом предстоящих платежей"}]]}
{"id": "q26", "type": "context", "question": "Какая доля инкассируемой выручки в оборотах нужна для овердрафта под инкассацию?", "answer": "Не менее 75 % оборотов по кредиту расчётного счёта", "hops": [[{"doc": "doc06", "fragment": "обороты по кредиту расчётного счёта которого не менее чем на 75 % составляет инкассируемая денежная выручка"}, {"doc": "doc06", "fragment": "не менее 75 % оборотов по кредиту расчётного счёта которого составляет инкассируемая денежная выручка"}]]}
{"id": "q27", "type": "context", "question": "Какую часть кредитной истории получает суд по уголовному делу?", "answer": "Дополнительную (закрытую) часть", "hops": [[{"doc": "doc08", "fragment": "в суд (судье) по уголовному делу, находящемуся в его производстве, а при наличии согласия прокурора в органы предварительного следствия по возбужденному уголовному делу, находящемуся в их производстве, — дополнительную (закрытую) часть кредитной истории"}]]}
{"id": "q28", "type": "context", "question": "С какой версии Android работает Mir Pay?", "answer": "С Android 6.0, при поддержке NFC", "hops": [[{"doc": "doc03", "fragment": "смартфонов на Android (начиная от версии 6.0) с поддержкой технологии NFC"}]]}
{"id": "q29", "type": "plain", "question": "Сколько раз в год Банк России принимает решение по ключевой ставке?", "answer": "Восемь раз в год", "hops": [[{"doc": "doc13", "fragment": "задаёт уровень ключевой ставки восемь раз в год"}]]}
{"id": "q30", "type": "plain", "question": "Сколько лет хранится кредитная история после погашения кредита?", "answer": "15 лет", "hops": [[{"doc": "doc08", "fragment": "Кредитные истории хранятся в бюро кредитных историй в течение 15 лет после погашения"}]]}
{"id": "q31", "type": "plain", "question": "Максимальная сумма одной операции в СБП", "answer": "1 млн рублей", "hops": [[{"doc": "doc02", "fragment": "Максимальный размер одной операции в СБП — 1 млн рублей"}]]}
{"id": "q32", "type": "plain", "question": "Дебиторскую задолженность с каким сроком обычно выкупает факторинговая компания?", "answer": "Краткосрочную, как правило не более 180 дней", "hops": [[{"doc": "doc20", "fragment": "как правило, не превышающей 180 дней"}]]}
{"id": "q33", "type": "plain", "question": "Какой лимит наличных расчётов между юридическими лицами по одному договору?", "answer": "100 000 рублей", "hops": [[{"doc": "doc14", "fragment": "наличными средствами более чем на 100 000 рублей"}]]}
{"id": "q34", "type": "plain", "question": "Что означают первые шесть цифр номера банковской карты?", "answer": "Идентификационный номер банка (BIN)", "hops": [[{"doc": "doc04", "fragment": "первые шесть цифр — идентификационный номер банка (BIN)"}]]}
{"id": "q35", "type": "multihop", "question": "Кто выполняет роль операционного и платёжного клирингового центра СБП и кому принадлежит эта организация?", "answer": "НСПК; на 100 % принадлежит Центральному банку РФ", "hops": [[{"doc": "doc02", "fragment": "операционным и платёжным клиринговым центром является Национальная система платёжных карт"}, {"doc": "doc03", "fragment": "НСПК является операционным и платёжным клиринговым центром Системы быстрых платежей (СБП)"}, {"doc": "doc03", "fragment": "операционный и платёжный клиринговый центр Системы быстрых платежей (СБП)"}], [{"doc": "doc03", "fragment": "АО НСПК на 100 % принадлежит Центральному банку Российской Федерации"}]]}
{"id": "q36", "type": "multihop", "question": "Какая ключевая ставка действовала в день запуска Системы быстрых платежей?", "answer": "СБП запущена 28 января 2019 года; ставка в этот период — 7,75 %", "hops": [[{"doc": "doc02", "fragment": "28 января 2019 года Система быстрых платежей (СБП) запущена в России"}, {"doc": "doc03", "fragment": "Сама система была запущена в России 28 января 2019 года"}], [{"doc": "doc13", "fragment": "17.12.2018 — 16.06.2019 7,75 ↗ 0,25"}]]}
{"id": "q37", "type": "multihop", "question": "Застрахованы ли деньги на кредитной карте и на обезличенном металлическом счёте?", "answer": "Нет в обоих случаях: кредитные карты исключены из страхования средств на картах, обезличенные металлические счета не подлежат страхованию", "hops": [[{"doc": "doc12", "fragment": "Подлежат страхованию также денежные средства на банковских картах (кроме кредитных карт)"}], [{"doc": "doc12", "fragment": "Средства на обезличенных металлических счетах"}]]}
{"id": "q38", "type": "multihop", "question": "Какой банк первым выпустил карты «Мир»-Maestro и в скольких странах он даёт оплату по QR-коду за рубежом?", "answer": "Газпромбанк; 4 страны (Турция, Китай, Казахстан, Узбекистан)", "hops": [[{"doc": "doc03", "fragment": "карты «Мир»-Maestro выпустил Газпромбанк"}], [{"doc": "doc02", "fragment": "Газпромбанк Турция, Китай, Казахстан, Узбекистан (4 страны)"}]]}
{"id": "q39", "type": "multihop", "question": "Каким разрядам БИК соответствуют последние три цифры корреспондентского счёта и что кодирует первый разряд БИК?", "answer": "7-му, 8-му и 9-му разрядам БИК; первый разряд — участие и вид участия в платёжной системе", "hops": [[{"doc": "doc15", "fragment": "соответствующий 7-му, 8-му, 9-му разрядам БИК"}], [{"doc": "doc16", "fragment": "первый разряд слева отражает информацию об участии и виде участия в платежной системе"}]]}
{"id": "q40", "type": "multihop", "question": "Сравнить комиссию торгового эквайринга и интернет-эквайринга", "answer": "Торговый — 1,5—2,5 %, интернет-эквайринг — 3—6 % от суммы транзакции", "hops": [[{"doc": "doc01", "fragment": "взимается комиссия в размере 1,5—2,5 % от суммы транзакции"}], [{"doc": "doc01", "fragment": "обходится магазинам в 3—6 % от суммы транзакции"}]]}
{"id": "q41", "type": "multihop", "question": "Чем ставка рефинансирования отличается от ключевой ставки Банка России?", "answer": "Ставка рефинансирования — информационная (референсная) ставка; ключевая — основной инструмент денежно-кредитной политики", "hops": [[{"doc": "doc27", "fragment": "Процентная ставка рефинансирования представляет собой информационную (референсную) процентную ставку Банка России"}], [{"doc": "doc13", "fragment": "Ключевая ставка Банка России — основной инструмент денежно-кредитной политики Банка России"}]]}
{"id": "q42", "type": "multihop", "question": "Как меняется ответственность за мошенническую операцию, если оплата прошла аутентификацию 3-D Secure, по сравнению с обычной транзакцией?", "answer": "Без 3-D Secure отвечает продавец; с 3-D Secure ответственность переносится на банк-эмитент либо держателя карты", "hops": [[{"doc": "doc24", "fragment": "финансовую ответственность за операции по украденным картам несёт продавец"}], [{"doc": "doc24", "fragment": "ответственность за возмещение ущерба переносится на банк-эмитент"}]]}
'''.strip().splitlines()]

# набор B (перефразированные)
QUESTIONS['questions_paraphrased.jsonl'] = [json.loads(line) for line in r'''
{"id": "q01p", "type": "table", "question": "Какой была ставка ЦБ в январе 2015-го?", "answer": "17,0 % годовых (действовала с 16.12.2014 по 01.02.2015)", "hops": [[{"doc": "doc13", "fragment": "16.12.2014 — 01.02.2015 17,0 ↗ 6,5"}]], "base_id": "q01"}
{"id": "q02p", "type": "table", "question": "Сколько заработал оператор карт «Мир» чистыми в 2020 году?", "answer": "8,2 млрд руб.", "hops": [[{"doc": "doc03", "fragment": "2020 22,2 8,2"}]], "base_id": "q02"}
{"id": "q03p", "type": "table", "question": "Как называется индонезийская система оплаты по QR, с которой работают российские банки?", "answer": "QRIS", "hops": [[{"doc": "doc02", "fragment": "Индонезия QRIS Более 40 млн торговых точек"}]], "base_id": "q03"}
{"id": "q04p", "type": "table", "question": "Клиент Т-Банка едет за границу: где у него сработает оплата через QR?", "answer": "Азербайджан, Армения, Вьетнам, Киргизия, Таджикистан", "hops": [[{"doc": "doc02", "fragment": "Т-Банк Азербайджан, Армения, Вьетнам, Киргизия, Таджикистан (5 стран)"}]], "base_id": "q04"}
{"id": "q05p", "type": "table", "question": "Длина немецкого IBAN", "answer": "22", "hops": [[{"doc": "doc17", "fragment": "Германия 22 18n DEkk bbbb bbbb cccc cccc cc"}]], "base_id": "q05"}
{"id": "q06p", "type": "table", "question": "На сколько дороже обходится лизинг, чем кредит, в примере со сделкой на миллион рублей?", "answer": "Лизинг — 519 780,69 руб., кредит — 366 523,95 руб.", "hops": [[{"doc": "doc21", "fragment": "Переплата, руб 519 780,69 366 523,95 0"}]], "base_id": "q06"}
{"id": "q07p", "type": "table", "question": "Какой процент самых маленьких компаний вообще не кредитуется, по данным НАФИ?", "answer": "76 %", "hops": [[{"doc": "doc27", "fragment": "Действующих кредитов нет 69 76 68 61"}]], "base_id": "q07"}
{"id": "q08p", "type": "table", "question": "Когда британцы запустили свою систему мгновенных платежей?", "answer": "27 мая 2008 г.", "hops": [[{"doc": "doc02", "fragment": "Великобритания FPS 27 мая 2008 г."}]], "base_id": "q08"}
{"id": "q09p", "type": "table", "question": "Сколько автокредитов в деньгах выдал Росбанк за 2010 год?", "answer": "33 388 108,50 тыс. руб.", "hops": [[{"doc": "doc26", "fragment": "3 Росбанк 33 388 108.50 8 581 513.33 289.07"}]], "base_id": "q09"}
{"id": "q10p", "type": "table", "question": "Сколько денег население держало на депозитах в 2012 году?", "answer": "13 057,6 млрд руб.", "hops": [[{"doc": "doc11", "fragment": "13 057,6"}]], "base_id": "q10"}
{"id": "q11p", "type": "abbr", "question": "Какой процент от вкладов банки отчисляют в АСВ каждый квартал?", "answer": "0,1 % среднего размера страхуемых вкладов за квартал", "hops": [[{"doc": "doc12", "fragment": "Ставка страховых взносов банков в Фонд устанавливается советом директоров Агентства и в настоящее время составляет 0,1 % среднего размера страхуемых вкладов физических лиц в банке за соответствующий квартал"}]], "base_id": "q11"}
{"id": "q12p", "type": "abbr", "question": "Когда вкладчик начнёт получать возмещение от АСВ после краха банка?", "answer": "В течение трёх рабочих дней после подачи документов, но не ранее 14 дней со дня страхового случая", "hops": [[{"doc": "doc12", "fragment": "Выплаты вкладчикам начинаются в течение трех рабочих дней со дня представления вкладчиком в Агентство документов, но не ранее 14 дней со дня наступления страхового случая"}]], "base_id": "q12"}
{"id": "q13p", "type": "abbr", "question": "Какая организация отвечает за единый QR-код для оплаты, обязательный с сентября 2026 года?", "answer": "НСПК (Национальная система платёжных карт)", "hops": [[{"doc": "doc02", "fragment": "универсальный платёжный QR-код (УПК), оператором которого выступает НСПК"}]], "base_id": "q13"}
{"id": "q14p", "type": "abbr", "question": "Кто процессит операции по картам Visa внутри России?", "answer": "Через операционный и платёжный клиринговый центр (ОПКЦ) НСПК", "hops": [[{"doc": "doc03", "fragment": "через операционный и платёжный клиринговый центр (ОПКЦ) НСПК"}]], "base_id": "q14"}
{"id": "q15p", "type": "abbr", "question": "Входит ли комиссия за конвертацию валюты по карте в ПСК?", "answer": "Комиссии за операции в валюте, отличной от валюты счёта; за приостановление операций по карте; за зачисление средств другими кредитными организациями", "hops": [[{"doc": "doc10", "fragment": "комиссии за осуществление операций в валюте, отличной от валюты счёта"}]], "base_id": "q15"}
{"id": "q16p", "type": "abbr", "question": "Аналог Verified by Visa для карт «Мир»", "answer": "MirAccept", "hops": [[{"doc": "doc24", "fragment": "как MirAccept"}]], "base_id": "q16"}
{"id": "q17p", "type": "abbr", "question": "Как по-русски называется показатель annual percentage rate?", "answer": "Полная стоимость кредита (ПСК)", "hops": [[{"doc": "doc10", "fragment": "Полная стоимость кредита является аналогом термина annual percentage rate of charge (APR)"}]], "base_id": "q17"}
{"id": "q18p", "type": "abbr", "question": "Число банков — участников ССВ", "answer": "761 банк (на 19 октября 2018 г.)", "hops": [[{"doc": "doc12", "fragment": "В настоящее время в ССВ входит 761 банк"}]], "base_id": "q18"}
{"id": "q19p", "type": "context", "question": "Вернёт ли АСВ деньги по вкладу на предъявителя, если у банка отзовут лицензию?", "answer": "Нет, вклады на предъявителя не подлежат страхованию", "hops": [[{"doc": "doc12", "fragment": "Вклады на предъявителя."}]], "base_id": "q19"}
{"id": "q20p", "type": "context", "question": "Сколько процентов берёт банк за приём карт через mPOS?", "answer": "2,5—3 %", "hops": [[{"doc": "doc01", "fragment": "При этом размер комиссии составляет 2,5—3 %"}]], "base_id": "q20"}
{"id": "q21p", "type": "context", "question": "Начиная с какой суммы платежа банк обязательно проверяет операцию на отмывание денег?", "answer": "Все операции на суммы свыше 600 000 рублей", "hops": [[{"doc": "doc14", "fragment": "операции на суммы, превышающие 600 000 рублей"}]], "base_id": "q21"}
{"id": "q22p", "type": "context", "question": "Клиент оплатил товар картой, но не получил его — на каком основании банк может вернуть деньги?", "answer": "Товар не получен; получен не тот или бракованный товар без возврата денег; списана сумма больше цены; ошибочное или повторное списание", "hops": [[{"doc": "doc23", "fragment": "товар или услуга были оплачены, но не были получены;"}]], "base_id": "q22"}
{"id": "q23p", "type": "context", "question": "Кто платит комиссии банков-посредников при переводе с типом OUR?", "answer": "Все комиссии оплачивает отправитель платежа", "hops": [[{"doc": "doc15", "fragment": "Пометка OUR (наша комиссия) означает, что расходы по оплате всех комиссий будет нести отправитель платежа"}]], "base_id": "q23"}
{"id": "q24p", "type": "context", "question": "Магазин принял оплату украденной картой без подтверждения кодом — на ком убытки?", "answer": "Продавец (торгово-сервисное предприятие)", "hops": [[{"doc": "doc24", "fragment": "финансовую ответственность за операции по украденным картам несёт продавец"}]], "base_id": "q24"}
{"id": "q25p", "type": "context", "question": "Формула расчёта лимита для авансового овердрафта юрлица", "answer": "L = S(a) / 3, где S(a) — месячный кредитовый оборот по расчётному счёту за вычетом предстоящих платежей по кредитам", "hops": [[{"doc": "doc06", "fragment": "L = S (a) / 3 где: ML — Расчётный лимит овердрафта; S (а) — месячный кредитовый оборот по расчётному счету клиента за вычетом предстоящих платежей"}]], "base_id": "q25"}
{"id": "q26p", "type": "context", "question": "Требование к доле инкассации для овердрафта под инкассируемую выручку", "answer": "Не менее 75 % оборотов по кредиту расчётного счёта", "hops": [[{"doc": "doc06", "fragment": "обороты по кредиту расчётного счёта которого не менее чем на 75 % составляет инкассируемая денежная выручка"}, {"doc": "doc06", "fragment": "не менее 75 % оборотов по кредиту расчётного счёта которого составляет инкассируемая денежная выручка"}]], "base_id": "q26"}
{"id": "q27p", "type": "context", "question": "Могут ли следствие или суд увидеть закрытую часть кредитной истории?", "answer": "Дополнительную (закрытую) часть", "hops": [[{"doc": "doc08", "fragment": "в суд (судье) по уголовному делу, находящемуся в его производстве, а при наличии согласия прокурора в органы предварительного следствия по возбужденному уголовному делу, находящемуся в их производстве, — дополнительную (закрытую) часть кредитной истории"}]], "base_id": "q27"}
{"id": "q28p", "type": "context", "question": "Требования к телефону для оплаты через Mir Pay", "answer": "С Android 6.0, при поддержке NFC", "hops": [[{"doc": "doc03", "fragment": "смартфонов на Android (начиная от версии 6.0) с поддержкой технологии NFC"}]], "base_id": "q28"}
{"id": "q29p", "type": "plain", "question": "Как часто совет директоров ЦБ пересматривает ключевую ставку?", "answer": "Восемь раз в год", "hops": [[{"doc": "doc13", "fragment": "задаёт уровень ключевой ставки восемь раз в год"}]], "base_id": "q29"}
{"id": "q30p", "type": "plain", "question": "Через какое время после закрытия кредита запись о нём удаляется из БКИ?", "answer": "15 лет", "hops": [[{"doc": "doc08", "fragment": "Кредитные истории хранятся в бюро кредитных историй в течение 15 лет после погашения"}]], "base_id": "q30"}
{"id": "q31p", "type": "plain", "question": "Какой потолок суммы одного перевода через Систему быстрых платежей?", "answer": "1 млн рублей", "hops": [[{"doc": "doc02", "fragment": "Максимальный размер одной операции в СБП — 1 млн рублей"}]], "base_id": "q31"}
{"id": "q32p", "type": "plain", "question": "На какую максимальную отсрочку платежа рассчитан факторинг?", "answer": "Краткосрочную, как правило не более 180 дней", "hops": [[{"doc": "doc20", "fragment": "как правило, не превышающей 180 дней"}]], "base_id": "q32"}
{"id": "q33p", "type": "plain", "question": "Можно ли ООО заплатить другому ООО наличными 150 тысяч рублей по одному договору?", "answer": "100 000 рублей", "hops": [[{"doc": "doc14", "fragment": "наличными средствами более чем на 100 000 рублей"}]], "base_id": "q33"}
{"id": "q34p", "type": "plain", "question": "Что такое BIN карты и где он находится в номере?", "answer": "Идентификационный номер банка (BIN)", "hops": [[{"doc": "doc04", "fragment": "первые шесть цифр — идентификационный номер банка (BIN)"}]], "base_id": "q34"}
{"id": "q35p", "type": "multihop", "question": "Какая организация обрабатывает операции СБП и кто её владелец?", "answer": "НСПК; на 100 % принадлежит Центральному банку РФ", "hops": [[{"doc": "doc02", "fragment": "операционным и платёжным клиринговым центром является Национальная система платёжных карт"}, {"doc": "doc03", "fragment": "НСПК является операционным и платёжным клиринговым центром Системы быстрых платежей (СБП)"}, {"doc": "doc03", "fragment": "операционный и платёжный клиринговый центр Системы быстрых платежей (СБП)"}], [{"doc": "doc03", "fragment": "АО НСПК на 100 % принадлежит Центральному банку Российской Федерации"}]], "base_id": "q35"}
{"id": "q36p", "type": "multihop", "question": "Какой была ставка ЦБ, когда заработала СБП?", "answer": "СБП запущена 28 января 2019 года; ставка в этот период — 7,75 %", "hops": [[{"doc": "doc02", "fragment": "28 января 2019 года Система быстрых платежей (СБП) запущена в России"}, {"doc": "doc03", "fragment": "Сама система была запущена в России 28 января 2019 года"}], [{"doc": "doc13", "fragment": "17.12.2018 — 16.06.2019 7,75 ↗ 0,25"}]], "base_id": "q36"}
{"id": "q37p", "type": "multihop", "question": "Покрывает ли страховка АСВ деньги на кредитке и металлический счёт?", "answer": "Нет в обоих случаях: кредитные карты исключены из страхования средств на картах, обезличенные металлические счета не подлежат страхованию", "hops": [[{"doc": "doc12", "fragment": "Подлежат страхованию также денежные средства на банковских картах (кроме кредитных карт)"}], [{"doc": "doc12", "fragment": "Средства на обезличенных металлических счетах"}]], "base_id": "q37"}
{"id": "q38p", "type": "multihop", "question": "Банк — первый эмитент кобейджинговых карт «Мир»-Maestro: в каких странах он поддерживает QR-оплату?", "answer": "Газпромбанк; 4 страны (Турция, Китай, Казахстан, Узбекистан)", "hops": [[{"doc": "doc03", "fragment": "карты «Мир»-Maestro выпустил Газпромбанк"}], [{"doc": "doc02", "fragment": "Газпромбанк Турция, Китай, Казахстан, Узбекистан (4 страны)"}]], "base_id": "q38"}
{"id": "q39p", "type": "multihop", "question": "Как связаны БИК и номер корсчёта и что показывает первая цифра БИК?", "answer": "7-му, 8-му и 9-му разрядам БИК; первый разряд — участие и вид участия в платёжной системе", "hops": [[{"doc": "doc15", "fragment": "соответствующий 7-му, 8-му, 9-му разрядам БИК"}], [{"doc": "doc16", "fragment": "первый разряд слева отражает информацию об участии и виде участия в платежной системе"}]], "base_id": "q39"}
{"id": "q40p", "type": "multihop", "question": "Насколько приём карт на сайте дороже, чем через терминал в магазине?", "answer": "Торговый — 1,5—2,5 %, интернет-эквайринг — 3—6 % от суммы транзакции", "hops": [[{"doc": "doc01", "fragment": "взимается комиссия в размере 1,5—2,5 % от суммы транзакции"}], [{"doc": "doc01", "fragment": "обходится магазинам в 3—6 % от суммы транзакции"}]], "base_id": "q40"}
{"id": "q41p", "type": "multihop", "question": "Разница между ключевой ставкой и ставкой рефинансирования ЦБ", "answer": "Ставка рефинансирования — информационная (референсная) ставка; ключевая — основной инструмент денежно-кредитной политики", "hops": [[{"doc": "doc27", "fragment": "Процентная ставка рефинансирования представляет собой информационную (референсную) процентную ставку Банка России"}], [{"doc": "doc13", "fragment": "Ключевая ставка Банка России — основной инструмент денежно-кредитной политики Банка России"}]], "base_id": "q41"}
{"id": "q42p", "type": "multihop", "question": "На кого ложится ответственность за мошенничество при оплате с кодом из SMS и без него?", "answer": "Без 3-D Secure отвечает продавец; с 3-D Secure ответственность переносится на банк-эмитент либо держателя карты", "hops": [[{"doc": "doc24", "fragment": "финансовую ответственность за операции по украденным картам несёт продавец"}], [{"doc": "doc24", "fragment": "ответственность за возмещение ущерба переносится на банк-эмитент"}]], "base_id": "q42"}
'''.strip().splitlines()]

# набор C (отложенный, написан после фиксации правил)
QUESTIONS['questions_holdout.jsonl'] = [json.loads(line) for line in r'''
{"id": "c01", "type": "table", "question": "Сколько символов в IBAN Казахстана?", "answer": "20", "hops": [[{"doc": "doc17", "fragment": "Казахстан 20 3n,13c KZkk bbbc cccc cccc cccc"}]]}
{"id": "c02", "type": "table", "question": "Выручка НСПК в 2022 году", "answer": "50,3 млрд руб.", "hops": [[{"doc": "doc03", "fragment": "2022 50,3 25,3"}]]}
{"id": "c03", "type": "table", "question": "Сколько торговых точек принимают оплату по QR-коду в Таиланде?", "answer": "Более 6 млн", "hops": [[{"doc": "doc02", "fragment": "Таиланд Thai QR Более 6 млн торговых точек"}]]}
{"id": "c04", "type": "table", "question": "Какой стала ключевая ставка после снижения в июне 2020 года?", "answer": "4,5 % (22.06.2020 — 26.07.2020)", "hops": [[{"doc": "doc13", "fragment": "22.06.2020 — 26.07.2020 4,5 ↘ 1,0"}]]}
{"id": "c05", "type": "table", "question": "Дисконтированная цена покупки имущества в лизинг в примере расчёта", "answer": "770 372,81 руб.", "hops": [[{"doc": "doc21", "fragment": "Дисконтированная цена покупки 770 372,81 812 169,48 866 147,90"}]]}
{"id": "c06", "type": "table", "question": "Когда в Гонконге запустили систему быстрых платежей?", "answer": "30 сентября 2018 г.", "hops": [[{"doc": "doc02", "fragment": "Гонконг FPS 30 сентября 2018 г."}]]}
{"id": "c07", "type": "context", "question": "Существует ли банковская гарантия на возврат аванса?", "answer": "Да, гарантия возврата авансового платежа — один из основных видов", "hops": [[{"doc": "doc19", "fragment": "гарантия возврата авансового платежа;"}]]}
{"id": "c08", "type": "context", "question": "Кто из участников эквайринга отвечает за правильность расчётов с покупателем?", "answer": "Банк-эмитент", "hops": [[{"doc": "doc01", "fragment": "Банк-эмитент — кредитная организация, выпускающая банковские карты, платежи с которых принимаются терминалами. Несёт полную ответственность за правильность расчётов с клиентом"}]]}
{"id": "c09", "type": "context", "question": "Кому передаётся титульная часть кредитного отчёта?", "answer": "В Центральный каталог кредитных историй", "hops": [[{"doc": "doc08", "fragment": "в Центральный каталог кредитных историй — титульную часть кредитного отчёта;"}]]}
{"id": "c10", "type": "context", "question": "Застрахованы ли электронные кошельки без банковского счёта?", "answer": "Нет, электронные денежные средства не подлежат страхованию", "hops": [[{"doc": "doc12", "fragment": "Электронные денежные средства (предназначенные для расчетов исключительно с использованием электронных средств платежа без открытия банковского счета)"}]]}
{"id": "c11", "type": "abbr", "question": "Как расшифровывается ТСП в эквайринге?", "answer": "Торговое или сервисное предприятие", "hops": [[{"doc": "doc01", "fragment": "на торговых или сервисных предприятиях (ТСП)"}]]}
{"id": "c12", "type": "abbr", "question": "Сколько вкладчиков получили возмещение от Агентства по страхованию вкладов за всё время?", "answer": "3,88 млн вкладчиков", "hops": [[{"doc": "doc12", "fragment": "С момента создания АСВ 3,88 млн вкладчиков получили страховое возмещение"}]]}
{"id": "c13", "type": "abbr", "question": "Формула полной стоимости кредита по закону о потребительском кредите", "answer": "ПСК = i × ЧБП × 100", "hops": [[{"doc": "doc10", "fragment": "ПСК = i x ЧБП x 100"}]]}
{"id": "c14", "type": "plain", "question": "Какие компании — крупнейшие производители платёжных терминалов?", "answer": "Ingenico, PAX Technology, VeriFone", "hops": [[{"doc": "doc25", "fragment": "Ingenico (Франция)\nPAX Technology (Китай)\nVeriFone (США)"}]]}
{"id": "c15", "type": "plain", "question": "Сколько раз в год можно бесплатно проверить свою кредитную историю?", "answer": "2 раза в год", "hops": [[{"doc": "doc08", "fragment": "Проверить кредитную историю бесплатно можно только лишь 2 раз в год"}]]}
{"id": "c16", "type": "plain", "question": "Что такое аккредитив с красной оговоркой?", "answer": "Аккредитив, по которому исполняющий банк вправе произвести авансовый платёж до представления торговых документов", "hops": [[{"doc": "doc18", "fragment": "Аккредитив с красной оговоркой — аккредитив, согласно которому банк-эмитент уполномочивает исполняющий банк произвести авансовый платёж"}]]}
{"id": "c17", "type": "plain", "question": "В каком году написание «кешбэк» закрепили в орфографическом словаре?", "answer": "В 2020 году", "hops": [[{"doc": "doc22", "fragment": "В 2020 году в орфографическом словаре закреплена форма кешбэк"}]]}
{"id": "c18", "type": "multihop", "question": "Сколько банков подключено к СБП и какой минимальный суточный лимит переводов может установить банк?", "answer": "225 банков (май 2025); 150 тысяч рублей", "hops": [[{"doc": "doc02", "fragment": "к СБП были подключены 225 банков-участников"}], [{"doc": "doc02", "fragment": "Минимальный суточный лимит переводов в СБП, который может установить банк для своего клиента, составляет 150 тысяч рублей"}]]}
{"id": "c19", "type": "multihop", "question": "Что такое открытый факторинг и чем прямой факторинг отличается от взаимного?", "answer": "Открытый — с уведомлением дебитора; прямой — один фактор, взаимный — два", "hops": [[{"doc": "doc20", "fragment": "Факторинг бывает открытым (с уведомлением дебитора об уступке) и закрытым"}], [{"doc": "doc20", "fragment": "При участии одного фактора в сделке факторинг называется прямым, при наличии двух факторов — взаимным"}]]}
{"id": "c20", "type": "multihop", "question": "Какую комиссию берёт банк при торговом эквайринге и кто её платит?", "answer": "1,5—2,5 % от суммы транзакции; платит торговая точка", "hops": [[{"doc": "doc01", "fragment": "взимается комиссия в размере 1,5—2,5 % от суммы транзакции"}], [{"doc": "doc01", "fragment": "Уплачивает комиссию банку-эквайеру за пользование эквайрингом"}]]}
'''.strip().splitlines()]

# набор D (свежий, написан после выбора моделей)
QUESTIONS['questions_fresh.jsonl'] = [json.loads(line) for line in r'''
{"id": "d01", "type": "table", "question": "Как выглядит образец IBAN для Нидерландов?", "answer": "NL91 ABNA 0417 1643 00", "hops": [[{"doc": "doc17", "fragment": "Нидерланды NL91 ABNA 0417 1643 00"}]]}
{"id": "d02", "type": "table", "question": "До какого уровня ЦБ поднял ключевую ставку в конце февраля 2022 года?", "answer": "20,0 % годовых (повышение на 10,5 п. п., действовала 28.02.2022 — 10.04.2022)", "hops": [[{"doc": "doc13", "fragment": "28.02.2022 — 10.04.2022 20,0 ↗ 10,5"}]]}
{"id": "d03", "type": "table", "question": "На сколько процентов Тойота банк нарастил выдачу автокредитов в 2010 году к 2009-му?", "answer": "На 214,76 %", "hops": [[{"doc": "doc26", "fragment": "8 Тойота банк 8 338 370.98 2 649 114.21 214.76"}]]}
{"id": "d04", "type": "table", "question": "Какой доле средних предприятий нужно рефинансирование из-за того, что банк ухудшил условия (опрос НАФИ)?", "answer": "8 %", "hops": [[{"doc": "doc27", "fragment": "Кредиты есть и требуется их рефинансирование в связи с ухудшением банком условий 4 1 4 8"}]]}
{"id": "d05", "type": "table", "question": "Депозиты населения в российских банках на 2018 год, млрд руб.", "answer": "27 156,1 млрд руб.", "hops": [[{"doc": "doc11", "fragment": "24 997 27 156,1"}]]}
{"id": "d06", "type": "table", "question": "Мексиканская система мгновенных платежей: название и год запуска", "answer": "SPEI, 2004 г.", "hops": [[{"doc": "doc02", "fragment": "Мексика SPEI 2004 г."}]]}
{"id": "d07", "type": "abbr", "question": "Какие данные о заёмщике можно получить в квалифицированном бюро кредитных историй?", "answer": "Величину среднемесячного платежа заёмщика (нужна для расчёта долговой нагрузки)", "hops": [[{"doc": "doc09", "fragment": "В квалифицированном БКИ доступна информация о величине среднемесячного платежа заемщика"}]]}
{"id": "d08", "type": "abbr", "question": "Даёт ли 3-D Secure полную защиту при операциях без присутствия карты?", "answer": "Нет, 3-D Secure не является абсолютной защитой при CNP-операциях (card not present)", "hops": [[{"doc": "doc24", "fragment": "3-D Secure не является абсолютной защитой денежных средств при CNP-операциях (card not present)"}]]}
{"id": "d09", "type": "abbr", "question": "В договоре названы две страховые на выбор — по чьим тарифам считать полную стоимость кредита?", "answer": "По тарифам любого из указанных третьих лиц (с указанием, чьи тарифы использованы)", "hops": [[{"doc": "doc10", "fragment": "В случае, если кредитным договором определены два третьих лица или более, расчёт ПСК может осуществляться с использованием тарифов любого из них"}]]}
{"id": "d10", "type": "abbr", "question": "Доля МСБ в клиентской базе российских факторинговых компаний в первом полугодии 2022 года", "answer": "57 %", "hops": [[{"doc": "doc20", "fragment": "Представители малого и среднего бизнеса (МСБ) составили 57% от всей базы"}]]}
{"id": "d11", "type": "context", "question": "Что будет, если в договоре лизинга не указаны существенные условия?", "answer": "Договор будет считаться незаключённым", "hops": [[{"doc": "doc21", "fragment": "В случае отсутствия данных условий в тексте договора он будет считаться незаключённым."}]]}
{"id": "d12", "type": "context", "question": "На какой срок обычно заключается соглашение об овердрафте с физическим лицом?", "answer": "Обычно не более 6 месяцев", "hops": [[{"doc": "doc06", "fragment": "Общий срок овердрафтного соглашения обычно не превышает 6 месяцев."}]]}
{"id": "d13", "type": "context", "question": "Потолок цены машины по госпрограмме льготного автокредитования 2009 года", "answer": "1,15 млн рублей", "hops": [[{"doc": "doc26", "fragment": "стоимость машины не превышает 1,15 млн. рублей"}]]}
{"id": "d14", "type": "context", "question": "Кому особенно выгоден кешбэк в гостиницах?", "answer": "Командированным: за проживание платит работодатель, а деньги возвращаются на личный счёт гостя", "hops": [[{"doc": "doc22", "fragment": "Наиболее популярным этот вид программы лояльности является для командированных, за чьё проживание платит работодатель"}]]}
{"id": "d15", "type": "context", "question": "Какая по счёту цифра в номере расчётного счёта является контрольной?", "answer": "9-я цифра", "hops": [[{"doc": "doc14", "fragment": "Г (9-я цифра) — контрольная цифра для выявления случайной ошибки в наборе номера счёта"}]]}
{"id": "d16", "type": "plain", "question": "В какой стране Западной Европы больше всего дебетовых карт на тысячу жителей?", "answer": "В Португалии — 1407 карт на 1000 граждан", "hops": [[{"doc": "doc05", "fragment": "По количеству выпущенных дебетовых карт лидирует Португалия с показателем 1407 карт на 1000 граждан"}]]}
{"id": "d17", "type": "plain", "question": "С какой даты действует текущая редакция Унифицированных правил для документарных аккредитивов?", "answer": "С 1 июля 2007 г. (публикация МТП № 600, редакция 2007 г.)", "hops": [[{"doc": "doc18", "fragment": "редакция 2007 г. (действует с 1 июля 2007 г.)"}]]}
{"id": "d18", "type": "plain", "question": "Где и когда впервые появилось слово «ипотека»?", "answer": "В Древней Греции в начале VI в. до н. э.", "hops": [[{"doc": "doc07", "fragment": "термин «ипотека» впервые появился в Древней Греции в начале VI в. до н. э."}]]}
{"id": "d19", "type": "plain", "question": "Сколько карточных операций и на какую сумму прошло в России за 2020 год по данным ЦБ?", "answer": "50,2 млрд операций на 102,8 трлн рублей", "hops": [[{"doc": "doc25", "fragment": "было совершено 50,2 млрд операций по банковским картам на сумму 102,8 трлн рублей"}]]}
{"id": "d20", "type": "multihop", "question": "Какой код банка входит в российский IBAN и кто этот код присваивает?", "answer": "БИК (9 цифр); присваивается Банком России", "hops": [[{"doc": "doc17", "fragment": "b = БИК Код банка (9 цифр)"}], [{"doc": "doc16", "fragment": "БИК присваивается Банком России"}]]}
{"id": "d21", "type": "multihop", "question": "По какому закону работают бюро кредитных историй и сколько их сейчас в реестре Банка России?", "answer": "Федеральный закон № 218-ФЗ «О кредитных историях» от 30.12.2004; 6 бюро (на 28 ноября 2025 года)", "hops": [[{"doc": "doc09", "fragment": "Федеральным законом от 30.12.2004 № 218-ФЗ «О кредитных историях»"}, {"doc": "doc08", "fragment": "Федеральным законом «О кредитных историях» № 218-ФЗ от 30 декабря 2004 года"}], [{"doc": "doc09", "fragment": "зарегистрировано 6 бюро кредитных историй"}]]}
{"id": "d22", "type": "multihop", "question": "Что закон 229-ФЗ потребовал от банков по потребкредитам и с какой даты из-за него поменялась формула ПСК?", "answer": "Раскрывать эффективные ставки (полную стоимость кредита со всеми платежами и комиссиями); формула ПСК изменилась с 1 сентября 2014 года", "hops": [[{"doc": "doc28", "fragment": "все банки в РФ должны раскрывать эффективные ставки по кредитам"}], [{"doc": "doc10", "fragment": "С 1 сентября 2014 года изменилась формула расчёта ПСК"}]]}
{"id": "d23", "type": "multihop", "question": "Сколько цифр в номере расчётного счёта и с каких трёх цифр начинается номер корсчёта?", "answer": "20 цифр; корреспондентский счёт начинается с 301", "hops": [[{"doc": "doc14", "fragment": "номер банковского расчётного счёта представляет собой двадцатизначное число"}], [{"doc": "doc15", "fragment": "первые три разряда (так называемый счёт первого порядка) — 301"}]]}
{"id": "d24", "type": "multihop", "question": "Может ли по обычной дебетовой карте возникнуть технический овердрафт и берут ли за него проценты?", "answer": "Да, в ряде случаев возможен несанкционированный (технический) овердрафт; за него могут начисляться проценты по кредиту", "hops": [[{"doc": "doc05", "fragment": "в ряде случаев возможен несанкционированный (технический) овердрафт"}], [{"doc": "doc06", "fragment": "За технический овердрафт могут начисляться проценты по кредиту."}]]}
'''.strip().splitlines()]


# ============================================================================
# Запуск
# ============================================================================

SETS = {"A (исходные формулировки)": "questions.jsonl",
        "B (перефразированные)": "questions_paraphrased.jsonl",
        "C (отложенный, написан после фиксации правил)": "questions_holdout.jsonl",
        "D (свежий, написан после выбора моделей)": "questions_fresh.jsonl"}
RERANK_DEPTH = 20        # сколько первых результатов пересортировывает реранкер
DEPTHS = (5, 10, 20)     # глубины, для которых сравнивается качество

VARIANTS = [  # (название, опции) — правила добавляются по одному
    ("1. только структура", Options(header=False, lead_in=False, table_kv=False, glossary=False)),
    ("2. + паспорт чанка", Options(header=True, lead_in=False, table_kv=False, glossary=False)),
    ("3. + вводная фраза списка", Options(header=True, lead_in=True, table_kv=False, glossary=False)),
    ("4. + таблицы «ключ: значение»", Options(header=True, lead_in=True, table_kv=True, glossary=False)),
    ("5. + глоссарий (полный пайплайн)", Options()),
]
# Проверяется отдельно и в итоговую систему не входит: вопросы к чанку пишет модель (doc2query)
DOC2QUERY = "6. + вопросы к чанку (doc2query)"
DEMO_QUERIES = [
    "Сколько заработал оператор карт «Мир» чистыми в 2020 году?",
    "Застрахованы ли вклады на предъявителя?",
    "Какой процент от вкладов банки отчисляют в АСВ каждый квартал?",
    "Какой стала ключевая ставка после снижения в июне 2020 года?",
    "Сколько символов в IBAN Казахстана?",
    "Покрывает ли страховка АСВ деньги на кредитке и металлический счёт?",
    "Какой была ставка ЦБ, когда заработала СБП?",
    "Сколько символов в номере IBAN для Германии?",
    "Разница между ключевой ставкой и ставкой рефинансирования ЦБ",
    "Кому передаётся титульная часть кредитного отчёта?",
]
TYPES = [("all", "все"), ("table", "таблицы"), ("abbr", "сокращения"), ("context", "контекст"),
         ("plain", "простые"), ("multihop", "два места")]


def pooled(rows_by, iname, how):
    return summarize([r for s in SETS for r in rows_by[(s, iname, how)]])


def sign_test(xs, ys):
    """Парное сравнение по вопросам: у скольких обратный ранг вырос, упал, не изменился; критерий знаков."""
    up = sum(y["rr"] > x["rr"] for x, y in zip(xs, ys)); down = sum(y["rr"] < x["rr"] for x, y in zip(xs, ys))
    n = up + down
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(max(up, down), n + 1)) / 2 ** n) if n else 1.0
    return {"improved": up, "worsened": down, "same": len(xs) - n, "sign_test_p": p}


def stats(chunks):
    lens = [len(c.text) for c in chunks]
    return {"n": len(chunks), "avg_len": round(statistics.mean(lens)), "max_len": max(lens)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-eval", action="store_true", help="только преобразовать базу")
    ap.add_argument("--model", default=None, help="эмбеддер с Hugging Face")
    ap.add_argument("--reranker", default=None, help="реранкер с Hugging Face или none")
    ap.add_argument("--no-doc2query", action="store_true", help="не проверять вопросы к чанку (doc2query)")
    args = ap.parse_args()

    docs = load_corpus()
    glossary = mine_glossary(docs)

    # --- шаг 3: преобразование базы ---
    units = transform(docs, Options(), glossary)
    tdir = ROOT / "data" / "transformed"; tdir.mkdir(parents=True, exist_ok=True)
    for d in docs:
        (tdir / f"{d.doc_id}.md").write_text(to_markdown(d, units), encoding="utf-8")
    with (tdir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for u in units:
            f.write(json.dumps({"doc_id": u.doc_id, "kind": u.kind, "path": list(u.path),
                                "text": u.text, "source_spans": u.spans}, ensure_ascii=False) + "\n")
    g, loc = glossary
    (tdir / "glossary.json").write_text(json.dumps(
        {"abbreviations": g, "local_aliases": {k: [{"alias": a, "full": fl} for a, fl, _ in v] for k, v in loc.items()}},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print("форматы корпуса:", dict(Counter(d.fmt for d in docs)))
    print(f"преобразовано документов: {len(docs)}, фрагментов: {len(units)}, "
          f"сокращений в глоссарии: {len(g)}, локальных псевдонимов: {sum(len(v) for v in loc.values())}")
    if args.no_eval:
        return

    # --- шаги 2 и 4: baseline и оценка эффекта ---

    emb = Embedder(args.model or DEFAULT_MODEL)
    rr_name = args.reranker or DEFAULT_RERANKER
    reranker = None if rr_name.lower() == "none" else Reranker(rr_name)
    indexes = [("0. baseline (окна 800 симв.)", baseline_chunks(docs))]
    indexes += [(name, to_chunks(transform(docs, opt, glossary))) for name, opt in VARIANTS]
    first, last = indexes[0][0], indexes[-1][0]      # простой поиск и итоговая база (правила 1–5)
    qgen = None if args.no_doc2query else QuestionGenerator()
    if qgen:
        units_q = add_questions(transform(docs, Options(), glossary), qgen)
        indexes.append((DOC2QUERY, to_chunks(units_q)))
    searchers = {n: Searcher(ch, emb, reranker=reranker, rerank_depth=RERANK_DEPTH) for n, ch in indexes}
    questions = {s: bind_questions(docs, QUESTIONS[fn]) for s, fn in SETS.items()}

    # Каждый вариант базы оценивается дважды: векторным поиском и векторным поиском с реранкером.
    HOW = [("dense", "векторный поиск")] + ([("rerank", "векторный поиск + реранкер")] if reranker else [])
    rows_by = {}
    for sname, qs in questions.items():
        for iname, _ in indexes:
            rows_by[(sname, iname, "dense")] = evaluate(searchers[iname], qs, rerank=False)
            if iname in (first, last):      # для сравнения: векторный поиск вместе с поиском по словам (BM25)
                rows_by[(sname, iname, "hybrid")] = evaluate(searchers[iname], qs, mode="hybrid", rerank=False)
            if reranker:
                rows_by[(sname, iname, "rerank")] = evaluate(searchers[iname], qs, rerank=True)
    best = HOW[-1][0]

    metrics = {"model": emb.name, "reranker": reranker.name if reranker else None, "rerank_depth": RERANK_DEPTH,
               "formats": dict(Counter(d.fmt for d in docs)), "indexes": {n: stats(c) for n, c in indexes},
               "questions": {s: len(q) for s, q in questions.items()},
               "glossary": {"abbreviations": len(g), "local_aliases": sum(len(v) for v in loc.values())},
               "sets": {}, "pooled": {}, "paired": {}}
    for how, _ in HOW:
        names = [n for n, _ in indexes if (next(iter(SETS)), n, how) in rows_by]
        metrics["sets"][how] = {s: {n: summarize(rows_by[(s, n, how)]) for n in names} for s in SETS}
        metrics["pooled"][how] = {n: pooled(rows_by, n, how) for n in names}
        metrics["paired"][how] = sign_test([r for s in SETS for r in rows_by[(s, first, how)]],
                                           [r for s in SETS for r in rows_by[(s, last, how)]])
    metrics["pooled"]["hybrid"] = {n: pooled(rows_by, n, "hybrid") for n in (first, last)}
    # насколько глубоко в списке векторного поиска лежат ответы: доля мест ответа в первых N результатах
    metrics["candidates"] = {n: {str(N): sum(1 for s in SETS for r in rows_by[(s, n, "dense")] for x in r["hop_ranks"] if x and x <= N)
                                 / sum(len(r["hop_ranks"]) for s in SETS for r in rows_by[(s, n, "dense")]) for N in DEPTHS}
                             for n in (first, last)}
    if reranker:   # то же качество при меньшей глубине пересортировки = меньше работы реранкера на каждый запрос
        metrics["depth"] = {}
        for depth in DEPTHS:
            for n in (first, last):
                searchers[n].rerank_depth = depth
                rows = [r for qs in questions.values() for r in evaluate(searchers[n], qs, rerank=True)]
                metrics["depth"].setdefault(str(depth), {})[n] = summarize(rows)["all"]
                searchers[n].rerank_depth = RERANK_DEPTH
    if qgen:       # вопросы к чанку: сравнение с итоговой базой и несколько примеров
        step = max(1, len(units_q) // 6)
        metrics["doc2query"] = {
            "model": qgen.name, "questions_per_chunk": qgen.n,
            "paired": {how: sign_test([r for s in SETS for r in rows_by[(s, last, how)]],
                                      [r for s in SETS for r in rows_by[(s, DOC2QUERY, how)]]) for how, _ in HOW},
            "examples": [{"doc_id": u.doc_id, "text": u.body[:300], "questions": u.questions} for u in units_q[::step][:6]]}
    if reranker:   # сколько даёт сам реранкер на каждой из двух баз
        for n in (first, last):
            metrics["paired"][f"реранкер на «{n}»"] = sign_test([r for s in SETS for r in rows_by[(s, n, "dense")]],
                                                               [r for s in SETS for r in rows_by[(s, n, "rerank")]])

    out = ROOT / "results"; out.mkdir(exist_ok=True)
    tag = "" if (emb.name, rr_name) == (DEFAULT_MODEL, DEFAULT_RERANKER) else \
        "_" + emb.name.split("/")[-1] + ("" if reranker else "_norerank")
    (out / f"metrics{tag}.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")

    row = lambda name, m: f"| {name} | {m['recall@1']:.3f} | {m['recall@3']:.3f} | {m['recall@5']:.3f} | {m['mrr']:.3f} |"
    HEAD = ["| вариант | Recall@1 | Recall@3 | Recall@5 | MRR |", "|---|---|---|---|---|"]
    md = ["# Сравнение baseline и преобразованной базы\n",
          f"Эмбеддер: `{emb.name}`. Реранкер: `{reranker.name if reranker else 'нет'}`"
          + (f" (пересортировывает первые {RERANK_DEPTH} результатов)." if reranker else "."),
          "Вопросов: " + ", ".join(f"{s.split()[0]} — {n}" for s, n in metrics["questions"].items()) + ".\n",
          "## Индексы\n", "| вариант | чанков | средняя длина, симв. | макс. длина |", "|---|---|---|---|"]
    md += [f"| {n} | {s['n']} | {s['avg_len']} | {s['max_len']} |" for n, s in metrics["indexes"].items()]
    md += [f"\n## Все вопросы вместе ({sum(metrics['questions'].values())})\n"] + HEAD
    for how, label in HOW:
        for n in (first, last):
            md.append(row(f"{n}, {label}", metrics["pooled"][how][n]["all"]))
    for n in (first, last):
        md.append(row(f"{n}, векторный поиск + BM25 (для сравнения)", metrics["pooled"]["hybrid"][n]["all"]))
    md += ["\nПо типам вопросов (baseline → полный пайплайн):\n"]
    for how, label in HOW:
        md += [f"\n{label}:\n", "| тип | n | Recall@3 | Recall@5 | MRR |", "|---|---|---|---|---|"]
        for t, tl in TYPES:
            a, b = metrics["pooled"][how][first][t], metrics["pooled"][how][last][t]
            md.append(f"| {tl} | {a['n']} | {a['recall@3']:.2f} → {b['recall@3']:.2f} | "
                      f"{a['recall@5']:.2f} → {b['recall@5']:.2f} | {a['mrr']:.2f} → {b['mrr']:.2f} |")
    md += ["\nПарное сравнение по вопросам (обратный ранг):\n", "| сравнение | лучше | хуже | так же | p (критерий знаков) |", "|---|---|---|---|---|"]
    for name, p in metrics["paired"].items():
        label = dict(HOW).get(name, name)
        label = f"baseline → пайплайн, {label}" if name in dict(HOW) else label
        md.append(f"| {label} | {p['improved']} | {p['worsened']} | {p['same']} | {p['sign_test_p']:.4f} |")
    md += ["\n## Где лежат ответы в списке векторного поиска\n", "Доля мест ответа, попавших в первые N результатов.\n",
           "| вариант | " + " | ".join(f"первые {N}" for N in DEPTHS) + " |", "|---|" + "---|" * len(DEPTHS)]
    md += [f"| {n} | " + " | ".join(f"{metrics['candidates'][n][str(N)]:.3f}" for N in DEPTHS) + " |" for n in (first, last)]
    if reranker:
        md += ["\n## Сколько результатов отдавать реранкеру\n"] + HEAD
        md += [row(f"{n}, реранкер по первым {d}", metrics["depth"][str(d)][n]) for d in DEPTHS for n in (first, last)]
    for sname in SETS:
        md += [f"\n## Набор {sname}\n"] + HEAD
        for iname, _ in indexes:
            md.append(row(f"{iname}, векторный поиск", metrics["sets"]["dense"][sname][iname]["all"]))
        if reranker:
            for n, _ in indexes:
                md.append(row(f"{n}, + реранкер", metrics["sets"]["rerank"][sname][n]["all"]))
    md += ["\n## Вклад правил (все вопросы, векторный поиск)\n"] + HEAD
    md += [row(n, metrics["pooled"]["dense"][n]["all"]) for n, _ in indexes]
    if reranker:
        md += ["\n## Вклад правил (все вопросы, векторный поиск + реранкер)\n"] + HEAD
        md += [row(n, metrics["pooled"]["rerank"][n]["all"]) for n, _ in indexes]
    if qgen:
        md += [f"\n## Вопросы к чанку (doc2query, `{qgen.name}`, по {qgen.n} на чанк)\n",
               "Сравнение с итоговой базой (правила 1–5). В итоговую систему вопросы не входят.\n"] + HEAD
        for how, label in HOW:
            for n in (last, DOC2QUERY):
                md.append(row(f"{n}, {label}", metrics["pooled"][how][n]["all"]))
        md += ["\n| сравнение | лучше | хуже | так же | p (критерий знаков) |", "|---|---|---|---|---|"]
        for how, label in HOW:
            p = metrics["doc2query"]["paired"][how]
            md.append(f"| правила 1–5 → с вопросами, {label} | {p['improved']} | {p['worsened']} | {p['same']} | {p['sign_test_p']:.4f} |")
        md += ["\nПримеры:\n"] + [f"- {e['text'][:120]}… → {e['questions']}" for e in metrics["doc2query"]["examples"]]
    (out / f"comparison{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    fmt = lambda r: ", ".join(str(x) if x else "—" for x in r["hop_ranks"])
    cols = [(first, h) for h, _ in HOW] + [(last, h) for h, _ in HOW]
    pq = ["# Места эталонных фрагментов в выдаче по каждому вопросу\n",
          "Число — место первого чанка, покрывающего эталонный фрагмент; «—» — нет в первых 50. "
          "Столбцы: " + "; ".join(f"{n} / {dict(HOW)[h]}" for n, h in cols) + ".\n"]
    for sname in SETS:
        pq += [f"\n## Набор {sname}\n", "| id | тип | вопрос | " + " | ".join(
            ("baseline" if n == first else "пайплайн") + (" + реранкер" if h == "rerank" else "") for n, h in cols) + " |",
               "|---|---|---|" + "---|" * len(cols)]
        for i, a in enumerate(rows_by[(sname, first, "dense")]):
            pq.append(f"| {a['id']} | {a['type']} | {a['question']} | "
                      + " | ".join(fmt(rows_by[(sname, n, h)][i]) for n, h in cols) + " |")
    (out / f"per_question{tag}.md").write_text("\n".join(pq) + "\n", encoding="utf-8")
    (out / f"rows{tag}.json").write_text(json.dumps(
        {f"{s} | {i} | {h}": r for (s, i, h), r in rows_by.items() if i in (first, last, DOC2QUERY) and h != "hybrid"}, ensure_ascii=False, indent=1),
        encoding="utf-8")

    # примеры выдачи «до и после» для отчёта и ноутбука: простой RAG и итоговая система
    by_q = {q["question"]: q for qs in questions.values() for q in qs}
    title = {d.doc_id: d.title for d in docs}
    demo = []
    for query in DEMO_QUERIES:
        entry = {"query": query, "answer": by_q[query]["answer"] if query in by_q else None, "results": {}}
        for iname, rerank in ((first, False), (last, bool(reranker))):
            entry["results"][iname] = [
                {"rank": r, "doc": title[c.doc_id], "text": c.text,
                 "relevant": bool(query in by_q and any(_covers(c, alt["span"])
                                                         for hop in by_q[query]["hops"] for alt in hop))}
                for r, c in searchers[iname].search(query, k=3, rerank=rerank)]
        demo.append(entry)
    (out / f"demo{tag}.json").write_text(json.dumps(demo, ensure_ascii=False, indent=1), encoding="utf-8")
    print((out / f"comparison{tag}.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
