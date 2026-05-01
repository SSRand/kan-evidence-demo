from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
SOURCE_TAR = WORKSPACE / "arXiv-2404.19756v5.tar.gz"
SOURCE_DIR = ROOT / "content" / "source"
PAPER_DIR = ROOT / "content" / "paper"
ARTICLE_JS = ROOT / "content" / "article.js"
RENDERED_FIG_DIR = PAPER_DIR / "rendered"


def extract_braced(text: str, command: str) -> str:
    marker = f"\\{command}"
    start = text.find(marker)
    if start < 0:
        return ""
    brace = text.find("{", start)
    if brace < 0:
        return ""
    depth = 0
    for index in range(brace, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[brace + 1 : index].strip()
    return ""


def strip_comments(text: str) -> str:
    text = re.sub(r"\\begin\{comment\}.*?\\end\{comment\}", "", text, flags=re.S)
    lines = []
    for line in text.splitlines():
        cut = None
        for index, char in enumerate(line):
            if char == "%" and (index == 0 or line[index - 1] != "\\"):
                cut = index
                break
        lines.append(line if cut is None else line[:cut])
    return "\n".join(lines)


def normalize_latex(text: str) -> str:
    replacements = {
        "\\quad": " ",
        "\\qquad": " ",
        "\\AND": " ",
        "\\And": " ",
        "\\small": "",
        "\\centering": "",
        "\\noindent": "",
        "\\,": " ",
        "\\;": " ",
        "\\:": " ",
        "\\!": "",
        "``": '"',
        "''": '"',
        "---": "-",
        "--": "-",
        "~": " ",
        "\\'": "",
        "\\`": "",
        '\\"': "",
        "\\v ": "",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    text = re.sub(r"\\thanks\{[^{}]*\}", "", text)
    text = re.sub(r"\\label\{[^{}]*\}", "", text)
    text = re.sub(r"\\footnote\{([^{}]*)\}", r" (\1)", text)
    return text


def braced_command(text: str, command: str, tag: str) -> str:
    pattern = re.compile(rf"\\{command}\{{([^{{}}]*)\}}")
    while True:
        text, count = pattern.subn(rf"<{tag}>\1</{tag}>", text)
        if count == 0:
            return text


def inline_latex(text: str) -> str:
    text = normalize_latex(text.strip())
    tokens: dict[str, str] = {}

    def hold(markup: str) -> str:
        key = f"@@HTML{len(tokens)}@@"
        tokens[key] = markup
        return key

    text = re.sub(
        r"\\url\{([^{}]+)\}",
        lambda match: hold(f'<a href="{html.escape(match.group(1))}">{html.escape(match.group(1))}</a>'),
        text,
    )
    text = re.sub(
        r"\\href\{([^{}]+)\}\{([^{}]+)\}",
        lambda match: hold(f'<a href="{html.escape(match.group(1))}">{html.escape(match.group(2))}</a>'),
        text,
    )
    text = re.sub(
        r"\\cite[tp]?\{([^{}]+)\}",
        lambda match: hold(f'<span class="citation">[{html.escape(match.group(1))}]</span>'),
        text,
    )
    text = re.sub(
        r"\\(?:auto)?ref\{([^{}]+)\}",
        lambda match: hold(f'<span class="xref">{html.escape(match.group(1))}</span>'),
        text,
    )
    for command, tag in [("textit", "em"), ("emph", "em"), ("textbf", "strong"), ("texttt", "code")]:
        text = re.sub(
            rf"\\{command}\{{([^{{}}]*)\}}",
            lambda match, tag=tag: hold(f"<{tag}>{html.escape(match.group(1))}</{tag}>"),
            text,
        )
    parts = re.split(r"(\$[^$]+\$)", text)
    rendered = []
    for part in parts:
        if part.startswith("$") and part.endswith("$"):
            rendered.append(hold(f'<span class="math-inline">\\({html.escape(part[1:-1])}\\)</span>'))
            continue
        escaped = html.escape(part, quote=False)
        escaped = escaped.replace("\\\\", "<br>")
        escaped = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", "", escaped)
        escaped = escaped.replace("\\%", "%").replace("\\&", "&").replace("\\_", "_")
        escaped = re.sub(r"\s+", " ", escaped)
        rendered.append(escaped)
    final = "".join(rendered).strip()
    for key, markup in tokens.items():
        final = final.replace(key, markup)
    return final


def math_html(block: str, env: str) -> str:
    block = re.sub(r"\\label\{[^{}]+\}", "", block)
    block = re.sub(r"\\tag\{[^{}]+\}", "", block)
    block = re.sub(rf"\\begin\{{{re.escape(env)}\}}", "", block)
    block = re.sub(rf"\\end\{{{re.escape(env)}\}}", "", block).strip()
    if env.startswith("align"):
        tex = "\\[\\begin{aligned}\n" + block + "\n\\end{aligned}\\]"
    else:
        tex = "\\[\n" + block + "\n\\]"
    return f'<div class="math-block">{html.escape(tex)}</div>'


def rendered_pdf_path(clean_source: str) -> str | None:
    source = Path(clean_source)
    candidate = RENDERED_FIG_DIR / f"{source.name}.png"
    if candidate.exists():
        return f"content/paper/rendered/{candidate.name}"
    return None


def render_pdf_figures() -> None:
    RENDERED_FIG_DIR.mkdir(parents=True, exist_ok=True)
    qlmanage = shutil.which("qlmanage")
    if not qlmanage:
        return
    for pdf in sorted((PAPER_DIR / "figs").glob("*.pdf")):
        try:
            subprocess.run(
                [qlmanage, "-t", "-s", "1800", "-o", str(RENDERED_FIG_DIR), str(pdf)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except Exception:
            continue


def figure_html(block: str, number: int) -> str:
    sources = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^{}]+)\}", block)
    caption = extract_braced(block, "caption")
    label = extract_braced(block, "label")
    media = []
    for source in sources:
        clean = source.strip().replace("./", "")
        path = f"content/paper/{clean}"
        suffix = Path(clean).suffix.lower()
        if suffix == ".pdf":
            rendered = rendered_pdf_path(clean)
            if rendered:
                media.append(
                    f'<a class="figure-link" href="{html.escape(path)}">'
                    f'<img src="{html.escape(rendered)}" alt="{html.escape(caption or clean)}">'
                    f"</a>"
                )
            else:
                media.append(
                    f'<object class="paper-pdf" data="{html.escape(path)}" type="application/pdf">'
                    f'<a href="{html.escape(path)}">Open PDF figure</a></object>'
                )
        else:
            media.append(f'<img src="{html.escape(path)}" alt="{html.escape(caption or clean)}">')
    if not media:
        media.append(f"<pre>{html.escape(block.strip())}</pre>")
    caption_html = inline_latex(caption) if caption else "Figure from source"
    anchor = f' id="{html.escape(label)}"' if label else ""
    return (
        f'<figure class="paper-figure"{anchor}>'
        f'<div class="figure-media">{"".join(media)}</div>'
        f'<figcaption><span>Figure {number}</span>{caption_html}</figcaption>'
        f"</figure>"
    )


def split_table_cells(row: str) -> list[str]:
    cells = []
    current = []
    depth = 0
    for char in row:
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(0, depth - 1)
        if char == "&" and depth == 0:
            cells.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    cells.append("".join(current).strip())
    return cells


def split_table_rows(body: str) -> list[str]:
    rows = []
    current = []
    depth = 0
    index = 0
    while index < len(body):
        char = body[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(0, depth - 1)
        if char == "\\" and index + 1 < len(body) and body[index + 1] == "\\" and depth == 0:
            rows.append("".join(current).strip())
            current = []
            index += 2
            continue
        current.append(char)
        index += 1
    tail = "".join(current).strip()
    if tail:
        rows.append(tail)
    return rows


def table_cell_html(cell: str) -> str:
    cell = re.sub(r"\\makecell\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", r"\1", cell)
    cell = re.sub(r"\\multirow\{[^{}]*\}\{[^{}]*\}\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", r"\1", cell)
    cell = re.sub(r"\\cancel\{([^{}]*)\}", r"\1", cell)
    cell = re.sub(r"\\cellcolor\{[^{}]*\}", "", cell)
    return inline_latex(cell)


def table_html(block: str, number: int) -> str:
    caption = extract_braced(block, "caption")
    label = extract_braced(block, "label")
    match = re.search(r"\\begin\{tabular\}.*?\n(.*?)\\end\{tabular\}", block, flags=re.S)
    if not match:
        return f'<pre class="latex-block">{html.escape(block.strip())}</pre>'
    body = match.group(1)
    body = re.sub(r"\\(?:toprule|midrule|bottomrule|hline|cline\{[^{}]*\})", "", body)
    rows = []
    for raw in split_table_rows(body):
        raw = raw.strip()
        if not raw:
            continue
        cells = [table_cell_html(cell) for cell in split_table_cells(raw)]
        if any(cell for cell in cells):
            rows.append(cells)
    if not rows:
        return f'<pre class="latex-block">{html.escape(block.strip())}</pre>'
    max_cols = max(len(row) for row in rows)
    head = rows[0]
    html_rows = [
        "<thead><tr>" + "".join(f"<th>{cell}</th>" for cell in head) + "</tr></thead>",
        "<tbody>",
    ]
    for row in rows[1:]:
        padded = row + [""] * (max_cols - len(row))
        html_rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in padded) + "</tr>")
    html_rows.append("</tbody>")
    caption_html = inline_latex(caption) if caption else "Table from source"
    anchor = f' id="{html.escape(label)}"' if label else ""
    return (
        f'<figure class="paper-table"{anchor}>'
        f'<div class="table-scroll"><table>{"".join(html_rows)}</table></div>'
        f'<figcaption><span>Table {number}</span>{caption_html}</figcaption>'
        f"</figure>"
    )


def list_html(block: str) -> str:
    tag = "ol" if "\\begin{enumerate" in block else "ul"
    pieces = re.split(r"\\item(?:\s|\[[^\]]*\])", block)
    items = []
    for item in pieces[1:]:
        item = re.sub(r"\\end\{(?:enumerate|itemize)\}", "", item).strip()
        if item:
            items.append(f"<li>{inline_latex(item)}</li>")
    return f"<{tag}>{''.join(items)}</{tag}>"


def flush_paragraph(lines: list[str], out: list[str]) -> None:
    text = " ".join(line.strip() for line in lines if line.strip())
    lines.clear()
    if not text:
        return
    if text.startswith("\\"):
        text = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", "", text)
    rendered = inline_latex(text)
    if rendered:
        out.append(f"<p>{rendered}</p>")


def heading_html(line: str, level: int) -> str:
    command = "section" if level == 2 else "subsection" if level == 3 else "subsubsection"
    title = extract_braced(line, command)
    label = extract_braced(line, "label")
    title_html = inline_latex(title)
    anchor = html.escape(label or re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-"))
    return f'<h{level} id="{anchor}">{title_html}</h{level}>'


def convert_body(body: str) -> str:
    out: list[str] = []
    paragraph: list[str] = []
    lines = body.splitlines()
    index = 0
    figure_count = 0
    table_count = 0
    env_map = {
        "figure": "figure",
        "equation": "math",
        "align": "math",
        "align*": "math",
        "table": "table",
        "enumerate": "list",
        "itemize": "list",
    }
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            flush_paragraph(paragraph, out)
            index += 1
            continue
        section_match = re.match(r"\\(section|subsection|subsubsection)\*?", line)
        if section_match:
            flush_paragraph(paragraph, out)
            level = {"section": 2, "subsection": 3, "subsubsection": 4}[section_match.group(1)]
            out.append(heading_html(line, level))
            index += 1
            continue
        begin = re.match(r"\\begin\{([^{}]+)\}", line)
        if begin and begin.group(1) in env_map:
            flush_paragraph(paragraph, out)
            env = begin.group(1)
            block = [lines[index]]
            index += 1
            while index < len(lines):
                block.append(lines[index])
                if f"\\end{{{env}}}" in lines[index]:
                    break
                index += 1
            block_text = "\n".join(block)
            kind = env_map[env]
            if kind == "figure":
                figure_count += 1
                out.append(figure_html(block_text, figure_count))
            elif kind == "math":
                out.append(math_html(block_text, env))
            elif kind == "table":
                table_count += 1
                out.append(table_html(block_text, table_count))
            elif kind == "list":
                out.append(list_html(block_text))
            index += 1
            continue
        if line in {"\\appendix", "\\bibliographystyle{unsrt}", "\\bibliography{ref}"}:
            flush_paragraph(paragraph, out)
            if line == "\\appendix":
                out.append('<h2 id="appendix">Appendix</h2>')
            index += 1
            continue
        paragraph.append(line)
        index += 1
    flush_paragraph(paragraph, out)
    return "\n".join(out)


def build() -> None:
    if SOURCE_DIR.exists():
        shutil.rmtree(SOURCE_DIR)
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(SOURCE_TAR, "r:gz") as tar:
        tar.extractall(SOURCE_DIR)

    if PAPER_DIR.exists():
        shutil.rmtree(PAPER_DIR)
    shutil.copytree(SOURCE_DIR / "figs", PAPER_DIR / "figs")
    render_pdf_figures()

    tex = strip_comments((SOURCE_DIR / "kan.tex").read_text(encoding="utf-8"))
    title = inline_latex(extract_braced(tex, "title"))
    author = inline_latex(extract_braced(tex, "author"))
    abstract_match = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, flags=re.S)
    abstract = abstract_match.group(1) if abstract_match else ""
    after_title = tex.split("\\maketitle", 1)[-1]
    body = after_title.replace(abstract_match.group(0), "", 1) if abstract_match else after_title
    body = body.split("\\end{document}", 1)[0]

    article = f"""
<article class="paper">
  <header class="paper-title">
    <p class="eyebrow">Full paper demo · arXiv:2404.19756v5</p>
    <h1>{title}</h1>
    <p class="authors">{author}</p>
  </header>
  <section class="abstract-card">
    <h2>Abstract</h2>
    {convert_body(abstract)}
  </section>
  {convert_body(body)}
</article>
"""
    ARTICLE_JS.write_text("window.KAN_ARTICLE_HTML = " + json.dumps(article) + ";\n", encoding="utf-8")
    print(f"wrote {ARTICLE_JS}")


if __name__ == "__main__":
    build()
