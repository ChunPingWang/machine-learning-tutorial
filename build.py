"""
build.py — 從 src/*.py 單一來源生成三種教學產出：
    notebooks/NN_xxx.ipynb   互動式 Jupyter Notebook
    scripts/NN_xxx.py         可直接執行的純 Python 腳本
    docs/NN_xxx.md            純閱讀的 Markdown 教學文

來源檔案 src/*.py 使用 Jupytext 風格的 cell 分隔符號：

    # %% [markdown]
    # # 標題
    # 一些教學文字 (以 # 開頭，每行去掉前綴後成為 markdown)

    # %%
    import numpy as np
    x = np.arange(10)
    print(x)

執行：
    python3.10 build.py
"""

from __future__ import annotations

import re
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
NB_DIR = ROOT / "notebooks"
SCRIPT_DIR = ROOT / "scripts"
DOC_DIR = ROOT / "docs"

CELL_RE = re.compile(r"^# %%(?: \[markdown\])?\s*$")

# 自動注入的「環境設定」程式碼，每章開頭都會加上這段
# 主要功能：讓 matplotlib 圖中的中文正常顯示
PREAMBLE_CODE = """# === 環境設定 (由 build.py 自動注入) ===
import matplotlib
matplotlib.rcParams["font.sans-serif"] = [
    "Noto Sans CJK TC", "Noto Sans CJK SC", "PingFang TC",
    "Microsoft JhengHei", "Heiti TC", "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False
# ===================================="""


def parse_cells(text: str) -> list[tuple[str, str]]:
    """把單一來源 .py 拆成 (cell_type, source) 的清單。"""
    cells: list[tuple[str, list[str]]] = []
    current_type = "code"
    current: list[str] = []
    for line in text.splitlines():
        if line.startswith("# %%"):
            if current:
                cells.append((current_type, current))
                current = []
            current_type = "markdown" if "[markdown]" in line else "code"
            continue
        current.append(line)
    if current:
        cells.append((current_type, current))

    out: list[tuple[str, str]] = []
    for cell_type, lines in cells:
        if cell_type == "markdown":
            # 去掉每行開頭的 "# " 或 "#"
            md_lines = []
            for ln in lines:
                if ln.startswith("# "):
                    md_lines.append(ln[2:])
                elif ln.startswith("#"):
                    md_lines.append(ln[1:])
                else:
                    md_lines.append(ln)
            source = "\n".join(md_lines).strip("\n")
        else:
            source = "\n".join(lines).strip("\n")
        if source.strip():
            out.append((cell_type, source))
    return out


def build_notebook(cells: list[tuple[str, str]]) -> nbformat.NotebookNode:
    nb = new_notebook()
    nb.cells = []
    for cell_type, source in cells:
        if cell_type == "markdown":
            nb.cells.append(new_markdown_cell(source))
        else:
            nb.cells.append(new_code_cell(source))
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3.10 (ML)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10"},
    }
    return nb


def build_script(cells: list[tuple[str, str]], title: str) -> str:
    """生成可直接執行的 .py。Markdown 區段轉成註解區塊。"""
    parts: list[str] = [
        '"""',
        title,
        "",
        "由 build.py 自動產生於 src/ 對應檔案。請編輯 src/ 內的來源，再重新執行 build.py。",
        '"""',
        "",
    ]
    for cell_type, source in cells:
        if cell_type == "markdown":
            parts.append("# " + "-" * 70)
            for line in source.splitlines():
                parts.append(("# " + line).rstrip())
            parts.append("# " + "-" * 70)
            parts.append("")
        else:
            parts.append(source)
            parts.append("")
    return "\n".join(parts).rstrip() + "\n"


def build_markdown(cells: list[tuple[str, str]]) -> str:
    """生成純閱讀用 Markdown。程式碼以 ```python fenced block 呈現。"""
    parts: list[str] = []
    for cell_type, source in cells:
        if cell_type == "markdown":
            parts.append(source)
            parts.append("")
        else:
            parts.append("```python")
            parts.append(source)
            parts.append("```")
            parts.append("")
    return "\n".join(parts).rstrip() + "\n"


def extract_title(cells: list[tuple[str, str]]) -> str:
    for cell_type, source in cells:
        if cell_type == "markdown":
            for line in source.splitlines():
                if line.startswith("# "):
                    return line[2:].strip()
    return "Untitled"


def main() -> None:
    NB_DIR.mkdir(exist_ok=True)
    SCRIPT_DIR.mkdir(exist_ok=True)
    DOC_DIR.mkdir(exist_ok=True)

    src_files = sorted(SRC_DIR.glob("*.py"))
    if not src_files:
        print(f"[build] 沒有找到 src/*.py，請先在 {SRC_DIR} 放入來源檔。")
        return

    for src in src_files:
        text = src.read_text(encoding="utf-8")
        cells = parse_cells(text)
        title = extract_title(cells)
        stem = src.stem

        # 在第一個 markdown cell 後注入一個 setup code cell
        injected: list[tuple[str, str]] = []
        preamble_inserted = False
        for cell_type, source in cells:
            injected.append((cell_type, source))
            if not preamble_inserted and cell_type == "markdown":
                injected.append(("code", PREAMBLE_CODE))
                preamble_inserted = True
        if not preamble_inserted:
            injected.insert(0, ("code", PREAMBLE_CODE))
        cells = injected

        nb = build_notebook(cells)
        (NB_DIR / f"{stem}.ipynb").write_text(
            nbformat.writes(nb), encoding="utf-8"
        )

        script = build_script(cells, title)
        (SCRIPT_DIR / f"{stem}.py").write_text(script, encoding="utf-8")

        md = build_markdown(cells)
        (DOC_DIR / f"{stem}.md").write_text(md, encoding="utf-8")

        print(f"[build] {stem}: notebook / script / doc 已產生")

    print(f"[build] 完成，共處理 {len(src_files)} 章。")


if __name__ == "__main__":
    main()
