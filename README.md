# KAN Full Text Evidence Demo

Full-text dynamic-paper prototype for arXiv:2404.19756. It reuses the focused
KAN interaction from `kan-evidence-demo`, then adds the converted paper text,
figures, equations, tables, and a generated table of contents.

## Setup

```bash
cd /Users/hanchangjiang.rand/Works/Evidence/kan-fulltext-demo
UV_CACHE_DIR=/tmp/uv-cache uv sync
```

Regenerate the converted full text from the arXiv source tarball:

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python scripts/build_fulltext.py
```

Regenerate the KAN training artifacts and example library:

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python scripts/generate_kan_artifacts.py
```

For precomputed examples only, open `index.html` directly.

For live training from the browser, start the local server:

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python scripts/serve.py
```

Then open:

```text
http://127.0.0.1:8766/index.html
```

## What This Shows

- A full paper reading surface generated from `kan.tex`.
- Original paper figures copied from the arXiv source bundle.
- The KAN interactive training artifact embedded before the full text.
- Three precomputed target functions plus optional local live training.
- Stage transitions, target previews, surface curves, pykan edge-function plots,
  loss traces, and symbolic readout.
