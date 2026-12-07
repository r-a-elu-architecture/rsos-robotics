#!/usr/bin/env python3
"""Generate docs/index.html from README.md, RESULTS.md and SEALS.md (no hand-written content)."""
import html, os
R = os.path.dirname(os.path.abspath(__file__)); os.makedirs(os.path.join(R, "docs"), exist_ok=True)
parts = [f"<section id='{f[:-3].lower()}'><pre>{html.escape(open(os.path.join(R, f), encoding='utf-8').read())}</pre></section>" for f in ("README.md", "RESULTS.md", "SEALS.md")]
open(os.path.join(R, "docs", "index.html"), "w", encoding="utf-8").write(
    "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Deterministic decision layer for robots</title>"
    "<style>:root{--bg:#fbfbf9;--fg:#1c1d1f;--line:#e3e2dc;--acc:#0f6f86}@media (prefers-color-scheme:dark){:root{--bg:#141517;--fg:#ececea;--line:#2b2d31;--acc:#55c1d8}}"
    "body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,sans-serif}main{max-width:1040px;margin:0 auto;padding:40px 20px}"
    "pre{white-space:pre-wrap;border:1px solid var(--line);border-radius:8px;padding:16px;font-size:13.5px}a{color:var(--acc)}</style></head><body><main>"
    "<nav><a href='#readme'>Overview</a> · <a href='#results'>Results</a> · <a href='#seals'>Seals</a></nav>" + "".join(parts) + "</main></body></html>")
print("docs/index.html")
