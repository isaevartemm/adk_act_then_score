"""
Main-content fragment selection and compact skeleton extraction for page observations.

Used when WEBAGENT_OBSERVATION_MODE is main_first or dual (see my_agent.agent).
"""

from __future__ import annotations

from typing import Any, Dict

from playwright.async_api import Page

# Single evaluate: pick main fragment; build skeleton only when js_mode === "dual_compact".
_OBSERVATION_BUNDLE_JS = """
(jsMode) => {
  const needSkeleton = jsMode === "dual_compact";

  function isVisible(el) {
    if (!el || el.nodeType !== 1) return false;
    const s = getComputedStyle(el);
    if (s.display === "none" || s.visibility === "hidden" || parseFloat(s.opacity) === 0)
      return false;
    if (el.getAttribute("aria-hidden") === "true") return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  }

  function textScore(el) {
    return (el.innerText || "").trim().length;
  }

  const candidates = [];
  const trySel = (sel, name) => {
    const el = document.querySelector(sel);
    if (el && isVisible(el)) {
      const sc = textScore(el);
      if (sc > 40) candidates.push({ el: el, name: name, score: sc });
    }
  };

  trySel("main", "main");
  trySel('[role="main"]', "role_main");
  trySel("article", "article");
  trySel("#content", "id_content");
  trySel("#main", "id_main");
  trySel("#maincontent", "id_maincontent");
  trySel(".main", "class_main");
  trySel(".main-content", "class_main_content");
  trySel(".page-main", "class_page_main");
  trySel(".column.main", "class_column_main");

  const blockSel =
    'main, article, [role="main"], #content, #main, .main-content, .page-main';
  document.querySelectorAll(blockSel).forEach((el) => {
    if (!isVisible(el)) return;
    const sc = textScore(el);
    if (sc > 60) candidates.push({ el: el, name: "block_scan", score: sc });
  });

  let best = null;
  for (let i = 0; i < candidates.length; i++) {
    const c = candidates[i];
    if (!best || c.score > best.score) best = c;
  }

  const body = document.body;
  const bodyScore = body ? textScore(body) : 0;

  if (!best && body) {
    const divs = body.querySelectorAll("div");
    let maxDiv = null;
    for (let j = 0; j < divs.length; j++) {
      const d = divs[j];
      if (!isVisible(d)) continue;
      const sc = textScore(d);
      if (sc < 120) continue;
      const nc = d.children ? d.children.length : 0;
      if (nc > 120) continue;
      if (!maxDiv || sc > maxDiv.score) maxDiv = { el: d, name: "largest_div", score: sc };
    }
    if (maxDiv) best = maxDiv;
  }

  const MIN_SCORE = 80;
  let chosen = best;
  if (
    chosen &&
    chosen.score >= MIN_SCORE &&
    bodyScore > 0 &&
    chosen.score >= bodyScore * 0.08
  ) {
    /* keep chosen */
  } else if (body && bodyScore > 0) {
    chosen = { el: body, name: "body_fallback", score: bodyScore };
  } else {
    const root = document.documentElement;
    chosen = { el: root, name: "document_fallback", score: textScore(root) };
  }

  const el = chosen.el;
  const fragmentHtml = el.outerHTML;
  const source = chosen.name;

  function buildSkeleton(root) {
    const lines = [];
    root.querySelectorAll("h1,h2,h3,h4,h5,h6").forEach((h) => {
      const lev = parseInt(h.tagName[1], 10);
      const t = (h.innerText || "").trim().replace(/\\s+/g, " ");
      if (t) lines.push("#".repeat(lev) + " " + t);
    });

    root.querySelectorAll("form").forEach((form, fi) => {
      lines.push("");
      lines.push("[Form " + (fi + 1) + "]");
      form.querySelectorAll("input, select, textarea").forEach((inp) => {
        const tag = inp.tagName.toLowerCase();
        let label = inp.getAttribute("aria-label") || inp.getAttribute("placeholder") || "";
        const id = inp.id;
        if (id) {
          const labs = form.querySelectorAll("label");
          for (let k = 0; k < labs.length; k++) {
            const lab = labs[k];
            if (lab.htmlFor === id || lab.getAttribute("for") === id) {
              label = (lab.innerText || "").trim() || label;
              break;
            }
          }
        }
        const name = inp.getAttribute("name") || "";
        lines.push("  - " + tag + " " + (label || name || id || "(field)"));
      });
    });

    root.querySelectorAll("table").forEach((tb, ti) => {
      lines.push("");
      lines.push("[Table " + (ti + 1) + "]");
      const rows = tb.querySelectorAll("tr");
      const maxR = Math.min(rows.length, 8);
      for (let i = 0; i < maxR; i++) {
        const cells = Array.from(rows[i].querySelectorAll("th,td"))
          .map((c) => (c.innerText || "").trim().replace(/\\s+/g, " "))
          .join(" | ");
        lines.push("  " + cells);
      }
      if (rows.length > maxR) {
        lines.push("  ... (" + rows.length + " rows total)");
      }
    });

    return lines.join("\\n");
  }

  let skeleton = "";
  if (needSkeleton) {
    try {
      skeleton = buildSkeleton(el);
    } catch (e) {
      skeleton = "[skeleton extraction error]";
    }
  }

  return {
    fragment_html: fragmentHtml,
    source: source,
    skeleton: skeleton,
  };
}
"""


async def get_observation_bundle(page: Page, want_skeleton: bool) -> Dict[str, Any]:
    """Return {fragment_html, source, skeleton} for the selected content subtree."""
    js_mode = "dual_compact" if want_skeleton else "main_first"
    return await page.evaluate(_OBSERVATION_BUNDLE_JS, js_mode)


def normalize_observation_mode(raw: str | None) -> str:
    if not raw:
        return "legacy"
    v = raw.strip().lower().replace("-", "_")
    if v in ("main_first", "mainfirst"):
        return "main_first"
    if v == "dual":
        return "dual"
    return "legacy"
