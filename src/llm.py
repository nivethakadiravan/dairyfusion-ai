"""LLM-based inspection summary (the "G" in RAG).

Providers (set in .env, first one with a key is used unless LLM_PROVIDER is set):
  groq    GROQ_API_KEY     free tier, https://console.groq.com/keys
  gemini  GEMINI_API_KEY   free tier, https://aistudio.google.com/apikey
  openai  OPENAI_API_KEY
  ollama  (no key)         local model, https://ollama.com  (LLM_PROVIDER=ollama)
  none    -> grounded template summary built directly from the knowledge base

Grounding rules
---------------
* The prompt contains ONLY: the detections (class, confidence, location,
  size), the rule-based verdict, and the retrieved knowledge-base chunks.
* The model is told not to mention any defect that was not detected and not
  to change the verdict.
* After generation, `faithfulness_check` scans the summary for defect names
  that were not detected and confirms the verdict is stated.
"""

from __future__ import annotations

import os
import re

import requests

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

from src.rag import kb_by_class

TIMEOUT = 60

SYSTEM_PROMPT = """You are a dairy quality-control assistant writing inspection summaries for yoghurt cups.
Use ONLY the detections and the retrieved knowledge-base context you are given.
Rules:
- Mention only defects listed under DETECTIONS. Never invent other defects.
- Keep the inspection verdict exactly as given.
- Base causes, risks and actions only on the RETRIEVED CONTEXT.
- Say when a detection has medium or low confidence (< 0.70) and should be confirmed by an operator.
- Be concise and factual. Use Markdown with these headings:
  ### Verdict
  ### Detected defects
  ### Likely causes
  ### Risk
  ### Recommended actions"""


# ------------------------------------------------------------------ prompt
def format_detections(detections: list[dict]) -> str:
    lines = []
    for i, d in enumerate(detections, 1):
        lines.append(f"{i}. {d['display_name']} [{d['class']}] - confidence {d['confidence']:.2f}, "
                     f"severity {d['severity']}, category {d['category']}, location: {d['location']}, "
                     f"size {d['area_pct']}% of image")
    return "\n".join(lines) or "None"


def build_prompt(detections: list[dict], verdict: dict, context: list[dict], image_name: str = "") -> str:
    ctx = "\n".join(f"[{i}] ({c['id']}) {c['text']}" for i, c in enumerate(context, 1))
    return (f"IMAGE: {image_name or 'uploaded image'}\n\n"
            f"VERDICT (fixed, do not change): {verdict['status']} - {verdict['reason']}\n\n"
            f"DETECTIONS:\n{format_detections(detections)}\n\n"
            f"RETRIEVED CONTEXT:\n{ctx}\n\n"
            "Write the inspection summary.")


# --------------------------------------------------------------- providers
def available_provider() -> str:
    p = os.getenv("LLM_PROVIDER", "").strip().lower()
    if p:
        return p
    for name, key in (("groq", "GROQ_API_KEY"), ("gemini", "GEMINI_API_KEY"), ("openai", "OPENAI_API_KEY")):
        if os.getenv(key):
            return name
    return "none"


def _openai_compatible(url: str, key: str, model: str, system: str, user: str) -> str:
    r = requests.post(url, timeout=TIMEOUT, headers={"Authorization": f"Bearer {key}"}, json={
        "model": model, "temperature": 0.2, "max_tokens": 900,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def call_llm(system: str, user: str, provider: str | None = None) -> tuple[str, str]:
    """Return (text, model_used). Raises on HTTP / config errors."""
    provider = provider or available_provider()
    if provider == "groq":
        model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        return _openai_compatible("https://api.groq.com/openai/v1/chat/completions",
                                  os.environ["GROQ_API_KEY"], model, system, user), f"groq/{model}"
    if provider == "openai":
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        return _openai_compatible("https://api.openai.com/v1/chat/completions",
                                  os.environ["OPENAI_API_KEY"], model, system, user), f"openai/{model}"
    if provider == "gemini":
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        r = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            params={"key": os.environ["GEMINI_API_KEY"]}, timeout=TIMEOUT,
            json={"systemInstruction": {"parts": [{"text": system}]},
                  "contents": [{"role": "user", "parts": [{"text": user}]}],
                  "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1200}})
        r.raise_for_status()
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts), f"gemini/{model}"
    if provider == "ollama":
        model = os.getenv("OLLAMA_MODEL", "llama3.2")
        r = requests.post(os.getenv("OLLAMA_URL", "http://localhost:11434") + "/api/chat", timeout=180, json={
            "model": model, "stream": False, "options": {"temperature": 0.2},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        r.raise_for_status()
        return r.json()["message"]["content"], f"ollama/{model}"
    raise ValueError(f"No LLM provider configured ({provider})")


# ---------------------------------------------------------------- fallback
def template_summary(detections: list[dict], verdict: dict, context: list[dict]) -> str:
    """Extractive summary from the retrieved knowledge base - always faithful."""
    kb = kb_by_class()
    defects = [d for d in detections if d["class"] != "cup"]
    out = [f"### Verdict\n**{verdict['status']}** - {verdict['reason']}"]
    if not defects:
        cup = [d for d in detections if d["class"] == "cup"]
        out.append("### Detected defects\nNo defects detected" +
                   (f" (cup detected with confidence {cup[0]['confidence']:.2f})." if cup else "."))
        return "\n\n".join(out)
    rows = []
    for c in dict.fromkeys(d["class"] for d in defects):
        ds = [d for d in defects if d["class"] == c]
        confs = ", ".join(f"{d['confidence']:.2f}" for d in ds)
        locs = "; ".join(sorted({d["location"] for d in ds}))
        flag = " - *confirm with operator (confidence < 0.70)*" if min(d["confidence"] for d in ds) < 0.7 else ""
        rows.append(f"- **{kb[c]['display_name']}** x{len(ds)} ({kb[c]['severity']}, {kb[c]['category'].lower()}) "
                    f"- confidence {confs}; location: {locs}{flag}")
    out.append("### Detected defects\n" + "\n".join(rows))
    retrieved = {(c["class"], c["section"]) for c in context}
    names = list(dict.fromkeys(d["class"] for d in defects))
    out.append("### Likely causes\n" + "\n".join(f"- **{kb[c]['display_name']}:** {kb[c]['possible_causes']}"
                                                 for c in names if (c, "causes_risk") in retrieved))
    out.append("### Risk\n" + "\n".join(f"- **{kb[c]['display_name']}:** {kb[c]['risk']}"
                                        for c in names if (c, "causes_risk") in retrieved))
    out.append("### Recommended actions\n" + "\n".join(f"- **{kb[c]['display_name']}:** {kb[c]['recommended_action']}"
                                                       for c in names if (c, "action") in retrieved))
    return "\n\n".join(out)


# ------------------------------------------------------------ faithfulness
def _aliases() -> dict[str, list[str]]:
    al = {}
    for name, c in kb_by_class().items():
        disp = c["display_name"].lower()
        al[name] = sorted({name, disp, disp.replace(" ", "")} | ({disp + "s"} if not disp.endswith("s") else set()))
    al["cup"] = []  # "cup" is used generically in every summary
    al["foam"] += ["froth"]
    al["insect"] += ["fly", "bug"]
    al["waterlayer"] += ["whey separation", "syneresis"]
    return al


def faithfulness_check(summary: str, detections: list[dict], verdict: dict) -> dict:
    text = summary.lower()
    detected = {d["class"] for d in detections}
    mentioned, hallucinated = set(), set()
    for cls, words in _aliases().items():
        if any(re.search(rf"\b{re.escape(w)}\b", text) for w in words):
            (mentioned if cls in detected else hallucinated).add(cls)
    missing = {d["class"] for d in detections if d["class"] != "cup"} - mentioned
    ok_verdict = verdict["status"].lower() in text
    return {"faithful": not hallucinated and not missing and ok_verdict,
            "hallucinated_classes": sorted(hallucinated), "missing_classes": sorted(missing),
            "verdict_stated": ok_verdict}


# --------------------------------------------------------------- public API
def generate_summary(detections: list[dict], verdict: dict, context: list[dict],
                     image_name: str = "", provider: str | None = None) -> dict:
    provider = provider or available_provider()
    prompt = build_prompt(detections, verdict, context, image_name)
    text, model, error = None, "template (no LLM)", None
    if provider != "none":
        try:
            text, model = call_llm(SYSTEM_PROMPT, prompt, provider)
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:200]}"
    if not text:
        text = template_summary(detections, verdict, context)
        if provider != "none":
            model = "template (LLM call failed)"
    check = faithfulness_check(text, detections, verdict)
    return {"summary": text, "model": model, "provider": provider, "prompt": prompt,
            "faithfulness": check, "error": error}
