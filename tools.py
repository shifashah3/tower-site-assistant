"""Read-only tools exposed to the agent. All inputs are validated; file access is confined to PACK/images."""
import json, re
import pandas as pd
from PIL import Image
import pytesseract
from langchain_core.tools import tool
from config import PACK, DATA_DIR, IMAGES_DIR, TESSERACT_CMD, TOP_K
from retrieval import Retriever

pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

SITE_RE = re.compile(r"^[A-Z]{3}-\d{3}$")
ART_RE = re.compile(r"^(DIAG|PANEL)-\d{3}$")
CODE_RE = re.compile(r"^[A-Z]-\d{2}$")
MODELS = {"NS-200", "NS-220", "GL-100"}

_catalogue = json.loads((DATA_DIR / "artifact_catalogue.json").read_text(encoding="utf-8"))
_by_id = {a["artifact_id"]: a for a in _catalogue}
_sites = pd.read_csv(DATA_DIR / "site_register.csv", dtype=str)
_inc = pd.read_csv(DATA_DIR / "incident_history.csv", dtype=str).fillna("")
_retriever = None

def retriever():
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever

def _safe_image_path(artifact_id: str):
    """Resolve an artifact ID through the catalogue and confirm it stays inside PACK/images."""
    if not ART_RE.match(artifact_id or ""):
        raise ValueError(f"Invalid artifact_id {artifact_id!r}; expected DIAG-### or PANEL-###.")
    art = _by_id.get(artifact_id)
    if not art:
        raise ValueError(f"Unknown artifact_id {artifact_id}.")
    p = (PACK / art["file_path"]).resolve()
    if IMAGES_DIR.resolve() not in p.parents or p.suffix.lower() != ".png" or not p.is_file():
        raise ValueError("Artifact path rejected: outside supplied image directory.")
    return art, p

# ---------------------------------------------------------------- tools
@tool
def knowledge_search(query: str, model: str = "") -> str:
    """Search the equipment manual (EM), troubleshooting guide (TG) and safety SOP (SOP).
    Include the exact equipment model and warning code in the query when known (e.g. 'NS-200 A-17').
    Optional `model` (NS-200|NS-220|GL-100) restricts results to that model. Returns chunks with section_id and chunk_id."""
    if len(query) > 500 or not query.strip():
        return json.dumps({"error": "query must be 1-500 characters"})
    if model and model not in MODELS:
        return json.dumps({"error": f"model must be one of {sorted(MODELS)}"})
    res = retriever().advanced(query, k=TOP_K, model=model or None)
    return json.dumps([{"section_id": c.section_id, "chunk_id": c.chunk_id, "source": c.source,
                        "title": c.title, "text": c.text} for c in res])

@tool
def search_artifacts(query: str = "", category: str = "", equipment_model: str = "", site_id: str = "") -> str:
    """Search the artifact catalogue (metadata only; it does NOT contain panel readings).
    category: reference_diagram | field_panel (optional). Use to find DIAG-### (reference diagrams) or PANEL-### (field captures)."""
    if site_id and not SITE_RE.match(site_id):
        return json.dumps({"error": "invalid site_id"})
    out = []
    for a in _catalogue:
        if category and a["category"] != category: continue
        if equipment_model and a.get("equipment_model") not in (None, equipment_model): continue
        if site_id and a.get("site_id") != site_id: continue
        hay = (a["description"] + " " + " ".join(a["tags"]) + " " + str(a.get("equipment_model"))).lower()
        if query and not any(t in hay for t in re.findall(r"[a-z0-9-]+", query.lower()) if len(t) > 2):
            continue
        out.append({k: a[k] for k in ("artifact_id", "category", "equipment_model", "site_id", "description", "tags", "file_path")})
    return json.dumps(out)

@tool
def get_artifact(artifact_id: str) -> str:
    """Fetch the catalogue record + validated relative path of an original image (DIAG-### or PANEL-###).
    Says whether it is a REFERENCE DIAGRAM (generic layout) or a FIELD OBSERVATION (a submitted panel photo)."""
    try:
        art, p = _safe_image_path(artifact_id)
    except ValueError as e:
        return json.dumps({"error": str(e)})
    w, h = Image.open(p).size
    kind = "reference_diagram - NOT evidence of any installed unit's current state" \
        if art["category"] == "reference_diagram" else "field_observation - what is visible in the submitted image only"
    return json.dumps({**{k: art[k] for k in ("artifact_id", "category", "equipment_model", "site_id", "description", "file_path")},
                       "evidence_type": kind, "size": [w, h]})

@tool
def analyze_panel_image(artifact_id: str) -> str:
    """OCR-read an image by artifact ID (PANEL-### field capture or DIAG-### reference diagram).
    Returns visible model, warning code, measured value, advisory indicator text and the 'reported site' caption.
    The result describes only what is visible in the image, not live conditions."""
    try:
        art, p = _safe_image_path(artifact_id)
    except ValueError as e:
        return json.dumps({"error": str(e)})
    img = Image.open(p).convert("RGB")
    # Several page-segmentation modes: large LCD codes are missed by some modes, so merge the results.
    txt = "\n".join(pytesseract.image_to_string(img, config=f"--psm {m}") for m in (3, 6, 11))
    if len(txt.strip()) < 15:  # weak OCR -> upscale and retry
        txt = pytesseract.image_to_string(img.resize((img.width * 2, img.height * 2)), config="--psm 6")
    flat = re.sub(r"[ \t]+", " ", txt)
    model = re.search(r"\b(NS-?\s?200|NS-?\s?220|GL-?\s?100)\b", flat, re.I)
    code = re.search(r"\b([AHP])\s?-\s?(\d{2})\b", flat)
    temp = re.search(r"TEMP\w*:?\s*([\-\d.]+)\s*°?\s*C", flat, re.I)
    hum = re.search(r"HUMID\w*:?\s*([\-\d.]+)\s*%", flat, re.I)
    site = re.search(r"site:\s*([A-Z]{3}-\d{3})", flat)
    out = {"artifact_id": artifact_id, "evidence_type": "reference_diagram" if art["category"] == "reference_diagram"
           else "field_observation", "ocr_text": flat.strip(),
           "visible_model": re.sub(r"[\s]", "", model.group(1)).upper().replace("NS", "NS-").replace("GL", "GL-").replace("--", "-") if model else None,
           "visible_warning_code": f"{code.group(1)}-{code.group(2)}" if code else None,
           "visible_temperature_c": temp.group(1) if temp else None,
           "visible_humidity_pct_rh": hum.group(1) if hum else None,
           "reported_site_caption": site.group(1) if site else None,
           "advisory_indicator_text_visible": bool(re.search(r"advis|avvis", flat, re.I)),
           "note": "Values are what is visible in this image only; no inference about live or internal conditions."}
    if out["visible_model"] and not re.search(r"-", out["visible_model"]):
        out["visible_model"] = None
    return json.dumps(out)

@tool
def site_lookup(site_id: str) -> str:
    """Look up a site in the site register (region, recorded equipment model, asset ID, site type)."""
    if not SITE_RE.match(site_id or ""):
        return json.dumps({"error": "invalid site_id format; expected e.g. LHR-045"})
    r = _sites[_sites.site_id == site_id]
    if r.empty:
        return json.dumps({"found": False, "message": f"{site_id} not in supplied site register."})
    return json.dumps({"found": True, **r.iloc[0].to_dict()})

@tool
def incident_history(site_id: str, warning_code: str = "", equipment_model: str = "") -> str:
    """Historical (NOT live) incident records filtered by exact site_id and optionally warning_code (e.g. A-17) and model.
    Returns incident IDs, dates, readings, findings, status and a scope statement. A match at another site is never returned."""
    if not SITE_RE.match(site_id or ""):
        return json.dumps({"error": "invalid site_id format; expected e.g. LHR-045"})
    if warning_code and not CODE_RE.match(warning_code):
        return json.dumps({"error": "invalid warning_code format; expected e.g. A-17"})
    if equipment_model and equipment_model not in MODELS:
        return json.dumps({"error": f"equipment_model must be one of {sorted(MODELS)}"})
    df = _inc[_inc.site_id == site_id]
    site_total = len(df)
    if warning_code: df = df[df.warning_code == warning_code]
    if equipment_model: df = df[df.equipment_model == equipment_model]
    recs = df.to_dict("records")
    others = sorted(_inc[_inc.site_id == site_id].warning_code.unique()) if not recs else []
    return json.dumps({"filters": {"site_id": site_id, "warning_code": warning_code or None, "equipment_model": equipment_model or None},
                       "match_count": len(recs), "records": recs,
                       "other_codes_recorded_at_site": others,
                       "scope_statement": "Records come only from the supplied synthetic dataset; historical findings are not confirmed causes of any new event. "
                                          + ("" if recs else "No matching record in supplied dataset (this does not mean it never occurred).")})

TOOLS = [knowledge_search, analyze_panel_image, search_artifacts, get_artifact, site_lookup, incident_history]
