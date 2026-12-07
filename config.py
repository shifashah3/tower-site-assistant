"""Central config. Secrets come from Streamlit secrets / environment / .env only (never hardcoded)."""
import os, shutil
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# Streamlit Cloud: copy secrets into env so LangChain finds GOOGLE_API_KEY
try:
    import streamlit as st
    for _k in ("GOOGLE_API_KEY", "MODULE8_CHAT_MODEL", "MODULE8_LOCAL_EMBEDDING"):
        if _k in st.secrets and not os.getenv(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass

PACK = ROOT / "pack"
KB_DIR = PACK / "knowledge_base"
DATA_DIR = PACK / "data"
IMAGES_DIR = PACK / "images"
OUT_DIR = ROOT / "outputs"

CHAT_MODEL = os.getenv("MODULE8_CHAT_MODEL") or "gemini-2.5-flash"
EMBED_MODEL = os.getenv("MODULE8_LOCAL_EMBEDDING") or "sentence-transformers/all-MiniLM-L6-v2"
TESSERACT_CMD = os.getenv("TESSERACT_CMD") or shutil.which("tesseract") or "tesseract"
MAX_AGENT_STEPS = 12
TOP_K = 5
