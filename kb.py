"""Load + chunk the three reference TXT files, preserving section IDs / source / chunk IDs."""
import re
from dataclasses import dataclass, field
from config import KB_DIR, PACK

SECTION_RE = re.compile(r"^((?:EM|TG|SOP)-\d{2}) \| (.+)$", re.M)
MODEL_RE = re.compile(r"\b(NS-200|NS-220|GL-100)\b")
CODE_RE = re.compile(r"\b([AHP]-\d{2})\b")
MAX_CHARS = 450

@dataclass
class Chunk:
    chunk_id: str
    section_id: str
    title: str
    source: str
    text: str
    models: list = field(default_factory=list)
    codes: list = field(default_factory=list)
    title_models: list = field(default_factory=list)
    title_codes: list = field(default_factory=list)

    @property
    def metadata(self):
        return {"chunk_id": self.chunk_id, "section_id": self.section_id, "title": self.title,
                "source": self.source, "models": self.models, "codes": self.codes}

def _split(body: str):
    """Sentence-aware split so long sections become several chunks (each <= MAX_CHARS)."""
    sents = re.split(r"(?<=[.!?])\s+", body.strip())
    parts, cur = [], ""
    for s in sents:
        if cur and len(cur) + len(s) + 1 > MAX_CHARS:
            parts.append(cur); cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur: parts.append(cur)
    return parts

def load_chunks():
    chunks = []
    for path in sorted(KB_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(PACK).as_posix()
        ms = list(SECTION_RE.finditer(text))
        for i, m in enumerate(ms):
            end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
            body = text[m.end():end].strip()
            sec, title = m.group(1), m.group(2).strip()
            for j, part in enumerate(_split(body), 1):
                # Prefix title so every chunk is self-describing for embedding/BM25.
                full = f"{sec} {title}. {part}"
                chunks.append(Chunk(f"{sec}#c{j}", sec, title, rel, full,
                                    sorted(set(MODEL_RE.findall(full))), sorted(set(CODE_RE.findall(full))),
                                    sorted(set(MODEL_RE.findall(title))), sorted(set(CODE_RE.findall(title)))))
    return chunks

if __name__ == "__main__":
    cs = load_chunks()
    print(len(cs), "chunks;", len({c.section_id for c in cs}), "sections")
    assert len({c.chunk_id for c in cs}) == len(cs)
