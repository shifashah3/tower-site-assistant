"""Basic (dense) vs Advanced (query transform + metadata filter + BM25/dense RRF + rerank) retrieval."""
import re, numpy as np, faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from config import EMBED_MODEL, TOP_K
from kb import load_chunks, MODEL_RE, CODE_RE

_tok = lambda s: re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", s.lower())

class Retriever:
    def __init__(self, rerank=True):
        self.chunks = load_chunks()
        self.emb = SentenceTransformer(EMBED_MODEL)
        vecs = self.emb.encode([c.text for c in self.chunks], normalize_embeddings=True)
        self.index = faiss.IndexFlatIP(vecs.shape[1]); self.index.add(np.asarray(vecs, dtype="float32"))
        self.bm25 = BM25Okapi([_tok(c.text) for c in self.chunks])
        self.ranker = None
        if rerank:
            try:
                from flashrank import Ranker
                self.ranker = Ranker(model_name="ms-marco-TinyBERT-L-2-v2")
            except Exception as e:  # reranker optional; degrade gracefully
                print("[warn] reranker unavailable:", e)

    # ---- basic: dense only
    def _dense(self, q, n):
        v = self.emb.encode([q], normalize_embeddings=True)
        _, idx = self.index.search(np.asarray(v, dtype="float32"), n)
        return [int(i) for i in idx[0]]

    def basic(self, query, k=TOP_K):
        return [self.chunks[i] for i in self._dense(query, k)]

    # ---- advanced
    def transform(self, query):
        """Rule-based query transformation: extract model/code and build an exact 'model + code' query (TG-01)."""
        models, codes = MODEL_RE.findall(query), CODE_RE.findall(query)
        expanded = query
        if models and codes:
            expanded += f" {models[0]} {codes[0]} warning meaning procedure"
        ql = query.lower()
        # intent rewrites (generic, rule-based): live data, prohibited actions, procedures/escalation
        if re.search(r"\b(live|right now|current(ly)?|real[- ]time|now)\b", ql):
            expanded += " live reading unavailable source validity data boundaries unavailable information"
        if re.search(r"\b(bypass|override|disable|reset|defeat|skip)\b", ql):
            expanded += " prohibited actions interlock authorized personnel"
        if re.search(r"\b(procedure|follow|should i do|next step|escalat)", ql):
            expanded += " escalation notify NOC specialist review"
        return expanded, set(models), set(codes)

    def advanced(self, query, k=TOP_K, pool=15, model=None):
        expanded, models, codes = self.transform(query)
        if model: models = {model}
        # hybrid: reciprocal rank fusion of dense + BM25
        dense = self._dense(expanded, pool)
        sparse = list(np.argsort(-self.bm25.get_scores(_tok(expanded)))[:pool])
        score = {}
        for ranking in (dense, sparse):
            for r, i in enumerate(ranking):
                score[int(i)] = score.get(int(i), 0) + 1 / (60 + r)
        cand = sorted(score, key=score.get, reverse=True)
        # metadata filter: drop chunks that are about a *different* model only (avoid NS-200/NS-220 confusion)
        if models:
            cand = [i for i in cand if not (self.chunks[i].title_models or self.chunks[i].models) or set(self.chunks[i].title_models or self.chunks[i].models) & models]
        if codes:  # same for warning codes
            cand = [i for i in cand if not (self.chunks[i].title_codes or self.chunks[i].codes) or set(self.chunks[i].title_codes or self.chunks[i].codes) & codes]
        cand = cand[:pool]
        if self.ranker and cand:
            from flashrank import RerankRequest
            res = self.ranker.rerank(RerankRequest(query=expanded,
                  passages=[{"id": i, "text": self.chunks[i].text} for i in cand]))
            cand = [int(r["id"]) for r in res]
        return [self.chunks[i] for i in cand[:k]]
