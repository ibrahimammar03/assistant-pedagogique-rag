"""Index hybride : recherche dense (embeddings + FAISS) et lexicale (BM25), fusionnées par RRF."""
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

import faiss
import numpy as np

from . import config
from .ingest import Chunk, build_chunks, list_documents

# --- BM25 -------------------------------------------------------------------

_FR_STOPWORDS = set("""
a afin ai aie aient aies ait alors as au aucun aucune aupres auquel aura aurai auraient aurais
aurait auras aurez auriez aurions aurons auront aussi autre autres aux auxquelles auxquels avaient
avais avait avant avec avez aviez avions avoir avons ayant ayez ayons c ca car ce ceci cela celle
celles celui cependant ces cet cette ceux chaque chez ci comme comment d dans de des donc dont du
elle elles en encore entre es est et etaient etais etait etant ete etes etre eu eue eues eurent eus
eut eux fait faites fois font furent fut il ils j je jusqu l la le les leur leurs lors lorsque lui m
ma mais me meme memes mes moi mon n ne ni nos notre nous on ont or ou par parce pas peu peut plus
pour pourquoi qu quand que quel quelle quelles quels qui quoi s sa sans se sera seront ses si sien
soi soient sois soit sommes son sont sous soyez suis sur t ta te tes toi ton tous tout toute toutes
tres tu un une unes uns v vers voici voila vos votre vous y
""".split())


def bm25_tokens(text: str) -> list[str]:
    """Minuscules, accents retirés, mots alphanumériques, mots vides retirés."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return [t for t in re.findall(r"[a-z0-9]+", text) if t not in _FR_STOPWORDS and len(t) > 1]


class BM25:
    """BM25 classique (k1, b) avec IDF = ln(1 + (N - df + 0.5) / (df + 0.5))."""

    def __init__(self, docs_tokens: list[list[str]], k1=config.BM25_K1, b=config.BM25_B):
        self.k1, self.b = k1, b
        self.tfs = [Counter(toks) for toks in docs_tokens]
        self.lengths = np.array([len(t) for t in docs_tokens], dtype=float)
        self.avgdl = float(self.lengths.mean()) if len(self.lengths) else 0.0
        n = len(docs_tokens)
        df = Counter(term for tf in self.tfs for term in tf)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tfs))
        for term in set(bm25_tokens(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self.tfs):
                f = tf.get(term, 0)
                if f:
                    norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avgdl)
                    out[i] += idf * f * (self.k1 + 1) / (f + norm)
        return out


# --- Embeddings ---------------------------------------------------------------

_model = None


def embedding_model():
    """Charge le modèle d'embeddings une seule fois (chargement paresseux)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(config.EMBEDDING_MODEL)
    return _model


def embed(texts: list[str], kind: str) -> np.ndarray:
    """Les modèles e5 attendent le préfixe « query: » ou « passage: »."""
    prefixed = [f"{kind}: {t}" for t in texts]
    vecs = embedding_model().encode(prefixed, batch_size=32, normalize_embeddings=True,
                                    show_progress_bar=False)
    return np.asarray(vecs, dtype="float32")


# --- Index hybride ------------------------------------------------------------

class HybridIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        self.chunks = chunks
        self.faiss = faiss.IndexFlatIP(vectors.shape[1])   # produit scalaire = cosinus (vecteurs normés)
        self.faiss.add(vectors)
        self.vectors = vectors
        self.bm25 = BM25([bm25_tokens(c.text) for c in chunks])

    # construction / sauvegarde
    @classmethod
    def build(cls, paths: list[Path] | None = None) -> "HybridIndex":
        chunks = build_chunks(paths or list_documents())
        vectors = embed([c.text for c in chunks], "passage")
        return cls(chunks, vectors)

    def save(self, folder: Path = config.INDEX_DIR):
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        (folder / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], ensure_ascii=False, indent=1),
            encoding="utf-8")

    @classmethod
    def load(cls, folder: Path = config.INDEX_DIR) -> "HybridIndex":
        chunks = [Chunk(**d) for d in json.loads((folder / "chunks.json").read_text(encoding="utf-8"))]
        return cls(chunks, np.load(folder / "vectors.npy"))

    @classmethod
    def load_or_build(cls) -> "HybridIndex":
        """Recharge l'index s'il correspond aux documents présents, sinon le reconstruit."""
        try:
            index = cls.load()
            if index.documents() == [p.name for p in list_documents()]:
                return index
        except FileNotFoundError:
            pass
        index = cls.build()
        index.save()
        return index

    def documents(self) -> list[str]:
        return sorted({c.doc for c in self.chunks})

    # recherche
    def dense(self, query: str, k: int) -> list[tuple[int, float]]:
        scores, ids = self.faiss.search(embed([query], "query"), k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    def lexical(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.bm25.scores(query)
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]

    def search(self, query: str, k: int = config.TOP_K, mode: str = "hybrid",
               doc: str | None = None) -> list[dict]:
        """Renvoie les k meilleurs passages.

        mode : "dense", "bm25" ou "hybrid" (fusion RRF des deux classements).
        doc  : restreint la recherche à un document si fourni.
        """
        pool = len(self.chunks)                  # on classe tout, puis on filtre
        dense = self.dense(query, pool) if mode in ("dense", "hybrid") else []
        lexical = self.lexical(query, pool) if mode in ("bm25", "hybrid") else []
        dense_score = dict(dense)

        if mode == "dense":
            ranked = dense
        elif mode == "bm25":
            ranked = lexical
        else:
            fused: dict[int, float] = {}
            for ranking in (dense, lexical):
                for rank, (i, _) in enumerate(ranking):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (config.RRF_K + rank + 1)
            ranked = sorted(fused.items(), key=lambda x: -x[1])

        results = []
        for i, score in ranked:
            chunk = self.chunks[i]
            if doc and chunk.doc != doc:
                continue
            results.append({**chunk.to_dict(), "score": score,
                            "dense_score": dense_score.get(i)})
            if len(results) == k:
                break
        return results
