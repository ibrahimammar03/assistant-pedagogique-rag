"""Génération de QCM à partir des passages d'un document de cours."""
import random

from . import llm
from .retriever import HybridIndex

DIFFICULTY = {
    "facile": "questions de rappel direct (définitions, vocabulaire)",
    "moyen": "questions de compréhension (distinguer des notions proches, expliquer un mécanisme)",
    "difficile": ("questions d'application ou d'analyse (petit calcul, choisir la bonne méthode "
                  "pour un cas, repérer une affirmation fausse subtile)"),
}

SYSTEM = """Tu crées des QCM pour un cours de TAL, uniquement à partir des PASSAGES fournis.
Chaque question a exactement 4 choix et une seule bonne réponse. Les mauvaises réponses
doivent être plausibles. Réponds uniquement en JSON."""

PROMPT = """PASSAGES :
{passages}

Crée {n} questions de niveau « {level} » : {level_desc}.
Format JSON attendu :
{{"questions": [{{"question": "...", "choix": ["...", "...", "...", "..."],
  "reponse": <indice 0-3 de la bonne réponse>, "explication": "...", "passage": <numéro du passage source>}}]}}"""


def _context(index: HybridIndex, doc: str, topic: str | None, n_passages: int = 8) -> list[dict]:
    """Passages qui servent de base au quiz : liés au thème demandé, sinon répartis dans le document."""
    if topic:
        return index.search(topic, k=n_passages, mode="hybrid", doc=doc)
    chunks = [c.to_dict() for c in index.chunks if c.doc == doc]
    if len(chunks) <= n_passages:
        return chunks
    step = len(chunks) / n_passages                    # un passage par « tranche » du document
    return [chunks[int(i * step + random.random() * step)] for i in range(n_passages)]


def _valid(q: dict) -> bool:
    return (isinstance(q.get("question"), str) and isinstance(q.get("choix"), list)
            and len(q["choix"]) == 4 and isinstance(q.get("reponse"), int) and 0 <= q["reponse"] < 4)


def generate_quiz(index: HybridIndex, doc: str, n: int = 5, level: str = "moyen",
                  topic: str | None = None) -> dict:
    passages = _context(index, doc, topic)
    numbered = "\n\n".join(f"[{i}] (page {p['page']}) {p['text']}" for i, p in enumerate(passages, 1))
    data = llm.generate_json(PROMPT.format(passages=numbered, n=n, level=level,
                                           level_desc=DIFFICULTY[level]), system=SYSTEM)
    raw = data.get("questions", []) if isinstance(data, dict) else data   # le modèle renvoie parfois une liste nue
    questions = [q for q in raw if isinstance(q, dict) and _valid(q)]
    for q in questions:                                  # rattache la page source pour la citer
        idx = q.get("passage")
        if isinstance(idx, int) and 1 <= idx <= len(passages):
            q["page"] = passages[idx - 1]["page"]
    return {"questions": questions, "passages": passages}
