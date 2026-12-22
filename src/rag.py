"""Chatbot de questions-réponses : recherche des passages puis génération avec citations."""
from . import config, llm
from .retriever import HybridIndex

SYSTEM_PROMPT = """Tu es un assistant pédagogique pour un cours de Traitement Automatique des Langues (TAL).
Règles :
- Réponds en français, uniquement à partir des PASSAGES fournis.
- Cite chaque information avec le numéro du passage entre crochets, par exemple [1] ou [2][3].
- Si les passages ne contiennent pas la réponse, réponds exactement :
  « Je ne trouve pas cette information dans les documents du cours. »
- N'invente ni formule, ni définition, ni exemple absent des passages.
- Sois clair et structuré, comme pour expliquer à un étudiant ; pas de formule de politesse."""

OUT_OF_SCOPE = "Je ne trouve pas cette information dans les documents du cours."

REWRITE_PROMPT = """Voici un échange entre un étudiant et un assistant, puis une nouvelle question.
Réécris la nouvelle question pour qu'elle soit compréhensible seule (remplace les pronoms
par ce qu'ils désignent). Réponds uniquement par la question réécrite.

Échange :
{history}

Nouvelle question : {question}"""


def format_passages(passages: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] ({p['doc']}, page {p['page']})\n{p['text']}" for i, p in enumerate(passages, 1))


def condense_question(question: str, history: list[dict]) -> str:
    """Rend une question de suivi autonome (« et lui ? ») avant la recherche."""
    if not history:
        return question
    last = history[-4:]
    text = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in last)
    return llm.generate(REWRITE_PROMPT.format(history=text, question=question), temperature=0) or question


def answer(index: HybridIndex, question: str, history: list[dict] | None = None,
           k: int = config.TOP_K, doc: str | None = None) -> dict:
    """Pipeline RAG complet pour une question.

    Renvoie la réponse, la question réellement recherchée et les passages utilisés.
    """
    search_query = condense_question(question, history or [])
    passages = index.search(search_query, k=k, mode="hybrid", doc=doc)

    # Garde-fou hors périmètre : si même le passage le plus proche (cosinus, sur tout
    # le corpus ou le document choisi) est peu similaire, on ne sollicite pas le LLM.
    nearest = index.search(search_query, k=1, mode="dense", doc=doc)
    best = nearest[0]["score"] if nearest else 0.0
    if best < config.MIN_DENSE_SCORE:
        return {"answer": OUT_OF_SCOPE, "query": search_query, "passages": passages,
                "out_of_scope": True, "best_score": best}

    prompt = f"PASSAGES :\n{format_passages(passages)}\n\nQUESTION : {question}"
    text = llm.generate(prompt, system=SYSTEM_PROMPT, temperature=0.2)
    return {"answer": text, "query": search_query, "passages": passages,
            "out_of_scope": text.strip().startswith(OUT_OF_SCOPE[:30]), "best_score": best}
