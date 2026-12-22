"""Résumés automatiques d'un document de cours, à trois niveaux de détail."""
from . import config, llm

LEVELS = {
    "court": "un résumé court de 3 à 5 phrases qui donne l'idée générale du document",
    "moyen": ("un résumé moyen d'environ 200 mots : un paragraphe d'introduction "
              "puis 5 à 8 points clés sous forme de liste"),
    "détaillé": ("un résumé détaillé organisé par sections (titres en gras), reprenant les "
                 "définitions, formules et exemples importants, d'environ 500 à 700 mots"),
}

SYSTEM = """Tu résumes des documents de cours de TAL pour des étudiants de master.
Reste fidèle au document : n'ajoute aucune information qui n'y figure pas.
Écris en français, en Markdown."""

MAP_PROMPT = "Résume fidèlement cette partie d'un cours en 150 mots maximum, en gardant définitions et formules.\n\n{text}"


def _split(text: str, size: int) -> list[str]:
    parts, current = [], ""
    for block in text.split("\n\n"):
        if current and len(current) + len(block) > size:
            parts.append(current)
            current = ""
        current += block + "\n\n"
    return parts + ([current] if current.strip() else [])


def summarize(text: str, level: str = "moyen", title: str = "") -> str:
    """Résume un document entier.

    Les cours tiennent dans la fenêtre de contexte du LLM : on les donne en entier.
    Au-delà de MAX_DIRECT_SUMMARY_CHARS, on résume d'abord chaque partie (map),
    puis on résume l'ensemble des résumés partiels (reduce).
    """
    if level not in LEVELS:
        raise ValueError(f"Niveau inconnu : {level}")
    if len(text) > config.MAX_DIRECT_SUMMARY_CHARS:
        partials = [llm.generate(MAP_PROMPT.format(text=p), system=SYSTEM, temperature=0.2)
                    for p in _split(text, config.MAX_DIRECT_SUMMARY_CHARS // 4)]
        text = "\n\n".join(partials)
    prompt = f"Rédige {LEVELS[level]}.\n\nDocument : {title}\n\n{text}"
    return llm.generate(prompt, system=SYSTEM, temperature=0.3)
