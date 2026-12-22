"""Extraction du texte des documents de cours, nettoyage et découpage en passages."""
import re
import unicodedata
from dataclasses import dataclass, asdict
from pathlib import Path

import pymupdf

from . import config


@dataclass
class Chunk:
    """Un passage indexé, avec ce qu'il faut pour le citer."""
    chunk_id: int
    doc: str        # nom du fichier source
    page: int       # numéro de page (1 = première page)
    text: str

    def to_dict(self):
        return asdict(self)


# --- Nettoyage -----------------------------------------------------------

# Accents « détachés » produits par certains PDF LaTeX : « fr´equence », « tr`es »
_SPACING_ACCENTS = {"´": "\u0301", "`": "\u0300", "^": "\u0302", "ˆ": "\u0302",
                    "¨": "\u0308", "˜": "\u0303"}
_DETACHED = re.compile(r"([´`\^ˆ¨˜])\s?([AaEeIiOoUuı])")   # voyelles seulement (évite x^2)


def _fix_detached_accents(text: str) -> str:
    def repl(m):
        letter = "i" if m.group(2) == "ı" else m.group(2)
        return letter + _SPACING_ACCENTS[m.group(1)]
    text = _DETACHED.sub(repl, text)
    text = re.sub(r"¸\s?([cC])|([cC])\s?¸", lambda m: (m.group(1) or m.group(2)) + "\u0327", text)  # ¸c / c¸ -> ç
    return unicodedata.normalize("NFC", text)


def clean_text(text: str) -> str:
    """Normalise un texte extrait de PDF sans changer son sens."""
    text = _fix_detached_accents(text)
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = re.sub(r"[\x00-\x08\x0b-\x1f\ue000-\uf8ff]", " ", text)  # contrôle + symboles privés (matrices LaTeX)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)               # mots coupés en fin de ligne
    text = re.sub(r"(?:\.\s){3,}\.?", " ", text)                 # points de conduite des sommaires
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --- Lecture des fichiers ------------------------------------------------

def read_document(path: Path) -> list[tuple[int, str]]:
    """Renvoie la liste (numéro de page, texte nettoyé) d'un document."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        with pymupdf.open(path) as pdf:
            return [(i + 1, clean_text(page.get_text())) for i, page in enumerate(pdf)]
    if suffix in {".txt", ".md"}:
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", errors="replace")
        return [(1, clean_text(text))]
    raise ValueError(f"Format non pris en charge : {path.name}")


def list_documents(folder: Path = config.DATA_DIR) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in {".pdf", ".txt", ".md"})


# --- Découpage -----------------------------------------------------------

_SENT_SPLIT = re.compile(r"(?<=[.!?;:])\s+|\n+")


def split_page(text: str, size: int = config.CHUNK_SIZE,
               overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """Regroupe les phrases d'une page en passages d'environ `size` caractères.

    Les passages se chevauchent d'environ `overlap` caractères (on reprend
    les dernières phrases du passage précédent) pour ne pas couper une idée
    en deux. Un passage ne déborde jamais sur la page suivante, ce qui permet
    de citer une page exacte.
    """
    sentences = [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]
    chunks, current = [], []
    for sent in sentences:
        # une « phrase » plus longue que size est coupée brutalement
        while len(sent) > size:
            sentences_head, sent = sent[:size], sent[size - overlap:]
            if current:
                chunks.append(" ".join(current))
                current = []
            chunks.append(sentences_head)
        if current and len(" ".join(current)) + len(sent) + 1 > size:
            chunks.append(" ".join(current))
            tail, tail_len = [], 0           # chevauchement
            for s in reversed(current):
                if tail_len + len(s) > overlap:
                    break
                tail.insert(0, s)
                tail_len += len(s) + 1
            current = tail
        current.append(sent)
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(paths: list[Path]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in paths:
        for page_no, page_text in read_document(path):
            for piece in split_page(page_text):
                if len(piece) >= config.MIN_CHUNK_CHARS:
                    chunks.append(Chunk(len(chunks), path.name, page_no, piece))
    return chunks


def document_text(path: Path) -> str:
    """Texte complet d'un document, pages séparées par un marqueur."""
    return "\n\n".join(f"[Page {n}]\n{t}" for n, t in read_document(path) if t)
