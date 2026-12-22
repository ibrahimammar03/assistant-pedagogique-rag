"""Paramètres centraux du projet : chemins, modèles et hyperparamètres."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Dossiers
DATA_DIR = ROOT / "data" / "cours"      # documents de cours (PDF, TXT, MD)
INDEX_DIR = ROOT / "index"              # index vectoriel sauvegardé

# Découpage (chunking) : en caractères, sans dépasser une page
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
MIN_CHUNK_CHARS = 40

# Embeddings : modèle multilingue (français inclus), 384 dimensions
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

# Recherche
TOP_K = 5            # passages donnés au LLM
RRF_K = 60           # constante de la fusion Reciprocal Rank Fusion
BM25_K1 = 1.2
BM25_B = 0.75
# Seuil de similarité cosinus (meilleur passage) en dessous duquel la question
# est jugée hors du périmètre des cours (calibré avec evaluate.py)
MIN_DENSE_SCORE = float(os.getenv("MIN_DENSE_SCORE", "0.80"))

# LLM (API Gemini)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Résumés : au-delà de cette taille, résumé hiérarchique (map-reduce)
MAX_DIRECT_SUMMARY_CHARS = 60_000
