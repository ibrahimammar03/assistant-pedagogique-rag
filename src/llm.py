"""Accès au LLM (API Gemini) avec reprise automatique en cas de limite de débit."""
import json
import re
import time

from google import genai
from google.genai import types

from . import config

_client = None


def client() -> genai.Client:
    global _client
    if _client is None:
        if not config.GEMINI_API_KEY:
            raise RuntimeError("Clé GEMINI_API_KEY absente : copiez .env.example en .env et renseignez-la.")
        _client = genai.Client(api_key=config.GEMINI_API_KEY,
                               http_options=types.HttpOptions(timeout=90_000))  # 90 s max par appel
    return _client


def generate(prompt: str, system: str | None = None, temperature: float = 0.2,
             as_json: bool = False, retries: int = 6) -> str:
    """Envoie un prompt au LLM et renvoie le texte produit.

    as_json=True demande au modèle une réponse JSON valide (quiz).
    """
    cfg = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
        response_mime_type="application/json" if as_json else None,
    )
    for attempt in range(retries):
        try:
            resp = client().models.generate_content(model=config.GEMINI_MODEL, contents=prompt, config=cfg)
            return (resp.text or "").strip()
        except Exception as err:                       # 429 / 503 : on attend puis on réessaie
            transient = any(code in str(err) for code in ("429", "500", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE"))
            if not transient or attempt == retries - 1:
                raise
            # l'API indique le délai d'attente en cas de quota dépassé (« retry in 47.5s »)
            wait = re.search(r"retry in ([\d.]+)s", str(err))
            time.sleep(float(wait.group(1)) + 1 if wait else 5 * 2 ** attempt)
    return ""


def generate_json(prompt: str, system: str | None = None, temperature: float = 0.4):
    text = generate(prompt, system, temperature, as_json=True)
    return json.loads(text)
