# Assistant pédagogique RAG

Un assistant pour réviser le cours de TAL : il répond aux questions à partir des chapitres du cours en citant les pages utilisées, résume un chapitre et génère des quiz corrigés.

Il faut Python 3.10 ou plus récent et une clé API Gemini gratuite (https://aistudio.google.com/apikey).

Pour l'installer :

```bash
git clone https://github.com/ibrahimammar03/assistant-pedagogique-rag.git
cd assistant-pedagogique-rag
pip install -r requirements.txt
cp .env.example .env
```

Ensuite, mettez votre clé dans le fichier `.env` (ligne `GEMINI_API_KEY=`).

Pour lancer l'application :

```bash
streamlit run app.py
```

Au premier lancement, les PDF du dossier `data/cours/` sont indexés, ce qui prend environ une minute.

Pour refaire l'évaluation présentée dans le rapport : `python evaluate.py` (recherche seule) ou `python evaluate.py --generation` (avec les réponses du chatbot).
