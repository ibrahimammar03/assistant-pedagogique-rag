"""Interface Streamlit de l'assistant pédagogique : chatbot RAG, résumés et quiz.

Lancement : streamlit run app.py
"""
import streamlit as st

from src import config
from src.ingest import document_text
from src.quiz import DIFFICULTY, generate_quiz
from src.rag import answer
from src.retriever import HybridIndex
from src.summarize import LEVELS, summarize

st.set_page_config(page_title="Assistant pédagogique TAL", layout="wide")


@st.cache_resource(show_spinner="Indexation des documents de cours…")
def get_index() -> HybridIndex:
    return HybridIndex.load_or_build()


def rebuild_index():
    get_index.clear()
    st.session_state.pop("summaries", None)


# --- Barre latérale : documents ------------------------------------------------
with st.sidebar:
    st.header("Documents du cours")
    index = get_index()
    for name in index.documents():
        n = sum(1 for c in index.chunks if c.doc == name)
        st.write(f"{name} — {n} passages")

    uploaded = st.file_uploader("Ajouter un document (PDF, TXT, MD)", type=["pdf", "txt", "md"],
                                accept_multiple_files=True)
    if uploaded and st.button("Indexer les nouveaux documents"):
        for f in uploaded:
            (config.DATA_DIR / f.name).write_bytes(f.getbuffer())
        rebuild_index()
        st.rerun()

    st.caption(f"Embeddings : {config.EMBEDDING_MODEL}  \nLLM : {config.GEMINI_MODEL}  \n"
               f"{len(index.chunks)} passages indexés")

docs = index.documents()
tab_chat, tab_summary, tab_quiz = st.tabs(["Chatbot", "Résumés", "Quiz"])

# --- Chatbot -------------------------------------------------------------------
with tab_chat:
    scope = st.selectbox("Rechercher dans", ["Tous les documents"] + docs)
    if st.button("Nouvelle conversation"):
        st.session_state.messages = []
    messages = st.session_state.setdefault("messages", [])

    for m in messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("passages"):
                with st.expander("Passages utilisés"):
                    for i, p in enumerate(m["passages"], 1):
                        st.markdown(f"**[{i}] {p['doc']}, page {p['page']}** "
                                    f"(similarité {p['dense_score']:.3f})")
                        st.caption(p["text"])

    question = st.chat_input("Posez une question sur le cours…")
    if question:
        history = [{"role": m["role"], "content": m["content"]} for m in messages]
        with st.spinner("Recherche et rédaction…"):
            result = answer(index, question, history,
                            doc=None if scope == "Tous les documents" else scope)
        messages.append({"role": "user", "content": question})
        messages.append({"role": "assistant", "content": result["answer"],
                         "passages": [] if result["out_of_scope"] else result["passages"]})
        st.rerun()

# --- Résumés -------------------------------------------------------------------
with tab_summary:
    doc = st.selectbox("Document à résumer", docs, key="sum_doc")
    level = st.radio("Niveau de détail", list(LEVELS), horizontal=True, index=1)
    summaries = st.session_state.setdefault("summaries", {})
    if st.button("Générer le résumé"):
        with st.spinner("Rédaction du résumé…"):
            summaries[(doc, level)] = summarize(document_text(config.DATA_DIR / doc), level, title=doc)
    if (doc, level) in summaries:
        st.markdown(summaries[(doc, level)])

# --- Quiz ----------------------------------------------------------------------
with tab_quiz:
    c1, c2, c3 = st.columns([2, 1, 1])
    doc_q = c1.selectbox("Document", docs, key="quiz_doc")
    level_q = c2.selectbox("Difficulté", list(DIFFICULTY), index=1)
    n_q = c3.number_input("Nombre de questions", 3, 10, 5)
    topic = st.text_input("Thème précis (facultatif), par exemple « lemmatisation »")

    if st.button("Générer le quiz"):
        with st.spinner("Création des questions…"):
            st.session_state.quiz = generate_quiz(index, doc_q, int(n_q), level_q, topic or None)
            st.session_state.quiz_submitted = False

    quiz = st.session_state.get("quiz")
    if quiz:
        answers = []
        for i, q in enumerate(quiz["questions"]):
            st.markdown(f"**{i + 1}. {q['question']}**")
            answers.append(st.radio("Votre réponse", q["choix"], index=None, key=f"q{i}",
                                    label_visibility="collapsed"))
        if st.button("Corriger"):
            st.session_state.quiz_submitted = True
        if st.session_state.get("quiz_submitted"):
            score = 0
            for i, (q, a) in enumerate(zip(quiz["questions"], answers)):
                good = q["choix"][q["reponse"]]
                ok = a == good
                score += ok
                source = f" (source : page {q['page']})" if q.get("page") else ""
                (st.success if ok else st.error)(
                    f"{i + 1}. {'Correct' if ok else 'Réponse attendue : ' + good}. "
                    f"{q.get('explication', '')}{source}")
            st.subheader(f"Score : {score} / {len(quiz['questions'])}")
