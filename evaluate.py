"""Évaluation de l'assistant sur le jeu de test eval/questions.json.

    python evaluate.py               # recherche seule (BM25, dense, hybride) + seuil hors périmètre
    python evaluate.py --generation  # ajoute les réponses du chatbot (nécessite la clé Gemini)

Les résultats sont écrits dans eval/.
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from src import config
from src.retriever import HybridIndex

EVAL_DIR = Path(__file__).parent / "eval"
MODES = ["bm25", "dense", "hybrid"]


def is_relevant(passage: dict, relevant: list) -> bool:
    return any(passage["doc"] == doc and passage["page"] in pages for doc, pages in relevant)


def retrieval_metrics(index: HybridIndex, questions: list[dict], k: int = 10) -> dict:
    """Hit@1, Hit@5 et MRR@10 au niveau (document, page), pour chaque mode de recherche."""
    table = {}
    for mode in MODES:
        hit1, hit5, rr, doc1 = [], [], [], []
        for q in questions:
            results = index.search(q["question"], k=k, mode=mode)
            flags = [is_relevant(p, q["pertinents"]) for p in results]
            first = next((i for i, f in enumerate(flags) if f), None)
            hit1.append(bool(flags[:1] and flags[0]))
            hit5.append(any(flags[:5]))
            rr.append(0 if first is None else 1 / (first + 1))
            doc1.append(bool(results) and results[0]["doc"] in {d for d, _ in q["pertinents"]})
        table[mode] = {"Hit@1": np.mean(hit1), "Hit@5": np.mean(hit5),
                       "MRR@10": np.mean(rr), "Bon document @1": np.mean(doc1)}
    return table


def threshold_analysis(index: HybridIndex, inside: list[str], outside: list[str]) -> dict:
    """Score cosinus du meilleur passage pour les questions dans / hors périmètre."""
    best = lambda q: index.dense(q, 1)[0][1]
    s_in, s_out = [best(q) for q in inside], [best(q) for q in outside]
    rows = []
    for t in np.arange(0.78, 0.875, 0.01):
        rows.append({"seuil": round(float(t), 2),
                     "hors périmètre bloquées": float(np.mean([s < t for s in s_out])),
                     "dans périmètre bloquées à tort": float(np.mean([s < t for s in s_in]))})
    return {"scores_dans": s_in, "scores_hors": s_out, "seuils": rows}


def run_generation(index: HybridIndex, inside: list[str], outside: list[str]) -> list[dict]:
    from src.rag import answer
    rows = []
    for kind, qs in (("dans", inside), ("hors", outside)):
        for q in qs:
            t0 = time.time()
            r = answer(index, q)
            rows.append({"type": kind, "question": q, "reponse": r["answer"],
                         "refus": r["out_of_scope"], "meilleur_score": round(r["best_score"], 3),
                         "citations": bool(re.search(r"\[\d+\]", r["answer"])),
                         "sources": [f"{p['doc']} p.{p['page']}" for p in r["passages"]],
                         "duree_s": round(time.time() - t0, 2)})
            print(f"[{kind}] {q[:60]} -> refus={r['out_of_scope']} ({rows[-1]['duree_s']} s)")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation", action="store_true")
    args = parser.parse_args()

    data = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))
    inside, outside = data["dans_perimetre"], data["hors_perimetre"]
    index = HybridIndex.load_or_build()

    metrics = retrieval_metrics(index, inside)
    lines = ["# Résultats de la recherche", "",
             f"{len(inside)} questions, {len(index.chunks)} passages, modèle {config.EMBEDDING_MODEL}", "",
             "| Mode | Hit@1 | Hit@5 | MRR@10 | Bon document @1 |", "|---|---|---|---|---|"]
    for mode, m in metrics.items():
        lines.append(f"| {mode} | {m['Hit@1']:.2f} | {m['Hit@5']:.2f} | {m['MRR@10']:.2f} | {m['Bon document @1']:.2f} |")

    th = threshold_analysis(index, [q["question"] for q in inside], outside)
    lines += ["", "## Seuil hors périmètre (cosinus du meilleur passage)", "",
              f"Dans le périmètre : min {min(th['scores_dans']):.3f}, moyenne {np.mean(th['scores_dans']):.3f}",
              f"Hors périmètre : max {max(th['scores_hors']):.3f}, moyenne {np.mean(th['scores_hors']):.3f}", "",
              "| Seuil | Hors périmètre bloquées | Dans le périmètre bloquées à tort |", "|---|---|---|"]
    for r in th["seuils"]:
        lines.append(f"| {r['seuil']:.2f} | {r['hors périmètre bloquées']:.0%} | {r['dans périmètre bloquées à tort']:.0%} |")
    (EVAL_DIR / "resultats_recherche.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    if args.generation:
        rows = run_generation(index, [q["question"] for q in inside], outside)
        (EVAL_DIR / "resultats_generation.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        ins = [r for r in rows if r["type"] == "dans"]
        outs = [r for r in rows if r["type"] == "hors"]
        print(f"\nRéponses dans le périmètre avec citation : {np.mean([r['citations'] for r in ins]):.0%}")
        print(f"Refus à tort (dans le périmètre) : {np.mean([r['refus'] for r in ins]):.0%}")
        print(f"Refus corrects (hors périmètre) : {np.mean([r['refus'] for r in outs]):.0%}")
        print(f"Durée moyenne par question : {np.mean([r['duree_s'] for r in rows]):.1f} s")


if __name__ == "__main__":
    main()
