"""
GraphRAG mini demo:
- Tiny KG (in-memory)
- Keyword retrieval
- Embedding-based retrieval (sentence-transformers)
- Simple RAG generation using HuggingFace text2text pipeline (Flan-T5)
- Small demo Q&A and a 2-hop example
"""

import json
import networkx as nx
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Tuple

# -----------------------
# 1) Tiny knowledge graph (list of triples)
# -----------------------
TRIPLES = [
    ("Iron Man", "created_by", "Stan Lee"),
    ("Iron Man", "first_appeared", "1963"),
    ("Spider-Man", "created_by", "Stan Lee"),
    ("Spider-Man", "first_appeared", "1962"),
    ("Stan Lee", "occupation", "Comic book writer"),
    ("Stan Lee", "born_in", "New York"),
    ("Marvel", "publishes", "Iron Man"),
    ("Marvel", "publishes", "Spider-Man"),
    ("Thor", "created_by", "Stan Lee"),
    ("Thor", "first_appeared", "1962"),
    ("Loki", "related_to", "Thor"),
    ("Loki", "first_appeared", "1962"),
    ("Captain America", "created_by", "Joe Simon & Jack Kirby"),
    ("Captain America", "first_appeared", "1941"),
    # Add a few relations that allow multi-hop
    ("Iron Man", "allied_with", "Spider-Man"),
    ("Spider-Man", "enemy_of", "Green Goblin"),
    ("Green Goblin", "first_appeared", "1964"),
]

# -----------------------
# 2) Build NetworkX graph (for multi-hop / visualization)
# -----------------------
def build_graph(triples):
    G = nx.MultiDiGraph()
    for s, p, o in triples:
        G.add_node(s)
        G.add_node(o)
        G.add_edge(s, o, predicate=p)
    return G

G = build_graph(TRIPLES)

# -----------------------
# 3) Simple keyword retriever
# -----------------------
def keyword_retrieve(question: str, triples: List[Tuple[str,str,str]], top_k=5):
    q = question.lower()
    scored = []
    for (s,p,o) in triples:
        text = f"{s} {p} {o}".lower()
        score = 0
        for tok in q.split():
            if tok in text:
                score += 1
        if score > 0:
            scored.append(((s,p,o), score))
    scored.sort(key=lambda x: -x[1])
    return [t for t,sc in scored[:top_k]]

# -----------------------
# 4) Embedding-based retriever (SentenceTransformer)
# -----------------------
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # small + fast

class EmbeddingRetriever:
    def __init__(self, triples: List[Tuple[str,str,str]], model_name=EMBED_MODEL_NAME):
        self.model = SentenceTransformer(model_name)
        # Build a passage for each triple
        self.passages = [f"{s} | {p} | {o}" for s,p,o in triples]
        self.triples = triples
        self.embs = self.model.encode(self.passages, convert_to_numpy=True, show_progress_bar=True)
    def retrieve(self, question: str, top_k=5):
        q_emb = self.model.encode([question], convert_to_numpy=True)
        sims = cosine_similarity(q_emb, self.embs)[0]
        idx = np.argsort(-sims)[:top_k]
        results = [(self.triples[i], float(sims[i]), self.passages[i]) for i in idx]
        return results

# -----------------------
# 5) Generator (RAG fusion) using Flan-T5 small
# -----------------------
GEN_MODEL = "google/flan-t5-small"  # change if you want a larger model

def build_prompt(question: str, facts: List[str]) -> str:
    facts_text = "\n".join(f"- {f}" for f in facts)
    prompt = (
        f"Answer the question using ONLY the facts below. If the facts don't contain an answer, say 'I don't know.'\n\n"
        f"Facts:\n{facts_text}\n\nQuestion: {question}\nAnswer:"
    )
    return prompt

def generate_answer(prompt: str, model_name=GEN_MODEL, max_new_tokens=128):
    gen = pipeline("text2text-generation", model=model_name, device=-1)
    out = gen(prompt, max_new_tokens=max_new_tokens, do_sample=False)[0]["generated_text"].strip()
    return out


# -----------------------
# 6) Demo function that ties it together
# -----------------------
def answer_question(question: str, retriever: EmbeddingRetriever, top_k=5):
    # 1) embedding retrieval
    emb_results = retriever.retrieve(question, top_k=top_k)
    facts = [r[2] for r in emb_results]  # passage strings
    # 2) also include keyword retrieved facts as a backup/augmentation
    kw = keyword_retrieve(question, TRIPLES, top_k=top_k)
    kw_passages = [f"{s} | {p} | {o}" for s,p,o in kw]
    # merge, keeping order and unique
    merged = []
    for f in facts + kw_passages:
        if f not in merged:
            merged.append(f)
    prompt = build_prompt(question, merged[:top_k])
    answer = generate_answer(prompt)
    return {
        "question": question,
        "retrieved": merged[:top_k],
        "prompt": prompt,
        "answer": answer
    }

# -----------------------
# 7) Small utility to demonstrate 2-hop reasoning (graph traversal)
# -----------------------
def two_hop_find(start_entity: str):
    results = []

    # 1-hop neighbors
    for mid in G.successors(start_entity):
        # edges start_entity -> mid
        edges1 = G.get_edge_data(start_entity, mid)
        if edges1 is None:
            continue
        preds1 = [edata.get("predicate", "") for edata in edges1.values()]

        # 2-hop neighbors
        for end in G.successors(mid):
            edges2 = G.get_edge_data(mid, end)
            if edges2 is None:
                continue
            preds2 = [edata.get("predicate", "") for edata in edges2.values()]

            results.append(
                (
                    (start_entity, preds1, mid),
                    (mid, preds2, end),
                )
            )

    return results


# -----------------------
# 8) Run a small demo
# -----------------------
if __name__ == "__main__":
    retriever = EmbeddingRetriever(TRIPLES)
    demo_questions = [
        "Who created Iron Man?",
        "When did Spider-Man first appear?",
        "Who publishes Iron Man?",
        "Who created superheroes appearing in 1962?",  # multi-hop: requires combining first_appeared and created_by facts
        "Who is allied with Iron Man?"
    ]
    for q in demo_questions:
        print("\n=== QUESTION ===")
        print(q)
        res = answer_question(q, retriever, top_k=5)
        print("\nRetrieved facts:")
        for f in res["retrieved"]:
            print(" ", f)
        print("\nGenerated answer:")
        print(" ", res["answer"])

    # show a 2-hop example from "Iron Man"
    print("\n=== 2-HOP PATHS FROM 'Iron Man' ===")
    paths = two_hop_find("Iron Man")
    if paths:
        for (s,preds1,m1),(m1b,preds2,m2) in paths:
            print(f"{s} -[{preds1}]-> {m1} -[{preds2}]-> {m2}")
    else:
        print("No 2-hop paths found from Iron Man in this tiny KG.")

from pyvis.network import Network

#-----------------------------------
   # 9. graph highlighter
#____________________________________

def visualize_retrieved_facts(triples, retrieved_facts, filename="graph.html"):
    from pyvis.network import Network

    net = Network(height="650px", width="100%", directed=True)
    net.barnes_hut()

    retrieved_set = set(retrieved_facts)

    for (s,p,o) in triples:
        t_str = f"{s} | {p} | {o}"

        if t_str in retrieved_set:
            color = "red"
            width = 4
        else:
            color = "gray"
            width = 1

        net.add_node(s, label=s)
        net.add_node(o, label=o)
        net.add_edge(s, o, label=p, color=color, width=width)

    # IMPORTANT FIX
    net.show(filename, notebook=False)

result = answer_question("When did Spider-Man first appear?", retriever)
#visualize_retrieved_facts(TRIPLES, result["retrieved"], filename="ironman_graph.html")

def visualize_answer_fact(triples, answer_text, filename="graph.html"):
    """
    Highlights ONLY the triple that corresponds to the model's final answer.
    """
    from pyvis.network import Network

    net = Network(height="650px", width="100%", directed=True)
    net.barnes_hut()

    # Normalize answer string
    ans = answer_text.lower().strip()

    answer_triple = None

    # Find the triple containing the answer
    for (s,p,o) in triples:
        if ans in o.lower() or ans in s.lower():
            answer_triple = (s,p,o)
            break

    for (s,p,o) in triples:
        if (s,p,o) == answer_triple:
            color = "red"
            width = 4
        else:
            color = "gray"
            width = 1

        net.add_node(s, label=s)
        net.add_node(o, label=o)
        net.add_edge(s, o, label=p, color=color, width=width)

    net.show(filename, notebook=False)



visualize_answer_fact(TRIPLES, result["answer"], filename="graph.html")
