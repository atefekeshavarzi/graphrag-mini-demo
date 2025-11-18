# GraphRAG Mini Project

A minimal, GraphRAG prototype demonstrating:
- 🧠 Small custom knowledge graph (KG)
- 🔍 Hybrid retrieval (keyword + embeddings)
- 🤖 RAG-style answer generation using Flan-T5
- 🔗 Multi-hop graph traversal via NetworkX
- 🌐 Optional graph visualization with PyVis

This project is intentionally compact and easy to understand — ideal for explaining GraphRAG concepts.

## Project Structure

graphrag_demo/

├── data/                        # Optional folder for larger KGs or text corpora

├── utils/                       # Helper modules (embeddings, retrieval, graph ops)

├── graphrag_demo.py             # Main demonstration script

├── requirements.txt

└── README.md

# ✨ Features
## 🧩 Tiny Knowledge Graph
Defined directly using Python triples:

("Iron Man", "created_by", "Stan Lee")

("Spider-Man", "first_appeared", "1962")

("Marvel", "publishes", "Iron Man")

# 🎯 Hybrid Fact Retrieval
Combines:
- Keyword matching
- SentenceTransformers embedding similarity
- Configurable top-k scoring

# 🧠 RAG-Style Answering
 
 Uses google/flan-t5-base to generate final natural-language answers from retrieved facts.

# 🔗 Multi-Hop Reasoning
With NetworkX you can:
- Find neighbors
- Extract two-hop paths
- Identify relevant subgraphs
# 🎨 Interactive Visualization
PyVis creates an HTML graph where:
- Retrieved facts are highlighted
- (Optional) only the final answer triple is shown in red



# 🚀 Installation
## 1. Create & activate a virtual environment
## Mac/Linux

python3 -m venv venv
source venv/bin/activate

## Windows 

python -m venv venv
venv\Scripts\activate


## 2. Install dependencies:

pip install -r requirements.txt

# Run the demo

 python graphrag_demo.py


# 📌 Example Interactions
## Example 1 — Simple Retrieval
## Query

Who created Iron Man?

## Retrieved facts
Iron Man | created_by | Stan Lee
Spider-Man | created_by | Stan Lee

## Answer
Stan Lee.


## Example 2 — Multi-Hop Reasoning
## Query
Which characters created by Stan Lee are published by Marvel?

## Graph reasoning


Iron Man → created_by → Stan Lee


Spider-Man → created_by → Stan Lee


Marvel → publishes → Iron Man


## Answer

Spider-Man and Iron Man.


## Example 3 — Graph Visualization
Running:
 visualize_retrieved_facts(TRIPLES, retrieved_facts)

Produces an HTML graph where:

- Standard nodes appear in default colors
- Retrieved facts appear highlighted
- Only the final answer predicate can be shown in red

# 🔧 Extending the Project
## You can expand functionality by:

- Adding a larger triple set
- Integrating text ingestion & knowledge extraction
- Switching to larger models (Llama-3, Qwen, Mistral)
- Visualizing results in D3.js or Neo4j Bloom
- Turning this into a Streamlit app



# 📜 License
MIT License — free for personal, research, and commercial use

