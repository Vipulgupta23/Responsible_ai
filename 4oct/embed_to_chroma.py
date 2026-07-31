import json
import chromadb
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# ---- Load JSON ----
with open("lung_cancer_fixed.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# ---- Flatten JSON ----
def extract_text(obj, path=""):
    texts = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            new_path = f"{path}/{k}" if path else k
            texts.extend(extract_text(v, new_path))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            new_path = f"{path}[{i}]"
            texts.extend(extract_text(v, new_path))
    elif isinstance(obj, str) and obj.strip():
        texts.append((path, obj))
    return texts

all_texts = extract_text(data["Sections"])
print(f"Extracted {len(all_texts)} text chunks")

# ---- Embedding Model (BGE-base) ----
model = SentenceTransformer("BAAI/bge-base-en-v1.5")

# ---- Initialize Chroma ----
client = chromadb.Client()
collection_name = "lung_cancer_study"

# Clear old collection if exists
try:
    client.delete_collection(collection_name)
except:
    pass

collection = client.create_collection(collection_name)

# ---- Store in Chroma ----
for i, (path, text) in enumerate(all_texts):
    embedding = model.encode([text])[0].tolist()
    collection.add(
        documents=[text],
        ids=[f"chunk_{i}"],
        embeddings=[embedding],
        metadatas=[{
            "source": path.split("/")[0],
            "path": path
        }]
    )

print("All text stored in Chroma")

# ---- Summarization Model ----
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

# ---- Query + Answer Function ----
def ask_question(query, top_k=5):
    query_embedding = model.encode([query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)

    retrieved_texts = results["documents"][0]
    combined_context = " ".join(retrieved_texts)

    print(f"\nQuery: {query}")
    print(f"Retrieved {len(retrieved_texts)} relevant chunks\n")

    # Truncate context to avoid model input length errors (BART max is 1024 tokens, use 1024 characters as a safe proxy)
    max_input_length = 1024
    truncated_context = combined_context[:max_input_length]
    summary = summarizer(truncated_context, max_length=200, min_length=60, do_sample=False)[0]["summary_text"]
    print("Answer Summary:\n", summary)

    print("\nContext Sources:")
    for meta in results["metadatas"][0]:
        print(f" - Section: {meta['source']} | Path: {meta['path']}")

# ---- Example Questions ----
ask_question("What are the main symptoms of lung cancer?")
ask_question("Which machine learning models were used for detection?")
ask_question("What is the dataset used in the study?")