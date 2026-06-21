"""
pip install ollama
embedding model: nomic-embed-text-v2-moe:latest
"""
import ollama

response = ollama.embeddings(
    model="nomic-embed-text-v2-moe:latest",
    prompt="DeepLearning is Math heavy, and its fun only if you understand Math.",
)

# Access the numerical vector array
embedding = response["embedding"]
print(f"Embedding length: {len(embedding)}")
print(f"Sample values: {embedding}")
