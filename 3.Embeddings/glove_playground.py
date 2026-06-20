import gensim.downloader as api
import numpy as np


class GloVeEmbedder:
    def __init__(self):
        print("  Loading GloVe pretrained model (glove-wiki-gigaword-50)...")
        print("  Trained on: Wikipedia 2014 + Gigaword 5 | 6B tokens | 400K vocab\n")
        self.model = api.load('glove-wiki-gigaword-50')

    def get_embedding(self, word):
        word = word.lower()
        if word in self.model:
            return self.model[word]
        return None

    def embed_sentence(self, sentence):
        tokens = sentence.lower().split()
        result = {}
        for token in tokens:
            vec = self.get_embedding(token)
            if vec is not None:
                result[token] = vec
            else:
                result[token] = None
        return result

    def cosine_similarity(self, a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


if __name__ == "__main__":

    sentence = "We are exploring vectors and embeddings to understand language"
    embedder = GloVeEmbedder()

    print("=" * 65)
    print("  GLOVE EMBEDDINGS")
    print("  Model : glove-wiki-gigaword-50  (pretrained)")
    print("  Dims  : 50")
    print("=" * 65)
    print(f"\n  Sentence: {sentence}\n")

    embeddings = embedder.embed_sentence(sentence)

    for token, vector in embeddings.items():
        if vector is not None:
            print(f"  {token:<12} : {np.round(vector[:6], 3)}...  (first 6 of 50 dims)")
        else:
            print(f"  {token:<12} : NOT IN VOCABULARY")

    print("\n" + "=" * 65)
    print("  COSINE SIMILARITY")
    print("=" * 65)

    pairs = [
        ("vectors",    "embeddings"),
        ("vectors",    "language"),
        ("embeddings", "language"),
        ("exploring",  "understand"),
    ]

    for w1, w2 in pairs:
        v1 = embeddings.get(w1)
        v2 = embeddings.get(w2)
        if v1 is not None and v2 is not None:
            sim = embedder.cosine_similarity(v1, v2)
            print(f"  {w1:<12} vs {w2:<12} : {sim:.4f}")

    print("\n" + "=" * 65)
    print("  WORD2VEC vs GLOVE -- KEY DIFFERENCE")
    print("=" * 65)
    print("  Word2Vec : trained on Google News | 100B tokens | 3M vocab | 300 dims")
    print("  GloVe    : trained on 6 billion tokens from Wikipedia")
    print()
    print("  Word2Vec vectors reflect real-world language at massive scale.")
    print("  GloVe vectors reflect real-world language at massive scale.")
    print()
    print("  Both are STATIC -- same word always gets the same vector.")
    print("  'language' in any sentence = identical 50-dim to 300-dim vector always.")
    print("=" * 65)