import gensim.downloader as api
import numpy as np


class Word2VecEmbedder:
    def __init__(self):
        print("  Loading Word2Vec pretrained model (word2vec-google-news-300)...")
        print("  Trained on: Google News | 100B tokens | 3M vocab | 300 dims\n")
        self.model = api.load('word2vec-google-news-300')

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
    embedder = Word2VecEmbedder()

    print("=" * 65)
    print("  WORD2VEC EMBEDDINGS")
    print("  Model : word2vec-google-news-300  (pretrained)")
    print("  Dims  : 300")
    print("=" * 65)
    print(f"\n  Sentence: {sentence}\n")

    embeddings = embedder.embed_sentence(sentence)

    for token, vector in embeddings.items():
        if vector is not None:
            print(f"  {token:<12} : {np.round(vector[:6], 3)}...  (first 6 of 300 dims)")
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

    print("=" * 65)