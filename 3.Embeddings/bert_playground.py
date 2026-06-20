import torch
import numpy as np
from transformers import BertTokenizer, BertModel


class BERTEmbedder:
    def __init__(self):
        print("  Loading BERT model (bert-base-uncased)...")
        print("  Trained on: BooksCorpus + Wikipedia | 110M params | 768 dims\n")
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.model = BertModel.from_pretrained('bert-base-uncased')
        self.model.eval()

    def embed_sentence(self, sentence):
        inputs = self.tokenizer(sentence, return_tensors='pt')
        tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        with torch.no_grad():
            outputs = self.model(**inputs)
        embeddings = outputs.last_hidden_state[0]
        return tokens, embeddings

    def get_word_vector(self, sentence, word):
        tokens, embeddings = self.embed_sentence(sentence)
        for i, token in enumerate(tokens):
            if token == word.lower():
                return embeddings[i].numpy()
        return None

    def cosine_similarity(self, a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


if __name__ == "__main__":

    sentence = "We are exploring vectors and embeddings to understand language"
    bert = BERTEmbedder()

    print("=" * 65)
    print("  BERT EMBEDDINGS")
    print("  Model : bert-base-uncased  (pretrained)")
    print("  Dims  : 768  (contextual)")
    print("=" * 65)
    print(f"\n  Sentence: {sentence}\n")

    tokens, embeddings = bert.embed_sentence(sentence)

    for token, vec in zip(tokens, embeddings):
        print(f"  {token:<15} : {np.round(vec.numpy()[:6], 3)}...  (first 6 of 768 dims)")

    print("\n" + "=" * 65)
    print("  COSINE SIMILARITY (BERT contextual embeddings)")
    print("=" * 65)

    pairs = [
        ("vectors",    "embeddings"),
        ("vectors",    "language"),
        ("embeddings", "language"),
        ("exploring",  "understand"),
    ]

    for w1, w2 in pairs:
        v1 = bert.get_word_vector(sentence, w1)
        v2 = bert.get_word_vector(sentence, w2)
        if v1 is not None and v2 is not None:
            sim = bert.cosine_similarity(v1, v2)
            print(f"  {w1:<12} vs {w2:<12} : {sim:.4f}")

    print("\n" + "=" * 65)
    print("  THE BERT MOMENT -- Same Word, Different Context")
    print("=" * 65)

    sentence_nlp     = "We are exploring vectors and embeddings to understand language"
    sentence_finance = "Embeddings in financial models help forecast market trends"

    vec_nlp     = bert.get_word_vector(sentence_nlp,     "embeddings")
    vec_finance = bert.get_word_vector(sentence_finance,  "embeddings")

    if vec_nlp is not None and vec_finance is not None:
        sim = bert.cosine_similarity(vec_nlp, vec_finance)
        print(f"\n  Sentence 1 : {sentence_nlp}")
        print(f"  Sentence 2 : {sentence_finance}")
        print(f"\n  Word       : 'embeddings'")
        print(f"  Vector 1   : {np.round(vec_nlp[:6], 3)}...")
        print(f"  Vector 2   : {np.round(vec_finance[:6], 3)}...")
        print(f"\n  Similarity : {sim:.4f}")
        print(f"\n  Same word -- different context -- different vector.")
        print(f"  This is what static embeddings (Word2Vec, GloVe) cannot do.")

    print("\n" + "=" * 65)
    print("  WORD2VEC / GLOVE vs BERT -- THE KEY DIFFERENCE")
    print("=" * 65)
    print("  Word2Vec / GloVe : one fixed vector per word -- forever")
    print("  BERT             : vector changes with every sentence")
    print()
    print("  'bank' in 'river bank'    -- BERT gives vector A")
    print("  'bank' in 'bank account'  -- BERT gives vector B")
    print("  Word2Vec gives the same vector for both. Always.")
    print("=" * 65)