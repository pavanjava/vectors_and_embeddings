# Vectors, Embeddings & Language

A hands-on course covering the full NLP representation stack — from raw text tokenization
through dense embeddings and positional encoding — with runnable Python playgrounds at each stage.

---

## Course Structure

```
1.Tokens/                   Tokenization (BPE & SentencePiece)
2.Vectors/                  Vector fundamentals & one-hot encoding
3.Embeddings/               Word2Vec · GloVe · BERT embeddings
4.PositionalEncoding/       Sinusoidal · Learned (BERT) · RoPE
External_Dense_Embeddings/  HuggingFace & Ollama embedding APIs
extras/                     Draw.io architecture diagrams
```

---

## Modules

### 1. Tokens — `1.Tokens/`

How raw text becomes the atomic units a language model sees.

| File | What it demonstrates |
|---|---|
| [`bpe_tokenizer_playground.py`](1.Tokens/bpe_tokenizer_playground.py) | BPE tokenization via `tiktoken` (cl100k\_base / GPT-4, 100k vocab) |
| [`sentencepiece_tokenizer_playground.py`](1.Tokens/sentencepiece_tokenizer_playground.py) | SentencePiece via `xlm-roberta-base` (250k vocab, 100 languages) |

Key concepts: subword tokenization, BPE merge rules, the `▁` boundary marker, multilingual handling.

See [`1.Tokens/README.md`](1.Tokens/README.md) for a detailed walkthrough with step-by-step BPE examples.

---

### 2. Vectors — `2.Vectors/`

The mathematical building blocks before learning enters the picture.

| File | What it demonstrates |
|---|---|
| [`vectors_playground.py`](2.Vectors/vectors_playground.py) | Manual 3-dim vectors, magnitude, cosine similarity from scratch |
| [`one_hot_encoding_playground.py`](2.Vectors/one_hot_encoding_playground.py) | One-hot encoding, sparsity, and why it carries zero semantic signal |

Key concepts: dot product, cosine similarity, why one-hot is a vector but not an embedding.

See [`2.Vectors/README.md`](2.Vectors/README.md) for the vector vs. embedding distinction.

---

### 3. Embeddings — `3.Embeddings/`

The full evolution from static to contextual word representations.

| File | What it demonstrates |
|---|---|
| [`word2vec_playground.py`](3.Embeddings/word2vec_playground.py) | Pretrained Google News Word2Vec (300 dims, 3M vocab, 100B tokens) |
| [`glove_playground.py`](3.Embeddings/glove_playground.py) | Pretrained GloVe Wikipedia (50 dims, global co-occurrence) |
| [`bert_playground.py`](3.Embeddings/bert_playground.py) | Contextual BERT embeddings (768 dims) — same word, different vector per sentence |

Key concepts: static vs. contextual embeddings, the `King − Man + Woman = Queen` geometry,
why BERT breaks the "one word, one vector" limitation.

See [`3.Embeddings/README.md`](3.Embeddings/README.md) for side-by-side method comparisons.

---

### 4. Positional Encoding — `4.PositionalEncoding/`

How transformers inject word-order information into position-agnostic attention.

| File | What it demonstrates |
|---|---|
| [`encodings_playground.py`](4.PositionalEncoding/encodings_playground.py) | Three encoding methods side by side on the same sentence |

Three methods demonstrated:

| Method | Used by | Key property |
|---|---|---|
| Sinusoidal | Original Transformer | Fixed, not learned; extrapolates beyond training length |
| Learned embeddings | BERT, GPT-2 | Trainable position vectors; adjacent positions are more similar |
| RoPE | LLaMA, Mistral, Gemma, Qwen | Rotates token vectors; encodes *relative* distance directly |

---

### External Dense Embeddings — `External_Dense_Embeddings/`

Calling production embedding APIs.

| File | What it demonstrates |
|---|---|
| [`huggingface_playgrouns.py`](5.External_Dense_Embeddings/huggingface_playgrouns.py) | HuggingFace Inference API for dense embeddings |
| [`ollama_playground.py`](5.External_Dense_Embeddings/ollama_playground.py) | Local Ollama embedding endpoint |

---

## Prerequisites & Setup

Python 3.12+ required. Dependencies managed with [uv](https://github.com/astral-sh/uv).

```bash
uv sync
```

Or with pip:

```bash
pip install tiktoken sentencepiece transformers torch gensim numpy scikit-learn
```

### Models downloaded at runtime

| Model | Module | Library | Size |
|---|---|---|---|
| `cl100k_base` | 1.Tokens | tiktoken | ~1 MB |
| `xlm-roberta-base` vocab | 1.Tokens | transformers | ~5 MB |
| `word2vec-google-news-300` | 3.Embeddings | gensim | ~1.6 GB |
| `glove-wiki-gigaword-50` | 3.Embeddings | gensim | ~66 MB |
| `bert-base-uncased` | 3.Embeddings, 4.PositionalEncoding | transformers | ~420 MB |

---

## Quick Start

```bash
# Tokenization
uv run python 1.Tokens/bpe_tokenizer_playground.py
uv run python 1.Tokens/sentencepiece_tokenizer_playground.py

# Vectors
uv run python 2.Vectors/vectors_playground.py
uv run python 2.Vectors/one_hot_encoding_playground.py

# Embeddings (downloads models on first run)
uv run python 3.Embeddings/word2vec_playground.py
uv run python 3.Embeddings/glove_playground.py
uv run python 3.Embeddings/bert_playground.py

# Positional Encoding
uv run python 4.PositionalEncoding/encodings_playground.py
```

---

## References

- Sennrich et al. (2016) — Neural Machine Translation of Rare Words with Subword Units (BPE)
- Kudo & Richardson (2018) — SentencePiece: A simple and language independent subword tokenizer
- Mikolov et al. (2013) — Efficient Estimation of Word Representations in Vector Space (Word2Vec)
- Pennington et al. (2014) — GloVe: Global Vectors for Word Representation
- Devlin et al. (2018) — BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding
- Su et al. (2021) — RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE)
