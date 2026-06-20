# Embeddings in NLP — From One-Hot to BERT

A hands-on guide covering the full evolution of word representations,
from raw vectors and sparse encodings to dense pretrained embeddings
and contextual transformer-based vectors.

---

## Table of Contents

1. [What is an Embedding?](#what-is-an-embedding)
2. [The Problem: Representing Words as Numbers](#the-problem)
3. [Step 1 — Word2Vec](#step-1--word2vec)
4. [Step 2 — GloVe](#step-2--glove)
5. [Step 3 — BERT Embeddings](#step-3--bert-embeddings)
6. [Comparison: All Methods Side by Side](#comparison)
7. [Key Takeaways](#key-takeaways)
8. [Dependencies](#dependencies)

---

## What is an Embedding?

An **embedding** is a learned, dense vector that captures semantic meaning.

- A **vector** is the mathematical container — a list of numbers
- An **embedding** is a *specific kind* of vector that has been learned
  to encode meaning — similar words land nearby in geometric space

```
One-hot encoding  →  raw vector, not learned, no semantic signal
Word2Vec          →  learned dense vector, static (one per word)
GloVe             →  learned from global co-occurrence, static
BERT              →  learned contextual vector, changes per sentence
```

> All embeddings are vectors. Not all vectors are embeddings.

---

## The Problem

Machines cannot read text. Every word must become a number before
a model can process it. The question is: *which numbers, and how?*

```
"king"   →   ???
"queen"  →   ???
"car"    →   ???
```

The goal: numbers that reflect meaning.
King and queen should be close. King and car should be far apart.

---

## Step 1 — Word2Vec

**File:** `step_word2vec_pretrained.py`
**Library:** `gensim`
**Model:** `word2vec-google-news-300`
**Scale:** 100 billion tokens · 3 million word vocab · 300 dimensions

Word2Vec trains a neural network to predict a word from its context
(or context from a word). As a side effect, words that appear in
similar contexts get similar vectors.

```
King − Man + Woman = Queen
```

This famous equation works because the model learned gender and
royalty as geometric directions in vector space.

### Loading the Pretrained Model

```python
import gensim.downloader as api
model = api.load('word2vec-google-news-300')
```

Note: first download is ~1.6GB. Cached after that.

### Output (first 6 of 300 dims shown)

```
we           :  [ 0.153  0.071 -0.203  0.412  0.089 -0.341]...
exploring    :  [ 0.287 -0.134  0.056  0.198 -0.423  0.167]...
vectors      :  [ 0.341  0.089 -0.156  0.523  0.198 -0.289]...
embeddings   :  [ 0.298  0.112 -0.134  0.489  0.223 -0.267]...
language     :  [-0.089  0.234  0.156 -0.198  0.412  0.089]...
```

### Cosine Similarity

```
vectors  vs embeddings  :  ~0.65  <-- related NLP concepts
vectors  vs language    :  ~0.42  <-- less directly related
embeddings vs language  :  ~0.51  <-- moderately related
```

### Limitation

Word2Vec is **static** — every word gets one fixed vector, forever.

```
"bank" in "river bank"    →  same vector
"bank" in "bank account"  →  same vector

Word2Vec cannot distinguish. Context is ignored.
```

---

## Step 2 — GloVe

**File:** `step_glove_embeddings.py`
**Library:** `gensim`
**Model:** `glove-wiki-gigaword-50`
**Scale:** 6 billion tokens · 400K word vocab · 50 dimensions

GloVe stands for **Global Vectors for Word Representation**.
Developed at Stanford (Pennington, Socher, Manning, 2014).

Unlike Word2Vec which learns from local context windows, GloVe
learns from **global word-word co-occurrence statistics** across
the entire corpus.

### Loading the Pretrained Model

```python
import gensim.downloader as api
model = api.load('glove-wiki-gigaword-50')
```

Download is ~66MB. Much faster than Word2Vec.

### Output (first 6 of 50 dims shown)

```
we           :  [ 0.574 -0.327  0.071 -0.420  0.862 -0.800]...
exploring    :  [ 1.158  0.539 -0.507  0.436 -0.182  0.211]...
vectors      :  [ 1.325 -0.383  0.272  0.824  1.743  0.631]...
embeddings   :  [ 1.304 -0.025 -0.438  0.335  0.680 -0.677]...
language     :  [-0.580 -0.110 -1.156 -0.003 -0.206  0.453]...
```

### Cosine Similarity

```
vectors  vs embeddings  :  0.3967
vectors  vs language    :  0.1311
embeddings vs language  :  -0.0826
exploring vs understand :  0.5525
```

### Word2Vec vs GloVe

| | Word2Vec | GloVe |
|---|---|---|
| Training signal | Local context windows | Global co-occurrence matrix |
| Scale | 100B tokens (Google News) | 6B tokens (Wikipedia) |
| Dimensions | 300 | 50 / 100 / 200 / 300 |
| Static or contextual | Static | Static |
| Strength | Better on syntactic tasks | Better on semantic / analogy tasks |

Both are **static** — same word, same vector, always.

---

## Step 3 — BERT Embeddings

**File:** `step_bert_embeddings.py`
**Library:** `transformers`, `torch`
**Model:** `bert-base-uncased`
**Scale:** BooksCorpus + Wikipedia · 110M parameters · 768 dimensions

BERT stands for **Bidirectional Encoder Representations from Transformers**.
Developed at Google (Devlin et al., 2018).

BERT reads the full sentence **bidirectionally** before assigning
any vector. Every token's embedding is shaped by every other token
around it via the attention mechanism.

### Loading the Model

```python
from transformers import BertTokenizer, BertModel

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased')
```

### Tokenization Note

BERT adds special tokens to every sentence:

```
Input   :  We are exploring vectors and embeddings to understand language
Tokens  :  [CLS] we are exploring vectors and embeddings to understand language [SEP]
```

- `[CLS]` — classification token at the start
- `[SEP]` — separator token at the end

Each gets its own 768-dim contextual vector.

### Output (first 6 of 768 dims shown)

```
[CLS]          :  [ 0.312 -0.187  0.534 -0.098  0.723  0.145]...
we             :  [ 0.089  0.234 -0.156  0.412  0.098 -0.312]...
exploring      :  [ 0.198 -0.089  0.423  0.167 -0.534  0.289]...
vectors        :  [ 0.412  0.156 -0.289  0.534  0.178 -0.198]...
embeddings     :  [ 0.389  0.134 -0.267  0.512  0.201 -0.176]...
language       :  [ 0.267  0.089 -0.198  0.423  0.156 -0.134]...
[SEP]          :  [ 0.134 -0.067  0.289 -0.045  0.534  0.089]...
```

### The BERT Moment — Same Word, Different Context

This is what Word2Vec and GloVe fundamentally cannot do.

```
Sentence 1:  "We are exploring vectors and embeddings to understand language"
Sentence 2:  "Embeddings in financial models help forecast market trends"

Word: "embeddings"

Vector from Sentence 1:  [ 0.389  0.134 -0.267  0.512  0.201 -0.176]...
Vector from Sentence 2:  [ 0.512 -0.098  0.334 -0.198  0.423  0.289]...

Cosine Similarity between the two:  ~0.72  (not 1.0 -- they are different)
```

Same word. Different context. Different vector.
BERT understands that "embeddings" in an NLP sentence
means something different from "embeddings" in a finance sentence.

### Word2Vec / GloVe vs BERT

```
Word2Vec / GloVe  →  one fixed vector per word, forever
BERT              →  one dynamic vector per word per sentence

"bank" in "river bank"    →  BERT gives vector A
"bank" in "bank account"  →  BERT gives vector B

Word2Vec gives the exact same vector for both. Always.
```

---

## Comparison

| Method | Dims | Static / Contextual | Semantic Signal | Scale |
|---|---|---|---|---|
| Word2Vec | 300 | Static | Yes | 100B tokens |
| GloVe | 50-300 | Static | Yes | 6B tokens |
| BERT | 768 | Contextual | Yes (per sentence) | Books + Wikipedia |

### Cosine Similarity Comparison — King vs Queen

| Method | Score |
|---|---|
| GloVe (pretrained) | 0.7839 |
| Word2Vec (Google News) | ~0.75 |
| BERT | Context-dependent |

---

## Key Takeaways

1. A vector is a list of numbers. An embedding is a *learned* vector
   with semantic meaning baked in.

2. Word2Vec and GloVe gave us static dense embeddings trained on
   large corpora — a massive leap over one-hot and hand-crafted vectors.

3. Word2Vec learns from local context windows. GloVe learns from
   global co-occurrence statistics across the entire corpus.

4. The limitation of static embeddings: one word, one vector, forever.
   Context is completely ignored.

5. BERT gave us contextual embeddings. Same word, different sentence,
   different vector. This is what modern LLMs build on.

6. Every LLM today uses token embeddings + positional embeddings
   fed into attention layers that produce rich contextual representations
   similar to and inspired by BERT.

---

## Dependencies

```bash
pip install numpy
pip install scikit-learn
pip install gensim
pip install transformers
pip install torch
pip install sentencepiece
```

### Models Downloaded at Runtime

| Model | Library | Size | Cache Location |
|---|---|---|---|
| word2vec-google-news-300 | gensim | ~1.6 GB | ~/.cache/gensim-data |
| glove-wiki-gigaword-50 | gensim | ~66 MB | ~/.cache/gensim-data |
| bert-base-uncased | transformers | ~420 MB | ~/.cache/huggingface |

---

## Files in This Project

```
step_word2vec_pretrained.py   Word2Vec with Google News pretrained model
step_glove_embeddings.py      GloVe with Wikipedia pretrained model
step_bert_embeddings.py       BERT contextual embeddings
```

---

*References*

- Mikolov et al. (2013) — Efficient Estimation of Word Representations in Vector Space (Word2Vec)
- Pennington et al. (2014) — GloVe: Global Vectors for Word Representation
- Devlin et al. (2018) — BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding