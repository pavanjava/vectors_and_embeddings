import numpy as np
from transformers import BertModel, BertTokenizer


class PositionalEncodingDemo:

    def __init__(self, sentence):
        self.sentence = sentence
        self.tokens = sentence.lower().split()
        self.seq_len = len(self.tokens)

    # ── Method 1: Sinusoidal Positional Encoding ──────────────────────────
    def sinusoidal_encoding(self):
        d_model = 8  # small dimension for readability

        # Create position x dimension matrix
        pe = np.zeros((self.seq_len, d_model))

        for pos in range(self.seq_len):
            for i in range(0, d_model, 2):
                pe[pos, i]     = np.sin(pos / (10000 ** (i / d_model)))
                pe[pos, i + 1] = np.cos(pos / (10000 ** (i / d_model)))

        print("=" * 65)
        print("  METHOD 1 — Sinusoidal Positional Encoding")
        print("  Formula: sin/cos waves at increasing frequencies")
        print("  Fixed — not learned — works beyond training length")
        print("=" * 65)
        print(f"\n  Sentence : {self.sentence}\n")

        for idx, token in enumerate(self.tokens):
            print(f"  pos {idx:<2} [{token:<12}] : {np.round(pe[idx], 3)}")

        print("\n  Observation:")
        print("  Every position gets a UNIQUE wave pattern.")
        print("  No two rows are identical — position is unambiguous.")
        print("=" * 65)

    # ── Method 2: Learned Positional Embeddings (BERT) ───────────────────
    def learned_positional_embeddings(self):
        print("\n" + "=" * 65)
        print("  METHOD 2 — Learned Positional Embeddings (BERT)")
        print("  Each position has a trainable vector updated during training")
        print("  Used by: BERT, GPT-2")
        print("=" * 65)
        print(f"\n  Sentence : {self.sentence}\n")

        tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        model = BertModel.from_pretrained('bert-base-uncased')
        model.eval()

        # Extract the positional embedding table directly
        pos_embeddings = model.embeddings.position_embeddings.weight.detach()

        for idx, token in enumerate(self.tokens):
            vec = pos_embeddings[idx].numpy()
            print(f"  pos {idx:<2} [{token:<12}] : {np.round(vec[:6], 3)}...  (first 6 of 768 dims)")

        # Show two positions are different
        sim_0_1 = np.dot(pos_embeddings[0].numpy(), pos_embeddings[1].numpy()) / (
                np.linalg.norm(pos_embeddings[0].numpy()) * np.linalg.norm(pos_embeddings[1].numpy()))
        sim_0_5 = np.dot(pos_embeddings[0].numpy(), pos_embeddings[5].numpy()) / (
                np.linalg.norm(pos_embeddings[0].numpy()) * np.linalg.norm(pos_embeddings[5].numpy()))

        print(f"\n  Similarity pos 0 vs pos 1 : {sim_0_1:.4f}  <-- adjacent positions")
        print(f"  Similarity pos 0 vs pos 5 : {sim_0_5:.4f}  <-- distant positions")
        print("\n  Observation:")
        print("  Each position has a unique learned vector.")
        print("  Adjacent positions are more similar than distant ones.")
        print("  These vectors were learned entirely from training data.")
        print("=" * 65)

    # ── Method 3: RoPE — Rotary Position Embedding ───────────────────────
    def rope_encoding(self):
        d_model = 8  # small dimension for readability

        print("\n" + "=" * 65)
        print("  METHOD 3 — RoPE (Rotary Position Embedding)")
        print("  Encodes position as a ROTATION in complex space")
        print("  Used by: LLaMA, Mistral, Gemma, Qwen")
        print("=" * 65)
        print(f"\n  Sentence : {self.sentence}\n")

        # Compute rotation angles per position per dimension pair
        print("  Rotation angles per position (radians):\n")
        print(f"  {'Token':<14} {'pos':>4}  ", end="")
        for i in range(0, d_model, 2):
            print(f"  dim{i}/{i+1}  ", end="")
        print()
        print("  " + "-" * 60)

        angles = np.zeros((self.seq_len, d_model // 2))

        for pos in range(self.seq_len):
            for i in range(d_model // 2):
                theta = pos / (10000 ** (2 * i / d_model))
                angles[pos, i] = theta

        for idx, token in enumerate(self.tokens):
            print(f"  {token:<14} {idx:>4}  ", end="")
            for angle in angles[idx]:
                print(f"  {angle:>6.3f}  ", end="")
            print()

        print("\n  How RoPE encodes relative position:\n")
        pairs = [(0, 1), (0, 5), (2, 4)]
        for p1, p2 in pairs:
            relative = angles[p2] - angles[p1]
            t1 = self.tokens[p1] if p1 < len(self.tokens) else f"pos{p1}"
            t2 = self.tokens[p2] if p2 < len(self.tokens) else f"pos{p2}"
            print(f"  pos {p1} ({t1:<12}) vs pos {p2} ({t2:<12})")
            print(f"  Relative rotation : {np.round(relative, 3)}")
            print()

        print("  Observation:")
        print("  Rotation angle grows with position index.")
        print("  The DIFFERENCE in angles encodes relative distance.")
        print("  Token at pos 5 attending pos 2 knows the gap is 3")
        print("  directly from the rotation difference — no lookup needed.")
        print("  This is why RoPE generalises to longer contexts.")
        print("=" * 65)


# ── Main ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    sentence = "We are exploring vectors and embeddings to understand language"

    print("\n" + "=" * 65)
    print("  POSITIONAL ENCODING DEMO")
    print(f"  Sentence: {sentence}")
    print("=" * 65)

    demo = PositionalEncodingDemo(sentence)

    demo.sinusoidal_encoding()
    demo.learned_positional_embeddings()
    demo.rope_encoding()
