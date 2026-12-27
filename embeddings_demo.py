# embeddings_demo.py
# No API key needed. This proves the one idea the whole project rests on:
# a computer can turn a sentence into a list of numbers, and sentences with
# similar meaning end up with similar numbers.
#
# Run:  python embeddings_demo.py
# The first run downloads the model (about 90 MB). Later runs are instant.

import numpy as np
from sentence_transformers import SentenceTransformer

# all-MiniLM-L6-v2 is small, free, runs on a normal laptop, and turns any text
# into 384 numbers. It is the same model build_index.py uses, so what you learn
# here is literally what happens in the real app.
MODEL_NAME = "all-MiniLM-L6-v2"

# A tiny document. Chosen so the answer is obvious to you but invisible to a
# keyword search: the word "deposit" never appears in the question below.
sentences = [
    "The security deposit is refunded within thirty days of moving out.",
    "Tenants must give two months written notice before leaving.",
    "Pets are not allowed in the building without written permission.",
    "Rent is due on the first day of every month.",
]

question = "When do I get my money back after I leave?"

model = SentenceTransformer(MODEL_NAME)

# encode() is the whole trick: text in, one vector out per text.
sentence_vectors = model.encode(sentences)
question_vector = model.encode(question)


def cosine(a, b):
    """Cosine similarity: the cosine of the angle between two vectors.

    1.0 means same direction (same meaning), 0 means unrelated.
    We divide by the vector lengths so that long sentences are not scored
    higher than short ones just because their numbers are bigger.
    """
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


scores = [cosine(question_vector, v) for v in sentence_vectors]

for sentence, score in zip(sentences, scores):
    print(f"{score:.3f}  {sentence}")

best = int(np.argmax(scores))
print()
print(f"Closest match ({scores[best]:.3f}): {sentences[best]}")
print()
print("That number is the score. In the real app the top 5 scores get sent to")
print("the LLM as the only material it is allowed to answer from.")
