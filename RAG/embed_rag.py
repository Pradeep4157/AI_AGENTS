import os
from pathlib import Path
from groq import Groq
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-V2")

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
# text = "Pradeep"

# embedding = model.encode(text)

# print(embedding.shape)
# print(embedding[:10])


text_1 = "There are 24 paid leaves"
text_2 = "There are 24 vacation days"

e1 = model.encode(text_1)
e2 = model.encode(text_2)

print(cosine_similarity(e1, e2))
