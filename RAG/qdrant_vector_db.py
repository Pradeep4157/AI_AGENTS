import os
from groq import Groq
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


client = QdrantClient(
    url = QDRANT_URL,
    api_key = QDRANT_API_KEY
)

print("Connected to Qdrant Cloud")


COLLECTION_NAME = "knowledge"
EMBEDDING_SIZE = 384

if client.collection_exists(COLLECTION_NAME):
    print(f"Deleting existing collection: {COLLECTION_NAME}")
    client.delete_collection(COLLECTION_NAME)

client.create_collection(
    collection_name = COLLECTION_NAME,
    vectors_config = VectorParams(
        size = EMBEDDING_SIZE,
        distance = Distance.Cosine
    )
)

print(f"Created Collection : {COLLECTION_NAME}")
print(f"Vector Size : {EMBEDDING_SIZE}")
print(f"Distance : COSINE")

with open("knowledge.txt", "r", encoding="utf-8") as f:
    documents = [
        line.strip()
        for line in f
        if line.strip() 
    ]
print(f"Loaded {len(documents)} documents")

print("Loading Embedding model...")

model = SentenceTransformer("all-MiniLM-L6-V2")

print("Embedding Model ready!")

embeddings = model.encode(documents)

print(f"Generated {len(embeddings)} embeddings")
print(f"Embedding Size: {len(embeddings[0])}")

# Now we will create array of points which are going to be stored 
# in qdrant 

points = []

for i, embedding in enumerate(embeddings):
    point = PointStruct(
        idx = i + 1,
        vector = embedding.toList(),
        payload = {
            "text" : documents[i]
        }
    )
    points.append(point)

# Uploading data to Qdrant. Upsert means upload + if some point with
# this id, then insert in db.

client.upsert(
    collection_name = COLLECTION_NAME,
    points = points
)

print(f"Uploaded {len(points)} documents to Qdrant!")

# Getting top related items to some given query..

# def search(query, top_k = 3):

