import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue, PayloadSchemaType, MatchAny
from sentence_transformers import SentenceTransformer
from groq import Groq
import json

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")


# Connecting to Qdrant.. 

client = QdrantClient(
    url = QDRANT_URL,
    api_key = QDRANT_API_KEY
)

print("Connected to Qdrant")


COLLECTION_NAME = "knowledge-filter"
EMBEDDING_SIZE = 384

if client.collection_exists(COLLECTION_NAME):
    print(f"Deleting existing Collection : {COLLECTION_NAME}")
    client.delete_collection(COLLECTION_NAME)

# Creating the collection. 

client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config= VectorParams(
        size=EMBEDDING_SIZE,
        distance=Distance.COSINE
    )
)

print(f"Created Collection : {COLLECTION_NAME}")
print(f"Embedding SIZE : {EMBEDDING_SIZE}")
print("Distance : Cosine")

client.create_payload_index(
    collection_name = COLLECTION_NAME,
    field_name = "category",
    field_schema=PayloadSchemaType.KEYWORD
)


# Loading the Knowledge base in an array.


with open("knowledge.json", "r", encoding="utf-8") as f:
    documents = json.load(f)

print("Loading Embedding Model")

model = SentenceTransformer("all-MiniLM-L6-V2")

print("Embedding Model ready")

texts = []
for document in documents:
    texts.append(document["text"])

embeddings = model.encode(texts)

print(f"Generated {len(embeddings)} Embeddings")
print(f"Embedding size : {len(embeddings[0])}")

# Creating Qdrant Points..

points = []

for i, embedding in enumerate(embeddings):
    point = PointStruct(
        id = i + 1,
        vector=embedding.tolist(),
        payload=documents[i]
    )
    points.append(point)

# Uploding these points to collection on Qdrant.. 

client.upsert(
    collection_name = COLLECTION_NAME,
    points = points
)


print(f"Uploaded {len(points)} documents to Qdrant")

def search(query, top_k = 3):
    query_vector = model.encode(query).tolist()
    # getting top k similar points from qdrant..
    results = client.query_points(
        collection_name = COLLECTION_NAME,
        query = query_vector,
        limit = top_k,
        with_payload = True
    ).points
    return results 

def search_with_filter(query, query_filter = None, top_k = 3):
    query_vector = model.encode(query).tolist()
    results = client.query_points(
        collection_name = COLLECTION_NAME,
        query = query_vector,
        limit = top_k,
        with_payload = True,
        query_filter = query_filter
    ).points
    return results

reimbursement_filter = Filter(
    must = [
        FieldCondition(
            key = "category",
            match = MatchValue(value = "reimbursement")
        )
    ]

)

query = "How many vacations do I get?"

results = search_with_filter(query, reimbursement_filter, top_k = 3)

print(f"\n Search Results:")

for result in results:
    print(f"Score : {result.score:.3f}")
    print(result.payload["text"])
    print()

groq_client = Groq(
    api_key = GROQ_API_KEY
)

def ask_llm(question, context):
    prompt = f"""

    Answer the question only using the information below. 

    Question = {question}

    Context = {context}

    If you dont know answer on the basis of given context, just say i can't answer with the given context.

"""

    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages = [
            {
                "role" : "user",
                "content" : prompt
            }

        ]
    )
    return response.choices[0].message.content

question = "How many vacations do i get?"

results = search(question, top_k = 3)

context = ""

for result in results:
    context += result.payload["text"]

answer = ask_llm(question, context)

print("\n Final Answer is:")

print(answer)

