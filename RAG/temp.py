import os 
from dotenv import load_dotenv
from groq import Groq 
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

client = QdrantClient(
    url = QDRANT_URL,
    api_key = QDRANT_API_KEY
)

COLLECTION_NAME = "KNOWLEDGE"
EMBEDDING_SIZE = 384

# First we will clear if there is any collection with our collection name

if client.collection_exists(COLLECTION_NAME):
    print(f"Deleting collection {COLLECTION_NAME}")
    client.delete_collection(COLLECTION_NAME)

# now we will create any empty collection...

client.create_collection(
    collection_name = COLLECTION_NAME,
    vectors_config = VectorParams(
        size = EMBEDDING_SIZE,
        Distance = Distance.COSINE
    )
)


model = SentenceTransformer("all-MiniLM-L6-V2")

print("Extracting text from documents.txt")

with open("knowledge.txt", "r", "utf-8") as f:
    documents = []
    for line in f:
        if line.strip():
            documents.append(line.strip())

print("Starting to generate embeddings of knowledge base")

embeddings = model.encode(documents)

points = []

for i, embedding in enumerate(embeddings):
    points.append(
        id = i + 1,
        vector = embedding.tolist(),
        payload = {
            "text" : documents[i]
        }
    )

client.upsert(
    collection_name = COLLECTION_NAME,
    points = points
)

print(f"Uploaded {len(points)} to qdrant db")

def search(query, top_k = 3):
    query_vector = model.encode(query).tolist()
    results = client.query_points(
        collection_name = COLLECTION_NAME,
        query = query_vector,
        limit = top_k,
        with_payload = True,
    ).points
    return results


query = "How many vacations do i get?"

results = query(query, top_k = 3)

print("\n Search Results:")

for result in results:
    print(f"Score : {result.score}")
    print(result.payload["text"])
    print()

groq_client = Groq(
    api_key = GROQ_API_KEY
)

def ask_llm(query, context):
    prompt = f"""
    Hey this is the question : 

    {query}

    You need to answer this question using this context only, just say i dont know if you can't answer the  

    question using the given context. 

    context : {context}
"""

    
    response = groq_client.chat.completions.create(
        model = "openai/gpt-oss-20b",
        messages = [
            {
                "role" : "user",
                "content" : prompt
            },
        ]
    )
    return response.choices[0].message.content


question = "How many vacations do i get?"

results = search(question, top_k = 3)

context = ""
for result in results:
    context += (results.payload["text"]) + "\n"

answer = ask_llm(question, context)

print(answer)