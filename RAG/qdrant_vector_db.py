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
        distance = Distance.COSINE
    )
)

print(f"Created Collection : {COLLECTION_NAME}")
print(f"Vector Size : {EMBEDDING_SIZE}")
print(f"Distance : COSINE")

with open("knowledge.txt", "r", encoding = "utf-8") as f:
	documents = []
	for line in f:
		if line.strip():
			documents.append(line.strip())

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
        id = i + 1,
        vector = embedding.tolist(),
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

def search(query, top_k = 3):
    query_vector = model.encode(query).tolist()

    # Searching on Qdrant for top 3 documents matching our current query with cosine similarity..
    results = client.query_points(
        collection_name = COLLECTION_NAME,
        query = query_vector,
        limit = top_k,
        with_payload = True
    ).points
    return results



groq_client = Groq(
    api_key = GROQ_API_KEY
)

def ask_llm(question, context):
    prompt = f"""Answer the question using only the information below.
    Context: {context}
    
    Question: {question}

    If answer is not present in the context, say: "I don't know based on the provided information."
      
     """

    response = groq_client.chat.completions.create(
        model = "openai/gpt-oss-20b",
        messages = [
            {
                "role" : "user",
                "content" : prompt
            }
        ]
    )
    return response.choices[0].message.content


question = "How many vacations do I get?"

results =  search(question, top_k = 3)

context = ""
for result in results:
	context += (result.payload["text"]) + "\n"


answer = ask_llm(question, context)

print("\n Final Answer:")

print(answer)


