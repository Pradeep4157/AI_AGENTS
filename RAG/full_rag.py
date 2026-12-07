import os
from pathlib import Path
from groq import Groq
from dotenv import load_dotenv
import numpy as np
from sentence_transformers import SentenceTransformer


model = SentenceTransformer("all-MiniLM-L6-V2")

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("api key nhi milra")

client = Groq(api_key = my_api_key)
groqmodel = "openai/gpt-oss-20b"

documents = [
    "Employees receive 24 days of paid leave per year.",
    "Employees work from the office on Tuesday, Wednesday and Thursday",
    "Monday and Friday are optional work-from-home days",
    "Employees receive Rs 3000 per month for gym reimbursment",
    "Employees can claim Rs 2000 per month for home internet",
    "Employees have 90 days notice period"
]

document_embeddings = model.encode(documents)

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def retrieve(query_embedding):
    scores = []
    for i, document in enumerate(document_embeddings):
        score = cosine_similarity(query_embedding, document)
        scores.append((score, documents[i]))
    scores.sort(reverse=True)
    # print(scores)
    return scores[0]


def ask_llm(question, context):
    
    sys_prompt = f"""answer in one line only. Answer only based on context, do not hallucinate. Context : {context}"""
    
    system_message = {
        "role" : "system",
        "content" : sys_prompt
    }
    message = {
        "role" : "user",
        "content" : question
    }
    messages = [message, system_message]
    response = client.chat.completions.create(model=groqmodel, messages=messages)
    answer = response.choices[0].message.content
    print(answer)

query = "How much vacation do i get?"

query_embedding = model.encode(query)

score, context = retrieve(query_embedding)

ask_llm(query, context)

