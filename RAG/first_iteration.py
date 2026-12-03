import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("api key kaha hai bhai")

client = Groq(api_key = my_api_key)

model = "openai/gpt-oss-20b"

# Initial type of RAG. 

information = {
    "age" : "Pradeep's age is 23",
    "net worth" : "Pradeep's net worth is 0"
}

def retrieve_information(question):
    question = question.lower()
    if "age" in question:
        return information["age"]
    elif "net worth" in question:
        return information["net worth"]
    else:
        return None


def ask_llm(question):
    context = retrieve_information(question)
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
    response = client.chat.completions.create(model=model, messages=messages)
    answer = response.choices[0].message.content
    print(answer)

ask_llm("what is Pradeep's age")