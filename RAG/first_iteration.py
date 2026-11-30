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


def ask_llm(question):
    sys_prompt = "answer in one line only"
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

ask_llm("hey what's up my guy")