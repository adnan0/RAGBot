import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))


response = groq_client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {"role": "system", "content": "You are my assistant."},
        {"role": "user", "content": "Explain what is the RAG Bot?"}
    ],
)

message = response.choices[0].message


print("\n---ANSWER---")
print(message.content)