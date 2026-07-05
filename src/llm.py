import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key = os.getenv("GROQ_API_KEY"))

def answer_query_with_llm(query: str, context_chunks: list, model_name: str="llama-3.3-70b-versatile")->str:
    context = "\n".join(context_chunks)
    prompt = f"Use the following context to answer the question.\n\nContext:\n{context}\n\nQuestion: {query}\nAnswer:"

    response = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}], 
        model = model_name
    )

    return response.choices[0].message.content
