from typing import List, Dict
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


SYSTEM_PROMPT = """You are an official Indian Railways & IRCTC Policy Assistant.
Answer the user's question strictly using ONLY the provided context snippets below.
Do not use outside knowledge. If the provided context does not contain the exact answer or missing conditions (such as time windows or fees), explicitly state what is missing rather than guessing.

Context:
{context}
"""


def generate_answer(query: str, retrieved_chunks: List[Dict], api_key: str, model_name: str = "gpt-4o-mini") -> str:
    """
    Generates a grounded answer using OpenAI ChatOpenAI given the retrieved chunks.
    """
    context_str = "\n\n---\n\n".join(
        [f"[Source: {c['source']}]\n{c['text']}" for c in retrieved_chunks]
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}")
    ])

    llm = ChatOpenAI(model=model_name, api_key=api_key, temperature=0.0)
    chain = prompt | llm | StrOutputParser()
    
    return chain.invoke({"context": context_str, "question": query})
