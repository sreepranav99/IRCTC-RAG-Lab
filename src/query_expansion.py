import json
from typing import Dict, List
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


HYDE_PROMPT = """You are an Indian Railways & IRCTC policy expert.
Given a user's question, write a short, realistic 2-3 sentence passage that might appear in an official Indian Railways Gazette notification, Commercial Circular, or IRCTC Terms & Conditions document answering this question.

Include relevant standard railway terminology, synonyms, unit conversions (e.g., days to hours), and policy phrasing. Do NOT include disclaimers—just write the hypothetical policy excerpt.

User Question: {question}
Hypothetical Policy Excerpt:"""


MULTI_QUERY_PROMPT = """You are an Indian Railways & IRCTC search expert.
Generate 3 diverse, alternative search queries for the user's question below to maximize retrieval from official Indian Railways Gazettes, Commercial Circulars, and IRCTC policies.

Bridge vocabulary gaps (e.g., convert days to hours like '3 days' -> 'more than 48 hours', expand acronyms like '3A' -> 'Air-Conditioned 3-Tier', and use formal policy synonyms like 'floods' -> 'breaches or accidents').

Return ONLY a JSON object in this exact format:
{{
  "queries": ["query 1", "query 2", "query 3"]
}}

Original Question: {question}"""


def expand_query_with_generated_answer(query: str, api_key: str, model_name: str = "gpt-4o-mini") -> dict:
    """
    Implements Query2Doc / HyDE query expansion:
    Generates a hypothetical answer passage and appends it to the original query.
    """
    prompt = ChatPromptTemplate.from_template(HYDE_PROMPT)
    llm = ChatOpenAI(model=model_name, api_key=api_key, temperature=0.2)
    chain = prompt | llm | StrOutputParser()

    hypothetical_answer = chain.invoke({"question": query}).strip()
    expanded_query = f"{query}\n\n{hypothetical_answer}"

    return {
        "original_query": query,
        "hypothetical_answer": hypothetical_answer,
        "expanded_query": expanded_query,
    }


def generate_multi_queries(query: str, api_key: str, model_name: str = "gpt-4o-mini") -> List[str]:
    """
    Generates 3 diverse rephrasings of the user's question using structured JSON output.
    """
    llm = ChatOpenAI(
        model=model_name,
        api_key=api_key,
        temperature=0.3,
        model_kwargs={"response_format": {"type": "json_object"}}
    )
    prompt = MULTI_QUERY_PROMPT.format(question=query)
    resp = llm.invoke(prompt)
    data = json.loads(resp.content)
    return data.get("queries", [])[:3]


def expand_query_with_multi_queries(query: str, api_key: str, model_name: str = "gpt-4o-mini") -> Dict:
    """
    Generates 3 diverse versions of the user's query and combines all of them
    (original + 3 variations) into a single final search query.
    """
    generated_queries = generate_multi_queries(query, api_key=api_key, model_name=model_name)
    all_queries = [query] + generated_queries
    combined_query = "\n".join(all_queries)

    return {
        "original_query": query,
        "generated_queries": generated_queries,
        "combined_query": combined_query,
    }
