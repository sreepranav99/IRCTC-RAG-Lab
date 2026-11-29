from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


HYDE_PROMPT = """You are an Indian Railways & IRCTC policy expert.
Given a user's question, write a short, realistic 2-3 sentence passage that might appear in an official Indian Railways Gazette notification, Commercial Circular, or IRCTC Terms & Conditions document answering this question.

Include relevant standard railway terminology, synonyms, unit conversions (e.g., days to hours), and policy phrasing. Do NOT include disclaimers—just write the hypothetical policy excerpt.

User Question: {question}
Hypothetical Policy Excerpt:"""


def expand_query_with_generated_answer(query: str, api_key: str, model_name: str = "gpt-4o-mini") -> dict:
    """
    Implements Query2Doc / HyDE query expansion:
    Generates a hypothetical answer passage and appends it to the original query
    to bridge vocabulary gaps (e.g., '3 days' -> 'more than 48 hours', 'floods' -> 'breaches').
    """
    prompt = ChatPromptTemplate.from_template(HYDE_PROMPT)
    llm = ChatOpenAI(model=model_name, api_key=api_key, temperature=0.2)
    chain = prompt | llm | StrOutputParser()

    hypothetical_answer = chain.invoke({"question": query}).strip()

    # Combining original query + generated answer preserves exact codes (e.g. G.S.R. 41(E))
    # while enriching dense embeddings and BM25 with domain synonyms.
    expanded_query = f"{query}\n\n{hypothetical_answer}"

    return {
        "original_query": query,
        "hypothetical_answer": hypothetical_answer,
        "expanded_query": expanded_query,
    }
