from typing import List, Dict
import pandas as pd
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate, EvaluationDataset, SingleTurnSample
from ragas.run_config import RunConfig
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    LLMContextPrecisionWithoutReference,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    AnswerCorrectness,
)


class OfficialRagasEvaluator:
    """
    Uses the official `ragas` framework (`ragas.evaluate`) to score:
    - RAG Triad (Reference-Free): Context Precision, Faithfulness, Answer Relevancy
    - Reference-Based (Golden Set): Context Recall, Answer Correctness
    """
    def __init__(self, api_key: str, model_name: str = "gpt-4o-mini"):
        lc_llm = ChatOpenAI(model=model_name, api_key=api_key, temperature=0.0)
        lc_emb = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
        self.evaluator_llm = LangchainLLMWrapper(lc_llm)
        self.evaluator_embeddings = LangchainEmbeddingsWrapper(lc_emb)
        self.run_config = RunConfig(max_workers=4, timeout=120, max_retries=5)

    def evaluate_single_query(self, question: str, answer: str, contexts: List[str]) -> Dict[str, float]:
        """
        Evaluates a single live query on the 3 RAG Triad metrics (Reference-Free).
        """
        sample = SingleTurnSample(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts,
        )
        dataset = EvaluationDataset(samples=[sample])

        metrics = [
            LLMContextPrecisionWithoutReference(),
            Faithfulness(),
            AnswerRelevancy(),
        ]

        result = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=self.evaluator_llm,
            embeddings=self.evaluator_embeddings,
            run_config=self.run_config,
            raise_exceptions=False,
        )
        df = result.to_pandas()
        row = df.iloc[0]

        return {
            "context_precision": round(float(row.get("llm_context_precision_without_reference", 0.0) or 0.0), 3),
            "faithfulness": round(float(row.get("faithfulness", 0.0) or 0.0), 3),
            "answer_relevancy": round(float(row.get("answer_relevancy", 0.0) or 0.0), 3),
        }

    def evaluate_benchmark(self, records: List[Dict]) -> pd.DataFrame:
        """
        Evaluates a full golden benchmark dataset using the official Ragas framework
        with both RAG Triad metrics AND Reference-Based metrics (Context Recall & Answer Correctness).
        """
        samples = [
            SingleTurnSample(
                user_input=rec["question"],
                response=rec["answer"],
                retrieved_contexts=rec["contexts"],
                reference=rec["ground_truth"],
            )
            for rec in records
        ]
        dataset = EvaluationDataset(samples=samples)

        metrics = [
            LLMContextPrecisionWithReference(),
            Faithfulness(),
            AnswerRelevancy(),
            LLMContextRecall(),
            AnswerCorrectness(),
        ]

        result = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=self.evaluator_llm,
            embeddings=self.evaluator_embeddings,
            run_config=self.run_config,
            raise_exceptions=False,
        )
        return result.to_pandas()
