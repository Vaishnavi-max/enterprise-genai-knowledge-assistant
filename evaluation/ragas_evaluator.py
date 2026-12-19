
import asyncio
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv
from openai import AsyncOpenAI

from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness, AnswerRelevancy

from app.embeddings import SentenceTransformerEmbeddings
from app.rag import create_rag_pipeline, INSUFFICIENT_INFORMATION


PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")

DATASET_PATH = PROJECT_ROOT / "data" / "evaluation_dataset.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "ragas_evaluation.json"
CHECKPOINT_PATH = (
    PROJECT_ROOT / "reports" / "ragas_evaluation_checkpoint.json"
)

MAX_QUESTIONS_PER_RUN = int(
    os.getenv("MAX_QUESTIONS_PER_RUN", "2")
)


class LocalRagasEmbeddings(BaseRagasEmbedding):
    """Adapt the project's CPU embeddings for RAGAS."""

    def __init__(self, embeddings: SentenceTransformerEmbeddings):
        super().__init__()
        self.embeddings = embeddings

    def embed_text(self, text: str, **kwargs) -> list[float]:
        return self.embeddings.embed_query(text)

    async def aembed_text(self, text: str, **kwargs) -> list[float]:
        return await asyncio.to_thread(
            self.embeddings.embed_query,
            text,
        )


def load_dataset() -> list[dict]:
    """Load and validate evaluation questions."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError(
            "Evaluation dataset must be a non-empty list."
        )

    required_fields = {"id", "question", "answerable"}

    for index, item in enumerate(dataset, start=1):
        missing = required_fields - item.keys()

        if missing:
            raise ValueError(
                f"Dataset item {index} is missing fields: {missing}"
            )

    ids = [item["id"] for item in dataset]

    if len(ids) != len(set(ids)):
        raise ValueError("Evaluation dataset contains duplicate IDs.")

    return dataset


def save_checkpoint(results: dict, dataset_ids: list[str]) -> None:
    """Save evaluation progress atomically."""

    CHECKPOINT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_ids": dataset_ids,
        "results": list(results.values()),
    }

    temporary_path = CHECKPOINT_PATH.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(
            checkpoint,
            file,
            indent=4,
            ensure_ascii=False,
        )

    temporary_path.replace(CHECKPOINT_PATH)


def load_checkpoint(dataset_ids: list[str]) -> dict:
    """Load saved progress and validate dataset compatibility."""

    if not CHECKPOINT_PATH.exists():
        return {}

    with CHECKPOINT_PATH.open("r", encoding="utf-8") as file:
        checkpoint = json.load(file)

    if checkpoint.get("dataset_ids") != dataset_ids:
        raise ValueError(
            "The evaluation dataset has changed since the checkpoint "
            "was created. Back up or remove the old checkpoint to "
            "start a new evaluation."
        )

    saved_results = checkpoint.get("results", [])

    print(
        f"\nLoaded checkpoint: {len(saved_results)} saved results."
    )

    return {
        item["id"]: item
        for item in saved_results
    }


def is_result_complete(result: dict) -> bool:
    """Check metrics and evaluator metadata."""

    if result["answerable"]:
        return (
            result.get("faithfulness") is not None
            and result.get("answer_relevancy") is not None
            and result.get("evaluation_provider") is not None
            and result.get("evaluation_model") is not None
        )

    return result.get("abstention_correct") is not None


def create_evaluation_components(embeddings):
    """Configure Gemini as primary RAGAS evaluator and Groq as fallback."""

    gemini_key = os.getenv("GEMINI_API_KEY")
    groq_key = os.getenv("GROQ_API_KEY")

    if not gemini_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Check your .env file."
        )

    gemini_model = os.getenv(
        "GEMINI_MODEL",
        "gemini-2.5-flash",
    )

    gemini_client = AsyncOpenAI(
        api_key=gemini_key,
        base_url=(
            "https://generativelanguage.googleapis.com/v1beta/openai/"
        ),
        max_retries=0,
        timeout=90.0,
    )

    gemini_llm = llm_factory(
        model=gemini_model,
        provider="openai",
        client=gemini_client,
        adapter="instructor",
        max_tokens=4096,
    )

    groq_client = None
    groq_llm = None

    if groq_key:
        groq_client = AsyncOpenAI(
            api_key=groq_key,
            base_url="https://api.groq.com/openai/v1",
            max_retries=0,
            timeout=90.0,
        )

        groq_model = os.getenv(
            "GROQ_MODEL",
            "openai/gpt-oss-20b",
        )

        groq_llm = llm_factory(
            model=groq_model,
            provider="openai",
            client=groq_client,
            adapter="instructor",
            max_tokens=4096,
        )

    evaluator_embeddings = LocalRagasEmbeddings(embeddings)

    faithfulness_metric = Faithfulness(llm=gemini_llm)

    relevancy_metric = AnswerRelevancy(
        llm=gemini_llm,
        embeddings=evaluator_embeddings,
        strictness=1,
    )

    fallback_faithfulness_metric = (
        Faithfulness(llm=groq_llm)
        if groq_llm is not None else None
    )

    fallback_relevancy_metric = (
        AnswerRelevancy(
            llm=groq_llm,
            embeddings=evaluator_embeddings,
            strictness=1,
        )
        if groq_llm is not None else None
    )

    clients = [gemini_client]

    if groq_client is not None:
        clients.append(groq_client)

    return (
        clients,
        faithfulness_metric,
        relevancy_metric,
        fallback_faithfulness_metric,
        fallback_relevancy_metric,
    )


def is_transient_evaluation_error(error: Exception) -> bool:
    """Detect temporary API errors, including wrapped RAGAS errors."""

    current_error = error
    transient_status_codes = {408, 429, 500, 502, 503, 504}

    transient_name_parts = (
        "ratelimit",
        "timeout",
        "timedout",
        "connection",
        "connecterror",
        "servererror",
        "internalserver",
        "serviceunavailable",
        "instructorretry",
    )

    transient_message_parts = (
        "rate limit",
        "temporarily unavailable",
        "service unavailable",
        "server error",
        "internal server error",
        "connection error",
        "connection reset",
        "connection refused",
        "timed out",
        "timeout",
    )

    # RAGAS and Instructor can wrap the original API exception.
    # Inspect the exception and its cause/context chain.
    visited = set()

    for _ in range(10):
        if id(current_error) in visited:
            break

        visited.add(id(current_error))

        status_code = getattr(current_error, "status_code", None)

        if status_code is None:
            status_code = getattr(current_error, "code", None)

        try:
            if (
                status_code is not None
                and int(status_code) in transient_status_codes
            ):
                return True
        except (TypeError, ValueError):
            pass

        error_name = type(current_error).__name__.lower()
        error_message = str(current_error).lower()

        # Recognize transient exception types even without an HTTP code.
        if any(part in error_name for part in transient_name_parts):
            return True

        if any(part in error_message for part in transient_message_parts):
            return True

        # Some SDKs include an HTTP status code only in the message.
        if re.search(r"\b(408|429|500|502|503|504)\b", error_message):
            return True

        next_error = (
            getattr(current_error, "__cause__", None)
            or getattr(current_error, "__context__", None)
        )

        if next_error is None or next_error is current_error:
            break

        current_error = next_error

    return False


async def evaluate_question_consistently(
    faithfulness_metric,
    relevancy_metric,
    fallback_faithfulness_metric,
    fallback_relevancy_metric,
    question,
    answer,
    retrieved_contexts,
):
    """
    Evaluate both metrics using the same provider.

    If Gemini encounters a transient error, discard any partial Gemini
    score and calculate both metrics again using Groq.
    """

    try:
        faithfulness_result = await faithfulness_metric.ascore(
            user_input=question,
            response=answer,
            retrieved_contexts=retrieved_contexts,
        )

        relevancy_result = await relevancy_metric.ascore(
            user_input=question,
            response=answer,
        )

        return {
            "faithfulness": float(faithfulness_result.value),
            "answer_relevancy": float(relevancy_result.value),
            "evaluation_provider": "Google Gemini",
            "evaluation_model": os.getenv(
                "GEMINI_MODEL",
                "gemini-2.5-flash",
            ),
        }

    except Exception as error:
        if not is_transient_evaluation_error(error):
            raise

        if (
            fallback_faithfulness_metric is None
            or fallback_relevancy_metric is None
        ):
            raise

        print(
            "\nGemini evaluation failed temporarily: "
            f"{type(error).__name__}: {error}"
        )
        print("Retrying BOTH metrics with Groq for consistency.")

    # Recalculate both metrics with Groq. Do not reuse a partial
    # Gemini result.
    faithfulness_result = await fallback_faithfulness_metric.ascore(
        user_input=question,
        response=answer,
        retrieved_contexts=retrieved_contexts,
    )

    relevancy_result = await fallback_relevancy_metric.ascore(
        user_input=question,
        response=answer,
    )

    return {
        "faithfulness": float(faithfulness_result.value),
        "answer_relevancy": float(relevancy_result.value),
        "evaluation_provider": "Groq",
        "evaluation_model": os.getenv(
            "GROQ_MODEL",
            "openai/gpt-oss-20b",
        ),
    }


def detects_abstention(answer: str) -> bool:
    """Check whether the assistant acknowledges missing information."""

    normalized = answer.lower().strip()

    abstention_patterns = [
        "could not find sufficient information",
        "do not contain sufficient information",
        "does not contain sufficient information",
        "does not specify",
        "do not specify",
        "not specified",
        "not provided",
        "cannot determine",
        "unable to determine",
        "not available in the provided",
        "i cannot determine",
        "i can't determine",
        "cannot answer",
        "insufficient information",
        "i do not have enough information",
        "i don't have enough information",
    ]

    if INSUFFICIENT_INFORMATION.lower() in normalized:
        return True

    return any(
        phrase in normalized
        for phrase in abstention_patterns
    )


def build_summary(results: list[dict]) -> dict:
    """Calculate aggregate evaluation metrics."""

    answerable_results = [
        item for item in results if item["answerable"]
    ]

    unanswerable_results = [
        item for item in results if not item["answerable"]
    ]

    faithfulness_values = [
        item["faithfulness"]
        for item in answerable_results
        if item["faithfulness"] is not None
    ]

    relevancy_values = [
        item["answer_relevancy"]
        for item in answerable_results
        if item["answer_relevancy"] is not None
    ]

    abstention_values = [
        item["abstention_correct"]
        for item in unanswerable_results
        if item["abstention_correct"] is not None
    ]

    return {
        "total_questions": len(results),
        "answerable_questions": len(answerable_results),
        "unanswerable_questions": len(unanswerable_results),
        "completed_questions": sum(
            is_result_complete(item) for item in results
        ),
        "average_faithfulness": (
            mean(faithfulness_values)
            if faithfulness_values else None
        ),
        "average_answer_relevancy": (
            mean(relevancy_values)
            if relevancy_values else None
        ),
        "abstention_accuracy": (
            mean(float(value) for value in abstention_values)
            if abstention_values else None
        ),
    }


def save_final_report(results: list[dict], summary: dict) -> None:
    """Save the completed evaluation report."""

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_results = [
        {
            key: value
            for key, value in item.items()
            if key != "retrieved_contexts"
        }
        for item in results
    ]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "answer_generation": {
            "primary_provider": "Groq",
            "fallback_provider": "Google Gemini",
        },
        "evaluation": {
            "primary_provider": "Google Gemini",
            "primary_model": os.getenv(
                "GEMINI_MODEL",
                "gemini-2.5-flash",
            ),
            "fallback_provider": (
                "Groq" if os.getenv("GROQ_API_KEY") else None
            ),
            "fallback_model": (
                os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
                if os.getenv("GROQ_API_KEY") else None
            ),
            "provider_consistency": (
                "Both metrics for each answer use the same provider."
            ),
        },
        "embedding_model": os.getenv(
            "EMBEDDING_MODEL",
            "all-MiniLM-L6-v2",
        ),
        "summary": summary,
        "results": report_results,
    }

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )


async def evaluate_dataset():
    """Run batched RAGAS evaluation with checkpoint and resume support."""

    dataset = load_dataset()
    dataset_ids = [item["id"] for item in dataset]

    if MAX_QUESTIONS_PER_RUN <= 0:
        raise ValueError(
            "MAX_QUESTIONS_PER_RUN must be greater than zero."
        )

    results = load_checkpoint(dataset_ids)

    if all(
        item["id"] in results
        and is_result_complete(results[item["id"]])
        for item in dataset
    ):
        print("\nAll evaluation questions are already complete.")
        print(f"Report: {REPORT_PATH}")
        return

    print("\nInitializing RAG pipeline...")

    pipeline = create_rag_pipeline()

    clients = []

    try:
        (
            clients,
            faithfulness_metric,
            relevancy_metric,
            fallback_faithfulness_metric,
            fallback_relevancy_metric,
        ) = create_evaluation_components(pipeline.embeddings)

        print(f"\nEvaluation dataset: {len(dataset)} questions.")
        print(f"Maximum questions this run: {MAX_QUESTIONS_PER_RUN}")
        print("RAGAS evaluator: Gemini primary, Groq fallback")

        processed_this_run = 0

        for index, item in enumerate(dataset, start=1):
            question_id = item["id"]
            existing_result = results.get(question_id)

            if (
                existing_result
                and is_result_complete(existing_result)
            ):
                print(
                    f"\n[{index}/{len(dataset)}] "
                    f"Skipping completed question: {question_id}"
                )
                continue

            if processed_this_run >= MAX_QUESTIONS_PER_RUN:
                print("\nBatch limit reached.")
                break

            processed_this_run += 1

            question = item["question"]
            answerable = item["answerable"]

            print(
                f"\n[{index}/{len(dataset)}] "
                f"Evaluating: {question}"
            )

            if existing_result:
                result = existing_result
                print("Resuming saved answer and remaining metrics.")

                # Older checkpoint entries do not identify the evaluator.
                # Recalculate both metrics while preserving answer/context.
                if answerable and (
                    not result.get("evaluation_provider")
                    or not result.get("evaluation_model")
                ):
                    print(
                        "Previous scores have no provider record. "
                        "Recalculating both metrics consistently."
                    )
                    result["faithfulness"] = None
                    result["answer_relevancy"] = None
                    result["evaluation_provider"] = None
                    result["evaluation_model"] = None
                    save_checkpoint(results, dataset_ids)

            else:
                response = pipeline.answer(question)

                result = {
                    "id": question_id,
                    "question": question,
                    "answer": response.answer,
                    "answerable": answerable,
                    "retrieved_chunks": response.retrieved_chunks,
                    "retrieved_contexts": response.retrieved_contexts,
                    "faithfulness": None,
                    "answer_relevancy": None,
                    "abstention_correct": None,
                    "evaluation_provider": None,
                    "evaluation_model": None,
                }

                results[question_id] = result
                save_checkpoint(results, dataset_ids)

            if answerable:
                if not result["retrieved_contexts"]:
                    raise RuntimeError(
                        f"No document context retrieved for {question_id}. "
                        "Upload the Acme sample document into Supabase."
                    )

                if (
                    result["faithfulness"] is None
                    or result["answer_relevancy"] is None
                    or not result.get("evaluation_provider")
                    or not result.get("evaluation_model")
                ):
                    scores = await evaluate_question_consistently(
                        faithfulness_metric=faithfulness_metric,
                        relevancy_metric=relevancy_metric,
                        fallback_faithfulness_metric=fallback_faithfulness_metric,
                        fallback_relevancy_metric=fallback_relevancy_metric,
                        question=question,
                        answer=result["answer"],
                        retrieved_contexts=result["retrieved_contexts"],
                    )

                    result.update(scores)
                    save_checkpoint(results, dataset_ids)

                    print(
                        f"Evaluation provider: "
                        f"{result['evaluation_provider']}"
                    )
                    print(
                        f"Evaluation model: "
                        f"{result['evaluation_model']}"
                    )
                    print(
                        f"Faithfulness: {result['faithfulness']:.3f}"
                    )
                    print(
                        f"Answer relevancy: "
                        f"{result['answer_relevancy']:.3f}"
                    )

            else:
                if result["abstention_correct"] is None:
                    result["abstention_correct"] = detects_abstention(
                        result["answer"]
                    )
                    result["evaluation_provider"] = "Rule-based"
                    result["evaluation_model"] = None

                    save_checkpoint(results, dataset_ids)

                result["evaluation_provider"] = "Rule-based"
                result["evaluation_model"] = None
                save_checkpoint(results, dataset_ids)

                print(
                    "Correct abstention: "
                    f"{result['abstention_correct']}"
                )

        ordered_results = [
            results[item["id"]]
            for item in dataset
            if item["id"] in results
        ]

        completed = all(
            item["id"] in results
            and is_result_complete(results[item["id"]])
            for item in dataset
        )

        summary = build_summary(ordered_results)

        if completed:
            save_final_report(ordered_results, summary)

            CHECKPOINT_PATH.unlink(missing_ok=True)

            print("\n" + "=" * 50)
            print("RAG EVALUATION SUMMARY")
            print("=" * 50)

            print(f"Total questions: {summary['total_questions']}")
            print(f"Completed questions: {summary['completed_questions']}")

            if summary["average_faithfulness"] is not None:
                print(
                    f"Average faithfulness: "
                    f"{summary['average_faithfulness']:.3f}"
                )

            if summary["average_answer_relevancy"] is not None:
                print(
                    f"Average answer relevancy: "
                    f"{summary['average_answer_relevancy']:.3f}"
                )

            if summary["abstention_accuracy"] is not None:
                print(
                    f"Abstention accuracy: "
                    f"{summary['abstention_accuracy']:.3f}"
                )

            print(f"\nReport saved to: {REPORT_PATH}")
            print("Checkpoint completed and cleared.")

        else:
            save_checkpoint(results, dataset_ids)

            print("\n" + "=" * 50)
            print("PARTIAL EVALUATION SAVED")
            print("=" * 50)

            print(
                f"Completed questions: "
                f"{summary['completed_questions']}/"
                f"{summary['total_questions']}"
            )

            print(f"Checkpoint: {CHECKPOINT_PATH}")

            print(
                "\nRun the same command again to resume "
                "from the next incomplete question."
            )

    except Exception as error:
        try:
            save_checkpoint(results, dataset_ids)
            print(f"\nProgress saved to: {CHECKPOINT_PATH}")
        except Exception as checkpoint_error:
            print(
                "\nWarning: unable to save the evaluation checkpoint: "
                f"{type(checkpoint_error).__name__}: {checkpoint_error}"
            )

        print("Evaluation interrupted.")
        print(f"Error: {type(error).__name__}: {error}")
        print(
            "Resolve the issue and run the same command to resume."
        )
        raise

    finally:
        for client in clients:
            await client.close()


if __name__ == "__main__":
    asyncio.run(evaluate_dataset())
