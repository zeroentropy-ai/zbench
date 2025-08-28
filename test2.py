import asyncio
import json
import statistics
import random
from typing import List, Dict

import openai
from groq import AsyncGroq
import anthropic
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()


# ---------------- Dataset Schemas ----------------
class DatasetPairDocument(BaseModel):
    document_id: str
    metadata: dict
    content: str


class DatasetPair(BaseModel):
    pair_id: str
    query_id: str
    query: str
    document_a: DatasetPairDocument
    document_b: DatasetPairDocument


class DatasetPairs(BaseModel):
    pairs: list[DatasetPair]


# ---------------- JSON Loading Function ----------------
def load_dataset_from_json(json_file_path: str) -> DatasetPairs:
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    pairs = []
    for pair_data in data['pairs']:
        dataset_pair = DatasetPair(
            pair_id=pair_data['pair_id'],
            query_id=pair_data['query_id'],
            query=pair_data['query'],
            document_a=DatasetPairDocument(
                document_id=pair_data['document_a']['document_id'],
                metadata=pair_data['document_a']['metadata'],
                content=pair_data['document_a']['content']
            ),
            document_b=DatasetPairDocument(
                document_id=pair_data['document_b']['document_id'],
                metadata=pair_data['document_b']['metadata'],
                content=pair_data['document_b']['content']
            )
        )
        pairs.append(dataset_pair)

    return DatasetPairs(pairs=pairs)


# ---------------- Prompt Builders ----------------
def build_prompt_openai_groq(pair: DatasetPair, swap: bool) -> str:
    doc_a_filename = pair.document_a.metadata.get('filename', 'Unknown')
    doc_b_filename = pair.document_b.metadata.get('filename', 'Unknown')

    doc_a = f"Filename: {doc_a_filename}\nContent: {pair.document_a.content}"
    doc_b = f"Filename: {doc_b_filename}\nContent: {pair.document_b.content}"

    if swap:
        doc_a, doc_b = doc_b, doc_a

    return (
        "# Task\n"
        "You are a job relevance scoring system. You will be given a job description and two candidate resumes "
        "(A and B). Your job is to decide which resume is more relevant to the job description.\n\n"
        "# Instructions\n"
        "- Carefully read the job description and both resumes.\n"
        "- Consider skills, experience, and alignment with the job requirements.\n"
        "- If Resume A is more relevant, return a negative score.\n"
        "- If Resume B is more relevant, return a positive score.\n"
        "- If both are equally relevant or equally irrelevant, return 0.\n"
        "- Always explain your reasoning first, then state the final numeric score.\n\n"
        "# Scoring\n"
        "Return a single numeric score **strictly between -1.0 and +1.0 (inclusive)**:\n"
        "-1.0 → Resume A is far more relevant\n"
        " 0.0 → Both resumes are equally relevant or irrelevant\n"
        "+1.0 → Resume B is far more relevant\n\n"
        "# Job Description:\n"
        f"{pair.query}\n\n"
        "# Resume A:\n"
        f"{doc_a}\n\n"
        "# Resume B:\n"
        f"{doc_b}\n"
    )


def build_prompt_anthropic(pair: DatasetPair, swap: bool) -> str:
    doc_a_filename = pair.document_a.metadata.get('filename', 'Unknown')
    doc_b_filename = pair.document_b.metadata.get('filename', 'Unknown')

    doc_a = f"Filename: {doc_a_filename}\nContent: {pair.document_a.content}"
    doc_b = f"Filename: {doc_b_filename}\nContent: {pair.document_b.content}"

    if swap:
        doc_a, doc_b = doc_b, doc_a

    return (
        "# Task\n"
        "You are a relevance scoring system. Given a query and two documents (A and B), "
        "decide which one is more relevant to the query. Think carefully first, then conclude.\n\n"
        "# Scoring\n"
        "Score from -1.0 to 1.0 (negative → A is more relevant; positive → B is more relevant).\n\n"
        "# Output Format\n"
        "At the very end, your last line should be written in this format:\n"
        "<score>\n"
        "{your_score:.2f}\n"
        "</score>\n\n"
        f"# Query:\n\n{pair.query}\n\n# Document A:\n\n{doc_a}\n\n# Document B:\n\n{doc_b}\n"
    )


# ---------------- Helpers ----------------
def summarize_tokens(results: List[Dict[str, int]], label: str):
    def pctl(values, p):
        return statistics.quantiles(values, n=100)[p-1] if values else 0

    input_tokens = [r["input"] for r in results]
    output_tokens = [r["output"] for r in results]
    total_tokens = [r["total"] for r in results]

    print(f"\n--- {label} ---")
    for name, values in [("Input", input_tokens), ("Output", output_tokens), ("Total", total_tokens)]:
        if values:
            print(f"{name} tokens: avg={statistics.mean(values):.2f}, p90={pctl(values,90):.2f}, p99={pctl(values,99):.2f}")
        else:
            print(f"{name} tokens: no data")


# ---------------- Avg Token Functions ----------------
async def avg_tokens_openai(dataset_pairs: DatasetPairs, model: str = "gpt-4.1-2025-04-14"):
    client = openai.AsyncClient()
    random.seed("score")
    results = []

    for pair in dataset_pairs.pairs:
        swap = random.random() < 0.5
        prompt = build_prompt_openai_groq(pair, swap)
        resp = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        results.append({
            "input": resp.usage.prompt_tokens,
            "output": resp.usage.completion_tokens,
            "total": resp.usage.total_tokens,
        })
    summarize_tokens(results, "OpenAI")


async def avg_tokens_groq(dataset_pairs: DatasetPairs, model: str = "meta-llama/llama-4-scout-17b-16e-instruct"):
    client = AsyncGroq()
    random.seed("score")
    results = []

    for pair in dataset_pairs.pairs:
        swap = random.random() < 0.5
        prompt = build_prompt_openai_groq(pair, swap)
        resp = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        results.append({
            "input": resp.usage.prompt_tokens,
            "output": resp.usage.completion_tokens,
            "total": resp.usage.total_tokens,
        })
    summarize_tokens(results, "Groq")


async def avg_tokens_anthropic(dataset_pairs: DatasetPairs, model: str = "claude-sonnet-4-20250514"):
    client = anthropic.AsyncAnthropic()
    random.seed("score")
    results = []

    for pair in dataset_pairs.pairs:
        swap = random.random() < 0.5
        prompt = build_prompt_anthropic(pair, swap)
        resp = await client.messages.create(
            model=model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        results.append({
            "input": resp.usage.input_tokens,
            "output": resp.usage.output_tokens,
            "total": resp.usage.input_tokens + resp.usage.output_tokens,
        })
    summarize_tokens(results, "Anthropic")


# ---------------- Example ----------------
async def main():
    json_file_path = "/mnt/c/Users/polasani rohit/OneDrive/Desktop/zbench/data_new_v4/annotation/v4_llm_resume_data/pairs.json"

    dataset_pairs = load_dataset_from_json(json_file_path)
    print(f"Loaded {len(dataset_pairs.pairs)} pairs from JSON file")

    # Pick 10 random samples
    sampled_pairs = random.sample(dataset_pairs.pairs, k=min(10, len(dataset_pairs.pairs)))
    dataset_pairs = DatasetPairs(pairs=sampled_pairs)
    print(f"Using {len(dataset_pairs.pairs)} random samples\n")

    await avg_tokens_openai(dataset_pairs)
    await avg_tokens_groq(dataset_pairs)
    await avg_tokens_anthropic(dataset_pairs)


if __name__ == "__main__":
    asyncio.run(main())
