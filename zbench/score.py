import asyncio
from dotenv import load_dotenv
from pydantic import BaseModel
import random
import os
from tqdm.asyncio import tqdm_asyncio
import sys
import json
import tempfile
import asyncio
from groq import AsyncGroq
from openai import AsyncOpenAI
from google import genai
from google.genai import types
from anthropic import AsyncAnthropic
from typing import List, Dict
import re
import tiktoken
from zbench.utils import ROOT, wrap_sem
from zbench.ai import ai_call, AIModel, AIMessage, AIError
from zbench.common_types import DatasetPairDocument, DatasetPair, DatasetPairs, DatasetPairScore, DatasetPairScoredPair, DatasetPairScoredPairs
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from transformers import AutoTokenizer

load_dotenv()

class Score:
    def __init__(self, pairs_path:str, scores_path:str)->None:
        self.pairs_path = pairs_path
        self.scores_path = scores_path
        self.sem = asyncio.Semaphore(150)
        random.seed("score")

    def load_pairs(self)->DatasetPairs:
        with open(self.pairs_path, "r") as f:
            pairs = DatasetPairs.model_validate_json(f.read())
        return pairs
    
    async def score_pair_structured(self,query: str, document_a: str, document_b: str, *, model: AIModel) -> DatasetPairScore:
        swap = random.random() < 0.5
        if swap:
            document_a, document_b = document_b, document_a

        class RelevanceScore(BaseModel):
            thoughts: list[str]
            score: float

        try:
            response = await ai_call(
                model=model,
                messages=[
                    AIMessage(
                        role="system",
                        content=f"""
# Task

You are a relevance scoring system. Given a query and two documents (A and B), your job is to decide which document is more relevant to the given query. You should think carefully, considering the pros and cons between each document. For your first few sentences, consider the pros and cons of Document A. Then, spend some time thinking about Document B. Then, at the end, compare, and make a decision as to which one is more relevant. Do NOT make a decision in the beginning of your thoughts, stay open-minded until the last 1-2 sentences of your thoughts.

# Scoring

The score should range from -1.0 to 1.0, where negative means document A is more relevant, and positive means Document B is more relevant.
You can pick any number from -1.0 to 1.0.
                        """,
                    ),
                    AIMessage(
                        role="user",
                        content=f"# Query:\n\n{query}\n\n# Document A:\n\n{document_a}\n\n# Document B:\n\n{document_b}\n\n",
                    )
                ],
                temperature=0,
                response_format=RelevanceScore,
            )
        except AIError as e:
            print("Unknown Exception!", e, file=sys.stderr)
            return DatasetPairScore(
                thought="",
                score=0.0,
            )
        thought = "\n".join(response.thoughts)
        score = response.score
        if swap:
            thought = f"(SWAPPED)\n{thought}"
            score = -score

        return DatasetPairScore(
            thought=thought,
            score=score,
        )

    async def score_pair_unstructured(self,query: str, document_a: str, document_b: str, *, model: AIModel) -> DatasetPairScore:
        swap = random.random() < 0.5
        if swap:
            document_a, document_b = document_b, document_a

        prev_thought = ""
        thought = ""
        score = 0.0
        try:
            messages=[
                AIMessage(
                    role="system",
                    content=f"""
# Task

You are a relevance scoring system. Given a query and two documents (A and B), your job is to decide which document is more relevant to the given query. You should think carefully, considering the pros and cons between each document. For your first few sentences, consider the pros and cons of Document A. Then, spend some time thinking about Document B. Then, at the end, compare, and make a decision as to which one is more relevant. Do NOT make a decision in the beginning of your thoughts, stay open-minded until the last 1-2 sentences of your thoughts. And, for the last 1-2 sentences, make a clear decision as to which document is more relevant. Ensure that by the last sentence of your thoughts that you've make a clear determination as to which document is more relevant, and also how strong that opinion is (e.g. slightly more relevant versus significantly more relevant).

# Scoring

The score should range from -1.0 to 1.0, where negative means document A is more relevant, and positive means Document B is more relevant.
You can pick any number from -1.0 to 1.0.

# Output Format

At the very end, your last line should be written in this format:
<score>
{{your_score:.2f}}
</score>

Of course, replacing your_score with a float between -1.0 and 1.0.
Do NOT output a score of 0.0, ensure to focus on which document is superior, and provide a negative or positive float between -1.0 and 1.0.
                    """,
                ),
                AIMessage(
                    role="user",
                    content=f"# Query:\n\n{query}\n\n# Document A:\n\n{document_a}\n\n# Document B:\n\n{document_b}\n\n",
                )
            ]
            for retry in range(2):
                response = await ai_call(
                    model=model,
                    messages=messages,
                    temperature=0,
                )
                messages.append(AIMessage(role="assistant", content=response))

                re_result = re.search(r'<score>\s*([-+]?\d*\.\d+|\d+)\s*</score>', response)
                if re_result:
                    score = float(re_result.group(1))
                    thought = response.rsplit('<score>', 1)[0].strip()
                else:
                    score = 0.0
                    thought = response
                    if score == 0.0 and retry == 0:
                        prev_thought = thought
                        messages.append(AIMessage(role="user", content="You responded with a Score of 0.0. Please do NOT do this. You MUST output a score that is either negative, OR positive, but NOT 0.0. Please deeply consider whether or not Document A or Document B is preferrable. If, after thinking deeply, you still aren't sure, then just make your best guess."))
                        continue
                break
        except AIError as e:
            print("Unknown Exception!", e, file=sys.stderr)
            return DatasetPairScore(
                thought="",
                score=0.0,
            )
        
        if prev_thought != "":
            thought = f"Round 1: {prev_thought}\n\nRound 2: {thought}"

        if swap:
            thought = f"(SWAPPED)\n{thought}"
            score = -score

        return DatasetPairScore(
            thought=thought,
            score=score,
        )

    async def score_pair_ensemble(self,pair: DatasetPair) -> DatasetPairScoredPair:
        def format_document(document: DatasetPairDocument) -> str:
            return f"Metadata: {document.metadata}\nContent: {document.content}"
        query = pair.query
        document_a = format_document(pair.document_a)  
        document_b = format_document(pair.document_b)
        openai_score, gemini_score, anthropic_score = await asyncio.gather(
            self.score_pair_structured(
                query,
                document_a,
                document_b,
                model=AIModel(company="openai", model="gpt-4.1-2025-04-14"),
            ),
            self.score_pair_structured(
                query,
                document_a,
                document_b,
                model=AIModel(company="google", model="gemini-2.5-pro-preview-03-25"),
            ),
            self.score_pair_unstructured(
                query,  
                document_a,
                document_b,
                model=AIModel(company="anthropic", model="claude-3-7-sonnet-20250219"),
            )
        )
        return DatasetPairScoredPair(
            pair=pair,
            openai_score=openai_score,
            gemini_score=gemini_score,
            anthropic_score=anthropic_score,
        )
    

    @staticmethod
    def build_openai_batch(dataset_pairs: DatasetPairs, model: str = "gpt-4.1-2025-04-14") -> tuple[List[str], dict[str, bool], float]:
        """Build OpenAI batch JSONL lines with swap tracking."""
        batch_lines = []
        swap_tracking = {}
    
        random.seed("score")

        for idx, pair in enumerate(dataset_pairs.pairs):
            swap = random.random() < 0.5
            swap_tracking[f"{pair.pair_id}-{idx}"] = swap
            
            doc_a = f"Metadata: {pair.document_a.metadata}\nContent: {pair.document_a.content}"
            doc_b = f"Metadata: {pair.document_b.metadata}\nContent: {pair.document_b.content}"
            
            if swap:
                doc_a, doc_b = doc_b, doc_a

            system_prompt = """
    You are a relevance scoring system. You will be given a Query and two Documents (A and B).

## Instructions:
1. **Evaluate Document A**:
   - Note points that make it relevant to the Query.
   - Note points that make it less relevant.
2. **Evaluate Document B**:
   - Note points that make it relevant to the Query.
   - Note points that make it less relevant.
3. **Compare and decide**:
   - Only in the last 1–2 sentences choose which is more relevant overall.
   - Stay open-minded until the comparison step.

## Scoring:
- Output a single numeric score between **-1.0** and **1.0**:
  - Negative → Document A is more relevant.
  - Positive → Document B is more relevant.
  - 0.0 → Equally relevant.
- The **magnitude** reflects confidence (closer to ±1.0 = more confident).

## Output format:
Reasoning: [Your comparative analysis]
Score: [Your numeric score]
            """

            user_prompt = f"# Query:\n\n{pair.query}\n\n# Document A:\n\n{doc_a}\n\n# Document B:\n\n{doc_b}\n\n"

            batch_entry = {
                "custom_id": f"{pair.pair_id}-{idx}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt.strip()},
                        {"role": "user", "content": user_prompt.strip()},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 2048,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "RelevanceScore",
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "thoughts": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                        "description": "List of thoughts analyzing each document"
                                    },
                                    "score": {
                                        "type": "number",
                                        "minimum": -1.0,
                                        "maximum": 1.0,
                                        "description": "Relevance score from -1.0 to 1.0"
                                    }
                                },
                                "required": ["thoughts", "score"],
                                "additionalProperties": False
                            }
                        }
                    }
                }
            }

    
            batch_lines.append(json.dumps(batch_entry))

        return batch_lines, swap_tracking

    # Updated Groq batch method with response format
    @staticmethod
    def build_groq_batch(
        dataset_pairs: DatasetPairs,
        model: str = "meta-llama/llama-4-scout-17b-16e-instruct"
    ) -> tuple[List[dict], dict[str, bool], float]:
        batch_lines = []
        swap_tracking = {}

        random.seed("score")

        for idx, pair in enumerate(dataset_pairs.pairs):
            swap = random.random() < 0.5
            swap_tracking[f"{pair.pair_id}-{idx}"] = swap

            doc_a = f"Metadata: {pair.document_a.metadata}\nContent: {pair.document_a.content}"
            doc_b = f"Metadata: {pair.document_b.metadata}\nContent: {pair.document_b.content}"

            if swap:
                doc_a, doc_b = doc_b, doc_a

            system_prompt = """You are a relevance scoring system. You will be given a Query and two Documents (A and B).

                    ## Instructions:
                    1. **Evaluate Document A**:
                    - Note points that make it relevant to the Query.
                    - Note points that make it less relevant.
                    2. **Evaluate Document B**:
                    - Note points that make it relevant to the Query.
                    - Note points that make it less relevant.
                    3. **Compare and decide**:
                    - Only in the last 1–2 sentences choose which is more relevant overall.
                    - Stay open-minded until the comparison step.

                    ## Scoring:
                    - Output a single numeric score between **-1.0** and **1.0**:
                    - Negative → Document A is more relevant.
                    - Positive → Document B is more relevant.
                    - 0.0 → Equally relevant.
                    - The **magnitude** reflects confidence (closer to ±1.0 = more confident).

                    ## Output format:
                    Reasoning: [Your comparative analysis]
                    Score: [Your numeric score]
                    
                """
            
            user_prompt = f"# Query:\n\n{pair.query}\n\n# Document A:\n\n{doc_a}\n\n# Document B:\n\n{doc_b}\n\n"

            body = {
                "model": model,
                "messages": [{"role": "system", "content": system_prompt.strip()},
                        {"role": "user", "content": user_prompt.strip()}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "RelevanceScore",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "thoughts": {
                                    "type": "array",
                                    "items": {"type": "string"}
                                },
                                "score": {
                                    "type": "number",
                                    "minimum": -1.0,
                                    "maximum": 1.0
                                }
                            },
                            "required": ["thoughts", "score"]
                        }
                    }
                }
            }

            batch_lines.append({
                "custom_id": f"{pair.pair_id}-{idx}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": body
            })


        return batch_lines, swap_tracking


    @staticmethod
    def build_gemini_batch_jsonl(dataset_pairs: DatasetPairs, model: str = "models/gemini-2.5-pro-preview-03-25") -> List[str]:
        batch_lines: List[str] = []

        for idx, pair in enumerate(dataset_pairs.pairs):
            swap = random.random() < 0.5
            doc_a = f"Metadata: {pair.document_a.metadata}\nContent: {pair.document_a.content}"
            doc_b = f"Metadata: {pair.document_b.metadata}\nContent: {pair.document_b.content}"

            if swap:
                doc_a, doc_b = doc_b, doc_a

            prompt = (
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
            "Intermediate values (e.g., -0.7, -0.3, 0.2, 0.6, 0.9) are encouraged "
            "to capture nuanced differences in relevance.\n\n"
            "# Job Description:\n"
            f"{pair.query}\n\n"
            "# Resume A:\n"
            f"{doc_a}\n\n"
            "# Resume B:\n"
            f"{doc_b}\n"
        )


            entry = {
                "key": f"{pair.pair_id}-{idx}",
                "request": {
                    "model": model,
                    "contents": [
                        {"parts": [{"text": prompt}]}
                    ],
                    "generationConfig": {
                        "responseMimeType": "application/json",
                        "responseSchema": {
                            "type": "object",
                            "properties": {
                                "thoughts": {
                                    "type": "array",
                                    "items": {"type": "string"}
                                },
                                "score": {
                                    "type": "number",
                                    "minimum": -1.0,
                                    "maximum": 1.0
                                }
                            },
                            "required": ["thoughts", "score"]
                        }
                    }
                }
            }

            batch_lines.append(json.dumps(entry))

        return batch_lines





    @staticmethod
    def build_anthropic_batch_request(
        dataset_pairs: DatasetPairs,
        model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 1024
    ) -> tuple[list[Request], dict[str, bool]]:
        """Build Anthropic batch requests with swap tracking."""
        requests = []
        swap_tracking = {}
        
        random.seed("score")

        for idx, pair in enumerate(dataset_pairs.pairs):
            swap = random.random() < 0.5
            swap_tracking[f"{pair.pair_id}-{idx}"] = swap
            
            doc_a = f"Metadata: {pair.document_a.metadata}\nContent: {pair.document_a.content}"
            doc_b = f"Metadata: {pair.document_b.metadata}\nContent: {pair.document_b.content}"
            
            if swap:
                doc_a, doc_b = doc_b, doc_a

            prompt = (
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

            requests.append(
                Request(
                    custom_id=f"{pair.pair_id}-{idx}",
                    params=MessageCreateParamsNonStreaming(
                        model=model,
                        max_tokens=max_tokens,
                        messages=[{"role": "user", "content": prompt}]
                    )
                )
            )

        return requests, swap_tracking


    async def submit_openai_batch(self, batch_lines: list[str]) -> list[dict]:
        """Submit OpenAI batch and poll until complete."""
        client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        # Write JSONL file for batch input
        with tempfile.NamedTemporaryFile("w+", suffix=".jsonl", delete=False) as f:
            f.write("\n".join(batch_lines))
            f.flush()
            input_file = await client.files.create(file=open(f.name, "rb"), purpose="batch")

        # Create batch job
        batch = await client.batches.create(
            input_file_id=input_file.id,
            endpoint="/v1/chat/completions",
            completion_window="24h"
        )

        print(f"[OpenAI Batch] Created job: {batch.id}, status={batch.status}")

        # Poll until complete
        while True:
            b = await client.batches.retrieve(batch.id)
            print(f"[OpenAI Batch] Status: {b.status}")   # 👈 live progress log

            if b.status == "completed":
                print(f"[OpenAI Batch] Completed! Downloading results...")
                output_file = await client.files.content(b.output_file_id)
                # Depending on SDK, may be .text or .read().decode("utf-8")
                content = getattr(output_file, "text", None)
                if content is None:  # fallback
                    content = (await output_file.read()).decode("utf-8")
                return [json.loads(line) for line in content.splitlines()]

            elif b.status in ["failed", "expired", "canceled"]:
                print(f"[OpenAI Batch] Job ended with status={b.status}")
                return []

            await asyncio.sleep(10)  # sleep between polls

    
    

    async def submit_groq_batch(self, batch_lines: list[dict]) -> list[dict]:
        """Submit Groq batch and return parsed results (using temp JSONL)."""

        client = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))

        # --- Write input batch to a temp JSONL file ---
        with tempfile.NamedTemporaryFile("w+", suffix=".jsonl", delete=False) as f:
            for item in batch_lines:
                f.write(json.dumps(item) + "\n")
            f.flush()
            input_path = f.name

        uploaded = await client.files.create(file=open(input_path, "rb"), purpose="batch")

        # --- Create batch job ---
        batch = await client.batches.create(
            input_file_id=uploaded.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
        )
        print(f"[Groq Batch] Created job {batch.id}, status={batch.status}")

        # --- Poll until finished ---
        while True:
            status = await client.batches.retrieve(batch.id)
            print(f"[Groq Batch] Status: {status.status}")
            if status.status in ["completed", "failed", "cancelled"]:
                break
            await asyncio.sleep(10)

        if status.status != "completed":
            raise RuntimeError(f"❌ Groq batch failed with status: {status.status}")

        # --- Fetch results file (BinaryAPIResponse) ---
        output_file = await client.files.content(status.output_file_id)

        # Save to a temp JSONL and re-read (like official example)
        with tempfile.NamedTemporaryFile("wb+", suffix=".jsonl", delete=False) as tmp:
            await output_file.write_to_file(tmp.name)   # SDK helper
            tmp.flush()
            output_path = tmp.name

        # Read JSONL into memory
        with open(output_path, "r", encoding="utf-8") as f:
            results = [json.loads(line) for line in f if line.strip()]

        print(f"[Groq Batch] ✅ Retrieved {len(results)} results")

        # Cleanup temp files
        try:
            os.remove(input_path)
            os.remove(output_path)
        except Exception as e:
            print(f"⚠️ Temp cleanup failed: {e}")

        return results


    async def submit_gemini_batch(self, batch_lines: list[str], model="models/gemini-2.5-pro-preview-03-25") -> list[dict]:
        """Submit Gemini batch JSONL lines and poll until done."""

        # Write to temp file
        with tempfile.NamedTemporaryFile("w+", suffix=".jsonl", delete=False) as f:
            f.write("\n".join(batch_lines))
            f.flush()
            path = f.name

        client = genai.Client()
        uploaded = client.files.upload(file=path,config=types.UploadFileConfig(display_name='my-batch-requests', mime_type='jsonl')
)
        batch_job = client.batches.create(model=model, src=uploaded.name, config={'display_name': 'zbench_batch'})

        # Poll until done
        while True:
            job = client.batches.get(name=batch_job.name)
            if job.state.name == 'JOB_STATE_SUCCEEDED':
                output = client.files.download(file=job.dest.file_name).decode('utf-8')
                return [json.loads(line) for line in output.splitlines()]
            elif job.state.name in ('JOB_STATE_FAILED', 'JOB_STATE_CANCELLED'):
                raise RuntimeError(f"Gemini batch job error: {job.state.name}")
            await asyncio.sleep(15)


    async def submit_anthropic_batch(self, requests: list[Request]) -> list[dict]:
        """Submit Anthropic batch and poll for results."""

        client = AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

        batch = await client.messages.batches.create(requests=requests)
        print(f"[Anthropic Batch] Created job: {batch.id}, status={batch.processing_status}")

        while True:
            b = await client.messages.batches.retrieve(batch.id)
            print(f"[Anthropic Batch] Status: {b.processing_status}")

            if b.processing_status == "ended":
                print("[Anthropic Batch] Completed! Downloading results...")
                try:
                    # Use the built-in results method to stream results
                    results = []
                    r = await client.messages.batches.results(batch.id)
                    async for result in  r:
                        # Convert to the format expected by your code
                        result_dict = {
                            "custom_id": result.custom_id,
                            "result": {
                                "type": result.result.type,
                            }
                        }
                        
                        if result.result.type == "succeeded":
                            result_dict["result"]["message"] = {
                                "content": [{"text": result.result.message.content[0].text}]
                            }
                        elif result.result.type == "errored":
                            result_dict["result"]["error"] = {
                                "type": result.result.error.type,
                                "message": getattr(result.result.error, 'message', str(result.result.error))
                            }
                        
                        results.append(result_dict)
                    
                    return results
                    
                except Exception as e:
                    print(f"[Anthropic Batch] Error downloading results: {e}")
                    return []

            elif b.processing_status in ["failed", "expired", "canceled"]:
                print(f"[Anthropic Batch] Job ended with status={b.processing_status}")
                return []

            await asyncio.sleep(10)  # poll every 10s


    async def score_pairs_batch(self, pairs: DatasetPairs) -> DatasetPairScoredPairs:
        """Score pairs in batch using OpenAI, Groq, and Anthropic with proper swap handling."""
        if not pairs.pairs:
            return DatasetPairScoredPairs(scored_pairs=[])

        random.seed("score")
        # Build batch payloads with swap tracking
        openai_batch, openai_swaps = self.build_openai_batch(pairs)
        groq_batch, groq_swaps = self.build_groq_batch(pairs)
        anthropic_batch, anthropic_swaps = self.build_anthropic_batch_request(pairs)

        # Submit batches concurrently
        import time

        start_time = time.time()
        print(f"Submitting batch pairs to OpenAI, Groq, and Anthropic at {start_time}...")
        openai_results, groq_results, anthropic_results = await asyncio.gather(
            self.submit_openai_batch(openai_batch),
            self.submit_groq_batch(groq_batch),
            self.submit_anthropic_batch(anthropic_batch),
        )
        end_time = time.time()
        print(f"Batch scoring completed in {end_time - start_time:.2f} seconds")

        groq_map = {r["custom_id"]: r for r in groq_results}
        openai_map = {r["custom_id"]: r for r in openai_results}
        anthropic_map = {r["custom_id"]: r for r in anthropic_results} if anthropic_results else {}

        scored_pairs: list[DatasetPairScoredPair] = []

        for idx, pair in enumerate(pairs.pairs):
            cid = f"{pair.pair_id}-{idx}"

            # --- OpenAI (structured response with swap correction) ---
            try:
                o_raw = openai_map[cid]["response"]["body"]["choices"][0]["message"]["content"]
                o_data = json.loads(o_raw)
                thought = "\n".join(o_data["thoughts"])
                score = float(o_data["score"])
                
                # Apply swap correction
                if openai_swaps.get(cid, False):
                    thought = f"(SWAPPED)\n{thought}"
                    score = -score
                    
                openai_score = DatasetPairScore(thought=thought, score=score)
            except (KeyError, json.JSONDecodeError, ValueError) as e:
                print(f"Error parsing OpenAI result for {cid}: {e}")
                openai_score = DatasetPairScore(thought="(OpenAI parsing error)", score=0.0)

            # --- Groq (structured response with swap correction) ---
            if cid in groq_map:
                try:
                    gq_raw = groq_map[cid]["response"]["body"]["choices"][0]["message"]["content"]
                    gq_data = json.loads(gq_raw)
                    thought = "\n".join(gq_data["thoughts"])
                    score = float(gq_data["score"])
                    
                    # Apply swap correction
                    if groq_swaps.get(cid, False):
                        thought = f"(SWAPPED)\n{thought}"
                        score = -score
                        
                    groq_score = DatasetPairScore(thought=thought, score=score)
                except (KeyError, json.JSONDecodeError, ValueError) as e:
                    print(f"Error parsing Groq result for {cid}: {e}")
                    groq_score = DatasetPairScore(thought="(Groq parsing error)", score=0.0)
            else:
                groq_score = DatasetPairScore(thought="(Groq returned no result)", score=0.0)

            # --- Anthropic (unstructured with swap correction) ---
            if cid in anthropic_map:
                anthropic_result = anthropic_map[cid]
                if anthropic_result["result"]["type"] == "succeeded":
                    a_raw = anthropic_result["result"]["message"]["content"][0]["text"]
                    a_score_match = re.search(r'<score>\s*([-+]?\d*\.\d+|\d+)\s*</score>', a_raw)
                    if not a_score_match:
                        a_score_match = re.search(r'(-?\d+(\.\d+)?)', a_raw)
                    
                    thought = a_raw
                    score = float(a_score_match.group(1)) if a_score_match else 0.0
                    
                    # Apply swap correction
                    if anthropic_swaps.get(cid, False):
                        thought = f"(SWAPPED)\n{thought}"
                        score = -score
                    
                    anthropic_score = DatasetPairScore(thought=thought, score=score)
                else:
                    error_type = anthropic_result["result"]["type"]
                    error_msg = anthropic_result["result"].get("error", {}).get("message", "")
                    anthropic_score = DatasetPairScore(
                        thought=f"(Anthropic request {error_type}: {error_msg})",
                        score=0.0,
                    )
            else:
                anthropic_score = DatasetPairScore(thought="(Anthropic returned no result)", score=0.0)

            scored_pairs.append(
                DatasetPairScoredPair(
                    pair=pair,
                    openai_score=openai_score,
                    groq_score=groq_score,
                    anthropic_score=anthropic_score,
                )
            )

        return DatasetPairScoredPairs(scored_pairs=scored_pairs)

    
    async def score_pairs(self, pairs: DatasetPairs) -> DatasetPairScoredPairs:
        scored_pairs = await tqdm_asyncio.gather(
            *[
                wrap_sem(self.score_pair_ensemble(pair), self.sem)
                for pair in pairs.pairs
            ],
            desc="Scoring Pairs",
        )
        return DatasetPairScoredPairs(scored_pairs=scored_pairs)
    
    def save_scores(self, scores: DatasetPairScoredPairs) -> None:
        with open(self.scores_path, "w") as f:
            f.write(scores.model_dump_json(indent=4))