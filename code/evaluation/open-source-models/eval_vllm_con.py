
"""
CUDA_VISIBLE_DEVICES=0,1 vllm serve "path/to/models/Qwen3-VL-32B-Thinking" \
  --tensor-parallel-size 2 \
  --limit-mm-per-prompt.video 0 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.9 \
  --host 0.0.0.0 --port 8000
"""
"""
python eval_qwen3_vllm.py \
  --model "path/to/models/Qwen3-VL-32B-Thinking" \
  --base_url "http://127.0.0.1:8000/v1" \
  --input_file "../../data.json" \
  --output_dir "results_new_qwen"
"""


import os
import json
import argparse
import base64
import mimetypes
import asyncio
from typing import Dict, List, Any, Tuple, Optional
from datetime import datetime
from tqdm import tqdm

# OpenAI SDK (vLLM OpenAI-compatible server)
from openai import OpenAI


def guess_mime(image_path: str) -> str:
    mime, _ = mimetypes.guess_type(image_path)
    # fallback
    return mime or "image/png"


def image_to_data_url(image_path: str) -> str:
    """
    Read local image and convert to data URL for OpenAI-compatible multimodal input.
    """
    mime = guess_mime(image_path)
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


class LocalModelEvaluator:
    """
    vLLM client-based evaluator (OpenAI-compatible).
    """

    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str = "EMPTY",
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        timeout: float = 600.0,
        max_retries: int = 2,
        concurrency: int = 8,
    ):
        """
        Args:
            model: model name/path used by vLLM server (often the same as serve path)
            base_url: vLLM server endpoint, e.g. http://127.0.0.1:8000/v1
            api_key: any string works for vLLM; use "EMPTY"
            max_new_tokens: max tokens for generation (OpenAI uses max_tokens)
            temperature: set 0 for deterministic (like do_sample=False)
            timeout: request timeout seconds
            max_retries: retry count for transient errors
            concurrency: max number of concurrent requests
        """
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.concurrency = concurrency

        print(f"Using vLLM OpenAI-compatible server: {base_url}")
        print(f"Model: {model}")
        print(f"Concurrency: {concurrency}")

        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
        )

        # Concurrency controls
        self.item_semaphore = asyncio.Semaphore(concurrency)
        self.result_lock = asyncio.Lock()

        # Optional: quick ping
        try:
            _ = self.client.models.list()
            print("vLLM server reachable. ✅")
        except Exception as e:
            print("Warning: cannot list models from server. You may still proceed, but requests might fail.")
            print("Error:", repr(e))

        print("Evaluator init done!")

    def call_model_sync(self, question: str, image_path: str) -> str:
        """
        Call vLLM server with a single image + text (synchronous).
        """
        data_url = image_to_data_url(image_path)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": question},
                ],
            }
        ]

        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                )
                return resp.choices[0].message.content
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    continue
                raise last_err

    async def call_model(self, question: str, image_path: str) -> str:
        """
        Call vLLM server with a single image + text (asynchronous).
        """
        return await asyncio.to_thread(self.call_model_sync, question, image_path)

    async def evaluate_single_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate one item: original + valid steps (asynchronous).
        """
        item_id = item.get("id")
        question = item.get("question")

        result = {
            "id": item_id,
            "benchmark": item.get("benchmark"),
            "src_id": item.get("src_id"),
            "question": question,
            "gt_answer": item.get("gt_answer"),
            "question_type": item.get("question_type"),
            "image_path": item.get("image_path"),
            "origial_question": item.get("origial_question"),
            "origial_gt_answer": item.get("origial_gt_answer"),
        }

        # unified prompt
        full_question = (
            "Please first conduct reasoning, and then answer the question. "
            "If the question is unanswerable due to insufficient information or unclear content, respond with 'unanswerable'. "
            "If there are conflicting details in the question or image, respond with 'conflict'. "
            "Otherwise, provide your final answer clearly at the end. "
            f"Question: {question}"
        )

        # original
        original_image_path = item.get("image_path")
        original_result = await self.call_model(full_question, original_image_path)

        print(f"ID: {item_id}")
        print("Question:", question)
        print("GT Answer:", item.get("gt_answer"))
        print("Model Response:", original_result)
        print("--------------------------")

        result["model_response"] = original_result

        # steps
        valid_steps = int(item.get("valid_steps", 0) or 0)

        for step_num in range(1, valid_steps + 1):
            step_key = f"step{step_num}"
            if step_key not in item:
                continue

            step_data = item[step_key]
            step_image_path = step_data.get("image_path")

            step_eval_result = await self.call_model(full_question, step_image_path)

            print(f"ID: {item_id}, Step {step_num}")
            print("GT Answer:", step_data.get("answer"))
            print(f"Step {step_num} Model Response:", step_eval_result)
            print("--------------------------")

            step_result = {
                "modification_type": step_data.get("modification_type"),
                "target_object": step_data.get("target_object"),
                "modification_detail": step_data.get("modification_detail"),
                "prompt": step_data.get("prompt"),
                "image_path": step_data.get("image_path"),
                "answer": step_data.get("answer"),
                "model_response": step_eval_result,
            }
            result[step_key] = step_result

        result["valid_steps"] = valid_steps

        if item.get("has_answer_error"):
            result["has_answer_error"] = True

        return result

    async def evaluate_dataset(self, data: List[Dict[str, Any]], output_dir: str = "results") -> Tuple[List[Dict[str, Any]], str]:
        """
        Evaluate dataset; save after each item (asynchronous with concurrency).
        """
        os.makedirs(output_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Safe file name from model string
        model_name = os.path.basename(self.model.rstrip("/")) or "model"
        model_name = model_name.replace(" ", "_")

        output_file = os.path.join(output_dir, f"result_{model_name}_{timestamp}.json")

        results: List[Optional[Dict[str, Any]]] = [None] * len(data)
        completed_count = 0

        async def handle_one_item(idx: int, item: Dict[str, Any]) -> None:
            nonlocal completed_count
            item_id = str(item.get("id"))
            async with self.item_semaphore:
                try:
                    r = await self.evaluate_single_item(item)
                except Exception as e:
                    print(f"Error evaluating item {item_id}: {repr(e)}")
                    return
                async with self.result_lock:
                    results[idx] = r
                    completed_count += 1
                    if completed_count % 1 == 0:  # Save every 1 item
                        final_results = [r for r in results if r is not None]
                        with open(output_file, "w", encoding="utf-8") as f:
                            json.dump(final_results, f, ensure_ascii=False, indent=2)

        tasks = [asyncio.create_task(handle_one_item(idx, item)) for idx, item in enumerate(data)]
        if tasks:
            await asyncio.gather(*tasks)

        final_results: List[Dict[str, Any]] = [r for r in results if r is not None]
        return final_results, output_file


async def async_main():
    parser = argparse.ArgumentParser(description="Use vLLM (OpenAI-compatible server) to evaluate dataset")

    parser.add_argument(
        "--model",
        type=str,
        default="",
        help="Model name/path as recognized by vLLM server (usually same as serve path)",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default="http://127.0.0.1:8000/v1",
        help="vLLM OpenAI-compatible base url, e.g. http://127.0.0.1:8000/v1",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default="EMPTY",
        help="API key for OpenAI SDK (vLLM ignores it; use EMPTY)",
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default="",
        help="Input JSON path",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results",
        help="Output directory",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=2048,
        help="Max tokens for generation (OpenAI max_tokens)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Temperature (0.0 for deterministic)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Request timeout seconds",
    )
    parser.add_argument(
        "--max_retries",
        type=int,
        default=2,
        help="Retries for transient request errors",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Max concurrent requests",
    )

    args = parser.parse_args()

    print(f"Loading data from: {args.input_file}")
    with open(args.input_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Loaded {len(data)} items")

    evaluator = LocalModelEvaluator(
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        timeout=args.timeout,
        max_retries=args.max_retries,
        concurrency=args.concurrency,
    )

    print(f"\nStart evaluating with vLLM model: {args.model}")
    results, output_file = await evaluator.evaluate_dataset(data, args.output_dir)

    print("\nDone!")
    print(f"Saved to: {output_file}")
    print(f"Total evaluated items: {len(results)}")

    total_steps = 0
    for r in results:
        total_steps += int(r.get("valid_steps", 0) or 0)
    print(f"Total steps: {total_steps}")


def main():
    asyncio.run(async_main())


if __name__ == "__main__":
    main()