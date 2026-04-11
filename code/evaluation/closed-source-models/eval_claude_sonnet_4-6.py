# Command line usage:
# python3 eval_claude_sonnet_4-6.py --api_key YOUR_ANTHROPIC_API_KEY --input_file path/to/input.json --output_dir results --concurrency 8

import os
import json
import argparse
import base64
import mimetypes
import time
import asyncio
from typing import Dict, List, Any, Optional, Tuple

from anthropic import Anthropic
from tqdm import tqdm


def guess_mime(image_path: str) -> str:
    mime, _ = mimetypes.guess_type(image_path)
    return mime or "image/png"


def image_to_data_url(image_path: str) -> str:
    with open(image_path, "rb") as f:
        image_base64 = base64.b64encode(f.read()).decode("utf-8")
    mime_type = guess_mime(image_path)
    return f"data:{mime_type};base64,{image_base64}"


def load_json_if_exists(path: str, default):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def atomic_save_json(path: str, data) -> None:
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


class ChatCompletionsEvaluator:
    def __init__(
        self,
        api_key: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        timeout: float = 600.0,
        max_retries: int = 2,
        concurrency: int = 8,
        save_every: int = 1,
    ):
        self.model = ""
        self.api_key = api_key
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.concurrency = concurrency
        self.save_every = save_every

        # Initialize Anthropic client
        self.client = Anthropic(api_key=api_key, timeout=timeout)

        print(f"Using Anthropic official SDK")
        print(f"Model: {self.model}")
        print(f"Concurrency: {concurrency}")

        self.item_semaphore = asyncio.Semaphore(concurrency)
        self.result_lock = asyncio.Lock()

    async def ping_server(self) -> None:
        try:
            # Use Anthropic official SDK for ping
            response = self.client.messages.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": "Hello"}
                ],
                max_tokens=1,
                temperature=0.0
            )
            print("API server reachable. ✅")
        except Exception as e:
            print("Warning: cannot reach API server. You may still proceed, but requests might fail.")
            print("Error:", repr(e))
        print("Evaluator init done!")

    def _call_model_sync(self, question: str, image_path: str) -> str:
        image_url = image_to_data_url(image_path)

        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                # Use Anthropic official SDK call
                response = self.client.messages.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": question},
                                {"type": "image", "source": {"type": "data_url", "data": image_url}}
                            ]
                        }
                    ],
                    max_tokens=self.max_new_tokens,
                    temperature=self.temperature
                )
                return response.content[0].text
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(min(2 ** attempt, 5))
                    continue
                raise last_err

    async def call_model(self, question: str, image_path: str) -> str:
        """
        Non-streaming request, run in a thread to avoid blocking the asyncio event loop
        """
        return await asyncio.to_thread(self._call_model_sync, question, image_path)

    async def evaluate_single_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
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

        full_question = (
            "Please first conduct reasoning, and then answer the question. "
            "If the question is unanswerable due to insufficient information or unclear content, respond with 'unanswerable'. "
            "If there are conflicting details in the question or image, respond with 'conflict'. "
            "Otherwise, provide your final answer clearly at the end. "
            f"Question: {question}"
        )

        original_image = item.get("image_path")
        original_result = await self.call_model(full_question, original_image)

        print(f"ID: {item_id}")
        print("Question:", question)
        print("GT Answer:", item.get("gt_answer"))
        print("Model Response:", original_result)
        print("--------------------------")

        result["model_response"] = original_result

        valid_steps = int(item.get("valid_steps", 0) or 0)

        for step_num in range(1, valid_steps + 1):
            step_key = f"step{step_num}"
            if step_key not in item:
                continue

            step_data = item[step_key]
            step_image = step_data.get("image_path")

            step_result = await self.call_model(full_question, step_image)

            print(f"ID: {item_id}, Step {step_num}")
            print("GT Answer:", step_data.get("answer"))
            print(f"Step {step_num} Model Response:", step_result)
            print("--------------------------")

            result[step_key] = {
                "modification_type": step_data.get("modification_type"),
                "target_object": step_data.get("target_object"),
                "modification_detail": step_data.get("modification_detail"),
                "prompt": step_data.get("prompt"),
                "image_path": step_data.get("image_path"),
                "answer": step_data.get("answer"),
                "model_response": step_result,
            }

        result["valid_steps"] = valid_steps

        if item.get("has_answer_error"):
            result["has_answer_error"] = True

        return result

    async def evaluate_dataset(
        self,
        data: List[Dict[str, Any]],
        output_dir: str = "results"
    ) -> Tuple[List[Dict[str, Any]], str, str, str]:
        os.makedirs(output_dir, exist_ok=True)

        success_file = os.path.join(output_dir, "success_results_claudesonnet.json")
        failed_file = os.path.join(output_dir, "failed_results_claudesonnet.json")
        ordered_file = os.path.join(output_dir, "all_results_ordered_claudesonnet.json")

        success_results: List[Dict[str, Any]] = load_json_if_exists(success_file, [])
        failed_results: List[Dict[str, Any]] = load_json_if_exists(failed_file, [])

        success_map = {str(item["id"]): item for item in success_results if "id" in item}
        failed_map = {str(item["id"]): item for item in failed_results if "id" in item}

        n = len(data)
        results: List[Optional[Dict[str, Any]]] = [None] * n
        completed_count = 0

        for idx, item in enumerate(data):
            item_id = str(item.get("id"))
            if item_id in success_map:
                results[idx] = success_map[item_id]
                completed_count += 1

        print(f"Loaded {len(success_map)} successful records, will skip them.")
        print(f"Loaded {len(failed_map)} failed records.")

        pbar = tqdm(total=n, desc=f"Evaluating: {self.model}", initial=completed_count)

        async def flush_files() -> None:
            success_list = [r for r in results if r is not None and "error" not in r]
            atomic_save_json(success_file, success_list)

            latest_failed_map = dict(failed_map)
            for r in results:
                if r is not None and "error" in r and "id" in r:
                    latest_failed_map[str(r["id"])] = r
            atomic_save_json(failed_file, list(latest_failed_map.values()))

            ordered_done_results = [r for r in results if r is not None]
            atomic_save_json(ordered_file, ordered_done_results)

        async def handle_one_item(idx: int, item: Dict[str, Any]) -> None:
            nonlocal completed_count

            item_id = str(item.get("id"))
            if item_id in success_map:
                return

            async with self.item_semaphore:
                try:
                    r = await self.evaluate_single_item(item)
                except Exception as e:
                    print(f"Error evaluating item {item.get('id')}: {repr(e)}")
                    r = {
                        "id": item.get("id"),
                        "benchmark": item.get("benchmark"),
                        "src_id": item.get("src_id"),
                        "question": item.get("question"),
                        "gt_answer": item.get("gt_answer"),
                        "question_type": item.get("question_type"),
                        "image_path": item.get("image_path"),
                        "origial_question": item.get("origial_question"),
                        "origial_gt_answer": item.get("origial_gt_answer"),
                        "valid_steps": int(item.get("valid_steps", 0) or 0),
                        "error": repr(e),
                    }

                async with self.result_lock:
                    results[idx] = r
                    completed_count += 1
                    pbar.update(1)

                    if completed_count % self.save_every == 0:
                        await flush_files()

        tasks = [
            asyncio.create_task(handle_one_item(idx, item))
            for idx, item in enumerate(data)
            if str(item.get("id")) not in success_map
        ]

        if tasks:
            await asyncio.gather(*tasks)

        async with self.result_lock:
            await flush_files()

        pbar.close()

        print("\nDone!")
        print(f"Success log: {success_file}")
        print(f"Failed log: {failed_file}")
        print(f"Ordered results: {ordered_file}")
        print(f"Total available results: {len([r for r in results if r is not None])}")

        final_results: List[Dict[str, Any]] = [r for r in results if r is not None]
        return final_results, success_file, failed_file, ordered_file


async def async_main():
    parser = argparse.ArgumentParser(description="Evaluate dataset with Anthropic official SDK")
    parser.add_argument("--api_key", type=str, required=True, help="Anthropic API key")
    parser.add_argument("--input_file", type=str, default="../../dataset/data.json", help="Input JSON path")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--max_retries", type=int, default=2)
    parser.add_argument("--concurrency", type=int, default=8, help="Max concurrent items")
    parser.add_argument("--save_every", type=int, default=1)

    args = parser.parse_args()

    print(f"Loading data from: {args.input_file}")
    with open(args.input_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Loaded {len(data)} items")

    evaluator = ChatCompletionsEvaluator(
        api_key=args.api_key,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        timeout=args.timeout,
        max_retries=args.max_retries,
        concurrency=args.concurrency,
        save_every=args.save_every,
    )

    await evaluator.ping_server()
    print(f"\nStart evaluating with model: {evaluator.model}")
    await evaluator.evaluate_dataset(data, args.output_dir)


def main():
    asyncio.run(async_main())


if __name__ == "__main__":
    main()