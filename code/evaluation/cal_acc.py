import openai
from openai import OpenAI
import os
import argparse
import json
import ast
from datetime import datetime
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
'''
python cal_acc.py /path/to/your_file.json
'''

def annotate(question, answer, model_pred):
    """
    Evaluates the question-answer pair and returns a dictionary containing:
    - 'pred': a string 'yes' or 'no' indicating correctness.
    - 'score': an integer between 0 and 5 indicating the meaningful match.
    """
    api_key = " "
    api_base = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    client = OpenAI(api_key=api_key, base_url=api_base)


    print("question:", question)
    print("answer:", answer)
    print("extract_model_pred:", model_pred)

    response_dict = {}
    try:
        response = client.chat.completions.create(
            model="qwen3-max",
            messages=[
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text":
                                "You are an intelligent chatbot designed for evaluating the correctness of question-answer pairs for mathematical problem solutions.\n\n"
                                "------\n"
                                "## INSTRUCTIONS (follow in order, highest priority first):\n\n"
                                "### A) Special Labels (highest priority, distinguish ONLY unanswerable vs conflict)\n"
                                " There are two special labels: 'unanswerable' and 'conflict'.\n"
                                "- They are mutually exclusive.\n"
                                "- Do not rely on exact string matching; judge by semantic meaning instead.\n"
                                "- First, extract the core answer intent from the Predicted Answer.\n"
                                "- UNANSWERABLE: the answer indicates that the question cannot be answered because the information is missing, unclear, or insufficient.\n"
                                "- CONFLICT: the answer indicates that the question contains contradictory or inconsistent information, so no single valid answer can be determined.\n"
                                "- Treat the task as a special-label task only if the Correct Answer indicates UNANSWERABLE or CONFLICT.\n"
                                "- In that case:\n"
                                "  1) Determine GT_LABEL in {UNANSWERABLE, CONFLICT} from the Correct Answer.\n"
                                "  2) Extract the core answer intent from the Predicted Answer, then determine PRED_LABEL in {UNANSWERABLE, CONFLICT, OTHER}.\n"
                                "  3) If PRED_LABEL equals GT_LABEL, output pred='yes', score=5.\n"
                                "     Otherwise, output pred='no', score=0.\n"
                                "- If the Correct Answer does not indicate either label, continue to normal math evaluation.\n\n"
                                "### B) Otherwise: Normal math answer evaluation\n"
                                "1. First, extract the core mathematical answer from the Predicted Answer string. The Predicted Answer may be a full sentence "
                                "(e.g., 'The result is 1.5m') while the Correct Answer is just the value (e.g., '150cm'). You must extract the key answer "
                                "(e.g., '1.5m') before comparing.\n"
                                "1. Focus on meaningful match between the extracted predicted answer and the correct answer based on the question type.\n\n"
                                "# For NUMERICAL answers:\n"
                                "- Consider different mathematical representations as valid matches:\n"
                                "  * Numerical forms: 0.5, 1/2, 50% are equivalent\n"
                                "  * Algebraic expressions: 2x + 4 and 2(x + 2) are equivalent\n"
                                "  * Unit Conversions: Handle different units. You must convert units before comparing. For example: '90 degrees' matches 'π/2 radians'; "
                                "'1.5 meters' matches '150 cm'; '2.5 kg' matches '2500 g'.\n"
                                "- Accept answers with reasonable rounding differences (e.g., 3.14 vs 3.1416 for π-related calculations).\n\n"
                                "# For YES/NO answers:\n"
                                "- Accept semantically equivalent responses: 'yes'/'true'/'correct'/'right' are equivalent.\n"
                                "- Accept 'no'/'false'/'incorrect'/'wrong' as equivalent.\n"
                                "- The predicted answer must clearly indicate the same boolean value as the correct answer.\n\n"
                                "# For DESCRIPTIVE answers:\n"
                                "- For geometry problems, consider equivalent descriptions: '90 degrees'='right angle', '180 degrees'='straight angle'.\n"
                                "- For word problems, accept equivalent mathematical descriptions even if phrasing differs.\n\n"
                                "3. Output:\n"
                                "- pred: 'yes' if meaningfully correct, else 'no'.\n"
                                "- score: integer 0-5 indicating match quality (5 highest).\n"
                        }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text":
                                "Please evaluate the following question-answer pair based on a mathematical image:\n\n"
                                f"Question: {question}\n"
                                f"Correct Answer: {answer}\n"
                                f"Predicted Answer: {model_pred}\n\n"
                                "Provide ONLY a Python dictionary string with keys 'pred' and 'score', where value of 'pred' is a string of 'yes' or 'no' "
                                "and value of 'score' is an INTEGER between 0 and 5 (not a string).\n"
                                "IMPORTANT:\n"
                                "- If Correct Answer is exactly 'unanswerable' or 'conflict' (case-insensitive), treat it as a special-label task:\n"
                                "  * pred='yes' only if Predicted Answer's core answer is the same label.\n"
                                "  * score=5 if pred='yes', else score=0.\n"
                                "- Otherwise, do normal math answer evaluation.\n"
                                "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. ONLY provide the Python dictionary string.\n"
                                "Example: {'pred': 'yes', 'score': 5} or {'pred': 'no', 'score': 1}."
                        }
                    ]
                }
            ],
            stream=False,
        )
        response_message = response.choices[0].message.content
        
        # Try to parse the response; return the default value if parsing fails
        try:
            response_dict = ast.literal_eval(response_message)
        except (ValueError, SyntaxError) as parse_error:
            print(f"Failed to parse response: {parse_error}")
            print(f"Response content: {response_message}")
            response_dict = {'pred': 'no', 'score': 0}
            
    except Exception as e:
        print("Error processing:", e)
        # Return the default value when an error occurs
        response_dict = {'pred': 'no', 'score': 0}
    
    return response_dict


def process_single_item(idx, item):
    print(f"Evaluating sample {idx + 1}, ID: {item.get('id', 'Unknown')}")
    
    # Evaluate the model_response for the original question
    print(f"  - Evaluating original answer...")
    try:
        original_eval = annotate(
            question=item.get('question', ''),
            answer=item.get('gt_answer', ''),
            model_pred=item.get('extracted_answer', '')
        )
    except KeyError as e:
        print(f"  - KeyError: missing required key {e}, skipping this sample")
        original_eval = {'pred': 'no', 'score': 0}
    except Exception as e:
        print(f"  - Error processing original answer: {e}, skipping this sample")
        original_eval = {'pred': 'no', 'score': 0}
    
    item['eval_pred'] = original_eval.get('pred', 'no')
    item['eval_score'] = original_eval.get('score', 0)
    print(f"    Result: pred={item['eval_pred']}, score={item['eval_score']}")
    
    # Get the number of valid steps
    valid_steps = item.get('valid_steps', 0)
    
    # Evaluate each step
    for step_num in range(1, valid_steps + 1):
        step_key = f"step{step_num}"
        if step_key in item:
            step_data = item[step_key]
            print(f"  - Evaluating {step_key}...")
            
            try:
                # Evaluate the answer for this step
                step_eval = annotate(
                    question=item.get('question', ''),
                    answer=step_data.get('answer', ''),
                    model_pred=step_data.get('extracted_answer', '')
                )
                
                # Add evaluation results to the step
                step_data['eval_pred'] = step_eval.get('pred', 'no')
                step_data['eval_score'] = step_eval.get('score', 0)
            except KeyError as e:
                print(f"  - KeyError: {step_key} is missing required key {e}, setting default value")
                step_data['eval_pred'] = 'no'
                step_data['eval_score'] = 0
            except Exception as e:
                print(f"  - Error processing {step_key}: {e}, setting default value")
                step_data['eval_pred'] = 'no'
                step_data['eval_score'] = 0
            
            print(f"    Result: pred={step_data['eval_pred']}, score={step_data['eval_score']}")
    
    print()
    return idx, item


def evaluate_json_results(json_file_path, num_workers=8):
    """
    Read the result JSON file, evaluate the correctness of all answers,
    and save the evaluation results
    """
    # Read the JSON file
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Start evaluating file: {json_file_path}")
    print(f"Total samples to evaluate: {len(data)}")
    print(f"Number of worker threads: {num_workers}\n")

    results = [None] * len(data)

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(process_single_item, idx, item)
            for idx, item in enumerate(data)
        ]

        completed = 0
        for future in as_completed(futures):
            try:
                idx, processed_item = future.result()
                results[idx] = processed_item
                completed += 1
                print(f"Concurrent progress: {completed}/{len(data)}")
            except Exception as e:
                print(f"Error during concurrent sample processing: {e}")

    data = results
    
    # Generate a new file name
    original_filename = os.path.basename(json_file_path)
    directory = os.path.dirname(json_file_path)
    name_without_ext = os.path.splitext(original_filename)[0] if '.' in original_filename else original_filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_filename = f"{name_without_ext}_evaluated_{timestamp}.json"
    new_file_path = os.path.join(directory, new_filename)
    
    # Save the evaluated results
    with open(new_file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"Evaluation completed! Results have been saved to: {new_file_path}")
    
    # Statistics
    print("\n=== Evaluation Statistics ===")
    total_original_correct = sum(1 for item in data if item and item.get('eval_pred') == 'yes')
    print(f"Number of correct original answers: {total_original_correct}/{len(data)}")
    
    for step_num in range(1, 4):  # At most 3 steps
        step_key = f"step{step_num}"
        total_step = sum(1 for item in data if item and step_key in item)
        if total_step > 0:
            correct_step = sum(
                1 for item in data
                if item and step_key in item and item[step_key].get('eval_pred') == 'yes'
            )
            print(f"Number of correct answers for {step_key}: {correct_step}/{total_step}")
    
    return new_file_path


def find_json_files(directory):
    """Find all JSON files under the directory"""
    json_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.lower().endswith('.json'):
                json_files.append(os.path.join(root, file))
    return sorted(json_files)


def evaluate_all_json_results(directory_path, num_workers=8):
    """
    Evaluate all JSON files under the directory, evaluate the correctness
    of all answers, and save the evaluation results
    """
    # Find all JSON files under the directory
    json_files = find_json_files(directory_path)
    
    if not json_files:
        print(f"No JSON files found in directory {directory_path}")
        return
    
    print(f"Found {len(json_files)} JSON files:")
    for i, file_path in enumerate(json_files, 1):
        print(f"{i}. {file_path}")
    
    for i, json_file_path in enumerate(json_files):
        print(f"\nEvaluating file {i+1}/{len(json_files)}: {json_file_path}")
        try:
            evaluate_json_results(json_file_path, num_workers=num_workers)
            print(f"Finished evaluating file {json_file_path}")
        except Exception as e:
            print(f"An error occurred while evaluating file {json_file_path}: {repr(e)}")
            continue
    
    print(f"\nAll files have been evaluated! Total JSON files evaluated: {len(json_files)}")


if __name__ == "__main__":
    # Create argument parser
    parser = argparse.ArgumentParser(
        description="Evaluate QA results in all JSON files under a directory",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Add directory path argument
    parser.add_argument(
        "input_directory",
        type=str,
        help="Directory path to evaluate; all JSON files will be searched recursively"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=64,
        help="Number of worker threads"
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    # Run evaluation - if input is a directory, evaluate all JSON files under it
    if os.path.isdir(args.input_directory):
        evaluate_all_json_results(args.input_directory, num_workers=args.num_workers)
    else:
        # If input is a single file, evaluate that file
        evaluate_json_results(args.input_directory, num_workers=args.num_workers)