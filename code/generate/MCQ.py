import os
import json
import re
from tqdm import tqdm
import google.generativeai as genai
from prompt import CONVERT_QUESTION_PROMPT, GEMINI_API_KEY

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

json_dir = "/path/to/your/json/source_data.json"
results_dir = "/path/to/results/results.json"

# Configure Gemini API with your API key
genai.configure(api_key=GEMINI_API_KEY)

# Initialize Gemini 2.5 Pro model with optional generation settings
model = genai.GenerativeModel(
    "gemini-2.5-pro",
    generation_config={
        "temperature": 0.2,
        "top_p": 0.9,
        "max_output_tokens": 1024
    }
)


def parse_convert_text(text):
    """
    Parse model output and extract JSON content.
    Supports:
    1. JSON wrapped inside ```json code block
    2. Raw JSON string in plain text
    """
    try:
        # Try extracting JSON from code block format
        json_match = re.search(r'```json\s*(\{.*?\})\s*```', text, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(1))

        # Try extracting JSON directly from text
        text = text.strip()
        json_match = re.search(r'(\{.*\})', text, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(1))

        print(f"Warning: Could not find JSON in text: {text[:100]}...")
        return None

    except json.JSONDecodeError as e:
        print(f"Error parsing JSON: {e}")
        print(f"Text content: {text[:200]}...")
        return None


def single_infer(question, answer, prompt=CONVERT_QUESTION_PROMPT):
    """
    Perform a single inference call to Gemini model.
    Converts a multiple-choice question into a new format.
    """

    # Construct input prompt
    text = f"""{CONVERT_QUESTION_PROMPT}
**Question**: {question}
**Answer**: {answer}
"""

    try:
        # Call Gemini API
        response = model.generate_content(text)
        return response.text

    except Exception as e:
        print(f"Error during Gemini inference: {e}")
        return ""


def infer():
    """
    Main inference loop:
    - Load input JSON
    - Convert multi-choice questions
    - Save results incrementally
    """

    with open(json_dir, "r", encoding="utf-8") as f:
        input_data = json.load(f)

    results = []
    count = 0

    for item in tqdm(input_data, desc="Running inference"):

        question_type = item.get('question_type', '')

        # Process only multi-choice questions
        if question_type == 'multi_choice':

            # Store original question and answer
            item['orginal_question'] = item['question']
            item['orginal_gt_answer'] = item['gt_answer']

            # Run inference
            convert_text = single_infer(item['question'], item['gt_answer'])

            print(f"Original Question: {item['question']}")
            print(f"Original Answer: {item['gt_answer']}")

            count += 1

            # Parse model output
            parse_json = parse_convert_text(convert_text)

            print(f"Raw Model Output: {convert_text}")

            # Update question and answer if parsing succeeds
            if parse_json is not None:
                item['question'] = parse_json.get('question', item['question'])
                item['gt_answer'] = parse_json.get('answer', item['gt_answer'])

                print(f"Converted Question: {item['question']}")
                print(f"Converted Answer: {item['gt_answer']}")

        else:
            # For non-multi-choice questions, set original fields to None
            item['orginal_question'] = None
            item['orginal_gt_answer'] = None

        results.append(item)

        # Save results after each item (incremental saving)
        with open(results_dir, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=4)

        print(f"Total multi_choice questions: {count}")


if __name__ == "__main__":
    infer()