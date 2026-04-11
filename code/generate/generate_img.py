import os
import json
import base64
import io
from datetime import datetime
from tqdm import tqdm
from PIL import Image
from google import genai
from google.genai import types
from prompt import GEMINI_API_KEY

os.environ["CUDA_VISIBLE_DEVICES"] = "2"


json_dir = "path/to/data_step.json.json"
output_dir = "./outputs"
image_save_dir = os.path.join(output_dir, "generated_images")
log_file = os.path.join(output_dir, "generation_failures.jsonl")
progress_file = os.path.join(output_dir, "generation_progress.json")

os.makedirs(image_save_dir, exist_ok=True)

# Initialize Gemini client
client = genai.Client(api_key=GEMINI_API_KEY)


def encode_image(image_path):
    """Encode an image file into a base64 string."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def log_failure(log_path, item_id, step, error_msg):
    """Append one failed generation record to a JSONL log file."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = {
        "timestamp": timestamp,
        "item_id": item_id,
        "step": step,
        "error": error_msg
    }

    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")


def load_progress(progress_path):
    """Load the saved progress file if it exists."""
    if os.path.exists(progress_path):
        with open(progress_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_progress(progress_path, progress_data):
    """Save the current progress to disk."""
    with open(progress_path, "w", encoding="utf-8") as f:
        json.dump(progress_data, f, ensure_ascii=False, indent=2)


def get_mime_type(image_path):
    """Infer image MIME type from file extension."""
    ext = os.path.splitext(image_path)[1].lower()
    if ext in [".jpg", ".jpeg"]:
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    if ext == ".webp":
        return "image/webp"
    return "image/jpeg"


def extract_image_from_response(response):
    """
    Extract image bytes from Gemini response.
    The response may contain multiple parts, including text and image parts.
    """
    try:
        if not hasattr(response, "candidates") or not response.candidates:
            return None, "No candidates found in response"

        for candidate in response.candidates:
            content = getattr(candidate, "content", None)
            if content is None:
                continue

            parts = getattr(content, "parts", None)
            if not parts:
                continue

            for part in parts:
                inline_data = getattr(part, "inline_data", None)
                if inline_data and getattr(inline_data, "data", None):
                    return inline_data.data, None

        return None, "No image data found in response parts"

    except Exception as e:
        return None, f"Failed to extract image from response: {str(e)}"


def extract_text_from_response(response):
    """Extract all text parts from Gemini response for debugging."""
    texts = []
    try:
        if not hasattr(response, "candidates") or not response.candidates:
            return ""

        for candidate in response.candidates:
            content = getattr(candidate, "content", None)
            if content is None:
                continue

            parts = getattr(content, "parts", None)
            if not parts:
                continue

            for part in parts:
                text = getattr(part, "text", None)
                if text:
                    texts.append(text)

    except Exception:
        return ""

    return "\n".join(texts).strip()


def generate_image(image_path, prompt, generated_image_path):
    """
    Generate or edit an image with Gemini native image generation.
    This function keeps the original workflow: input image + text prompt -> output image.
    """
    try:
        mime_type = get_mime_type(image_path)

        with open(image_path, "rb") as f:
            image_bytes = f.read()

        response = client.models.generate_content(
            model="gemini-2.5-flash-image",
            contents=[
                types.Part.from_text(text=prompt),
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
            ],
            config=types.GenerateContentConfig(
                response_modalities=["TEXT", "IMAGE"]
            )
        )

        image_data, err = extract_image_from_response(response)

        if image_data:
            try:
                image = Image.open(io.BytesIO(image_data))
                image.save(generated_image_path)
                print(f"Image saved to: {generated_image_path}")
                return True, None
            except Exception as e:
                error_msg = f"Failed to decode or save generated image: {str(e)}"
                print(error_msg)
                return False, error_msg

        text_result = extract_text_from_response(response)
        if text_result:
            error_msg = f"Model returned text but no image: {text_result}"
        else:
            error_msg = f"No image returned. Detail: {err}"

        print(error_msg)
        return False, error_msg

    except Exception as e:
        error_msg = f"Generation error: {str(e)}"
        print(error_msg)
        return False, error_msg


def main(input_json_path):
    """Run multi-step image generation and save progress incrementally."""
    progress = load_progress(progress_file)

    with open(input_json_path, "r", encoding="utf-8") as f:
        input_data = json.load(f)

    for step in tqdm(range(1, 4), desc="Processing Steps"):
        for item in tqdm(input_data, desc=f"Step {step} Items", total=len(input_data)):
            item_id = str(item["id"])
            progress_key = f"{item_id}_step{step}"

            # Skip items that have already been completed
            if progress.get(progress_key, False):
                print(f"Skipping completed item: {item_id} - Step {step}")
                continue

            # Determine the input image path for the current step
            if step == 1:
                image_path = item["image_path"]
            else:
                image_path = os.path.join(image_save_dir, f"{item_id}_{step - 1}.png")
                if not os.path.exists(image_path):
                    error_msg = f"Previous step image does not exist: {image_path}"
                    print(error_msg)
                    log_failure(log_file, item_id, step, error_msg)
                    continue

            # Check whether the current input image exists
            if not os.path.exists(image_path):
                error_msg = f"Input image does not exist: {image_path}"
                print(error_msg)
                log_failure(log_file, item_id, step, error_msg)
                continue

            # Read the edit prompt for the current step
            prompt = item[f"step{step}"]["prompt"]
            generated_image_path = os.path.join(image_save_dir, f"{item_id}_{step}.png")

            # Run image generation
            success, error = generate_image(image_path, prompt, generated_image_path)

            if success:
                progress[progress_key] = True
                save_progress(progress_file, progress)
            else:
                log_failure(log_file, item_id, step, error)

    print("\nProcessing finished.")
    print(f"Failure log: {log_file}")
    print(f"Progress file: {progress_file}")


if __name__ == "__main__":
    main(json_dir)