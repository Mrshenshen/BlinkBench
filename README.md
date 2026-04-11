# BlinkBench

## Introduction
This is the source code of "Blind to the Obvious: Benchmarking the Fine-Grained Visual Fragility of LVLMs"

![Intro](fig/zhexian.png)

## Blind to the Obvious: Benchmarking the Fine-Grained Visual Fragility of LVLMs
Our proposed BlinkBench is constructed to directly evaluate the perceptual capability of LVLMs, with particular emphasis on their fine-grained visual fragility. Starting from a curated set of seed images and open-ended questions, each seed is expanded into a multi-step editing trajectory with only one localized modification per step. The modified images are generated using text-guided image editing models and verified by human annotators.

![Intro](fig/fra-330_page_1.png)



## Motivation
![Motivation](fig/intro1-330_page_1.png)
Illustrative examples of existing problems: (a) GPT-5 fails on a perceptually elementary question, such as counting the number of circles forming a cartoonbeaver.  (Figure a). (b) After a small edit to the tiled pattern, GPT-5 fails to correctly determine the number of tiles required to complete the inner region.  (Figure b).

## Results
![Result](fig/table1.png)

![Result](fig/table2.png)




## Requirements
Install dependencies
```bash
pip install -r requirements.txt
```



### Models:

You need to prepare the following checkpoints of base models:

- Download [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct).
- Download [Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct).
- Download [Qwen3-VL-8B-Thinking](https://huggingface.co/Qwen/Qwen3-VL-8B-Thinking).
- Download [Qwen3-VL-32B-Thinking](https://huggingface.co/Qwen/Qwen3-VL-32B-Thinking).
- Download [InternVL3.5-8B](https://huggingface.co/OpenGVLab/InternVL3_5-8B).
- Download [InternVL3.5-38B](https://huggingface.co/OpenGVLab/InternVL3_5-38B).
- Download [GLM-4.6V-Flash](https://huggingface.co/zai-org/GLM-4.6V-Flash).
- Download [Kimi-VL-A3B-Thinking](https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking).
- Download [MiMo-VL-7B-RL](https://huggingface.co/XiaomiMiMo/MiMo-VL-7B-RL).
- Download [Llama-3.2-11B-Vision-Instruct](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct).
- Download [llava-v1.6-vicuna-7b](https://huggingface.co/liuhaotian/llava-v1.6-vicuna-7b).

## Usage Cases

### 1. Data generation
```bash
# If you want to generate data, please run the following commands
python generate_step_data.py
python generate_img.py
```

### 2. Model evaluation
```bash
# Closed-source-models
python val_gpt_5.py \
--api_key YOUR_OPENAI_API_KEY \
--input_file path/to/input.json \
--output_dir results \
--concurrency 8

# Open-source-models
python eval_vllm_con.py \
  --model "path/to/models/Qwen3-VL-32B-Thinking" \
  --base_url "http://127.0.0.1:8000/v1" \
  --input_file "../../data.json" \
  --output_dir "results" \
  --concurrency 8
```
### 3. Evaluate results
```bash
python cal_acc.py /path/to/your_model_eval_result.json
```