"""Qwen3-4B LoRA 推理 —— 文本续写（仅命令行参数）。

用法：
    python infer.py "要续写的开头"
"""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_NAME = "Qwen/Qwen3-4B"
SAVE_DIR   = "./output"

MAX_NEW_TOKENS = 256
TEMPERATURE    = 0.8
TOP_P          = 0.9
REPETITION_PENALTY = 1.1


def main():
    if len(sys.argv) < 2:
        print('用法: python infer.py "要续写的开头"')
        sys.exit(0)

    prompt = sys.argv[1]

    tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, SAVE_DIR)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            repetition_penalty=REPETITION_PENALTY,
        )

    generated = tokenizer.decode(
        outputs[0, input_len:], skip_special_tokens=True)

    print(prompt + generated)


if __name__ == "__main__":
    main()
