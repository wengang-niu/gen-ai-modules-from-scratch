from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

base_model_path = "Qwen/Qwen3-4B-Instruct-2507"  # 基座模型，与训练一致
adapter_path = "./output"  # 手写循环 sft_trainer.py 保存到此，非 Trainer 的 checkpoint-100

tokenizer = AutoTokenizer.from_pretrained(base_model_path, use_fast=False)
model = AutoModelForCausalLM.from_pretrained(base_model_path, torch_dtype=torch.bfloat16)  # bf16 与训练一致
model = PeftModel.from_pretrained(model, adapter_path)
model = model.merge_and_unload()  # 可选：合并 LoRA 回基座，推理更快
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()


def generate(messages):
    """按对话历史生成回复；与训练 build_samples 一致：无 system，add_generation_prompt=True 停在回答前。"""
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            repetition_penalty=1.05,
        )

    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]  # 只解码新增部分
    return tokenizer.decode(generated_ids, skip_special_tokens=True)  #token id → 文本


if __name__ == "__main__":
    print(generate([{"role": "user", "content": "天空为什么是蓝色的？"}]))  # 单轮示例

    history = []  # 多轮示例：累积历史，每次带上之前对话
    while True:
        user_input = input("\n用户: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break
        history.append({"role": "user", "content": user_input})
        reply = generate(history)
        history.append({"role": "assistant", "content": reply})
        print(f"\n助手: {reply}")
