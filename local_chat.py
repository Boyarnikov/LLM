# -*- coding: utf-8 -*-
"""Чат с моделью в самом Python: тот же диалог, что в chat.py, но без Ollama и HTTP.

Первый запуск скачивает диалоговую модель Qwen2.5-0.5B-Instruct (около 1 ГБ)
в кэш Hugging Face. Один вопрос из командной строки — и выход:
    python local_chat.py "Привет! Кто ты?"
"""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL).to(device).eval()
print(f"модель {MODEL} живёт в этом процессе Python; устройство: {device}")


def turn(history: list[dict], user_text: str) -> list[dict]:
    """Один оборот диалога: возвращает новую историю. Памяти нет — есть список."""
    history = history + [{"role": "user", "content": user_text}]
    inputs = tok.apply_chat_template(history, return_tensors="pt", add_generation_prompt=True)
    with torch.no_grad():
        output = model.generate(**inputs.to(device), max_new_tokens=120, do_sample=False,
                                pad_token_id=tok.eos_token_id)
    answer = tok.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    print("Модель:", answer)
    print(f"   (в модель ушло {inputs['input_ids'].shape[1]} токенов)")
    return history + [{"role": "assistant", "content": answer}]


history = []
if len(sys.argv) > 1:                            # один вопрос — и выйти
    turn(history, " ".join(sys.argv[1:]))
else:
    print("Пустая строка — выход.")
    while True:
        try:
            user_text = input("Вы: ").strip()
        except EOFError:                         # ввод кончился (Ctrl+D / Ctrl+Z)
            break
        if not user_text:
            break
        history = turn(history, user_text)
