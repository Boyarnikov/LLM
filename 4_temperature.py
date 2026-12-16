# -*- coding: utf-8 -*-
"""§4. Температура: откуда берётся случайность.

Скрипт занятия 1 «Что такое LLM», собран из ячеек practice.ipynb.
Руками не править: правки вносят в ноутбук курса, затем выполняют python refresh.py.
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")     # кириллица корректна в любом терминале и файле


from transformers import AutoTokenizer

BASE = "Qwen/Qwen2.5-0.5B"                 # базовая модель: «продолжатель текста»
INSTRUCT = "Qwen/Qwen2.5-0.5B-Instruct"    # та же после дообучения на диалогах — занятие 2

tok = AutoTokenizer.from_pretrained(BASE)  # первый раз скачивает словарь (несколько МБ)
print("размер словаря:", tok.vocab_size)


import torch
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(BASE)  # первый раз качает ~1 ГБ
model.eval()                                         # режим «только отвечать»

count = sum(p.numel() for p in model.parameters())
weight = sum(p.numel() * p.element_size() for p in model.parameters())
print(f"параметров: {count / 1e6:.0f} млн")
print(f"весов: {weight / 2**20:.0f} МБ — это и есть «файл с числами»")


def next_tokens_heated(prompt: str, temperature: float, k: int = 3) -> list[tuple[str, float]]:
    """Топ-k при заданной температуре: оценки делятся на temperature."""
    inputs = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1].float()
    probabilities = (logits / temperature).softmax(-1)
    best = probabilities.topk(k)
    return [(tok.decode([i]), p) for p, i in zip(best.values.tolist(), best.indices.tolist())]


for temperature in (0.5, 1.0, 2.0):
    row = ", ".join(f"{token!r}={p:.1%}"
                    for token, p in next_tokens_heated("The capital of France is", temperature))
    print(f"temperature={temperature:<4} {row}")


def generate(prompt: str, temperature: float | None = None, new_tokens: int = 10,
             seed: int | None = None) -> str:
    """Продолжение текста. temperature=None — жадный выбор самого вероятного токена."""
    inputs = tok(prompt, return_tensors="pt")
    options = {"do_sample": temperature is not None, "pad_token_id": tok.eos_token_id}
    if temperature is not None:
        # top_k=0 — не отбрасывать редкие токены: по умолчанию transformers
        # оставляет 50 самых вероятных, а нам нужна ровно одна ручка — температура
        options.update(temperature=temperature, top_k=0)
        if seed is not None:
            torch.manual_seed(seed)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=new_tokens, **options)
    return tok.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


print("жадно, 4 раза:            ", [generate("Жил-был") for _ in range(4)])
print("temperature=0.8, 4 старта:", [generate("Жил-был", temperature=0.8, seed=seed) for seed in range(4)])
print("temperature=1.5, 4 старта:", [generate("Жил-был", temperature=1.5, seed=seed) for seed in range(4)])
