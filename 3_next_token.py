# -*- coding: utf-8 -*-
"""§3. Модель в процессе: следующий токен.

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


def next_tokens(prompt: str, k: int = 5) -> list[tuple[str, float]]:
    """Топ-k продолжений: какие токены модель считает вероятными следующими."""
    inputs = tok(prompt, return_tensors="pt")
    with torch.no_grad():                        # не учимся: градиенты не нужны
        logits = model(**inputs).logits[0, -1]   # оценки для последней позиции
    probabilities = logits.float().softmax(-1)   # сумма по словарю = 1
    best = probabilities.topk(k)
    return [(tok.decode([i]), p) for p, i in zip(best.values.tolist(), best.indices.tolist())]


for prompt in ["Столица России —", "The capital of France is"]:
    print(prompt)
    for token, probability in next_tokens(prompt):
        print(f"{probability:6.1%}  {token!r}")


def continue_text(prompt: str, new_tokens: int = 8) -> None:
    """Жадное продолжение: на каждом шаге дописываем самый вероятный токен."""
    ids = tok(prompt)["input_ids"]                  # текст -> номера токенов
    print(repr(prompt))
    for _ in range(new_tokens):
        inputs = torch.tensor([ids])                # один текст: форма (1, число токенов)
        with torch.no_grad():
            logits = model(input_ids=inputs).logits[0, -1]   # оценки после последнего токена
        ids.append(int(logits.argmax()))            # argmax = номер самого вероятного токена
        print(repr(tok.decode(ids)))


continue_text("The capital of France is")
continue_text("Столица России это ")
