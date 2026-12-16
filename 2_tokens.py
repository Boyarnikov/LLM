# -*- coding: utf-8 -*-
"""§2. Токены: как модель видит текст.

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


text = "Привет, мир! Это моя первая языковая модель."
ids = tok.encode(text)

print(len(text), "символов ->", len(ids), "токенов")
for token_id in ids:
    print(f"{token_id:>6}  {tok.decode([token_id])!r}")
print("мир:", tok.encode("мир"), "| мир с пробелом:", tok.encode(" мир"))


PAIRS = [
    ("Hello, world! This is my first language model.",
     "Привет, мир! Это моя первая языковая модель."),
    ("The quick brown fox jumps over the lazy dog.",
     "Быстрая бурая лиса перепрыгивает через ленивую собаку."),
    ("Artificial intelligence is transforming the world of software development.",
     "Искусственный интеллект меняет мир разработки программного обеспечения."),
]

print(f"{'английский':>12} {'русский':>8} {'русский дороже':>15}")
for en, ru in PAIRS:
    n_en, n_ru = len(tok.encode(en)), len(tok.encode(ru))
    print(f"{n_en:>12} {n_ru:>8} {n_ru / n_en:>14.2f}x")


for text in ["strawberry", "клубника", "невероятный", "2026-12-15",
             "print('Привет!')", "ёж", "ЁЖ"]:
    pieces = [tok.decode([token_id]) for token_id in tok.encode(text)]
    print(f"{len(pieces)}  {pieces!s:<40} {text}")
