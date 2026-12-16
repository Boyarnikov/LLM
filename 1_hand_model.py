# -*- coding: utf-8 -*-
"""§1. Модель на пальцах: считаем продолжения сами.

Скрипт занятия 1 «Что такое LLM», собран из ячеек practice.ipynb.
Руками не править: правки вносят в ноутбук курса, затем выполняют python refresh.py.
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")     # кириллица корректна в любом терминале и файле


import html
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import requests

URL = "https://ru.wikisource.org/wiki/Война_и_мир_(Толстой)/Том_1"   # весь первый том — одна страница
HEADERS = {"User-Agent": "course-llm-lesson/1.0"}                    # без своего User-Agent сайт отвечает 403

cache = Path("tom1.html")
if cache.exists():                                  # второй раз не качаем
    page = cache.read_text(encoding="utf-8")
else:
    page = requests.get(URL, headers=HEADERS, timeout=60).text
    cache.write_text(page, encoding="utf-8")

head = re.search(r"<div[^>]*mw-parser-output[^>]*>", page).end()      # здесь начинается содержимое
page = page[head:page.find('class="printfooter"')]                    # а здесь — подвал сайта
page = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", page, flags=re.S)   # стили — целиком
text = " ".join(html.unescape(re.sub("<[^>]+>", " ", page)).split())  # убрать теги, схлопнуть пробелы
text = text[text.find("ЧАСТЬ ПЕРВАЯ"):text.find("↑")]                 # от первой фразы до списка сносок
text = " ".join(re.sub(r"\[\s*\d+\s*\]", "", text).replace("\u0301", "").split())  # без сносок и ударений
assert len(text) > 500_000, "роман загрузился не целиком — проверьте доступ к ru.wikisource.org"
print(f"{len(text):,} символов. Начало: {text[:80]}")


def train(text: str, n: int) -> dict:
    """«Обучение»: для каждого куска из n символов — что и сколько раз шло после него."""
    counts = defaultdict(Counter)                   # counts[кусок][следующий символ] = сколько раз
    for i in range(len(text) - n):
        counts[text[i:i + n]][text[i + n]] += 1
    return {"n": n, "counts": counts}


model = train(text, n=3)
print("кусков по 3 символа модель видела:", len(model["counts"]))
print("что идёт после «про»:", model["counts"]["про"].most_common(8))


def continue_text(model: dict, prompt: str, length: int = 100, greedy: bool = False) -> str:
    """Продолжение: глядим на последние n символов, выбираем следующий и дописываем."""
    text = prompt
    for _ in range(length):
        following = model["counts"].get(text[-model["n"]:])
        if not following:                            # такого начала модель не видела — молчит
            break
        if greedy:
            text += max(following, key=following.get)
        else:
            text += random.choices(list(following), weights=list(following.values()))[0]
    return text


random.seed(0)                                      # те же «броски» — тот же текст: у всего класса одинаково
print(continue_text(model, "Он сказал, что"))


def quote_length(generated: str, text: str) -> int:
    """Длина самого длинного куска, который дословно есть в романе."""
    length = 0
    while any(generated[i:i + length + 1] in text for i in range(len(generated) - length)):
        length += 1
    return length


prompt = "Он сказал, что"
for n in (1, 2, 3, 4, 6, 8):
    random.seed(0)                                  # одни и те же «броски» для каждого n: у всего класса одинаково
    result = continue_text(train(text, n), prompt)
    print(f"n={n} | дословно из романа: {quote_length(result, text):>2} симв. | {result[len(prompt):]}")


random.seed(0)
model = train(text, n=5)
for prompt in ["Князь Андрей", "Сегодня на уроке мы"]:
    print(f"{prompt!r} -> {continue_text(model, prompt)!r}")


print("жадно:", continue_text(model, "Он сказал, что", greedy=True)[:120])
for seed in (0, 1, 2):
    random.seed(seed)
    print(f"случайно, seed={seed}:", continue_text(model, "Он сказал, что")[:120])


import json

numbers = {piece: dict(after) for piece, after in model["counts"].items()}
Path("model_n5.json").write_text(json.dumps(numbers, ensure_ascii=False), encoding="utf-8")
print(f"model_n5.json: {Path('model_n5.json').stat().st_size / 2**20:.1f} МБ чисел")
