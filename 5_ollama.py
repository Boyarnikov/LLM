# -*- coding: utf-8 -*-
"""§5. Та же модель за HTTP: Ollama.

Скрипт занятия 1 «Что такое LLM», собран из ячеек practice.ipynb.
Руками не править: правки вносят в ноутбук курса, затем выполняют python refresh.py.
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")     # кириллица корректна в любом терминале и файле


import requests

OLLAMA_URL = "http://127.0.0.1:11434"     # адрес сервера Ollama по умолчанию
OLLAMA_MODEL = "qwen2.5:0.5b"             # 400 МБ; на мощной машине поставьте qwen2.5:7b


def ollama_up() -> bool:
    """Отвечает ли сервер Ollama на этом адресе."""
    try:
        return requests.get(f"{OLLAMA_URL}/api/tags", timeout=2).ok
    except requests.RequestException:
        return False


def ask_ollama(messages: list[dict], *, temperature: float = 0.0, **options) -> dict:
    """Один запрос к /api/chat. Возвращает весь ответ сервера — вместе с метриками."""
    payload = {"model": OLLAMA_MODEL, "messages": messages, "stream": False,
               "options": {"temperature": temperature, **options}}
    response = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=180)
    response.raise_for_status()
    return response.json()


if not ollama_up():
    print("Ollama не запущена. Ячейки с ней ниже напечатают подсказку, а не упадут.")
    print("Как её поднять — в тексте выше. Ячейки с моделью «в процессе» работают и так.")


if ollama_up():
    data = ask_ollama([{"role": "user", "content": "Привет! Кто ты?"}])
    print(data["message"]["content"])
    print()
    print(f"вопрос занял {data['prompt_eval_count']} токенов, ответ — {data['eval_count']}")
    seconds = data["eval_duration"] / 1e9          # наносекунды → секунды
    print(f"писала ответ {seconds:.2f} с — {data['eval_count'] / seconds:.0f} токенов в секунду")
    print("закончила сама?", data["done_reason"] == "stop")
else:
    print("Ollama не запущена: поднимите сервер и вернитесь к ячейке.")
    print("Дома: ollama serve (или запустите приложение Ollama).")


if ollama_up():
    history = []
    questions = ["Меня зовут Аня.", "Я живу в Казани.", "У меня есть кот Барсик.",
                 "Как меня зовут и где я живу?"]
    for question in questions:
        history.append({"role": "user", "content": question})
        data = ask_ollama(history)
        print(f"{data['prompt_eval_count']:>4} токенов ушло в модель | Вы: {question}")
        history.append({"role": "assistant", "content": data["message"]["content"]})
    print("\nМодель:", history[-1]["content"])
else:
    print("Ollama не запущена — этот опыт повторите дома или в Colab (ячейка установки выше).")
