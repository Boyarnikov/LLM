# -*- coding: utf-8 -*-
"""§6. Контекст: рабочий стол.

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


messages = [
    {"role": "system", "content": "Ты отвечаешь кратко."},
    {"role": "user", "content": "Привет!"},
    {"role": "assistant", "content": "Привет! Чем помочь?"},
    {"role": "user", "content": "Сколько будет 2 + 2?"},
]
template = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print(template)
print("токенов в этом шаблоне:", len(tok.encode(template)))


print("окно контекста по конфигу модели:", model.config.max_position_embeddings, "токенов")

if ollama_up():
    info = requests.post(f"{OLLAMA_URL}/api/show", json={"model": OLLAMA_MODEL}, timeout=30).json()
    trained = [value for key, value in info.get("model_info", {}).items()
               if key.endswith("context_length")]
    print("та же цифра глазами Ollama:", trained)
    loaded = [m["context_length"] for m in requests.get(f"{OLLAMA_URL}/api/ps", timeout=30).json()
              .get("models", []) if m.get("model") == OLLAMA_MODEL]
    if loaded:
        print("а выделено прямо сейчас:", loaded[0])
    else:
        print("а выделено прямо сейчас: модель не загружена — цифра появится после первого запроса")
else:
    print("Ollama не запущена: вторую и третью цифру увидите дома.")


def ask_in_window(messages: list[dict], window: int) -> tuple[str, int]:
    """Спросить модель в окне заданного размера: (ответ, сколько токенов ушло)."""
    data = ask_ollama(messages, num_ctx=window)
    return data["message"]["content"].strip(), data["prompt_eval_count"]


if ollama_up():
    messages = [{"role": "user", "content": "Наш пароль: БЕРЛОГА. Запомни его."},
                {"role": "assistant", "content": "Запомнил: пароль БЕРЛОГА."}]
    for number in range(1, 13):
        messages.append({"role": "user",
                         "content": f"Факт №{number} про космос: ровно два предложения."})
        answer, sent = ask_in_window(messages, 512)
        messages.append({"role": "assistant", "content": answer})
        if number % 4 == 0:
            print(f"после факта {number}: в модель ушло {sent} токенов (окно 512)")
    messages.append({"role": "user",
                     "content": "Какой пароль я просил запомнить? Ответь одним словом."})
    for window in (512, 4096):
        answer, sent = ask_in_window(messages, window)
        print(f"окно {window:>4}: ушло {sent:>4} токенов — модель ответила: {answer!r}")
else:
    print("Ollama не запущена — этот опыт повторите дома или в Colab (ячейка установки в §5).")
