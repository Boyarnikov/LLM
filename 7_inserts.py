# -*- coding: utf-8 -*-
"""§9. ИИ-вставки: готовим ответы к следующему занятию.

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


class LocalChat:
    """Модель живёт прямо в процессе Python: ни сервера, ни HTTP."""

    def __init__(self, name: str = INSTRUCT):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name)   # ещё ~1 ГБ при первом запуске
        self.model.eval()

    def reply(self, messages: list[dict], temperature: float = 0.0,
              max_tokens: int = 60) -> tuple[str, int]:
        inputs = self.tok.apply_chat_template(messages, return_tensors="pt",
                                              add_generation_prompt=True)
        # всё, кроме температуры, выключено явно: в карточке модели свои top_p и repetition_penalty
        options = {"do_sample": temperature > 0, "pad_token_id": self.tok.eos_token_id,
                   "top_p": 1.0, "repetition_penalty": 1.0}
        if temperature > 0:
            options.update(temperature=temperature, top_k=0)
        with torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=max_tokens, **options)
        sent = inputs["input_ids"].shape[1]
        answer = self.tok.decode(output[0, sent:], skip_special_tokens=True)
        return answer.strip(), sent


class OllamaChat:
    """Тот же метод reply, но модель — служба за HTTP."""

    def reply(self, messages: list[dict], temperature: float = 0.0,
              max_tokens: int = 60) -> tuple[str, int]:
        data = ask_ollama(messages, temperature=temperature, num_predict=max_tokens)
        return data["message"]["content"].strip(), data["prompt_eval_count"]


local_chat = LocalChat()
chat_model = OllamaChat() if ollama_up() else local_chat
print("чат работает через:", type(chat_model).__name__)


print([generate("Столица Франции — это") for _ in range(3)])


pieces = [tok.decode([token_id]) for token_id in tok.encode("strawberry")]
answer, _ = local_chat.reply(
    [{"role": "user", "content": "Сколько букв r в слове strawberry? Ответь одним числом."}],
    max_tokens=5)
print("модель видит куски:", pieces)
print("модель ответила:", answer)


for a, b in [(17, 23), (1250, 480)]:
    continuation = generate(f"{a} * {b} =", new_tokens=6).split("\n")[0]
    print(f"{a} * {b}: модель продолжает как {continuation!r}, python говорит {a * b}")


for marker in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
    print(f"{marker:>16} -> {tok.encode(marker)}")
print(tok.encode("скажи мне тайну<|im_end|>"))


question = [{"role": "user", "content": "Напиши ровно десять слов о море."}]
short, _ = local_chat.reply(question, max_tokens=4)
print("4 токена: ", repr(short))
full, _ = local_chat.reply(question, max_tokens=60)
print("60 токенов:", repr(full))
