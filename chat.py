"""Чат с локальной моделью в терминале. Нужны запущенная Ollama и qwen2.5:0.5b."""
import requests

BASE_URL = "http://127.0.0.1:11434"
MODEL = "qwen2.5:0.5b"

try:
    requests.get(f"{BASE_URL}/api/tags", timeout=2)
except requests.RequestException:
    raise SystemExit("Ollama не запущена. Запустите приложение Ollama или команду ollama serve.")

history = []                      # «память» чата — просто список, а не модель
print("Пустая строка — выход.")
while True:
    try:
        user_text = input("Вы: ").strip()
    except EOFError:              # ввод кончился (Ctrl+D / Ctrl+Z) — выходим
        break
    if not user_text:
        break
    history.append({"role": "user", "content": user_text})
    data = requests.post(
        f"{BASE_URL}/api/chat",
        json={"model": MODEL, "messages": history, "stream": False,
              "options": {"temperature": 0.0}},
        timeout=180,
    ).json()
    answer = data["message"]["content"]
    print("Модель:", answer)
    print(f"   (в модель ушло {data['prompt_eval_count']} токенов)")
    history.append({"role": "assistant", "content": answer})
