# -*- coding: utf-8 -*-
"""Обновить в этой папке файлы занятия 1 из репозитория курса.

    python refresh.py

1. Копирует practice.ipynb из репозитория курса.
2. Вытаскивает из него chat.py (ячейка %%writefile).
3. Собирает из ячеек ноутбука пронумерованные скрипты 1_… 7_… — по одному на
   параграф. В ноутбуке ячейки опираются на предыдущие; в скрипт к каждой
   группе заранее добавлены ячейки с токенизатором, моделью и запросом к Ollama,
   поэтому любой скрипт запускается сам по себе.

Ноутбук собирается генератором .teach/build_nb_ai1.py, поэтому правки вносят
в генератор, а сюда всё обновляют этой командой. Если после правки ноутбука
какой-то маркер не найдётся, refresh.py скажет какой — поправьте его в SCRIPTS.
"""
import json
import shutil
import sys
from pathlib import Path

COURSE_NB = Path(r"T:\PythonAI2026\python-ai-fullstack\24_llm_rag_agents\lesson_01\practice.ipynb")
HERE = Path(__file__).resolve().parent

TOK = 'print("размер словаря:"'                      # ячейка с токенизатором
MODEL = 'print(f"параметров:'                        # ячейка с загрузкой модели
OLLAMA = 'OLLAMA_URL = "http://127.0.0.1:11434"'     # ячейка с ollama_up и ask_ollama
GENERATE = ("def generate(prompt: str", 'print("жадно, 4 раза')   # функция generate без демонстрации

SCRIPTS = [
    ("1_hand_model.py", "§1. Модель на пальцах: считаем продолжения сами", [
        'URL = "https://ru.wikisource.org/wiki/', "def train(text: str, n: int)",
        "def continue_text(model: dict, prompt: str", "def quote_length(",
        'for prompt in ["Князь Андрей", "Сегодня на уроке мы"]:',
        'print("жадно:", continue_text(', "numbers = {piece: dict(after)"]),
    ("2_tokens.py", "§2. Токены: как модель видит текст", [
        TOK, 'text = "Привет, мир! Это моя первая языковая модель."',
        "PAIRS = [", 'for text in ["strawberry"']),
    ("3_next_token.py", "§3. Модель в процессе: следующий токен", [
        TOK, MODEL, "def next_tokens(", "def continue_text(prompt: str"]),
    ("4_temperature.py", "§4. Температура: откуда берётся случайность", [
        TOK, MODEL, "def next_tokens_heated(", "def generate("]),
    ("5_ollama.py", "§5. Та же модель за HTTP: Ollama", [
        OLLAMA, '"Привет! Кто ты?"', '"У меня есть кот Барсик."']),
    ("6_context.py", "§6. Контекст: рабочий стол", [
        TOK, MODEL, OLLAMA, "template = tok.apply_chat_template",
        "max_position_embeddings", "def ask_in_window("]),
    ("7_inserts.py", "§9. ИИ-вставки: готовим ответы к следующему занятию", [
        TOK, MODEL, OLLAMA, GENERATE, "class LocalChat:",
        'print([generate("Столица Франции', 'pieces = [tok.decode([token_id]) for token_id in tok.encode("strawberry")]',
        "for a, b in [(17, 23)", "for marker in (", "short, _ = local_chat.reply"]),
]

HEADER = '''# -*- coding: utf-8 -*-
"""{title}.

Скрипт занятия 1 «Что такое LLM», собран из ячеек practice.ipynb.
Руками не править: правки вносят в ноутбук курса, затем выполняют python refresh.py.
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")     # кириллица корректна в любом терминале и файле
'''


def cell_body(cells: list[str], marker) -> str:
    """Тело первой code-ячейки, содержащей маркер.

    Маркер — строка или пара (начало, стоп): всё до строки, начинающейся со «стоп».
    """
    begin, stop = marker if isinstance(marker, tuple) else (marker, None)
    for source in cells:
        if begin not in source:
            continue
        if stop is None:
            return source.strip("\n")
        lines = source.split("\n")
        cut = next(i for i, line in enumerate(lines) if line.startswith(stop))
        return "\n".join(lines[:cut]).rstrip()
    raise LookupError(begin)


def main() -> int:
    if not COURSE_NB.exists():
        print(f"Нет ноутбука курса: {COURSE_NB}")
        return 1
    notebook = HERE / "practice.ipynb"
    shutil.copy2(COURSE_NB, notebook)
    print("скопирован:", notebook.name)

    code = ["".join(cell["source"]) for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"]
            if cell["cell_type"] == "code"]
    targets = []
    for source in code:
        if source.startswith("%%writefile "):        # chat.py — файл целиком
            lines = source.splitlines()
            targets.append((lines[0].split()[1], "\n".join(lines[1:]) + "\n"))
    failed = []
    for name, title, markers in SCRIPTS:
        try:
            parts = [cell_body(code, marker) for marker in markers]
        except LookupError as exc:
            failed.append(f"{name}: в ноутбуке нет ячейки с «{exc.args[0]}»")
            continue
        targets.append((name, HEADER.format(title=title) + "\n\n" + "\n\n\n".join(parts) + "\n"))

    for name, text in targets:
        target = HERE / name
        if target.exists() and target.read_text(encoding="utf-8") == text:
            print("без изменений:", name)
            continue
        target.write_text(text, encoding="utf-8", newline="\n")
        print("записан:", name)
    for message in failed:
        print("НЕ СОБРАН:", message)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
