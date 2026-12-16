# -*- coding: utf-8 -*-
"""Готова ли папка к занятию «Что такое LLM»: окружение, модели, Ollama.

    python check_env.py             — только проверить
    python check_env.py --download  — докачать недостающее: модели Hugging Face и Ollama

Код возврата 0 — оба маршрута готовы, 1 — чего-то не хватает.
"""
import os
import shutil
import subprocess
import sys

try:
    import requests
except ImportError:                 # скрипт сам сообщает, чего не хватает, — и без requests
    requests = None

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # новый протокол загрузки HF зависает на некоторых сетях
OLLAMA_URL = "http://127.0.0.1:11434"
WIKISOURCE = "https://ru.wikisource.org/wiki/Война_и_мир_(Толстой)/Том_1"
HF_MODELS = ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"]
OLLAMA_MODELS = ["qwen2.5:0.5b"]


def line(ok: bool, text: str) -> bool:
    print(("  OK    " if ok else "  НЕТ   ") + text)
    return ok


def ollama_exe() -> str:
    return shutil.which("ollama") or os.path.join(
        os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama", "ollama.exe")


def ollama_models(requests) -> list[str] | None:
    """Имена установленных моделей; None — сервер не отвечает."""
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        response.raise_for_status()
    except requests.RequestException:
        return None
    return [item["name"] for item in response.json().get("models", [])]


def main() -> int:
    download = "--download" in sys.argv[1:]

    print("Окружение")
    try:
        import notebook
        import torch
        import transformers

        line(True, f"Python {sys.version.split()[0]}, torch {torch.__version__} "
                   f"({'CUDA' if torch.cuda.is_available() else 'только CPU'}), "
                   f"transformers {transformers.__version__}, requests {requests.__version__}, "
                   f"jupyter notebook {notebook.__version__}")
        environment = True
    except ImportError as exc:
        environment = line(False, f"пакет не установлен: {exc.name}. Установить всё разом: "
                                  f".venv\\Scripts\\python -m pip install -r requirements.txt")

    print("\nМодели Hugging Face (маршрут «модель в процессе»)")
    hf_missing = []
    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        for repo in HF_MODELS:
            try:
                folder = snapshot_download(repo, local_files_only=True)
                size = sum(os.path.getsize(os.path.join(root, name))
                           for root, _, names in os.walk(folder) for name in names)
                line(True, f"{repo} — скачана, {size / 2**20:.0f} МБ")
            except LocalEntryNotFoundError:
                if not download:
                    hf_missing.append(repo)
                    line(False, f"{repo} — нет в кэше")
                    continue
                try:
                    snapshot_download(repo)
                    line(True, f"{repo} — скачана")
                except Exception as exc:  # noqa: BLE001 — любая ошибка сети: сообщить и идти дальше
                    hf_missing.append(repo)
                    line(False, f"{repo} — скачать не удалось: {exc}")
    except ImportError as exc:
        hf_missing += HF_MODELS
        line(False, f"пакет не установлен: {exc.name}")

    print(f"\nТекст для своей модели (§1: том 1 «Войны и мира», {WIKISOURCE})")
    if requests is None:
        line(False, "проверка пропущена: не установлен requests")
        text_ready = False
    else:
        try:
            page = requests.get(WIKISOURCE, headers={"User-Agent": "course-llm-lesson/1.0"}, timeout=30)
            text_ready = line(page.ok and "mw-parser-output" in page.text,
                              "том доступен" if page.ok and "mw-parser-output" in page.text
                              else f"неожиданный ответ: http {page.status_code}")
        except requests.RequestException as exc:
            text_ready = line(False, f"сайт недоступен: {str(exc)[:70]}")

    print(f"\nOllama (маршрут «модель за HTTP», {OLLAMA_URL})")
    ollama_missing = []
    if requests is None:
        installed = None
        ollama_missing = list(OLLAMA_MODELS)
        line(False, "проверка пропущена: не установлен requests")
    else:
        installed = ollama_models(requests)
        if installed is None:
            ollama_missing = list(OLLAMA_MODELS)
            line(False, "сервер не запущен — запустите приложение Ollama или команду ollama serve")
        else:
            line(True, "сервер работает")
            for name in OLLAMA_MODELS:
                if name in installed:
                    line(True, f"модель {name} — установлена")
                else:
                    ollama_missing.append(name)
                    line(False, f"модель {name} — нет")

    if download and installed is not None and ollama_missing:
        exe = ollama_exe()
        for name in ollama_missing:
            if os.path.exists(exe):
                subprocess.run([exe, "pull", name], check=False)
            else:
                print(f"  команда ollama не найдена — выполните сами: ollama pull {name}")

    ready_local = environment and not hf_missing and text_ready
    ready_ollama = installed is not None and not ollama_missing
    print("\nИтог")
    print("  текст для своей модели:      ", "готов" if text_ready else "НЕ готов")
    print("  маршрут «модель в процессе»:", "готов" if environment and not hf_missing else "НЕ готов")
    print("  маршрут «модель за HTTP»:   ", "готов" if ready_ollama else "НЕ готов")
    if not ready_local or not ready_ollama:
        print("  без Ollama ноутбук тоже работает: её ячейки печатают подсказку")
        if not download:
            print("  докачать недостающее: python check_env.py --download")
    return 0 if ready_local and ready_ollama else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
