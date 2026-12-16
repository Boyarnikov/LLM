from transformers import AutoTokenizer

BASE = "Qwen/Qwen2.5-0.5B"                 # базовая модель: «продолжатель текста»
INSTRUCT = "Qwen/Qwen2.5-0.5B-Instruct"    # та же после дообучения на диалогах — занятие 2

tok = AutoTokenizer.from_pretrained(BASE)  # первый раз скачивает словарь (несколько МБ)
print("размер словаря:", tok.vocab_size)