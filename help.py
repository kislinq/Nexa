#!/usr/bin/env python3
"""Шпаргалка для Nivalis 1.0 Base (50M). Ничего не запускает автоматически."""

HELP = """
========================================
           NIVALIS 1.0 BASE — HELP
========================================

ОБУЧЕНИЕ (из корня проекта)

  Начать с нуля (если latest.pt ещё нет):
    python -m training.base50 train --steps 5000 --threads 4

  Продолжить обучение с последнего сохранения:
    python -m training.base50 train --steps 5000 --threads 4 --resume

  Сравнить обычный и быстрый режимы без записи весов:
    python -m training.base50 pilot --threads 4 --compare

  Если Fast быстрее, продолжить с проверкой SDPA:
    python -m training.base50 train --steps 5000 --threads 4 --resume --fast

  Если SDPA нестабилен, можно сразу включить блочное внимание:
    python -m training.base50 train --steps 5000 --threads 4 --resume --blocked

  Проверить скорость блочного режима без изменения весов:
    python -m training.base50 pilot --threads 4 --steps 3 --blocked

  При сбое нормы градиентов повторяем шаг: SDPA → blocked → reference.
  avg — скорость за интервал с учётом повторов и пауз между выводами.
  Для обычного режима убери --fast или --blocked.

  Продолжить на 10 минут, затем сохранить и остановить:
    python -m training.base50 train --steps 5000 --threads 4 --resume --max-minutes 10

  Безопасная остановка:
    Ctrl+C

  --steps 5000    Общая цель по шагам, а не ещё 5000 шагов.
  --threads 4     Количество потоков процессора.
  --resume        Продолжить с latest.pt.
  --save-every 25 Сохранение каждые 25 шагов (по умолчанию).
  --max-minutes   Лимит времени; 0 = без ограничения.
  При продолжении сохраняй исходные параметры обучения.

ТЕСТИРОВАНИЕ И ГЕНЕРАЦИЯ

  Запустить лучшую модель:
    python main.py

  Протестировать последний чекпоинт:
    python main.py --checkpoint checkpoints/base50/latest.pt

  Запустить с другими параметрами генерации:
    python main.py --threads 4 --temperature 0.7 --top-k 20 --tokens 100

  Команды внутри Nivalis:
    /settings     Показать текущие настройки.
    /exit         Выйти.

ЧЕКПОИНТЫ

  Проверить наличие файлов без загрузки модели:
    python main.py --status

  Посмотреть файлы:
    ls -lh checkpoints/base50/

  best.pt        Лучший результат по Validation Loss.
  latest.pt      Последнее сохранённое состояние обучения.
  tokenizer.json Токенизатор модели.

  Чтобы узнать шаг best.pt или latest.pt, запусти соответствующую
  команду тестирования: в заголовке появится Step и Validation loss.
  --status показывает только наличие файлов, не номер шага.

СКОРОСТЬ / BENCHMARK

  Синтетический тест (не изменяет чекпоинты):
    python -m training.base50 pilot --threads 4 --steps 3

TERMUX

  Не давать процессору заснуть при выключенном экране:
    termux-wake-lock

  Снять блокировку сна после обучения:
    termux-wake-unlock

  При сильном нагреве останови обучение и дай телефону остыть.

ПОЛНЫЙ СПИСОК ПАРАМЕТРОВ

    python -m training.base50 train --help
    python -m training.base50 pilot --help
    python main.py --help

========================================
"""

if __name__ == "__main__":
    print(HELP.strip())
