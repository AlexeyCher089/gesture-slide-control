# Курсовая по машинному обучению

Стартовый репозиторий курсового проекта. Рабочая тема для согласования — распознавание жестов руки для управления презентацией PowerPoint.

## Запуск в Windows

Установите Python 3 и выполните команды в PowerShell из корня репозитория.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --help
```

## Структура проекта

- `main.py` — точка входа для запуска из командной строки.
- `requirements.txt` — зависимости Python.
- `.gitignore` — исключения для виртуального окружения, настроек IDE, датасетов и весов моделей.
