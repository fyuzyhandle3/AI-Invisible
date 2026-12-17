<p align="center"><img src="icon.png" width="96"></p>

<h1 align="center">Invisible</h1>

Подсказчик для живого разговора на Windows. Слушает ваш микрофон и собеседника (Discord, Zoom, Telegram — всё, что звучит в наушниках), распознаёт речь и сразу пишет ответ на его вопрос.

Окно **не видно при демонстрации экрана**, записи и на скриншотах — только вам.

## Как работает

- **Звук:** микрофон — «Я», звук компьютера (WASAPI loopback) — «Собеседник».
- **Распознавание:** локально, [faster-whisper](https://github.com/SYSTRAN/faster-whisper). С видеокартой NVIDIA — модель `large-v3-turbo`, без неё — `small` на процессоре.
- **Ответы:** [Groq](https://console.groq.com) (бесплатно, с лимитами) или Claude API.
- **Невидимость:** `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)`.

## Требования

- Windows 10 (2004+) или 11
- Python 3.12
- Наушники (иначе микрофон услышит собеседника из динамиков)
- По желанию: видеокарта NVIDIA — распознавание точнее и быстрее

## Установка

```powershell
git clone https://github.com/fyuzyhandle3/AI-Invisible.git
cd AI-Invisible
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Первый запуск скачает модель распознавания (~0,5–1,6 ГБ).

## Ключ

Создайте рядом с `app.py` файл `key.txt` и вставьте в него один ключ:

- **Groq (бесплатно):** [console.groq.com](https://console.groq.com) → API Keys → ключ вида `gsk_…`. Лимит: 10 ответов в минуту, 100 в день.
- **Claude:** [console.anthropic.com](https://console.anthropic.com) → API Keys → ключ вида `sk-ant-…` (платно).

> Windows прячет расширения: проверьте, что файл называется `key.txt`, а не `key.txt.txt`.

`key.txt` в `.gitignore` — в репозиторий он не попадёт.

## Запуск

```powershell
.venv\Scripts\pythonw app.py
```

- **Ответить** (или Ctrl+Enter) — подсказка по последней реплике.
- **Авто** — отвечать самому, когда собеседник договорил. Выключите, чтобы экономить лимит Groq.
- **Пауза** — перестать слушать.
- Окно двигается за шапку, размер меняется за правый нижний угол.

## Настройки

Через переменные окружения:

| Переменная | По умолчанию | Что делает |
|---|---|---|
| `IAI_LANG` | `ru` | язык речи; пусто — автоопределение |
| `IAI_WHISPER` | `large-v3-turbo` / `small` | модель распознавания |
| `IAI_DEVICE` | `cuda` / `cpu` | где распознавать |
| `IAI_GROQ_MODEL` | `openai/gpt-oss-120b` | модель Groq |
| `IAI_MODEL` | `claude-opus-5-5` | модель Claude |

## Проверка

```powershell
.venv\Scripts\python test_app.py
```

## Важно

В некоторых странах на запись разговора нужно согласие собеседника.
