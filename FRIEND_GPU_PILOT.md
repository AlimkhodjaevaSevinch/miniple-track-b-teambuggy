# Мини-пилот Track B на видеокарте 16 ГБ (10–15 минут)

Этот пакет проверяет наш код Track B на реальной видеокарте NVIDIA (включая RTX 50-й серии / Blackwell `sm_120`, RTX 40xx, RTX 30xx) **без аренды облака** и **без сборки `flash-attn` / `liger-kernel`**.

Что сделает скрипт:
1. Проверит видеокарту, PyTorch, CUDA и целостность эталонных файлов (`check`).
2. Скачает маленький учебный срез **36M токенов** вместо 3B (`prepare`).
3. Прогонит уменьшенную **8.3M модель** на 4 ветках: `control`, `candidate` (биграммы), `ablation` и `ablation_unigram` (`pilot8m`).
4. Проверит **полноразмерную 146.5M / 154.9M модель** на 60 шагах с `--micro-batch 10 --grad-accum 8`, чтобы убедиться, что она влезает в 16 ГБ VRAM и даёт одинаковый лосс на шагах 1–30 для `control` и `ablation` (`smoke146m`).
5. Упакует лёгкие логи и графики (без гигабайтных `.pt` и `.bin`) в один файл `pilot_results_to_send_back.zip` (`pack`).

---

## Шаг 1. Установка окружения (один раз)

Распакуйте архив `friend_gpu_pilot_kit.zip` в любую папку без пробелов и кириллицы (например, `C:\miniple_pilot` или `~/miniple_pilot`) и откройте там терминал.

> Нужен **Python 3.10–3.13** (лучше всего **Python 3.12**) и установленный драйвер NVIDIA. Сборка `flash-attn` и `liger-kernel` **не нужна**.

### Вариант A: Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy "datasets==5.0.1" tokenizers huggingface_hub tqdm matplotlib
```

*(Если `py -3.12` не найден, используйте `python -m venv .venv`. Если PowerShell запрещает запуск скриптов активации, выполните перед активацией: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.)*

### Вариант B: Linux или WSL2

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy "datasets==5.0.1" tokenizers huggingface_hub tqdm matplotlib
```

---

## Шаг 2. Запуск пилота

Запустите весь пилот одной командой:

```bash
python experiments/track_b/run_friend_gpu_pilot.py --step all
```

### *(По желанию)* Более длинный 8M-прогон (~24.6M токенов на ветку)

Если основной пилот прошёл быстро и хочется точнее увидеть расхождение между `bigram` и `unigram`:

```bash
python experiments/track_b/run_friend_gpu_pilot.py --step pilot8m_long
python experiments/track_b/run_friend_gpu_pilot.py --step pack
```

---

## Шаг 3. Что отправить обратно

После завершения в корне папки появится файл:

- **`pilot_results_to_send_back.zip`** (меньше 5 МБ — только графики, таблицы, конфиг GPU и `metrics.jsonl`/`train.log`, без тяжёлых чекпоинтов).

Отправьте этот архив обратно в команду.

---

## Частые проблемы и решения

| Проблема | Что делать |
|---|---|
| `CUDA out of memory` на этапе `smoke146m` | Перезапустите только этот шаг с экономией памяти:<br>`python experiments/track_b/run_friend_gpu_pilot.py --step smoke146m --grad-checkpointing`<br>`python experiments/track_b/run_friend_gpu_pilot.py --step pack`<br>Если всё равно не влезает: добавьте `--smoke-micro-batch 5 --smoke-grad-accum 16` |
| `cuda_available: false` в выводе `check` | Удалите пакет `torch` и переустановите сборку с CUDA 12.8:<br>`python -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128` |
| Медленно качается или оборвалось скачивание с HuggingFace | Просто перезапустите команду — скачанные шаги и корпус (`data/pilot_36m`) не перекачиваются заново |
| Ошибка `datasets==5.0.1` | Убедитесь, что стоит ровно `5.0.1`: `python -m pip install "datasets==5.0.1"` (требование детерминированной валидации курса) |
