# Инструкция: запуск Track B (`value_residual`) на Vast.ai `1× RTX 3090`

## Как это вообще работает (главный вопрос перед стартом)

- **Обучение идёт НЕ на твоём MacBook.** Всё скачивается, компилируется и считается на удалённом сервере Vast.ai с RTX 3090.
- **Твой Mac — просто пульт управления.** Ты подключаешься к серверу по SSH, открываешь внутри сессию **`tmux`**, запускаешь команду — и после этого **можешь закрывать крышку Mac, выключать ноутбук или терять Wi-Fi**. На сервере всё продолжит работать само!
- Когда захочешь посмотреть прогресс, снова открываешь терминал на Mac, вводишь `ssh ...` и `tmux attach -t work` — и сразу видишь живой экран обучения.

---

## Шаг 0. Аренда на Vast.ai (что нажать на сайте)

1. В шаблоне выбран **`PyTorch (Vast)`** (`vastai/pytorch`, без `VM`, с `SSH`).
2. Фильтры: **`On-Demand`**, **`RTX 3090`**, **`1 GPU`**, **`Disk Size: 80 GB`** (или `76+ GB`), **`Reliability >= 98%`**, `Unverified Machines` выключено.
3. Выбирай машину **НЕ в Китае** (отлично: `Ontario, CA`, `Sweden, SE`, `US` / `EU`, с RAM >= 32 GB и быстрым интернетом `Down >= 200 Mbps`).
4. Перед арендой добавь свой SSH-ключ в профиль Vast.ai (если ещё не добавлял — на Mac в Терминале: `cat ~/.ssh/id_ed25519.pub`, а если файла нет, сгенерируй: `ssh-keygen -t ed25519`).
5. Жми **Rent**! На карточке инстанса появится кнопка **`>_ Connect`** — скопируй оттуда строку вида `ssh -p PORT root@IP -L ...` (нам нужны `PORT` и `IP`, например порт `12345` и адрес `1.2.3.4`).

---

## Шаг 1. Загрузить архив с Mac на сервер

Открой **Терминал на Mac** в папке проекта (подставь свои `PORT` и `IP`):

```bash
scp -P 12345 "miniple_track_b_3090.zip" root@1.2.3.4:/workspace/
```

---

## Шаг 2. Зайти на сервер, проверить Python 3.12 и открыть `tmux`

Подключись по SSH:

```bash
ssh -p 12345 root@1.2.3.4
```

Дальше **все команды вводятся уже на удалённом сервере**. Сначала поставим `tmux`, `unzip` и проверим, есть ли `python3.12`:

```bash
apt-get update && apt-get install -y tmux unzip
python3.12 --version || true
```

> **Если `python3.12 --version` написал `command not found`**, просто поставь Python 3.12 одной из двух строк:
> - если есть `conda`: `conda create -y -n py312 python=3.12 && ln -sf /opt/conda/envs/py312/bin/python3.12 /usr/local/bin/python3.12`
> - или через `apt`: `apt-get install -y software-properties-common && add-apt-repository -y ppa:deadsnakes/ppa && apt-get update && apt-get install -y python3.12 python3.12-venv python3.12-dev`

Теперь распакуй код и открой **`tmux`** (если связь оборвётся, ничего не упадёт):

```bash
cd /workspace
unzip miniple_track_b_3090.zip -d miniple && cd miniple
tmux new -s work
```

*(Если связь прервалась, подключись снова по `ssh -p PORT root@IP` и вернись в сессию командой `tmux attach -t work`.)*

---

## Шаг 3. Установка окружения и быстрые тесты (~5–10 минут)

```bash
bash scripts/install.sh
source .venv/bin/activate
python scripts/check_starter.py
python scripts/verify_artifacts.py --checkpoints none
python -m unittest discover -s tests -v
```

Всё должно закончиться словами `PASS` и `OK`.

---

## Шаг 4. Подготовка 3B-данных (один раз, ~1.5–3 часа)

```bash
python -u prepare_data.py --out-dir data/ultrafineweb_3b
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
```

*(Первые 2–3 минуты экран может молчать, пока заполняется буфер перемешивания — это нормально. **Никогда не пересоздавай `data/ultrafineweb_3b` между запусками!**)*

---

## Шаг 5. Обязательный короткий GPU-пилот (~10–15 минут)

Проверяет наш чемпион **`value_residual`** с реальными CUDA-ядрами (`FlashAttention-2`, `Liger`, `torch.compile`, проверка памяти `< 23 GiB` и генерации `check_cached_generation.py = PASS`):

```bash
GPU_ID=0 bash scripts/gpu_pilot_track_b.sh
```

Иди дальше, только если:
1. все 3 ветки (`control`, `candidate`, `ablation`) завершились без ошибок;
2. у `control` и `ablation` лоссы на шагах 1, 10, 20, 30 практически совпадают;
3. `peak` память `< 23 GiB`;
4. проверка генерации вывела `PASS`.

---

## Шаг 6. Боевые запуски Track B (~31 час, можно закрыть Mac!)

Запускаем все 3 обязательные ветки подряд (`control` 3.00B ~11ч → `candidate` `value_residual` 2.70B ~10ч → `ablation` 2.70B ~10ч):

```bash
for arm in control candidate ablation; do
  GPU_ID=0 bash scripts/run_track_b.sh "$arm" || break
done
```

### Мониторинг в соседнем окне `tmux` (по желанию)
Нажми `Ctrl+B`, затем `%` (экран разделится пополам) и запусти:

```bash
source .venv/bin/activate
python experiments/track_b/monitor.py runs/track_b/control_seed1337 \
  runs/track_b/candidate_seed1337 runs/track_b/ablation_seed1337 \
  --out runs/track_b/PROGRESS.md --watch --interval 600
```

Посмотреть сводку в любой момент: `cat runs/track_b/PROGRESS.md`.  
Когда модель впервые пробьёт `3.0081611946225166`, она **сама** сохранит `target_reached.pt` и дойдёт до конца своего плана.

> **Если какой-то запуск случайно оборвался:** не удаляй папку! Продолжи с последнего чекпоинта (подставь имя ветки):
> ```bash
> GPU_ID=0 bash scripts/run_track_b.sh candidate --resume runs/track_b/candidate_seed1337/latest.pt
> ```

---

## Шаг 7. Финальная оценка, скачивание на Mac и удаление сервера

Когда все 3 ветки завершатся (~31 час):

```bash
python -m pip install -r requirements-eval.txt
for arm in control candidate ablation; do
  GPU_ID=0 bash scripts/eval_track_b.sh "runs/track_b/${arm}_seed1337" || break
done
python experiments/track_b/analyze.py \
  --control runs/track_b/control_seed1337 \
  --candidate runs/track_b/candidate_seed1337 \
  --ablation runs/track_b/ablation_seed1337 \
  --out results/track_b
cat results/track_b/results.md
```

Упакуй результаты (без лишних промежуточных чекпоинтов) прямо на сервере:

```bash
cd /workspace/miniple
tar --exclude='latest.pt' --exclude='mix_start.pt' --exclude='stage1_end.pt' \
    -czf ../track_b_results.tar.gz runs results data/ultrafineweb_3b/metadata.json
```

Открой **новый терминал на Mac** и скачай архив к себе (подставь свои `PORT` и `IP`):

```bash
scp -P 12345 root@1.2.3.4:/workspace/track_b_results.tar.gz .
```

Убедись, что файл `track_b_results.tar.gz` скачался и открывается на Mac (`tar -tzf track_b_results.tar.gz | head`).  
**Только после этого зайди в Vast.ai и нажми `Destroy` (именно Destroy, а не Stop — остановленный инстанс всё равно списывает деньги за диск!).**
