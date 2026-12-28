# Повтор эксперимента с seed 1338 на Vast.ai `1× RTX 3090`

Тот же код, те же данные, тот же план обучения, что и 13 декабря. Меняется только seed: **1338 вместо 1337**.
Результаты seed 1337 лежат в `results/track_b/runs/` и не будут затронуты: новые запуски пишутся в `runs/track_b/*_seed1338`.

## Что добавлено в этот архив

| Файл | Зачем |
|---|---|
| `scripts/run_seed.sh` | Одна команда: обучает candidate → ablation → control с `SEED=1338`, потом считает бенчмарки, сравнивает с seed 1337 и упаковывает результаты. Если сервер перезагрузился, просто запусти команду ещё раз: готовые модели пропустит, прерванную продолжит с последнего чекпоинта. |
| `scripts/check_seed_start.sh` | Проверка в первые минуты: что seed действительно поменялся и что candidate и ablation стартуют одинаково. |
| `experiments/track_b/compare_seeds.py` | Таблица candidate vs ablation по каждому seed: сколько проверок выиграно (было 66/66), итоговая и средняя разница, процент отыгрыша (было 39%). |

Сам код обучения не менялся: `scripts/run_track_b.sh` уже умел брать seed из переменной `SEED`.

## Время и деньги

| Что | Время |
|---|---|
| Установка + тесты | ~10 мин |
| Сборка 3B-данных (сервер новый, данные надо собрать заново) | 1,5–3 ч |
| GPU-пилот | ~15 мин |
| candidate (9,6 ч) + ablation (9,6 ч) + control (10,6 ч) | ~30 ч |
| Бенчмарки | ~1 ч |
| **Итого** | **≈ 33–35 ч ≈ $7,5–8** при $0,22/ч |

Дешёвый вариант без control (`ARMS="candidate ablation"`): ≈ 23–24 ч ≈ $5–5,5.
На балансе Vast.ai было $2,16 — пополните до ~$10 (или ~$7 для дешёвого варианта), чтобы точно хватило.

---

## Шаги 0–4: как в прошлый раз

Делайте **Шаги 0–4 из `RUN_ON_VAST_RTX3090.md`** (аренда, загрузка архива, `tmux`, установка, тесты, сборка данных) с одной разницей — имя архива:

```bash
# на Mac
scp -P PORT "miniple_track_b_3090_seed1338.zip" root@IP:/workspace/
# на сервере
cd /workspace && unzip miniple_track_b_3090_seed1338.zip -d miniple && cd miniple/track_b_3090
tmux new -s work
```

Тесты в шаге 3 должны снова показать **94 tests OK**, в шаге 4 — `val_l2.bin` SHA256 PASS.

## Шаг 5: короткий GPU-пилот (~15 мин)

```bash
GPU_ID=0 bash scripts/gpu_pilot_track_b.sh
```
Идём дальше, только если всё как в прошлый раз: без ошибок, память `< 23 GiB`, генерация `PASS`.

## Шаг 6: запуск seed 1338 (одна команда, ~30 ч, Mac можно закрыть)

Внутри `tmux`:

```bash
source .venv/bin/activate
GPU_ID=0 bash scripts/run_seed.sh
```

(Дешёвый вариант: `ARMS="candidate ablation" GPU_ID=0 bash scripts/run_seed.sh`.)

Порядок: **candidate → ablation → control**. Самая важная пара идёт первой: если что-то сломается ближе к концу, главное сравнение уже будет готово.

### Проверка через 5–10 минут после старта (обязательно)

`Ctrl+B`, потом `%` (второе окно), и:

```bash
bash scripts/check_seed_start.sh
```

Нужно увидеть у candidate шаг-1 loss **не** равный `9.365549087524414` (это seed 1337) и строку `Nothing wrong so far.`
Если написано `PROBLEM` — остановите обучение (`Ctrl+C` в первом окне) и напишите нам.

### Вторая проверка, когда стартует ablation (~через 10 ч)

Снова `bash scripts/check_seed_start.sh` → должно быть `OK: candidate and ablation start identically.`

### Мониторинг (по желанию)

```bash
python experiments/track_b/monitor.py runs/track_b/candidate_seed1338 \
  runs/track_b/ablation_seed1338 runs/track_b/control_seed1338 \
  --out runs/track_b/PROGRESS_seed1338.md --watch --interval 600
```

### Если связь оборвалась или сервер перезагрузился

`ssh ...`, потом `tmux attach -t work`. Если обучение остановилось — просто запустите ту же команду ещё раз:
```bash
cd /workspace/miniple/track_b_3090 && source .venv/bin/activate && GPU_ID=0 bash scripts/run_seed.sh
```
Готовые модели будут пропущены, прерванная продолжит с `latest.pt`. Папки `runs/` и `data/` **не удалять**.

## Шаг 7: скачать и удалить сервер

В конце скрипт сам напишет `Done. Download /workspace/miniple/track_b_seed1338_results.tar.gz ...` и покажет таблицу сравнения seed 1337 и 1338.

На Mac:
```bash
scp -P PORT root@IP:/workspace/miniple/track_b_seed1338_results.tar.gz .
tar -tzf track_b_seed1338_results.tar.gz | head
```
Архив открывается → **Destroy** на Vast.ai (не Stop!).

Пришлите `track_b_seed1338_results.tar.gz` Севинч — из него посчитаем результаты для отчёта.
