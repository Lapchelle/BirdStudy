# Жизненный цикл `manifest_fragments.csv`

Манифест — это **центральный артефакт** проекта. Он проходит через 6 этапов и связывает все скрипты пайплайна в единую систему.

---

## 1. Этапы жизненного цикла

```
┌─────────────────────────────────────────────────────────────────────┐
│  ЭТАП 1: Создание (cut_fragments.py)                                │
│  └─→ manifest_fragments.csv (пустые label, fragment_type, split)    │
│                                                                      │
│  ЭТАП 2: Разметка в Label Studio                                    │
│  └─→ Экспорт CSV → Обновление колонок label, fragment_type          │
│                                                                      │
│  ЭТАП 3: Генерация спектрограмм (generate_spectrograms.py)          │
│  └─→ Чтение манифеста → создание .npy файлов                        │
│                                                                      │
│  ЭТАП 4: Разделение на сплиты (split_dataset.py)                    │
│  └─→ Заполнение колонки split (train/val/test)                      │
│                                                                      │
│  ЭТАП 5: Валидация (validate_dataset.py)                            │
│  └─→ Проверка баланса, конфига, спектрограмм                        │
│                                                                      │
│  ЭТАП 6: Обучение (train_nn1.py, quantize_nn1.py)                   │
│  └─→ DataLoader читает манифест → обучение модели                   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 2. ЭТАП 1: Создание манифеста

### Скрипт: `cut_fragments.py`

**Команда:**
```bash
python cut_fragments.py --input D:\bird_audio\raw --output D:\bird_audio\fragments
```

**Что происходит:**
1. Скрипт сканирует папку `D:\bird_audio\raw\` (mp3/wav)
2. Нарезает каждое аудио на фрагменты 2.5 с со скользящим шагом 2.0 с
3. Пропускает тишину (RMS < 1e-4)
4. Сохраняет фрагменты в `D:\bird_audio\fragments\`
5. Создаёт `manifest_fragments.csv`

**Начальная структура манифеста:**

| Колонка | Тип | Значение | Источник |
|---|---|---|---|
| `fragment_id` | str | `XC123456_0042_10500ms.wav` | Авто |
| `source_file` | str | `XC123456` | Авто |
| `start_ms` | int | `10500` | Авто |
| `duration_sec` | float | `2.5` | Авто (единый конфиг) |
| `rms` | float | `0.023456` | Авто |
| `label` | str | `""` (пусто) | **Заполняется в Label Studio** |
| `fragment_type` | str | `""` (пусто) | **Заполняется в Label Studio** |
| `split` | str | `""` (пусто) | **Заполняется split_dataset.py** |
| `window_config` | json | `{"window_sec": 2.5, ...}` | Авто (единый конфиг) |

**Пример файла после ЭТАПа 1:**
```csv
fragment_id,source_file,start_ms,duration_sec,rms,label,fragment_type,split,window_config
XC123456_0000_0ms.wav,XC123456,0,2.5,0.034567,,,,,"{""window_sec"": 2.5, ...}"
XC123456_0001_2000ms.wav,XC123456,2000,2.5,0.028901,,,,,"{""window_sec"": 2.5, ...}"
field_001_0000_0ms.wav,field_001,0,2.5,0.045678,,,,,"{""window_sec"": 2.5, ...}"
```

---

## 3. ЭТАП 2: Разметка в Label Studio

### Импорт в Label Studio

**Что загружается:**
- Файл `manifest_fragments.csv` как источник метаданных
- Папка `D:\bird_audio\fragments\` как аудио-файлы

**Конфигурация Label Studio (XML):**
```xml
<Audio name="audio" value="$fragment_id" />
<Choices name="label_l1" toName="audio">
    <Choice value="bird" />
    <Choice value="no_bird" />
    <Choice value="unsure" />
</Choices>
<Choices name="fragment_type" toName="audio" visibleWhen="label_l1 = bird">
    <Choice value="dense" />
    <Choice value="sparse" />
    <Choice value="truncated" />
</Choices>
```

**Что делает аннотатор:**
1. Слушает фрагмент через встроенный плеер
2. Выбирает `bird` / `no_bird` / `unsure`
3. Если `bird` — выбирает тип: `dense` / `sparse` / `truncated`
4. Сохраняет аннотацию

### Экспорт из Label Studio

**Формат:** CSV

**Структура экспорта:**
```csv
id,data.fragment_id,annotations.result.label_l1,annotations.result.fragment_type,...
1,XC123456_0000_0ms.wav,"[""bird""]","[""dense""]",...
2,XC123456_0001_2000ms.wav,"[""no_bird""]","",...
```

### Синхронизация с исходным манифестом

Скрипт-конвертер (нужно написать) объединяет экспорт LS с исходным манифестом:

```python
import pandas as pd
import json

# Загрузка
df_manifest = pd.read_csv("manifest_fragments.csv")
df_ls_export = pd.read_csv("ls_export.csv")

# Извлечение значений из JSON-структуры LS
def extract_choice(annotation_json, choice_name):
    try:
        results = json.loads(annotation_json)
        for r in results:
            if r.get("from_name") == choice_name:
                return r["value"]["choices"][0]
    except:
        pass
    return ""

df_ls_export["label"] = df_ls_export["annotations.result"].apply(
    lambda x: extract_choice(x, "label_l1")
)
df_ls_export["fragment_type"] = df_ls_export["annotations.result"].apply(
    lambda x: extract_choice(x, "fragment_type")
)

# Объединение по fragment_id
df_merged = df_manifest.merge(
    df_ls_export[["data.fragment_id", "label", "fragment_type"]],
    left_on="fragment_id",
    right_on="data.fragment_id",
    how="left"
)

# Заполнение пропусков (не размеченные фрагменты)
df_merged["label"] = df_merged["label"].fillna("")
df_merged["fragment_type"] = df_merged["fragment_type"].fillna("")

# Сохранение обратно в манифест
df_merged.to_csv("manifest_fragments.csv", index=False)
```

**Манифест после ЭТАПа 2:**
```csv
fragment_id,source_file,start_ms,duration_sec,rms,label,fragment_type,split,window_config
XC123456_0000_0ms.wav,XC123456,0,2.5,0.034567,bird,dense,,"{...}"
XC123456_0001_2000ms.wav,XC123456,2000,2.5,0.028901,no_bird,,,"{...}"
field_001_0000_0ms.wav,field_001,0,2.5,0.045678,bird,truncated,,"{...}"
```

---

## 4. ЭТАП 3: Генерация спектрограмм

### Скрипт: `generate_spectrograms.py`

**Команда:**
```bash
python generate_spectrograms.py ^
    --input D:\bird_audio\fragments ^
    --output D:\bird_audio\spectrograms ^
    --manifest D:\bird_audio\manifest_fragments.csv
```

**Что происходит:**
1. Читает `manifest_fragments.csv`
2. Для каждого `fragment_id` загружает соответствующий `.wav`
3. Проверяет длину (должна быть ровно 2.5 с)
4. Вычисляет log-mel спектрограмму по единому конфигу
5. Сохраняет как `.npy` (например, `XC123456_0000_0ms.npy`)
6. Сохраняет `window_config.json` рядом со спектрограммами

**Связь манифеста и спектрограмм:**
```
manifest_fragments.csv          spectrograms/
├── fragment_id                 ├── XC123456_0000_0ms.npy
│   XC123456_0000_0ms.wav  ──→  ├── XC123456_0001_2000ms.npy
│   XC123456_0001_2000ms.wav──→ ├── field_001_0000_0ms.npy
│   field_001_0000_0ms.wav ──→  └── window_config.json
```

---

## 5. ЭТАП 4: Разделение на сплиты

### Скрипт: `split_dataset.py`

**Команда:**
```bash
python split_dataset.py ^
    --manifest D:\bird_audio\manifest_fragments.csv ^
    --field-source "field_"
```

**Логика:**
1. Все фрагменты с `source_file` содержащим `field_` → **только в test**
2. Остальные фрагменты → разделение на train (70%) и val (15%)
3. Заполняет колонку `split`

**Манифест после ЭТАПа 4:**
```csv
fragment_id,source_file,start_ms,duration_sec,rms,label,fragment_type,split,window_config
XC123456_0000_0ms.wav,XC123456,0,2.5,0.034567,bird,dense,train,"{...}"
XC123456_0001_2000ms.wav,XC123456,2000,2.5,0.028901,no_bird,,val,"{...}"
field_001_0000_0ms.wav,field_001,0,2.5,0.045678,bird,truncated,test,"{...}"
```

---

## 6. ЭТАП 5: Валидация

### Скрипт: `validate_dataset.py`

**Команда:**
```bash
python validate_dataset.py ^
    --manifest D:\bird_audio\manifest_fragments.csv ^
    --spectro D:\bird_audio\spectrograms
```

**Что проверяется:**

| Проверка | Источник данных | Критерий |
|---|---|---|
| Единый конфиг окна | `window_config.json` vs `EXPECTED_CONFIG` | Полное совпадение |
| Баланс bird/no_bird | Колонка `label` | 0.8:1 – 1.2:1 |
| Распределение типов позитивов | Колонка `fragment_type` | 40/40/20% |
| Test = только полевые | `split` + `source_file` | 0 неполевых в test |
| Наличие спектрограмм | Папка `.npy` vs `fragment_id` | Совпадение количества |
| Размер спектрограмм | `.npy` файлы | (128, ~218) |
| Длина фрагментов | Колонка `duration_sec` | Все = 2.5 |

---

## 7. ЭТАП 6: Обучение

### Скрипт: `train_nn1.py`

**Команда:**
```bash
python train_nn1.py ^
    --manifest D:\bird_audio\manifest_fragments.csv ^
    --spectro D:\bird_audio\spectrograms ^
    --output D:\bird_audio\models\nn1_baseline
```

**Как используется манифест:**

```python
class BirdSpectrogramDataset(Dataset):
    def __init__(self, manifest_path, spectro_dir, split, augment=False):
        self.df = pd.read_csv(manifest_path)
        self.df = self.df[self.df["split"] == split]  # Фильтр по сплиту
        self.spectro_dir = Path(spectro_dir)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Загрузка спектрограммы по fragment_id
        npy_name = row["fragment_id"].replace(".wav", ".npy")
        spectrogram = np.load(self.spectro_dir / npy_name)
        
        # Метка из колонки label
        label = 1 if row["label"] == "bird" else 0
        
        return spectrogram, label
```

**Поток данных:**
```
manifest_fragments.csv
         │
         ├─→ filter by split="train" ──→ train_loader ──→ обучение
         ├─→ filter by split="val"   ──→ val_loader   ──→ валидация
         └─→ filter by split="test"  ──→ test_loader  ──→ финальная проверка
```

---

## 8. Сводная таблица: кто что делает с манифестом

| Скрипт | Читает колонки | Пишет колонки | Действие |
|---|---|---|---|
| `cut_fragments.py` | — | `fragment_id`, `source_file`, `start_ms`, `duration_sec`, `rms`, `window_config` | **Создаёт** манифест |
| Label Studio (экспорт) | `fragment_id` | `label`, `fragment_type` | **Обновляет** разметку |
| `generate_spectrograms.py` | `fragment_id`, `duration_sec` | — | Использует для генерации `.npy` |
| `split_dataset.py` | `source_file` | `split` | **Добавляет** сплиты |
| `validate_dataset.py` | Все | — | **Проверяет** целостность |
| `train_nn1.py` | `fragment_id`, `label`, `split` | — | **Загружает** в DataLoader |
| `quantize_nn1.py` | `fragment_id`, `split` | — | Калибровка квантования |

---

## 9. Версионирование манифеста

Согласно DATASET_STRATEGY v2.1, манифест должен версионироваться:

```bash
# Инициализация DVC
dvc init

# Добавление манифеста
dvc add D:\bird_audio\manifest_fragments.csv

# Коммит
git add manifest_fragments.csv.dvc
git commit -m "Dataset v0.1: labeled fragments"

# Push в remote
dvc push
```

**Версии манифеста:**

| Версия | Описание |
|---|---|
| `v0.1` | После `cut_fragments.py` (без разметки) |
| `v0.2` | После разметки L1 в Label Studio |
| `v0.3` | После разделения на сплиты |
| `v0.4` | После арбитража `unsure` орнитологом |
| `v1.0` | Финальная версия после active learning |

---

## 10. Ключевые правила работы с манифестом

1. **Один манифест на весь проект** — не создавать отдельные CSV для разных этапов.
2. **Не удалять колонки** — только добавлять/заполнять
3. **Не менять `fragment_id`** — это первичный ключ
4. **Не менять `window_config`** — он должен совпадать с Edge-прошивкой
5. **Версионировать каждое значимое изменение** через DVC
6. **Test set = только полевые данные** — контролировать через `source_file`
7. **Пустые значения** в `label`/`fragment_type` означают «не размечено»
