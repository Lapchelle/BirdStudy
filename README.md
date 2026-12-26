# BirdVoices: аудиопайплайн

Проект реализует жизненный цикл единого `manifest_fragments.csv`: нарезка аудио, импорт/синхронизация разметки Label Studio, log-mel спектрограммы, сплиты, валидация, обучение CNN и экспорт динамической INT8-модели.

## Установка

Требуется Python 3.10 или новее. Из корня проекта установите зависимости:

```powershell
python -m pip install -r requirements.txt
```

`miniaudio` декодирует MP3/WAV без отдельной установки `ffmpeg`; спектрограммы хранятся как NumPy-массивы, а `torch` используется только на этапах обучения и квантования.

## Запуск полного цикла

Данные и результаты по умолчанию хранятся вне исходной папки `BirdVoices`:

```powershell
python cut_fragments.py --input BirdVoices --output data\fragments --manifest data\manifest_fragments.csv
```

1. Импортируйте `data\manifest_fragments.csv` и папку `data\fragments` в Label Studio, применив `label_studio_config.xml`. Для каждой записи выберите `bird`, `no_bird` или `unsure`; для `bird` также выберите `dense`, `sparse` или `truncated`. Экспортируйте задания в CSV.
2. Объедините CSV-разметку с исходным манифестом:

   ```powershell
   python sync_labelstudio.py --manifest data\manifest_fragments.csv --export data\ls_export.csv
   ```

3. Сгенерируйте спектрограммы:

   ```powershell
   python generate_spectrograms.py --input data\fragments --output data\spectrograms --manifest data\manifest_fragments.csv
   ```

4. Создайте сплиты после получения разметки. Все фрагменты одного исходного аудио остаются в одном split; имя полевого источника должно содержать `field_` (маркер можно изменить параметром):

   ```powershell
   python split_dataset.py --manifest data\manifest_fragments.csv --field-source field_
   ```

   Не-полевые исходники распределяются примерно как 70% `train`, 15% `val`; оставшиеся примерно 15% не назначаются, поскольку согласно дорожной карте `test` предназначен исключительно для полевых записей. Распределение происходит по исходным записям, поэтому доли фрагментов могут отличаться.

5. Проверьте согласованность:

   ```powershell
   python validate_dataset.py --manifest data\manifest_fragments.csv --spectro data\spectrograms
   ```

   Проверка требует баланс `bird`/`no_bird` 0.8–1.2, распределение типов `dense`/`sparse`/`truncated` около 40/40/20 (допуск ±10 процентных пунктов), тест только из полевых источников, одинаковую конфигурацию и спектрограммы размером `(128, около 218)`. Не размеченные фрагменты сохраняются в манифесте, но не допускаются к обучению.

   Если уже размеченная выборка не сбалансирована, сформируйте отдельную воспроизводимую выборку (исходный манифест и спектрограммы не изменяются):

   ```powershell
   python balance_dataset.py --manifest data\manifest_fragments.csv --spectro data\spectrograms --output-manifest data\manifest_balanced.csv --output-spectro data\spectrograms_balanced
   python validate_dataset.py --manifest data\manifest_balanced.csv --spectro data\spectrograms_balanced
   ```

   По умолчанию берётся одинаковое число примеров двух классов, ограниченное меньшим классом; типы птиц выбираются в пропорции 40/40/20. Пустые и `unsure` метки исключаются, а случайный отбор фиксируется `--seed`.

6. Обучите baseline и, при наличии полевой размеченной выборки, оцените её:

   ```powershell
   python train_nn1.py --manifest data\manifest_fragments.csv --spectro data\spectrograms --output data\models\nn1_baseline
   ```

   Лучшая по validation loss модель сохраняется как `best_model.pt`, метрики — как `metrics.json`.

7. Экспортируйте динамически квантованную TorchScript-модель:

   ```powershell
   python quantize_nn1.py --model data\models\nn1_baseline\best_model.pt --manifest data\manifest_fragments.csv --spectro data\spectrograms --output data\models\nn1_int8.pt
   ```

   Динамическая INT8-квантизация применяется к полносвязным слоям; свёрточные слои остаются FP32. Обученные/размеченные данные не включены, поэтому сначала требуется выполнить Label Studio и добавить полевые записи для целевых balance/test критериев.

Любой этап также доступен через диспетчер, например `python main.py validate --manifest ... --spectro ...`; отдельные скрипты остаются самостоятельными CLI.

## Единая конфигурация

Параметры находятся в `bird_pipeline/config.py`: 22 050 Hz mono, окно 2.5 с, шаг нарезки 2.0 с, `n_fft=1024`, `hop_length=256`, 128 mel-полос. Скрипт спектрограмм сохраняет тот же конфиг в `window_config.json`; конфиг каждой записи хранится в манифесте. Этапы не удаляют пользовательские колонки манифеста.

Скрипты не инициализируют DVC автоматически. Для версионирования датасета следуйте DVC-командам из `ROADMAP.md` после настройки собственного репозитория и remote-хранилища.

Тесты запускаются из корня командой `python -m unittest discover -v`.