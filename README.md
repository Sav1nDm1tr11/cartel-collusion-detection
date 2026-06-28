# Cartel Collusion Detection in Public Procurement

Проект решает задачу бинарной классификации закупок: определить, похожа ли закупка на картельный сговор (`Картель = 1`). Финальная модель - ансамбль из 15 LightGBM-моделей с leakage-safe target encoding, bid-screen признаками и noise audit; на честной OOF-валидации получены **F1 = 0.7337**, **precision = 0.7455**, **recall = 0.7224**, **ROC-AUC = 0.9543**. Финальный public-selected score сохранён в артефактах как **0.71726**.

## Контекст задачи

Картельные сговоры в закупках редко видны по одному полю таблицы: участники могут имитировать конкуренцию, подавать близкие ставки, повторяться парами или иметь устойчивые связи с организаторами. Практическая цель модели - не вынести юридический вердикт, а сформировать risk-screening: ранжировать закупки для последующей проверки аналитиком.

Модель оптимизируется под F1-score, потому что положительный класс редкий: в train только около 4% закупок размечены как картельные. Accuracy в такой задаче была бы бесполезной: модель, всегда предсказывающая `0`, получила бы около 96% accuracy, но не нашла бы картели.

## Данные

| Датасет | Строк | Колонок | Целевая переменная |
|---|---:|---:|---|
| `data/Train.xlsx` | 54 007 | 37 | `Картель` |
| `data/Test.xlsx` | 13 502 | 36 | отсутствует |

Баланс классов в train:

| Класс | Строк | Доля |
|---:|---:|---:|
| `0` | 51 846 | 95.9987% |
| `1` | 2 161 | 4.0013% |

Основные группы признаков:

| Группа | Примеры | Зачем используется |
|---|---|---|
| Денежные признаки | `НМЦ`, `Цена договора`, `Предложение победителя`, отношения к НМЦ | Нормализуют масштаб закупки и снижение цены |
| Процедурные даты | дата публикации, окончание заявок, отбор, протокол | Ловят сезонность и длительность этапов |
| Категории закупки | валюта, тип торгов, способ отбора, ЭТП, регион | Описывают контекст процедуры |
| Участники и ставки | число участников, разброс ставок, gap между двумя минимальными ставками | Ищут bid-rigging паттерны |
| Entity history | поставщик, победитель, организатор, пары участников | Ловят повторяющиеся связи и совместное участие |
| Target encoding | риск поставщика, победителя, организатора, участников | Даёт исторический cartel-rate без leakage |

## Как работает модель

Пайплайн построен вокруг табличного градиентного бустинга LightGBM. Каждая закупка превращается в набор числовых, категориальных и entity-признаков, после чего модель выдаёт вероятность картеля. Класс `1` ставится не по дефолтному порогу 0.5, а по порогу **0.387**, выбранному на OOF-предсказаниях для максимизации F1.

Ключевые технические блоки:

| Блок | Что делает |
|---|---|
| Parsing | Приводит суммы, проценты и даты к числам; разбирает поле `Участники` на компании, ИНН-префиксы и ставки |
| Bid screens | Считает число ставок, min/max/mean/std, coefficient of variation, relative range, low-bid gap и долю одинаковых ставок |
| Frequency features | Считает частоты поставщиков, победителей, организаторов, пар `организатор-поставщик` и co-bidding пар на train+test без использования target |
| Leakage-safe target encoding | Для validation fold обучается только на fit-части; для train-строк внутри fit используется внутренний OOF encoding |
| Noise audit | Отдельный OOF-pass находит 800 строк с минимальной self-confidence; они удаляются из fit-частей, но остаются в validation |
| Seed bagging | Обучает 5 folds x 3 seed bags = 15 LightGBM-моделей |
| Weighted averaging | Усредняет bags с весами `0.10 / 0.70 / 0.20`, подобранными по OOF F1 |
| Threshold tuning | Подбирает порог вероятности по OOF, а не использует 0.5 |

Почему target encoding сделан осторожно: если считать cartel-rate компании по всей train-таблице сразу, строка увидит собственную метку и качество станет нечестным. Поэтому encoding строится fold-safe: validation labels не участвуют в признаках validation, а train-строки получают внутренние OOF-значения.

## Пайплайн

1. Загрузка `data/Train.xlsx` и `data/Test.xlsx`.
2. Очистка числовых, процентных и датовых полей.
3. Парсинг участников закупки: компании, ставки, ИНН-префиксы, пары со-участников.
4. Feature engineering:
   - static price/procedure features;
   - bid-screen features;
   - company/entity frequency features;
   - co-bidding and organizer-supplier history;
   - cold-start diagnostics;
   - leakage-safe target encoding.
5. 5-fold Stratified CV с сохранением OOF-предсказаний.
6. Noise audit и удаление 800 наиболее подозрительных train-меток из fit-частей.
7. Обучение LightGBM-ансамбля: 5 folds x 3 bags.
8. Подбор весов bags и threshold по OOF F1.
9. Сохранение `model_bundle.joblib`, метрик, графиков, OOF-прогнозов и submission.
10. Финальный rank-level postprocess `plateau_restore09_remove_next02`, выбранный по public leaderboard, сохраняется отдельно от честного OOF-threshold baseline.

## Результаты

### Финальная OOF-валидация

| Метрика | Значение |
|---|---:|
| F1 | 0.733725 |
| Precision | 0.745463 |
| Recall | 0.722351 |
| ROC-AUC | 0.954331 |
| PR-AUC | 0.744877 |
| Threshold | 0.387 |
| Positive prediction rate | 3.8773% |
| Обученных моделей | 15 |

### Сравнение кандидатов

| Кандидат | F1 | Precision | Recall | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| `legacy_baseline_full_cv` | 0.733725 | 0.745463 | 0.722351 | 0.954331 | 0.744877 |
| `extended_probe_cv` | 0.709813 | 0.716848 | 0.702915 | 0.949352 | 0.723329 |
| `optuna_extended_search_best` | 0.709512 | - | - | - | - |

### Cold-start и сегменты

| Сегмент | Строк | F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| Все OOF-строки | 54 007 | 0.733725 | 0.745463 | 0.722351 |
| Rare supplier | 8 165 | 0.410526 | 0.541667 | 0.330508 |
| Rare winner | 29 278 | 0.749349 | 0.794475 | 0.709073 |
| Rare participant group | 9 399 | 0.743860 | 0.762590 | 0.726027 |
| Repeated co-bid pair | 22 798 | 0.712788 | 0.712042 | 0.713536 |

### Ключевые выводы

- Главный прирост дают не текстовые признаки, а история сущностей: поставщики, победители, организаторы, пары участников и leakage-safe target encoding.
- Расширенные cold-start, group и coalition признаки полезны для диагностики, но в текущем full-CV не побили проверенный legacy baseline.
- Optuna и feature selection не улучшили финальный результат: полный legacy-набор из 80 признаков оказался сильнее расширенного top-150.
- Контринтуитивная находка: новые/редкие поставщики - самый слабый сегмент модели, хотя rare winner и rare participant group остаются качественными.
- Public-selected postprocess улучшает leaderboard score до 0.71726, но для практического применения честным baseline следует считать OOF-threshold submission.

## Графики

<p align="center">
  <img src="plots/class_balance.png" width="45%">
  <img src="plots/entity_overlap.png" width="45%">
</p>

<p align="center">
  <img src="plots/fold_metrics.png" width="45%">
  <img src="plots/bag_quality_weights.png" width="45%">
</p>

<p align="center">
  <img src="plots/threshold_metrics.png" width="45%">
  <img src="plots/oof_distributions.png" width="45%">
</p>

<p align="center">
  <img src="plots/precision_recall_curve.png" width="45%">
  <img src="plots/roc_curve.png" width="45%">
</p>

<p align="center">
  <img src="plots/confusion_matrix.png" width="45%">
  <img src="plots/feature_importance.png" width="45%">
</p>

<p align="center">
  <img src="plots/experiment_comparison.png" width="45%">
  <img src="plots/running_best_f1.png" width="45%">
</p>

<p align="center">
  <img src="plots/learning_curve.png" width="45%">
  <img src="plots/noise_audit.png" width="45%">
</p>

<p align="center">
  <img src="plots/feature_selection.png" width="45%">
  <img src="plots/optuna_param_importance.png" width="45%">
</p>

## Структура репозитория

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/
│   ├── Train.xlsx                         # обучающая выборка
│   └── Test.xlsx                          # тестовая выборка без target
├── notebooks/
│   └── final_notebook.ipynb               # полный pipeline от Excel до submission
├── src/
│   ├── utils.py                           # парсинг, метрики, графики, валидация submission
│   ├── alternative_experiments.py         # альтернативные feature set эксперименты
│   ├── alternative_top3_blend.py          # альтернативный blend ранжирований
│   ├── date_ablation_experiment.py        # проверка роли дат
│   └── strong_no_te_experiment.py         # эксперимент без target encoding
├── plots/                                 # PNG-графики для README и диагностики
├── reports/
│   ├── ARCHITECTURE_AND_EXPERIMENT_REPORT.md
│   ├── PRACTICAL_EVALUATION_STRATEGY.md
│   ├── TEAM_SOLUTION_GUIDE.md
│   ├── final_summary.json
│   ├── public_selected_submission_metadata.json
│   ├── model_metadata.json
│   ├── metrics/                           # CSV-таблицы метрик
│   └── submissions/                       # финальные submission-файлы
└── models/
    └── model_bundle.joblib                # обученный ансамбль LightGBM
```

## Запуск

```bash
git clone https://github.com/Sav1nDm1tr11/cartel-collusion-detection.git
cd cartel-collusion-detection
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/final_notebook.ipynb
```

В ноутбуке выполните `Run All`. Данные загружаются из `../data/` относительно папки ноутбука, код импортируется из `../src/`, графики сохраняются в `plots/`, а таблицы и JSON-отчёты - в `reports/`.

Smoke-запуск без полного переобучения:

```bash
SUPER_FINAL_SMOKE=1 jupyter nbconvert --to notebook --execute notebooks/final_notebook.ipynb --inplace
```

Полный запуск с расширенными full-CV экспериментами:

```bash
SUPER_FINAL_FULL_EXTENDED=1 jupyter nbconvert --to notebook --execute notebooks/final_notebook.ipynb --inplace
```

## Повторное использование обученной модели

Обученный ансамбль сохранён в `models/model_bundle.joblib`. Он содержит 15 fitted LightGBM estimators, fold-specific target encoders, список признаков, веса seed bags, threshold и test probabilities. Это позволяет анализировать модель и воспроизводить baseline-прогноз без полного переобучения.

## Стек технологий

- Python 3.12
- pandas, numpy
- scikit-learn
- LightGBM
- Optuna
- matplotlib, seaborn
- openpyxl
- joblib
- Jupyter Notebook

## Навыки, применённые в проекте

- Постановка ML-задачи для редкого положительного класса и выбор корректной метрики.
- Feature engineering для табличных закупочных данных: суммы, даты, процедуры, участники, ставки.
- Парсинг semi-structured поля `Участники` и построение bid-screen признаков.
- Entity-based modeling: поставщики, победители, организаторы, co-bidding пары, organizer-supplier history.
- Leakage-aware validation: Stratified K-Fold, OOF-предсказания, fold-safe target encoding.
- Работа с noisy labels через self-confidence audit.
- Обучение и сравнение ансамблей LightGBM с seed bagging и weighted averaging.
- Подбор threshold по OOF F1 вместо дефолтного порога классификации.
- Анализ cold-start сегментов и ограничений модели для практического внедрения.
- Интерпретация результатов через feature importance, PR/ROC curves, confusion matrix и learning curve.
- Подготовка воспроизводимых артефактов: notebook, requirements, model bundle, metrics, reports, plots.

## Ограничения

Модель должна использоваться как инструмент приоритизации проверки, а не как автоматическое доказательство нарушения. Для реального внедрения нужны time-split validation, cold-start validation, calibration, precision@K под загрузку аналитиков и регулярный мониторинг drift.

## Лицензия

MIT License. См. `LICENSE`.
