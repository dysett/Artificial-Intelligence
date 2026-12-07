# Лабораторна робота №2. Класифікація родзинок за фотографіями

Ноутбук визначає категорію родзинки з JPG. Використано три методи з розділу 19 підручника *Artificial Intelligence: A Modern Approach*. Це логістична регресія, дерево рішень і випадковий ліс.

| Модель | Правильні прогнози на 719 відкладених фото | Точність |
| --- | ---: | ---: |
| Дерево рішень | 513 | 71,3% |
| Випадковий ліс | 539 | 75,0% |
| Логістична регресія | 542 | 75,4% |

## Застосунок для Windows x64

Відкрийте завантажений файл подвійним клацанням. Застосунок покаже тестове фото й оцінки трьох моделей. Для власного JPG або PNG виберіть **«Відкрити фото»**. [Завантажити EXE](https://github.com/dysett/Artificial-Intelligence/releases/download/v1.0.0/RaisinClassifier.exe) · [Код інтерфейсу](raisin_app.py)

## Перевірити навчені моделі

У цій папці є [три збережені моделі](photo_models.joblib) та [тестове фото категорії Grade 1](examples/RAISIN_GRADE1_121.jpg). Команди нижче призначені для PowerShell у цій папці. Потрібен Python 3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe predict_photo.py
```

Команда виведе прогноз кожної моделі й оцінку для кожної категорії. Для власного фото передайте шлях як аргумент, наприклад `.\.venv\Scripts\python.exe predict_photo.py "my_photo.jpg"`.

## Повторити навчання в Jupyter

1. Виконайте `.\.venv\Scripts\python.exe download_photos.py`. Скрипт завантажить архів і дістане 2 880 JPG категорій **Black**, **Grade 1** та **Premium** у папку `photos/`. Для вже завантаженого архіву використайте `.\.venv\Scripts\python.exe download_photos.py --archive "path/to/dataset.zip"`.
2. Запустіть `.\.venv\Scripts\python.exe -m jupyterlab raisin_photo_classification.ipynb`. На Windows можна відкрити [start_jupyter.cmd](start_jupyter.cmd).
3. Виберіть **Run → Run All Cells**. Розділ 5 містить результати тесту, розділ 7 показує прогноз усіх моделей для вибраного JPG.

У [ноутбуці](raisin_photo_classification.ipynb) збережено таблиці й графіки останнього перевіреного запуску. Для оцінювання використано 2 160 навчальних і 719 тестових знімків після вилучення одного дубліката.

## Джерело фотографій

Choudhary, C., Kale, A., Rajput, J., Meshram, V., & Meshram, V. (2023). *Dry Fruit Image Dataset*, V1. Mendeley Data. Приклад JPG поширюється за умовами CC BY 4.0 з атрибуцією авторам. ZIP для повторного навчання завантажується з публічного дзеркала. [Оригінальний датасет](https://doi.org/10.17632/yfhgn8py5f.1) · [Ліцензія](https://creativecommons.org/licenses/by/4.0/) · [Дзеркало](https://www.kaggle.com/datasets/warcoder/dry-fruits-image)
