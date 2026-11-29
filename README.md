
# ArchiveSR

Система підвищення роздільної здатності архівних фотографій
за допомогою попередньо навченої моделі SRGAN.

## Функціональність

- Масштабування зображень у 4 рази.
- Методи Bilinear, Bicubic та SRGAN.
- Візуальне порівняння результатів.
- Вимірювання часу оброблення.
- Завантаження результатів у форматі PNG.
- Оцінювання якості за MSE, PSNR та SSIM.

## Технології

Python 3.12, PyTorch, CUDA, Streamlit, Pillow,
NumPy, Scikit-image, Pandas, Matplotlib.

## Встановлення

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Завантажте [ваги SRGAN.pt](https://drive.google.com/file/d/1-HmcV5X94u411HRa-KEMcGhAO1OXAjAc/view)
у папку `weights/`. Генератор SRGAN має 16 залишкових блоків і масштабує
зображення у 4 рази за кожною віссю. За відсутності CUDA використовується CPU.

## Запуск програми

```cmd
python -m streamlit run app.py
```

Запускайте команди з кореня проєкту. Для контрольного прикладу завантажте
`data/archive/photo.jpg` (960×661), виберіть «Порівняти всі методи» й
натисніть «Збільшити роздільну здатність». Для кожного методу з’явиться
результат 3840×2644 з можливістю завантажити PNG. Підтримуються JPG, JPEG і PNG
з розміром до 1024 пікселів за кожною віссю.

## Експериментальне дослідження

Дослідження проведено на 30 фотографіях із використанням
гаусівського шуму з рівнями 0, 5, 15 та 25.

Для підготовки даних розпакуйте
[sample-data.zip](https://data.labs.loc.gov/free-to-use/sample-data.zip) у
`data/sample/`. Файл метаданих має бути за шляхом
`data/sample/ftu/sample-data/metadata.csv`.

Підготуйте дані, запишіть новий експеримент в окремий каталог і побудуйте графіки:

```cmd
python -m experiments.prepare_dataset
python -m experiments.evaluate results/run-01
python -m experiments.plot_results results/run-01
```

Підготовку даних можна пропустити, якщо `data/test/` уже містить тестові PNG.
Скрипт оцінювання зупиняється, якщо у вибраному каталозі вже є CSV експерименту.

## Джерела

- [Архітектура та ваги SRGAN](https://github.com/dongheehand/SRGAN-PyTorch)
- [Тестовий датасет](https://data.labs.loc.gov/free-to-use/)
