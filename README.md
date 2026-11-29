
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

Файл навчених ваг SRGAN.pt необхідно розмістити
у папці weights/.

## Запуск програми

```cmd
python -m streamlit run app.py
```

## Експериментальне дослідження

Дослідження проведено на 30 фотографіях із використанням
гаусівського шуму з рівнями 0, 5, 15 та 25.

Підготовка даних, запуск дослідження та побудова графіків:

```cmd
python -m experiments.prepare_dataset
python -m experiments.evaluate
python -m experiments.plot_results
```

Для підготовки даних архів sample-data.zip необхідно
попередньо розпакувати в data/sample/.

Результати зберігаються у папці results/.

## Джерела

- [Архітектура та ваги SRGAN](https://github.com/dongheehand/SRGAN-PyTorch)
- [Тестовий датасет](https://data.labs.loc.gov/free-to-use/)
