from functools import partial
from io import BytesIO
from time import perf_counter

import streamlit as st

from src.inference import load_model, upscale_srgan
from src.interpolation import upscale_bicubic, upscale_bilinear
from src.preprocessing import load_image


METHODS = {
    "Bilinear": upscale_bilinear,
    "Bicubic": upscale_bicubic,
    "SRGAN": upscale_srgan,
}
COMPARE_ALL = "Порівняти всі методи"

get_model = st.cache_resource(load_model)


def clear_results():
    st.session_state.pop("results", None)


def process_image(image, method):
    upscale = METHODS[method]
    if method == "SRGAN":
        upscale = partial(upscale, model=get_model())

    start = perf_counter()
    result = upscale(image)
    return result, perf_counter() - start


def show_result(method, image, elapsed):
    st.subheader(method)
    st.image(image)
    st.write(f"Роздільна здатність: {image.width} × {image.height}")
    st.write(f"Час оброблення: {elapsed:.3f} с")

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    st.download_button(
        "Завантажити PNG",
        data=buffer.getvalue(),
        file_name=f"{method.lower()}_x4.png",
        mime="image/png",
        key=method,
    )


st.set_page_config(page_title="ArchiveSR", layout="wide")
st.title("ArchiveSR")
st.write("Підвищення роздільної здатності архівних фотографій")

uploaded_file = st.file_uploader(
    "Завантажте зображення",
    type=["jpg", "jpeg", "png"],
    on_change=clear_results,
)
method = st.selectbox(
    "Метод масштабування",
    [*METHODS, COMPARE_ALL],
    on_change=clear_results,
)

if uploaded_file is None:
    st.stop()

try:
    image = load_image(uploaded_file)
except Exception:
    st.error("Не вдалося відкрити зображення.")
    st.stop()

if max(image.size) > 1024:
    st.warning("Максимальний розмір зображення — 1024 пікселі за шириною або висотою.")
    st.stop()

if st.button("Збільшити роздільну здатність"):
    clear_results()
    selected = list(METHODS) if method == COMPARE_ALL else [method]
    try:
        with st.spinner("Оброблення зображення..."):
            st.session_state.results = {
                name: process_image(image, name) for name in selected
            }
    except Exception as error:
        st.error(f"Помилка оброблення: {error}")

if "results" in st.session_state:
    columns = st.columns(2)
    with columns[0]:
        st.subheader("Початкове зображення")
        st.image(image)
        st.write(f"Роздільна здатність: {image.width} × {image.height}")

    for index, (name, (result, elapsed)) in enumerate(st.session_state.results.items()):
        with columns[(index + 1) % 2]:
            show_result(name, result, elapsed)
