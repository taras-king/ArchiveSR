
import streamlit as st
from io import BytesIO
from time import perf_counter

from src.preprocessing import load_image
from src.interpolation import upscale_bilinear, upscale_bicubic
from src.inference import load_model, upscale_srgan


@st.cache_resource
def get_model():
    return load_model()


def clear_result():
    st.session_state.pop("results", None)


def process_image(image, method):
    if method == "SRGAN":
        model = get_model()

    start = perf_counter()

    if method == "Bilinear":
        result = upscale_bilinear(image)

    elif method == "Bicubic":
        result = upscale_bicubic(image)

    else:
        result = upscale_srgan(image, model)

    elapsed = perf_counter() - start

    return result, elapsed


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
        key=method
    )


st.set_page_config(
    page_title="ArchiveSR",
    layout="wide"
)

st.title("ArchiveSR")
st.write("Підвищення роздільної здатності архівних фотографій")

methods = ["Bilinear", "Bicubic", "SRGAN"]

uploaded_file = st.file_uploader(
    "Завантажте зображення",
    type=["jpg", "jpeg", "png"],
    on_change=clear_result
)

method = st.selectbox(
    "Метод масштабування",
    methods + ["Порівняти всі методи"],
    on_change=clear_result
)

if uploaded_file is not None:
    try:
        image = load_image(uploaded_file)

    except Exception:
        st.error("Не вдалося відкрити зображення.")
        st.stop()

    if max(image.size) > 1024:
        st.warning(
            "Максимальний розмір зображення — 1024 пікселі "
            "за шириною або висотою."
        )
        st.stop()

    if st.button("Збільшити роздільну здатність"):
        clear_result()

        try:
            with st.spinner("Оброблення зображення..."):
                results = {}

                if method == "Порівняти всі методи":
                    selected_methods = methods
                else:
                    selected_methods = [method]

                for name in selected_methods:
                    results[name] = process_image(image, name)

                st.session_state.results = results

        except Exception as error:
            st.error(f"Помилка оброблення: {error}")

    if "results" in st.session_state:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Початкове зображення")
            st.image(image)
            st.write(
                f"Роздільна здатність: {image.width} × {image.height}"
            )

        for i, (name, result) in enumerate(
            st.session_state.results.items()
        ):
            column = col2 if i % 2 == 0 else col1

            with column:
                show_result(name, result[0], result[1])
