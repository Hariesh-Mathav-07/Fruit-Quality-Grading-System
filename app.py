from pathlib import Path
from datetime import datetime

import pandas as pd
import streamlit as st
from PIL import Image

from streamlit_autorefresh import st_autorefresh

from prediction import load_models, predict_fruit
from database import create_table, save_prediction, get_prediction_history


BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "captured_images"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)


GRADE_MAPPING = {
    "Good": "Grade A",
    "Mixed": "Grade B",
    "Bad": "Grade C",
    "Grade A": "Grade A",
    "Grade B": "Grade B",
    "Grade C": "Grade C"
}


st.set_page_config(
    page_title="Fruit Quality Grading System",
    layout="wide"
)


st.title("Fruit Quality Grading System")

create_table()


@st.cache_resource
def get_models():
    return load_models()


st.subheader("Automatic Hardware Monitoring")

st_autorefresh(
    interval=2000,
    key="hardware_refresh"
)


try:

    history = get_prediction_history()

    if history:

        latest = history[0]

        latest_image_path = latest["image_path"]

        col1, col2 = st.columns([1, 2])

        with col1:

            st.write("Latest Captured Fruit")

            if Path(latest_image_path).exists():

                latest_image = Image.open(
                    latest_image_path
                ).convert("RGB")

                st.image(
                    latest_image,
                    use_container_width=True
                )

            else:

                st.warning(
                    "Latest image file was not found."
                )

        with col2:

            st.write("Latest Prediction")

            st.write(
                f"Inspection ID: {latest['id']}"
            )

            st.write(
                f"Timestamp: {latest['timestamp']}"
            )

            result_col1, result_col2, result_col3 = st.columns(3)

            with result_col1:

                st.write("EfficientNetB0")

                st.write(
                    f"Fruit: {latest['efficientnet_fruit']}"
                )

                grade = GRADE_MAPPING.get(
                    latest["efficientnet_quality"],
                    latest["efficientnet_quality"]
                )

                st.write(f"Grade: {grade}")

                confidence = float(
                    latest["efficientnet_confidence"]
                )

                st.write(
                    f"Confidence: {confidence:.2f}%"
                )

                st.progress(
                    max(
                        0.0,
                        min(
                            1.0,
                            confidence / 100
                        )
                    )
                )

            with result_col2:

                st.write("MobileNetV2")

                st.write(
                    f"Fruit: {latest['mobilenet_fruit']}"
                )

                grade = GRADE_MAPPING.get(
                    latest["mobilenet_quality"],
                    latest["mobilenet_quality"]
                )

                st.write(f"Grade: {grade}")

                confidence = float(
                    latest["mobilenet_confidence"]
                )

                st.write(
                    f"Confidence: {confidence:.2f}%"
                )

                st.progress(
                    max(
                        0.0,
                        min(
                            1.0,
                            confidence / 100
                        )
                    )
                )

            with result_col3:

                st.write("ResNet50")

                st.write(
                    f"Fruit: {latest['resnet_fruit']}"
                )

                grade = GRADE_MAPPING.get(
                    latest["resnet_quality"],
                    latest["resnet_quality"]
                )

                st.write(f"Grade: {grade}")

                confidence = float(
                    latest["resnet_confidence"]
                )

                st.write(
                    f"Confidence: {confidence:.2f}%"
                )

                st.progress(
                    max(
                        0.0,
                        min(
                            1.0,
                            confidence / 100
                        )
                    )
                )

    else:

        st.info(
            "Waiting for the first hardware inspection..."
        )

except Exception as error:

    st.error(
        f"Could not load automatic prediction: {error}"
    )


st.divider()


st.subheader("Manual Image Prediction")

st.write(
    "Upload a fruit image to compare predictions from three trained models."
)


uploaded_file = st.file_uploader(
    "Choose a fruit image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    col1, col2 = st.columns([1, 2])

    with col1:

        st.subheader("Uploaded Image")

        st.image(
            image,
            use_container_width=True
        )

    with col2:

        if st.button(
            "Predict Fruit Quality",
            type="primary"
        ):

            timestamp_for_file = datetime.now().strftime(
                "%Y%m%d_%H%M%S_%f"
            )

            image_path = (
                IMAGE_DIR /
                f"fruit_{timestamp_for_file}.png"
            )

            try:

                image.save(
                    image_path
                )

                with st.spinner(
                    "Loading models and predicting..."
                ):

                    models = get_models()

                    results = predict_fruit(
                        str(image_path),
                        models
                    )

                save_prediction(
                    str(image_path),
                    results
                )

                st.success(
                    "Prediction completed and saved to the database."
                )

                st.caption(
                    f"Saved at: {image_path}"
                )

                st.subheader(
                    "Prediction Results"
                )

                for model_name, result in results.items():

                    st.markdown(
                        f"### {model_name}"
                    )

                    st.write(
                        f"Fruit: {result['fruit']}"
                    )

                    original_quality = result[
                        "quality"
                    ]

                    grade = GRADE_MAPPING.get(
                        original_quality,
                        original_quality
                    )

                    st.write(
                        f"Grade: {grade}"
                    )

                    confidence = float(
                        result["confidence"]
                    )

                    st.progress(
                        max(
                            0.0,
                            min(
                                1.0,
                                confidence / 100
                            )
                        )
                    )

                    st.write(
                        f"Confidence: {confidence:.2f}%"
                    )

                    st.divider()

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )


st.subheader("Prediction History")


try:

    history = get_prediction_history()

    if history:

        history_df = pd.DataFrame(
            history
        )

        quality_columns = [
            "efficientnet_quality",
            "mobilenet_quality",
            "resnet_quality"
        ]

        for column in quality_columns:

            if column in history_df.columns:

                history_df[column] = (
                    history_df[column]
                    .map(GRADE_MAPPING)
                    .fillna(
                        history_df[column]
                    )
                )

        display_columns = [
            "id",
            "timestamp",
            "image_path",
            "efficientnet_fruit",
            "efficientnet_quality",
            "efficientnet_confidence",
            "mobilenet_fruit",
            "mobilenet_quality",
            "mobilenet_confidence",
            "resnet_fruit",
            "resnet_quality",
            "resnet_confidence"
        ]

        st.dataframe(
            history_df[display_columns],
            use_container_width=True,
            hide_index=True
        )

        csv_data = (
            history_df[display_columns]
            .to_csv(index=False)
            .encode("utf-8")
        )

        st.download_button(
            "Download Prediction History (CSV)",
            data=csv_data,
            file_name="fruit_prediction_history.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No predictions have been saved yet."
        )

except Exception as error:

    st.error(
        f"Could not load prediction history: {error}"
    )