
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import pandas as pd

from PIL import Image

st.set_page_config(
    page_title="EmotiScan AI",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

EMOTIONS = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise"
]

EMOTION_ICONS = {
    "Angry": "😠",
    "Disgust": "🤢",
    "Fear": "😨",
    "Happy": "😊",
    "Neutral": "😐",
    "Sad": "😢",
    "Surprise": "😲"
}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #101827;
    color: #F8FAFC;
}

[data-testid="stHeader"] {
    background: #101827;
}

[data-testid="stSidebar"] {
    background: #182438;
    border-right: 1px solid #34445E;
}

[data-testid="stSidebar"] * {
    color: #F1F5F9 !important;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4, p, label {
    color: #F8FAFC;
}

.hero {
    background: linear-gradient(120deg, #263A63, #253C57);
    border: 1px solid #526A91;
    border-radius: 20px;
    padding: 30px;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 36px;
    font-weight: 800;
    color: #FFFFFF;
    margin-bottom: 10px;
}

.hero-description {
    color: #E2E8F0;
    font-size: 16px;
    line-height: 1.7;
}

.section-heading {
    color: #FFFFFF;
    font-size: 22px;
    font-weight: 700;
    margin: 20px 0 14px 0;
}

.info-card {
    background: #1E2D43;
    border: 1px solid #405572;
    border-radius: 15px;
    padding: 20px;
    text-align: center;
    min-height: 115px;
}

.info-number {
    color: #A5B4FC;
    font-size: 27px;
    font-weight: 800;
}

.info-label {
    color: #E2E8F0;
    font-size: 13px;
    margin-top: 8px;
    font-weight: 500;
}

.content-card {
    background: #1A293E;
    border: 1px solid #3C506C;
    border-radius: 16px;
    padding: 20px;
}

.prediction-card {
    background: linear-gradient(135deg, #263B61, #263C50);
    border: 1px solid #617A9F;
    border-radius: 18px;
    padding: 25px;
    text-align: center;
    margin-bottom: 18px;
}

.prediction-emoji {
    font-size: 58px;
}

.prediction-name {
    color: #FFFFFF;
    font-size: 32px;
    font-weight: 800;
    margin: 10px 0;
}

.prediction-description {
    color: #E2E8F0;
    font-size: 14px;
}

.stButton > button {
    background: #7256D9;
    color: #FFFFFF !important;
    border: 1px solid #A99AF5;
    border-radius: 10px;
    min-height: 48px;
    font-weight: 700;
    font-size: 15px;
    width: 100%;
}

.stButton > button:hover {
    background: #8B73EA;
    border: 1px solid #FFFFFF;
    color: #FFFFFF !important;
}

.stButton > button p {
    color: #FFFFFF !important;
}

[data-testid="stFileUploader"] {
    background: #1E2D43;
    border: 1px solid #526A91;
    border-radius: 14px;
    padding: 15px;
}

[data-testid="stFileUploader"] section {
    background: #25364D !important;
    border: 1px dashed #91A7C7 !important;
    border-radius: 12px !important;
}

[data-testid="stFileUploader"] section * {
    color: #F8FAFC !important;
}

[data-testid="stFileUploader"] button {
    background: #7256D9 !important;
    border: 1px solid #A99AF5 !important;
    border-radius: 9px !important;
}

[data-testid="stFileUploader"] button * {
    color: #FFFFFF !important;
}

[data-testid="stFileUploader"] small {
    color: #E2E8F0 !important;
}

[data-testid="stCameraInput"] {
    background: #1E2D43;
    border-radius: 14px;
    padding: 10px;
}

[data-testid="stCameraInput"] button {
    background: #7256D9 !important;
    color: #FFFFFF !important;
}

[data-testid="stMetric"] {
    background: #1E2D43;
    border: 1px solid #526A91;
    border-radius: 13px;
    padding: 15px;
}

[data-testid="stMetricLabel"] {
    color: #E2E8F0 !important;
}

[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
}

[data-testid="stMetricDelta"] {
    color: #A5F3FC !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    background: #1A293E;
    padding: 8px;
    border-radius: 10px;
}

.stTabs [data-baseweb="tab"] {
    color: #E2E8F0 !important;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background: #7256D9 !important;
    color: #FFFFFF !important;
}

.stProgress > div > div > div > div {
    background-color: #8B73EA;
}

[data-testid="stDataFrame"] {
    border: 1px solid #405572;
    border-radius: 10px;
}

[data-testid="stAlert"] {
    color: #FFFFFF;
}

.stCaption {
    color: #CBD5E1 !important;
}

hr {
    border-color: #40516A;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "models/final_fer_model.keras",
        compile=False
    )


@st.cache_resource
def load_face_detector():
    detector_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )
    return cv2.CascadeClassifier(detector_path)


model = load_model()
face_detector = load_face_detector()


def predict_emotion(image):
    image_array = np.array(image.convert("RGB"))

    gray_image = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray_image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    display_image = image_array.copy()

    if len(faces) > 0:
        x, y, w, h = max(
            faces,
            key=lambda item: item[2] * item[3]
        )

        face = gray_image[y:y + h, x:x + w]

        cv2.rectangle(
            display_image,
            (x, y),
            (x + w, y + h),
            (124, 92, 246),
            3
        )

        face_found = True
    else:
        face = gray_image
        face_found = False

    face = cv2.resize(
        face,
        (48, 48),
        interpolation=cv2.INTER_AREA
    )

    face = face.astype(np.float32) / 255.0
    face = np.expand_dims(face, axis=-1)
    face = np.expand_dims(face, axis=0)

    probabilities = model.predict(
        face,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(probabilities))

    emotion = EMOTIONS[predicted_index]
    confidence = float(probabilities[predicted_index]) * 100

    return (
        emotion,
        confidence,
        probabilities,
        display_image,
        face_found
    )


if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if "image_key" not in st.session_state:
    st.session_state.image_key = None


st.markdown("""
<div class="hero">
    <div class="hero-title">😊 EmotiScan AI</div>
    <div class="hero-description">
        Facial Emotion Recognition System
        <br>
        Upload a facial image or capture a photo to see
        the emotion predicted by our deep learning model.
    </div>
</div>
""", unsafe_allow_html=True)


with st.sidebar:
    st.markdown("## 😊 EmotiScan AI")
    st.markdown("### Navigation")

    st.info("Facial Emotion Recognition")

    st.divider()

    st.markdown("### Supported Emotions")

    for emotion in EMOTIONS:
        st.markdown(
            f"{EMOTION_ICONS[emotion]}  **{emotion}**"
        )

    st.divider()

    st.markdown("### Model Information")
    st.write("**Architecture:** Custom CNN")
    st.write("**Input:** 48 × 48 pixels")
    st.write("**Channels:** Grayscale")
    st.write("**Output:** 7 emotions")

    st.divider()

    st.caption("Powered by TensorFlow and Streamlit")


st.markdown(
    '<div class="section-heading">Model Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <div class="info-number">7</div>
        <div class="info-label">Emotion Categories</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <div class="info-number">48 × 48</div>
        <div class="info-label">Model Input Resolution</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <div class="info-number">CNN</div>
        <div class="info-label">Deep Learning Architecture</div>
    </div>
    """, unsafe_allow_html=True)


st.markdown(
    '<div class="section-heading">Choose Your Image</div>',
    unsafe_allow_html=True
)

tab_upload, tab_camera = st.tabs([
    "📁 Upload Image",
    "📷 Capture Image"
])

selected_image = None

with tab_upload:
    uploaded_file = st.file_uploader(
        "Select a facial image from your device",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG and PNG"
    )

    if uploaded_file is not None:
        selected_image = Image.open(
            uploaded_file
        ).convert("RGB")

with tab_camera:
    camera_file = st.camera_input(
        "Take a picture using your camera"
    )

    if camera_file is not None:
        selected_image = Image.open(
            camera_file
        ).convert("RGB")


if selected_image is not None:

    image_array = np.array(selected_image)

    image_key = hash(image_array.tobytes())

    if st.session_state.image_key != image_key:
        st.session_state.image_key = image_key
        st.session_state.prediction_result = None

    st.divider()

    image_column, result_column = st.columns(
        [1, 1],
        gap="large"
    )

    with image_column:
        st.markdown(
            '<div class="section-heading">Image Preview</div>',
            unsafe_allow_html=True
        )

        st.image(
            selected_image,
            use_container_width=True
        )

        st.caption(
            f"Image size: {selected_image.width} × {selected_image.height} pixels"
        )

        analyze_button = st.button(
            "🔍 Analyze Facial Emotion",
            type="primary",
            use_container_width=True
        )

    if analyze_button:
        with st.spinner("Analyzing facial expression..."):
            st.session_state.prediction_result = predict_emotion(
                selected_image
            )

    with result_column:
        st.markdown(
            '<div class="section-heading">Prediction Result</div>',
            unsafe_allow_html=True
        )

        if st.session_state.prediction_result is None:

            st.markdown("""
            <div class="prediction-card">
                <div class="prediction-emoji">🔎</div>
                <div class="prediction-name">Ready to Analyze</div>
                <div class="prediction-description">
                    Click the Analyze button to see the predicted emotion.
                </div>
            </div>
            """, unsafe_allow_html=True)

        else:
            (
                emotion,
                confidence,
                probabilities,
                display_image,
                face_found
            ) = st.session_state.prediction_result

            st.markdown(
                f"""
                <div class="prediction-card">
                    <div class="prediction-emoji">
                        {EMOTION_ICONS[emotion]}
                    </div>
                    <div class="prediction-name">
                        {emotion}
                    </div>
                    <div class="prediction-description">
                        Predicted facial expression
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.progress(
                min(max(confidence / 100, 0.0), 1.0)
            )

            if face_found:
                st.success("Face detected successfully.")

                st.image(
                    display_image,
                    caption="Detected face location",
                    use_container_width=True
                )
            else:
                st.warning(
                    "No face detected. The complete image was used for prediction."
                )

            st.markdown("### Emotion Probability Distribution")

            chart_data = pd.DataFrame({
                "Emotion": EMOTIONS,
                "Probability (%)": probabilities * 100
            })

            chart_data = chart_data.sort_values(
                "Probability (%)",
                ascending=False
            )

            st.bar_chart(
                chart_data.set_index("Emotion"),
                horizontal=True
            )

            st.markdown("### Detailed Results")

            st.dataframe(
                chart_data.style.format({
                    "Probability (%)": "{:.2f}%"
                }),
                use_container_width=True,
                hide_index=True
            )

else:
    st.markdown("""
    <div class="content-card" style="text-align:center; padding:35px;">
        <div style="font-size:55px;">📸</div>
        <h3 style="color:#FFFFFF;">No Image Selected</h3>
        <p style="color:#E2E8F0;">
            Upload an image or capture a photo to begin emotion recognition.
        </p>
    </div>
    """, unsafe_allow_html=True)


st.divider()

st.markdown("""
<div style="
    text-align:center;
    padding:20px;
    color:#D1D5DB;
    line-height:1.8;
">
    <strong style="color:#FFFFFF;">EmotiScan AI</strong>
    <br>
    Facial Emotion Recognition using Custom CNN
    <br>
    <span style="font-size:12px;">
        Built with Python, TensorFlow, OpenCV and Streamlit
    </span>
</div>
""", unsafe_allow_html=True)
