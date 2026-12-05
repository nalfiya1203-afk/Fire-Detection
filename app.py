import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import streamlit as st
import numpy as np

import winsound

# ---------- Page look (appearance only) ----------------------------------------------
st.set_page_config(page_title="Fire Detection", page_icon="🔥", layout="centered")

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(160deg, #1a1a1a 0%, #2b1200 100%);
        color: #f5f5f5;
    }
    .title {
        text-align: center;
        font-size: 2.8rem;
        font-weight: 800;
        color: #ff6a00;
        margin-bottom: 0;
    }
    .subtitle {
        text-align: center;
        color: #cfcfcf;
        margin-bottom: 1.5rem;
    }
    .stButton > button {
        background: #ff6a00;
        color: black;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        width: 100%;
    }
    .stButton > button:hover {
        background: #000000;
        color: white;
    }
    img { border-radius: 12px; }
    /* Make radio options white */
    .stRadio p,
    div[role="radiogroup"] label p {
        color: #ffffff !important;
    }

    /* Other labels white (file uploader, camera) */
    .stFileUploader label p,
    .stCameraInput label p {
        color: #ffffff !important;
    }
        /* Upload (Browse files) button - black */
    [data-testid="stFileUploader"] button {
        background: #000000 !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
    }
    [data-testid="stFileUploader"] button:hover {
        background: #222222 !important;
        color: #ffffff !important;
    }
    </style>
    </style>
    """,
    unsafe_allow_html=True,
)
#------------------------------------------------------------------------------------------

model = load_model("transfer_learning_fire.keras")
class_names = ['Fire', 'Neutral']


def fire_detection(img):
    img1 = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img1 = cv2.resize(img1, (224, 224))
    img1 = img1.reshape(1, 224, 224, 3)
    img1 = preprocess_input(img1)

    pred = model.predict(img1)
    p = np.argmax(pred)
    result = class_names[p]
    return result


# ---------- Header -------------------------------------------------------------
st.markdown("<div class='title'>🔥 Fire Detection</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtitle'>Upload or capture an image to detect fire.</div>",
    unsafe_allow_html=True,
)
#---------------------------------------------------------------------------------

col1, col2, col3 = st.columns([1, 4, 1])
with col2:
    st.image('fire image.jpg', use_container_width=True)

st.divider()

# Choose Input Method
option = st.radio(
    "Choose an option:",
    ["Upload Image", "Open Camera"],
    horizontal=True
)

# Image Upload
image = None

if option == "Upload Image":

    uploaded_file = st.file_uploader(
        "📁 Upload image",
        type=['jpg', 'jpeg', 'png']
    )

    if uploaded_file is not None:
        image = cv2.imdecode(
            np.frombuffer(uploaded_file.getvalue(), np.uint8),
            cv2.IMREAD_COLOR
        )


# Webcam Capture
elif option == "Open Camera":

    camera_image = st.camera_input("📷 Capture Image")

    if camera_image is not None:
        image = cv2.imdecode(
            np.frombuffer(camera_image.getvalue(), np.uint8),
            cv2.IMREAD_COLOR
        )

elif option == "Live Camera":
    st.info("Live camera window opened. Press 'q' in the window to stop.")
    video = cv2.VideoCapture(0)
    fire_alert = False
    while True:
        suc, img = video.read()

        if not suc:
            break

        img1 = cv2.resize(img, (224, 224))
        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
        img1 = img1.reshape(1, 224, 224, 3)
        img1 = preprocess_input(img1)

        pred = model.predict(img1)
        p = np.argmax(pred)
        result = class_names[p]

        if result == "Fire" and not fire_alert:
            cv2.putText(img, "FIRE DETECTED", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            winsound.Beep(1000, 500)
            fire_alert = True

        elif result != "Fire":
            fire_alert = False

        cv2.imshow("WEBCAM", img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video.release()
    cv2.destroyWindow("WEBCAM")


# Display Image and Predict
if image is not None:

    left, mid, right = st.columns([1, 3, 1])
    with mid:
        st.image(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
            caption="Your Image",
            use_container_width=True
        )

    if st.button("🔍 Detect"):
        res = fire_detection(image)
        st.subheader("Result")
        if res == "Fire":
            winsound.Beep(1000, 500)
            st.error("🔥 Fire Detected")
        else:
            st.success("✅ Neutral – No fire detected")





