# import streamlit as st
# import cv2
# import numpy as np
# from PIL import Image
# from tensorflow.keras.models import load_model
# from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# # ---------------- PAGE CONFIG ----------------
# st.set_page_config(
#     page_title="Face Mask Detection",
#     page_icon="😷",
#     layout="wide"
# )

# # ---------------- LOAD MODEL ----------------
# model = load_model('mask_recog.h5')
# face_cas = cv2.CascadeClassifier('haarcascade_frontalface_alt2.xml')

# # ---------------- TITLE ----------------
# st.markdown(
#     """
#     <h1 style='text-align: center; color: #4CAF50;'>
#         😷 Face Mask Detection System
#     </h1>
#     <h4 style='text-align: center;'>
#         Deep Learning Based Real-Time Mask Detection
#     </h4>
#     <hr>
#     """,
#     unsafe_allow_html=True
# )

# # ---------------- SIDEBAR ----------------
# st.sidebar.title("Options")
# app_mode = st.sidebar.selectbox(
#     "Choose Mode",
#     ["Image Detection", "Webcam Detection"]
# )

# # ---------------- DETECTION FUNCTION ----------------
# def detect_mask(frame):

#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

#     faces = face_cas.detectMultiScale(
#         gray,
#         scaleFactor=1.1,
#         minNeighbors=4
#     )

#     for (x, y, w, h) in faces:

#         face_frame = frame[y:y+h, x:x+w]

#         face_frame = cv2.cvtColor(face_frame, cv2.COLOR_BGR2RGB)
#         face_frame = cv2.resize(face_frame, (224, 224))
#         face_frame = np.array(face_frame)
#         face_frame = face_frame.reshape(1, 224, 224, 3)

#         face_frame = preprocess_input(face_frame)

#         pred = model.predict(face_frame, verbose=0)[0]

#         with_mask, without_mask = pred

#         if with_mask > without_mask:
#             label = "Mask"
#             color = (0, 255, 0)
#         else:
#             label = "No Mask"
#             color = (0, 0, 255)

#         confidence = max(with_mask, without_mask) * 100

#         cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)

#         cv2.putText(
#             frame,
#             f"{label} {confidence:.2f}%",
#             (x, y-10),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.8,
#             color,
#             2
#         )

#     return frame

# # ---------------- IMAGE MODE ----------------
# if app_mode == "Image Detection":

#     st.subheader("📷 Upload an Image")

#     uploaded_file = st.file_uploader(
#         "Choose an image",
#         type=['jpg', 'jpeg', 'png']
#     )

#     if uploaded_file is not None:

#         image = Image.open(uploaded_file)

#         image_np = np.array(image)

#         result = detect_mask(image_np)

#         st.image(
#             result,
#             caption="Detection Result",
#             use_container_width=True
#         )

# # ---------------- WEBCAM MODE ----------------
# elif app_mode == "Webcam Detection":

#     st.subheader("🎥 Real-Time Webcam Detection")

#     run = st.checkbox("Start Webcam")

#     FRAME_WINDOW = st.image([])

#     camera = cv2.VideoCapture(0)

#     while run:

#         success, frame = camera.read()

#         if not success:
#             st.error("Camera not found")
#             break

#         result = detect_mask(frame)

#         FRAME_WINDOW.image(
#             cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
#         )

#     camera.release()



import streamlit as st
import cv2
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Face Mask Detection",
    page_icon="😷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

.stApp {
    background: linear-gradient(to right, #141E30, #243B55);
    color: white;
}

h1, h2, h3, h4 {
    color: white;
}

.css-1d391kg {
    background-color: #111827;
}

.detect-box {
    padding: 20px;
    border-radius: 15px;
    background-color: rgba(255,255,255,0.08);
    box-shadow: 0px 0px 15px rgba(0,0,0,0.3);
}

.metric-card {
    background-color: rgba(255,255,255,0.08);
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    box-shadow: 0px 0px 10px rgba(0,0,0,0.3);
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
model = load_model('mask_recog.h5')
face_cas = cv2.CascadeClassifier('haarcascade_frontalface_alt2.xml')

# ---------------- HEADER ----------------
st.markdown("""
<div style='text-align:center;'>

<h1 style='font-size:55px;'>
😷 Smart Health Safety Detection System
</h1>

<h4 style='color:#D1D5DB;'>
AI Powered Real-Time Face Mask Detection
</h4>

</div>
""", unsafe_allow_html=True)

st.write("")

# ---------------- TOP METRICS ----------------
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class='metric-card'>
        <h2>🤖</h2>
        <h3>Deep Learning</h3>
        <p>MobileNetV2 Model</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class='metric-card'>
        <h2>🎥</h2>
        <h3>Real-Time</h3>
        <p>Live Webcam Detection</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class='metric-card'>
        <h2>⚡</h2>
        <h3>Fast Prediction</h3>
        <p>Instant AI Results</p>
    </div>
    """, unsafe_allow_html=True)

st.write("")
st.write("")

# ---------------- SIDEBAR ----------------
st.sidebar.image(
    "https://cdn-icons-png.flaticon.com/512/3004/3004458.png",
    width=120
)

st.sidebar.title("Navigation")

app_mode = st.sidebar.radio(
    "Select Detection Mode",
    ["📷 Image Detection", "🎥 Webcam Detection"]
)

st.sidebar.markdown("---")

# st.sidebar.info(
#     """
#     This application uses:
    
#     ✅ TensorFlow  
#     ✅ OpenCV  
#     ✅ Streamlit  
#     ✅ MobileNetV2
#     """
# )

# ---------------- DETECTION FUNCTION ----------------
def detect_mask(frame):

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cas.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4
    )

    for (x, y, w, h) in faces:

        face_frame = frame[y:y+h, x:x+w]

        face_frame = cv2.cvtColor(face_frame, cv2.COLOR_BGR2RGB)
        face_frame = cv2.resize(face_frame, (224, 224))
        face_frame = np.array(face_frame)
        face_frame = face_frame.reshape(1, 224, 224, 3)

        face_frame = preprocess_input(face_frame)

        pred = model.predict(face_frame, verbose=0)[0]

        with_mask, without_mask = pred

        if with_mask > without_mask:
            label = "MASK"
            color = (0, 255, 0)
            status = "✅ Safe"
        else:
            label = "NO MASK"
            color = (0, 0, 255)
            status = "❌ Warning"

        confidence = max(with_mask, without_mask) * 100

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)

        cv2.putText(
            frame,
            f"{label} {confidence:.2f}%",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    return frame

# ---------------- IMAGE DETECTION ----------------
if app_mode == "📷 Image Detection":

    st.markdown("""
    <div class='detect-box'>
    <h2>📤 Upload Image</h2>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose an Image",
        type=['jpg', 'jpeg', 'png']
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file)

        image_np = np.array(image)

        with st.spinner("Detecting Face Mask..."):

            result = detect_mask(image_np)

        st.success("Detection Completed Successfully!")

        st.image(
            result,
            caption="Detection Result",
            use_container_width=True
        )

# ---------------- WEBCAM DETECTION ----------------
elif app_mode == "🎥 Webcam Detection":

    st.markdown("""
    <div class='detect-box'>
    <h2>🎥 Real-Time Webcam Detection</h2>
    </div>
    """, unsafe_allow_html=True)

    run = st.checkbox("Start Camera")

    FRAME_WINDOW = st.image([])

    camera = cv2.VideoCapture(0)

    while run:

        success, frame = camera.read()

        if not success:
            st.error("Camera Not Found")
            break

        result = detect_mask(frame)

        FRAME_WINDOW.image(
            cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        )

    camera.release()

# ---------------- FOOTER ----------------
st.markdown("""
<hr>

<div style='text-align:center;'>

<h4>Developed using Streamlit + TensorFlow + OpenCV</h4>

<p style='color:lightgray;'>
Real-Time AI Face Mask Detection System
</p>

</div>
""", unsafe_allow_html=True)