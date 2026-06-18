from dotenv import load_dotenv
import streamlit as st
import os
from PIL import Image
import google.generativeai as genai
import cv2
import tempfile

# -------------------------
# Configure Google Generative AI
# -------------------------
genai.configure(api_key="AIzaSyAdKzS0v7m0aLwL09w2WfEjogCC0ETPnRE")

# Load Gemini Vision model
model = genai.GenerativeModel("gemini-2.5-flash")

# -------------------------
# Helper Functions
# -------------------------
def get_gemini_response(prompt, image_list, user_input, language):
    final_prompt = f"""{prompt}

    Answer in {language}.
    """
    inputs = [final_prompt] + image_list + [user_input]
    response = model.generate_content(inputs)
    return response.text

def input_image_setup(upload_file):
    if upload_file is not None:
        image = Image.open(upload_file)
        return image
    return None

def extract_frames_from_video(video_file, max_frames=3, frame_skip=30):
    temp_file = tempfile.NamedTemporaryFile(delete=False)
    temp_file.write(video_file.read())
    temp_file.close()

    cap = cv2.VideoCapture(temp_file.name)
    frames = []
    count = 0
    extracted = 0

    while cap.isOpened() and extracted < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if count % frame_skip == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            frames.append(pil_img)
            extracted += 1
        count += 1

    cap.release()
    return frames


# -------------------------
# Streamlit UI Config
# -------------------------
st.set_page_config(page_title="📑 Multimodal Analyzer", layout="wide")

# Custom CSS for white modern UI
st.markdown("""
    <style>
        body {
            background-color: #f9f9f9;
        }
        .main {
            background-color: white;
            padding: 20px;
            border-radius: 12px;
            box-shadow: 0px 4px 20px rgba(0,0,0,0.1);
        }
        h1 {
            text-align: center;
            font-size: 36px;
            color: #222;
        }
        .stButton button {
            background-color: #4CAF50;
            color: white;
            font-size: 18px;
            padding: 10px 24px;
            border-radius: 8px;
            border: none;
        }
        .stButton button:hover {
            background-color: #45a049;
            color: white;
        }
        .stSelectbox, .stTextInput, .stFileUploader {
            border-radius: 8px;
            background-color: #ffffff;
            padding: 8px;
        }
    </style>
""", unsafe_allow_html=True)

# -------------------------
# Title
# -------------------------
st.title("📑 InfoVision AI")

st.markdown("### 🔍 Upload your **Image** or **Video**, ask a question, and get AI-powered insights in your preferred language.")

# Layout in 2 columns
col1, col2 = st.columns([1,2])

with col1:
    language = st.selectbox(
        "🌐 Select Output Language:",
        ["English", "Spanish", "French", "German", "Hindi", "Marathi", "Chinese", "Arabic"]
    )

    user_input = st.text_input("💬 Ask about the document or video:")

    uploaded_file = st.file_uploader(
        "📂 Upload an Invoice Image or a Video",
        type=["jpg", "jpeg", "png", "mp4", "mov", "avi"]
    )

    submit = st.button("🚀 Analyze")

with col2:
    st.markdown("### 📜 Response")

    if submit:
        if uploaded_file is not None:
            file_type = uploaded_file.type
            input_prompt = """
            You are an expert in understanding invoices and analyzing video content. 
            If an invoice is uploaded, extract details like invoice number, date, vendor, and total. 
            If a video is uploaded, describe what you see in detail.
            """

            if "image" in file_type:
                image = input_image_setup(uploaded_file)
                st.image(image, caption="Uploaded Image", use_container_width=True)

                response = get_gemini_response(input_prompt, [image], user_input, language)

            elif "video" in file_type:
                st.video(uploaded_file)
                frames = extract_frames_from_video(uploaded_file, max_frames=3, frame_skip=40)
                st.write(f"🖼 Extracted {len(frames)} key frames from the video.")
                for i, frame in enumerate(frames):
                    st.image(frame, caption=f"Frame {i+1}", use_column_width=True)
                response = get_gemini_response(input_prompt, frames, user_input, language)

            else:
                response = "⚠️ Unsupported file type."

            st.success("✅ Analysis Complete")
            st.write(response)

        else:
            st.warning("⚠️ Please upload an image or video first.")
