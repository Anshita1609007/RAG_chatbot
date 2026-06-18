from dotenv import load_dotenv
import streamlit as st
import os 
from PIL import Image
import google.generativeai as genai

# Load environment variables
load_dotenv()

# Configure Google Generative AI
genai.configure(api_key="AIzaSyAbal3mpukP64Oz-W0L7Fi4Xc09J5nHQZ4")

# Load Gemini Pro Vision model
model = genai.GenerativeModel("gemini-2.5-flash")

# Function to get response from Gemini
def get_gemini_response(prompt, image, user_input):
    response = model.generate_content([prompt, image, user_input])
    return response.text

# Function to set up image input
def input_image_setup(upload_file):
    if upload_file is not None:
        image = Image.open(upload_file)
        return image
    return None

# Streamlit App
st.set_page_config(page_title="Multilanguage Invoice Extractor")

user_input = st.text_input("Input Prompt:", key="input")
uploaded_file = st.file_uploader("Choose an image of the invoice...", type=["jpg", "jpeg", "png"])

image = None
if uploaded_file is not None:
    image = input_image_setup(uploaded_file)
    st.image(image, caption="Uploaded Invoice", use_column_width=True)

submit = st.button("Tell me about the Invoice")

# Default system prompt
input_prompt = """
You are an expert in understanding invoices. 
We will upload an invoice image and you will have to answer any questions 
based on the uploaded invoice image.
"""

# If submit button is clicked
if submit:
    if image is not None:
        response = get_gemini_response(input_prompt, image, user_input)
        st.subheader("The Response is:")
        st.write(response)
    else:
        st.warning("Please upload an invoice image first.")