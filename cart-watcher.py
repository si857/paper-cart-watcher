import asyncio
import os
import edge_tts
import streamlit as st
from google import genai
from PIL import Image

st.set_page_config(page_title="Paper Cart Buddy", page_icon="🛒", layout="centered")

st.markdown("""
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .speech-bubble {
        background-color: #1e293b;
        color: #f8fafc;
        padding: 18px;
        border-radius: 16px;
        font-size: 1.2rem;
        border: 2px solid #3b82f6;
        margin-top: 10px;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🛒 Paper Cart Buddy")
st.caption("Point the camera ahead and tap the shutter to look around!")

api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY"))
if not api_key:
    api_key = st.text_input("Enter your Gemini API Key:", type="password")
    if not api_key:
        st.stop()

client = genai.Client(api_key=api_key)

async def generate_ana_voice(text: str) -> bytes:
    communicate = edge_tts.Communicate(text, "en-US-AnaNeural", rate="+5%")
    audio_bytes = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_bytes += chunk["data"]
    return audio_bytes

img_file = st.camera_input("Cart Camera View")

if img_file is not None:
    with st.spinner("👀 Looking around..."):
        image = Image.open(img_file)
        prompt = (
            "You are a cute, cheerful little paper cart rolling around on wheels! "
            "Look at what is in front of you and respond in 2 short sentences max: "
            "1) First, give a quick path status or obstacle warning (e.g., 'Watch out for that chair leg!' or 'Path is wide open!'). "
            "2) Second, add a playful, curious comment about what you see around you. "
            "Keep it super conversational and avoid emojis or special symbols so text-to-speech reads it smoothly."
        )
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[image, prompt]
        )
        text = response.text.strip().replace("*", "").replace("#", "")
        audio_data = asyncio.run(generate_ana_voice(text))

    st.markdown(f'<div class="speech-bubble">🗣️ "{text}"</div>', unsafe_allow_html=True)
    st.audio(audio_data, format="audio/mp3", autoplay=True)
