import asyncio
import random
import edge_tts
import streamlit as st
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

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
st.caption("No API key needed! Tap the shutter to look around.")

@st.cache_resource
def load_vision_model():
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return processor, model

with st.spinner("Waking up cart eyes (first load takes ~30s)..."):
    processor, model = load_vision_model()

async def generate_ana_voice(text: str) -> bytes:
    communicate = edge_tts.Communicate(text, "en-US-AnaNeural", rate="+5%")
    audio_bytes = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_bytes += chunk["data"]
    return audio_bytes

def make_cart_commentary(caption: str) -> str:
    obstacles = ["chair", "table", "wall", "door", "box", "bag", "shoe", "person", "cat", "dog", "stairs", "desk"]
    found_obstacle = next((word for word in obstacles if word in caption.lower()), None)

    if found_obstacle:
        warning = f"Heads up, watch out for the {found_obstacle} ahead!"
    else:
        warning = random.choice([
            "Path looks clear to roll!",
            "All clear ahead, full speed!",
            "Looking good in front of me!"
        ])

    quirks = [
        f"I see {caption}. Looks super interesting!",
        f"Ooh, {caption}! Let's keep exploring!",
        f"My paper eyes spot {caption}!"
    ]
    return f"{warning} {random.choice(quirks)}"

img_file = st.camera_input("Cart Camera View")

if img_file is not None:
    with st.spinner("👀 Looking around..."):
        image = Image.open(img_file).convert("RGB")
        inputs = processor(image, return_tensors="pt")
        out = model.generate(**inputs, max_new_tokens=30)
        raw_caption = processor.decode(out[0], skip_special_tokens=True)

        text = make_cart_commentary(raw_caption)
        audio_data = asyncio.run(generate_ana_voice(text))

    st.markdown(f'<div class="speech-bubble">🗣️ "{text}"</div>', unsafe_allow_html=True)
    st.audio(audio_data, format="audio/mp3", autoplay=True)
