from fastapi import FastAPI
from pydantic import BaseModel
from groq import Groq
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import os
import base64
import requests

# =========================
# Load ENV
# =========================
load_dotenv()

# =========================
# Create App
# =========================
app = FastAPI()

# =========================
# CORS
# =========================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # allow all for now
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# API Client
# =========================
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# =========================
# Models
# =========================
class BrandRequest(BaseModel):
    keywords: str
    tone: str

class LogoRequest(BaseModel):
    brand_name: str

class SuggestionRequest(BaseModel):
    brand_name: str
    intention: str

class BlogRequest(BaseModel):
    brand_name: str
    intention: str
    selected_points: list[str]

# =========================
# Home
# =========================
@app.get("/")
def home():
    return {"message": "BrandCraft API Running 🚀"}

# =========================
# Generate Brand Names
# =========================
@app.post("/generate-brand")
def generate_brand(data: BrandRequest):

    prompt = f"""
    Generate 10 creative brand names.
    Keywords: {data.keywords}
    Tone: {data.tone}
    Return only names separated by newline.
    """

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )

    content = response.choices[0].message.content

    brands = [line.strip() for line in content.split("\n") if line.strip()]

    return {"brands": brands}

# =========================
# Generate Logo
# =========================
@app.post("/generate-logo")
def generate_logo(data: LogoRequest):

    prompt = f"""
    Minimal flat vector logo for brand {data.brand_name},
    white background,
    modern startup style
    """

    try:
        API_URL = "https://api-inference.huggingface.co/models/runwayml/stable-diffusion-v1-5"

        headers = {
            "Authorization": f"Bearer {os.getenv('HF_TOKEN')}"
        }

        response = requests.post(
            API_URL,
            headers=headers,
            json={"inputs": prompt},
        )

        if response.status_code != 200:
            return {"error": response.text}

        image_base64 = base64.b64encode(response.content).decode("utf-8")

        return {
            "image": image_base64,
            "type": "image/png"
        }

    except Exception as e:
        return {"error": str(e)}

# =========================
# Generate Suggestions
# =========================
@app.post("/generate-suggestions")
def generate_suggestions(data: SuggestionRequest):

    prompt = f"""
    Brand: {data.brand_name}
    Intention: {data.intention}

    Generate 6 short strategic website ideas.
    """

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )

    content = response.choices[0].message.content

    suggestions = [
        line.strip("-• ").strip()
        for line in content.split("\n")
        if line.strip()
    ]

    return {"suggestions": suggestions}

# =========================
# Generate Blog
# =========================
@app.post("/generate-blog")
def generate_blog(data: BlogRequest):

    included_points = "\n".join(data.selected_points)

    prompt = f"""
    Brand: {data.brand_name}
    Intention: {data.intention}

    Only include these selected points:
    {included_points}

    Generate:
    - Title
    - Introduction
    - Sections based on selected points
    - Strong CTA
    """

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )

    return {"blog_content": response.choices[0].message.content}