import os
import base64
from datetime import date
from fastapi import FastAPI, HTTPException, Query, UploadFile, File, Form
from pydantic import BaseModel, Field
import httpx
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

app = FastAPI(
    title="Predict Eco Insights",
    description="A smart API that combines NASA POWER climate data with Eco City Prediction to predict trends, answer common environmental questions, and suggest actionable steps.",
)



app.add_middleware(
    CORSMiddleware,
    allow_origins=["*",],
    allow_credentials=True,
    allow_methods=["*"],  
    allow_headers=["*"], 
)



# Models..


class NASAData(BaseModel):
    T2M: dict = Field(..., description="Daily average temperature at 2 meters (°C).")
    PRECTOT: dict = Field(..., description="Daily precipitation (mm/day).")
    WS2M: dict = Field(..., description="Wind speed at 2 meters (m/s).")
    RH2M: dict = Field(..., description="Relative humidity at 2 meters (%).")

class PredictResponse(BaseModel):
    request_latitude: float
    request_longitude: float
    nasa_data_used: dict
    query_mode: str
    user_query: str
    predict_environmental_analysis: str
    suggested_interventions: str


# Prompts..

QUICK_PROMPTS = {
    "current_air_quality": "Predict the current air quality using NASA POWER and nearby pollution data.",
    "heavy_rain_48h": "Predict the chance of heavy rain in the next 48 hours based on precipitation data.",
    "good_jogging_day": "Predict whether today is suitable for jogging outdoors considering temperature, humidity, wind, and rain.",
    "watering_plants": "Predict optimal times to water plants this week based on weather conditions.",
    "temperature_tomorrow": "Predict the temperature trend for tomorrow using NASA POWER temperature data.",
    "flood_warnings": "Predict potential flood warnings near this location based on precipitation and terrain.",
    "solar_energy_rooftop": "Predict potential solar energy generation for a rooftop today.",
    "umbrella_advice": "Predict if the user should carry an umbrella this evening based on expected rainfall.",
    "weekend_picnic": "Predict which day this weekend is best for a picnic considering weather forecasts.",
    "kite_flying": "Predict wind speeds suitable for kite flying in the next 24 hours.",
}


# Functions..

async def fetch_nasa_power_data(lat: float, lon: float, start: date, end: date) -> dict:
    """Fetches NASA POWER daily data for temperature, precipitation, wind speed, and humidity."""
    power_api_url = (
        "https://power.larc.nasa.gov/api/temporal/daily/point"
        f"?parameters=T2M,PRECTOT,WS2M,RH2M"
        f"&community=RE"
        f"&longitude={lon}&latitude={lat}"
        f"&start={start.strftime('%Y%m%d')}&end={end.strftime('%Y%m%d')}"
        "&format=JSON"
    )
    async with httpx.AsyncClient() as client:
        response = await client.get(power_api_url, timeout=15.0)
        response.raise_for_status()
        data = response.json()
    
    parameters = data.get("properties", {}).get("parameter", {})
    if not parameters:
        raise HTTPException(status_code=404, detail="NASA POWER data not found for this location/date range.")
    
    return {
        "T2M": parameters.get("T2M", {}),
        "PRECTOT": parameters.get("PRECTOT", {}),
        "WS2M": parameters.get("WS2M", {}),
        "RH2M": parameters.get("RH2M", {}),
    }

async def call_predict_api(prompt_text: str, image_base64: str = None) -> str:
    """Calls Gemini API to generate prediction-based environmental analysis."""
    gemini_api_key = os.environ.get("GEMINI_API_KEY")
    if not gemini_api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY not found in environment variables.")
    
    gemini_url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    headers = {"Content-Type": "application/json"}

    if image_base64:
        payload = {
            "contents": [
                {"parts": [{"text": prompt_text}, {"inline_data": {"mime_type": "image/jpeg", "data": image_base64}}]}
            ]
        }
    else:
        payload = {"contents": [{"parts": [{"text": prompt_text}]}]}
    
    async with httpx.AsyncClient() as client:
        response = await client.post(f"{gemini_url}?key={gemini_api_key}", headers=headers, json=payload, timeout=30.0)
        response.raise_for_status()
        gemini_data = response.json()

    return gemini_data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "No prediction generated.")

def build_prompt(lat: float, lon: float, start: date, end: date, nasa_summary: dict, user_query: str, mode: str) -> str:
    """Constructs a prediction prompt based on NASA data and user query."""
    base_context = (
        f"Location: lat={lat}, lon={lon}\n"
        f"Date range: {start} to {end}\n"
        f"Temperature (°C): {list(nasa_summary['T2M'].values())}\n"
        f"Precipitation (mm/day): {list(nasa_summary['PRECTOT'].values())}\n"
        f"Wind Speed (m/s): {list(nasa_summary['WS2M'].values())}\n"
        f"Relative Humidity (%): {list(nasa_summary['RH2M'].values())}\n"
    )
    return f"{base_context}\nMode: {mode}\nUser Query: {user_query}\nPlease provide prediction and actionable recommendations."


# GET for text to text based predictions..

@app.get("/environmental_intelligence", response_model=PredictResponse)
async def get_environmental_intelligence(
    lat: float = Query(..., ge=-90, le=90, example=23.7),
    lon: float = Query(..., ge=-180, le=180, example=90.4),
    start: date = Query(date.today(), description="Start date for prediction"),
    end: date = Query(date.today(), description="End date for prediction"),
    query_key: str = Query("summary", description="Select a quick prompt key from predefined options"),
    mode: str = Query("summary", description="Prediction mode"),
):
    nasa_summary = await fetch_nasa_power_data(lat, lon, start, end)
    user_query = QUICK_PROMPTS.get(query_key, "Summarize environmental conditions and provide predictions.")
    prompt_text = build_prompt(lat, lon, start, end, nasa_summary, user_query, mode)
    predict_text = await call_predict_api(prompt_text)

    return {
        "request_latitude": lat,
        "request_longitude": lon,
        "nasa_data_used": nasa_summary,
        "query_mode": mode,
        "user_query": user_query,
        "predict_environmental_analysis": predict_text,
        "suggested_interventions": "Follow recommendations in the prediction analysis for actionable steps.",
    }


# POST for image to text predictions..


@app.post("/environmental_intelligence", response_model=PredictResponse)
async def post_environmental_intelligence(
    lat: float = Form(...),
    lon: float = Form(...),
    start: date = Form(date.today()),
    end: date = Form(date.today()),
    query_key: str = Form("summary"),
    mode: str = Form("summary"),
    file: UploadFile = File(None),
):
    nasa_summary = await fetch_nasa_power_data(lat, lon, start, end)
    user_query = QUICK_PROMPTS.get(query_key, "Summarize environmental conditions and provide predictions.")

    image_base64 = None
    if file:
        image_bytes = await file.read()
        image_base64 = base64.b64encode(image_bytes).decode("utf-8")

    prompt_text = build_prompt(lat, lon, start, end, nasa_summary, user_query, mode)
    if image_base64:
        prompt_text += "\nAnalyze this image together with the NASA data and provide predictions."

    predict_text = await call_predict_api(prompt_text, image_base64=image_base64)

    return {
        "request_latitude": lat,
        "request_longitude": lon,
        "nasa_data_used": nasa_summary,
        "query_mode": mode,
        "user_query": user_query,
        "predict_environmental_analysis": predict_text,
        "suggested_interventions": "Follow recommendations in the prediction analysis for actionable steps.",
    }

