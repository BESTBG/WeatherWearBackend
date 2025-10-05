import os
import asyncio
from datetime import datetime, timezone
from typing import List, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Query

from fastapi.security import HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi_clerk_auth import ClerkConfig, ClerkHTTPBearer
from pydantic import BaseModel, Field, ConfigDict, field_validator

from google import genai
from google.genai import types
from dotenv import load_dotenv
import os
import httpx
import json

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
WEATHER_API_KEY = os.getenv("WEATHERAPI_KEY")
MODEL_NAME = os.environ.get("GENAI_MODEL_NAME")

BASE_WEATHER_URL = "http://api.weatherapi.com/v1"

app = FastAPI(title="WeatherWear")

CLERK_FRONTEND_API = os.getenv("CLERK_FRONTEND_API", "")
JWKS_URL = f"https://{CLERK_FRONTEND_API}/.well-known/jwks.json"

# JWT azp allowlist (must match what your frontend actually uses)
AUTHORIZED_PARTIES = {
    p.strip() for p in os.getenv("CLERK_AUTHORIZED_PARTIES", "").split(",") if p.strip()
}

# CORS allowlist (exact origins). Provide safe dev defaults if env is empty.
env_allowed = {o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()}
ALLOWED_ORIGINS = env_allowed or {
    "http://localhost:5173",  # Vite dev
    # add this too if the SPA is served via 127.0.0.1
    # "http://127.0.0.1:5173",
}

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(ALLOWED_ORIGINS),
    allow_methods=["POST", "OPTIONS", "GET"],  # OPTIONS is required for preflight
    # In dev you can use ["*"], or include lowercase + proper case for Authorization
    allow_headers=["authorization", "Authorization", "content-type", "Content-Type"],
    allow_credentials=False,
    max_age=600,
)

# Guard: validates Bearer token using Clerk JWKS and returns decoded claims
clerk_auth_guard = ClerkHTTPBearer(config=ClerkConfig(jwks_url=JWKS_URL, auto_error=True))

def enforce_azp(claims: dict):
    azp = claims.get("azp")
    # Dev relax: skip if azp missing; restore strictness when template/session is finalized
    if not azp:
        return
    if AUTHORIZED_PARTIES and azp not in AUTHORIZED_PARTIES:
        raise HTTPException(status_code=403, detail="unauthorized_party")


MAX_LIST = 64

class Meta(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    version: str
    category: Literal["casual", "business", "evening"]
    city: str
    localtime_epoch: int
    temperature_c: float
    gender: Literal["male", "female", "transgender", "unspecified"]
    grounded: bool
    generated_at: str
    model: str

    # New preference fields as requested (JSON keys preserved via alias)
    like_clothes: List[str] = Field(default_factory=list, alias="likeClothes")
    dislike_clothes: List[str] = Field(default_factory=list, alias="dislikeClothes")
    like_colors: List[str] = Field(default_factory=list, alias="likeColors")
    dislike_colours: List[str] = Field(default_factory=list, alias="dislikeColours")

    @field_validator("like_clothes", "dislike_clothes", "like_colors", "dislike_colours", mode="before")
    @classmethod
    def _normalize_list(cls, v):
        if not v:
            return []
        if isinstance(v, (set, tuple)):
            v = list(v)
        if not isinstance(v, list):
            return []
        out, seen = [], set()
        for raw in v:
            s = str(raw).strip()
            if not s:
                continue
            key = s.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(s)
            if len(out) >= MAX_LIST:
                break
        return out


class Outfit(BaseModel):
    title: str
    rationale: str
    items: List[str]
    footwear: List[str]
    accessories: List[str] = Field(default_factory=list)
    colors: List[str] = Field(default_factory=list)
    materials: List[str] = Field(default_factory=list)
    tips: List[str] = Field(default_factory=list)


class OutfitRecommendationsResponse(BaseModel):
    meta: Meta
    outfits: List[Outfit]


class CasualRequest(BaseModel):
    # Unified request for all categories (kept name for compatibility)
    model_config = ConfigDict(populate_by_name=True)

    city: str
    localtime_epoch: int
    temperature_c: float
    gender: Literal["male", "female", "transgender", "unspecified"]

    # Preferences (all optional and default to [])
    like_clothes: List[str] = Field(default_factory=list, alias="likeClothes")
    dislike_clothes: List[str] = Field(default_factory=list, alias="dislikeClothes")
    like_colors: List[str] = Field(default_factory=list, alias="likeColors")
    dislike_colours: List[str] = Field(default_factory=list, alias="dislikeColours")

    # Extra weather context (optional)
    humidity: Optional[float] = None            # percent
    precipitation: Optional[float] = None       # mm
    wind: Optional[float] = None                # kph

    @field_validator("like_clothes", "dislike_clothes", "like_colors", "dislike_colours", mode="before")
    @classmethod
    def _normalize_list(cls, v):
        if not v:
            return []
        if isinstance(v, (set, tuple)):
            v = list(v)
        if not isinstance(v, list):
            return []
        out, seen = [], set()
        for raw in v:
            s = str(raw).strip() if hasattr(str, "trim") else str(raw).strip()
            if not s:
                continue
            key = s.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(s)
            if len(out) >= MAX_LIST:
                break
        return out


# ----- Google GenAI client and configs -----
client = genai.Client()

# Tool for Google Search grounding (call 1 only)
grounding_tool = types.Tool(google_search=types.GoogleSearch())

SYSTEM_FOR_GROUNDED = (
    "Role: Expert fashion and comfort advisor crafting weather-aware, preference-aware outfits.\n"
    "Use Google Search grounding when helpful for local norms, seasonal fabrics, and climate specifics.\n"
    "Constraints:\n"
    "- Never include any garment listed in dislikeClothes.\n"
    "- Prefer items from likeClothes when they fit the conditions.\n"
    "- Avoid color palettes in dislikeColours; lean into likeColors if they suit the look.\n"
    "- Treat empty lists neutrally (no bias or penalty).\n"
    "- Balance aesthetics with comfort based on temperature, humidity, wind, and precipitation.\n"
    "Output: Concise, structured prose (not JSON). Produce 2–4 diverse outfits per request.\n"
    "Each outfit must have: short title, 1–2 sentence rationale referencing weather/preferences, "
    "clear items list, footwear, optional accessories, typical colors, suggested materials, and 1–2 practical tips.\n"
    "Avoid brand names, avoid links, keep each outfit self-contained and specific.\n"
)

SYSTEM_FOR_JSON = (
    "Return only JSON that exactly matches the provided response schema. No prose, no markdown, no extra keys.\n"
    "Include all required fields. Arrays may be empty but must be present. Preserve input preferences in meta.\n"
)

CASUAL_INTENT = "casual — relaxed, everyday looks that prioritize comfort and practicality.\n"
BUSINESS_INTENT = "business — office-appropriate, polished looks balancing structure and comfort.\n"
EVENING_INTENT = "evening — going-out looks for dinners or night events, tailored to local conditions.\n"


def build_config_grounded():
    # Tools enabled; allow free-form text
    return types.GenerateContentConfig(
        tools=[grounding_tool],
        system_instruction=SYSTEM_FOR_GROUNDED,
    )


def build_config_json():
    # Tools disabled; force JSON via structured outputs
    return types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=OutfitRecommendationsResponse,
        system_instruction=SYSTEM_FOR_JSON,
    )


def _fmt_list(name: str, values: List[str]) -> str:
    if not values:
        return f"{name}=[]\n"
    return f"{name}=" + ", ".join(values) + "\n"


def build_prompt(
    intent: str,
    category: str,
    city: str,
    localtime_epoch: int,
    temperature_c: float,
    gender: str,
    like_clothes: List[str],
    dislike_clothes: List[str],
    like_colors: List[str],
    dislike_colours: List[str],
    humidity: Optional[float],
    precipitation: Optional[float],
    wind: Optional[float],
) -> str:
    # Strong, explicit prompt with preferences + weather context
    weather_lines = []
    weather_lines.append(f"temperature_c={temperature_c}")
    if humidity is not None:
        weather_lines.append(f"humidity_percent={humidity}")
    if precipitation is not None:
        weather_lines.append(f"precipitation_mm={precipitation}")
    if wind is not None:
        weather_lines.append(f"wind_kph={wind}")

    return (
        f"Intent: {intent}"
        f"category={category}\n"
        f"city={city}\n"
        f"localtime_epoch={localtime_epoch}\n"
        + "\n".join(weather_lines) + "\n"
        f"gender={gender}\n"
        + _fmt_list("likeClothes", like_clothes)
        + _fmt_list("dislikeClothes", dislike_clothes)
        + _fmt_list("likeColors", like_colors)
        + _fmt_list("dislikeColours", dislike_colours)
        + "Guidance:\n"
          "- Never propose garments from dislikeClothes or colorways from dislikeColours.\n"
          "- Prefer liked garments/colors when appropriate for the conditions.\n"
          "- For high humidity, prioritize breathable fabrics (linen, cotton, technical blends).\n"
          "- For rain, add waterproof layers; for wind, add wind-resistant outerwear.\n"
          "- Keep outfits distinct (different silhouettes/fabrics/colors across the set).\n"
        "Produce 2–4 outfits in concise, structured prose (not JSON) with title, rationale, items, footwear, "
        "accessories, colors, materials, tips.\n"
    )


def build_transform_prompt(
    category: str,
    city: str,
    epoch: int,
    temp_c: float,
    gender: str,
    like_clothes: List[str],
    dislike_clothes: List[str],
    like_colors: List[str],
    dislike_colours: List[str],
    grounded_text: str,
) -> str:
    # Ensure meta includes preferences; enforce schema-only JSON
    return (
        f"category={category}\n"
        f"city={city}\n"
        f"localtime_epoch={epoch}\n"
        f"temperature_c={temp_c}\n"
        f"gender={gender}\n"
        + _fmt_list("likeClothes", like_clothes)
        + _fmt_list("dislikeClothes", dislike_clothes)
        + _fmt_list("likeColors", like_colors)
        + _fmt_list("dislikeColours", dislike_colours)
        + "Task: Transform the grounded text below into JSON that conforms EXACTLY to the response schema.\n"
          "- Include 2–4 outfits.\n"
          "- Do not add any extra fields.\n"
          "- meta must preserve the preferences arrays (they may be empty arrays).\n"
        f"--- grounded_text_start ---\n{grounded_text}\n--- grounded_text_end ---\n"
    )


# ----- Weather API helper -----
async def _get_json(url: str, params: dict[str, str | None]) -> dict:
    timeout = httpx.Timeout(10.0)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client_http:
            r = await client_http.get(url, params=params)
            r.raise_for_status()
            return r.json()
    except Exception as exc:
        print("Weather API error →", exc)
        return {}


async def get_forecast_weather(city: str) -> dict:
    return await _get_json(
        f"{BASE_WEATHER_URL}/forecast.json",
        {"key": WEATHER_API_KEY, "q": city, "days": "3", "aqi": "yes"},
    )


# ----- GenAI orchestration -----
async def call_grounded(prompt: str):
    # First call: with grounding tool, free-form text
    resp = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=build_config_grounded(),
    )
    text = resp.text or ""
    grounded = False
    try:
        cand0 = resp.candidates[0] if resp.candidates else None
        grounded = bool(getattr(cand0, "grounding_metadata", None))
    except Exception:
        grounded = False
    return text, grounded


async def call_structured(prompt: str, max_regens: int = 2) -> OutfitRecommendationsResponse:
    # Second call: structured, JSON only
    attempt = 0
    last_err: Optional[Exception] = None
    while attempt <= max_regens:
        try:
            resp = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=build_config_json(),
            )
            parsed: OutfitRecommendationsResponse = resp.parsed
            return parsed
        except Exception as e:
            last_err = e
            if attempt == max_regens:
                break
            await asyncio.sleep(0.5 * (2 ** attempt))
            attempt += 1
    raise last_err if last_err else RuntimeError("Unknown generation error")

def _now_isoz() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


async def _handle_category(category: Literal["casual", "business", "evening"], intent: str, req: CasualRequest):
    # Build grounded prompt with full context and preferences
    grounded_text, grounded_flag = await call_grounded(
        build_prompt(
            intent=intent,
            category=category,
            city=req.city,
            localtime_epoch=req.localtime_epoch,
            temperature_c=req.temperature_c,
            gender=req.gender,
            like_clothes=req.like_clothes,
            dislike_clothes=req.dislike_clothes,
            like_colors=req.like_colors,
            dislike_colours=req.dislike_colours,
            humidity=req.humidity,
            precipitation=req.precipitation,
            wind=req.wind,
        )
    )
    if not grounded_text.strip():
        raise HTTPException(status_code=502, detail="generation_failed: empty grounded text")

    # Map grounded prose to strict schema JSON
    structured = await call_structured(
        build_transform_prompt(
            category=category,
            city=req.city,
            epoch=req.localtime_epoch,
            temp_c=req.temperature_c,
            gender=req.gender,
            like_clothes=req.like_clothes,
            dislike_clothes=req.dislike_clothes,
            like_colors=req.like_colors,
            dislike_colours=req.dislike_colours,
            grounded_text=grounded_text,
        ),
        max_regens=2,
    )

    # Patch meta fields for consistency and to guarantee preferences are present
    payload = structured.model_dump()
    meta = payload.get("meta", {}) or {}

    meta["version"] = "1.0.0"
    meta["category"] = category
    meta["city"] = req.city
    meta["localtime_epoch"] = req.localtime_epoch
    meta["temperature_c"] = req.temperature_c
    meta["gender"] = req.gender
    meta["grounded"] = bool(grounded_flag)
    meta["generated_at"] = _now_isoz()
    meta["model"] = MODEL_NAME

    # Ensure preferences exist on meta using the required JSON keys
    meta["likeClothes"] = req.like_clothes or []
    meta["dislikeClothes"] = req.dislike_clothes or []
    meta["likeColors"] = req.like_colors or []
    meta["dislikeColours"] = req.dislike_colours or []

    payload["meta"] = meta

    # Return with aliases preserved
    return OutfitRecommendationsResponse(**payload)


@app.post("/v1/casual", response_model=OutfitRecommendationsResponse)
async def casual_route(req: CasualRequest, cred: HTTPAuthorizationCredentials = Depends(clerk_auth_guard)):
    return await _handle_category("casual", CASUAL_INTENT, req)


@app.post("/v1/business", response_model=OutfitRecommendationsResponse)
async def business_route(req: CasualRequest, cred: HTTPAuthorizationCredentials = Depends(clerk_auth_guard)):
    return await _handle_category("business", BUSINESS_INTENT, req)


@app.post("/v1/evening", response_model=OutfitRecommendationsResponse)
async def evening_route(req: CasualRequest, cred: HTTPAuthorizationCredentials = Depends(clerk_auth_guard)):
    return await _handle_category("evening", EVENING_INTENT, req)

@app.get("/v1/weather")
async def forecast_weather(
    city: str = Query(..., min_length=1, description="City name"),
    cred: HTTPAuthorizationCredentials = Depends(clerk_auth_guard),
):
    if not WEATHER_API_KEY:
        raise HTTPException(status_code=500, detail="weather_api_key_missing")
    data = await get_forecast_weather(city.strip())
    if not data:
        raise HTTPException(status_code=502, detail="weather_provider_unavailable")
    # Optional: normalize or filter payload here
    return JSONResponse(content=data)