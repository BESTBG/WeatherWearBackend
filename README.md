# WeatherWear Backend

Typed FastAPI service that returns weather‑aware outfit recommendations using a two‑stage AI pipeline (grounded prose → strict JSON), with Clerk‑secured endpoints and CORS configured for local development.

## Features

- Endpoints for casual, business, and evening outfit recommendations with strict Pydantic schemas and preference‑aware meta.  
- Weather proxy endpoint backed by WeatherAPI to retrieve local conditions.  
- Two‑step AI orchestration: grounded text with Google Search tools, then structured JSON conforming to the response model.  
- Clerk JWT verification (via JWKS) for all endpoints, plus configurable authorized parties.  
- Robust list normalization and caps for preferences (like/dislike clothes/colors).

## Tech

- FastAPI, Pydantic v2, httpx  
- Clerk (fastapi_clerk_auth) for JWT validation  
- Google GenAI SDK for model calls and grounded generation  
- CORSMiddleware for local dev and cross‑origin testing

## Environment

Create .env with:
```
WEATHERAPI_KEY=
GOOGLE_API_KEY=
GENAI_MODEL_NAME=
CLERK_FRONTEND_API=
CLERK_AUTHORIZED_PARTIES=
ALLOWED_ORIGINS=
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

## Run

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```
# OR

```bash
fastapi dev main.py
```

- Ensure only a single FastAPI() instance is created and CORSMiddleware is added before routes.  
- For LAN/mobile testing, add the LAN origin (e.g., http://192.168.x.x:5173) to ALLOWED_ORIGINS.

## API

Auth: All endpoints require a valid Bearer token (Clerk). Provide Authorization: Bearer <token>.

- GET /v1/weather?city=Name  
  Returns WeatherAPI forecast JSON for the given city; used by the frontend to hydrate conditions.

- POST /v1/casual  
- POST /v1/business  
- POST /v1/evening  
  Request body (subset shown):
  ```json
  {
    "city": "",
    "localtime_epoch": 1759390200,
    "temperature_c": 27,
    "gender": "",
    "likeClothes": ["tshirts","sneakers"],
    "dislikeClothes": [],
    "likeColors": ["navy","white"],
    "dislikeColours": [],
    "humidity": 64,
    "precipitation": 0.0,
    "wind": 12
  }
  ```
  Response:
  ```json
  {
    "meta": {
      "version": "1.0.0",
      "category": "casual",
      "city": "",
      "localtime_epoch": 1759390200,
      "temperature_c": 27,
      "gender": "",
      "grounded": true,
      "generated_at": "2025-10-04T12:00:00Z",
      "model": "gemini-flash-lite-latest",
      "likeClothes": ["tshirts","sneakers"],
      "dislikeClothes": [],
      "likeColors": ["navy","white"],
      "dislikeColours": []
    },
    "outfits": [
      {
        "title": "Lightweight Casual",
        "rationale": "Humid and warm—breathable layers and preferred palette.",
        "items": ["linen shirt","tshirts","chinos"],
        "footwear": ["sneakers"],
        "accessories": ["cap"],
        "colors": ["navy","white","tan"],
        "materials": ["linen","cotton"],
        "tips": ["Carry a compact umbrella if showers are likely."]
      }
    ]
  }
  ```

## Key Models

- CasualRequest: city, localtime_epoch, temperature_c, gender, optional likeClothes/dislikeClothes/likeColors/dislikeColours, optional humidity/precipitation/wind.  
- OutfitRecommendationsResponse: meta + outfits[]; meta includes preference arrays and model metadata.  
- Server validators normalize and cap arrays (trim, dedupe case‑insensitive, MAX_LIST=64).

## CORS

- For dev, include exact Origins (scheme + host + port) used by the Vite app.  
- If using credentials, do not use "*"; echo exact origins and set allow_credentials=True.  
- Ensure CORSMiddleware runs on the same FastAPI app instance that serves your routes.

## Troubleshooting

- CORS 405/400 on OPTIONS: Ensure a single FastAPI app, CORSMiddleware registered before routes, allow_methods/headers relaxed in dev; avoid running auth on OPTIONS.  
- “No Access-Control-Allow-Origin”: Origin mismatch (localhost vs 127.0.0.1) or different app instance handled the route.  
- Double app initialization: Remove extra FastAPI() constructors—CORS must wrap the app that includes your routes.

## Security Notes

- Treat the backend as the source of truth for validation; never rely solely on client normalization.  
- Keep arrays bounded to protect latency and downstream costs.  
- Enforce authorized parties via JWT azp when moving beyond dev.

## License

Portfolio/demo backend intended to showcase design and implementation practices. Use responsibly and supply your own API keys.