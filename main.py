"""
NER-Kavach backend (FastAPI)

Run:   uvicorn main:app --host 0.0.0.0 --port 8000
Docs:  http://<pc-ip>:8000/docs

Environment variables (all optional):
  MODEL_PATH               default landslide_model.joblib
  DB_PATH                  default ner_kavach.db
  ADMIN_KEY                if set, /api/simulate-weather, /api/reset-simulation and
                           /api/refresh-weather need header  X-API-Key: <value>
  LIVE_WEATHER             "1" to poll Open-Meteo for each corridor in the background
  WEATHER_REFRESH_MINUTES  default 30
  CORS_ORIGINS             comma-separated, default "*" (fine for a demo)
"""
import asyncio
import json
import logging
import os
import sqlite3
import urllib.parse
import urllib.request
from contextlib import asynccontextmanager, closing
from datetime import datetime, timezone
from typing import Optional

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

log = logging.getLogger("ner_kavach")
logging.basicConfig(level=logging.INFO)

MODEL_PATH = os.getenv("MODEL_PATH", "landslide_model.joblib")
DB_PATH = os.getenv("DB_PATH", "ner_kavach.db")
ADMIN_KEY = os.getenv("ADMIN_KEY", "")
LIVE_WEATHER = os.getenv("LIVE_WEATHER", "0") == "1"
WEATHER_REFRESH_MINUTES = int(os.getenv("WEATHER_REFRESH_MINUTES", "30"))
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",")]

CRITICAL_AT = 75.0
MODERATE_AT = 45.0
DEFAULT_FEATURES = [
    "rainfall_mm",
    "soil_moisture",
    "slope_angle",
    "road_cut_proximity",
    "historical_events",
]

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def load_model():
    """Load the trained bundle produced by train_model.py."""
    if os.path.exists(MODEL_PATH):
        bundle = joblib.load(MODEL_PATH)
        if isinstance(bundle, dict) and "model" in bundle:
            return bundle
        return {"model": bundle, "features": DEFAULT_FEATURES, "data_source": "unknown"}
    # Backwards compatibility with the old pickle file
    if os.path.exists("landslide_model.pkl"):
        import pickle

        log.warning("Using legacy landslide_model.pkl. Run train_model.py to upgrade.")
        with open("landslide_model.pkl", "rb") as f:
            return {"model": pickle.load(f), "features": DEFAULT_FEATURES, "data_source": "legacy"}
    raise RuntimeError(
        f"Model file '{MODEL_PATH}' not found. Run:  python train_model.py"
    )


BUNDLE = load_model()
MODEL = BUNDLE["model"]
FEATURES = BUNDLE.get("features", DEFAULT_FEATURES)


def model_info() -> dict:
    return {
        "data_source": BUNDLE.get("data_source"),
        "trained_at": BUNDLE.get("trained_at"),
        "n_rows": BUNDLE.get("n_rows"),
        "metrics": BUNDLE.get("metrics"),
    }


def classify(prob: float):
    if prob >= CRITICAL_AT:
        return (
            "CRITICAL",
            "BLOCKED / PREVENTIVE CLOSURE",
            "Priority 1 - Immediate Evacuation & NDRF Deployment",
        )
    if prob >= MODERATE_AT:
        return (
            "MODERATE",
            "RESTRICTED (Heavy Vehicles Halted)",
            "Priority 2 - Field Officer Inspection Required",
        )
    return "LOW", "OPEN", "Routine Monitoring"


# ---------------------------------------------------------------------------
# Corridors (static terrain data + default weather)
# ---------------------------------------------------------------------------
ZONES = [
    {
        "id": 1,
        "name": "NH-29 Kohima-Dimapur Corridor",
        "state": "Nagaland",
        "lat": 25.7500,
        "lng": 94.0500,
        "slope_angle": 48.0,
        "road_cut_proximity": 25.0,
        "historical_events": 4,
        "rainfall_mm": 85.0,
        "soil_moisture": 55.0,
        "connected_villages": ["Zubza", "Piphema", "Medziphema"],
        "local_lang": "Nagamese / English",
    },
    {
        "id": 2,
        "name": "Haflong - Dima Hasao Hill Road",
        "state": "Assam",
        "lat": 25.1644,
        "lng": 93.0169,
        "slope_angle": 52.0,
        "road_cut_proximity": 15.0,
        "historical_events": 5,
        "rainfall_mm": 120.0,
        "soil_moisture": 68.0,
        "connected_villages": ["Jatinga", "Maibang", "Harangajao"],
        "local_lang": "Assamese",
    },
    {
        "id": 3,
        "name": "NH-10 Gangtok-Siliguri Highway",
        "state": "Sikkim",
        "lat": 27.1850,
        "lng": 88.5300,
        "slope_angle": 55.0,
        "road_cut_proximity": 10.0,
        "historical_events": 5,
        "rainfall_mm": 60.0,
        "soil_moisture": 45.0,
        "connected_villages": ["Rangpo", "Singtam", "Melli"],
        "local_lang": "Nepali",
    },
    {
        "id": 4,
        "name": "NH-37 Imphal-Jiribam Highway",
        "state": "Manipur",
        "lat": 24.8000,
        "lng": 93.4500,
        "slope_angle": 44.0,
        "road_cut_proximity": 40.0,
        "historical_events": 3,
        "rainfall_mm": 40.0,
        "soil_moisture": 40.0,
        "connected_villages": ["Noney", "Khoupum", "Oinamlong"],
        "local_lang": "Manipuri",
    },
]
ZONE_IDS = {z["id"] for z in ZONES}


# ---------------------------------------------------------------------------
# Database (SQLite): reports and per-zone weather survive restarts
# ---------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with closing(connect()) as conn, conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS reports(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                location TEXT NOT NULL,
                lat REAL NOT NULL,
                lng REAL NOT NULL,
                issue_type TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL,
                received_at TEXT NOT NULL)"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS zone_weather(
                zone_id INTEGER PRIMARY KEY,
                rainfall_mm REAL NOT NULL,
                soil_moisture REAL NOT NULL,
                source TEXT NOT NULL,
                updated_at TEXT NOT NULL)"""
        )


def load_weather() -> dict:
    with closing(connect()) as conn:
        rows = conn.execute("SELECT * FROM zone_weather").fetchall()
    return {r["zone_id"]: dict(r) for r in rows}


def save_weather(zone_id: int, rain: float, moisture: float, source: str):
    with closing(connect()) as conn, conn:
        conn.execute(
            """INSERT INTO zone_weather(zone_id, rainfall_mm, soil_moisture, source, updated_at)
               VALUES(?,?,?,?,?)
               ON CONFLICT(zone_id) DO UPDATE SET
                 rainfall_mm=excluded.rainfall_mm,
                 soil_moisture=excluded.soil_moisture,
                 source=excluded.source,
                 updated_at=excluded.updated_at""",
            (zone_id, rain, moisture, source, now_iso()),
        )


# ---------------------------------------------------------------------------
# Live weather (Open-Meteo, free, no API key). Optional.
# ---------------------------------------------------------------------------
def fetch_open_meteo(lat: float, lng: float):
    """Return (rain_24h_mm, soil_moisture_pct) for a point.

    Rain: highest of yesterday's total and today's forecast total (cautious).
    Soil: today's mean volumetric water content of the 3-9 cm layer, converted
    to a rough saturation % (assuming ~0.45 m3/m3 is saturated). This is an
    approximation; calibrate against real sensors when you have them.
    """
    params = urllib.parse.urlencode(
        {
            "latitude": lat,
            "longitude": lng,
            "daily": "precipitation_sum",
            "hourly": "soil_moisture_3_to_9cm",
            "past_days": 1,
            "forecast_days": 1,
            "timezone": "auto",
        }
    )
    with urllib.request.urlopen(
        f"https://api.open-meteo.com/v1/forecast?{params}", timeout=15
    ) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    rain_vals = [v for v in data["daily"]["precipitation_sum"] if v is not None]
    soil_vals = [v for v in data["hourly"]["soil_moisture_3_to_9cm"][-24:] if v is not None]
    if not rain_vals or not soil_vals:
        raise ValueError("Open-Meteo returned no usable values")

    rain = float(max(rain_vals))
    soil_pct = min(100.0, max(0.0, (sum(soil_vals) / len(soil_vals)) / 0.45 * 100.0))
    return rain, soil_pct


def refresh_live_weather() -> dict:
    """Update every corridor that is not currently in simulation mode."""
    weather = load_weather()
    updated, failed = [], []
    for z in ZONES:
        if weather.get(z["id"], {}).get("source") == "simulated":
            continue
        try:
            rain, soil = fetch_open_meteo(z["lat"], z["lng"])
            save_weather(z["id"], round(rain, 1), round(soil, 1), "live")
            updated.append(z["id"])
        except Exception as e:  # network down, API change, etc.
            log.warning("Live weather failed for zone %s: %s", z["id"], e)
            failed.append(z["id"])
    return {"updated": updated, "failed": failed}


async def weather_loop():
    while True:
        try:
            result = await asyncio.to_thread(refresh_live_weather)
            log.info("Live weather refresh: %s", result)
        except Exception as e:
            log.warning("Weather loop error: %s", e)
        await asyncio.sleep(WEATHER_REFRESH_MINUTES * 60)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    task = asyncio.create_task(weather_loop()) if LIVE_WEATHER else None
    yield
    if task:
        task.cancel()


app = FastAPI(title="NER-Kavach Landslide Early Warning API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


def require_admin(x_api_key: Optional[str] = Header(default=None)):
    if ADMIN_KEY and x_api_key != ADMIN_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


class WeatherUpdate(BaseModel):
    zone_id: int
    rainfall_mm: float = Field(..., ge=0, le=500)
    soil_moisture: float = Field(..., ge=0, le=100)


class CitizenReport(BaseModel):
    location: str = Field(..., min_length=1, max_length=200)
    lat: float = Field(..., ge=-90, le=90)
    lng: float = Field(..., ge=-180, le=180)
    issue_type: str = Field(..., min_length=1, max_length=50)
    description: str = Field(default="", max_length=500)
    timestamp: str = Field(..., max_length=64)


def build_zone_results() -> list:
    weather = load_weather()
    merged = []
    for z in ZONES:
        w = weather.get(z["id"])
        zone = dict(z)
        if w:
            zone["rainfall_mm"] = w["rainfall_mm"]
            zone["soil_moisture"] = w["soil_moisture"]
            zone["weather_source"] = w["source"]
            zone["weather_updated_at"] = w["updated_at"]
        else:
            zone["weather_source"] = "default"
            zone["weather_updated_at"] = None
        merged.append(zone)

    # One batch prediction for all corridors
    frame = pd.DataFrame([[z[f] for f in FEATURES] for z in merged], columns=FEATURES)
    probs = MODEL.predict_proba(frame)[:, 1] * 100.0

    for zone, prob in zip(merged, probs):
        prob = float(prob)
        severity, road_status, priority = classify(prob)
        zone["risk_percentage"] = round(prob, 1)
        zone["severity"] = severity
        zone["road_status"] = road_status
        zone["response_priority"] = priority
    return merged


def recent_reports(limit: int = 200) -> list:
    with closing(connect()) as conn:
        rows = conn.execute(
            "SELECT id, location, lat, lng, issue_type, description, timestamp, received_at "
            "FROM reports ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]  # oldest first, like before


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "zones": len(ZONES),
        "live_weather": LIVE_WEATHER,
        "model": model_info(),
        "time": now_iso(),
    }


@app.get("/api/zones")
def get_zones():
    return {
        "zones": build_zone_results(),
        "reports": recent_reports(),
        "model": model_info(),
    }


@app.get("/api/reports")
def get_reports(limit: int = 100):
    limit = max(1, min(limit, 1000))
    return {"reports": recent_reports(limit)}


@app.post("/api/simulate-weather", dependencies=[Depends(require_admin)])
def simulate_weather(update: WeatherUpdate):
    if update.zone_id not in ZONE_IDS:
        raise HTTPException(status_code=404, detail="Zone not found")
    save_weather(update.zone_id, update.rainfall_mm, update.soil_moisture, "simulated")
    name = next(z["name"] for z in ZONES if z["id"] == update.zone_id)
    return {"status": "Updated", "zone": name}


@app.post("/api/reset-simulation", dependencies=[Depends(require_admin)])
def reset_simulation():
    with closing(connect()) as conn, conn:
        cur = conn.execute("DELETE FROM zone_weather WHERE source = 'simulated'")
    return {"status": "Reset", "zones_reset": cur.rowcount}


@app.post("/api/refresh-weather", dependencies=[Depends(require_admin)])
def refresh_weather():
    return refresh_live_weather()


@app.post("/api/report")
def add_report(report: CitizenReport):
    with closing(connect()) as conn, conn:
        conn.execute(
            "INSERT INTO reports(location, lat, lng, issue_type, description, timestamp, received_at) "
            "VALUES(?,?,?,?,?,?,?)",
            (
                report.location.strip(),
                report.lat,
                report.lng,
                report.issue_type.strip(),
                report.description.strip(),
                report.timestamp,
                now_iso(),
            ),
        )
        total = conn.execute("SELECT COUNT(*) FROM reports").fetchone()[0]
    return {"status": "Synced", "total_reports": total}