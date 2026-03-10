"""
aqi_config.py
─────────────
Central configuration for the Spatiotemporal Synthetic AQI Monitoring System.
"""

from __future__ import annotations
import os

# ── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "ULTIMATE_XGBOOST_DATASET.csv")
MODEL_PATH   = os.path.join(BASE_DIR, "aqi_model.json")

# ── Model ────────────────────────────────────────────────────────────────────
FEATURE_COLS = [
    "Latitude", "Longitude",
    "temp", "humidity", "wind_speed", "wind_direction",
    "Month", "Day_of_Year", "Year",
    "PM2.5", "PM10",          # NaN-safe: XGBoost Sparsity-Aware Split Finding
]
TARGET_COL   = "AQI"
AQI_CAP      = 500
TEST_SIZE    = 0.20
RANDOM_STATE = 42

# XGBoost hyper-parameters (GPU-first, CPU fallback handled in trainer)
XGB_PARAMS = dict(
    n_estimators        = 1500,
    learning_rate       = 0.04,
    max_depth           = 8,
    min_child_weight    = 5,
    subsample           = 0.80,
    colsample_bytree    = 0.80,
    reg_alpha           = 0.1,
    reg_lambda          = 1.0,
    objective           = "reg:squarederror",
    eval_metric         = "rmse",
    early_stopping_rounds = 50,
    random_state        = RANDOM_STATE,
)

# ── APIs ─────────────────────────────────────────────────────────────────────
# World Air Quality Index token  (get a free key at https://aqicn.org/api/)
# Set env-var WAQI_TOKEN or replace the string below.
WAQI_TOKEN       = os.getenv("WAQI_TOKEN", "5db7cad8e3e9dac7e0a1aadc8b4e860bb406f55b")
WAQI_GEO_URL     = "https://api.waqi.info/feed/geo:{lat};{lon}/?token={token}"

# Open-Meteo (free, no key needed)
OPEN_METEO_URL   = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_PARAMS = {
    "current": [
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m",
        "wind_direction_10m",
    ],
    "timezone": "Asia/Kolkata",
    "forecast_days": 1,
}

API_TIMEOUT      = 10   # seconds
API_MAX_RETRIES  = 3

# ── AQI Category Thresholds (India NAQI scale) ───────────────────────────────
AQI_CATEGORIES = [
    (0,   50,  "Good",        "#00e400"),
    (51,  100, "Satisfactory","#92d050"),
    (101, 200, "Moderate",    "#ffff00"),
    (201, 300, "Poor",        "#ff7e00"),
    (301, 400, "Very Poor",   "#ff0000"),
    (401, 500, "Severe",      "#7e0023"),
]

def get_aqi_category(aqi: float) -> dict:
    """Return label, colour and numeric range for a given AQI value."""
    aqi = max(0, min(float(aqi), AQI_CAP))
    for lo, hi, label, colour in AQI_CATEGORIES:
        if lo <= aqi <= hi:
            return {"aqi": round(aqi, 1), "label": label, "colour": colour,
                    "range": f"{lo}–{hi}"}
    return {"aqi": round(aqi, 1), "label": "Severe", "colour": "#7e0023",
            "range": "401–500"}

# ── City → (Latitude, Longitude) dictionary ──────────────────────────────────
CITY_COORDS: dict[str, tuple[float, float]] = {
    # ── Mega metros ────────────────────────────────────────────────────────
    "delhi":             (28.6139,  77.2090),
    "new delhi":         (28.6139,  77.2090),
    "mumbai":            (19.0760,  72.8777),
    "bangalore":         (12.9716,  77.5946),
    "bengaluru":         (12.9716,  77.5946),
    "chennai":           (13.0827,  80.2707),
    "kolkata":           (22.5726,  88.3639),
    "hyderabad":         (17.3850,  78.4867),
    "pune":              (18.5204,  73.8567),
    "ahmedabad":         (23.0225,  72.5714),
    # ── State capitals ─────────────────────────────────────────────────────
    "agartala":          (23.8315,  91.2868),
    "aizawl":            (23.7307,  92.7173),
    "amaravati":         (16.5062,  80.6480),
    "bhopal":            (23.2599,  77.4126),
    "bhubaneswar":       (20.2961,  85.8245),
    "chandigarh":        (30.7333,  76.7794),
    "dehradun":          (30.3165,  78.0322),
    "dispur":            (26.1439,  91.7662),
    "gangtok":           (27.3389,  88.6065),
    "imphal":            (24.8170,  93.9368),
    "itanagar":          (27.0844,  93.6053),
    "jaipur":            (26.9124,  75.7873),
    "jammu":             (32.7266,  74.8570),
    "kohima":            (25.6751,  94.1086),
    "lucknow":           (26.8467,  80.9462),
    "panaji":            (15.4909,  73.8278),
    "goa":               (15.2993,  74.1240),
    "patna":             (25.5941,  85.1376),
    "raipur":            (21.2514,  81.6296),
    "ranchi":            (23.3441,  85.3096),
    "shillong":          (25.5788,  91.8933),
    "shimla":            (31.1048,  77.1734),
    "srinagar":          (34.0837,  74.7973),
    "thiruvananthapuram":(8.5241,   76.9366),
    "trivandrum":        (8.5241,   76.9366),
    "bhubaneshwar":      (20.2961,  85.8245),
    # ── Major cities ───────────────────────────────────────────────────────
    "agra":              (27.1767,  78.0081),
    "amritsar":          (31.6340,  74.8723),
    "aurangabad":        (19.8762,  75.3433),
    "coimbatore":        (11.0168,  76.9558),
    "faridabad":         (28.4089,  77.3178),
    "ghaziabad":         (28.6692,  77.4538),
    "guwahati":          (26.1445,  91.7362),
    "indore":            (22.7196,  75.8577),
    "jabalpur":          (23.1815,  79.9864),
    "jamshedpur":        (22.8046,  86.2029),
    "jodhpur":           (26.2389,  73.0243),
    "kanpur":            (26.4499,  80.3319),
    "kochi":             (9.9312,   76.2673),
    "cochin":            (9.9312,   76.2673),
    "ludhiana":          (30.9010,  75.8573),
    "madurai":           (9.9252,   78.1198),
    "meerut":            (28.9845,  77.7064),
    "nagpur":            (21.1458,  79.0882),
    "nashik":            (19.9975,  73.7898),
    "prayagraj":         (25.4358,  81.8463),
    "allahabad":         (25.4358,  81.8463),
    "rajkot":            (22.3039,  70.8022),
    "surat":             (21.1702,  72.8311),
    "vadodara":          (22.3072,  73.1812),
    "varanasi":          (25.3176,  82.9739),
    "visakhapatnam":     (17.6868,  83.2185),
    "vizag":             (17.6868,  83.2185),
    "vijayawada":        (16.5062,  80.6480),
    "gurgaon":           (28.4595,  77.0266),
    "gurugram":          (28.4595,  77.0266),
    "noida":             (28.5355,  77.3910),
    "thane":             (19.2183,  72.9781),
    "navi mumbai":       (19.0330,  73.0297),
    "kalyan":            (19.2437,  73.1355),
    "vasai":             (19.3647,  72.8258),
    "dhanbad":           (23.7957,  86.4304),
    "bokaro":            (23.6693,  85.9621),
    "rourkela":          (22.2604,  84.8536),
    "cuttack":           (20.4625,  85.8828),
    "guntur":            (16.3008,  80.4428),
    "kurnool":           (15.8281,  78.0373),
    "warangal":          (17.9784,  79.5941),
    "mysore":            (12.2958,  76.6394),
    "mysuru":            (12.2958,  76.6394),
    "hubli":             (15.3647,  75.1240),
    "mangalore":         (12.9141,  74.8560),
    "tiruchirappalli":   (10.7905,  78.7047),
    "trichy":            (10.7905,  78.7047),
    "salem":             (11.6643,  78.1460),
    "tirunelveli":       (8.7139,   77.7567),
    "vellore":           (12.9165,  79.1325),
    "erode":             (11.3410,  77.7172),
    "ajmer":             (26.4499,  74.6399),
    "bikaner":           (28.0229,  73.3119),
    "kota":              (25.2138,  75.8648),
    "udaipur":           (24.5854,  73.7125),
    "gorakhpur":         (26.7606,  83.3732),
    "bareilly":          (28.3670,  79.4304),
    "moradabad":         (28.8389,  78.7769),
    "aligarh":           (27.8974,  78.0880),
    "saharanpur":        (29.9680,  77.5552),
    "firozabad":         (27.1592,  78.3957),
    "muzaffarnagar":     (29.4727,  77.7085),
    "jhansi":            (25.4484,  78.5685),
    "mathura":           (27.4924,  77.6737),
    "hapur":             (28.7299,  77.7752),
    "rampur":            (28.8092,  79.0249),
    "amravati":          (20.9320,  77.7523),
    "solapur":           (17.6599,  75.9064),
    "kolhapur":          (16.7050,  74.2433),
    "akola":             (20.7002,  77.0082),
    "latur":             (18.4088,  76.5604),
    "dhule":             (20.9042,  74.7749),
    "sangli":            (16.8524,  74.5815),
    "bhavnagar":         (21.7645,  72.1519),
    "jamnagar":          (22.4707,  70.0577),
    "junagadh":          (21.5222,  70.4579),
    "gandhinagar":       (23.2156,  72.6369),
    "anand":             (22.5645,  72.9289),
    "bilaspur":          (22.0797,  82.1409),
    "korba":             (22.3595,  82.7501),
    "durg":              (21.1904,  81.2849),
    "bhilai":            (21.1938,  81.3509),
    "gwalior":           (26.2183,  78.1828),
    "ujjain":            (23.1765,  75.7885),
    "jalandhar":         (31.3260,  75.5762),
    "patiala":           (30.3398,  76.3869),
    "bathinda":          (30.2110,  74.9455),
    "rohtak":            (28.8955,  76.6066),
    "panipat":           (29.3909,  76.9635),
    "hisar":             (29.1492,  75.7217),
    "ambala":            (30.3782,  76.7767),
    "yamunanagar":       (30.1290,  77.2674),
    "karnal":            (29.6857,  76.9905),
}
