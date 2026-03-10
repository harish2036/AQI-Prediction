"""
streamlit_app.py
────────────────
Streamlit UI for the Spatiotemporal Synthetic AQI Monitoring System.

Run with:
    streamlit run streamlit_app.py
"""

import os
import sys
import logging
import math
from datetime import datetime

import streamlit as st

# ── Page configuration (must be first Streamlit call) ────────────────────────
st.set_page_config(
    page_title="India AQI Monitor",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

logging.basicConfig(level=logging.INFO)

# ── Lazy-load heavy dependencies ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AQI inference engine …")
def load_engine(waqi_token: str):
    from aqi_inference import AQIInferenceEngine
    engine = AQIInferenceEngine(waqi_token=waqi_token or None)
    _ = engine.model  # trigger model load now so it's warm
    return engine


@st.cache_resource(show_spinner=False)
def load_geocoder():
    from aqi_geocoder import GeocoderModule
    return GeocoderModule()


# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .aqi-box {
    border-radius: 16px;
    padding: 28px 32px;
    text-align: center;
    margin: 8px 0;
  }
  .aqi-number { font-size: 5rem; font-weight: 800; line-height: 1.1; }
  .aqi-label  { font-size: 1.6rem; font-weight: 600; margin-top: 4px; }
  .aqi-range  { font-size: 1rem;   opacity: 0.85;   margin-top: 2px; }
  .source-chip {
    display: inline-block;
    border-radius: 999px;
    padding: 3px 14px;
    font-size: 0.82rem;
    font-weight: 600;
    margin-top: 8px;
  }
  .metric-card {
    background: #f7f9fc;
    border-radius: 12px;
    padding: 14px 18px;
    text-align: center;
    color: #000;
  }
  .metric-value { font-size: 1.6rem; font-weight: 700; color: #000; }
  .metric-label { font-size: 0.78rem; color: #000; margin-top: 2px; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/41/"
        "Flag_of_India.svg/320px-Flag_of_India.svg.png",
        width=120,
    )
    st.title("⚙️ Settings")

    waqi_token = st.text_input(
        "WAQI API Token",
        value=os.getenv("WAQI_TOKEN", "5db7cad8e3e9dac7e0a1aadc8b4e860bb406f55b"),
        type="password",
        help="Free token from https://aqicn.org/api/ — enables live CPCB data.",
    )

    st.markdown("---")
    st.markdown("### Input Mode")
    input_mode = st.radio(
        "Choose input type:",
        ["City / Location Name", "GPS Coordinates"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(
        "**Data Source Priority**\n"
        "1. 🏭 CPCB / WAQI live station\n"
        "2. 🤖 XGBoost synthetic model\n"
    )
    st.markdown(
        "<small>Model: XGBoost · GPU-accelerated · "
        "Trained on 124 k India AQI records</small>",
        unsafe_allow_html=True,
    )


# ── Main layout ───────────────────────────────────────────────────────────────
st.title("🌫️ India AQI Monitoring System")
st.caption(
    "Real-time CPCB station data with Spatiotemporal XGBoost fallback · "
    f"Last refreshed: {datetime.now().strftime('%d %b %Y, %H:%M')}"
)

# ── Input section ─────────────────────────────────────────────────────────────
col_input, col_run = st.columns([4, 1])

if input_mode == "City / Location Name":
    with col_input:
        geocoder = load_geocoder()
        cities   = geocoder.list_known_cities()
        query    = st.text_input(
            "Enter city or location",
            placeholder="e.g. Delhi, Mysore, Chandigarh …",
            label_visibility="visible",
        )
    with col_run:
        st.markdown("<br>", unsafe_allow_html=True)
        run_btn = st.button("🔍 Get AQI", use_container_width=True, type="primary")

    # Quick-select chips
    popular = [
        "Delhi", "Mumbai", "Bangalore", "Chennai",
        "Kolkata", "Hyderabad", "Pune", "Ahmedabad",
    ]
    st.markdown("**Quick select:**")
    chip_cols = st.columns(len(popular))
    for i, city in enumerate(popular):
        if chip_cols[i].button(city, key=f"chip_{city}"):
            query   = city
            run_btn = True

    lat_input = lon_input = None

else:  # GPS Coordinates
    with col_input:
        cc1, cc2 = st.columns(2)
        lat_input = cc1.number_input("Latitude",  value=28.6139, format="%.4f",
                                     min_value=-90.0,  max_value=90.0)
        lon_input = cc2.number_input("Longitude", value=77.2090, format="%.4f",
                                     min_value=-180.0, max_value=180.0)
    with col_run:
        st.markdown("<br>", unsafe_allow_html=True)
        run_btn = st.button("🔍 Get AQI", use_container_width=True, type="primary")
    query = None


# ── Run inference ─────────────────────────────────────────────────────────────
if run_btn:
    # Validate input
    if input_mode == "City / Location Name" and not (query or "").strip():
        st.warning("Please enter a city name.")
        st.stop()

    try:
        engine = load_engine(waqi_token)
    except RuntimeError as exc:
        st.error(
            f"**Model not loaded:** {exc}\n\n"
            "Run `python train_model.py` first to train and save the model."
        )
        st.stop()

    with st.spinner("Fetching AQI …"):
        if input_mode == "City / Location Name":
            result = engine.predict_aqi(query.strip())
        else:
            result = engine.predict_aqi_by_coords(
                lat=lat_input, lon=lon_input,
                label=f"({lat_input:.4f}, {lon_input:.4f})",
            )

    # ── Display result ────────────────────────────────────────────────────────
    if result.get("source") == "Error":
        st.error(f"❌ {result.get('error', 'Unknown error')}")
        st.stop()

    aqi     = result["aqi"]
    colour  = result["colour"]
    label   = result["label"]
    source  = result["source"]
    weather = result.get("weather") or {}

    # ── AQI hero card ─────────────────────────────────────────────────────────
    st.markdown("---")
    hero_col, info_col = st.columns([2, 3])

    with hero_col:
        source_style = (
            "background:#d4edda;color:#155724;" if source == "CPCB"
            else "background:#fff3cd;color:#856404;"
        )
        source_icon = "🏭" if source == "CPCB" else "🤖"
        st.markdown(
            f"""
            <div class="aqi-box" style="background:{colour}20;border:3px solid {colour};">
              <div class="aqi-number" style="color:{colour};">{aqi:.0f}</div>
              <div class="aqi-label"  style="color:{colour};">{label}</div>
              <div class="aqi-range"  style="color:{colour};">AQI {result['range']}</div>
              <div>
                <span class="source-chip" style="{source_style}">
                  {source_icon} {source}
                </span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"📍 **{result['location']}**  \n"
            f"`{result['latitude']:.4f}°N, {result['longitude']:.4f}°E`"
        )
        if result.get("station"):
            st.caption(f"🏭 Station: {result['station']}")

    # ── Weather & AQI scale ───────────────────────────────────────────────────
    with info_col:
        # Weather metrics
        if weather:
            st.markdown("#### 🌤️ Current Weather")
            wc1, wc2, wc3, wc4 = st.columns(4)

            def weather_card(col, icon, val, unit, label):
                col.markdown(
                    f'<div class="metric-card">'
                    f'<div style="font-size:1.4rem">{icon}</div>'
                    f'<div class="metric-value">{f"{val:.1f}" if val is not None else "N/A"}{unit}</div>'
                    f'<div class="metric-label">{label}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            weather_card(wc1, "🌡️", weather.get("temp"),           "°C",   "Temperature")
            weather_card(wc2, "💧", weather.get("humidity"),        "%",    "Humidity")
            weather_card(wc3, "💨", weather.get("wind_speed"),      " km/h","Wind Speed")
            weather_card(wc4, "🧭", weather.get("wind_direction"),  "°",    "Wind Dir.")

        # AQI scale
        st.markdown("#### 📊 India NAQI Scale")
        from aqi_config import AQI_CATEGORIES
        scale_cols = st.columns(len(AQI_CATEGORIES))
        for i, (lo, hi, cat_label, cat_colour) in enumerate(AQI_CATEGORIES):
            is_current = lo <= aqi <= hi
            border = f"3px solid {cat_colour}" if is_current else "1px solid #ddd"
            scale_cols[i].markdown(
                f'<div style="background:{cat_colour}30;border:{border};'
                f'border-radius:8px;padding:6px 2px;text-align:center;'
                f'font-size:0.72rem;">'
                f'<b style="color:{cat_colour};">{cat_label}</b><br>'
                f'<span style="color:#333">{lo}–{hi}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ── Health advisory ───────────────────────────────────────────────────────
    st.markdown("---")
    advisories = {
        "Good":        ("✅", "Air quality is satisfactory. Enjoy outdoor activities."),
        "Satisfactory":("🟢", "Air quality is acceptable. Sensitive individuals may feel mild effects."),
        "Moderate":    ("🟡", "Members of sensitive groups may experience health effects. General public less affected."),
        "Poor":        ("🟠", "Everyone may begin to experience health effects. Limit prolonged outdoor exertion."),
        "Very Poor":   ("🔴", "Health warnings of emergency conditions. Avoid outdoor activities."),
        "Severe":      ("🚨", "Health alert — everyone may experience more serious health effects. Stay indoors!"),
    }
    icon, advice = advisories.get(label, ("ℹ️", "AQI information unavailable."))
    st.info(f"{icon} **Health Advisory:** {advice}")

    # ── Timestamp ─────────────────────────────────────────────────────────────
    st.caption(f"⏱️ Data fetched at: {result['timestamp']}")


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center><small>Spatiotemporal Synthetic AQI Monitoring System · "
    "Powered by XGBoost + Open-Meteo + CPCB/WAQI</small></center>",
    unsafe_allow_html=True,
)
