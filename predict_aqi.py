"""
predict_aqi.py
──────────────
Command-line interface for single AQI predictions.

Usage
─────
  python predict_aqi.py "Delhi"
  python predict_aqi.py "Mysore" --token YOUR_WAQI_TOKEN
  python predict_aqi.py --lat 28.6139 --lon 77.2090
  python predict_aqi.py --list-cities
"""

import argparse
import json
import logging
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="predict_aqi",
        description="Spatiotemporal Synthetic AQI — single location prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python predict_aqi.py Delhi
  python predict_aqi.py "Navi Mumbai" --token abc123
  python predict_aqi.py --lat 12.97 --lon 77.59
  python predict_aqi.py --list-cities
        """,
    )
    parser.add_argument(
        "location", nargs="?", default=None,
        help="City or location name (e.g. 'Delhi', 'Mysore')",
    )
    parser.add_argument("--lat", type=float, default=None, help="Latitude (use with --lon)")
    parser.add_argument("--lon", type=float, default=None, help="Longitude (use with --lat)")
    parser.add_argument("--token", "-t", default=None, help="WAQI API token")
    parser.add_argument("--json",  "-j", action="store_true", help="Output raw JSON")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show debug logs")
    parser.add_argument(
        "--list-cities", action="store_true",
        help="Print all cities in the local geocoding dictionary and exit",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    # ── List cities and exit ─────────────────────────────────────────────────
    if args.list_cities:
        from aqi_geocoder import GeocoderModule
        gc = GeocoderModule()
        cities = gc.list_known_cities()
        print(f"\n{len(cities)} cities in local dictionary:\n")
        for i, city in enumerate(cities, 1):
            print(f"  {i:3d}. {city.title()}")
        return

    # ── Validate input ───────────────────────────────────────────────────────
    use_coords = (args.lat is not None) and (args.lon is not None)
    if (args.lat is None) != (args.lon is None):
        parser.error("Both --lat and --lon must be provided together.")

    if not args.location and not use_coords:
        args.location, args.lat, args.lon = _prompt_for_input()
        use_coords = (args.lat is not None) and (args.lon is not None)

    # ── Load engine ──────────────────────────────────────────────────────────
    try:
        from aqi_inference import AQIInferenceEngine
    except ImportError as exc:
        print(f"Import error: {exc}")
        print("Ensure all aqi_*.py files are in the same directory.")
        sys.exit(1)

    try:
        engine = AQIInferenceEngine(waqi_token=args.token)
    except RuntimeError as exc:
        print(f"\n❌  {exc}")
        sys.exit(1)

    # ── Run prediction ───────────────────────────────────────────────────────
    try:
        if use_coords:
            result = engine.predict_aqi_by_coords(
                lat=args.lat, lon=args.lon,
                label=f"({args.lat:.4f}°N, {args.lon:.4f}°E)",
            )
        else:
            result = engine.predict_aqi(args.location)
    except RuntimeError as exc:
        print(f"\n❌  {exc}")
        sys.exit(1)

    # ── Output ────────────────────────────────────────────────────────────────
    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return

    _pretty_print(result)


def _prompt_for_input() -> tuple[str | None, float | None, float | None]:
    """Prompt for location details when no CLI input is provided."""

    print("\nNo input provided.")
    print("Enter a city name, or leave it blank to use latitude/longitude.")

    location = input("Location: ").strip()
    if location:
        return location, None, None

    while True:
        lat_raw = input("Latitude : ").strip()
        lon_raw = input("Longitude: ").strip()

        if not lat_raw and not lon_raw:
            print("A location or both coordinates are required.")
            continue

        try:
            lat = float(lat_raw)
            lon = float(lon_raw)
        except ValueError:
            print("Latitude and longitude must be valid numbers.")
            continue

        return None, lat, lon


def _pretty_print(result: dict) -> None:
    """Human-readable console output with colour approximation via ANSI."""

    colour_map = {
        "#00e400": "\033[32m",   # Good         → green
        "#92d050": "\033[92m",   # Satisfactory → bright green
        "#ffff00": "\033[93m",   # Moderate     → yellow
        "#ff7e00": "\033[33m",   # Poor         → dark yellow
        "#ff0000": "\033[91m",   # Very Poor    → bright red
        "#7e0023": "\033[31m",   # Severe       → red
    }
    RESET = "\033[0m"
    BOLD  = "\033[1m"
    ansi  = colour_map.get(result.get("colour", ""), "")

    if result.get("source") == "Error":
        print(f"\n❌  Error: {result.get('error')}\n")
        return

    w = result.get("weather") or {}
    sep = "─" * 48

    print(f"\n{sep}")
    print(f"  📍  {BOLD}{result['location'].upper()}{RESET}")
    print(f"       {result['latitude']:.4f}°N, {result['longitude']:.4f}°E")
    print(sep)
    print(
        f"  AQI  {BOLD}{ansi}{result['aqi']:.0f}  "
        f"{result['label'].upper()}{RESET}  "
        f"({result['range']})"
    )
    source_tag = "🏭 CPCB Live" if result["source"] == "CPCB" else "🤖 Synthetic Model"
    print(f"  Source : {source_tag}")
    if result.get("station"):
        print(f"  Station: {result['station']}")
    print(sep)

    if w:
        print("  🌤️  Current Weather")
        if w.get("temp")           is not None: print(f"       Temp         : {w['temp']:.1f} °C")
        if w.get("humidity")       is not None: print(f"       Humidity     : {w['humidity']:.0f} %")
        if w.get("wind_speed")     is not None: print(f"       Wind Speed   : {w['wind_speed']:.1f} km/h")
        if w.get("wind_direction") is not None: print(f"       Wind Dir     : {w['wind_direction']:.0f}°")

    # Health advisory
    advisories = {
        "Good":        "Air quality satisfactory. Enjoy outdoor activities.",
        "Satisfactory":"Acceptable air. Sensitive groups may feel mild effects.",
        "Moderate":    "Sensitive groups may experience effects. Limit exertion.",
        "Poor":        "Health effects likely. Reduce prolonged outdoor exertion.",
        "Very Poor":   "Emergency conditions. Avoid outdoor activities.",
        "Severe":      "🚨 Stay indoors! Serious health risk for everyone.",
    }
    label   = result.get("label", "")
    advice  = advisories.get(label, "")
    if advice:
        print(f"\n  ℹ️  {advice}")

    print(f"\n  ⏱️  {result['timestamp']}")
    print(f"{sep}\n")


if __name__ == "__main__":
    main()
