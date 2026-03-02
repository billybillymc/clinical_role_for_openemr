"""Biosphere threat scanner — space weather and air quality clinical correlator.

Queries NASA DONKI for solar flare / geomagnetic storm data and EPA AirNow
for local air quality, then correlates environmental conditions with
clinical risk factors for patient-specific advisories.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

import requests
from langchain_core.tools import tool

from server.agent.input_validator import sanitize_zip_code
from server.config import settings

logger = logging.getLogger(__name__)

# ── Condition-to-risk mapping ────────────────────────────────────────────────

_CONDITION_RISKS = {
    "migraine": {
        "geomagnetic_triggers": True,
        "aqi_threshold": 100,
        "pollutant_triggers": ["PM2.5", "O3"],
    },
    "seizure disorder": {
        "geomagnetic_triggers": True,
        "aqi_threshold": 150,
        "pollutant_triggers": ["PM2.5"],
    },
    "epilepsy": {
        "geomagnetic_triggers": True,
        "aqi_threshold": 150,
        "pollutant_triggers": ["PM2.5"],
    },
    "asthma": {
        "geomagnetic_triggers": False,
        "aqi_threshold": 100,
        "pollutant_triggers": ["PM2.5", "O3"],
    },
    "copd": {
        "geomagnetic_triggers": False,
        "aqi_threshold": 100,
        "pollutant_triggers": ["PM2.5", "O3"],
    },
    "cardiovascular": {
        "geomagnetic_triggers": True,
        "aqi_threshold": 150,
        "pollutant_triggers": ["PM2.5"],
    },
    "heart disease": {
        "geomagnetic_triggers": True,
        "aqi_threshold": 150,
        "pollutant_triggers": ["PM2.5"],
    },
    "heart failure": {
        "geomagnetic_triggers": True,
        "aqi_threshold": 150,
        "pollutant_triggers": ["PM2.5"],
    },
    "immunocompromised": {
        "solar_flare_risk": True,
        "aqi_threshold": 100,
        "pollutant_triggers": ["PM2.5", "O3"],
    },
}


# ── Main tool ────────────────────────────────────────────────────────────────


@tool
def biosphere_threat_scanner(zip_code: str = "", conditions: str = "") -> dict:
    """Scan current biosphere threats (space weather, air quality) and correlate
    with clinical risk factors for a patient.

    Queries NASA DONKI for recent solar flares and geomagnetic storms, and
    EPA AirNow for current air quality by zip code. Correlates environmental
    data with patient conditions to flag clinically relevant risks.

    IMPORTANT: This tool works WITHOUT a zip code. Space weather data (solar
    flares, geomagnetic storms) is always returned regardless of whether a
    zip code is provided. Only the air quality component requires a zip code.
    Call this tool immediately with whatever information you have — do not
    delay the call to ask for a zip code.

    This is useful when:
    - A patient presents with migraine, seizure, or cardiovascular symptoms
      and you want to check environmental triggers
    - Checking air quality impact for patients with asthma, COPD, or
      cardiovascular disease
    - Proactively screening environmental risks for vulnerable populations
      (immunocompromised, elderly, pregnant)

    Args:
        zip_code: Optional US zip code for localized air quality data
                  (e.g., "90210", "10001"). If omitted, space weather data
                  is still returned — only air quality is skipped.
        conditions: Optional comma-separated list of patient conditions to
                    correlate with environmental data (e.g.,
                    "asthma,migraine,seizure disorder"). Supported conditions:
                    asthma, COPD, migraine, seizure disorder, epilepsy,
                    cardiovascular, heart disease, heart failure,
                    immunocompromised.

    Returns:
        Dict with space_weather, air_quality, clinical_risk_flags,
        recommendations, and data sources.
    """
    condition_list = _parse_conditions(conditions)

    if zip_code:
        zip_code = sanitize_zip_code(zip_code)

    result: dict = {
        "status": "success",
        "space_weather": {},
        "air_quality": {},
        "clinical_risk_flags": [],
        "recommendations": [],
        "sources": [],
    }

    # Fetch each API independently so a single failure returns partial data
    flare_data = _safe_fetch("solar flares", _fetch_solar_flares)
    result["space_weather"]["solar_flares"] = flare_data
    if flare_data.get("status") != "fetch_error":
        result["sources"].append("NASA DONKI (Space Weather)")

    storm_data = _safe_fetch("geomagnetic storms", _fetch_geomagnetic_storms)
    result["space_weather"]["geomagnetic_storms"] = storm_data

    if zip_code:
        aqi_data = _safe_fetch("air quality", _fetch_air_quality, zip_code)
        result["air_quality"] = aqi_data
        if aqi_data.get("status") != "fetch_error":
            result["sources"].append("EPA AirNow")
    else:
        aqi_data = {}
        result["air_quality"] = {
            "status": "skipped",
            "reason": "No zip_code provided. Supply a US zip code for local AQI data.",
        }

    # If every API failed, mark overall status as partial
    all_errored = (
        flare_data.get("status") == "fetch_error"
        and storm_data.get("status") == "fetch_error"
        and (not zip_code or aqi_data.get("status") == "fetch_error")
    )
    if all_errored:
        result["status"] = "error"
        result["error"] = (
            "All biosphere data sources timed out or failed. Try again later."
        )
        return result

    if flare_data.get("status") == "fetch_error" or storm_data.get("status") == "fetch_error":
        result["status"] = "partial"

    # Correlate with clinical conditions using whatever data we have
    risk_flags, recommendations = _correlate_clinical_risks(
        flare_data, storm_data, aqi_data, condition_list,
    )
    result["clinical_risk_flags"] = risk_flags
    result["recommendations"] = recommendations

    if not risk_flags:
        result["clinical_risk_flags"] = [
            "No elevated biosphere risks detected for the specified conditions."
        ]

    return result


# ── Helper functions ─────────────────────────────────────────────────────────


def _safe_fetch(label: str, fn, *args) -> dict:
    """Call a fetch function, catching errors so other APIs can still succeed."""
    try:
        return fn(*args)
    except requests.exceptions.Timeout:
        logger.warning("Biosphere fetch timed out: %s", label)
        return {
            "status": "fetch_error",
            "error": f"Timeout fetching {label}. Data unavailable.",
        }
    except requests.exceptions.RequestException as e:
        logger.warning("Biosphere fetch failed: %s — %s", label, e)
        return {
            "status": "fetch_error",
            "error": f"Error fetching {label}: {str(e)}",
        }
    except Exception as e:
        logger.exception("Biosphere fetch unexpected error: %s", label)
        return {
            "status": "fetch_error",
            "error": f"Unexpected error fetching {label}: {str(e)}",
        }


def _parse_conditions(conditions_input: str | list) -> list[str]:
    """Parse conditions into a normalized list.

    Accepts comma-separated string or list (in case LLM passes a JSON array).
    """
    if isinstance(conditions_input, list):
        return [c.strip().lower() for c in conditions_input if c.strip()]
    if not conditions_input:
        return []
    return [c.strip().lower() for c in conditions_input.split(",") if c.strip()]


def _fetch_solar_flares() -> dict:
    """Fetch recent solar flare events from NASA DONKI."""
    api_key = settings.nasa_api_key or "DEMO_KEY"
    end_date = datetime.utcnow()
    start_date = end_date - timedelta(days=7)

    url = "https://api.nasa.gov/DONKI/FLR"
    params = {
        "startDate": start_date.strftime("%Y-%m-%d"),
        "endDate": end_date.strftime("%Y-%m-%d"),
        "api_key": api_key,
    }

    response = requests.get(url, params=params, timeout=30)

    if response.status_code != 200:
        return {"status": "api_error", "http_code": response.status_code}

    flares = response.json()
    if not flares:
        return {
            "status": "clear",
            "count": 0,
            "message": "No solar flares in the past 7 days.",
        }

    significant = []
    for flare in flares:
        significant.append({
            "class": flare.get("classType", "Unknown"),
            "begin_time": flare.get("beginTime", ""),
            "peak_time": flare.get("peakTime", ""),
            "source_location": flare.get("sourceLocation", ""),
        })

    max_class = _max_flare_class(significant)

    return {
        "status": "active" if max_class[0] in ("X", "M") else "minor_activity",
        "count": len(significant),
        "max_class": max_class,
        "events": significant[:5],
        "message": (
            f"{len(significant)} solar flare(s) detected in the past 7 days "
            f"(max class: {max_class})."
        ),
    }


def _fetch_geomagnetic_storms() -> dict:
    """Fetch recent geomagnetic storm events from NASA DONKI."""
    api_key = settings.nasa_api_key or "DEMO_KEY"
    end_date = datetime.utcnow()
    start_date = end_date - timedelta(days=7)

    url = "https://api.nasa.gov/DONKI/GST"
    params = {
        "startDate": start_date.strftime("%Y-%m-%d"),
        "endDate": end_date.strftime("%Y-%m-%d"),
        "api_key": api_key,
    }

    response = requests.get(url, params=params, timeout=30)

    if response.status_code != 200:
        return {"status": "api_error", "http_code": response.status_code}

    storms = response.json()
    if not storms:
        return {
            "status": "clear",
            "count": 0,
            "max_kp_index": 0,
            "message": "No geomagnetic storms in the past 7 days.",
        }

    parsed_storms = []
    max_kp = 0.0
    for storm in storms:
        kp_indices = storm.get("allKpIndex", [])
        storm_max_kp = max(
            (kp.get("kpIndex", 0) for kp in kp_indices), default=0
        )
        max_kp = max(max_kp, storm_max_kp)
        parsed_storms.append({
            "gst_id": storm.get("gstID", ""),
            "start_time": storm.get("startTime", ""),
            "max_kp_index": storm_max_kp,
        })

    severity = "severe" if max_kp >= 7 else "moderate" if max_kp >= 5 else "minor"

    return {
        "status": "active",
        "count": len(parsed_storms),
        "max_kp_index": max_kp,
        "severity": severity,
        "events": parsed_storms[:5],
        "message": (
            f"{len(parsed_storms)} geomagnetic storm(s) detected "
            f"(max Kp: {max_kp}, severity: {severity})."
        ),
    }


def _fetch_air_quality(zip_code: str) -> dict:
    """Fetch current AQI from EPA AirNow for a US zip code."""
    api_key = settings.airnow_api_key
    if not api_key:
        return {
            "status": "config_error",
            "message": "AirNow API key not configured. Set AIRNOW_API_KEY in .env.",
        }

    url = "https://www.airnowapi.org/aq/observation/zipCode/current/"
    params = {
        "format": "application/json",
        "zipCode": zip_code,
        "distance": "25",
        "API_KEY": api_key,
    }

    response = requests.get(url, params=params, timeout=30)

    if response.status_code != 200:
        return {"status": "api_error", "http_code": response.status_code}

    observations = response.json()
    if not observations:
        return {
            "status": "no_data",
            "zip_code": zip_code,
            "message": f"No air quality data available for zip code {zip_code}.",
        }

    pollutants = []
    max_aqi = 0
    worst_category = ""
    for obs in observations:
        aqi = obs.get("AQI", 0)
        param = obs.get("ParameterName", "Unknown")
        category = obs.get("Category", {})
        cat_name = (
            category.get("Name", "Unknown")
            if isinstance(category, dict)
            else str(category)
        )

        if aqi > max_aqi:
            max_aqi = aqi
            worst_category = cat_name

        pollutants.append({
            "parameter": param,
            "aqi": aqi,
            "category": cat_name,
        })

    return {
        "status": "data_available",
        "zip_code": zip_code,
        "reporting_area": observations[0].get("ReportingArea", ""),
        "date_observed": observations[0].get("DateObserved", ""),
        "max_aqi": max_aqi,
        "overall_category": worst_category,
        "pollutants": pollutants,
    }


def _max_flare_class(flares: list[dict]) -> str:
    """Determine the maximum solar flare class from a list of flare events."""
    class_order = {"X": 5, "M": 4, "C": 3, "B": 2, "A": 1}
    max_rank = 0
    max_class = "None"
    for flare in flares:
        cls = flare.get("class", "")[:1].upper()
        rank = class_order.get(cls, 0)
        if rank > max_rank:
            max_rank = rank
            max_class = flare.get("class", cls)
    return max_class


# ── Clinical correlation engine ──────────────────────────────────────────────


def _correlate_clinical_risks(
    flare_data: dict,
    storm_data: dict,
    aqi_data: dict,
    conditions: list[str],
) -> tuple[list[str], list[str]]:
    """Correlate environmental data with patient conditions.

    Returns (risk_flags, recommendations) tuple.
    """
    risk_flags: list[str] = []
    recommendations: list[str] = []

    # ── Space weather risks ──────────────────────────────────────────────

    # Geomagnetic storm correlations
    if storm_data.get("status") == "active":
        max_kp = storm_data.get("max_kp_index", 0)
        severity = storm_data.get("severity", "minor")

        if max_kp >= 5:
            risk_flags.append(
                f"GEOMAGNETIC STORM ACTIVE (Kp={max_kp}, severity={severity}): "
                "Elevated geomagnetic activity may affect sensitive patients."
            )

        for cond in conditions:
            profile = _CONDITION_RISKS.get(cond, {})
            if not profile.get("geomagnetic_triggers") or max_kp < 5:
                continue

            if cond == "migraine":
                risk_flags.append(
                    f"MIGRAINE RISK: Geomagnetic storm (Kp={max_kp}) is a "
                    "documented trigger for migraine episodes. Consider "
                    "prophylactic measures."
                )
                recommendations.append(
                    "Advise migraine-prone patient to have rescue medication "
                    "readily available during current geomagnetic storm activity."
                )
            elif cond in ("seizure disorder", "epilepsy"):
                risk_flags.append(
                    f"SEIZURE RISK: Geomagnetic activity (Kp={max_kp}) has been "
                    "associated with increased seizure frequency in some studies."
                )
                recommendations.append(
                    "Ensure antiepileptic medication adherence. Advise patient/"
                    "caregivers to be vigilant for breakthrough seizures during "
                    "geomagnetic storm period."
                )
            elif cond in ("cardiovascular", "heart disease", "heart failure"):
                risk_flags.append(
                    f"CARDIOVASCULAR RISK: Geomagnetic storms (Kp={max_kp}) have "
                    "been linked to increased incidence of myocardial infarction "
                    "and stroke."
                )
                recommendations.append(
                    "Monitor cardiovascular patients closely. Reinforce medication "
                    "adherence and symptom awareness during geomagnetic storm "
                    "activity."
                )

    # Solar flare correlations
    if flare_data.get("status") == "active":
        max_class = flare_data.get("max_class", "")
        for cond in conditions:
            profile = _CONDITION_RISKS.get(cond, {})
            if profile.get("solar_flare_risk") and max_class[:1] in ("X", "M"):
                risk_flags.append(
                    f"RADIATION CONCERN: Significant solar flare activity "
                    f"(class {max_class}) detected. Immunocompromised patients "
                    "may face elevated radiation exposure risk."
                )
                recommendations.append(
                    "Advise immunocompromised patient to limit prolonged outdoor "
                    "exposure during active solar flare period, especially at "
                    "high altitudes."
                )

    # ── Air quality risks ────────────────────────────────────────────────

    if aqi_data.get("status") == "data_available":
        max_aqi = aqi_data.get("max_aqi", 0)
        pollutants = aqi_data.get("pollutants", [])

        # General AQI thresholds
        if max_aqi > 150:
            risk_flags.append(
                f"AIR QUALITY UNHEALTHY (AQI={max_aqi}): Current air quality is "
                "unhealthy for all groups. Respiratory and cardiovascular patients "
                "at elevated risk."
            )
            recommendations.append(
                "Advise all patients with respiratory or cardiovascular conditions "
                "to remain indoors with air filtration if possible."
            )
        elif max_aqi > 100:
            risk_flags.append(
                f"AIR QUALITY UNHEALTHY FOR SENSITIVE GROUPS (AQI={max_aqi}): "
                "Patients with respiratory or cardiovascular conditions should "
                "limit outdoor exposure."
            )

        # Condition-specific pollutant correlations
        for cond in conditions:
            profile = _CONDITION_RISKS.get(cond, {})
            threshold = profile.get("aqi_threshold", 999)
            trigger_pollutants = profile.get("pollutant_triggers", [])

            if max_aqi < threshold:
                continue

            for pollutant_obs in pollutants:
                param = pollutant_obs.get("parameter", "")
                p_aqi = pollutant_obs.get("aqi", 0)
                if param not in trigger_pollutants or p_aqi < threshold:
                    continue

                if cond == "asthma":
                    risk_flags.append(
                        f"ASTHMA EXACERBATION RISK: {param} at AQI {p_aqi} "
                        f"exceeds sensitive threshold ({threshold}). High risk "
                        "for asthma flare."
                    )
                    recommendations.append(
                        f"Ensure rescue inhaler availability. Consider adjusting "
                        f"controller medication. Advise limiting outdoor activity "
                        f"while {param} remains elevated."
                    )
                elif cond == "copd":
                    risk_flags.append(
                        f"COPD EXACERBATION RISK: {param} at AQI {p_aqi} exceeds "
                        "sensitive threshold. Increased risk of COPD exacerbation."
                    )
                    recommendations.append(
                        "Review COPD action plan. Ensure bronchodilator "
                        "availability. Advise patient to stay indoors with air "
                        "filtration."
                    )

    # Deduplicate while preserving order
    risk_flags = list(dict.fromkeys(risk_flags))
    recommendations = list(dict.fromkeys(recommendations))

    return risk_flags, recommendations
