"""ClinicalTrials.gov API integration for finding recruiting trials.

Uses the ClinicalTrials.gov REST API v2 (free, no auth required) to search
for actively recruiting clinical trials matching patient conditions.
"""
from __future__ import annotations

import requests
from langchain_core.tools import tool


@tool
def search_clinical_trials(
    condition: str,
    location: str = "",
    age: str = "",
    sex: str = "",
    phase: str = "",
    max_results: int = 5,
) -> dict:
    """Search ClinicalTrials.gov for actively recruiting clinical trials.

    Queries the ClinicalTrials.gov API v2 for trials matching the given
    condition that are currently recruiting participants. Useful for finding
    trial options for patients with specific diagnoses.

    Args:
        condition: Disease or condition to search for (e.g., "non-small cell lung cancer",
                   "type 2 diabetes", "rheumatoid arthritis"). Use ICD-10 descriptions
                   or standard medical terminology.
        location: Optional geographic filter (e.g., "New York", "California",
                  "Houston, Texas"). Helps find trials near the patient.
        age: Optional patient age as a string (e.g., "65"). Filters trials
             accepting this age range.
        sex: Optional patient sex filter ("male", "female", or "all").
        phase: Optional trial phase filter (e.g., "PHASE1", "PHASE2", "PHASE3").
               Leave empty to include all phases.
        max_results: Maximum number of trials to return (default 5, max 10).

    Returns:
        Dict with status, matching trials (NCT ID, title, phase, conditions,
        locations, eligibility summary, contact info), and total count.
    """
    max_results = min(max_results, 10)

    try:
        url = "https://clinicaltrials.gov/api/v2/studies"
        params: dict[str, str] = {
            "query.cond": condition,
            "filter.overallStatus": "RECRUITING",
            "pageSize": str(max_results),
            "format": "json",
        }

        if location:
            params["query.locn"] = location
        if phase:
            params["filter.phase"] = phase

        response = requests.get(url, params=params, timeout=20)

        if response.status_code == 404:
            return {
                "status": "no_results",
                "condition": condition,
                "message": f"No recruiting trials found for '{condition}'.",
                "source": "ClinicalTrials.gov",
            }

        response.raise_for_status()
        data = response.json()

        studies = data.get("studies", [])
        total_count = data.get("totalCount", 0)

        if not studies:
            return {
                "status": "no_results",
                "condition": condition,
                "location": location or "any",
                "message": f"No actively recruiting trials found for '{condition}'.",
                "suggestion": "Try broadening the condition term or removing the location filter.",
                "source": "ClinicalTrials.gov",
            }

        trials = []
        for study in studies:
            protocol = study.get("protocolSection", {})
            identification = protocol.get("identificationModule", {})
            status_module = protocol.get("statusModule", {})
            conditions_module = protocol.get("conditionsModule", {})
            design_module = protocol.get("designModule", {})
            eligibility_module = protocol.get("eligibilityModule", {})
            contacts_module = protocol.get("contactsLocationsModule", {})
            arms_module = protocol.get("armsInterventionsModule", {})

            # Extract locations (first 3)
            locations = []
            for loc in contacts_module.get("locations", [])[:3]:
                loc_parts = [
                    loc.get("facility", ""),
                    loc.get("city", ""),
                    loc.get("state", ""),
                    loc.get("country", ""),
                ]
                locations.append(", ".join(p for p in loc_parts if p))

            # Extract interventions
            interventions = []
            for intervention in arms_module.get("interventions", [])[:3]:
                name = intervention.get("name", "")
                itype = intervention.get("type", "")
                if name:
                    interventions.append(f"{name} ({itype})" if itype else name)

            # Extract contacts
            contacts = []
            for contact in contacts_module.get("centralContacts", [])[:2]:
                contact_info = contact.get("name", "")
                phone = contact.get("phone", "")
                email = contact.get("email", "")
                parts = [contact_info]
                if phone:
                    parts.append(phone)
                if email:
                    parts.append(email)
                contacts.append(", ".join(parts))

            # Build eligibility summary
            eligibility_criteria = eligibility_module.get("eligibilityCriteria", "")
            min_age = eligibility_module.get("minimumAge", "Not specified")
            max_age = eligibility_module.get("maximumAge", "Not specified")
            eligible_sex = eligibility_module.get("sex", "ALL")

            # Filter by age if provided
            if age and _age_outside_range(age, min_age, max_age):
                continue

            # Filter by sex if provided
            if sex and eligible_sex != "ALL" and sex.upper() != eligible_sex.upper():
                continue

            phases = design_module.get("phases", ["Not specified"])

            trial = {
                "nct_id": identification.get("nctId", ""),
                "title": identification.get("briefTitle", identification.get("officialTitle", "")),
                "overall_status": status_module.get("overallStatus", ""),
                "phases": phases,
                "conditions": conditions_module.get("conditions", []),
                "interventions": interventions,
                "eligibility": {
                    "age_range": f"{min_age} - {max_age}",
                    "sex": eligible_sex,
                    "criteria_summary": _truncate(eligibility_criteria, 500),
                },
                "locations": locations,
                "contacts": contacts,
                "start_date": status_module.get("startDateStruct", {}).get("date", ""),
                "url": f"https://clinicaltrials.gov/study/{identification.get('nctId', '')}",
            }
            trials.append(trial)

        return {
            "status": "found",
            "condition": condition,
            "location": location or "any",
            "total_recruiting": total_count,
            "returned_count": len(trials),
            "trials": trials,
            "source": "ClinicalTrials.gov",
            "note": "These are actively recruiting trials. Eligibility criteria should be reviewed against the full patient record before referral.",
        }

    except requests.exceptions.Timeout:
        return {
            "status": "error",
            "error": "ClinicalTrials.gov API timeout. Try again later.",
            "source": "ClinicalTrials.gov",
        }
    except requests.exceptions.RequestException as e:
        return {
            "status": "error",
            "error": f"ClinicalTrials.gov API error: {str(e)}",
            "source": "ClinicalTrials.gov",
        }
    except Exception as e:
        return {
            "status": "error",
            "error": f"Unexpected error: {str(e)}",
            "source": "ClinicalTrials.gov",
        }


def _age_outside_range(patient_age: str, min_age: str, max_age: str) -> bool:
    """Check if a patient's age falls outside the trial's eligible range."""
    try:
        age_val = int(patient_age)
    except (ValueError, TypeError):
        return False  # Can't determine, don't filter

    min_val = _parse_age(min_age)
    max_val = _parse_age(max_age)

    if min_val is not None and age_val < min_val:
        return True
    if max_val is not None and age_val > max_val:
        return True
    return False


def _parse_age(age_str: str) -> int | None:
    """Parse age string like '18 Years' to integer."""
    if not age_str or age_str == "Not specified":
        return None
    try:
        # Extract numeric portion from strings like "18 Years", "65 Years"
        parts = age_str.strip().split()
        return int(parts[0])
    except (ValueError, IndexError):
        return None


def _truncate(text: str, max_length: int) -> str:
    """Truncate text to max_length, adding ellipsis if needed."""
    if not text or len(text) <= max_length:
        return text
    return text[:max_length] + "... [truncated]"
