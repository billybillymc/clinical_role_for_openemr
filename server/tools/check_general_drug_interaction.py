"""General drug interaction checker using OpenFDA API.

This tool checks drug-drug interactions using the FDA Drug Label database without
requiring patient context. Queries OpenFDA for drug interaction information from
official FDA-approved prescribing labels.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from langchain_core.tools import tool
import requests

from server.agent.input_validator import sanitize_drug_name


@tool
def check_general_drug_interaction(drug1: str, drug2: str) -> dict:
    """Check if two drugs interact using FDA drug labels via OpenFDA API.
    
    This tool queries the OpenFDA drug label database for drug interaction
    information. It retrieves the official FDA-approved prescribing information
    and checks if either drug mentions the other in its interactions section.
    Falls back to local database only if OpenFDA is unavailable.
    
    USE THIS TOOL FOR:
    - General drug safety questions (e.g., "Is metformin safe with aspirin?")
    - Educational queries about drug combinations
    - When the user asks about drug interactions without mentioning a patient
    
    Args:
        drug1: First drug name (e.g., "metformin", "aspirin")
        drug2: Second drug name (e.g., "aspirin", "warfarin")
    
    Example:
        For "Is metformin safe with aspirin?", use:
        drug1="metformin", drug2="aspirin"
    
    Returns:
        Dict with status, interaction details from FDA labels, and recommendations
    """
    drug1 = sanitize_drug_name(drug1)
    drug2 = sanitize_drug_name(drug2)

    # Try OpenFDA first (authoritative FDA source)
    try:
        interactions = []

        # Check drug1's label for mentions of drug2
        drug1_result = _query_openfda_for_interaction(drug1, drug2)
        if drug1_result:
            interactions.append(drug1_result)
        
        # Check drug2's label for mentions of drug1
        drug2_result = _query_openfda_for_interaction(drug2, drug1)
        if drug2_result:
            interactions.append(drug2_result)
        
        if interactions:
            # Determine the highest severity level found
            severities = [inter.get("severity", "LOW") for inter in interactions]
            max_severity = "HIGH" if "HIGH" in severities else ("MODERATE" if "MODERATE" in severities else "LOW")
            
            return {
                "status": "interaction_found",
                "drug1": drug1,
                "drug2": drug2,
                "severity": max_severity,  # Add overall severity
                "interactions": interactions,
                "source": "OpenFDA (FDA Drug Labels)",
                "recommendation": "Review the FDA prescribing information and consider patient-specific factors.",
            }
        else:
            return {
                "status": "no_interaction_documented",
                "drug1": drug1,
                "drug2": drug2,
                "message": f"No documented interaction found between {drug1} and {drug2} in FDA drug labels.",
                "note": "This means neither drug's FDA label mentions the other. However, absence of documentation does not guarantee safety. Always consult current drug references and consider patient-specific factors.",
                "source": "OpenFDA (FDA Drug Labels)",
            }
    
    except Exception as e:
        # If OpenFDA fails completely, fall back to local database
        return _check_local_database(drug1, drug2, openfda_error=str(e))


def _query_openfda_for_interaction(primary_drug: str, interacting_drug: str) -> dict | None:
    """Query OpenFDA for a specific drug's label and check if it mentions the other drug.
    
    Args:
        primary_drug: The drug whose label we're checking
        interacting_drug: The drug we're looking for in the interactions section
    
    Returns:
        Dict with interaction details if found, None otherwise
    """
    try:
        url = "https://api.fda.gov/drug/label.json"
        params = {
            "search": f'openfda.generic_name:"{primary_drug}"',
            "limit": 1
        }
        
        response = requests.get(url, params=params, timeout=15)
        
        if response.status_code != 200:
            return None
        
        data = response.json()
        
        if "results" not in data or len(data["results"]) == 0:
            return None
        
        result = data["results"][0]
        drug_interactions_text = result.get("drug_interactions", [""])[0]
        
        if not drug_interactions_text:
            return None
        
        # Check if the interacting drug is mentioned in the interactions section
        # Use case-insensitive search
        interacting_drug_lower = interacting_drug.lower()
        interactions_lower = drug_interactions_text.lower()
        
        if interacting_drug_lower in interactions_lower:
            # Extract context around the mention (±400 chars for better context capture)
            context = _extract_context(drug_interactions_text, interacting_drug, context_length=500)
            
            # Also check the full interactions text for severity indicators
            # This catches cases where the severity info is in a table header or preceding text
            full_text_context = drug_interactions_text
            
            # Determine severity from keywords (pass drug names for context-aware classification)
            # Check both the local context and full interactions text for comprehensive analysis
            severity = _infer_severity(full_text_context, primary_drug=primary_drug, interacting_drug=interacting_drug)
            
            return {
                "primary_drug": primary_drug,
                "interacting_drug": interacting_drug,
                "severity": severity,
                "description": context,
                "full_interactions_text": _truncate(drug_interactions_text, 1500),
            }
        
        return None
        
    except Exception:
        return None


def _extract_context(text: str, keyword: str, context_length: int = 300) -> str:
    """Extract context around a keyword mention in text."""
    keyword_lower = keyword.lower()
    text_lower = text.lower()
    
    # Find the first mention
    index = text_lower.find(keyword_lower)
    if index == -1:
        return text[:context_length] + "..." if len(text) > context_length else text
    
    # Get surrounding context
    start = max(0, index - context_length // 2)
    end = min(len(text), index + len(keyword) + context_length // 2)
    
    excerpt = text[start:end]
    
    # Add ellipsis if truncated
    if start > 0:
        excerpt = "..." + excerpt
    if end < len(text):
        excerpt = excerpt + "..."
    
    return excerpt


def _infer_severity(text: str, primary_drug: str = None, interacting_drug: str = None) -> str:
    """Infer interaction severity from FDA label text using keywords and context.
    
    Args:
        text: The FDA label text containing interaction information
        primary_drug: The primary drug (optional, used for context-aware classification)
        interacting_drug: The interacting drug (optional)
    
    Returns:
        Severity level: "HIGH", "MODERATE", or "LOW"
    """
    text_lower = text.lower()
    
    # High severity keywords - explicit danger
    high_keywords = [
        "contraindicated", "avoid", "do not use", "serious", "severe",
        "fatal", "life-threatening", "black box", "boxed warning",
        "significantly increase", "substantially increase"
    ]
    
    # Special case: Anticoagulants + bleeding risk = HIGH severity
    # This catches Warfarin + Aspirin, Warfarin + NSAIDs, etc.
    anticoagulants = ["warfarin", "heparin", "apixaban", "rivaroxaban", "dabigatran", "edoxaban"]
    bleeding_indicators = [
        "increase the risk of bleeding",
        "increase bleeding risk", 
        "bleeding risk is increased",
        "increased risk of bleeding",
        "can increase the risk of bleeding"
    ]
    
    if primary_drug and primary_drug.lower() in anticoagulants:
        if any(indicator in text_lower for indicator in bleeding_indicators):
            return "HIGH"
    
    if interacting_drug and interacting_drug.lower() in anticoagulants:
        if any(indicator in text_lower for indicator in bleeding_indicators):
            return "HIGH"
    
    # CYP3A4 interactions with statins or certain drugs = HIGH
    if "cyp3a4" in text_lower:
        if any(word in text_lower for word in ["myopathy", "rhabdomyolysis", "statin"]):
            return "HIGH"
    
    # Moderate severity keywords
    moderate_keywords = [
        "caution", "monitor", "may increase", "may decrease", "adjust dose",
        "use with caution", "careful monitoring", "consider", "be aware"
    ]
    
    # Check for HIGH keywords first
    if any(keyword in text_lower for keyword in high_keywords):
        return "HIGH"
    
    # Then check for MODERATE
    if any(keyword in text_lower for keyword in moderate_keywords):
        return "MODERATE"
    
    # Default to LOW if no severity indicators found
    return "LOW"


def _check_local_database(drug1: str, drug2: str, openfda_error: str = None) -> dict:
    """Fallback to local JSON database when OpenFDA is unavailable."""
    data_dir = Path(__file__).parent.parent / "data"
    db_path = data_dir / "drug_interactions.json"
    
    if not db_path.exists():
        return {
            "status": "error",
            "error": "OpenFDA unavailable and local database not found",
            "openfda_error": openfda_error,
        }
    
    try:
        with open(db_path, "r") as f:
            db = json.load(f)
    except Exception as e:
        return {
            "status": "error",
            "error": f"OpenFDA unavailable and failed to load local database: {str(e)}",
            "openfda_error": openfda_error,
        }
    
    interactions = db.get("interactions", {})
    
    # Normalize drug names to lowercase for matching
    drug1_lower = drug1.lower().strip()
    drug2_lower = drug2.lower().strip()
    
    # Check both combinations (drug1|drug2 and drug2|drug1)
    key1 = f"{drug1_lower}|{drug2_lower}"
    key2 = f"{drug2_lower}|{drug1_lower}"
    
    interaction = interactions.get(key1) or interactions.get(key2)
    
    if interaction:
        return {
            "status": "interaction_found",
            "drug1": drug1,
            "drug2": drug2,
            "severity": interaction["severity"],
            "description": interaction["description"],
            "recommendation": interaction["recommendation"],
            "source": "Local Database (OpenFDA unavailable)",
            "openfda_error": openfda_error,
        }
    else:
        return {
            "status": "no_interaction_found",
            "drug1": drug1,
            "drug2": drug2,
            "message": f"No known interaction found between {drug1} and {drug2} in local database.",
            "note": "OpenFDA API unavailable. Local database has limited coverage. Always consult current drug references.",
            "source": "Local Database (OpenFDA unavailable)",
            "openfda_error": openfda_error,
        }


def _truncate(text: str, max_length: int) -> str:
    """Truncate text to max_length, adding ellipsis if needed."""
    if not text or len(text) <= max_length:
        return text
    return text[:max_length] + "... [truncated]"
