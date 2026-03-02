from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional
from urllib.parse import urljoin

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from server.api import openemr_credentials
from server.config import settings
from server.data_layer.base_ehr_provider import BaseEHRProvider
from server.models.tool_models import (
    ClinicalHistoryResult,
    DraftNoteResult,
    DrugInteractionResult,
    Encounter,
    InteractionSeverity,
    LabResult,
    LabResultsResult,
    Medication,
    NoteStatus,
    PatientMatch,
    PreventiveCareGap,
    PreventiveCareResult,
    SearchPatientResult,
    Vitals,
)


class OpenEMRProvider(BaseEHRProvider):
    """OpenEMR REST API provider implementation.
    
    Connects to a live OpenEMR instance using OAuth2 client credentials
    for server-to-server authentication. Implements all BaseEHRProvider
    methods using the OpenEMR Standard REST API.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        site: str = "default",
    ):
        """Initialize OpenEMR provider with API credentials.

        Args:
            base_url: OpenEMR base URL (e.g., "https://146-190-221-220.sslip.io")
            client_id: OAuth2 client ID from OpenEMR
            client_secret: OAuth2 client secret from OpenEMR
            site: OpenEMR site name (default: "default")

        Username and password are read from the in-memory credential store
        (populated when the admin logs in) at authentication time.
        """
        self.base_url = (base_url or settings.openemr_base_url).rstrip("/")
        self.client_id = client_id or settings.openemr_client_id
        self.client_secret = client_secret or settings.openemr_client_secret
        self.site = site
        self._token: Optional[str] = None
        self._token_expiry: Optional[datetime] = None
        
        # Create session with retry logic
        self.session = requests.Session()
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        
        # Disable SSL verification for development (REMOVE IN PRODUCTION!)
        self.session.verify = False
        
    # ── Authentication ────────────────────────────────────────────────────────
    
    def _authenticate(self) -> str:
        """Obtain OAuth2 access token using password grant.

        OpenEMR with user-role clients requires password grant, not client credentials.
        Credentials are read from the in-memory store (set when admin logs in).

        Returns:
            Access token string

        Raises:
            Exception: If authentication fails or admin hasn't logged in yet
        """
        username, password = openemr_credentials.get()
        if not username or not password:
            raise Exception(
                "OpenEMR credentials are not available. "
                "An admin must log in first to provide OpenEMR credentials."
            )
        try:
            auth_data = {
                "grant_type": "password",
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "username": username,
                "password": password,
                "user_role": "users",
                "scope": "api:fhir api:oemr user/Patient.read user/Observation.read user/AllergyIntolerance.read user/MedicationRequest.read user/Encounter.read user/Condition.read user/DocumentReference.read user/DiagnosticReport.read user/soap_note.crus user/vital.crus user/encounter.crus user/patient.crus",
            }

            response = self.session.post(
                f"{self.base_url}/oauth2/{self.site}/token",
                data=auth_data,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=10,
            )
            response.raise_for_status()
            data = response.json()
            self._token = data["access_token"]
            expires_in = data.get("expires_in", 3600)
            self._token_expiry = datetime.now().timestamp() + expires_in
            return self._token
        except Exception as e:
            error_detail = ""
            if hasattr(e, 'response') and e.response is not None:
                try:
                    error_detail = f" Response: {e.response.text}"
                except:
                    pass
            raise Exception(f"OpenEMR authentication failed: {str(e)}{error_detail}")
    
    def _get_headers(self) -> dict:
        """Get authorization headers with valid token.
        
        Automatically refreshes token if expired.
        
        Returns:
            Dictionary with Authorization header
        """
        # Refresh token if expired or missing
        if (
            not self._token
            or not self._token_expiry
            or datetime.now().timestamp() >= self._token_expiry
        ):
            self._authenticate()
        
        return {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
    
    def _api_url(self, path: str) -> str:
        """Construct full FHIR API URL.

        Args:
            path: FHIR endpoint path (e.g., "/Patient")

        Returns:
            Full URL string
        """
        base_api = f"{self.base_url}/apis/{self.site}/fhir"
        return urljoin(base_api + "/", path.lstrip("/"))

    def _std_api_url(self, path: str) -> str:
        """Construct full Standard (non-FHIR) REST API URL.

        Args:
            path: Standard API endpoint path (e.g., "/patient/{puuid}/encounter/{euuid}/soap_note")

        Returns:
            Full URL string
        """
        base_api = f"{self.base_url}/apis/{self.site}/api"
        return urljoin(base_api + "/", path.lstrip("/"))
    
    # ── Internal helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _extract_vital_from_observation(obs: dict, vitals_data: dict) -> None:
        """Extract a single vital sign value from a FHIR Observation or component.

        Handles both top-level observations and BP components. Converts
        weight from pounds to kilograms when unit is ``lb_av``.

        Args:
            obs: A FHIR Observation resource or a component dict with code + valueQuantity
            vitals_data: Dict to populate with extracted vital sign values
        """
        coding = obs.get("code", {}).get("coding", [])
        if not coding:
            return
        loinc_code = coding[0].get("code", "")
        value_qty = obs.get("valueQuantity", {})
        value = value_qty.get("value")
        unit = value_qty.get("unit", "")
        if value is None:
            return

        if loinc_code in ("8480-6", "96608-5"):  # Systolic BP (single or mean)
            vitals_data.setdefault("bp_systolic", int(value))
        elif loinc_code in ("8462-4", "96609-3"):  # Diastolic BP (single or mean)
            vitals_data.setdefault("bp_diastolic", int(value))
        elif loinc_code in ("8867-4", "8889-8"):  # Heart rate
            vitals_data["hr"] = int(value)
        elif loinc_code in ("29463-7", "3141-9"):  # Weight
            # Convert pounds to kg if needed
            if unit in ("lb_av", "[lb_av]", "lbs", "lb"):
                vitals_data["weight_kg"] = round(float(value) * 0.453592, 1)
            else:
                vitals_data["weight_kg"] = float(value)
        elif loinc_code == "8310-5":  # Temperature
            vitals_data["temperature_f"] = float(value)
        elif loinc_code == "8302-2":  # Height
            vitals_data["height_in"] = float(value)
        elif loinc_code in ("2708-6", "59408-5"):  # O2 Saturation
            vitals_data["o2_saturation"] = int(value)
        elif loinc_code == "9279-1":  # Respiratory rate
            vitals_data["respiratory_rate"] = int(value)
        elif loinc_code == "19935-6":  # Peak flow
            vitals_data["peak_flow"] = int(value)
        elif loinc_code == "39156-5":  # BMI
            vitals_data["bmi"] = round(float(value), 1)

    @staticmethod
    def _parse_soap_sections(text: str) -> dict:
        """Parse SOAP sections from a clinical document text.

        Looks for headers like ``Subjective:``, ``S:``, ``Objective:``, ``O:``,
        etc. and extracts the content that follows each header until the next
        section or end of text.

        Args:
            text: Raw clinical note text

        Returns:
            Dict with keys ``subjective``, ``objective``, ``assessment``, ``plan``
            (values are ``None`` when not found).
        """
        import re

        result: dict = {"subjective": None, "objective": None, "assessment": None, "plan": None}
        section_map = {
            r"(?:subjective|S)\s*:": "subjective",
            r"(?:objective|O)\s*:": "objective",
            r"(?:assessment|A)\s*:": "assessment",
            r"(?:plan|P)\s*:": "plan",
        }
        # Find all section starts
        markers: list = []
        for pattern, key in section_map.items():
            for m in re.finditer(pattern, text, re.IGNORECASE):
                markers.append((m.start(), m.end(), key))
        markers.sort(key=lambda x: x[0])

        for i, (start, end, key) in enumerate(markers):
            next_start = markers[i + 1][0] if i + 1 < len(markers) else len(text)
            content = text[end:next_start].strip()
            if content:
                result[key] = content
        return result

    # ── Tool implementations ──────────────────────────────────────────────────

    def search_patient(self, name: str, dob: Optional[str] = None) -> SearchPatientResult:
        """Search for patient by name and optional DOB using FHIR API.

        OpenEMR FHIR API endpoint: GET /apis/default/fhir/Patient
        Query params: name (Family,Given format), birthdate
        
        Args:
            name: Patient's full name (e.g., "Lisa Martinez" or "Sarah Johnson")
            dob: Optional date of birth in YYYY-MM-DD format
            
        Returns:
            SearchPatientResult with status and matches
        """
        try:
            # Parse name into components for FHIR search
            # OpenEMR's FHIR API requires "Family,Given" format or separate params
            name_parts = name.strip().split(None, 1)  # Split on first whitespace
            
            if len(name_parts) == 2:
                # Assume "Given Family" format (e.g., "Sarah Johnson")
                given_name = name_parts[0]
                family_name = name_parts[1]
                # Use FHIR "Family,Given" format
                fhir_name = f"{family_name},{given_name}"
            else:
                # Single name - search as-is (will match family or given)
                fhir_name = name.strip()
            
            # Build FHIR query parameters
            params = {"name": fhir_name}
            if dob:
                params["birthdate"] = dob
            
            # Call OpenEMR FHIR API
            response = self.session.get(
                self._api_url("/Patient"),
                headers=self._get_headers(),
                params=params,
                timeout=10,
            )
            response.raise_for_status()
            
            # Parse FHIR Bundle response
            bundle = response.json()
            
            if bundle.get("resourceType") != "Bundle":
                return SearchPatientResult(
                    status="not_found",
                    error="Invalid FHIR response format",
                )
            
            entries = bundle.get("entry", [])
            
            if not entries:
                return SearchPatientResult(
                    status="not_found",
                    error=f"No patient found matching name '{name}'. Verify spelling or provide DOB.",
                )
            
            # Convert FHIR Patient resources to PatientMatch objects
            matches = []
            for entry in entries:
                patient = entry.get("resource", {})
                if patient.get("resourceType") != "Patient":
                    continue
                
                # Extract patient name from FHIR format
                patient_name = ""
                names = patient.get("name", [])
                if names:
                    name_obj = names[0]
                    given = " ".join(name_obj.get("given", []))
                    family = name_obj.get("family", "")
                    patient_name = f"{given} {family}".strip()
                
                # Extract DOB
                patient_dob = patient.get("birthDate", "")
                
                # Get patient ID
                patient_id = patient.get("id", "")
                
                matches.append(
                    PatientMatch(
                        patient_id=patient_id,
                        name=patient_name,
                        dob=patient_dob,
                        confidence=1.0 if dob and patient_dob == dob else 0.8,
                    )
                )
            
            # Single exact match with DOB
            if len(matches) == 1 and dob:
                return SearchPatientResult(
                    status="found_single",
                    patient_id=matches[0].patient_id,
                    matches=matches,
                )
            
            # Single match without DOB
            if len(matches) == 1:
                return SearchPatientResult(
                    status="found_single",
                    patient_id=matches[0].patient_id,
                    matches=matches,
                )
            
            # Multiple matches - need DOB disambiguation
            return SearchPatientResult(status="found_multiple", matches=matches)
            
        except Exception as e:
            return SearchPatientResult(
                status="not_found",
                error=f"OpenEMR search failed: {str(e)}",
            )
    
    def get_clinical_history(self, patient_id: str) -> ClinicalHistoryResult:
        """Get full clinical history for a patient using FHIR API.
        
        OpenEMR FHIR API endpoints:
        - GET /apis/default/fhir/Patient/{id}
        - GET /apis/default/fhir/AllergyIntolerance?patient={id}
        - GET /apis/default/fhir/MedicationRequest?patient={id}
        - GET /apis/default/fhir/Encounter?patient={id}
        
        Args:
            patient_id: Patient ID from OpenEMR FHIR
            
        Returns:
            ClinicalHistoryResult with full patient data
        """
        try:
            # Get patient demographics
            response = self.session.get(
                self._api_url(f"/Patient/{patient_id}"),
                headers=self._get_headers(),
                timeout=10,
            )
            response.raise_for_status()
            patient = response.json()
            
            if patient.get("resourceType") != "Patient":
                return ClinicalHistoryResult(
                    patient_id=patient_id,
                    name="",
                    allergies=[],
                    active_medications=[],
                    encounters=[],
                    error=f"Patient ID '{patient_id}' not found.",
                )
            
            # Extract patient name
            patient_name = ""
            names = patient.get("name", [])
            if names:
                name_obj = names[0]
                given = " ".join(name_obj.get("given", []))
                family = name_obj.get("family", "")
                patient_name = f"{given} {family}".strip()
            
            # Get allergies
            allergies_response = self.session.get(
                self._api_url(f"/AllergyIntolerance"),
                headers=self._get_headers(),
                params={"patient": patient_id},
                timeout=10,
            )
            allergies_data = []
            if allergies_response.ok:
                allergy_bundle = allergies_response.json()
                for entry in allergy_bundle.get("entry", []):
                    allergy = entry.get("resource", {})
                    if allergy.get("resourceType") == "AllergyIntolerance":
                        # Extract allergen name - try multiple FHIR fields
                        text = ""
                        
                        # Try text.div first (OpenEMR stores allergen here in HTML)
                        text_obj = allergy.get("text", {})
                        div_html = text_obj.get("div", "")
                        if div_html:
                            # Extract text from HTML div (simple approach)
                            import re
                            match = re.search(r'>([^<]+)<', div_html)
                            if match:
                                text = match.group(1).strip()
                        
                        # Try code.text
                        if not text or text.lower() == "unknown":
                            code = allergy.get("code", {})
                            text = code.get("text", "")
                        
                        # Try coding array display
                        if not text or text.lower() == "unknown":
                            code = allergy.get("code", {})
                            codings = code.get("coding", [])
                            if codings:
                                for coding in codings:
                                    display = coding.get("display", "")
                                    if display and display.lower() != "unknown":
                                        text = display
                                        break
                        
                        # Only append if we found a valid allergen name
                        if text and text.lower() != "unknown" and text.strip():
                            allergies_data.append(text)
            
            # Get medications
            meds_response = self.session.get(
                self._api_url(f"/MedicationRequest"),
                headers=self._get_headers(),
                params={"patient": patient_id, "status": "active"},
                timeout=10,
            )
            medications = []
            if meds_response.ok:
                med_bundle = meds_response.json()
                for entry in med_bundle.get("entry", []):
                    med_req = entry.get("resource", {})
                    if med_req.get("resourceType") == "MedicationRequest":
                        # Extract medication name
                        med_code = med_req.get("medicationCodeableConcept", {})
                        med_name = med_code.get("text", "")
                        if not med_name and "coding" in med_code:
                            med_name = med_code["coding"][0].get("display", "Unknown")
                        
                        # Extract dosage
                        dose_mg = 0
                        frequency = "daily"
                        dosage_instructions = med_req.get("dosageInstruction", [])
                        if dosage_instructions:
                            dose_inst = dosage_instructions[0]
                            dose_and_rate = dose_inst.get("doseAndRate", [])
                            if dose_and_rate:
                                dose_qty = dose_and_rate[0].get("doseQuantity", {})
                                dose_value = dose_qty.get("value", 0)
                                dose_mg = int(dose_value) if dose_value else 0
                            
                            timing = dose_inst.get("timing", {})
                            repeat = timing.get("repeat", {})
                            period = repeat.get("period", 1)
                            period_unit = repeat.get("periodUnit", "d")
                            if period == 1 and period_unit == "d":
                                frequency = "daily"
                            elif period_unit == "d":
                                frequency = f"every {period} days"
                        
                        if med_name:
                            medications.append(
                                Medication(
                                    name=med_name,
                                    dose_mg=dose_mg,
                                    frequency=frequency,
                                )
                            )
            
            # Get medical problems/conditions
            conditions_response = self.session.get(
                self._api_url(f"/Condition"),
                headers=self._get_headers(),
                params={"patient": patient_id},
                timeout=10,
            )
            medical_problems = []
            if conditions_response.ok:
                condition_bundle = conditions_response.json()
                for entry in condition_bundle.get("entry", []):
                    condition = entry.get("resource", {})
                    if condition.get("resourceType") == "Condition":
                        # Extract condition name
                        code = condition.get("code", {})
                        text = code.get("text", "")
                        if not text and "coding" in code:
                            text = code["coding"][0].get("display", "Unknown")
                        if text:
                            medical_problems.append(text)
            
            # Get encounters
            _vitals_by_encounter: dict[str, list] = {}  # Populated lazily on first encounter
            encounters_response = self.session.get(
                self._api_url(f"/Encounter"),
                headers=self._get_headers(),
                params={"patient": patient_id},
                timeout=10,
            )
            encounters = []

            # Build UUID→numeric ID mapping for Standard API SOAP access.
            # Standard API uses numeric pid/eid, FHIR uses UUIDs.
            _enc_uuid_to_numeric: dict[str, tuple[int, int]] = {}
            try:
                std_enc_resp = self.session.get(
                    self._std_api_url(f"/patient/{patient_id}/encounter"),
                    headers=self._get_headers(),
                    timeout=10,
                )
                if std_enc_resp.ok:
                    std_enc_data = std_enc_resp.json()
                    enc_list = std_enc_data.get("data", std_enc_data) if isinstance(std_enc_data, dict) else std_enc_data
                    if isinstance(enc_list, list):
                        for se in enc_list:
                            euuid = se.get("euuid", "")
                            eid = se.get("eid")
                            pid = se.get("pid")
                            if euuid and eid and pid:
                                _enc_uuid_to_numeric[euuid] = (pid, eid)
            except Exception:
                pass

            if encounters_response.ok:
                enc_bundle = encounters_response.json()
                for entry in enc_bundle.get("entry", []):
                    enc = entry.get("resource", {})
                    if enc.get("resourceType") == "Encounter":
                        encounter_id = enc.get("id", "")
                        period = enc.get("period", {})
                        date = period.get("start", "")[:10]  # Get just the date part

                        # Extract encounter type
                        type_coding = enc.get("type", [])
                        enc_type = "Office Visit"
                        if type_coding:
                            type_code = type_coding[0].get("coding", [])
                            if type_code:
                                enc_type = type_code[0].get("display", "Office Visit")

                        # Get diagnoses
                        diagnoses = []
                        diagnosis_list = enc.get("diagnosis", [])
                        for diag in diagnosis_list:
                            condition_ref = diag.get("condition", {}).get("display", "")
                            if condition_ref:
                                diagnoses.append(condition_ref)

                        # Get vitals for this encounter via FHIR Observations
                        vitals = None
                        if encounter_id not in _vitals_by_encounter:
                            try:
                                vitals_response = self.session.get(
                                    self._api_url("/Observation"),
                                    headers=self._get_headers(),
                                    params={"patient": patient_id, "category": "vital-signs"},
                                    timeout=10,
                                )
                                if vitals_response.ok:
                                    vitals_bundle = vitals_response.json()
                                    for v_entry in vitals_bundle.get("entry", []):
                                        obs = v_entry.get("resource", {})
                                        enc_ref = obs.get("encounter", {}).get("reference", "")
                                        obs_enc_id = enc_ref.split("/")[-1] if "/" in enc_ref else enc_ref
                                        _vitals_by_encounter.setdefault(obs_enc_id, []).append(obs)
                            except Exception:
                                pass

                        enc_observations = _vitals_by_encounter.get(encounter_id, [])
                        if enc_observations:
                            vitals_data: dict = {}
                            for obs in enc_observations:
                                self._extract_vital_from_observation(obs, vitals_data)
                                for comp in obs.get("component", []):
                                    self._extract_vital_from_observation(comp, vitals_data)
                            if vitals_data:
                                vitals = Vitals(**vitals_data)

                        # Get SOAP notes via Standard REST API (uses numeric pid/eid)
                        soap_s = None
                        soap_o = None
                        soap_a = None
                        soap_p = None
                        numeric_ids = _enc_uuid_to_numeric.get(encounter_id)
                        if numeric_ids:
                            pid_num, eid_num = numeric_ids
                            try:
                                soap_response = self.session.get(
                                    self._std_api_url(f"/patient/{pid_num}/encounter/{eid_num}/soap_note"),
                                    headers=self._get_headers(),
                                    timeout=5,
                                )
                                if soap_response.ok:
                                    soap_data = soap_response.json()
                                    notes_list = soap_data if isinstance(soap_data, list) else soap_data.get("data", [])
                                    if notes_list:
                                        latest_note = notes_list[-1] if isinstance(notes_list, list) else notes_list
                                        soap_s = latest_note.get("subjective") or None
                                        soap_o = latest_note.get("objective") or None
                                        soap_a = latest_note.get("assessment") or None
                                        soap_p = latest_note.get("plan") or None
                            except Exception:
                                pass

                        # Build combined notes string from SOAP sections
                        notes_parts = []
                        if soap_s:
                            notes_parts.append(f"S: {soap_s}")
                        if soap_o:
                            notes_parts.append(f"O: {soap_o}")
                        if soap_a:
                            notes_parts.append(f"A: {soap_a}")
                        if soap_p:
                            notes_parts.append(f"P: {soap_p}")
                        combined_notes = "\n".join(notes_parts) if notes_parts else None

                        encounters.append(
                            Encounter(
                                encounter_id=encounter_id,
                                date=date,
                                type=enc_type,
                                diagnoses=diagnoses,
                                vitals=vitals,
                                notes=combined_notes,
                                soap_subjective=soap_s,
                                soap_objective=soap_o,
                                soap_assessment=soap_a,
                                soap_plan=soap_p,
                            )
                        )
            
            return ClinicalHistoryResult(
                patient_id=patient_id,
                name=patient_name,
                allergies=allergies_data,
                active_medications=medications,
                medical_problems=medical_problems,
                encounters=encounters,
            )
            
        except Exception as e:
            return ClinicalHistoryResult(
                patient_id=patient_id,
                name="",
                allergies=[],
                active_medications=[],
                medical_problems=[],
                encounters=[],
                error=f"OpenEMR clinical history fetch failed: {str(e)}",
            )
    
    def check_drug_interactions(
        self, patient_id: str, new_drug: str
    ) -> DrugInteractionResult:
        """Check drug interactions against patient's medications and allergies.
        
        Note: This is a simplified implementation. For production, integrate
        with external drug interaction APIs like RxNorm, First Databank, etc.
        OpenEMR does not provide built-in interaction checking via API.
        
        Args:
            patient_id: Patient UUID
            new_drug: Name of new medication to check
            
        Returns:
            DrugInteractionResult with severity and recommendations
        """
        try:
            # Get patient's current medications and allergies
            history = self.get_clinical_history(patient_id)
            
            if history.error:
                return DrugInteractionResult(
                    patient_id=patient_id,
                    new_drug=new_drug,
                    interacting_medications=[],
                    severity=InteractionSeverity.NONE,
                    error=history.error,
                )
            
            # Simple allergy check (cross-reactivity)
            new_drug_lower = new_drug.lower().strip()
            interacting: list[str] = []
            
            # Check for allergy matches (simple substring match)
            for allergy in history.allergies:
                if allergy.lower() in new_drug_lower or new_drug_lower in allergy.lower():
                    interacting.append(f"{allergy} (ALLERGY)")
            
            # If allergies found, HIGH severity
            if interacting:
                return DrugInteractionResult(
                    patient_id=patient_id,
                    new_drug=new_drug,
                    interacting_medications=interacting,
                    severity=InteractionSeverity.HIGH,
                    description=f"Patient has documented allergy to {interacting[0].replace(' (ALLERGY)', '')}",
                    recommendation="DO NOT PRESCRIBE. Consider alternative medication class.",
                )
            
            # For production: integrate with external drug interaction API
            # For now, return NONE (no interactions detected)
            return DrugInteractionResult(
                patient_id=patient_id,
                new_drug=new_drug,
                interacting_medications=[],
                severity=InteractionSeverity.NONE,
                description="No known interactions detected. Note: Full interaction checking requires external drug database.",
            )
            
        except Exception as e:
            return DrugInteractionResult(
                patient_id=patient_id,
                new_drug=new_drug,
                interacting_medications=[],
                severity=InteractionSeverity.NONE,
                error=f"Interaction check failed: {str(e)}",
            )
    
    def draft_clinical_note(
        self, patient_id: str, encounter_id: str, note_text: str
    ) -> DraftNoteResult:
        """Draft a clinical note (SOAP note) for an encounter.
        
        OpenEMR Standard API endpoint: POST /api/patient/{uuid}/soap_note
        
        Args:
            patient_id: Patient UUID
            encounter_id: Encounter UUID
            note_text: Clinical note text
            
        Returns:
            DraftNoteResult with note ID and status
        """
        try:
            # Note: OpenEMR SOAP note structure is specific
            # For now, we'll create a simple note entry
            note_id = f"NOTE-{uuid.uuid4().hex[:8].upper()}"
            created_at = datetime.utcnow().isoformat()
            
            # In production, you would POST to OpenEMR's soap note endpoint
            # For now, return a draft result without actually writing to OpenEMR
            # This prevents accidental data writes during development
            
            return DraftNoteResult(
                note_id=note_id,
                patient_id=patient_id,
                encounter_id=encounter_id,
                note_text=note_text,
                status=NoteStatus.DRAFT,
                created_at=created_at,
            )
            
        except Exception as e:
            return DraftNoteResult(
                note_id="",
                patient_id=patient_id,
                encounter_id=encounter_id,
                note_text="",
                created_at="",
                error=f"Draft note creation failed: {str(e)}",
            )
    
    def get_lab_results(self, patient_id: str) -> LabResultsResult:
        """Get laboratory results for a patient.

        Strategy:
        1. Try SOAP note Objective sections via Standard REST API (preferred —
           lab results are documented in SOAP "O" in this OpenEMR instance).
        2. If Standard API is unavailable (403 / permissions), fall back to
           FHIR ``/Observation?category=laboratory``.

        Args:
            patient_id: Patient ID from OpenEMR FHIR

        Returns:
            LabResultsResult with list of lab results
        """
        try:
            results: list[LabResult] = []

            # ── Strategy 1: SOAP note Objective sections via Standard REST API ──
            # Standard API uses numeric pid/eid, so we fetch encounter list
            # from the Standard API to get the mapping.
            soap_available = False
            try:
                std_enc_resp = self.session.get(
                    self._std_api_url(f"/patient/{patient_id}/encounter"),
                    headers=self._get_headers(),
                    timeout=10,
                )
                if std_enc_resp.ok:
                    std_enc_data = std_enc_resp.json()
                    enc_list = std_enc_data.get("data", std_enc_data) if isinstance(std_enc_data, dict) else std_enc_data
                    if isinstance(enc_list, list):
                        for se in enc_list:
                            pid_num = se.get("pid")
                            eid_num = se.get("eid")
                            enc_date = (se.get("date") or "")[:10]
                            if not pid_num or not eid_num:
                                continue
                            try:
                                soap_response = self.session.get(
                                    self._std_api_url(f"/patient/{pid_num}/encounter/{eid_num}/soap_note"),
                                    headers=self._get_headers(),
                                    timeout=5,
                                )
                                if soap_response.status_code == 403:
                                    break
                                if not soap_response.ok:
                                    continue

                                soap_available = True
                                soap_data = soap_response.json()
                                notes_list = soap_data if isinstance(soap_data, list) else soap_data.get("data", [])
                                for note in (notes_list if isinstance(notes_list, list) else [notes_list]):
                                    objective = note.get("objective", "")
                                    if objective:
                                        results.extend(self._parse_labs_from_objective(objective, enc_date))
                            except Exception:
                                continue
            except Exception:
                pass

            if results or soap_available:
                return LabResultsResult(patient_id=patient_id, results=results)

            # ── Strategy 1b: FHIR DocumentReference SOAP "O" sections ────────
            try:
                docref_response = self.session.get(
                    self._api_url(f"/DocumentReference?patient={patient_id}"),
                    headers=self._get_headers(),
                    timeout=10,
                )
                if docref_response.ok:
                    docref_bundle = docref_response.json()
                    for dr_entry in docref_bundle.get("entry", []):
                        dr = dr_entry.get("resource", {})
                        dr_date = dr.get("date", "")[:10]
                        for content_item in dr.get("content", []):
                            attachment = content_item.get("attachment", {})
                            text = None
                            if attachment.get("contentType") == "text/plain" and attachment.get("data"):
                                import base64
                                text = base64.b64decode(attachment["data"]).decode("utf-8", errors="replace")
                            elif attachment.get("url"):
                                doc_resp = self.session.get(
                                    attachment["url"],
                                    headers=self._get_headers(),
                                    timeout=5,
                                )
                                if doc_resp.ok:
                                    text = doc_resp.text
                            if text:
                                parsed = self._parse_soap_sections(text)
                                objective = parsed.get("objective")
                                if objective:
                                    results.extend(self._parse_labs_from_objective(objective, dr_date))
                    if results:
                        return LabResultsResult(patient_id=patient_id, results=results)
            except Exception:
                pass

            # ── Strategy 2: FHIR laboratory Observations (fallback) ──────────
            response = self.session.get(
                self._api_url("/Observation"),
                headers=self._get_headers(),
                params={"patient": patient_id, "category": "laboratory"},
                timeout=10,
            )
            response.raise_for_status()

            bundle = response.json()
            if bundle.get("resourceType") != "Bundle":
                return LabResultsResult(patient_id=patient_id, results=[])

            for entry in bundle.get("entry", []):
                obs = entry.get("resource", {})
                if obs.get("resourceType") != "Observation":
                    continue

                code_obj = obs.get("code", {})
                test_name = code_obj.get("text", "")
                loinc_code = None
                codings = code_obj.get("coding", [])
                if codings:
                    if not test_name:
                        test_name = codings[0].get("display", "Unknown Test")
                    loinc_code = codings[0].get("code")

                value = ""
                unit = None
                value_qty = obs.get("valueQuantity", {})
                if value_qty:
                    value = str(value_qty.get("value", ""))
                    unit = value_qty.get("unit") or value_qty.get("code")
                elif obs.get("valueString"):
                    value = obs["valueString"]
                elif obs.get("valueCodeableConcept"):
                    vc = obs["valueCodeableConcept"]
                    value = vc.get("text", "")
                    if not value and vc.get("coding"):
                        value = vc["coding"][0].get("display", "")

                reference_range = None
                ref_ranges = obs.get("referenceRange", [])
                if ref_ranges:
                    rr = ref_ranges[0]
                    low = rr.get("low", {}).get("value")
                    high = rr.get("high", {}).get("value")
                    if low is not None and high is not None:
                        rr_unit = rr.get("low", {}).get("unit", "")
                        reference_range = f"{low}-{high} {rr_unit}".strip()
                    elif rr.get("text"):
                        reference_range = rr["text"]

                date_str = obs.get("effectiveDateTime", "")[:10]
                if not date_str:
                    issued = obs.get("issued", "")
                    date_str = issued[:10] if issued else ""

                status = obs.get("status")

                if test_name and value:
                    results.append(
                        LabResult(
                            test_name=test_name,
                            value=value,
                            unit=unit,
                            reference_range=reference_range,
                            date=date_str,
                            loinc_code=loinc_code,
                            status=status,
                        )
                    )

            return LabResultsResult(patient_id=patient_id, results=results)

        except Exception as e:
            return LabResultsResult(
                patient_id=patient_id,
                results=[],
                error=f"OpenEMR lab results fetch failed: {str(e)}",
            )

    @staticmethod
    def _parse_labs_from_objective(objective_text: str, encounter_date: str) -> list[LabResult]:
        """Parse lab/result data from a SOAP Objective section.

        Handles common patterns like:
          - "LDL 145 (High)"
          - "HbA1c: 5.6% (Normal)"
          - "WBC: 11.5"
          - "FEV1/FVC ratio slightly reduced at 68%"
          - "Hemoglobin: 11.2 g/dL"
          - "Rapid Flu/COVID: Negative"
          - "X-Ray Right Ankle: No fracture identified"

        Args:
            objective_text: The text content of the SOAP "O" section
            encounter_date: Date of the encounter (YYYY-MM-DD)

        Returns:
            List of LabResult objects extracted from the text
        """
        import re

        results: list[LabResult] = []
        if not objective_text:
            return results

        # Known lab/result patterns: "TestName: value unit" or "TestName value (qualifier)"
        # Split on periods or newlines for individual statements
        lines = re.split(r'[.\n]+', objective_text)

        # Specific lab patterns checked first; broader patterns (Urinalysis,
        # Spirometry) are only added when they provide info beyond the specific matches.
        lab_patterns = [
            (r'(?:LDL|LDL Cholesterol)[:\s]+(\d+[\.\d]*)\s*(?:mg/dL)?(?:\s*\((\w+)\))?', 'LDL Cholesterol', 'mg/dL'),
            (r'(?:HDL|HDL Cholesterol)[:\s]+(\d+[\.\d]*)\s*(?:mg/dL)?(?:\s*\((\w+)\))?', 'HDL Cholesterol', 'mg/dL'),
            (r'Triglycerides[:\s]+(\d+[\.\d]*)\s*(?:mg/dL)?', 'Triglycerides', 'mg/dL'),
            (r'(?:HbA1c|A1c|Hemoglobin A1c)[:\s]+(\d+[\.\d]*)%?\s*(?:\((\w+)\))?', 'HbA1c', '%'),
            (r'TSH[:\s]+(\d+[\.\d]*)\s*(?:mIU/L)?(?:\s*\((\w+)\))?', 'TSH', 'mIU/L'),
            (r'WBC[:\s]+(\d+[\.\d]*)\s*(?:\(([^)]+)\))?', 'WBC', 'x10^3/uL'),
            (r'(?<!\bA1c[\s:])Hemoglobin[:\s]+(\d+[\.\d]*)\s*(?:g/dL)?', 'Hemoglobin', 'g/dL'),
            (r'FEV1/FVC[:\s]*(?:ratio)?[:\s]*(?:slightly reduced at |reduced at |at )?(\d+[\.\d]*)%?', 'FEV1/FVC Ratio', '%'),
            (r'Rapid Flu/COVID[:\s]+(\w+)', 'Rapid Flu/COVID', None),
            (r'X-Ray[^:]*[:\s]+(.+?)(?:\.\s|$)', 'X-Ray', None),
        ]

        full_text = objective_text
        seen_names: set[str] = set()

        for pattern, test_name, unit in lab_patterns:
            match = re.search(pattern, full_text, re.IGNORECASE)
            if match:
                value = match.group(1).strip().rstrip(".")
                qualifier = match.group(2).strip() if match.lastindex and match.lastindex >= 2 and match.group(2) else None
                if qualifier:
                    value = f"{value} ({qualifier})"

                results.append(
                    LabResult(
                        test_name=test_name,
                        value=value,
                        unit=unit,
                        reference_range=None,
                        date=encounter_date,
                        loinc_code=None,
                        status="final",
                    )
                )
                seen_names.add(test_name)

        # Broader patterns — only add if no specific sub-tests already captured
        urinalysis_match = re.search(r'Urinalysis[:\s]+(.+?)(?:\.\s|$)', full_text, re.IGNORECASE)
        if urinalysis_match and "Glucose (Urine)" not in seen_names:
            results.append(LabResult(test_name="Urinalysis", value=urinalysis_match.group(1).strip().rstrip("."), unit=None, reference_range=None, date=encounter_date, loinc_code=None, status="final"))

        return results

    def analyze_preventive_care_gaps(self, patient_id: str) -> PreventiveCareResult:
        """Analyze preventive care gaps based on patient demographics.
        
        Note: This requires custom logic based on clinical guidelines.
        OpenEMR does not provide built-in gap analysis via API.
        
        Args:
            patient_id: Patient UUID
            
        Returns:
            PreventiveCareResult with identified gaps
        """
        try:
            # Get patient demographics
            response = self.session.get(
                self._api_url(f"/patient/{patient_id}"),
                headers=self._get_headers(),
                timeout=10,
            )
            response.raise_for_status()
            patient_data = response.json().get("data", {})
            
            if not patient_data:
                return PreventiveCareResult(
                    patient_id=patient_id,
                    patient_age=0,
                    gaps=[],
                    overdue_count=0,
                    error=f"Patient ID '{patient_id}' not found.",
                )
            
            # Calculate age from DOB
            dob_str = patient_data.get("DOB", "")
            if not dob_str:
                return PreventiveCareResult(
                    patient_id=patient_id,
                    patient_age=0,
                    gaps=[],
                    overdue_count=0,
                    error="Patient DOB not available",
                )
            
            from datetime import date
            dob = date.fromisoformat(dob_str)
            today = date.today()
            age = (today - dob).days // 365
            
            # For production: implement comprehensive guideline checking
            # This is a placeholder implementation
            gaps = [
                PreventiveCareGap(
                    screening="general_checkup",
                    display_name="Annual Physical Exam",
                    status="due_soon",
                    source="General Guideline",
                )
            ]
            
            return PreventiveCareResult(
                patient_id=patient_id,
                patient_age=age,
                gaps=gaps,
                overdue_count=0,
            )
            
        except Exception as e:
            return PreventiveCareResult(
                patient_id=patient_id,
                patient_age=0,
                gaps=[],
                overdue_count=0,
                error=f"Preventive care analysis failed: {str(e)}",
            )
