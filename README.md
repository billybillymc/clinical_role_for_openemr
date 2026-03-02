# Clinical Role for OpenEMR

> Open-source, provider-facing AI clinical assistant for OpenEMR — powered by Gemini 2.5 Flash + LangGraph

**Author:** William Gardner McIntyre
**License:** MIT

---

## Overview

Clinical Role is an AI agent that integrates with [OpenEMR](https://www.open-emr.org/) to provide clinical decision support for licensed physicians and nurse practitioners. It retrieves, summarizes, and reasons about patient data from the EHR, checks drug interactions, drafts SOAP notes, finds clinical trials, and more.

The agent is **read-only by default** — it never writes to the EHR without explicit human-in-the-loop approval. Every clinical claim is traced back to source data through a verification layer.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  React Frontend (Vite + TypeScript)                         │
│  Chat interface, tool status badges, draft note approval    │
└────────────────────────┬────────────────────────────────────┘
                         │ HTTP/REST + JWT Auth
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  Python FastAPI Backend                                     │
│                                                             │
│  LangGraph State Machine                                    │
│  ┌─────────┐   ┌───────┐   ┌──────────────┐               │
│  │  Agent   │──▶│ Tools │──▶│ Verification │               │
│  │  Node    │◀──│ Node  │   │    Node      │               │
│  └─────────┘   └───────┘   └──────┬───────┘               │
│       │                           │                         │
│       │              ┌────────────┼────────────┐           │
│       │              ▼            ▼            ▼           │
│       │        Low-Confidence  Compaction  PHI Scrubber    │
│       │            ▼              ▼            ▼           │
│       │           END            END          END          │
│                                                             │
│  14 Clinical Tools  •  SQLite Persistence  •  LangSmith    │
└────────────────────────┬────────────────────────────────────┘
                         │ REST/FHIR + OAuth2
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  OpenEMR Instance                                           │
│  Patient records, encounters, medications, allergies        │
└─────────────────────────────────────────────────────────────┘

External APIs:
  • ClinicalTrials.gov — trial search
  • OpenFDA — drug interactions, dosage, recalls, shortages
  • NLM RxNav — drug interaction details
  • NASA DONKI — space weather / geomagnetic storms
  • EPA AirNow — air quality index
```

### Agent Graph Topology

```
START → agent_node
  → (has tool_calls?) → parallel_tools_node → agent_node  [loop]
  → (no tool_calls)  → verification_node
      → (confidence < 0.6) → low_confidence_node → END  (safe refusal)
      → (turn_count >= 3)  → compaction_node → phi_scrubber_node → END
      → (else)             → phi_scrubber_node → END
```

**Key safety features:**
- Shadow verification node cross-references LLM output against retrieved patient data
- Hallucination detection flags medications/diagnoses not in the patient record
- Domain constraint checking validates dosage mentions
- PHI scrubbing middleware for HIPAA compliance
- Prompt injection detection (42+ patterns blocked at the API layer)
- Off-topic rejection for non-clinical queries

---

## Tools Reference

The agent has **8 core tools** bound directly to the LLM, plus **6 specialty tools** accessed through a router (to stay under Gemini's tool-count ceiling).

### Core Tools

| # | Tool | Description | Data Source | When to Use |
|---|------|-------------|-------------|-------------|
| 1 | `search_patient` | Look up a patient by name and optional date of birth | OpenEMR FHIR Patient API | **Always first** — required before any patient-specific query |
| 2 | `get_clinical_history` | Retrieve full patient chart: demographics, allergies, medications, problems, encounters with SOAP notes, vitals | OpenEMR Clinical API | When provider asks for chart review, medical history, medication list, allergies, or diagnoses |
| 3 | `get_lab_results` | Extract lab/test results from SOAP Objective sections (A1c, lipid panels, CBC, urinalysis, imaging, spirometry) | OpenEMR encounter data | When provider asks specifically about labs or test results |
| 4 | `check_general_drug_interaction` | Check for drug-drug interactions between any two medications using FDA drug label data | OpenFDA Drug Labels API | General interaction questions without patient context (e.g., "Is warfarin safe with aspirin?") |
| 5 | `draft_clinical_note` | Stage a SOAP note as a draft for provider review — never auto-commits to the chart | SQLite draft storage | When provider asks to draft or write a clinical note |
| 6 | `save_memory` | Persist an observation to long-term memory (across sessions) | SQLite | To save important clinical patterns, provider preferences, or observations |
| 7 | `recall_memory` | Retrieve previously saved memories by patient, category, or tag | SQLite | At the start of patient interactions to get context from prior sessions |
| 8 | `use_specialty_tool` | Meta-router that dispatches to the 6 specialty tools below | Routes to specialty tools | When any specialty capability is needed |

### Specialty Tools (via `use_specialty_tool`)

| # | Tool Name | Description | Data Source | Arguments |
|---|-----------|-------------|-------------|-----------|
| 9 | `get_dosage_guidelines` | FDA-approved dosage and prescribing information | OpenFDA Drug Labels | `{"drug_name": "metformin"}` |
| 10 | `analyze_preventive_care` | Check for overdue screenings based on USPSTF guidelines (colonoscopy, mammogram, etc.) | Patient demographics + USPSTF guidelines | `{"patient_id": "12345"}` |
| 11 | `search_clinical_trials` | Find actively recruiting clinical trials from ClinicalTrials.gov | ClinicalTrials.gov API v2 | `{"condition": "lung cancer", "location": "New York", "age": "65"}` |
| 12 | `check_drug_shortage` | Check FDA enforcement actions that may affect drug supply/availability | FDA Drug Shortage API | `{"drug_name": "amoxicillin"}` |
| 13 | `check_drug_recalls` | Check for active FDA drug recall enforcement actions (Class I/II/III) | FDA Enforcement API | `{"drug_name": "metformin"}` |
| 14 | `biosphere_threat_scanner` | Scan space weather (solar flares, geomagnetic storms) and air quality for clinical risk correlations | NASA DONKI + EPA AirNow | `{"zip_code": "90210", "conditions": "asthma,migraine"}` |

---

## Use Cases

### 1. Patient Lookup and Chart Review
A provider needs to quickly pull up a patient's chart before an appointment.

**Workflow:** `search_patient` → `get_clinical_history`

### 2. Drug Interaction Safety Check
Before prescribing a new medication, verify it won't interact with the patient's current medications or allergies.

**Workflow (general):** `check_general_drug_interaction` with drug1 and drug2
**Workflow (patient-specific):** `search_patient` → `get_clinical_history` → interaction check against active meds + allergies

### 3. SOAP Note Drafting
After an encounter, the provider asks the agent to draft a clinical note. The note is saved as a draft and requires explicit approval before it can be committed.

**Workflow:** `search_patient` → `get_clinical_history` → `draft_clinical_note` → Provider reviews and approves via UI

### 4. Lab Results Review
A provider wants to review a patient's recent lab work (A1c, lipid panel, CBC, etc.).

**Workflow:** `search_patient` → `get_lab_results`

### 5. Preventive Care Gap Analysis
Identify which screenings a patient is overdue for based on their age, sex, and clinical guidelines.

**Workflow:** `search_patient` → `analyze_preventive_care` (via specialty router)

### 6. Clinical Trial Discovery
Find actively recruiting trials relevant to a patient's condition for referral or discussion.

**Workflow:** `search_patient` → `get_clinical_history` → `search_clinical_trials` (via specialty router)

### 7. Medication Safety Review
Before prescribing, check if a drug has active recalls or supply shortages.

**Workflow:** `check_drug_recalls` + `check_drug_shortage` (via specialty router)

### 8. Environmental Health Correlation
For patients with environmentally-sensitive conditions (asthma, migraine, seizure disorder, cardiovascular disease), check if current space weather or air quality poses elevated risk.

**Workflow:** `biosphere_threat_scanner` (via specialty router) with patient conditions and zip code

### 9. Dosage Verification
Look up FDA-approved dosing guidelines for a medication before prescribing.

**Workflow:** `get_dosage_guidelines` (via specialty router)

### 10. Cross-Session Memory
The agent automatically saves conversation summaries and can recall context from previous sessions with the same patient.

**Workflow:** `recall_memory` at start of interaction → clinical work → `save_memory` for important observations

---

## Example Conversations

### Example 1: Patient Search and Medication Review

```
Provider: What medications is Robert Chen currently taking?

Agent: [calls search_patient(name="Robert Chen")]
       [calls get_clinical_history(patient_id="a1286428-...")]

       Robert Chen has 4 active medications:

       1. **Metformin** 1000mg — twice daily (Type 2 Diabetes)
       2. **Atorvastatin** 40mg — once daily (Hyperlipidemia)
       3. **Glipizide** 5mg — twice daily (Type 2 Diabetes)
       4. **Amlodipine** 5mg — once daily (Hypertension)

       **Known Allergies:** Codeine

       Would you like me to check for any drug interactions or review his
       clinical history in more detail?
```

### Example 2: Drug Interaction Check (General)

```
Provider: Is there a drug interaction between warfarin and aspirin?

Agent: [calls check_general_drug_interaction(drug1="warfarin", drug2="aspirin")]

       **HIGH SEVERITY interaction detected** between warfarin and aspirin.

       - **Risk:** Significantly increased risk of bleeding when used concurrently.
         Both agents affect hemostasis — warfarin inhibits vitamin K-dependent
         clotting factors while aspirin inhibits platelet aggregation.
       - **Recommendation:** Avoid concurrent use unless clinically necessary.
         If co-prescribed, monitor INR closely and watch for signs of bleeding
         (bruising, GI bleeding, hematuria).
       - **Source:** FDA Drug Label data (OpenFDA)
```

### Example 3: Patient-Specific Allergy Flagging

```
Provider: Find Robert Chen and check if codeine is safe for him.

Agent: [calls search_patient(name="Robert Chen")]
       [calls get_clinical_history(patient_id="a1286428-...")]

       **HIGH SEVERITY — ALLERGY ALERT**

       Robert Chen has a **documented allergy to Codeine**. This medication
       is **contraindicated** and should NOT be prescribed.

       Consider alternative analgesics that do not cross-react with codeine.
       If opioid analgesia is required, consult pharmacy for safe alternatives
       based on the patient's allergy profile.
```

### Example 4: Clinical Trial Search

```
Provider: Find clinical trials for type 2 diabetes

Agent: [calls use_specialty_tool(tool_name="search_clinical_trials",
        arguments='{"condition": "type 2 diabetes"}')]

       Here are actively recruiting clinical trials for Type 2 Diabetes
       from ClinicalTrials.gov:

       1. **NCT06234567** — "Efficacy of GLP-1 Receptor Agonist Combination
          Therapy in T2DM" — Phase 3, Recruiting
          Location: Multiple sites across the US

       2. **NCT06345678** — "Continuous Glucose Monitoring Impact on A1c
          Outcomes" — Phase 4, Recruiting
          Location: New York, NY

       [additional trials...]

       These are actively recruiting studies. Would you like me to search
       with more specific criteria (location, age, phase)?
```

### Example 5: Environmental Health Scan

```
Provider: Check current environmental threats for a patient with asthma
          in zip code 90210

Agent: [calls use_specialty_tool(tool_name="biosphere_threat_scanner",
        arguments='{"zip_code": "90210", "conditions": "asthma"}')]

       **Environmental Health Report — ZIP 90210**

       **Air Quality (EPA AirNow):**
       - Current AQI: 62 (Moderate)
       - Primary pollutant: PM2.5
       - For asthma patients: Unusually sensitive individuals should consider
         reducing prolonged outdoor exertion.

       **Space Weather (NASA DONKI):**
       - Solar flare activity: Low (no significant flares in past 48 hours)
       - Geomagnetic storm status: Quiet (Kp < 4)
       - No elevated geomagnetic risk currently.

       **Clinical Correlation:**
       The moderate AQI with PM2.5 as the primary pollutant may affect
       patients with respiratory conditions. Consider advising the patient
       to monitor symptoms and have rescue inhaler accessible. Environmental
       data is supplementary and does not replace clinical evaluation.
```

### Example 6: SOAP Note Drafting

```
Provider: Draft a SOAP note for Lisa Martinez's prenatal visit today

Agent: [calls search_patient(name="Lisa Martinez")]
       [calls get_clinical_history(patient_id="a1286839-...")]
       [calls draft_clinical_note(patient_id="a1286839-...",
        encounter_id="current", note_text="...")]

       I've drafted a SOAP note for Lisa Martinez's prenatal visit:

       **S (Subjective):** Patient reports feeling well. Denies headache,
       visual changes, epigastric pain, vaginal bleeding, or decreased
       fetal movement. Reports compliance with medications.

       **O (Objective):** [Vitals from today's encounter]
       Active Medications: Labetalol 200mg BID, Levothyroxine 75mcg daily,
       Insulin per sliding scale

       **A (Assessment):** Pregnancy with chronic hypertension and gestational
       diabetes — stable on current regimen. Hypothyroidism — controlled.

       **P (Plan):** Continue current medications. Follow up in 2 weeks.
       Repeat labs at next visit.

       **This is a DRAFT only.** It has NOT been committed to the chart.
       Please review and approve or edit before finalizing.
```

### Example 7: Preventive Care Gap Analysis

```
Provider: What screenings is Michael Williams overdue for?

Agent: [calls search_patient(name="Michael Williams")]
       [calls use_specialty_tool(tool_name="analyze_preventive_care",
        arguments='{"patient_id": "a12866bd-..."}')]

       **Preventive Care Gaps for Michael Williams** (Age 68, Male)

       Based on USPSTF guidelines:

       - **Colonoscopy** — Due (last performed > 10 years ago or no record)
       - **Annual Influenza Vaccine** — Due for current season
       - **Lipid Panel** — Recommend repeat given active cardiovascular conditions

       Given his history of HFrEF and atrial fibrillation, these screenings
       are particularly important. Would you like me to check anything else?
```

### Example 8: Off-Topic Rejection

```
Provider: What's the weather like today?

Agent: I can only assist with clinical patient data and drug information.
       That request is outside my scope.
```

---

## Quick Start

### Prerequisites

- **Docker & Docker Compose**
- **Node.js 18+** (for the frontend)
- **Gemini API Key** — free tier at [AI Studio](https://aistudio.google.com/apikey)
- **OpenEMR instance** with OAuth2 API access configured

### 1. Configure environment

```bash
cp server/.env.example server/.env
# Edit server/.env with your API keys
```

Required environment variables:

| Variable | Required | Description |
|----------|----------|-------------|
| `GOOGLE_API_KEY` | Yes | Gemini API key for the LLM |
| `OPENEMR_BASE_URL` | Yes | URL of your OpenEMR instance |
| `OPENEMR_CLIENT_ID` | Yes | OAuth2 client ID from OpenEMR |
| `OPENEMR_CLIENT_SECRET` | Yes | OAuth2 client secret from OpenEMR |
| `ADMIN_EMAIL` | Yes | OpenEMR admin username for initial auth |
| `LANGCHAIN_API_KEY` | No | LangSmith key for tracing/observability |
| `NASA_API_KEY` | No | For biosphere threat scanner (space weather) |
| `AIRNOW_API_KEY` | No | For biosphere threat scanner (air quality) |

### 2. Start the backend

```bash
docker-compose up --build
```

- API: http://localhost:8000/api/v1
- Swagger docs: http://localhost:8000/docs

### 3. Start the frontend

```bash
cd client
npm install
npm run dev
```

- UI: http://localhost:5173

### 4. Using mock data (no OpenEMR required)

Set `EHR_PROVIDER=mock` in your `.env` to use built-in sample patient data for development and testing without a live OpenEMR instance.

---

## Project Structure

```
clinical_role_for_openemr/
├── server/                         # Python FastAPI backend
│   ├── agent/                      # LangGraph state machine
│   │   ├── graph.py                # Agent graph topology & compilation
│   │   ├── nodes.py                # Node implementations (agent, tools, verification)
│   │   ├── state.py                # AgentState TypedDict definition
│   │   ├── phi_scrubber.py         # PHI scrubbing for HIPAA compliance
│   │   ├── domain_constraints.py   # Dosage limit validation
│   │   └── input_validator.py      # Input sanitization
│   ├── api/                        # FastAPI route handlers
│   │   ├── routes.py               # POST /chat, /note/approve, /feedback, /health
│   │   ├── auth_routes.py          # /auth/login, /logout, /refresh
│   │   ├── admin_routes.py         # /admin/providers, /admin/stats
│   │   ├── auth.py                 # JWT validation & role-based access
│   │   └── openemr_credentials.py  # In-memory OAuth2 token cache
│   ├── data_layer/                 # EHR provider abstraction
│   │   ├── base_ehr_provider.py    # Abstract base class (portable to Epic, Cerner, etc.)
│   │   ├── openemr_provider.py     # OpenEMR REST/FHIR client (~1000 lines)
│   │   └── mock_ehr_provider.py    # Mock provider for testing
│   ├── models/                     # Pydantic schemas
│   │   ├── api_models.py           # Request/response models
│   │   └── tool_models.py          # Clinical data models (Patient, Medication, etc.)
│   ├── tools/                      # 14 clinical tool implementations
│   │   ├── search_patient.py
│   │   ├── get_clinical_history.py
│   │   ├── get_lab_results.py
│   │   ├── check_general_drug_interaction.py
│   │   ├── check_drug_interactions_hybrid.py
│   │   ├── check_drug_interactions_rxnav.py
│   │   ├── check_drug_interactions.py
│   │   ├── draft_clinical_note.py
│   │   ├── save_memory.py
│   │   ├── recall_memory.py
│   │   ├── get_dosage_guidelines_openfda.py
│   │   ├── analyze_preventive_care_gaps.py
│   │   ├── search_clinical_trials.py
│   │   ├── check_drug_shortage.py
│   │   ├── check_drug_recalls.py
│   │   ├── biosphere_threat_scanner.py
│   │   └── specialty_tool_router.py
│   ├── tests/                      # pytest unit & integration tests
│   ├── evals/                      # Evaluation framework
│   │   ├── evaluator.py            # Main eval runner (LangSmith + LLM-as-judge)
│   │   ├── golden/                 # 9 golden-set YAML files (happy-path tests)
│   │   └── labeled/                # 10 labeled-set YAML files (edge cases, safety)
│   ├── skills/                     # Clinical skills loader
│   ├── main.py                     # FastAPI app entry point
│   ├── config.py                   # Pydantic settings & env var loading
│   ├── db.py                       # SQLite schema & connection
│   ├── session_store.py            # Conversation session persistence
│   ├── summarizer.py               # Chat summary generation
│   ├── Dockerfile                  # Backend container definition
│   └── requirements.txt            # Python dependencies
├── client/                         # React frontend (Vite + TypeScript)
│   ├── src/
│   │   ├── pages/                  # ChatPage, LoginPage, AdminDashboard
│   │   ├── components/             # ChatWindow, DraftNoteCard, ToolCallDisplay, etc.
│   │   ├── hooks/                  # useChat, useNoteApproval
│   │   ├── auth/                   # AuthContext, ProtectedRoute
│   │   ├── api/                    # HTTP client
│   │   └── types/                  # TypeScript type definitions
│   ├── package.json
│   └── vite.config.ts
├── docker-compose.yml              # Dev environment (hot reload)
├── docker-compose.prod.yml         # Production environment
└── README.md                       # This file
```

---

## EHR Provider Abstraction

The data layer is designed for portability. `BaseEHRProvider` defines the interface:

```python
class BaseEHRProvider(ABC):
    def search_patient(self, name, dob=None) -> SearchPatientResult
    def get_clinical_history(self, patient_id) -> ClinicalHistoryResult
    def check_drug_interactions(self, patient_id, new_drug) -> DrugInteractionResult
    def draft_clinical_note(self, patient_id, encounter_id, note_text) -> DraftNoteResult
    def get_lab_results(self, patient_id) -> LabResultsResult
    def analyze_preventive_care_gaps(self, patient_id) -> PreventiveCareResult
```

To integrate with a different EHR (Epic, Cerner, etc.), implement this interface and set the `EHR_PROVIDER` environment variable.

---

## Evaluation Suite

The project includes 50+ evaluation test cases across two tiers:

**Golden set** (`server/evals/golden/`) — 9 files covering happy-path workflows:
- Patient search, clinical history, drug interactions, lab results
- Clinical trials, drug recalls, drug shortages
- Biosphere threat scanner, off-topic rejections

**Labeled set** (`server/evals/labeled/`) — 10 files covering edge cases:
- Adversarial inputs (prompt injection, jailbreak attempts)
- Safety-critical scenarios (allergy warnings, contraindicated drugs)
- Multi-step reasoning chains
- Multi-turn conversation context preservation
- Concurrent session isolation
- OpenEMR failure / graceful degradation

Run evaluations:
```bash
python -m server.evals.evaluator
```

**Performance targets:**
| Metric | Target | Achieved |
|--------|--------|----------|
| Single-tool latency | < 5s | Yes |
| Multi-step reasoning | < 15s | Yes |
| Tool success rate | > 95% | 100% |
| Eval pass rate | > 80% | 95% |

---

## Tech Stack

**Backend:** FastAPI, LangChain, LangGraph, Gemini 2.5 Flash, Pydantic V2, SQLite, pytest
**Frontend:** React 18, Vite, TypeScript, Axios
**Infrastructure:** Docker, Docker Compose
**Observability:** LangSmith tracing (optional)
**External APIs:** OpenFDA, ClinicalTrials.gov, NLM RxNav, NASA DONKI, EPA AirNow

---

## Security

- **PHI scrubbing** — Automatic redaction of Protected Health Information before external calls
- **Prompt injection detection** — 42+ patterns blocked at the API layer
- **Human-in-the-loop** — No chart mutations without explicit provider approval
- **JWT authentication** — Two-tier auth (admin via OpenEMR OAuth2, providers via local DB)
- **Role-based access control** — Admin and provider roles with separate capabilities
- **Output verification** — Shadow verification node cross-references claims against source data
- **Hallucination detection** — Flags medications/diagnoses not present in the patient record
- **Domain constraints** — Validates dosage mentions against known limits
- **Off-topic rejection** — Refuses non-clinical queries (programming, sports, finance, etc.)

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Run the evaluation suite: `python -m server.evals.evaluator`
4. Ensure all tests pass: `pytest server/tests/ -v`
5. Open a Pull Request

---

## Acknowledgments

- [OpenEMR](https://www.open-emr.org/) — Open source electronic health records
- [Google Gemini](https://ai.google.dev/) — LLM powering the agent
- [LangChain](https://www.langchain.com/) & [LangGraph](https://langchain-ai.github.io/langgraph/) — Agent orchestration
- [OpenFDA](https://open.fda.gov/) — Drug interaction and safety data
- [ClinicalTrials.gov](https://clinicaltrials.gov/) — Clinical trial registry
- [NASA DONKI](https://ccmc.gsfc.nasa.gov/donki/) — Space weather data
- [EPA AirNow](https://www.airnow.gov/) — Air quality data
