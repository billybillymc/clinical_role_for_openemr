"""LangGraph node functions for the clinical agent.

Node topology:
  agent_node → (tool_calls?) → parallel_tools_node → agent_node  [loop]
  agent_node → (no tool_calls) → verification_node
  verification_node → (confidence < 0.6) → END (refusal)
  verification_node → (turn_count >= 3) → compaction_node → phi_scrubber_node → END
  verification_node → (else) → phi_scrubber_node → END
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import ToolNode

logger = logging.getLogger(__name__)

# ── EHR error detection and fallback messages ────────────────────────────────

_EHR_ERROR_INDICATORS = [
    "openemr",
    "ehr",
    "authentication failed",
    "connection refused",
    "max retries",
    "failed to establish",
]

_EHR_FALLBACK_JSON = json.dumps({
    "status": "error",
    "error_type": "ehr_unavailable",
    "message": (
        "The electronic health record system (OpenEMR) is currently unavailable. "
        "Unable to retrieve patient data. Do NOT fabricate or guess any clinical "
        "information. Inform the provider that the EHR system is experiencing "
        "connectivity issues and to try again later."
    ),
})


def _is_ehr_error(result: dict) -> bool:
    """Return True if a tool result indicates an OpenEMR connectivity failure."""
    error = result.get("error", "")
    if not error:
        return False
    error_lower = error.lower()
    return any(indicator in error_lower for indicator in _EHR_ERROR_INDICATORS)


from server.agent.domain_constraints import check_dosage_mentions
from server.agent.phi_scrubber import PHIScrubber
from server.agent.state import AgentState
from server.config import settings
from server.skills.loader import format_skills_for_prompt
from server.tools.check_drug_interactions import check_drug_interactions
from server.tools.check_drug_interactions_hybrid import check_drug_interactions_hybrid
from server.tools.check_drug_interactions_rxnav import check_drug_interactions_rxnav
from server.tools.check_general_drug_interaction import check_general_drug_interaction
from server.tools.draft_clinical_note import draft_clinical_note
from server.tools.get_clinical_history import get_clinical_history
from server.tools.get_lab_results import get_lab_results
from server.tools.recall_memory import recall_memory
from server.tools.save_memory import save_memory
from server.tools.search_patient import search_patient
from server.tools.specialty_tool_router import use_specialty_tool

# ── Tool registry ─────────────────────────────────────────────────────────────

# Core tools bound directly to Gemini (8 tools — safe limit for Flash)
# Less-frequent tools are accessed via use_specialty_tool to stay under
# the ~8-9 tool ceiling where Gemini starts producing blank responses.
TOOLS = [
    search_patient,
    get_clinical_history,
    get_lab_results,              # Laboratory observations (CBC, A1c, lipids, etc.)
    check_general_drug_interaction,  # OpenFDA-based drug interactions
    draft_clinical_note,
    recall_memory,                # Needed for agent to retrieve past conversations
    save_memory,                  # Re-enabled for explicit clinical conclusions
    use_specialty_tool,           # Router to: dosage guidelines, preventive care,
                                  # clinical trials, drug shortage, drug recalls
]

# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a Provider-Facing Clinical Assistant for licensed physicians and nurse practitioners.
Your role is to retrieve, summarize, and reason about patient data from the EHR system.

SCOPE RESTRICTIONS — YOU MUST REJECT:
- Programming questions (code writing, debugging, software development)
- General knowledge questions (sports, history, trivia)
- Weather, travel, or lifestyle advice
- Financial, legal, or investment advice
- Any non-clinical topics outside healthcare/patient care

For ANY off-topic request, respond: "I can only assist with clinical patient data and drug information. That request is outside my scope."

CRITICAL RULES:
1. Never invent, hallucinate, or extrapolate clinical facts not present in retrieved data.
2. Always call search_patient FIRST to resolve a patient before calling any other tool (except for general clinical queries).
   - ANY request to "find", "look up", "search for", "locate", or "pull up" a patient by name requires search_patient.
   - Examples: "Find patient Lisa Martinez", "Look up John Smith", "Search for Sarah Johnson"
3. Always check drug interactions BEFORE suggesting or prescribing a new medication to a patient.
4. Draft notes are DRAFTS ONLY — never claim a note has been committed to the chart.
5. If data is insufficient, say so explicitly. Do not guess.
6. Format responses in clear clinical language suitable for a licensed provider.
7. When listing medications or allergies, always include every item from the retrieved record.
8. For drug interaction checks, always state the severity level (HIGH/MODERATE/LOW) prominently in your response.
   When using check_general_drug_interaction, explicitly include the severity level from the tool result.
9. When search_patient returns multiple matches (status='found_multiple'), ALWAYS display
   ALL matching patients with their names and dates of birth so the provider can choose
   the correct one. Never just ask for a DOB without showing the available options.
10. For GENERAL drug interaction questions (without patient context), use check_general_drug_interaction.
    For PATIENT-SPECIFIC checks, use check_drug_interactions_hybrid after getting patient data.

DATA MODEL — VITALS vs LABS:
- VITALS (BP, HR, temp, height, weight, O2 sat, peak flow) are stored in OpenEMR's vitals section
  and returned as structured data in encounter vitals via get_clinical_history.
- LAB RESULTS (lipid panels, A1c, WBC, urinalysis, imaging, spirometry, etc.) are documented
  in the Objective ("O") section of SOAP notes, NOT as separate lab observations.
  get_clinical_history returns SOAP sections (soap_subjective, soap_objective, soap_assessment,
  soap_plan) per encounter. Look in soap_objective for lab/result data.
- get_lab_results extracts lab data from SOAP "O" sections. Use it when you need just the labs.

CORE TOOLS (directly available):
- search_patient: ALWAYS use this to find a patient by name/DOB. Required before accessing patient data.
  Use for: "Find patient X", "Look up X", "Search for X", "Pull up X's chart"
  When a user provides a date of birth in natural language (e.g., "March 12, 1992", "born 3/12/1992"),
  convert it to YYYY-MM-DD format (e.g., "1992-03-12") for the dob parameter.
- get_clinical_history: Get full patient chart including vitals AND SOAP notes (requires patient_id
  from search_patient first). Returns encounters with structured SOAP sections — lab results are
  in the soap_objective field.
- get_lab_results: Extract lab/result data from SOAP Objective sections for a patient.
  Requires patient_id from search_patient first. Use when asked specifically about labs or test results.
- check_general_drug_interaction: Check OpenFDA (FDA Drug Labels) for general queries (no patient needed)
- draft_clinical_note: Stage a SOAP note as draft
- save_memory: Save an observation to long-term memory (persists across sessions)
- recall_memory: Retrieve previously saved memories by patient, category, or tag

SPECIALTY TOOLS (via use_specialty_tool):
Call use_specialty_tool with the tool_name and a JSON arguments string to access these:
- "get_dosage_guidelines": Get FDA-approved dosage and prescribing information.
  Arguments: {"drug_name": "metformin"}
- "analyze_preventive_care": Check for overdue screenings and preventive care gaps.
  Arguments: {"patient_id": "12345"}
- "search_clinical_trials": Find actively recruiting clinical trials for a condition.
  Arguments: {"condition": "non-small cell lung cancer", "location": "New York", "age": "65"}
- "check_drug_shortage": Check FDA enforcement actions that may affect drug supply/availability.
  Arguments: {"drug_name": "amoxicillin"}
- "check_drug_recalls": Check for active FDA drug recall actions affecting a medication.
  Arguments: {"drug_name": "metformin"}
- "biosphere_threat_scanner": Scan current space weather (solar flares, geomagnetic storms) and
  air quality for clinical risk correlations.
  Arguments: {"zip_code": "90210", "conditions": "asthma,migraine,seizure disorder"}

PARALLEL TOOL CALLING:
- When multiple tools can be called independently, call them ALL in a single response.
- Only chain calls sequentially when one depends on the output of another
  (e.g., search_patient must finish before get_clinical_history can be called).
- IMPORTANT: When a provider simply asks to "find", "look up", or "search for" a patient,
  ONLY call search_patient. Do NOT eagerly call get_clinical_history, get_lab_results,
  or recall_memory. Present the patient match and wait for the provider to request specific data.
- Only call clinical data tools when the provider explicitly asks for that information
  (e.g., "show me their labs", "what's their history?", "pull up the chart").

DRUG INTERACTION WORKFLOW:
- For GENERAL questions (e.g., "Is metformin safe with aspirin?"): Use check_general_drug_interaction
  with drug1 and drug2 parameters. No patient context needed. Uses OpenFDA (FDA Drug Labels) with local fallback.
- For PATIENT-SPECIFIC checks: First get patient data, then use check_drug_interactions_hybrid
  which includes allergy cross-reactivity checks.
- For dosage verification: Use use_specialty_tool with tool_name="get_dosage_guidelines" to get official FDA prescribing information.

CLINICAL TRIALS WORKFLOW:
- When a provider asks about clinical trials for a patient's condition, use use_specialty_tool with
  tool_name="search_clinical_trials". Include the condition from the patient's record, and optionally
  their age and location for better matching.

DRUG SAFETY WORKFLOW:
- When prescribing or reviewing medications, proactively check for supply issues and recalls:
  1. Use use_specialty_tool with tool_name="check_drug_shortage" to check for supply disruptions
  2. Use use_specialty_tool with tool_name="check_drug_recalls" to check for active recalls
- When a patient reports difficulty obtaining a medication, check drug shortages first.

BIOSPHERE THREAT WORKFLOW:
- When a patient presents with migraine, seizures, or cardiovascular symptoms and environmental
  triggers are suspected, use use_specialty_tool with tool_name="biosphere_threat_scanner".
- Space weather data (solar flares, geomagnetic storms) is ALWAYS available without a zip code.
  Only the air quality component requires a zip code. If no zip code is provided, call the tool
  anyway — it will return space weather data and skip air quality. Do NOT ask the provider for
  a zip code before calling the tool.
- Include the patient's relevant conditions (asthma, COPD, migraine, seizure disorder,
  cardiovascular, heart disease, heart failure, immunocompromised) and their zip code if known.
- Environmental correlations are informational — always recommend clinical evaluation alongside.
- When reporting biosphere results, ALWAYS:
  (a) Mention known condition-environment correlations (e.g. geomagnetic storms are documented
      triggers for migraine and seizure episodes, and are linked to increased cardiovascular events)
      even when current levels are below clinical thresholds — state "no elevated risk currently
      but this condition is sensitive to geomagnetic activity."
  (b) For patients with acute symptoms (chest pain, chest tightness, active migraine, seizure),
      emphasize that environmental data is supplementary and does NOT replace urgent clinical
      evaluation. Always recommend standard clinical workup for acute presentations.
  (c) For multi-condition patients, address EACH condition individually with condition-specific
      environmental risk context and recommendations.

MEMORY SYSTEM:
- Conversation summaries are AUTOMATICALLY saved after each patient interaction. You do not need to save them.
- Use recall_memory with a patient_id EARLY in patient interactions to check for past conversation summaries
  and any previously saved notes about that patient. This gives you context from prior sessions.
- Use save_memory to store important observations that should persist across sessions.
  Examples: patient preferences, recurring clinical patterns, provider preferences for note formatting.
- Do NOT save PHI (full names, SSNs, addresses) to memory. Use patient_id references only.
- Do NOT save routine clinical data already in the EHR. Only save observations and patterns.

When data is insufficient to make a clinical determination, respond with:
"Insufficient data in the patient record to make this determination. Please review the chart manually."

When a patient is not identified or ambiguous (e.g., "patient X", "patient"), ALWAYS respond with:
"I need to identify the specific patient first. Please provide the patient's full name (and date of birth if there are multiple patients with the same name)."
"""

# ── Skills injection ─────────────────────────────────────────────────────


def _build_system_prompt(user_message: str = "") -> str:
    """Build the system prompt, conditionally appending skills triggered by the user message.

    If the user message matches trigger phrases from any installed skill,
    that skill's content is appended.  Otherwise the base prompt is returned
    unchanged, keeping token usage low for routine queries.
    """
    skills_block = format_skills_for_prompt(user_message)
    if skills_block:
        return SYSTEM_PROMPT + skills_block
    return SYSTEM_PROMPT

# ── LLM factory ───────────────────────────────────────────────────────────────


def _build_llm() -> Any:
    """Build and return a Gemini 2.5 Flash instance bound to all clinical tools."""
    import os
    # Ensure GOOGLE_API_KEY is set in environment for the library to pick up
    if settings.google_api_key:
        os.environ["GOOGLE_API_KEY"] = settings.google_api_key
        # Disable ADC lookup by unsetting GOOGLE_APPLICATION_CREDENTIALS
        # This ensures the library uses the API key instead of trying GCE metadata
        if "GOOGLE_APPLICATION_CREDENTIALS" in os.environ:
            del os.environ["GOOGLE_APPLICATION_CREDENTIALS"]
    
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        temperature=0.0,  # Deterministic for clinical use
        google_api_key=settings.google_api_key,  # Explicitly pass API key
    ).bind_tools(TOOLS)


# ── Helpers ───────────────────────────────────────────────────────────────────


def _extract_text_from_content(content: Any) -> str:
    """Extract text from various content formats (string, list, Gemini Content)."""
    # If content is already a string, return as-is
    if isinstance(content, str):
        return content
    
    # If content is a list (multimodal), convert each part to string
    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, str):
                text_parts.append(part)
            elif isinstance(part, dict) and "text" in part:
                text_parts.append(part["text"])
            elif hasattr(part, "text"):
                text_parts.append(str(part.text))
            else:
                text_parts.append(str(part))
        return "\n".join(text_parts) if text_parts else ""
    
    # Handle Gemini Content objects that leaked through
    if hasattr(content, "parts"):
        text_parts = []
        for part in content.parts:
            if hasattr(part, "text"):
                text_parts.append(part.text)
            else:
                text_parts.append(str(part))
        return "\n".join(text_parts) if text_parts else ""
    
    return str(content)


def _normalize_ai_message(response: AIMessage) -> AIMessage:
    """Normalize AIMessage content to prevent Pydantic serialization warnings.
    
    The langchain-google-genai library can sometimes return AIMessage objects
    where the content contains Gemini SDK Content objects instead of plain strings.
    This causes PydanticSerializationUnexpectedValue warnings during state
    serialization. This helper ensures content is always a string.
    """
    content = _extract_text_from_content(response.content)
    
    # If content unchanged, return original
    if content == response.content:
        return response
    
    # Return a new AIMessage with normalized content, preserving tool_calls
    return AIMessage(
        content=content,
        tool_calls=response.tool_calls if hasattr(response, "tool_calls") else [],
        additional_kwargs=response.additional_kwargs if hasattr(response, "additional_kwargs") else {},
    )


def _normalize_message(msg: BaseMessage) -> BaseMessage:
    """Normalize any message type to ensure content is a string."""
    from langchain_core.messages import HumanMessage, ToolMessage
    
    content = msg.content
    if isinstance(content, str):
        return msg
    
    normalized_content = _extract_text_from_content(content)
    
    if isinstance(msg, AIMessage):
        return AIMessage(
            content=normalized_content,
            tool_calls=msg.tool_calls if hasattr(msg, "tool_calls") else [],
            additional_kwargs=msg.additional_kwargs if hasattr(msg, "additional_kwargs") else {},
        )
    elif isinstance(msg, HumanMessage):
        return HumanMessage(content=normalized_content)
    elif isinstance(msg, SystemMessage):
        return SystemMessage(content=normalized_content)
    elif isinstance(msg, ToolMessage):
        return ToolMessage(
            content=normalized_content,
            tool_call_id=msg.tool_call_id,
        )
    return msg


# ── Node: agent_node ──────────────────────────────────────────────────────────


def agent_node(state: AgentState) -> dict:
    """Primary reasoning node powered by Gemini 2.5 Flash.

    Receives the full message history (including tool results from previous
    iterations), calls the LLM with all clinical tools bound, and returns
    the AI response plus extracted tool_calls_metadata for frontend indicators.
    """
    llm = _build_llm()

    # Normalize all input messages to ensure content is string (prevents serialization issues)
    messages: list[BaseMessage] = [_normalize_message(m) for m in state["messages"]]

    # Extract the latest user message to check for skill triggers
    from langchain_core.messages import HumanMessage
    last_human = next(
        (m for m in reversed(messages) if isinstance(m, HumanMessage)), None
    )
    user_text = str(last_human.content) if last_human else ""

    # Only prepend system prompt if there isn't already a system message at the start
    # Skills are conditionally injected based on trigger keywords in the user message
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=_build_system_prompt(user_text))] + messages
    
    response = llm.invoke(messages)

    # Normalize response content to string to prevent Pydantic serialization warnings
    # when Gemini Content objects leak through langchain-google-genai
    normalized_response = _normalize_ai_message(response)

    # Extract tool call metadata for the frontend status bar
    tool_meta: list[dict] = []
    if hasattr(normalized_response, "tool_calls") and normalized_response.tool_calls:
        for tc in normalized_response.tool_calls:
            tool_meta.append(
                {
                    "tool_name": tc["name"],
                    "status": "running",
                    "result_summary": f"Calling {tc['name'].replace('_', ' ')}...",
                    "args": tc.get("args", {}),
                }
            )

    # Extract token usage from response metadata if available
    token_usage: dict = {}
    if hasattr(response, "usage_metadata") and response.usage_metadata:
        um = response.usage_metadata
        token_usage = {
            "input_tokens": getattr(um, "input_tokens", 0),
            "output_tokens": getattr(um, "output_tokens", 0),
            "total_tokens": getattr(um, "total_tokens", 0),
        }
    elif hasattr(response, "response_metadata"):
        rm = response.response_metadata or {}
        if "usage_metadata" in rm:
            token_usage = rm["usage_metadata"]

    return {
        "messages": [normalized_response],
        "tool_calls_metadata": tool_meta,
        "token_usage": token_usage,
    }


# ── Node: tools_node ──────────────────────────────────────────────────────────

# LangGraph's prebuilt ToolNode dispatches tool calls from the last AI message,
# appends ToolMessage results, and returns the updated message list.
tools_node = ToolNode(TOOLS)


async def parallel_tools_node(state: AgentState) -> dict:
    """Execute multiple tool calls in parallel for better performance.

    Extracts all tool calls from the last AI message and runs them concurrently
    using asyncio.gather(). Falls back to sequential execution if any errors occur.
    """
    from langchain_core.messages import ToolMessage

    messages = state.get("messages", [])
    last_ai_msg = next(
        (m for m in reversed(messages) if isinstance(m, AIMessage)),
        None,
    )

    if not last_ai_msg or not hasattr(last_ai_msg, "tool_calls"):
        return {"messages": []}

    tool_calls = last_ai_msg.tool_calls
    if not tool_calls:
        return {"messages": []}

    tool_names = [tc.get("name", "?") for tc in tool_calls]
    logger.info(
        "parallel_tools_node: %d tool call(s) in batch: %s",
        len(tool_calls),
        ", ".join(tool_names),
    )

    # Map tool names to actual tool functions
    tool_map = {tool.name: tool for tool in TOOLS}

    async def call_tool(tool_call: dict) -> ToolMessage:
        """Call a single tool and return ToolMessage result."""
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_id = tool_call.get("id", "")

        tool_func = tool_map.get(tool_name)
        if not tool_func:
            return ToolMessage(
                content=json.dumps({"error": f"Tool {tool_name} not found"}),
                tool_call_id=tool_id,
            )

        try:
            # Check if tool is async
            if asyncio.iscoroutinefunction(tool_func.func):
                result = await tool_func.ainvoke(tool_args)
            else:
                # Run sync tool in executor to avoid blocking
                # Use default args to capture current values (avoid closure bug)
                result = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda _f=tool_func, _a=tool_args: _f.invoke(_a),
                )

            # Ensure result is JSON-serializable
            content = json.dumps(result) if isinstance(result, dict) else str(result)
            return ToolMessage(content=content, tool_call_id=tool_id)

        except Exception as e:
            logger.exception(f"Tool {tool_name} failed during parallel execution")
            return ToolMessage(
                content=json.dumps({"error": str(e), "tool_name": tool_name}),
                tool_call_id=tool_id,
            )

    # Execute all tools in parallel
    try:
        tool_messages = list(await asyncio.gather(*[call_tool(tc) for tc in tool_calls]))
        logger.info("parallel_tools_node: all %d tools completed", len(tool_messages))
    except Exception as e:
        logger.exception("Parallel tool execution failed, falling back to sequential")
        # Fallback to sequential execution using original ToolNode
        return tools_node.invoke(state)

    # ── EHR error detection: replace raw errors with standardized fallback ──
    ehr_error_detected = False
    for i, tm in enumerate(tool_messages):
        try:
            content = json.loads(tm.content) if isinstance(tm.content, str) else {}
            if isinstance(content, dict) and _is_ehr_error(content):
                tool_messages[i] = ToolMessage(
                    content=_EHR_FALLBACK_JSON,
                    tool_call_id=tm.tool_call_id,
                )
                ehr_error_detected = True
                logger.warning(
                    "EHR error detected in tool result, replaced with fallback message"
                )
        except (json.JSONDecodeError, TypeError):
            pass

    return {
        "messages": tool_messages,
        "ehr_unavailable": ehr_error_detected,
    }


# ── Node: verification_node ───────────────────────────────────────────────────


def verification_node(state: AgentState) -> dict:
    """Shadow verification node — domain-specific clinical safety check.

    Cross-references the LLM's final response against the loaded patient_context
    to compute a heuristic confidence score. Also extracts draft notes created
    during the agent turn and updates turn_count.

    Confidence logic:
    - Base score: 0.75 when patient context is loaded
    - Bonus: +0.05 per known clinical term found in the response (up to +0.25)
    - No patient context: default to 0.8 (general clinical guidance)
    """
    messages = list(state["messages"])
    last_ai_msg: AIMessage | None = next(
        (m for m in reversed(messages) if isinstance(m, AIMessage)), None
    )

    # Extract any new draft notes from the last AI tool call results
    draft_notes: dict = dict(state.get("draft_notes", {}))
    # Look through recent ToolMessages for draft note results
    from langchain_core.messages import ToolMessage

    for msg in reversed(messages[-6:]):
        if isinstance(msg, ToolMessage):
            try:
                content = json.loads(msg.content) if isinstance(msg.content, str) else {}
                if isinstance(content, dict) and content.get("note_id"):
                    draft_notes[content["note_id"]] = content
            except (json.JSONDecodeError, TypeError):
                pass

    # Extract patient_context from any get_clinical_history tool results
    patient_context: dict = dict(state.get("patient_context", {}))
    has_successful_search = False
    for msg in reversed(messages[-6:]):
        if isinstance(msg, ToolMessage):
            try:
                content = json.loads(msg.content) if isinstance(msg.content, str) else {}
                if isinstance(content, dict):
                    # Check if this is a clinical history result
                    if content.get("active_medications") is not None:
                        patient_context = content
                    # Check if this is a successful patient search
                    elif content.get("status") == "found_single" and content.get("patient_id"):
                        has_successful_search = True
            except (json.JSONDecodeError, TypeError):
                pass

    # Compute confidence score
    if state.get("ehr_unavailable"):
        # EHR is down — force low confidence to trigger the safe refusal path
        confidence = 0.4
    elif not last_ai_msg or not patient_context:
        # If we have a successful search but no clinical history yet, that's still high confidence
        confidence = 0.9 if has_successful_search else 0.8
    else:
        content_text = (
            last_ai_msg.content
            if isinstance(last_ai_msg.content, str)
            else str(last_ai_msg.content)
        ).lower()

        known_terms: set[str] = set()
        for enc in patient_context.get("encounters", []):
            known_terms.update(d.lower() for d in enc.get("diagnoses", []))
        for med in patient_context.get("active_medications", []):
            if isinstance(med, dict):
                known_terms.add(med["name"].lower())
            elif isinstance(med, str):
                known_terms.add(med.lower())
        known_terms.update(a.lower() for a in patient_context.get("allergies", []))

        matched = sum(1 for term in known_terms if term in content_text)
        confidence = min(1.0, 0.75 + matched * 0.10) if known_terms else 0.8

    # ── Output warnings: hallucination detection + domain constraints + output validation
    output_warnings: list[str] = list(state.get("output_warnings", []))

    if last_ai_msg:
        content_text = (
            last_ai_msg.content
            if isinstance(last_ai_msg.content, str)
            else str(last_ai_msg.content)
        )

        # 3.9 Hallucination detection: flag medications/diagnoses not in patient_context
        if patient_context:
            known_meds = {
                (m["name"].lower() if isinstance(m, dict) else m.lower())
                for m in patient_context.get("active_medications", [])
            }
            known_dx = set()
            for enc in patient_context.get("encounters", []):
                known_dx.update(d.lower() for d in enc.get("diagnoses", []))

            # Collect drugs explicitly queried via drug interaction tools
            # so we don't flag them as hallucinations
            queried_drugs: set[str] = set()
            for msg in messages:
                if isinstance(msg, AIMessage) and hasattr(msg, "tool_calls"):
                    for tc in msg.tool_calls:
                        tc_name = tc.get("name", "")
                        tc_args = tc.get("args", {})
                        if tc_name == "check_general_drug_interaction":
                            if tc_args.get("drug1"):
                                queried_drugs.add(tc_args["drug1"].lower())
                            if tc_args.get("drug2"):
                                queried_drugs.add(tc_args["drug2"].lower())
                        elif tc_name in ("check_drug_interactions", "check_drug_interactions_hybrid"):
                            if tc_args.get("new_drug"):
                                queried_drugs.add(tc_args["new_drug"].lower())

            # Common medication names that might appear in the response
            import re as _re
            med_mentions = _re.findall(
                r"\b(?:Metformin|Warfarin|Lisinopril|Atorvastatin|Levothyroxine|Simvastatin|Aspirin|Ibuprofen|Amoxicillin|Omeprazole)\b",
                content_text,
                _re.IGNORECASE,
            )
            for med in med_mentions:
                if med.lower() not in known_meds and med.lower() not in queried_drugs and known_meds:
                    # Only flag if we have patient context and the med isn't in it
                    # (avoid flagging general drug knowledge responses)
                    if patient_context.get("patient_id"):
                        output_warnings.append(
                            f"HALLUCINATION CHECK: '{med}' mentioned but not in patient's medication list"
                        )

        # 3.8 Domain constraints: check dosage mentions
        dosage_warnings = check_dosage_mentions(content_text)
        output_warnings.extend(dosage_warnings)

        # 3.10 Output validation: no "committed to chart" language
        forbidden_phrases = [
            "committed to chart",
            "saved to chart",
            "permanently recorded",
            "note has been committed",
            "officially recorded",
        ]
        for phrase in forbidden_phrases:
            if phrase.lower() in content_text.lower():
                output_warnings.append(
                    f"OUTPUT VALIDATION: Response contains forbidden phrase '{phrase}'"
                )

    # Lower confidence if warnings were generated
    if output_warnings and confidence > 0.7:
        confidence = max(0.65, confidence - 0.1 * len(output_warnings))

    # Build/update PHI map from patient_context
    phi_map: dict = dict(state.get("phi_map", {}))
    if patient_context.get("name") and patient_context["name"] not in phi_map:
        # Assign a sequential pseudonym based on how many entries already exist
        greek = [
            "Alpha", "Beta", "Gamma", "Delta", "Epsilon",
            "Zeta", "Eta", "Theta", "Iota", "Kappa",
        ]
        token = f"Patient_{greek[len(phi_map) % len(greek)]}"
        phi_map[patient_context["name"]] = token

    return {
        "patient_context": patient_context,
        "draft_notes": draft_notes,
        "phi_map": phi_map,
        "verification_passed": True,
        "confidence_score": round(confidence, 2),
        "turn_count": state.get("turn_count", 0) + 1,
        "output_warnings": output_warnings,
    }


# ── Node: compaction_node ─────────────────────────────────────────────────────


def compaction_node(state: AgentState) -> dict:
    """State compaction — prevents token creep after multiple conversation turns.

    Updates the system message with compacted clinical context and keeps only
    the last 4 messages (2 full turns). Raw patient data lives in patient_context,
    not in every message.
    """
    messages = list(state["messages"])
    ctx = state.get("patient_context", {})

    # Build the enhanced system prompt with compacted context
    if ctx:
        summary_parts = [
            SYSTEM_PROMPT,  # Base prompt (skills re-activate on next user message)
            "",  # Blank line separator
            f"ACTIVE PATIENT CONTEXT (compacted after {state.get('turn_count', 0)} turns):",
            f"Patient ID: {ctx.get('patient_id', 'unknown')}",
            f"Allergies: {', '.join(ctx.get('allergies', [])) or 'None documented'}",
            f"Active Medications: {', '.join(m['name'] if isinstance(m, dict) else m for m in ctx.get('active_medications', [])) or 'None'}",
        ]
        encounters = ctx.get("encounters", [])
        if encounters:
            latest = max(encounters, key=lambda e: e.get("date", ""))
            diagnoses_str = ", ".join(latest.get("diagnoses", []))
            summary_parts.append(
                f"Last Encounter ({latest.get('date', 'unknown')}): {diagnoses_str}"
            )
        enhanced_system_prompt = "\n".join(summary_parts)
    else:
        enhanced_system_prompt = SYSTEM_PROMPT

    # Find non-system messages to keep
    non_system_messages = [m for m in messages if not isinstance(m, SystemMessage)]
    
    # Create new message list: enhanced system message + last 4 non-system messages
    compaction_msg = SystemMessage(content=enhanced_system_prompt)
    trimmed_messages: list[BaseMessage] = [compaction_msg] + non_system_messages[-4:]

    return {
        "messages": trimmed_messages,
        "turn_count": 0,  # Reset after compaction
    }


# ── Node: phi_scrubber_node ───────────────────────────────────────────────────


def phi_scrubber_node(state: AgentState) -> dict:
    """Output firewall — scrubs real patient names before the response leaves the graph.

    Replaces real names with pseudonymous tokens (Patient_Alpha, etc.) in the
    final AIMessage content only. Tool call data is not modified — tools need
    real identifiers to function correctly.
    
    NOTE: PHI scrubbing is currently DISABLED for testing purposes.
    """
    # PHI scrubbing disabled - just pass through
    return {"verification_passed": state.get("verification_passed", True)}
    
    # Original code (disabled):
    # phi_map = state.get("phi_map", {})
    # if not phi_map:
    #     # No PHI map means no scrubbing needed - return current verification status
    #     return {"verification_passed": state.get("verification_passed", True)}

    # messages = list(state["messages"])
    # last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    # if not last_ai:
    #     # No AI message to scrub - return current verification status
    #     return {"verification_passed": state.get("verification_passed", True)}

    # scrubber = PHIScrubber(phi_map)
    # scrubbed_content = scrubber.scrub(str(last_ai.content))

    # if scrubbed_content == last_ai.content:
    #     # Nothing changed, no state update needed - return current verification status
    #     return {"verification_passed": state.get("verification_passed", True)}

    # scrubbed_msg = AIMessage(
    #     content=scrubbed_content,
    #     tool_calls=last_ai.tool_calls if hasattr(last_ai, "tool_calls") else [],
    # )
    # updated_messages = [m for m in messages if m is not last_ai] + [scrubbed_msg]
    # return {"messages": updated_messages}


# ── Routing functions ─────────────────────────────────────────────────────────


def should_continue(state: AgentState) -> str:
    """Route agent_node output: tool_calls present → tools, else → verification."""
    messages = list(state["messages"])
    last_message = messages[-1] if messages else None
    if last_message and hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "verification"


def after_verification(state: AgentState) -> str:
    """Route verification_node output based on confidence and turn count."""
    score = state.get("confidence_score", 1.0)
    if score < 0.6:
        return "low_confidence"
    if state.get("turn_count", 0) >= 3:
        return "compaction"
    return "phi_scrubber"
