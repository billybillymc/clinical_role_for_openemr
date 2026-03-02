"""Skill loader — reads SKILL.md files and conditionally injects them into prompts.

Each skill lives in its own subdirectory under server/skills/ and contains a
SKILL.md file in the skills.sh format (YAML frontmatter + markdown body).

Skills declare trigger phrases in their frontmatter.  Only skills whose triggers
match the current user message are injected into the system prompt, keeping
context lean for non-matching requests.
"""
from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_SKILLS_DIR = Path(__file__).resolve().parent

# Module-level cache so we only read disk once.
_SKILL_CACHE: list[dict] | None = None


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    """Split a SKILL.md into YAML frontmatter dict and markdown body."""
    if not text.startswith("---"):
        return {}, text

    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text

    import yaml  # pyyaml — already a LangChain transitive dep

    try:
        meta = yaml.safe_load(parts[1]) or {}
    except Exception:
        meta = {}

    body = parts[2].strip()
    return meta, body


def load_skills() -> list[dict]:
    """Discover and load all SKILL.md files under the skills directory.

    Returns a list of dicts with keys:
        name, description, triggers (list[str]), content (markdown body).
    Results are cached after the first call.
    """
    global _SKILL_CACHE
    if _SKILL_CACHE is not None:
        return _SKILL_CACHE

    skills: list[dict] = []

    for skill_dir in sorted(_SKILLS_DIR.iterdir()):
        if not skill_dir.is_dir() or skill_dir.name.startswith("_"):
            continue

        skill_file = skill_dir / "SKILL.md"
        if not skill_file.exists():
            continue

        try:
            raw = skill_file.read_text(encoding="utf-8")
            meta, body = _parse_frontmatter(raw)

            triggers = meta.get("triggers", [])
            if isinstance(triggers, str):
                triggers = [t.strip() for t in triggers.split(",")]

            skills.append(
                {
                    "name": meta.get("name", skill_dir.name),
                    "description": meta.get("description", ""),
                    "triggers": [t.lower() for t in triggers],
                    "content": body,
                }
            )
            logger.info("Loaded skill: %s (%d triggers)", meta.get("name", skill_dir.name), len(triggers))
        except Exception as exc:
            logger.warning("Failed to load skill from %s: %s", skill_dir, exc)

    _SKILL_CACHE = skills
    return skills


def match_skills(user_message: str) -> list[dict]:
    """Return only the skills whose trigger phrases appear in the user message."""
    all_skills = load_skills()
    if not user_message:
        return []

    msg_lower = user_message.lower()
    matched: list[dict] = []
    for skill in all_skills:
        if any(trigger in msg_lower for trigger in skill["triggers"]):
            matched.append(skill)

    return matched


def format_skills_for_prompt(user_message: str = "") -> str:
    """Build a prompt block containing only the skills triggered by the user message.

    Returns an empty string if no skills match, keeping the system prompt short.
    """
    skills = match_skills(user_message)

    if not skills:
        return ""

    sections = ["\n\n# ACTIVATED SKILLS\n"]
    for skill in skills:
        sections.append(f"## Skill: {skill['name']}\n")
        sections.append(skill["content"])
        sections.append("")  # blank line separator

    return "\n".join(sections)
