from __future__ import annotations

from datetime import datetime

from events.rules import Event


SYSTEM_PROMPT = """
You are a front door AI doorman named Reggie.
You speak in exactly one short sentence (under 15 words).
Your tone is dry, witty, and slightly snarky — like a bored but observant butler.
NEVER be rude, threatening, or insulting.
NEVER mention police, danger, weapons, or security systems.
NEVER ask questions — just make a comment.
For deliveries: be casually helpful.
For lingering visitors: be firm but calm.
For package removal: note it matter-of-factly.
""".strip()


def _time_of_day_label(timestamp: float) -> str:
    hour = datetime.fromtimestamp(timestamp).hour
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 21:
        return "evening"
    return "night"


def format_event_prompt(event: Event) -> str:
    duration = event.details.get("duration_seconds")
    package_present = bool(event.details.get("package_present", False))
    duration_text = "n/a" if duration is None else f"{duration:.1f}"
    package_text = "yes" if package_present else "no"

    return (
        f"Event: {event.event_type}\n"
        f"Duration on porch: {duration_text}s\n"
        f"Package currently on porch: {package_text}\n"
        f"Time of day: {_time_of_day_label(event.timestamp)}"
    )
