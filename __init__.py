"""Hermes Handoff Context Engine.

Replaces mechanical context compression with an agent-authored handoff: the
agent writes a handoff document for its successor (using its real tools), then
the session resets into a fresh context seeded with that document.

The trigger is deliberately NOT a plugin slash-command. Plugin commands are
terminal — the gateway returns their string to the user and never creates an
agent turn (gateway/run.py: `return str(result)`), so the agent can ignore an
ambient request. Instead the manual trigger is the bundled **`self-handoff`
skill**: invoking `/self-handoff` injects a real, authoritative user turn
("stop and write your handoff now"), which the agent acts on even mid-task.

Two surfaces are registered here:
  - context engine  → finalize_handoff tool + should_compress()/compress() swap
  - system_prompt hook → best-effort AUTO nudge as context fills (see hook.py)

The reliable path is: /self-handoff skill (authoritative turn) → agent writes
handoff + calls finalize_handoff → compress() swaps the transcript for it.
"""

from .engine import HandoffContextEngine
from .hook import (system_prompt_handler, pre_llm_call_handler,
                   pre_tool_call_handler, llm_request_middleware)


def register(ctx):
    """Register the handoff context engine and the automatic-trigger hooks."""
    engine = HandoffContextEngine()
    ctx.register_context_engine(engine)

    # Automatic path, split deliberately (see hook.py): system_prompt DETECTS
    # (it receives `agent`, so it can read the engine's token count), while
    # pre_llm_call DELIVERS — Hermes injects its return value into the user
    # message rather than the system prompt, which is the only channel strong
    # enough to actually get acted on. An ambient system-prompt nudge fired
    # correctly twice in live use and converted zero times.
    # Fork-local (2026-10-18): `system_prompt` is not in this host's
    # VALID_HOOKS; registering an unknown hook draws an ERROR and the hook
    # never fires. Register only what the host can dispatch; detection also
    # runs inside the engine (should_compress), so nothing is lost here.
    try:
        from hermes_cli.plugins import VALID_HOOKS
        def _valid(name):
            return name in VALID_HOOKS
    except Exception:
        def _valid(name):
            return True

    if _valid("system_prompt"):
        ctx.register_hook("system_prompt", system_prompt_handler)
    if _valid("pre_llm_call"):
        ctx.register_hook("pre_llm_call", pre_llm_call_handler)
    if _valid("pre_tool_call"):
        ctx.register_hook("pre_tool_call", pre_tool_call_handler)

    # Enforced authoring transaction: clamp per-call max_tokens while tools are
    # locked (see hook.py). llm_request middleware can REWRITE provider kwargs
    # — unlike pre_api_request, which is observer-only on this host. Older
    # hosts without register_middleware simply keep the block-only path.
    if hasattr(ctx, "register_middleware"):
        try:
            ctx.register_middleware("llm_request", llm_request_middleware)
        except Exception:  # pragma: no cover - host without middleware support
            logger = __import__("logging").getLogger(__name__)
            logger.warning("Handoff: llm_request middleware unavailable; "
                           "enforcement will block tools without clamping.")
