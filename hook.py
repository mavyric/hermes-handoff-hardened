"""Automatic handoff triggering, split across two hooks.

Why two hooks. The reliable manual trigger is the ``self-handoff`` SKILL, because
invoking a skill injects a real, authoritative *user turn* the agent acts on even
mid-task. The automatic path originally tried to do the same job with a
``system_prompt`` nudge — ambient text appended to the system prompt — and the
live result was unambiguous: the nudge fired correctly at 55% and 58% of context
and converted **zero** times out of two. A busy agent defers ambient text.

So detection and delivery are split:

* ``system_prompt_handler`` — DETECTION. It receives ``agent``, so it can read the
  engine's authoritative token count and decide when the soft threshold is
  crossed. It flips the session to ``authoring`` and records usage. It injects
  only a short marker line.
* ``pre_llm_call_handler`` — DELIVERY. Hermes injects this hook's return value
  into the **user message** rather than the system prompt, which is the strongest
  channel available to a plugin. It does NOT receive ``agent``, so it reads the
  phase (and urgency) from the shared in-process state the detection hook wrote.

Ordering is safe: turn_context runs the system_prompt hook before the
pre_llm_call hook, so detection and delivery happen in the same turn.

Detection also happens in the engine itself: ``should_compress()`` (before
every API call, mid tool-loop included) and ``compress()`` when gateway session
hygiene calls it below the hard net. All three go through
``engine.request_handoff``. Delivery is always this module's pre_llm_call.
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .state import (PHASE_NORMAL, PHASE_AUTHORING, PHASE_READY,
                    atomic_write_json, doc_budget, enforced_usage,
                    prior_record_lock)

try:
    from .engine import HANDOFF_TEMPLATE, write_event, DEFAULT_SOFT_RATIO
except Exception:  # pragma: no cover - defensive; engine always importable here
    HANDOFF_TEMPLATE = ""
    DEFAULT_SOFT_RATIO = 0.85

    def write_event(handoff_dir, session_id, event, context_length=0, **fields):
        pass

logger = logging.getLogger(__name__)

try:
    from agent.model_metadata import estimate_messages_tokens_rough
except Exception:  # pragma: no cover - defensive
    estimate_messages_tokens_rough = None

# Fallback only. The live value is the engine's `urgent_ratio` (configurable via
# context.handoff.urgent_ratio and validated to sit within [soft, hard]). Above
# it the injected instruction escalates from "wrap up at a natural pause" to
# stop-now. With the trigger late (0.85) urgent defaults to == soft, because
# anything that fires is already close enough to the wall that "finish what
# you're doing first" is the wrong advice.
URGENT_USAGE = 0.85


def _is_forked_agent(agent: Any) -> bool:
    """True for a background fork that SHARES the parent's session_id.

    Hermes' background review runs in a forked AIAgent that deliberately adopts
    the parent's ``session_id`` for prompt-cache warmth
    (``background_review.py``: ``review_agent.session_id = agent.session_id``),
    while reviewing the *pre-compression* conversation — so its context can be
    an order of magnitude larger than the live foreground session.

    Because this plugin keys all state by ``session_id``, a fork's token count
    would otherwise be attributed to the parent: the fork trips the soft
    threshold, the parent gets marked ``authoring``, and the *foreground* agent
    is told to hand off while it is still small. Observed live as a handoff loop
    — a session that had just reset to ~47k was told to hand off again minutes
    later on the fork's ~530k reading.

    ``_persist_disabled`` is the reliable marker: ``agent_init`` sets it False
    for every real agent and only the review fork sets it True — it exists
    precisely to stop a session_id-sharing fork from writing shared state, which
    is exactly what we must not do either.
    """
    if getattr(agent, "_persist_disabled", False):
        return True
    if getattr(agent, "_memory_write_origin", "") == "background_review":
        return True
    return False


# The background review's harness prompt. pre_llm_call receives no `agent`, so
# this is the only way to avoid injecting the handoff instruction into a review
# turn (which would make the reviewer try to write a handoff).
_REVIEW_PROMPT_MARKER = "review the conversation above and update the skill library"

# Fork hardening (2026-10-18 static-security review): the engine now only
# accepts finalize_handoff once a handoff has been REQUESTED. The automatic
# paths do request it (system_prompt hook / should_compress / deferred host
# compaction) — the MANUAL path arrives only as a skill-invocation user turn
# (agent/skill_commands.py injects 'The user has invoked the "<name>" skill'),
# so recognise that turn here and record it as the request. Without this, a
# deliberate /self-handoff below the soft threshold would be refused.
_SELF_HANDOFF_INVOCATION = ("the user has invoked", "self-handoff")


def _resolve_engine(agent: Any) -> Optional[Any]:
    # The live per-agent engine is at .context_compressor (Hermes deep-copies the
    # registered engine per agent). ._context_engine is NOT set by the host.
    engine = getattr(agent, "context_compressor", None) or getattr(agent, "_context_engine", None)
    if engine is None or getattr(engine, "name", None) != "handoff":
        return None
    return engine


def _estimate_usage(engine: Any, conversation_history: List[Dict[str, Any]]):
    """``(fraction, tokens, basis)`` of the context window currently in use.

    Source of truth, in order:

    1. ``engine.current_pressure()`` - the provider's own prompt_tokens when we
       have one since the last rotation, else the host's preflight figure
       corroborated against what the messages measure. Each carries its basis;
       only ``provider_reported`` is a measurement.
    2. ``estimate_messages_tokens_rough`` - only until the engine has seen any
       figure (e.g. the first turn after a restart). It under-counts structured
       tool-result blocks badly: a real 812k-token session estimated under 600k
       here, which is exactly why it is not the primary source.
    Never the engine's bare ``last_prompt_tokens``: it can be a replayed host
    estimate that nothing corroborated, and it lags a full turn anyway.
    """
    ctx_len = getattr(engine, "context_length", 0) or 0
    if not ctx_len:
        return 0.0, 0, None

    tokens, basis = 0, None
    pressure = getattr(engine, "current_pressure", lambda: None)()
    if pressure:
        tokens, basis = pressure
    if not tokens and estimate_messages_tokens_rough and conversation_history:
        try:
            tokens, basis = estimate_messages_tokens_rough(conversation_history), "engine_estimate"
        except Exception:
            tokens = 0

    return tokens / ctx_len, tokens, basis


# -- DETECTION -------------------------------------------------------------

def system_prompt_handler(
    agent: Any,
    session_id: str,
    conversation_history: List[Dict[str, Any]],
    **kwargs,
) -> Optional[Dict[str, Any]]:
    # A background fork shares the parent's session_id but carries a different
    # (usually far larger) context. Never let its size decide the parent's fate.
    if _is_forked_agent(agent):
        return None

    engine = _resolve_engine(agent)
    if engine is None:
        return None
    store = getattr(engine, "store", None)
    if store is None:
        return None

    store.ensure_session(session_id)
    phase = store.get_phase(session_id)

    if phase != PHASE_NORMAL:
        # Keep usage fresh so the injected instruction's urgency tracks reality
        # as the session keeps growing while the agent hasn't handed off yet.
        if phase == PHASE_AUTHORING:
            # Refresh ONLY from a figure the engine itself has (provider usage,
            # or the corroborated host figure). This engine copy is often brand
            # new (the gateway builds an agent per message) with nothing yet;
            # falling back to the rough message estimate here overwrote the
            # request-time figure with a number several times too low (Forge
            # was told ~6% and ~62% while the log said 85%/86%).
            pressure = getattr(engine, "current_pressure", lambda: None)()
            ctx_len = getattr(engine, "context_length", 0) or 0
            if pressure and ctx_len:
                preflight, pbasis = pressure
                live = preflight / ctx_len
                store.set_usage(session_id, live, tokens=preflight,
                                context_length=ctx_len, basis=pbasis,
                                soft=engine.soft_ratio, hard=engine.hard_ratio)
                store.set_urgent(session_id,
                                 live >= getattr(engine, "urgent_ratio", URGENT_USAGE))
            return {"content": _marker()}
        return None

    usage, tokens, basis = _estimate_usage(engine, conversation_history)
    if usage >= engine.soft_ratio:
        # One entry point for every trigger so each request is logged and
        # ledgered identically (engine.request_handoff).
        engine.request_handoff(usage, "turn_start", tokens,
                               session_id=session_id, basis=basis)
        return {"content": _marker()}

    return None


# -- DELIVERY --------------------------------------------------------------

def pre_llm_call_handler(session_id: str = "", **kwargs) -> Optional[Dict[str, Any]]:
    """Inject the handoff instruction into the USER message.

    Returns ``{"context": ...}``; Hermes appends it to the user turn. This is the
    escalation that makes the automatic path actually convert — the same reason
    the manual ``/self-handoff`` skill works and an ambient system-prompt nudge
    does not.
    """
    if not session_id:
        return None
    # Permanent diagnostic (2026-10-18): confirms this hook is invoked on
    # this host and identifies the turn being processed.
    logger.info("Handoff: pre_llm_call fired for %s (msg %.60r)", session_id,
                str(kwargs.get("user_message") or ""))

    # pre_llm_call gets no `agent`, so a forked review turn can't be identified
    # structurally — but it is recognisable by its harness prompt. Without this,
    # a legitimately-authoring parent would inject "write your handoff now" into
    # the *reviewer's* turn and the reviewer would try to write one.
    user_message = kwargs.get("user_message") or ""
    text = str(user_message).lower()
    if _REVIEW_PROMPT_MARKER in text:
        return None

    # No `agent` here — reach the shared state directly. Every engine deep-copy
    # and both hooks operate on the same module-level dict.
    from .state import HandoffStore

    store = HandoffStore()
    # Live-session hint for engine self-heal (engine._try_rebind_from_live_session):
    # a copy built without on_session_start must not stay blind forever.
    store.note_live_session(session_id)
    # Lane liveness for the prior-handoff pointer (see _touch_lane_stamp).
    _touch_lane_stamp(store, session_id)
    # Manual trigger: a /self-handoff skill turn IS the request (see
    # _SELF_HANDOFF_INVOCATION). Record it, then let delivery proceed — the
    # skill's own directive and this instruction ask for the same thing.
    if all(m in text for m in _SELF_HANDOFF_INVOCATION) and \
            store.get_phase(session_id) == PHASE_NORMAL:
        store.set_phase(session_id, PHASE_AUTHORING)
        logger.info("Handoff: /self-handoff skill turn detected for %s - "
                    "session moved to 'authoring'; instruction delivered.", session_id)
    if store.get_phase(session_id) == PHASE_NORMAL:
        _turn_start_detect(store, session_id)

    pointer = _prior_handoff_pointer(store, session_id)

    if store.get_phase(session_id) != PHASE_AUTHORING:
        return {"context": pointer} if pointer else None

    instruction = _instruction(store.get_usage(session_id),
                               store.get_urgent(session_id),
                               store.get_last_handoff(session_id),
                               store.get_usage_detail(session_id),
                               doc_tokens=_doc_budget_for(store, session_id))
    if pointer:
        return {"context": pointer + "\n\n" + instruction}
    return {"context": instruction}


# -- Enforced authoring transaction (tool lockout + output clamp) ------------
#
# The live failure this pins (Dec 2026, session d1d95e3ec42c): the instruction
# is delivered only at user-turn start, but a research turn can cross soft AND
# hard between two turns (~60K tokens/minute of tool output observed). The
# agent never saw the ask; the host's in-turn compressor truncated lossily four
# times in one session. Fix: once usage crosses the engage point while the
# transaction is live — default the URGENT tier (where the instruction already
# says STOP), overridable via context.handoff.enforce_ratio — the transaction is
# FORCED: research tools are refused at
# pre_tool_call (the agent cannot spike the context further) and remaining
# LLM calls are clamped (llm_request middleware) so the authoring itself fits
# the reserve below the hard net. Whitelisted tools always pass, so a
# cooperative agent is never punished; uncorroborated estimates never engage
# enforcement (state.enforced_usage). The engage default moved from 0.90 to the
# urgent tier after Dec-11: agents kept burning the 0.75->0.90 band with
# big-result research calls (two ~20K-token patch results in one API gap jumped
# 0.87 -> 1.045) and the lockout never got a call to refuse.

ENFORCE_TOOLS_WHITELIST = frozenset({
    "finalize_handoff",   # the exit from the transaction
    "write_file", "patch",  # authoring the document
    "read_file", "skill_view", "memory",  # cheap lookups at authoring time
})


def _doc_budget_for(store: Any, session_id: str) -> Optional[int]:
    """Session-accurate document ceiling in tokens, or None when no context
    length is known yet. Ratios come from the settings stash; W comes from the
    session's own reading so interleaved models cannot race the global."""
    settings = store.get_engine_settings() or {}
    if "doc_ratio" not in settings:
        return None
    ctx = 0
    reading = store.get_real_reading_full(session_id)
    if reading:
        ctx = reading.get("ctx") or 0
    if not ctx:
        ctx = (store.get_usage_detail(session_id) or {}).get("context_length") or 0
    if not ctx:
        return None
    return doc_budget(ctx, settings.get("doc_ratio"),
                      settings.get("doc_min_tokens", 2048),
                      settings.get("doc_max_tokens", 16384))


def _engage(store: Any, session_id: str, usage: float, ctx: int,
            settings: Dict[str, Any]) -> None:
    """One-time bookkeeping when an enforcement episode begins."""
    if store.is_enforced(session_id):
        return
    store.set_enforced(session_id, True)
    enforce = settings.get("enforce") or 0.90
    logger.info(
        "Handoff: ENFORCING authoring for %s — context at %.0f%% (>= %.0f%%); "
        "research tools locked until finalize_handoff.",
        session_id, usage * 100, enforce * 100)
    home = settings.get("hermes_home")
    write_event(Path(home) / "handoffs" if home else None, session_id,
                "handoff_enforced", context_length=ctx,
                usage=round(usage, 4), enforce=enforce)


def pre_tool_call_handler(tool_name: str = "", session_id: str = "",
                          **kwargs) -> Optional[Dict[str, Any]]:
    """Refuse research tool calls while an enforced authoring episode runs.

    Fires on EVERY tool call in the process, so the fast path (no session /
    phase normal / usage below `enforce` / whitelisted tool) must stay cheap
    and allocation-free. The background-review fork shares the parent's
    session_id and cannot be identified here (no `agent`); its skill-update
    tools are whitelisted, so worst case a reviewer loses one research call
    while the parent is authoring under lockout.
    """
    if not session_id:
        return None
    from .state import HandoffStore
    store = HandoffStore()
    store.note_live_session(session_id)  # engine self-heal hint (see hook top)
    # Lane liveness stamp (throttled dict lookup on the hot path).
    _touch_lane_stamp(store, session_id)
    usage = enforced_usage(store, session_id)
    if usage is None:
        return None
    if not tool_name or tool_name in ENFORCE_TOOLS_WHITELIST:
        if store.is_enforced(session_id):
            store.reset_block_count(session_id)
        return None

    settings = store.get_engine_settings() or {}
    reading = store.get_real_reading_full(session_id)
    ctx = (reading or {}).get("ctx") or (
        store.get_usage_detail(session_id) or {}).get("context_length") or 0
    _engage(store, session_id, usage, ctx, settings)
    count = store.bump_block_count(session_id)
    doc = _doc_budget_for(store, session_id)

    budget = (f" Document <= {doc:,} tokens." if doc else "")
    if count > 3:
        message = (f"🛑 HANDOFF STILL LOCKED ({count} calls refused): context "
                   f"is at {usage * 100:.0f}% and the transcript is about to be "
                   f"truncated at the hard limit. Write the handoff NOW with "
                   f"write_file and call finalize_handoff.{budget}")
    else:
        message = (f"🔒 HANDOFF ENFORCED: context at {usage * 100:.0f}%. "
                   f"Tools are locked until you call finalize_handoff — write "
                   f"your handoff document now (minimal reasoning; capture "
                   f"in-progress state, do not finish the task).{budget} "
                   f"(refused: {tool_name})")
    home = settings.get("hermes_home")
    write_event(Path(home) / "handoffs" if home else None, session_id,
                "handoff_blocked", context_length=ctx,
                tool=tool_name, count=count)
    return {"action": "block", "message": message}


def llm_request_middleware(request: Any = None, session_id: str = "",
                           **kwargs) -> Optional[Dict[str, Any]]:
    """Clamp per-call max_tokens for an enforced authoring episode.

    ``max_tokens`` covers thinking + prose + tool-call arguments combined, so
    one clamp bounds the whole transaction; the reserve above the enforce point
    (10% of the window by default) is sized for it. Returns None (unchanged
    request, no copy) unless the clamp actually lowers the figure.
    """
    if not isinstance(request, dict) or not session_id:
        return None
    from .state import HandoffStore
    store = HandoffStore()
    usage = enforced_usage(store, session_id)
    if usage is None:
        return None
    settings = store.get_engine_settings() or {}
    ratio = settings.get("authoring_clamp_ratio") or 0.08
    reading = store.get_real_reading_full(session_id)
    ctx = (reading or {}).get("ctx") or (
        store.get_usage_detail(session_id) or {}).get("context_length") or 0
    if not ctx:
        return None
    _engage(store, session_id, usage, ctx, settings)
    clamp = int(ratio * ctx)
    if clamp <= 0:
        return None
    current = request.get("max_tokens")
    new = min(current, clamp) if current else clamp
    if current is not None and new >= current:
        return None
    return {"request": {**request, "max_tokens": new}}


# -- Turn-start detection (fork fix, 2026-11-01) -----------------------------
#
# Live failure this pins: the system_prompt DETECTION hook is not registered on
# every host (host-version-dependent VALID_HOOKS), and the WebUI host may not
# consult should_compress between turns. A session then starts a turn at 80%+
# with phase still 'normal' and is never asked; it dies at "no room to answer"
# (Nov-1 WebUI session, 215,914/216,064). pre_llm_call fires on EVERY user
# turn, so detection moves here: the shared store holds the provider's last
# reading plus the window it was measured against; if that already sits above
# soft, request and deliver in the same call.

def _turn_start_detect(store: Any, session_id: str) -> None:
    full = store.get_real_reading_full(session_id)
    if not full:
        return
    prompt, ctx = full.get("prompt", 0), full.get("ctx", 0)
    if not prompt or not ctx:
        return
    settings = store.get_engine_settings() or {}
    soft = settings.get("soft") or DEFAULT_SOFT_RATIO
    hard = settings.get("hard") or 0.0
    urgent_ratio = settings.get("urgent") or max(soft, URGENT_USAGE)
    usage = prompt / ctx
    if usage < soft:
        return
    store.set_usage(session_id, usage, tokens=prompt, context_length=ctx,
                    basis="provider_reported", soft=soft, hard=hard)
    store.set_urgent(session_id, usage >= urgent_ratio)
    store.set_phase(session_id, PHASE_AUTHORING)
    logger.info(
        "Handoff: turn start at %.0f%% (~%s/%s tokens, provider's last reading) "
        "for %s — requesting a self-handoff via turn_start detection "
        "(instruction injected into the user turn).",
        usage * 100, f"{prompt:,}", f"{ctx:,}", session_id)
    home = settings.get("hermes_home")
    write_event(Path(home) / "handoffs" if home else None, session_id,
                "handoff_requested", source="turn_start", tokens=prompt,
                usage=round(usage, 4), basis="provider_reported",
                context_length=ctx)


# -- New-session pointer (fork fix, 2026-11-01) ------------------------------
#
# In-process state is keyed by session_id: when a session dies at the wall
# without finalizing, the NEXT session (fresh id) inherits nothing — the
# master's "new sessions don't continue with the handoff doc". finalize/swap
# persist <handoff_dir>/last-handoff.json; the first turn of a genuinely new
# session gets a one-line pointer to it. A prior, not authority.

PRIOR_POINTER_MAX_AGE_S = 72 * 3600

# -- Lane liveness gate (fork fix, 2026-12-13) --------------------------------
#
# last-handoff.json is profile-global, so the pointer above fired for EVERY
# new session inside the TTL — including while the authoring session was
# still mid-task, each of its swaps re-arming the record. An unrelated new
# session then read the live lane's document: wasted time and tokens. The
# pointer is a dead-lane net, so gate it on liveness. Both hooks stamp
# <handoff_dir>/live/<session_id> (throttled to one touch/minute); while the
# record's author has stamped within LANE_ALIVE_IDLE_S the lane is alive and
# the pointer stays hidden. Stamps live on disk because the gateway process
# and the WebUI container are separate processes sharing one ~/.hermes.
# Once the lane falls silent past the window, the net works exactly as
# before: the next new session inherits the pointer to the last finalized doc.
#
# -- Pointer ownership / claim gate (fork fix, 2026-12-26) -------------------
#
# A dead lane still broadcast its document to EVERY new session inside the
# 72h TTL: unrelated chats read a concluded session's handoff, and two new
# sessions could both read the same prior. The record now carries `claimed_by`
# on disk and each session records the author it inherited (`parent_session_id`
# in state.py, also stamped into its own future record). Exactly one session
# claims a record; a session already bound to another lineage sees nothing.
# The pointer text also names the author session, the task slug, and an
# explicit READ / IGNORE rule so the criterion is visible, not implicit.

LANE_STAMP_DIRNAME = "live"
LANE_STAMP_THROTTLE_S = 60.0
LANE_ALIVE_IDLE_S = 15 * 60.0
LANE_STAMP_PRUNE_S = 7 * 24 * 3600
_LANE_STAMP_TRACK_MAX = 512

_lane_stamped_at: Dict[str, float] = {}  # per-process touch throttle
_lane_pruned_at = 0.0


def _handoff_dir_for(store: Any) -> Path:
    settings = store.get_engine_settings() or {}
    home = (settings.get("hermes_home") or os.environ.get("HERMES_HOME")
            or str(Path.home() / ".hermes"))
    return Path(home) / "handoffs"


def _lane_stamp_name(session_id: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in session_id)


def _touch_lane_stamp(store: Any, session_id: str) -> None:
    """Best-effort per-session liveness stamp, at most one touch per minute.

    Callers are hot paths (every user turn, every tool call): the throttle
    check must stay a dict lookup, and no I/O error may escape.
    """
    global _lane_pruned_at
    now = time.time()
    if _lane_stamped_at.get(session_id, 0.0) + LANE_STAMP_THROTTLE_S > now:
        return
    _lane_stamped_at[session_id] = now
    if len(_lane_stamped_at) > _LANE_STAMP_TRACK_MAX:
        cutoff = now - 4 * 3600
        for sid in [s for s, t in _lane_stamped_at.items()
                    if t < cutoff and s != session_id]:
            _lane_stamped_at.pop(sid, None)
    try:
        lane_dir = _handoff_dir_for(store) / LANE_STAMP_DIRNAME
        lane_dir.mkdir(parents=True, exist_ok=True)
        with open(lane_dir / _lane_stamp_name(session_id), "a"):
            os.utime(lane_dir / _lane_stamp_name(session_id), None)
        if _lane_pruned_at + 3600 < now:
            _lane_pruned_at = now
            for p in lane_dir.iterdir():
                try:
                    if now - p.stat().st_mtime > LANE_STAMP_PRUNE_S:
                        p.unlink()
                except OSError:
                    pass
    except OSError:
        pass  # liveness is a hint, never a failure


def _lane_is_alive(store: Any, author_session_id: str) -> bool:
    """True while the authoring session stamped within LANE_ALIVE_IDLE_S."""
    if not author_session_id:
        return False
    try:
        stamp = (_handoff_dir_for(store) / LANE_STAMP_DIRNAME
                 / _lane_stamp_name(author_session_id))
        return time.time() - stamp.stat().st_mtime < LANE_ALIVE_IDLE_S
    except OSError:
        return False  # no stamp (pre-fix author or pruned): show the pointer


def _claim_prior_handoff_record(record_path: Path, rec: Dict[str, Any],
                                session_id: str) -> bool:
    """Claim `record_path` for `session_id`; True only if this session won.

    Called while holding `prior_record_lock` (gateway and WebUI container are
    separate processes). Still re-reads before an atomic replace, and refuses a
    claim if the record was superseded or another session claimed it first.
    Best-effort: ownership is a hint, never a failure.
    """
    try:
        fresh = json.loads(record_path.read_text(encoding="utf-8"))
        if not isinstance(fresh, dict):
            return False
        if (fresh.get("session_id") != rec.get("session_id")
                or fresh.get("ts") != rec.get("ts")):
            return False
        if fresh.get("claimed_by") and fresh.get("claimed_by") != session_id:
            return False
        fresh["claimed_by"] = session_id
        atomic_write_json(record_path, fresh)
        return True
    except (OSError, ValueError):
        return False


def _prior_handoff_pointer(store: Any, session_id: str) -> Optional[str]:
    if store.get_prior_pointer_shown(session_id):
        return None
    if store.get_swapped_at(session_id):
        return None                            # this lineage already swapped
    settings = store.get_engine_settings() or {}
    home = (settings.get("hermes_home") or os.environ.get("HERMES_HOME")
            or str(Path.home() / ".hermes"))
    record_path = Path(home) / "handoffs" / "last-handoff.json"
    # Hold the cross-process lock across the whole check + claim so two new
    # sessions starting in different processes cannot both claim the record.
    # `shown` is set only when a pointer is actually emitted (QA P2): a first
    # turn arriving while the author lane is still alive must not burn it.
    with prior_record_lock(record_path.parent):
        try:
            rec = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(rec, dict):
            return None
        author_id = str(rec.get("session_id") or "")
        if author_id == session_id:
            return None
        try:
            age = time.time() - float(rec.get("ts", 0))
        except (TypeError, ValueError):
            return None
        if age > PRIOR_POINTER_MAX_AGE_S or age < 0:
            return None
        if _lane_is_alive(store, author_id):
            return None  # the authoring lane is still working — not a dead lane
        claimed_by = rec.get("claimed_by")
        if claimed_by and claimed_by != session_id:
            return None  # another session already inherited this handoff
        bound_author = store.get_prior_pointer_author(session_id)
        if bound_author and bound_author != author_id:
            return None  # this session belongs to a different lineage
        claimed = _claim_prior_handoff_record(record_path, rec, session_id)
        if not claimed:
            # Distinguish a lost race / superseded record from a read-only
            # record that simply could not be stamped.
            try:
                fresh = json.loads(record_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            if not isinstance(fresh, dict) or fresh.get("claimed_by") != session_id:
                if (fresh.get("session_id") == rec.get("session_id")
                        and fresh.get("ts") == rec.get("ts")
                        and not fresh.get("claimed_by")):
                    claimed = False  # advisory fallback
                else:
                    return None
        store.set_prior_pointer_shown(session_id)
        store.set_prior_pointer_author(session_id, author_id)
        slug = rec.get("slug") or (Path(str(rec.get("path") or "")).stem
                                   or "(unknown task)")
        doc_path = rec.get("path") or "(unknown path)"
        age_h = max(0, int(age // 3600))
        if claimed:
            return (f"[Prior handoff pointer: {session_id} is the heir to session "
                    f"{author_id}'s handoff for \"{slug}\" at {doc_path} "
                    f"({age_h}h old, author lane quiet). READ if continuing "
                    "that task; otherwise IGNORE (unrelated session) — a "
                    "historical prior, not authority.]")
        return (f"[Prior handoff pointer: session {author_id} wrote \"{slug}\" at "
                f"{doc_path} ({age_h}h old, author lane quiet). READ only if this "
                "session continues that task; otherwise IGNORE (unrelated session) "
                "— a historical prior, not authority.]")


# -- Text ------------------------------------------------------------------

def _marker() -> str:
    """Short, hash-stable system-prompt marker. The imperative lives in the
    user-message injection; this only keeps the state visible in context."""
    return (
        "[Context handoff pending: this session has crossed its handoff threshold. "
        "Write your successor handoff and call `finalize_handoff` — see the "
        "instruction in the current turn.]"
    )


def _usage_phrase(usage: float, detail: Optional[Dict[str, Any]] = None) -> str:
    """Say plainly what the percentage is a percentage OF, and how it was got.

    "~62% of its context window" left an agent unable to tell whether that was
    tokens, a message count, or a fraction of some threshold. Name the token
    figure, the window it is measured against, and whether it is the provider's
    own count or an estimate - and when the host's raw estimate was discounted,
    show both, so the agent never meets two "measured" numbers for one session.
    """
    pct = int(round(usage * 100))
    d = detail or {}
    tokens = int(d.get("tokens") or 0)
    ctx = int(d.get("context_length") or 0)
    if not tokens or not ctx:
        return f"at ~{pct}% of the model's context window"
    pct = int(round(tokens / ctx * 100))
    window = f"{pct}% of the model's {ctx:,}-token context window"
    reported = int(d.get("reported") or 0)
    if d.get("basis") == "provider_reported":
        phrase = (f"{tokens:,} tokens (the provider's own prompt-token count from "
                  f"its latest response) — {window}")
    else:
        who = "the host's" if d.get("basis") == "host_estimate" else "an engine"
        phrase = (f"an estimated ~{tokens:,} tokens ({who} estimate, not a "
                  f"provider count; the true size may differ) — {window}")
    if reported and reported >= tokens * 1.5:
        phrase += (f". The host's raw pre-send estimate was ~{reported:,} tokens, "
                   "but the messages do not measure up to that, so it was "
                   "discounted")
    return phrase


def _thresholds_phrase(detail: Optional[Dict[str, Any]]) -> str:
    d = detail or {}
    soft, hard = d.get("soft") or 0, d.get("hard") or 0
    if not soft or not hard:
        return ""
    return (f" A handoff is requested at {int(round(soft * 100))}% of the window; "
            f"the hard safety truncation fires at {int(round(hard * 100))}%.")


def _instruction(usage: float, urgent: bool, prior: Optional[str] = None,
                 detail: Optional[Dict[str, Any]] = None,
                 doc_tokens: Optional[int] = None) -> str:
    phrase = _usage_phrase(usage, detail)
    limits = _thresholds_phrase(detail)

    if urgent:
        head = (
            f"🛑 STOP — CONTEXT HANDOFF REQUIRED NOW. This session's context is {phrase}, "
            f"and is approaching its hard limit.{limits} If you hit it, "
            "there is no graceful summary: the transcript is chopped to the last handful "
            "of messages and everything else is lost. Do not continue the current task."
        )
        pause = (
            "Do this THIS TURN, before anything else. If you are mid-step, that is fine "
            "and expected — capture the in-progress state in the handoff itself rather "
            "than trying to finish first."
        )
    else:
        head = (
            f"⚠️ CONTEXT HANDOFF REQUESTED. This session's context is {phrase}.{limits} "
            "Rather than let it drift into a lossy truncation, hand off to a "
            "fresh instance of yourself now."
        )
        pause = (
            "Finish only what is needed to leave a clean state — do not start anything "
            "new — then do this before continuing."
        )

    prior_block = ""
    if prior:
        prior_block = f"""\n\nYour PREVIOUS handoff (from the last reset) is included below. This new document
supersedes it — carry forward anything still relevant: the objective, standing
decisions, unresolved work, blocked items, and still-live traps. Drop only what
is finished and no longer needed. You are NOT starting from nothing; you are
updating a prior.\n\n<prior-handoff>\n{prior}\n</prior-handoff>"""

    template_block = f"""
Write to this EXACT structure — keep every section, even when empty:

{HANDOFF_TEMPLATE}""" if HANDOFF_TEMPLATE else ""

    budget_block = (
        f"\nBudget: keep the document under {doc_tokens:,} tokens — minimal\n"
        "reasoning, write it directly.\n" if doc_tokens else ""
    )

    return f"""{head}

{pause}
{budget_block}
1. Write a COMPLETE successor handoff. Follow your `writing-a-self-handoff` skill
   for the craft — lead with the traps, pointer recoverable state, flag judgment
   calls, name your loose ends — but fit the result to the structure below so
   it stays consistent across resets.{template_block}{prior_block}
2. Save it to a markdown file using your file-editing tools.
3. Call the `finalize_handoff` tool with `confirm: true` and `path:` set to the
   exact file you wrote.
4. Then continue the task you were working on, in this same turn. The session
   resets into a fresh context seeded with your handoff plus your most recent
   turns at your very next step, so carry straight on — do not stop to wait for
   a user message.

This document is the primary thing that crosses the reset. Everything you
learned here that isn't in it is lost."""
