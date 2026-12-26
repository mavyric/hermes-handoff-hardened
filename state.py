"""In-process per-session handoff state.

The state is tiny — per session: a phase, the authored handoff's path, and a
swap counter — and it only needs to live for the span of a handoff inside a
running gateway. So it lives in a module-level dict guarded by a lock, not a
database.

Why a module global works despite Hermes deep-copying the engine per agent:
the copies (and the system_prompt hook) all import THIS module, so they share
this one ``_STATE`` dict. ``HandoffStore`` instances are stateless facades over
it — deep-copying one copies nothing that matters.

Namespace pin (2026-10-19): that premise broke in live use. When the same
directory is both an enabled plugin and the selected ``context.engine``,
Hermes imports it TWICE under different package names — ``hermes_plugins.<name>``
(the hook surfaces) and ``_hermes_user_context_engine.<name>`` (the live
engine, see plugins/context_engine/__init__.py) — and each copy used to get
its OWN ``_STATE``. The engine's 'authoring' phase was then invisible to the
delivery hook (the instruction never reached a user turn) and ``finalize_handoff``
was gated to 'not_requested' forever: 0 finalizations, 0 swaps; every request
ended in lossy truncation. The dict and lock are therefore anchored on
``builtins``, the one module every in-process import shares. This requires the
engine and hooks to run in the SAME process (the current ``plugins.isolation``
default); a future 'host' isolation would need a file- or socket-backed store.

Deliberately NOT persistent: if the gateway restarts mid-handoff the state is
lost, which is harmless — just re-trigger ``/self-handoff``. The handoff
*documents* the agent writes are ordinary files and are unaffected.
"""

import builtins
import contextlib
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

try:  # POSIX cross-process lock; claimed pointer is shared by gateway + WebUI
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None

PHASE_NORMAL = "normal"
PHASE_AUTHORING = "authoring"
PHASE_READY = "ready"

# Anchor on `builtins` so every copy of this module — no matter which package
# namespace imported it (plugin system, context-engine loader, test harness) —
# binds to the SAME dict and lock. See module docstring for the live failure.
_ANCHOR = "_hermes_handoff_shared_state"
_shared = getattr(builtins, _ANCHOR, None)
if _shared is None:
    _shared = {"lock": threading.Lock(), "state": {}}
    setattr(builtins, _ANCHOR, _shared)

_LOCK = _shared["lock"]
_STATE: Dict[str, dict] = _shared["state"]


@contextlib.contextmanager
def prior_record_lock(handoff_dir: Any):
    """Cross-process exclusive lock around last-handoff.json read-modify-write.

    The gateway and the WebUI container are separate processes on the same
    ~/.hermes, so an in-process lock cannot prevent two sessions from claiming
    the same pointer simultaneously. Best-effort: lock failure never fails a
    turn.
    """
    if fcntl is None:
        yield
        return
    try:
        base = Path(handoff_dir) if not isinstance(handoff_dir, Path) else handoff_dir
        base.mkdir(parents=True, exist_ok=True)
        with open(base / "last-handoff.lock", "a+") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        yield  # ownership is a hint, never a failure


def atomic_write_json(path: Any, payload: dict) -> None:
    """Atomically replace a JSON file so concurrent readers never see a torn write."""
    target = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=".last-handoff-", suffix=".tmp",
                               dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _entry(session_id: str) -> dict:
    e = _STATE.get(session_id)
    if e is None:
        e = {"phase": PHASE_NORMAL, "handoff_path": None, "swap_count": 0,
             "usage": 0.0, "urgent": False, "last_handoff": None,
             "usage_detail": None, "swapped_at": None,
             "accepted_content": None,
             "block_count": 0, "enforced": False}
        _STATE[session_id] = e
    return e


def doc_budget(context_length: int, doc_ratio: float,
               doc_min_tokens: int, doc_max_tokens: int) -> int:
    """Handoff document ceiling: ``doc_ratio * W`` clamped to
    ``[doc_min_tokens, doc_max_tokens]``. Pure so engine.py and hook.py share
    one formula (the two module copies must never disagree on the budget)."""
    if not context_length:
        return doc_max_tokens
    return max(doc_min_tokens, min(doc_max_tokens,
                                   int(doc_ratio * context_length)))


def enforced_usage(store: "HandoffStore", session_id: str):
    """Usage (0..1) when the enforced authoring transaction is ACTIVE.

    Active means: phase is 'authoring' AND the best available reading is
    corroborated (provider-reported or engine-measured — a bare host estimate
    may never trigger enforcement, same corroboration posture as
    should_compress) AND it sits at or above ``enforce`` in the settings stash.

    Returns the usage when enforced, else None. Lives here because the
    pre_tool_call hook AND the llm_request middleware must reach the identical
    verdict from identical data (neither sees an engine).
    """
    if store.get_phase(session_id) != PHASE_AUTHORING:
        return None
    settings = store.get_engine_settings() or {}
    enforce = settings.get("enforce") or 0.90
    usage = None
    reading = store.get_real_reading_full(session_id)
    if reading and reading.get("prompt") and reading.get("ctx"):
        usage = reading["prompt"] / reading["ctx"]
    else:
        detail = store.get_usage_detail(session_id) or {}
        basis = detail.get("basis")
        if (basis and basis != "host_estimate"
                and detail.get("tokens") and detail.get("context_length")):
            usage = detail["tokens"] / detail["context_length"]
    if usage is None or usage < enforce:
        return None
    return usage


class HandoffStore:
    """Stateless facade over the shared, in-process handoff-state dict."""

    def ensure_session(self, session_id: str) -> None:
        with _LOCK:
            _entry(session_id)

    def get_phase(self, session_id: str) -> str:
        with _LOCK:
            return _entry(session_id)["phase"]

    def set_phase(self, session_id: str, phase: str) -> None:
        with _LOCK:
            e = _entry(session_id)
            e["phase"] = phase
            if phase == PHASE_NORMAL:
                # A new cycle must not inherit the last cycle's measured
                # figure, path, or accepted text — nor an enforcement episode.
                e["usage_detail"] = None
                e["handoff_path"] = None
                e["accepted_content"] = None
                e["block_count"] = 0
                e["enforced"] = False

    def get_handoff_path(self, session_id: str) -> Optional[str]:
        with _LOCK:
            return _entry(session_id)["handoff_path"]

    def set_handoff_path(self, session_id: str, path: Optional[str]) -> None:
        with _LOCK:
            _entry(session_id)["handoff_path"] = path

    def get_accepted_content(self, session_id: str) -> Optional[str]:
        """The exact text validated at finalize; the swap uses THIS, not the file."""
        with _LOCK:
            return _entry(session_id).get("accepted_content")

    def set_accepted_content(self, session_id: str, content: Optional[str]) -> None:
        with _LOCK:
            _entry(session_id)["accepted_content"] = content

    def get_usage(self, session_id: str) -> float:
        """Context usage (0..1) recorded when authoring was triggered.

        Written by the system_prompt hook (which can see the engine) and read by
        the pre_llm_call hook (which cannot) to pick the urgency of the injected
        instruction.
        """
        with _LOCK:
            return _entry(session_id).get("usage", 0.0)

    def set_usage(self, session_id: str, usage: float, tokens: int = 0,
                  context_length: int = 0, basis: Optional[str] = None,
                  soft: float = 0.0, hard: float = 0.0,
                  reported: int = 0) -> None:
        """Record how full the context is, and where that number came from.

        ``basis`` is ``"provider_reported"`` (the API's own prompt_tokens -
        the only truly measured figure), ``"host_estimate"`` (a rough or stored
        figure from the host: preflight estimate, gateway hygiene) or
        ``"engine_estimate"`` (ours, or the host's figure capped by what the
        messages measure). ``reported`` is the host's raw figure when it
        differs, so the text can show both. A provider-reported figure is never
        displaced by an estimate: the instruction text must not quietly swap the
        real number for a cruder one.
        """
        with _LOCK:
            e = _entry(session_id)
            old = e.get("usage_detail")
            if (old and old.get("basis") == "provider_reported"
                    and basis != "provider_reported"):
                return
            e["usage"] = usage
            e["usage_detail"] = {"tokens": int(tokens or 0),
                                 "context_length": int(context_length or 0),
                                 "basis": basis, "soft": soft, "hard": hard,
                                 "reported": int(reported or 0)}

    def get_usage_detail(self, session_id: str) -> dict:
        """``{usage, tokens, context_length, basis, soft, hard}`` for the text."""
        with _LOCK:
            e = _entry(session_id)
            return {"usage": e.get("usage", 0.0), "tokens": 0, "context_length": 0,
                    "basis": None, "soft": 0.0, "hard": 0.0,
                    **(e.get("usage_detail") or {})}

    def get_urgent(self, session_id: str) -> bool:
        """Whether the injected instruction should use the stop-now tier.

        Decided by the detection hook (which can see the engine's configured
        ``urgent_ratio``) and carried here because the delivery hook receives no
        ``agent`` and therefore cannot read the threshold itself.
        """
        with _LOCK:
            return bool(_entry(session_id).get("urgent", False))

    def set_urgent(self, session_id: str, urgent: bool) -> None:
        with _LOCK:
            _entry(session_id)["urgent"] = bool(urgent)

    def get_swap_count(self, session_id: str) -> int:
        with _LOCK:
            return _entry(session_id)["swap_count"]

    def increment_swap_count(self, session_id: str) -> None:
        with _LOCK:
            _entry(session_id)["swap_count"] += 1

    def get_last_handoff(self, session_id: str) -> Optional[str]:
        """The content of the handoff from the most recent swap.

        Feeds the layered-prior lift: when the agent next authors a handoff, it
        receives this as its predecessor document so still-relevant objectives,
        decisions, and work carry forward across swaps instead of starting cold.
        """
        with _LOCK:
            return _entry(session_id).get("last_handoff")

    def set_last_handoff(self, session_id: str, content: Optional[str]) -> None:
        with _LOCK:
            _entry(session_id)["last_handoff"] = content

    def get_swapped_at(self, session_id: str) -> Optional[float]:
        with _LOCK:
            return _entry(session_id).get("swapped_at")

    def mark_swapped(self, session_id: str) -> None:
        with _LOCK:
            e = _entry(session_id)
            e["swap_count"] += 1
            e["swapped_at"] = time.time()

    def inherit(self, old_session_id: str, new_session_id: str) -> None:
        """Carry lineage state across a host session-id rotation.

        Hermes mints a new session_id on every compaction (swap or truncation)
        and tells the engine via ``on_session_start(boundary_reason=
        "compression", old_session_id=...)``. Everything keyed by session_id
        that must outlive the swap — the layered prior, the swap count and the
        swap time used to spot chained handoffs — moves with it. Phase, usage
        and urgency deliberately do not: the new session starts normal.
        """
        if old_session_id == new_session_id:
            return
        with _LOCK:
            old = _STATE.get(old_session_id)
            if old is None:
                return
            new = _entry(new_session_id)
            for key in ("last_handoff", "swapped_at", "prior_pointer_author"):
                if old.get(key) is not None and new.get(key) is None:
                    new[key] = old[key]
            if old.get("prior_pointer_shown"):
                new["prior_pointer_shown"] = True
            new["swap_count"] = max(new["swap_count"], old["swap_count"])

    def get_prior_pointer_author(self, session_id: str) -> Optional[str]:
        """Author session whose prior-handoff pointer this session claimed."""
        with _LOCK:
            return _entry(session_id).get("prior_pointer_author")

    def set_prior_pointer_author(self, session_id: str, author_id: str) -> None:
        """Bind a session to one prior-handoff lineage (claim gate)."""
        with _LOCK:
            _entry(session_id)["prior_pointer_author"] = author_id

    def set_real_reading(self, session_id: str, prompt_tokens: int, own_tokens: int,
                         context_length: int = 0) -> None:
        """Remember the provider's last prompt size for this session, paired with
        our own size of the same request. The gateway builds a fresh engine per
        message, so without this every message starts blind and falls back to the
        host's rough estimate (which under-counted Augur's 289K session as 138K).

        ``context_length`` and the timestamp (turn-start detection fix,
        2026-11-01) let the pre_llm_call hook decide turn-start pressure with no
        engine in hand — the ``system_prompt`` hook is not registered on every
        host and the host may not consult ``should_compress`` between turns."""
        with _LOCK:
            _entry(session_id)["real_reading"] = (int(prompt_tokens), int(own_tokens),
                                                  int(context_length or 0), time.time())

    def get_real_reading(self, session_id: str):
        with _LOCK:
            full = _entry(session_id).get("real_reading")
            return (full[0], full[1]) if full else None

    def get_real_reading_full(self, session_id: str):
        """``{prompt, own, ctx, ts}`` for the turn-start check in hook.py."""
        with _LOCK:
            full = _entry(session_id).get("real_reading")
            if not full:
                return None
            return {"prompt": full[0], "own": full[1],
                    "ctx": full[2] if len(full) > 2 else 0,
                    "ts": full[3] if len(full) > 3 else 0.0}

    def get_prior_pointer_shown(self, session_id: str) -> bool:
        with _LOCK:
            return bool(_entry(session_id).get("prior_pointer_shown", False))

    def set_prior_pointer_shown(self, session_id: str, value: bool = True) -> None:
        with _LOCK:
            _entry(session_id)["prior_pointer_shown"] = bool(value)

    # -- Live-session hint (self-heal for unbound engine copies) ------------

    def note_live_session(self, session_id: str) -> None:
        """Record the session the hooks are currently serving.

        The hooks receive a ``session_id`` on every user turn (pre_llm_call)
        and every tool call (pre_tool_call); an engine copy that was built
        without ``on_session_start`` (the Dec-2026 detection blackout: agent
        rebuilt through a path that skipped binding, real readings skipped
        for 8 hours, session died at 364K on a 262K window) adopts this hint
        instead of dropping its provider reading.
        """
        with _LOCK:
            _STATE["__live_session__"] = (session_id, time.time())

    def get_live_session(self, max_age_s: float):
        """``(session_id, seen_ts)`` if a hook fired within ``max_age_s``, else None."""
        with _LOCK:
            rec = _STATE.get("__live_session__")
            if not rec:
                return None
            sid, ts = rec
            if time.time() - ts > max_age_s:
                return None
            return sid, ts

    # -- Enforcement episode (tool lockout + clamp) --------------------------

    def is_enforced(self, session_id: str) -> bool:
        with _LOCK:
            return bool(_entry(session_id).get("enforced", False))

    def set_enforced(self, session_id: str, value: bool = True) -> None:
        with _LOCK:
            _entry(session_id)["enforced"] = bool(value)

    def bump_block_count(self, session_id: str) -> int:
        with _LOCK:
            e = _entry(session_id)
            e["block_count"] = int(e.get("block_count", 0)) + 1
            return e["block_count"]

    def get_block_count(self, session_id: str) -> int:
        with _LOCK:
            return int(_entry(session_id).get("block_count", 0))

    def reset_block_count(self, session_id: str) -> None:
        with _LOCK:
            _entry(session_id)["block_count"] = 0

    def set_engine_settings(self, soft: float, urgent: float, hard: float,
                            hermes_home: str = "", **enforcement: Any) -> None:
        """Process-global stash so hooks (which see no engine) know the live
        thresholds and the profile home for the ledger and pointer file.

        ``**enforcement`` carries the enforced-transaction ratios (enforce,
        authoring_clamp_ratio, doc_ratio, doc_max_tokens, doc_min_tokens).
        They are model-independent ratios/clamps; the per-model token figures
        are computed from the session's own context length so interleaved
        sessions on different models cannot race on this stash.
        """
        with _LOCK:
            _STATE["__settings__"] = {"soft": float(soft), "urgent": float(urgent),
                                      "hard": float(hard),
                                      "hermes_home": hermes_home or "",
                                      **enforcement}

    def get_engine_settings(self):
        with _LOCK:
            return _STATE.get("__settings__")

    def clear_real_reading(self, session_id: str) -> None:
        with _LOCK:
            _entry(session_id).pop("real_reading", None)

    def reset(self, session_id: str) -> None:
        with _LOCK:
            _STATE[session_id] = {
                "phase": PHASE_NORMAL, "handoff_path": None,
                "swap_count": 0, "usage": 0.0, "urgent": False,
                "last_handoff": None, "usage_detail": None,
                "swapped_at": None, "accepted_content": None,
                "block_count": 0, "enforced": False,
            }
