"""Regression tests for the handoff engine's trigger path.

Runs with plain ``python -m unittest`` (stdlib only). When hermes-agent is not
importable a minimal ``agent.context_engine`` stub stands in for the ABC; with
hermes-agent on PYTHONPATH the real base class is used.

The live failure these pin (Forge, Sep-Oct 2026): gateway *session hygiene*
fires at a hardcoded 85% of the window, BEFORE the agent turn, on a throwaway
AIAgent whose engine copy has never been consulted via should_compress(). It
calls compress() directly. With phase 'normal' the engine took the lossy
safety truncation every time, so the soft trigger (also 0.85, but only checked
at turn start) never got a turn: 37 hygiene truncations, 0 handoff requests.
"""

import importlib.util
import json
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
_HOME = tempfile.mkdtemp(prefix="handoff-test-home-")
os.environ["HERMES_HOME"] = _HOME  # never read a live profile's config.yaml

try:  # real ABC when hermes-agent is importable
    import agent.context_engine  # noqa: F401
except Exception:
    _pkg = types.ModuleType("agent")
    _pkg.__path__ = []
    _mod = types.ModuleType("agent.context_engine")

    class ContextEngine:  # minimal stand-in for the host ABC
        pass

    _mod.ContextEngine = ContextEngine
    sys.modules["agent"] = _pkg
    sys.modules["agent.context_engine"] = _mod


def _load_plugin():
    name = "handoff_plugin_under_test"
    spec = importlib.util.spec_from_file_location(
        name, REPO / "__init__.py", submodule_search_locations=[str(REPO)]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return (mod, sys.modules[f"{name}.engine"], sys.modules[f"{name}.hook"],
            sys.modules[f"{name}.state"])


plugin, engine_mod, hook_mod, state_mod = _load_plugin()

CTX = 1_000_000


def _history(n=48):
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(n):
        msgs.append({"role": "user", "content": f"step {i}"})
        msgs.append({"role": "assistant", "content": f"did step {i} " + "x" * 200})
    return msgs


def _heavy(tokens, n=60):
    """A transcript that REALLY measures about ``tokens`` (n messages of equal
    size). The engine now checks the host's figure against what the messages
    measure, so tests that mean "the session is at 85%" must carry the bytes."""
    each = max(1, tokens // n) * 4
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(n // 2):
        msgs.append({"role": "user", "content": f"step {i} " + "u" * each})
        msgs.append({"role": "assistant", "content": f"did {i} " + "a" * each})
    return msgs


class HandoffTriggerTests(unittest.TestCase):
    def setUp(self):
        state_mod._STATE.clear()
        self.home = Path(tempfile.mkdtemp(prefix="handoff-test-profile-"))
        self.sid = f"sess-{self._testMethodName}"

    def _engine(self):
        """A fresh engine copy, as the host builds for every AIAgent."""
        e = engine_mod.HandoffContextEngine()
        e.on_session_start(self.sid, hermes_home=str(self.home))
        e.update_model(model="m", context_length=CTX)
        return e

    def _events(self):
        path = self.home / "handoffs" / "events.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def _phase(self):
        return state_mod.HandoffStore().get_phase(self.sid)

    # -- the live failure ------------------------------------------------

    def test_out_of_turn_compaction_below_hard_requests_handoff_instead_of_truncating(self):
        """Gateway hygiene at 85%: must NOT chop; must request the handoff."""
        e = self._engine()  # throwaway hygiene agent: should_compress never called
        msgs = _heavy(853_747)
        out = e.compress(msgs, current_tokens=853_747)

        self.assertEqual(out, msgs, "below the hard net the transcript must survive")
        self.assertFalse(any("SAFETY TRUNCATION" in str(m.get("content")) for m in out))
        self.assertEqual(self._phase(), state_mod.PHASE_AUTHORING)

        # Same turn: the delivery hook now injects the instruction into the user turn.
        injected = hook_mod.pre_llm_call_handler(session_id=self.sid, user_message="hi")
        self.assertIsNotNone(injected)
        self.assertIn("finalize_handoff", injected["context"])

        kinds = [ev["event"] for ev in self._events()]
        self.assertIn("handoff_requested", kinds)
        self.assertIn("host_compaction_deferred", kinds)

    def test_repeated_out_of_turn_compaction_while_authoring_keeps_deferring(self):
        e = self._engine()
        msgs = _heavy(860_000)
        e.compress(msgs, current_tokens=853_747)
        again = self._engine().compress(msgs, current_tokens=870_000)
        self.assertEqual(again, msgs)
        self.assertEqual(self._phase(), state_mod.PHASE_AUTHORING)

    def test_out_of_turn_count_triggered_compaction_below_soft_keeps_transcript_without_request(self):
        """Hygiene's message-count valve fires at any token level; a 30% session
        must neither be chopped nor told to hand off early."""
        e = self._engine()
        msgs = _history()
        out = e.compress(msgs, current_tokens=300_000)
        self.assertEqual(out, msgs)
        self.assertEqual(self._phase(), state_mod.PHASE_NORMAL)
        self.assertIsNone(hook_mod.pre_llm_call_handler(session_id=self.sid, user_message="hi"))

    def test_out_of_turn_compaction_with_unknown_size_goes_by_the_messages(self):
        """No figure from the host: the messages decide. A tiny history is not
        chopped; a really huge one still is."""
        e = self._engine()
        tiny = _history()
        self.assertEqual(e.compress(tiny), tiny)
        out = self._engine().compress(_heavy(1_000_000))
        self.assertTrue(any("SAFETY TRUNCATION" in str(m.get("content")) for m in out))

    # -- the safety net must stay intact ---------------------------------

    def test_out_of_turn_compaction_at_hard_still_truncates(self):
        e = self._engine()
        out = e.compress(_heavy(905_000), current_tokens=905_000)
        self.assertTrue(any("SAFETY TRUNCATION" in str(m.get("content")) for m in out))

    def test_in_turn_compaction_below_hard_still_truncates(self):
        """Error-recovery callers (413 / context overflow) run inside a turn,
        after the host consulted should_compress(). A no-op there is terminal
        ("cannot compress further"), so the engine must still shrink."""
        e = self._engine()
        e.should_compress(700_000)
        out = e.compress(_heavy(700_000), current_tokens=700_000)
        self.assertTrue(any("SAFETY TRUNCATION" in str(m.get("content")) for m in out))

    def test_forced_manual_compress_still_truncates(self):
        e = self._engine()
        out = e.compress(_history(), current_tokens=853_747, force=True)
        self.assertTrue(any("SAFETY TRUNCATION" in str(m.get("content")) for m in out))

    # -- proven path ------------------------------------------------------

    def test_ready_handoff_swaps_from_out_of_turn_caller(self):
        e = self._engine()
        doc = self.home / "h.md"
        doc.write_text("## Objective\n- keep going\n")
        state_mod.HandoffStore().set_phase(e.session_id, state_mod.PHASE_AUTHORING)
        res = json.loads(e.handle_tool_call("finalize_handoff", {"confirm": True, "path": str(doc)}))
        self.assertEqual(res["status"], "ready")
        out = self._engine().compress(_history(), current_tokens=853_747)
        self.assertTrue(any(engine_mod.SWAP_MARKER in str(m.get("content")) for m in out))
        self.assertEqual(self._phase(), state_mod.PHASE_NORMAL)
        self.assertIn("handoff_swapped", [ev["event"] for ev in self._events()])

    # -- detection where the host actually looks -------------------------

    def test_should_compress_crossing_soft_requests_handoff(self):
        """should_compress() runs before EVERY API call (turn start and mid tool
        loop); the system_prompt hook only at turn start. Detect here too."""
        e = self._engine()
        e.select_context(_heavy(860_000))
        self.assertFalse(e.should_compress(860_000))
        self.assertEqual(self._phase(), state_mod.PHASE_AUTHORING)

    def test_should_compress_below_soft_stays_normal(self):
        e = self._engine()
        self.assertFalse(e.should_compress(500_000))
        self.assertEqual(self._phase(), state_mod.PHASE_NORMAL)

    # -- loud failure ----------------------------------------------------

    def test_lossy_truncation_is_recorded_and_says_whether_a_handoff_was_requested(self):
        e = self._engine()
        e.should_compress(950_000)  # burst straight past soft AND hard
        out = e.compress(_heavy(950_000), current_tokens=950_000)
        trunc = [ev for ev in self._events() if ev["event"] == "lossy_truncation"]
        self.assertEqual(len(trunc), 1)
        self.assertIn("handoff_requested", trunc[0])
        self.assertEqual(trunc[0]["tokens"], 950_000)
        note = next(m for m in out if "SAFETY TRUNCATION" in str(m.get("content")))
        self.assertNotIn("before a handoff document was completed", note["content"])


class _FakeAgent:
    """What the system_prompt hook sees: an agent exposing its engine copy."""

    def __init__(self, engine):
        self.context_compressor = engine
        self._persist_disabled = False


def _big_tool_round(i, args_chars=0, result_chars=0, api_content_chars=0):
    """An assistant tool call + its result. The bulk can sit in fields other
    than ``content`` (tool_call arguments, the api_content sidecar) — the host
    sends and counts those, so the tail budget must too."""
    call = {"id": f"call_{i}", "type": "function",
            "function": {"name": "write_file", "arguments": "a" * args_chars}}
    asst = {"role": "assistant", "content": "", "tool_calls": [call]}
    res = {"role": "tool", "tool_call_id": f"call_{i}", "content": "r" * result_chars}
    if api_content_chars:
        asst["api_content"] = "z" * api_content_chars
    return [asst, res]


def _tokens(msgs):
    return sum(engine_mod._message_tokens(m) for m in msgs if m.get("role") != "system")


class BoundedTailTests(unittest.TestCase):
    """Forge, 2026-10-05: handoff 1 swapped 102 messages for 13 'recent' ones
    logged as ~8,000 tokens; minutes later that session was 16 messages and
    ~1.19M tokens. The tail budget counted only ``content``, so the retained
    tail restarted the session at or above soft and handoffs chained."""

    def setUp(self):
        state_mod._STATE.clear()
        self.home = Path(tempfile.mkdtemp(prefix="handoff-test-profile-"))
        self.sid = f"sess-{self._testMethodName}"
        self.e = engine_mod.HandoffContextEngine()
        self.e.on_session_start(self.sid, hermes_home=str(self.home))
        self.e.update_model(model="m", context_length=CTX)
        self.doc = self.home / "h.md"
        self.doc.write_text("## Objective\n- go\n")
        state_mod.HandoffStore().set_phase(self.e.session_id, state_mod.PHASE_AUTHORING)
        self.e.handle_tool_call("finalize_handoff", {"confirm": True, "path": str(self.doc)})

    def _swap(self, msgs):
        return self.e.compress(msgs, current_tokens=853_747)

    def _events(self, kind):
        path = self.home / "handoffs" / "events.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        return [r for r in rows if r["event"] == kind]

    def test_tail_bulk_outside_content_is_counted(self):
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
        for i in range(8):  # tiny content, ~100k tokens of tool_call arguments each
            msgs += _big_tool_round(i, args_chars=400_000)
        out = self._swap(msgs)
        self.assertLessEqual(_tokens(out), self.e.keep_tokens + 5_000,
                             "retained tail must be bounded by its REAL size")

    def test_tail_sidecar_content_is_counted(self):
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
        for i in range(8):
            msgs += _big_tool_round(i, api_content_chars=400_000)
        out = self._swap(msgs)
        self.assertLessEqual(_tokens(out), self.e.keep_tokens + 5_000)

    def test_single_oversized_message_is_not_force_kept(self):
        msgs = [{"role": "system", "content": "sys"},
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "x" * 4_000_000}]
        out = self._swap(msgs)
        self.assertLessEqual(_tokens(out), self.e.keep_tokens + 5_000)
        self.assertTrue(any(engine_mod.SWAP_MARKER in str(m.get("content")) for m in out))

    def test_tail_never_starts_with_orphaned_tool_result(self):
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
        msgs += _big_tool_round(0, args_chars=200_000)  # call too big to keep...
        msgs += _big_tool_round(1)                      # ...its sibling rounds fit
        out = self._swap(msgs)
        body = [m for m in out if m.get("role") != "system"]
        self.assertNotEqual(body[0].get("role"), "tool")
        ids = {c["id"] for m in body for c in (m.get("tool_calls") or [])}
        for m in body:
            if m.get("role") == "tool":
                self.assertIn(m["tool_call_id"], ids)

    def test_small_tail_is_still_retained(self):
        out = self._swap(_history(6))
        self.assertGreater(len([m for m in out if m.get("role") != "system"]), 2)

    def test_swap_event_reports_real_tail_size(self):
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
        for i in range(8):
            msgs += _big_tool_round(i, args_chars=400_000)
        self._swap(msgs)
        ev = self._events("handoff_swapped")[0]
        self.assertIn("tail_tokens", ev)
        self.assertLessEqual(ev["tail_tokens"], self.e.keep_tokens)
        self.assertGreater(ev["tail_dropped"], 0)

    def test_safety_truncation_actually_shrinks_huge_tail(self):
        """16 messages -> 17 at ~1.19M tokens is what Forge logged: the net must
        bound the tail by size, not just count."""
        e = engine_mod.HandoffContextEngine()
        e.on_session_start(self.sid + "-t", hermes_home=str(self.home))
        e.update_model(model="m", context_length=CTX)
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
        for i in range(8):
            msgs += _big_tool_round(i, args_chars=400_000)
        out = e.compress(msgs, current_tokens=1_186_051)
        self.assertLess(_tokens(out), CTX * 0.10 + 5_000)
        body = [m for m in out if m.get("role") != "system"]
        ids = {c["id"] for m in body for c in (m.get("tool_calls") or [])}
        for m in body:
            if m.get("role") == "tool":
                self.assertIn(m["tool_call_id"], ids)


class InstructionTextTests(unittest.TestCase):
    """Forge saw 'about 6%' and 'about 62%' while the log said 85% and 86%: the
    text was refreshed from a rough estimate on a fresh engine copy and silently
    replaced the host's measured figure."""

    def setUp(self):
        state_mod._STATE.clear()
        self.home = Path(tempfile.mkdtemp(prefix="handoff-test-profile-"))
        self.sid = f"sess-{self._testMethodName}"

    def _engine(self):
        e = engine_mod.HandoffContextEngine()
        e.on_session_start(self.sid, hermes_home=str(self.home))
        e.update_model(model="m", context_length=CTX)
        return e

    def _deliver(self):
        return hook_mod.pre_llm_call_handler(session_id=self.sid, user_message="hi")["context"]

    def _measured(self, tokens):
        """An engine copy that has seen messages really measuring ``tokens``
        (select_context ran), so the host's figure is corroborated."""
        e = self._engine()
        e.select_context(_heavy(tokens))
        return e

    def test_text_states_tokens_and_window_plainly(self):
        self._measured(852_535).should_compress(852_535)
        text = self._deliver()
        self.assertIn("852,535", text)
        self.assertIn("1,000,000", text)
        self.assertIn("85%", text)
        self.assertIn("context window", text)

    def test_fresh_engine_copy_cannot_lower_the_request_time_figure(self):
        self._measured(852_535).should_compress(852_535)
        fresh = self._engine()  # next turn's agent: no preflight number yet
        self.assertEqual(fresh.last_preflight_tokens, 0)
        tiny = [{"role": "user", "content": "hi"}]
        hook_mod.system_prompt_handler(_FakeAgent(fresh), self.sid, tiny)
        text = self._deliver()
        self.assertIn("852,535", text)
        self.assertNotRegex(text, r"~\d%\b")

    def test_live_preflight_may_raise_the_figure(self):
        self._measured(852_535).should_compress(852_535)
        fresh = self._measured(880_000)
        fresh.should_compress(880_000)
        hook_mod.system_prompt_handler(_FakeAgent(fresh), self.sid, [])
        self.assertIn("880,000", self._deliver())

    def test_estimate_only_request_is_labelled_as_an_estimate(self):
        e = self._engine()
        e.request_handoff(0.86, "host_compaction", 857_625)
        text = self._deliver()
        self.assertIn("857,625", text)
        self.assertIn("estimate", text.lower())

    def test_text_without_any_token_figure_does_not_invent_one(self):
        e = self._engine()
        e.request_handoff(0.9, "turn_start", 0)
        text = self._deliver()
        self.assertIn("90%", text)
        self.assertNotIn("0 tokens", text)


class PhantomEstimateTests(unittest.TestCase):
    """Forge, 2026-10-05 17:22-17:31 (after PRs #1/#2): sessions of 15-18 tiny
    messages (~10k tokens; the provider reported 69k for the whole request)
    were chopped on EVERY message because the host's ROUGH preflight estimate
    read ~1.18M and the engine believed it - and called it "measured". Each
    chop rotated the session id; the gateway lost the live id and the turn died
    with 'session storage could not be written'. Real usage was never consulted.
    """

    PHANTOM = 1_180_518

    def setUp(self):
        state_mod._STATE.clear()
        self.home = Path(tempfile.mkdtemp(prefix="handoff-test-profile-"))
        self.sid = f"sess-{self._testMethodName}"

    def _engine(self, sid=None):
        e = engine_mod.HandoffContextEngine()
        e.on_session_start(sid or self.sid, hermes_home=str(self.home))
        e.update_model(model="m", context_length=CTX)
        return e

    def _events(self):
        path = self.home / "handoffs" / "events.jsonl"
        if not path.exists():
            return []
        return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

    def _kinds(self):
        return [ev["event"] for ev in self._events()]

    def _phase(self):
        return state_mod.HandoffStore().get_phase(self.sid)

    @staticmethod
    def _tiny(n=15):
        return _history(n // 2)[: n + 1]

    # -- real usage beats a rough estimate --------------------------------

    def test_real_usage_below_threshold_defers_a_phantom_preflight(self):
        e = self._engine()
        msgs = self._tiny()
        e.select_context(msgs)
        e.update_from_response({"prompt_tokens": 69_225, "completion_tokens": 400})
        e.select_context(msgs)
        self.assertTrue(e.should_defer_preflight_to_real_usage(self.PHANTOM))
        self.assertFalse(e.should_compress(self.PHANTOM))
        self.assertEqual(self._phase(), state_mod.PHASE_NORMAL)
        self.assertNotIn("lossy_truncation", self._kinds())

    def test_real_usage_wins_even_when_rough_is_the_only_new_number(self):
        e = self._engine()
        e.update_from_response({"prompt_tokens": 69_225})
        tokens, basis = e._pressure(self.PHANTOM)
        self.assertEqual(basis, "provider_reported")
        self.assertLess(tokens, 100_000)

    def test_real_usage_at_hard_still_truncates(self):
        e = self._engine()
        msgs = _heavy(950_000)
        e.select_context(msgs)
        e.update_from_response({"prompt_tokens": 950_000})
        self.assertTrue(e.should_compress(950_000))
        out = e.compress(msgs, current_tokens=950_000)
        self.assertTrue(any("SAFETY TRUNCATION" in str(m.get("content")) for m in out))

    def test_growth_after_a_real_reading_is_projected(self):
        e = self._engine()
        e.select_context(_heavy(400_000))
        e.update_from_response({"prompt_tokens": 400_000})
        e.select_context(_heavy(880_000))  # a burst of tool results since
        tokens, basis = e._pressure(1_000_000)
        self.assertEqual(basis, "provider_reported")
        self.assertGreaterEqual(tokens, 850_000)

    # -- no real reading yet: the messages are the yardstick ---------------

    def test_uncorroborated_rough_estimate_does_not_trip_the_net(self):
        e = self._engine()
        e.select_context(self._tiny())
        self.assertFalse(e.should_compress(self.PHANTOM))
        self.assertEqual(self._phase(), state_mod.PHASE_NORMAL)
        self.assertLess(e.last_preflight_tokens, CTX * 0.5)
        self.assertEqual(e.last_preflight_basis, "engine_estimate")

    def test_fresh_copy_phantom_never_truncates_tiny_session(self):
        """Turn prologue on a fresh engine copy: select_context has not run, so
        should_compress cannot confirm the rough figure - it must not act on it,
        and compress() must not either."""
        e = self._engine()
        self.assertFalse(e.should_compress(self.PHANTOM))
        self.assertEqual(self._phase(), state_mod.PHASE_NORMAL)
        msgs = self._tiny()
        out = e.compress(msgs, current_tokens=self.PHANTOM)
        self.assertEqual(out, msgs)
        kinds = self._kinds()
        self.assertNotIn("lossy_truncation", kinds)
        self.assertIn("truncation_skipped_no_relief", kinds)
        self.assertIn("uncorroborated_estimate_ignored", kinds)

    def test_hygiene_replay_of_a_stored_phantom_neither_chops_nor_requests(self):
        e = self._engine()
        msgs = self._tiny()
        out = e.compress(msgs, current_tokens=854_202)  # 'actual' stored by gateway
        self.assertEqual(out, msgs)
        self.assertEqual(self._phase(), state_mod.PHASE_NORMAL)
        self.assertNotIn("handoff_requested", self._kinds())
        self.assertNotIn("lossy_truncation", self._kinds())

    def test_truncation_that_would_free_nothing_is_a_noop(self):
        e = self._engine()
        e.should_compress(905_000)
        msgs = self._tiny(12)
        self.assertEqual(e.compress(msgs, current_tokens=905_000), msgs)

    def test_heavy_messages_still_corroborate_a_high_estimate(self):
        e = self._engine()
        e.select_context(_heavy(860_000))
        self.assertFalse(e.should_compress(860_000))
        self.assertEqual(self._phase(), state_mod.PHASE_AUTHORING)

    # -- the host must not be able to plant an estimate as 'actual' --------

    def test_host_cannot_write_a_phantom_into_last_prompt_tokens(self):
        e = self._engine()
        e.select_context(self._tiny())
        e.last_prompt_tokens = self.PHANTOM  # turn_context.py does exactly this
        self.assertLess(e.last_prompt_tokens, CTX * 0.5)
        e.update_from_response({"prompt_tokens": 69_225})
        self.assertEqual(e.last_prompt_tokens, 69_225)
        e.last_prompt_tokens = self.PHANTOM
        self.assertEqual(e.last_prompt_tokens, 69_225)

    def test_host_sentinels_still_pass(self):
        e = self._engine()
        e.update_from_response({"prompt_tokens": 69_225})
        e.last_prompt_tokens = -1
        self.assertEqual(e.last_prompt_tokens, -1)
        e.last_prompt_tokens = 0
        self.assertEqual(e.last_prompt_tokens, 0)

    # -- a rotation must not leave the old size behind ---------------------

    def test_swap_clears_every_pre_swap_size_reading(self):
        e = self._engine()
        e.should_compress(860_000)
        e.update_from_response({"prompt_tokens": 860_000})
        doc = self.home / "h.md"
        doc.write_text("## Objective\n- go\n")
        state_mod.HandoffStore().set_phase(e.session_id, state_mod.PHASE_AUTHORING)
        e.handle_tool_call("finalize_handoff", {"confirm": True, "path": str(doc)})
        e.compress(_heavy(860_000), current_tokens=860_000)
        self.assertEqual(e.last_prompt_tokens, -1)  # what the gateway will persist
        self.assertEqual(e.last_preflight_tokens, 0)
        self.assertEqual(e.last_real_prompt_tokens, 0)
        self.assertTrue(e.awaiting_real_usage)

    def test_stale_pre_swap_figure_cannot_trigger_a_request_after_the_swap(self):
        e = self._engine()
        e.should_compress(860_000)
        doc = self.home / "h.md"
        doc.write_text("## Objective\n- go\n")
        state_mod.HandoffStore().set_phase(e.session_id, state_mod.PHASE_AUTHORING)
        e.handle_tool_call("finalize_handoff", {"confirm": True, "path": str(doc)})
        e.compress(_heavy(860_000), current_tokens=860_000)
        self.assertEqual(self._phase(), state_mod.PHASE_NORMAL)
        hook_mod.system_prompt_handler(_FakeAgent(e), self.sid, self._tiny())
        self.assertEqual(self._phase(), state_mod.PHASE_NORMAL)

    def test_post_swap_provider_reading_replaces_the_awaiting_state(self):
        e = self._engine()
        e.awaiting_real_usage = True
        e.update_from_response({"prompt_tokens": 69_225})
        self.assertFalse(e.awaiting_real_usage)
        self.assertEqual(e.current_pressure(), (69_225, "provider_reported"))

    # -- the request text and event log name the numbers honestly ----------

    def _deliver(self):
        return hook_mod.pre_llm_call_handler(session_id=self.sid, user_message="hi")["context"]

    def test_provider_figure_is_labelled_as_the_providers_count(self):
        e = self._engine()
        e.update_from_response({"prompt_tokens": 880_000})
        e.should_compress(880_000)
        text = self._deliver()
        self.assertIn("880,000", text)
        self.assertIn("provider", text)
        self.assertNotIn("as measured by the host", text)
        req = [ev for ev in self._events() if ev["event"] == "handoff_requested"][0]
        self.assertEqual(req["basis"], "provider_reported")

    def test_estimate_is_never_labelled_measured(self):
        e = self._engine()
        e.select_context(_heavy(860_000))
        e.should_compress(860_000)  # no provider reading
        req = [ev for ev in self._events() if ev["event"] == "handoff_requested"][0]
        self.assertNotEqual(req["basis"], "measured")
        self.assertEqual(req["basis"], "host_estimate")
        self.assertIn("estimate", self._deliver().lower())

    def test_discounted_host_figure_is_shown_alongside_ours(self):
        e = self._engine()
        e.request_handoff(0.86, "should_compress", 860_000,
                          basis="engine_estimate", reported=1_700_000)
        text = self._deliver()
        self.assertIn("860,000", text)
        self.assertIn("1,700,000", text)
        self.assertIn("discounted", text)
        req = [ev for ev in self._events() if ev["event"] == "handoff_requested"][0]
        self.assertEqual(req["reported_tokens"], 1_700_000)

    def test_truncation_and_deferral_events_carry_both_numbers(self):
        e = self._engine()
        e.compress(_heavy(950_000), current_tokens=950_000)
        ev = [x for x in self._events() if x["event"] == "lossy_truncation"][0]
        self.assertEqual(ev["reported_tokens"], 950_000)
        self.assertIn("own_tokens", ev)
        self.assertIn("basis", ev)


class InTurnPhantomTests(unittest.TestCase):
    """Forge, 2026-10-05 18:10:51-54, session 20261005_180457_a71b77 (after PR
    #3): the host again reported ~1,178,153 tokens (host_estimate) for 9-10 tiny
    messages (~10.7k real). Three should_compress() calls said 'hard threshold
    reached', three compress() calls declined ('NOT truncating'), and the fourth
    - an in-turn caller, 20 messages - chopped 3 of them on the phantom
    ('LOSSY SAFETY TRUNCATION ... ~1,178,343 tokens, handoff NEVER requested').

    The hole: should_compress() on a fresh engine copy (nothing measured) took
    the host's figure as-is and RECORDED it as last_preflight_tokens; compress()
    then used that stored figure without corroborating it against the messages;
    and the no-relief guard only fires when the tail keeps >=90% - a count-capped
    chop of a small transcript kept 84%.
    """

    def setUp(self):
        state_mod._STATE.clear()
        self.home = Path(tempfile.mkdtemp(prefix="handoff-test-profile-"))
        self.sid = f"sess-{self._testMethodName}"
        self.e = engine_mod.HandoffContextEngine()
        self.e.on_session_start(self.sid, hermes_home=str(self.home))
        self.e.update_model(model="m", context_length=CTX)

    def _kinds(self):
        path = self.home / "handoffs" / "events.jsonl"
        if not path.exists():
            return []
        return [json.loads(x)["event"] for x in path.read_text().splitlines() if x.strip()]

    @staticmethod
    def _session(n):
        """n non-system messages, ~700 tokens each, the first three the
        heaviest (as in the log: the chopped head was most of the size)."""
        msgs = [{"role": "system", "content": "sys"}]
        for i in range(n):
            size = 4000 if i < 3 else 2500
            role = "user" if i % 2 == 0 else "assistant"
            msgs.append({"role": role, "content": f"m{i} " + "x" * size})
        return msgs

    def test_exact_log_sequence_never_truncates(self):
        e = self.e
        for phantom, n in [(1_178_153, 9), (1_178_343, 10), (1_178_153, 10)]:
            self.assertFalse(e.should_compress(phantom))
            msgs = self._session(n)
            self.assertEqual(e.compress(msgs, current_tokens=phantom), msgs)
        # the 4th call: in-turn compress with 20 messages (19 non-system)
        self.assertFalse(e.should_compress(1_178_343))
        msgs = self._session(19)
        self.assertEqual(len(msgs), 20)
        out = e.compress(msgs, current_tokens=0)
        self.assertEqual(out, msgs, "20 tiny messages must survive a phantom")
        out = e.compress(msgs, current_tokens=1_178_343)
        self.assertEqual(out, msgs)
        self.assertNotIn("lossy_truncation", self._kinds())
        self.assertEqual(state_mod.HandoffStore().get_phase(self.sid),
                         state_mod.PHASE_NORMAL)
        self.assertNotIn("handoff_requested", self._kinds())

    def test_in_turn_compress_corroborates_a_stored_preflight(self):
        """Even if a phantom reached last_preflight_tokens, compress() judges
        it against the messages it was handed."""
        e = self.e
        e.should_compress(1)  # mark in-turn
        e.last_preflight_tokens = 1_178_343
        e.last_preflight_basis = "host_estimate"
        msgs = self._session(19)
        self.assertEqual(e.compress(msgs), msgs)
        self.assertNotIn("lossy_truncation", self._kinds())

    def test_count_capped_chop_of_a_small_transcript_is_skipped(self):
        """Direct: truncation that only the message-count cap would drive."""
        e = self.e
        msgs = self._session(19)
        out = e._safety_truncate(msgs, tokens=1_178_343, caller="in-turn",
                                 basis="host_estimate", reported=1_178_343)
        self.assertEqual(out, msgs)

    def test_small_window_does_not_make_a_discounted_estimate_actionable(self):
        """On a small window the 3x trust cap itself can exceed the hard net;
        a discounted figure whose messages+overhead stay below hard is skipped."""
        e = self.e
        e.update_model(model="m", context_length=128_000)
        e.should_compress(1)
        msgs = _heavy(20_000)
        self.assertEqual(e.compress(msgs, current_tokens=1_178_343), msgs)
        self.assertNotIn("lossy_truncation", self._kinds())

    def test_replayed_last_prompt_tokens_is_not_provider_usage(self):
        e = self.e
        e.last_prompt_tokens = 1_178_343  # gateway replay on a fresh copy
        self.assertFalse(e.should_compress())
        self.assertEqual(state_mod.HandoffStore().get_phase(self.sid),
                         state_mod.PHASE_NORMAL)

    def test_phantom_on_fresh_copy_does_not_request_a_handoff(self):
        self.assertFalse(self.e.should_compress(1_178_343))
        self.assertEqual(state_mod.HandoffStore().get_phase(self.sid),
                         state_mod.PHASE_NORMAL)
        self.assertEqual(self.e.last_preflight_tokens, 0)
        self.assertNotIn("handoff_requested", self._kinds())

    def test_turn_start_hook_does_not_trust_a_replayed_figure(self):
        self.e.last_prompt_tokens = 1_178_343
        hook_mod.system_prompt_handler(_FakeAgent(self.e), self.sid, self._session(9))
        self.assertEqual(state_mod.HandoffStore().get_phase(self.sid),
                         state_mod.PHASE_NORMAL)

    def test_emptying_the_file_after_finalize_cannot_block_the_swap(self):
        """Fork contract (Finding 3): the swap carries the text ACCEPTED at
        finalize. The old unusable-loop is unreachable by construction now."""
        e = self.e
        doc = self.home / "h.md"
        doc.write_text("## Objective\n- go\n")
        state_mod.HandoffStore().set_phase(e.session_id, state_mod.PHASE_AUTHORING)
        e.handle_tool_call("finalize_handoff", {"confirm": True, "path": str(doc)})
        doc.write_text("")  # vanished by swap time: accepted text still crosses
        msgs = self._session(9)
        out = e.compress(msgs, current_tokens=500_000)
        self.assertTrue(any(engine_mod.SWAP_MARKER in str(m.get("content")) for m in out))
        self.assertEqual(state_mod.HandoffStore().get_phase(self.sid),
                         state_mod.PHASE_NORMAL)

    def test_real_size_still_truncates_in_turn_and_is_bounded(self):
        e = self.e
        msgs = _heavy(950_000)
        e.select_context(msgs)
        self.assertTrue(e.should_compress(950_000))
        out = e.compress(msgs, current_tokens=950_000)
        self.assertTrue(any("SAFETY TRUNCATION" in str(m.get("content")) for m in out))
        self.assertLessEqual(_tokens(out), CTX * 0.10 + 5_000)


class SessionRotationTests(unittest.TestCase):
    """The host rotates session_id on every compaction and calls
    on_session_start(new, boundary_reason='compression', old_session_id=old).
    State keyed by session_id must follow it or the layered prior is lost."""

    def setUp(self):
        state_mod._STATE.clear()
        self.home = Path(tempfile.mkdtemp(prefix="handoff-test-profile-"))

    def test_layered_prior_and_swap_count_survive_session_rotation(self):
        e = engine_mod.HandoffContextEngine()
        e.on_session_start("old", hermes_home=str(self.home))
        e.update_model(model="m", context_length=CTX)
        doc = self.home / "h.md"
        doc.write_text("## Objective\n- PRIOR-MARKER\n")
        state_mod.HandoffStore().set_phase(e.session_id, state_mod.PHASE_AUTHORING)
        e.handle_tool_call("finalize_handoff", {"confirm": True, "path": str(doc)})
        e.compress(_history(4), current_tokens=853_747)
        e.on_session_start("new", hermes_home=str(self.home),
                           boundary_reason="compression", old_session_id="old")
        store = state_mod.HandoffStore()
        self.assertIn("PRIOR-MARKER", store.get_last_handoff("new") or "")
        self.assertEqual(store.get_swap_count("new"), 1)
        e.request_handoff(0.86, "should_compress", 860_000)
        text = hook_mod.pre_llm_call_handler(session_id="new", user_message="hi")["context"]
        self.assertIn("PRIOR-MARKER", text)

    def test_unrelated_new_session_starts_clean(self):
        e = engine_mod.HandoffContextEngine()
        e.on_session_start("a", hermes_home=str(self.home))
        state_mod.HandoffStore().set_last_handoff("a", "stale")
        e.on_session_start("b", hermes_home=str(self.home))
        self.assertIsNone(state_mod.HandoffStore().get_last_handoff("b"))

    def test_request_soon_after_a_swap_records_the_chain(self):
        e = engine_mod.HandoffContextEngine()
        e.on_session_start("old", hermes_home=str(self.home))
        e.update_model(model="m", context_length=CTX)
        doc = self.home / "h.md"
        doc.write_text("## Objective\n- x\n")
        state_mod.HandoffStore().set_phase(e.session_id, state_mod.PHASE_AUTHORING)
        e.handle_tool_call("finalize_handoff", {"confirm": True, "path": str(doc)})
        e.compress(_history(4), current_tokens=853_747)
        e.on_session_start("new", hermes_home=str(self.home),
                           boundary_reason="compression", old_session_id="old")
        e.request_handoff(0.86, "should_compress", 860_000)
        rows = [json.loads(x) for x in
                (self.home / "handoffs" / "events.jsonl").read_text().splitlines()]
        req = [r for r in rows if r["event"] == "handoff_requested"][-1]
        self.assertEqual(req["swaps_in_lineage"], 1)
        self.assertIn("seconds_since_swap", req)


# NOTE: the unittest.main() block lives at the END of this file: classes defined
# after it are never collected when running the file directly (upstream pitfall).


class EstimateOnlyClimbTests(unittest.TestCase):
    """Augur's sequence: a fresh engine copy per message, never any provider
    usage, only the host's estimate. Below soft nothing fires and nothing is
    truncated; once the messages really measure past soft the handoff is
    requested from our own count."""

    def setUp(self):
        state_mod._STATE.clear()
        self.home = Path(tempfile.mkdtemp(prefix="handoff-test-profile-"))
        self.sid = f"sess-{self._testMethodName}"

    def _engine(self):
        e = engine_mod.HandoffContextEngine()
        e.on_session_start(self.sid, hermes_home=str(self.home))
        e.update_model(model="m", context_length=CTX)
        return e

    def test_estimate_only_climb_stays_quiet_below_soft_then_requests_at_soft(self):
        for tokens in (107_000, 127_000, 400_000):
            e = self._engine()
            e.note_request_rough_estimate(tokens)
            msgs = _heavy(tokens)
            e.select_context(msgs)
            e.last_prompt_tokens = tokens
            self.assertEqual(e.compress(msgs, current_tokens=tokens), msgs)
            self.assertEqual(state_mod.HandoffStore().get_phase(self.sid), state_mod.PHASE_NORMAL)
        e = self._engine()
        msgs = _heavy(int(CTX * 0.87))
        e.select_context(msgs)
        self.assertEqual(e.compress(msgs, current_tokens=int(CTX * 0.87)), msgs)
        self.assertEqual(state_mod.HandoffStore().get_phase(self.sid), state_mod.PHASE_AUTHORING)


class ProviderReadingSurvivesEngineCopiesTests(EstimateOnlyClimbTests):
    """The gateway builds a new engine per message. The provider's last prompt
    size must outlive the copy, or every message falls back to the host's rough
    estimate (Augur 2026-10-06: provider said ~289K, the estimate said ~138K)."""

    def test_fresh_copy_is_anchored_on_the_previous_provider_reading(self):
        first = self._engine()
        msgs = _heavy(100_000)
        first.select_context(msgs)
        first.update_from_response({"prompt_tokens": 289_000})
        second = self._engine()  # next message: brand-new copy, same session
        tokens, basis = second.current_pressure()
        self.assertEqual((tokens, basis), (289_000, engine_mod.BASIS_PROVIDER))
        # and the host's lower rough estimate no longer decides
        hist = _heavy(100_000)
        _, t, b = hook_mod._estimate_usage(second, hist)
        self.assertEqual((t, b), (289_000, engine_mod.BASIS_PROVIDER))

    def test_provider_reading_near_soft_requests_handoff_even_when_estimate_says_half(self):
        first = self._engine()
        first.select_context(_heavy(100_000))
        first.update_from_response({"prompt_tokens": int(CTX * 0.86)})
        second = self._engine()
        msgs = _heavy(100_000)
        second.select_context(msgs)
        second.should_compress(int(CTX * 0.43))  # host's rough number: under half
        self.assertEqual(state_mod.HandoffStore().get_phase(self.sid), state_mod.PHASE_AUTHORING)

    def test_rotation_forgets_the_reading(self):
        first = self._engine()
        first.update_from_response({"prompt_tokens": 500_000})
        first._forget_size_readings()
        self.assertIsNone(state_mod.HandoffStore().get_real_reading(self.sid))
        self.assertIsNone(self._engine().current_pressure())


class ForkHardeningTests(unittest.TestCase):
    """Fork-local contract (2026-10-18 static-security review): finalize only
    after a request; bounded, strict, regular-file reads; the swap uses the
    content accepted at finalize, never a later read of the path."""

    def setUp(self):
        state_mod._STATE.clear()
        self.home = Path(tempfile.mkdtemp(prefix="handoff-test-fork-"))
        self.sid = f"sess-fork-{self._testMethodName}"

    def _engine(self):
        e = engine_mod.HandoffContextEngine()
        e.on_session_start(self.sid, hermes_home=str(self.home))
        e.update_model(model="m", context_length=CTX)
        return e

    def _request(self):
        state_mod.HandoffStore().set_phase(self.sid, state_mod.PHASE_AUTHORING)

    def _phase(self):
        return state_mod.HandoffStore().get_phase(self.sid)

    def _finalize(self, e, doc):
        return json.loads(e.handle_tool_call(
            "finalize_handoff", {"confirm": True, "path": str(doc)}))

    def test_finalize_rejected_when_nothing_was_requested(self):
        e = self._engine()
        doc = self.home / "h.md"
        doc.write_text("## Objective\n- keep going\n")
        self.assertEqual(self._finalize(e, doc)["status"], "not_requested")
        self.assertEqual(self._phase(), state_mod.PHASE_NORMAL)

    def test_finalize_accepted_after_request(self):
        e = self._engine()
        self._request()
        doc = self.home / "h.md"
        doc.write_text("## Objective\n- keep going\n")
        self.assertEqual(self._finalize(e, doc)["status"], "ready")
        self.assertEqual(state_mod.HandoffStore().get_accepted_content(self.sid),
                         "## Objective\n- keep going")

    def test_finalize_refuses_non_utf8(self):
        e = self._engine()
        self._request()
        doc = self.home / "h.md"
        doc.write_bytes(b"\xff\xfe not utf-8")
        self.assertEqual(self._finalize(e, doc)["status"], "missing")
        self.assertEqual(self._phase(), state_mod.PHASE_AUTHORING)

    def test_finalize_refuses_oversized_and_symlink(self):
        e = self._engine()
        self._request()
        big = self.home / "big.md"
        big.write_text("x" * (engine_mod.MAX_HANDOFF_BYTES + 1))
        self.assertEqual(self._finalize(e, big)["status"], "missing")
        good = self.home / "real.md"
        good.write_text("## Objective\n- ok\n")
        link = self.home / "link.md"
        link.symlink_to(good)
        self.assertEqual(self._finalize(e, link)["status"], "missing")
        self.assertEqual(self._finalize(e, good)["status"], "ready")

    def test_swap_uses_accepted_content_not_the_later_file(self):
        e = self._engine()
        self._request()
        doc = self.home / "h.md"
        doc.write_text("## Objective\n- original\n")
        self._finalize(e, doc)
        doc.write_text("## Objective\n- HIJACKED\n")  # TOCTOU attempt
        out = self._engine().compress(_history(), current_tokens=853_747)
        joined = "\n".join(str(m.get("content", "")) for m in out)
        self.assertIn("original", joined)
        self.assertNotIn("HIJACKED", joined)
        self.assertEqual(self._phase(), state_mod.PHASE_NORMAL)

    def test_manual_skill_turn_requests_the_handoff_and_injects(self):
        self._engine()
        msg = ('[IMPORTANT: The user has invoked the "self-handoff" skill, '
               'indicating they want to hand off now.]')
        ctx = hook_mod.pre_llm_call_handler(session_id=self.sid, user_message=msg)
        self.assertEqual(self._phase(), state_mod.PHASE_AUTHORING)
        self.assertIsNotNone(ctx)
        self.assertIn("HANDOFF", ctx["context"])

    def test_ordinary_turn_neither_requests_nor_injects(self):
        self._engine()
        ctx = hook_mod.pre_llm_call_handler(
            session_id=self.sid,
            user_message="What does 'invoked' mean, and what is self-handoff?")
        self.assertIsNone(ctx)
        self.assertEqual(self._phase(), state_mod.PHASE_NORMAL)


class TestDualImportStateSharing(unittest.TestCase):
    """The live failure these pin (measured 2026-10-19): when one directory is
    both an enabled plugin and the selected context.engine, Hermes imports it
    twice — ``hermes_plugins.<name>`` (hooks) and
    ``_hermes_user_context_engine.<name>`` (the live engine). Each copy used to
    import its OWN state module, so the engine's 'authoring' phase was
    invisible to the delivery hook (instruction never injected) and
    ``finalize_handoff`` returned 'not_requested' forever: 0 finalizations,
    0 swaps, every request ended in lossy truncation. These load the package
    under two unrelated namespaces — exactly what the host does — and drive
    the broken chain end to end. If state ever un-pins, every test here fails.
    """

    def setUp(self):
        state_mod._STATE.clear()
        self.home = Path(tempfile.mkdtemp(prefix="handoff-dual-import-"))

    def _copy(self, ns):
        spec = importlib.util.spec_from_file_location(
            ns, REPO / "__init__.py", submodule_search_locations=[str(REPO)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[ns] = mod
        spec.loader.exec_module(mod)
        return (sys.modules[f"{ns}.state"], sys.modules[f"{ns}.engine"],
                sys.modules[f"{ns}.hook"])

    def test_two_namespace_copies_share_one_state_dict(self):
        sa, _, _ = self._copy("handoff_dupe_a")
        sb, _, _ = self._copy("handoff_dupe_b")
        self.assertIs(sa._STATE, sb._STATE)
        sa.HandoffStore().set_phase("sess-dual-visible", sa.PHASE_AUTHORING)
        self.assertEqual(sb.HandoffStore().get_phase("sess-dual-visible"),
                         sb.PHASE_AUTHORING)

    def test_engine_request_delivers_through_the_other_copies_hook(self):
        sa, ea, _ = self._copy("handoff_dupe_c")
        _, _, hb = self._copy("handoff_dupe_d")
        sid = "sess-dual-delivery"
        eng = ea.HandoffContextEngine()
        eng.on_session_start(sid, hermes_home=str(self.home))
        eng.update_model(model="m", context_length=CTX)
        self.assertTrue(eng.request_handoff(0.80, "test", tokens=int(CTX * 0.8)))
        injected = hb.pre_llm_call_handler(session_id=sid, user_message="continue")
        self.assertIsNotNone(injected)          # pre-fix: None (split state)
        self.assertIn("HANDOFF", injected["context"])

    def test_finalize_across_copies_is_accepted_not_not_requested(self):
        sa, ea, _ = self._copy("handoff_dupe_e")
        sb, _, hb = self._copy("handoff_dupe_f")
        sid = "sess-dual-finalize"
        eng = ea.HandoffContextEngine()
        eng.on_session_start(sid, hermes_home=str(self.home))
        eng.update_model(model="m", context_length=CTX)
        eng.request_handoff(0.80, "test", tokens=int(CTX * 0.8))
        hb.pre_llm_call_handler(session_id=sid, user_message="continue")
        doc = self.home / "handoff.md"
        doc.write_text("## Objective\n- dual-import regression\n")
        res = json.loads(eng.handle_tool_call(
            "finalize_handoff", {"confirm": True, "path": str(doc)}))
        self.assertEqual(res["status"], "ready")  # pre-fix: not_requested
        self.assertEqual(sb.HandoffStore().get_phase(sid), state_mod.PHASE_READY)


class MidTurnContinuationTests(unittest.TestCase):
    """Master's contract (2026-10-24): after finalize the agent must CONTINUE the
    interrupted task in the same turn. The mechanism already supports it — phase
    READY keeps should_compress() true and compress() swaps, exactly like the
    built-in compressor mid-turn — but every instruction told the agent to stop
    and end the turn, so autonomous runs stalled until the user typed
    'continue'. These tests pin the continuation contract (text) and the
    mechanism that makes it possible (mid-turn swap)."""

    def setUp(self):
        state_mod._STATE.clear()
        self.home = Path(tempfile.mkdtemp(prefix="handoff-test-continuation-"))
        self.sid = f"sess-cont-{self._testMethodName}"

    def _engine(self):
        e = engine_mod.HandoffContextEngine()
        e.on_session_start(self.sid, hermes_home=str(self.home))
        e.update_model(model="m", context_length=CTX)
        return e

    def _finalized(self, e):
        state_mod.HandoffStore().set_phase(self.sid, state_mod.PHASE_AUTHORING)
        doc = self.home / "h.md"
        doc.write_text("## Objective\n- keep going\n")
        out = json.loads(e.handle_tool_call(
            "finalize_handoff", {"confirm": True, "path": str(doc)}))
        self.assertEqual(out["status"], "ready")
        return out

    def test_finalize_reply_sends_the_agent_back_to_work(self):
        e = self._engine()
        msg = self._finalized(e)["message"]
        self.assertNotIn("end your turn", msg)
        self.assertRegex(msg, r"(?i)continue the interrupted task")

    def test_finalize_tool_schema_does_not_order_the_agent_to_stop(self):
        e = self._engine()
        desc = e.get_tool_schemas()[0]["description"]
        self.assertNotIn("end your turn", desc)
        self.assertRegex(desc, r"(?i)continue the task")

    def test_ready_handoff_fires_mid_turn_and_swaps(self):
        # The mechanism behind autonomy: after finalize, the host's pre-API
        # should_compress says yes and compress swaps, so the SAME turn carries
        # on with the fresh context — no user message is required.
        e = self._engine()
        self._finalized(e)
        self.assertTrue(e.should_compress())
        out = e.compress(_history(4), current_tokens=int(CTX * 0.9))
        self.assertTrue(any(engine_mod.SWAP_MARKER in (m.get("content") or "")
                            for m in out if m.get("role") != "system"))
        self.assertEqual(state_mod.HandoffStore().get_phase(self.sid),
                         state_mod.PHASE_NORMAL)

    def test_instruction_directs_continuation_after_finalize(self):
        text = hook_mod._instruction(0.8, False)
        self.assertNotIn("Then stop and end your turn", text)
        self.assertRegex(text, r"(?i)continue the task")


class MidTurnDeathFixTests(unittest.TestCase):
    """Fork fixes of 2026-11-01. Three deaths (Oct 29 b64 WebUI 607-msg,
    Oct 30 cron wiki-cleaning, Nov 1 GLM WebUI 215,914/216,064 'no room to
    answer') share one signature: context crossed the thresholds inside one
    long autonomous turn, and the instruction — delivered only at user-turn
    starts via pre_llm_call — never reached the agent (or reached it into a
    window with ~150 free tokens).

    F1: the pre_llm_call hook DETECTS turn-start pressure from the shared
        store's provider reading (the system_prompt hook is not registered on
        this host) and injects the instruction in the SAME call.
    F2: a host figure that exceeds real+growth yet stays within
        ROUGH_TRUST_FACTOR of what the messages measure corroborates itself,
        so a stale provider reading can no longer defer hygiene while the
        real prompt already sits past the hard net.
    F3: finalize/swap persist <handoff_dir>/last-handoff.json so the first
        turn of a genuinely new session gets a pointer to the newest handoff
        document — in-process state dies with the session_id.
    """

    def setUp(self):
        state_mod._STATE.clear()
        hook_mod._lane_stamped_at.clear()
        self.home = Path(tempfile.mkdtemp(prefix="handoff-test-midturn-"))
        (self.home / "handoffs").mkdir(parents=True, exist_ok=True)
        self.sid = f"sess-midturn-{self._testMethodName}"

    def _engine(self, sid=None):
        e = engine_mod.HandoffContextEngine()
        e.on_session_start(sid or self.sid, hermes_home=str(self.home))
        e.update_model(model="m", context_length=CTX)
        return e

    def _events(self):
        path = self.home / "handoffs" / "events.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    # -- F1: turn-start detection + delivery in one channel ---------------

    def test_turn_start_above_soft_requests_and_injects_in_one_call(self):
        e = self._engine()
        e._own_request_tokens = 860_000
        e.update_from_response({"prompt_tokens": 860_000})  # provider reading >= soft
        self.assertEqual(state_mod.HandoffStore().get_phase(self.sid),
                         state_mod.PHASE_NORMAL)

        injected = hook_mod.pre_llm_call_handler(session_id=self.sid,
                                                 user_message="continue")
        self.assertIsNotNone(injected, "a turn starting above soft must be told NOW")
        self.assertIn("finalize_handoff", injected["context"])
        self.assertEqual(state_mod.HandoffStore().get_phase(self.sid),
                         state_mod.PHASE_AUTHORING)
        requests = [ev for ev in self._events() if ev["event"] == "handoff_requested"]
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["source"], "turn_start")
        self.assertEqual(requests[0]["basis"], "provider_reported")
        # The instruction must quote the provider's figure, not invent one.
        self.assertIn("860,000", injected["context"])

    def test_turn_start_below_soft_stays_quiet(self):
        e = self._engine()
        e._own_request_tokens = 400_000
        e.update_from_response({"prompt_tokens": 400_000})
        self.assertIsNone(hook_mod.pre_llm_call_handler(session_id=self.sid,
                                                        user_message="hello"))
        self.assertEqual(state_mod.HandoffStore().get_phase(self.sid),
                         state_mod.PHASE_NORMAL)
        self.assertFalse([ev for ev in self._events()
                          if ev["event"] == "handoff_requested"])

    def test_turn_start_fires_only_once_per_cycle(self):
        e = self._engine()
        e._own_request_tokens = 880_000
        e.update_from_response({"prompt_tokens": 880_000})
        first = hook_mod.pre_llm_call_handler(session_id=self.sid, user_message="a")
        second = hook_mod.pre_llm_call_handler(session_id=self.sid, user_message="b")
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)  # delivery continues while authoring...
        requests = [ev for ev in self._events() if ev["event"] == "handoff_requested"]
        self.assertEqual(len(requests), 1)  # ...but only one request is ledgered

    # -- F2: corroborated host figure beats the stale real reading --------

    def _stale_real_engine(self):
        """Provider stopped reporting at 500K; the messages now measure ~830K
        and the host says 930K — past the 900K hard net. Pre-fix the engine
        trusted real+growth (830K), saw 83% < 90%, and DEFERRED into death."""
        e = self._engine()
        e._own_request_tokens = 500_000
        e.update_from_response({"prompt_tokens": 500_000})
        return e

    def test_corroborated_host_figure_outranks_stale_real_reading(self):
        e = self._stale_real_engine()
        msgs = _heavy(830_000)
        out = e.compress(msgs, current_tokens=930_000)
        joined = "\n".join(str(m.get("content", "")) for m in out)
        self.assertIn("CONTEXT SAFETY TRUNCATION", joined,
                      "930K is past the 90% net and the messages vouch for it")

    def test_uncorroborated_host_figure_still_defers(self):
        # 2.9M is beyond 3x what 830K of messages can vouch for: still a
        # phantom. The transcript survives untouched (the Augur/Forge rule).
        e = self._stale_real_engine()
        msgs = _heavy(830_000)
        out = e.compress(msgs, current_tokens=2_900_000)
        self.assertEqual(out, msgs)

    # -- F3: the new-session pointer ---------------------------------------

    def test_finalize_persists_the_pointer_without_waiting_for_the_swap(self):
        e = self._engine()
        state_mod.HandoffStore().set_phase(self.sid, state_mod.PHASE_AUTHORING)
        doc = self.home / "h.md"
        doc.write_text("## Objective\n- keep going\n")
        e.handle_tool_call("finalize_handoff", {"confirm": True, "path": str(doc)})
        rec = json.loads((self.home / "handoffs" / "last-handoff.json").read_text())
        self.assertEqual(rec["session_id"], self.sid)
        self.assertEqual(rec["path"], str(doc))

    def test_new_session_first_turn_gets_the_pointer_once(self):
        e = self._engine()
        state_mod.HandoffStore().set_phase(self.sid, state_mod.PHASE_AUTHORING)
        doc = self.home / "h.md"
        doc.write_text("## Objective\n- keep going\n")
        e.handle_tool_call("finalize_handoff", {"confirm": True, "path": str(doc)})

        next_sid = self.sid + "-next"
        self._engine(next_sid)  # host builds the next session's agent
        first = hook_mod.pre_llm_call_handler(session_id=next_sid, user_message="hi")
        self.assertIsNotNone(first)
        self.assertIn("Prior handoff pointer", first["context"])
        self.assertIn(str(doc), first["context"])
        second = hook_mod.pre_llm_call_handler(session_id=next_sid, user_message="again")
        self.assertIsNone(second, "the pointer is a seed, not a stalker")

    def test_same_session_after_its_own_handoff_gets_no_pointer(self):
        e = self._engine()
        state_mod.HandoffStore().set_phase(self.sid, state_mod.PHASE_AUTHORING)
        doc = self.home / "h.md"
        doc.write_text("## Objective\n- keep going\n")
        e.handle_tool_call("finalize_handoff", {"confirm": True, "path": str(doc)})
        # Same session, next turn (swap pending): no pointer — it authored this.
        self.assertIsNone(hook_mod.pre_llm_call_handler(session_id=self.sid,
                                                        user_message="and now"))

    def test_stale_pointer_record_is_ignored(self):
        rec = {"session_id": "dead-session", "path": "/tmp/gone.md",
               "ts": time.time() - 100 * 3600, "chars": 10}
        (self.home / "handoffs" / "last-handoff.json").write_text(json.dumps(rec))
        engine_mod.HandoffContextEngine().on_session_start(
            self.sid + "-x", hermes_home=str(self.home))
        self.assertIsNone(hook_mod.pre_llm_call_handler(session_id=self.sid + "-x",
                                                        user_message="hi"))

    # -- F4: lane-liveness gating of the pointer (fork fix 2026-12-13) ------

    def _finalize_doc(self, e):
        state_mod.HandoffStore().set_phase(self.sid, state_mod.PHASE_AUTHORING)
        doc = self.home / "h.md"
        doc.write_text("## Objective\n- keep going\n")
        e.handle_tool_call("finalize_handoff", {"confirm": True, "path": str(doc)})
        return doc

    def test_live_lane_suppresses_the_pointer(self):
        # Master's 2026-12-13 report: session A ongoing (swaps re-arm
        # last-handoff.json), unrelated session B starts and is seeded with
        # A's document. A live lane owns its document; B must see nothing.
        e = self._engine()
        self._finalize_doc(e)
        # The authoring lane takes another turn: its liveness stamp is fresh.
        hook_mod.pre_llm_call_handler(session_id=self.sid, user_message="still working")
        b_sid = self.sid + "-unrelated"
        self._engine(b_sid)
        self.assertIsNone(
            hook_mod.pre_llm_call_handler(session_id=b_sid, user_message="new task"),
            "a live lane must not bleed its document into an unrelated session")

    def test_tool_call_keeps_the_lane_alive(self):
        # Long autonomous turns (tool calls without user turns) must keep
        # suppressing the pointer too.
        e = self._engine()
        self._finalize_doc(e)
        hook_mod.pre_tool_call_handler(tool_name="read_file", session_id=self.sid)
        b_sid = self.sid + "-unrelated"
        self._engine(b_sid)
        self.assertIsNone(hook_mod.pre_llm_call_handler(session_id=b_sid,
                                                        user_message="new task"))

    def test_quiet_lane_still_gets_the_pointer(self):
        # Dead-lane net preserved: the author fell silent past the idle
        # window, so the next new session inherits the pointer.
        e = self._engine()
        doc = self._finalize_doc(e)
        stamp = self.home / "handoffs" / "live" / self.sid
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.touch()
        os.utime(stamp, (time.time() - 3600,) * 2)  # silent for an hour
        heir = self.sid + "-heir"
        self._engine(heir)
        got = hook_mod.pre_llm_call_handler(session_id=heir, user_message="continue?")
        self.assertIsNotNone(got)
        self.assertIn("Prior handoff pointer", got["context"])
        self.assertIn(str(doc), got["context"])

    def test_unstamped_author_still_gets_the_pointer(self):
        # Backward compat: an author that predates the fix has no stamp file
        # at all — the pointer behaves exactly as before.
        rec = {"session_id": "legacy-author", "path": "/tmp/legacy.md",
               "ts": time.time() - 3600, "chars": 10}
        (self.home / "handoffs" / "last-handoff.json").write_text(json.dumps(rec))
        heir = self.sid + "-heir"
        self._engine(heir)
        got = hook_mod.pre_llm_call_handler(session_id=heir, user_message="continue?")
        self.assertIsNotNone(got)
        self.assertIn("Prior handoff pointer", got["context"])

    def test_lane_stamp_touch_is_throttled(self):
        # Hot path guard: repeated hook calls produce at most one touch per
        # throttle window (verified via the throttle map, not file mtimes).
        self._engine()
        hook_mod.pre_llm_call_handler(session_id=self.sid, user_message="one")
        first = hook_mod._lane_stamped_at[self.sid]
        hook_mod.pre_llm_call_handler(session_id=self.sid, user_message="two")
        self.assertEqual(hook_mod._lane_stamped_at[self.sid], first)

    def _quiet_author(self):
        stamp = self.home / "handoffs" / "live" / self.sid
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.touch()
        os.utime(stamp, (time.time() - 3600,) * 2)

    # -- F5: pointer ownership / claim gate (fork fix 2026-12-26) -----------

    def test_pointer_names_author_session_task_and_claims_record(self):
        e = self._engine()
        doc = self._finalize_doc(e)
        self._quiet_author()
        heir = self.sid + "-heir"
        self._engine(heir)
        got = hook_mod.pre_llm_call_handler(session_id=heir, user_message="continue?")
        self.assertIsNotNone(got)
        self.assertIn(self.sid, got["context"])
        self.assertIn(str(doc), got["context"])
        self.assertIn("is the heir", got["context"])
        self.assertIn("READ if continuing", got["context"])
        rec = json.loads((self.home / "handoffs" / "last-handoff.json").read_text())
        self.assertEqual(rec["slug"], "h")
        self.assertEqual(rec["claimed_by"], heir)
        self.assertEqual(state_mod.HandoffStore().get_prior_pointer_author(heir),
                         self.sid)
        # The heir's own future record carries the lineage forward.
        e_heir = self._engine(heir)
        state_mod.HandoffStore().set_phase(heir, state_mod.PHASE_AUTHORING)
        e_heir.handle_tool_call("finalize_handoff", {"confirm": True, "path": str(doc)})
        rec2 = json.loads((self.home / "handoffs" / "last-handoff.json").read_text())
        self.assertEqual(rec2["parent_session_id"], self.sid)
        self.assertIsNone(rec2["claimed_by"])

    def test_claimed_pointer_is_not_broadcast_to_other_sessions(self):
        e = self._engine()
        self._finalize_doc(e)
        self._quiet_author()
        heir = self.sid + "-heir"
        self._engine(heir)
        got = hook_mod.pre_llm_call_handler(session_id=heir, user_message="hi")
        self.assertIsNotNone(got)
        self.assertIn("heir", got["context"])
        for other in ("unrelated-a", "unrelated-b"):
            self._engine(other)
            self.assertIsNone(
                hook_mod.pre_llm_call_handler(session_id=other, user_message="new task"),
                "one dead-lane pointer has exactly one heir")

    def test_pointer_text_gives_read_ignore_rule_when_unclaimed(self):
        from unittest.mock import patch
        rec = {"session_id": "legacy-author", "path": "/tmp/basalt-port.md",
               "ts": time.time() - 3600, "chars": 10, "claimed_by": None}
        (self.home / "handoffs" / "last-handoff.json").write_text(json.dumps(rec))
        heir = self.sid + "-heir"
        self._engine(heir)
        # Read-only record (or a lost claim race) falls back to the advisory rule.
        with patch.object(hook_mod, "_claim_prior_handoff_record", return_value=False):
            got = hook_mod.pre_llm_call_handler(session_id=heir, user_message="hi")
        self.assertIsNotNone(got)
        self.assertIn("legacy-author", got["context"])
        self.assertIn("basalt-port.md", got["context"])
        self.assertIn("READ only if this session continues that task", got["context"])
        self.assertIn("IGNORE", got["context"])

    def test_session_bound_to_another_lineage_ignores_older_record(self):
        rec = {"session_id": "author-a", "path": "/tmp/a.md",
               "ts": time.time() - 3600, "chars": 10, "claimed_by": None}
        (self.home / "handoffs" / "last-handoff.json").write_text(json.dumps(rec))
        heir = self.sid + "-heir"
        self._engine(heir)
        state_mod.HandoffStore().set_prior_pointer_author(heir, "other-author")
        self.assertIsNone(hook_mod.pre_llm_call_handler(session_id=heir,
                                                        user_message="hi"))

    def test_pointer_author_survives_session_id_rotation(self):
        store = state_mod.HandoffStore()
        store.set_prior_pointer_author("old-sid", "author-a")
        store.inherit("old-sid", "new-sid")
        self.assertEqual(store.get_prior_pointer_author("new-sid"), "author-a")

    def test_inherit_preserves_prebound_author_and_copies_shown(self):
        store = state_mod.HandoffStore()
        store.set_prior_pointer_author("old-sid", "author-a")
        store.set_prior_pointer_shown("old-sid")
        store.set_prior_pointer_author("new-sid", "author-b")
        store.inherit("old-sid", "new-sid")
        self.assertEqual(store.get_prior_pointer_author("new-sid"), "author-b")
        self.assertTrue(store.get_prior_pointer_shown("new-sid"))

    def test_live_then_quiet_lane_does_not_burn_the_pointer(self):
        e = self._engine()
        self._finalize_doc(e)
        # The author takes another turn so its liveness stamp is fresh.
        hook_mod.pre_llm_call_handler(session_id=self.sid, user_message="still working")
        heir = self.sid + "-heir"
        self._engine(heir)
        # Author still active: pointer suppressed, but `shown` stays False.
        self.assertIsNone(hook_mod.pre_llm_call_handler(session_id=heir,
                                                        user_message="early"))
        self.assertFalse(state_mod.HandoffStore().get_prior_pointer_shown(heir))
        self._quiet_author()
        got = hook_mod.pre_llm_call_handler(session_id=heir, user_message="later")
        self.assertIsNotNone(got)
        self.assertIn("is the heir", got["context"])

    def test_concurrent_claims_pick_exactly_one_heir(self):
        import threading
        e = self._engine()
        self._finalize_doc(e)
        self._quiet_author()
        sids = [f"{self.sid}-race-{i}" for i in range(4)]
        for sid in sids:
            self._engine(sid)
        barrier = threading.Barrier(len(sids))
        results = {}

        def run(sid):
            barrier.wait()
            results[sid] = hook_mod.pre_llm_call_handler(session_id=sid,
                                                         user_message="hi")

        threads = [threading.Thread(target=run, args=(sid,)) for sid in sids]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        winners = [sid for sid, got in results.items() if got is not None]
        self.assertEqual(len(winners), 1, f"expected one heir, got {winners}")
        rec = json.loads((self.home / "handoffs" / "last-handoff.json").read_text())
        self.assertEqual(rec["claimed_by"], winners[0])


class HandoffEnforcementTests(unittest.TestCase):
    """The enforced authoring transaction (Dec 2026 fix for the 4-lossy-
    truncations-in-one-session death class).

    Once corroborated usage crosses the engage point (default: the urgent
    tier) while phase is
    'authoring', research tools are refused at pre_tool_call and remaining LLM
    calls are clamped — so the agent cannot spike past the hard net before it
    authors. Whitelisted authoring tools always pass. A bare host estimate must
    never engage enforcement.
    """

    def setUp(self):
        state_mod._STATE.clear()
        self.home = Path(tempfile.mkdtemp(prefix="handoff-test-enforce-"))
        self.sid = f"sess-{self._testMethodName}"

    def _engine(self, ctx=CTX):
        e = engine_mod.HandoffContextEngine()
        e.on_session_start(self.sid, hermes_home=str(self.home))
        e.update_model(model="m", context_length=ctx)
        return e

    def _store(self):
        return state_mod.HandoffStore()

    def _authoring_at(self, e, prompt_tokens):
        """Put the session in 'authoring' with a provider reading of
        prompt_tokens (the corroborated figure enforcement keys on)."""
        self._store().set_phase(self.sid, state_mod.PHASE_AUTHORING)
        self._store().set_real_reading(self.sid, prompt_tokens,
                                       own_tokens=prompt_tokens,
                                       context_length=e.context_length)

    def _events(self):
        path = self.home / "handoffs" / "events.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def _kinds(self):
        return [ev["event"] for ev in self._events()]

    # -- enforcement engages on a corroborated reading only ----------------

    def test_host_estimate_alone_never_engages_enforcement(self):
        e = self._engine()
        self._store().set_phase(self.sid, state_mod.PHASE_AUTHORING)
        # 95% but only a host estimate, no provider reading or measured messages.
        # tokens is REAL here — the corroboration gate itself must refuse it.
        self._store().set_usage(self.sid, 0.95, tokens=int(0.95 * e.context_length),
                                context_length=e.context_length,
                                basis="host_estimate")
        self.assertIsNone(state_mod.enforced_usage(self._store(), self.sid))
        self.assertIsNone(hook_mod.pre_tool_call_handler(tool_name="browser_navigate",
                                                         session_id=self.sid))
        self.assertNotIn("handoff_enforced", self._kinds())

    def test_below_enforce_ratio_advisory_only_no_lockout(self):
        e = self._engine()
        self._authoring_at(e, int(0.80 * e.context_length))  # 80% < 90%
        self.assertIsNone(hook_mod.pre_tool_call_handler(tool_name="browser_navigate",
                                                         session_id=self.sid))
        self.assertNotIn("handoff_enforced", self._kinds())

    def test_normal_phase_never_locks_even_at_full_context(self):
        e = self._engine()
        self._store().set_real_reading(self.sid, e.context_length, e.context_length,
                                       context_length=e.context_length)
        # phase stays 'normal'
        self.assertIsNone(hook_mod.pre_tool_call_handler(tool_name="browser_navigate",
                                                         session_id=self.sid))

    # -- tool lockout -------------------------------------------------------

    def test_research_tool_blocked_at_enforce(self):
        e = self._engine()
        self._authoring_at(e, int(0.93 * e.context_length))
        res = hook_mod.pre_tool_call_handler(tool_name="browser_navigate",
                                             session_id=self.sid)
        self.assertIsNotNone(res)
        self.assertEqual(res["action"], "block")
        self.assertIn("finalize_handoff", res["message"])
        self.assertIn("handoff_enforced", self._kinds())
        self.assertIn("handoff_blocked", self._kinds())

    def test_authoring_tools_never_blocked(self):
        e = self._engine()
        self._authoring_at(e, int(0.99 * e.context_length))
        for tool in ("write_file", "patch", "finalize_handoff"):
            self.assertIsNone(hook_mod.pre_tool_call_handler(tool_name=tool,
                                                             session_id=self.sid),
                              f"{tool} must pass the lockout")
        self.assertNotIn("handoff_blocked", self._kinds())

    def test_block_message_escalates_after_three(self):
        e = self._engine()
        self._authoring_at(e, int(0.95 * e.context_length))
        first = hook_mod.pre_tool_call_handler(tool_name="browser_navigate",
                                               session_id=self.sid)
        self.assertIn("HANDOFF ENFORCED", first["message"])
        for _ in range(3):
            nxt = hook_mod.pre_tool_call_handler(tool_name="browser_navigate",
                                                 session_id=self.sid)
        self.assertIn("STILL LOCKED", nxt["message"])
        # a whitelisted call resets the streak, so the next refusal is calm again
        hook_mod.pre_tool_call_handler(tool_name="read_file", session_id=self.sid)
        reset = hook_mod.pre_tool_call_handler(tool_name="browser_navigate",
                                               session_id=self.sid)
        self.assertIn("HANDOFF ENFORCED", reset["message"])

    # -- output clamp middleware -------------------------------------------

    def test_middleware_clamps_max_tokens_under_enforce(self):
        e = self._engine()
        self._authoring_at(e, int(0.92 * e.context_length))
        out = hook_mod.llm_request_middleware(request={"max_tokens": 999999},
                                              session_id=self.sid)
        self.assertIsNotNone(out)
        expected = int(e.authoring_clamp_ratio * e.context_length)
        self.assertEqual(out["request"]["max_tokens"], expected)

    def test_middleware_leaves_small_max_tokens_untouched(self):
        e = self._engine()
        self._authoring_at(e, int(0.92 * e.context_length))
        small = int(e.authoring_clamp_ratio * e.context_length) // 2
        self.assertIsNone(hook_mod.llm_request_middleware(
            request={"max_tokens": small}, session_id=self.sid))

    def test_middleware_noop_below_enforce(self):
        e = self._engine()
        self._authoring_at(e, int(0.50 * e.context_length))
        self.assertIsNone(hook_mod.llm_request_middleware(
            request={"max_tokens": 999999}, session_id=self.sid))

    # -- restore on phase leave --------------------------------------------

    def test_clamp_released_when_phase_leaves_authoring(self):
        e = self._engine()
        self._authoring_at(e, int(0.95 * e.context_length))
        self.assertIsNotNone(hook_mod.llm_request_middleware(
            request={"max_tokens": 999999}, session_id=self.sid))
        self._store().set_phase(self.sid, state_mod.PHASE_NORMAL)
        # Same over-budget request now passes untouched — the episode is over.
        self.assertIsNone(hook_mod.llm_request_middleware(
            request={"max_tokens": 999999}, session_id=self.sid))
        self.assertEqual(self._store().get_block_count(self.sid), 0)

    # -- ratio math (128K and 512K windows) --------------------------------

    def test_ratio_math_across_windows(self):
        for ctx in (128_000, 512_000):
            e = self._engine(ctx=ctx)
            self.assertEqual(
                e.doc_tokens(),
                max(e.doc_min_tokens, min(e.doc_max_tokens,
                                          int(e.doc_ratio * ctx))))
            self.assertEqual(e.clamp_tokens(), int(e.authoring_clamp_ratio * ctx))
            self.assertEqual(e.tail_budget(), int(e.keep_tokens_ratio * ctx))
        # the 512K doc is ceiling-clamped, the 128K doc is not
        big = self._engine(ctx=512_000)
        self.assertEqual(big.doc_tokens(), big.doc_max_tokens)


class UnboundEngineRebindTests(unittest.TestCase):
    """Self-heal for unbound engine copies (Dec-10 2026 netwatch blackout).

    The live failure: the agent was rebuilt through a path that skipped
    on_session_start; the copy's provider readings were skipped
    ('real-reading write skipped'), turn-start detection died for hours, the
    session ran to 364K tokens on a 262K window with 'handoff NEVER
    requested', and the host force-truncated it. Since then the hooks leave a
    live-session hint (every user turn and every tool call) and an unbound
    copy adopts a fresh hint in update_from_response instead of going blind.
    """

    def setUp(self):
        state_mod._STATE.clear()
        self.home = Path(tempfile.mkdtemp(prefix="handoff-test-rebind-"))
        self.sid = f"sess-rebind-{self._testMethodName}"

    def _store(self):
        st = state_mod.HandoffStore()
        st.set_engine_settings(0.75, 0.85, 0.90, str(self.home), enforce=0.85)
        return st

    def _events(self):
        path = self.home / "handoffs" / "events.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def test_unbound_copy_rebinds_from_fresh_hook_hint(self):
        store = self._store()
        store.note_live_session(self.sid)  # what both hooks do
        e = engine_mod.HandoffContextEngine()  # unbound: no on_session_start
        e.update_model(model="m", context_length=CTX)
        e._own_request_tokens = 900_000
        e.update_from_response({"prompt_tokens": 900_000})
        self.assertEqual(e.session_id, self.sid)
        reading = store.get_real_reading_full(self.sid)
        self.assertIsNotNone(reading, "the provider reading must reach the store")
        self.assertEqual(reading["prompt"], 900_000)
        self.assertIn("engine_rebound", [ev["event"] for ev in self._events()])
        # Detection is alive again: the next user turn gets the instruction.
        injected = hook_mod.pre_llm_call_handler(session_id=self.sid,
                                                 user_message="continue")
        self.assertIsNotNone(injected)
        self.assertIn("finalize_handoff", injected["context"])

    def test_stale_hint_is_not_adopted(self):
        store = self._store()
        state_mod._STATE["__live_session__"] = (self.sid, time.time() - 100_000)
        e = engine_mod.HandoffContextEngine()
        e.update_model(model="m", context_length=CTX)
        e._own_request_tokens = 900_000
        e.update_from_response({"prompt_tokens": 900_000})
        self.assertIsNone(e.session_id)
        self.assertTrue(getattr(e, "_warned_unbound_write", False),
                        "the once-per-copy warning must still cover the miss")
        self.assertIsNone(store.get_real_reading_full(self.sid))

    def test_bound_engine_keeps_its_own_session(self):
        store = self._store()
        other = "sess-other-interleaved"
        e = engine_mod.HandoffContextEngine()
        e.on_session_start(self.sid, hermes_home=str(self.home))
        e.update_model(model="m", context_length=CTX)
        store.note_live_session(other)  # another session touched the hooks
        e._own_request_tokens = 900_000
        e.update_from_response({"prompt_tokens": 900_000})
        self.assertEqual(e.session_id, self.sid)
        self.assertIsNone(store.get_real_reading_full(other))
        self.assertEqual(store.get_real_reading_full(self.sid)["prompt"], 900_000)

    def test_pre_tool_call_notes_the_live_session(self):
        self._store()
        res = hook_mod.pre_tool_call_handler(tool_name="terminal",
                                             session_id=self.sid)
        self.assertIsNone(res)  # no pressure, no enforcement — unchanged fast path
        hint = state_mod.HandoffStore().get_live_session(60)
        self.assertIsNotNone(hint)
        self.assertEqual(hint[0], self.sid)


class EnforceFromUrgentTests(unittest.TestCase):
    """The tool lockout defaults to engaging at the URGENT tier (Dec-11 burst).

    Live burst (session 4fc79e1ac06f): the request landed at 0.87 and the
    agent stayed free to research until the old 0.90 engage point — two
    parallel ~79K-char patch results (~20K tokens each) landed in ONE API
    gap, usage jumped 0.87 -> 1.045, the lockout never got a call to refuse,
    and the lossy fallback ate the session (kept 0 messages). The engage
    point now defaults to the urgent tier; context.handoff.enforce_ratio is
    an explicit override, validated to sit within [soft, hard].
    """

    def setUp(self):
        state_mod._STATE.clear()
        self.home = Path(tempfile.mkdtemp(prefix="handoff-test-urgent-"))
        self.sid = f"sess-urgent-{self._testMethodName}"

    def _engine_with(self, settings, ctx=CTX):
        old = engine_mod._load_settings
        engine_mod._load_settings = lambda: dict(settings)
        try:
            e = engine_mod.HandoffContextEngine()
        finally:
            engine_mod._load_settings = old
        e.on_session_start(self.sid, hermes_home=str(self.home))
        e.update_model(model="m", context_length=ctx)
        return e

    def test_default_engage_is_the_urgent_tier(self):
        e = self._engine_with({"soft_ratio": 0.75, "urgent_ratio": 0.85,
                               "hard_ratio": 0.90})
        self.assertEqual(e.enforce_ratio, 0.85)

    def test_explicit_enforce_ratio_still_wins(self):
        e = self._engine_with({"soft_ratio": 0.75, "urgent_ratio": 0.85,
                               "hard_ratio": 0.95, "enforce_ratio": 0.90})
        self.assertEqual(e.enforce_ratio, 0.90)

    def test_out_of_band_enforce_ratio_is_clamped(self):
        e = self._engine_with({"soft_ratio": 0.75, "urgent_ratio": 0.85,
                               "hard_ratio": 0.90, "enforce_ratio": 0.99})
        self.assertEqual(e.enforce_ratio, 0.90)

    def test_lockout_engages_between_urgent_and_hard(self):
        # Exactly the burst shape: authoring with a corroborated reading at
        # 0.86 — under the old 0.90 engage point this call went through and
        # landed ~40K tokens of patch results.
        e = self._engine_with({"soft_ratio": 0.75, "urgent_ratio": 0.85,
                               "hard_ratio": 0.90})
        st = state_mod.HandoffStore()
        st.set_phase(self.sid, state_mod.PHASE_AUTHORING)
        st.set_real_reading(self.sid, int(0.86 * CTX), int(0.86 * CTX),
                            context_length=CTX)
        res = hook_mod.pre_tool_call_handler(tool_name="terminal",
                                             session_id=self.sid)
        self.assertIsNotNone(res, "research at 86% with urgent=0.85 must lock")
        self.assertEqual(res["action"], "block")


class LossyTailFloorTests(unittest.TestCase):
    """The lossy fallback must never retain ZERO messages (Dec-11 amnesia).

    Live failure: 137 messages -> 1 with 'kept 0, ~0 tokens' — the freshest
    message was an assistant message carrying two huge patch tool-call
    argument blobs, and _bounded_tail stops at the first message that does
    not fit, so the retained tail was empty and the session resumed with no
    working context at all. The fallback now trims the newest non-tool
    message to fit instead of dropping it (tool results are not floored —
    orphan results break providers; dangling tool_calls are stripped).
    """

    def setUp(self):
        state_mod._STATE.clear()
        self.home = Path(tempfile.mkdtemp(prefix="handoff-test-floor-"))
        self.sid = f"sess-floor-{self._testMethodName}"

    def _engine(self, ctx=100_000):
        e = engine_mod.HandoffContextEngine()
        e.on_session_start(self.sid, hermes_home=str(self.home))
        e.update_model(model="m", context_length=ctx)
        return e  # truncation tail budget = 10,000 tokens

    def _events(self):
        path = self.home / "handoffs" / "events.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def test_huge_assistant_is_trimmed_not_dropped(self):
        e = self._engine()
        big_args = json.dumps({"new_string": "p" * 200_000})  # ~50K tokens
        asst = {"role": "assistant", "content": "",
                "tool_calls": [{"id": "c1", "type": "function",
                                "function": {"name": "patch",
                                             "arguments": big_args}}]}
        msgs = [{"role": "system", "content": "sys"},
                {"role": "user", "content": "fix it"}, asst]
        result = e._safety_truncate(msgs, tokens=150_000, caller="in-turn",
                                    basis=engine_mod.BASIS_PROVIDER)
        floored = [m for m in result
                   if m.get("role") != "system"
                   and not m.get(engine_mod.COMPRESSED_SUMMARY_METADATA_KEY)]
        self.assertEqual(len(floored), 1, "the newest message must be floored")
        kept = floored[0]
        self.assertEqual(kept["role"], "assistant")
        self.assertNotIn("tool_calls", kept, "no dangling tool_use reference")
        self.assertIn("trimmed", kept["content"])
        self.assertLessEqual(engine_mod._message_tokens(kept),
                             int(0.10 * e.context_length))
        self.assertNotIn("p" * 200_000, json.dumps(kept))
        lossy = [ev for ev in self._events() if ev["event"] == "lossy_truncation"]
        self.assertTrue(lossy[0]["floor_trimmed"])
        self.assertEqual(lossy[0]["tail_messages"], 1)

    def test_huge_tool_result_is_not_floored(self):
        e = self._engine()
        tool = {"role": "tool", "tool_call_id": "c1", "content": "r" * 200_000}
        msgs = [{"role": "system", "content": "sys"},
                {"role": "user", "content": "go"}, tool]
        result = e._safety_truncate(msgs, tokens=150_000, caller="in-turn",
                                    basis=engine_mod.BASIS_PROVIDER)
        # system + note only: an orphan tool result would break providers.
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["role"], "system")
        self.assertIn("SAFETY TRUNCATION", result[1]["content"])
        lossy = [ev for ev in self._events() if ev["event"] == "lossy_truncation"]
        self.assertFalse(lossy[0]["floor_trimmed"])

    def test_normal_sized_tail_still_kept_verbatim(self):
        e = self._engine()
        msgs = [{"role": "system", "content": "sys"}]
        for i in range(10):
            msgs.append({"role": "user", "content": f"u{i} " + "u" * 30_000})
        result = e._safety_truncate(msgs, tokens=150_000, caller="in-turn",
                                    basis=engine_mod.BASIS_PROVIDER)
        kept = [m for m in result
                if m.get("role") != "system"
                and not m.get(engine_mod.COMPRESSED_SUMMARY_METADATA_KEY)]
        self.assertGreaterEqual(len(kept), 1)
        self.assertTrue(all("trimmed by handoff" not in str(m.get("content"))
                            for m in kept),
                        "messages within budget are never touched")
        lossy = [ev for ev in self._events() if ev["event"] == "lossy_truncation"]
        self.assertFalse(lossy[0]["floor_trimmed"])


if __name__ == "__main__":
    unittest.main()
