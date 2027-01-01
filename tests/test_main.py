from decimal import Decimal

import pytest
from pydantic_ai import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.usage import RequestUsage

from rick_and_morty_agent_loop import main as m


# --- helpers -----------------------------------------------------------------

URL = "https://rickandmortyapi.com/api/%s/%d"


def urls(kind, n):
    return [URL % (kind, i) for i in range(1, n + 1)]


def test_ids_parses_and_caps():
    assert _ids_of(3) == [1, 2, 3]
    assert len(_ids_of(m.MAX_IDS + 10)) == m.MAX_IDS


def _ids_of(n):
    return m._ids(urls("character", n))


def test_character_shrinks():
    raw = {
        "id": 1, "name": "Rick", "status": "Alive", "species": "Human",
        "type": "", "gender": "Male", "image": "img", "url": "u",
        "origin": {"name": "Earth", "url": "x"},
        "location": {"name": "Citadel", "url": "y"},
        "episode": urls("episode", 2),
    }
    assert m._character(raw) == {
        "id": 1, "name": "Rick", "status": "Alive", "species": "Human",
        "type": "", "gender": "Male", "origin": "Earth", "location": "Citadel",
        "episode_count": 2, "episode_ids": [1, 2],
    }


def test_location_shrinks_and_keeps_true_count():
    raw = {"id": 3, "name": "Earth", "type": "Planet", "dimension": "C-137",
           "residents": urls("character", 60), "url": "u"}
    out = m._location(raw)
    assert out["resident_count"] == 60
    assert len(out["resident_ids"]) == m.MAX_IDS
    assert "url" not in out


def test_episode_shrinks():
    raw = {"id": 1, "name": "Pilot", "air_date": "December 2, 2013",
           "episode": "S01E01", "characters": urls("character", 2), "url": "u"}
    assert m._episode(raw) == {
        "id": 1, "name": "Pilot", "air_date": "December 2, 2013",
        "episode": "S01E01", "character_count": 2, "character_ids": [1, 2],
    }


class FakeResource:
    def __init__(self, filter_result=None, get_result=None):
        self.filter_result, self.get_result = filter_result, get_result
        self.filter_kwargs = self.get_arg = None

    def filter(self, **kw):
        self.filter_kwargs = kw
        return self.filter_result

    def get(self, id):
        self.get_arg = id
        return self.get_result


def test_search_drops_blanks_stringifies_and_shrinks():
    res = FakeResource({"info": {"count": 5, "pages": 1}, "results": [{"v": 1}, {"v": 2}]})
    out = m._search(res, lambda r: {"s": r["v"]}, {"name": "rick", "page": 2, "x": None, "y": ""})
    assert res.filter_kwargs == {"name": "rick", "page": "2"}
    assert out == {"count": 5, "pages": 1, "results": [{"s": 1}, {"s": 2}]}


def test_search_passes_error_through():
    res = FakeResource({"error": "There is nothing here"})
    assert m._search(res, lambda r: r, {}) == {"error": "There is nothing here"}


def test_fetch_shrinks_and_passes_error():
    assert m._fetch(FakeResource(get_result={"a": 1}), lambda r: {"b": r["a"]}, {"id": 7}) == {"b": 1}
    res = FakeResource(get_result={"error": "nope"})
    assert m._fetch(res, lambda r: r, {"id": 7}) == {"error": "nope"}
    assert res.get_arg == 7


# --- run_tool ----------------------------------------------------------------


def call(name, args, id="c1"):
    return ToolCallPart(tool_name=name, args=args, tool_call_id=id)


def test_run_tool_unknown():
    out = m.run_tool(call("nope", {}))
    assert isinstance(out, ToolReturnPart)
    assert out.content == {"error": "no such tool: nope"}
    assert out.tool_call_id == "c1"


def test_run_tool_success_json_string_args(monkeypatch):
    seen = {}
    monkeypatch.setitem(m.TOOL_IMPLS, "search_characters", lambda a: seen.update(a) or {"ok": True})
    out = m.run_tool(call("search_characters", '{"name": "rick"}'))
    assert seen == {"name": "rick"}
    assert out.content == {"ok": True}
    assert out.tool_name == "search_characters"


def test_run_tool_bad_arguments():
    out = m.run_tool(call("get_character", "not json"))
    assert isinstance(out, ToolReturnPart)
    assert "error" in out.content


def test_run_tool_missing_required_arg_is_error(monkeypatch):
    monkeypatch.setattr(m.ramapi.Character, "get", lambda id: {"never": "called"})
    out = m.run_tool(call("get_character", {}))
    assert out.content["error"].startswith("KeyError")


def test_run_tool_exception_becomes_error(monkeypatch):
    def boom(id):
        raise RuntimeError("down")

    monkeypatch.setitem(m.TOOL_IMPLS, "get_character", lambda a: boom(a["id"]))
    out = m.run_tool(call("get_character", {"id": 1}))
    assert out.content == {"error": "RuntimeError: down"}


def test_run_tool_real_impl_with_patched_ramapi(monkeypatch):
    raw = {"id": 3, "name": "Earth", "type": "Planet", "dimension": "d",
           "residents": urls("character", 2)}
    monkeypatch.setattr(m.ramapi.Location, "get", lambda id: raw)
    out = m.run_tool(call("get_location", {"id": 3}))
    assert out.content["resident_ids"] == [1, 2]


# --- Trace -------------------------------------------------------------------


def resp(text="hi", *, inp=10, out=5, cost=None, **kw):
    return ModelResponse(
        parts=[TextPart(text)] if text else [],
        usage=RequestUsage(input_tokens=inp, output_tokens=out),
        **kw,
    )


def priced(monkeypatch, value):
    monkeypatch.setattr(m, "_cost", lambda r: value)


def test_trace_record_totals(monkeypatch, capsys):
    priced(monkeypatch, Decimal("0.5"))
    t = m.Trace()
    t.record(resp(inp=10, out=5), 1.0)
    t.record(resp(inp=20, out=1), 1.0)
    assert (t.turns, t.usage.input_tokens, t.usage.output_tokens) == (2, 30, 6)
    assert t.spent == Decimal("1.0") and t.priced
    assert "in=10" in capsys.readouterr().out


def test_trace_unpriced_turn_marks_floor(monkeypatch):
    t = m.Trace()
    priced(monkeypatch, Decimal("0.5"))
    t.record(resp(), 0.1)
    priced(monkeypatch, None)
    t.record(resp(), 0.1)
    assert t.spent == Decimal("0.5") and not t.priced
    assert "~$0.5000" in t.summary()


def test_trace_merge_and_summary(monkeypatch):
    priced(monkeypatch, Decimal("0.25"))
    a, b = m.Trace(), m.Trace()
    a.record(resp(inp=10, out=5), 0)
    b.record(resp(inp=1, out=2), 0)
    b.priced = False
    a.merge(b)
    assert a.turns == 2 and a.spent == Decimal("0.5") and not a.priced
    s = a.summary()
    assert "2 turns" in s and "in 11 / out 7" in s


def test_trace_summary_singular_and_no_cost():
    t = m.Trace(turns=1)
    s = t.summary()
    assert "1 turn " in s and "$" not in s


# --- _loop -------------------------------------------------------------------


class ScriptedModel:
    """Stands in for model_request_sync, replaying responses and logging calls."""

    def __init__(self, monkeypatch, responses):
        self.responses = list(responses)
        self.calls = []
        monkeypatch.setattr(m, "model_request_sync", self)

    def __call__(self, model, messages, *, model_settings, model_request_parameters):
        self.calls.append({"n": len(messages), "settings": model_settings,
                           "texts": _user_texts(messages)})
        return self.responses.pop(0)


def _user_texts(messages):
    return [p.content for msg in messages if isinstance(msg, ModelRequest)
            for p in msg.parts if isinstance(p, UserPromptPart)]


def run_loop(monkeypatch, responses, messages=None):
    script = ScriptedModel(monkeypatch, responses)
    monkeypatch.setattr(m, "_cost", lambda r: None)
    messages = [] if messages is None else messages
    return m._loop(object(), messages, m.Trace()), script, messages


def tool_resp(name="get_character", args=None, id="c1"):
    return ModelResponse(parts=[ToolCallPart(name, args or {"id": 1}, tool_call_id=id)])


def test_loop_direct_answer(monkeypatch):
    out, script, messages = run_loop(monkeypatch, [resp("  Rick.  ", finish_reason="stop")])
    assert out == "Rick."
    assert len(script.calls) == 1
    assert script.calls[0]["settings"]["tool_choice"] == "auto"
    assert isinstance(messages[-1], ModelResponse)


def test_loop_tool_call_then_answer(monkeypatch):
    monkeypatch.setitem(m.TOOL_IMPLS, "get_character", lambda a: {"name": "Rick"})
    out, script, messages = run_loop(monkeypatch, [tool_resp(), resp("Done")])
    assert out == "Done"
    result_req = messages[1]
    assert isinstance(result_req, ModelRequest)
    part = result_req.parts[0]
    assert isinstance(part, ToolReturnPart) and part.content == {"name": "Rick"}
    assert part.tool_call_id == "c1"


def test_loop_parallel_calls_share_one_request(monkeypatch):
    monkeypatch.setitem(m.TOOL_IMPLS, "get_character", lambda a: {"id": a["id"]})
    two = ModelResponse(parts=[
        ToolCallPart("get_character", {"id": 1}, tool_call_id="a"),
        ToolCallPart("get_character", {"id": 2}, tool_call_id="b"),
    ])
    _, _, messages = run_loop(monkeypatch, [two, resp("ok")])
    assert [p.tool_call_id for p in messages[1].parts] == ["a", "b"]


def test_loop_tool_call_with_stop_reason_still_runs_tool(monkeypatch):
    monkeypatch.setitem(m.TOOL_IMPLS, "get_character", lambda a: {})
    r = tool_resp()
    r.finish_reason = "stop"
    out, script, _ = run_loop(monkeypatch, [r, resp("end")])
    assert out == "end" and len(script.calls) == 2


def test_loop_deadline_injected_and_tools_off(monkeypatch):
    monkeypatch.setattr(m, "MAX_TURNS", 5)
    monkeypatch.setattr(m, "ANSWER_TURN", 3)
    monkeypatch.setitem(m.TOOL_IMPLS, "get_character", lambda a: {})
    out, script, messages = run_loop(
        monkeypatch, [tool_resp(id="1"), tool_resp(id="2"), resp("final")]
    )
    assert out == "final"
    choices = [c["settings"]["tool_choice"] for c in script.calls]
    assert choices == ["auto", "auto", "none"]
    assert m.DEADLINE not in script.calls[1]["texts"]
    assert m.DEADLINE in script.calls[2]["texts"]
    # Injected exactly once, joined to the tool-result request.
    assert _user_texts(messages).count(m.DEADLINE) == 1
    assert isinstance(messages[-2].parts[0], ToolReturnPart)
    assert messages[-2].parts[-1].content == m.DEADLINE


def test_loop_deadline_tools_stay_off_after_answer_turn(monkeypatch):
    monkeypatch.setattr(m, "MAX_TURNS", 4)
    monkeypatch.setattr(m, "ANSWER_TURN", 2)
    _, script, _ = run_loop(monkeypatch, [resp(None), resp(None), resp("x")])
    assert [c["settings"]["tool_choice"] for c in script.calls] == ["auto", "none", "none"]


def test_loop_blank_turns_nudged_then_answer(monkeypatch):
    out, script, messages = run_loop(monkeypatch, [resp(None), resp("   "), resp("ok")])
    assert out == "ok"
    assert _user_texts(messages).count(m.NUDGE) == 2


def test_loop_blank_turns_give_up(monkeypatch):
    blanks = [resp(None, finish_reason="stop") for _ in range(m.MAX_BLANK_TURNS + 1)]
    out, script, messages = run_loop(monkeypatch, blanks)
    assert out.startswith(f"stopped: {m.MAX_BLANK_TURNS + 1} blank turns")
    assert "'stop'" in out
    assert len(script.calls) == m.MAX_BLANK_TURNS + 1
    assert _user_texts(messages).count(m.NUDGE) == m.MAX_BLANK_TURNS


def test_loop_tool_call_resets_blank_count(monkeypatch):
    monkeypatch.setitem(m.TOOL_IMPLS, "get_character", lambda a: {})
    seq = [resp(None), resp(None), tool_resp(), resp(None), resp(None), resp("fin")]
    out, _, _ = run_loop(monkeypatch, seq)
    assert out == "fin"


@pytest.mark.parametrize("reason,expected", [
    ("content_filter", "refused: content filter"),
    ("length", "stopped: ran out of output tokens mid-message"),
    ("error", "stopped: the provider reported an error"),
])
def test_loop_finish_reasons(monkeypatch, reason, expected):
    # Text is present, so only the finish reason can explain the result.
    out, script, _ = run_loop(monkeypatch, [resp("partial answer", finish_reason=reason)])
    assert out == expected
    assert len(script.calls) == 1


def test_loop_finish_reason_beats_tool_calls(monkeypatch):
    r = tool_resp()
    r.finish_reason = "length"
    out, script, messages = run_loop(monkeypatch, [r])
    assert out.startswith("stopped: ran out")
    assert not any(isinstance(p, ToolReturnPart) for msg in messages for p in msg.parts)


def test_loop_max_turns_fallthrough(monkeypatch):
    monkeypatch.setattr(m, "MAX_TURNS", 3)
    monkeypatch.setattr(m, "ANSWER_TURN", 2)
    monkeypatch.setitem(m.TOOL_IMPLS, "get_character", lambda a: {})
    out, script, _ = run_loop(monkeypatch, [tool_resp(id=str(i)) for i in range(3)])
    assert out == "stopped: hit max turns without an answer"
    assert len(script.calls) == 3


def test_ask_adds_system_prompt_only_first_time(monkeypatch):
    ScriptedModel(monkeypatch, [resp("a"), resp("b")])
    monkeypatch.setattr(m, "_cost", lambda r: None)
    messages = []
    m.ask(object(), messages, "q1", m.Trace())
    m.ask(object(), messages, "q2", m.Trace())
    firsts = [p for p in messages[0].parts]
    assert firsts[0].content == m.SYSTEM_PROMPT
    assert all(p.part_kind != "system-prompt" for p in messages[2].parts)


# --- main() ------------------------------------------------------------------


class FakeModel:
    model_name = "fake"


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(m, "PROVIDER", "openai")
    monkeypatch.setattr(m, "MODEL", "")
    monkeypatch.setattr(m.client, "resolve", lambda p, mo: FakeModel())

    def feed(*inputs):
        it = iter(inputs)

        def fake_input(prompt=""):
            v = next(it)
            if isinstance(v, BaseException):
                raise v
            return v

        monkeypatch.setattr("builtins.input", fake_input)

    return feed


@pytest.mark.parametrize("word", ["exit", "quit", "q", "EXIT"])
def test_main_exit_words(session, monkeypatch, word):
    monkeypatch.setattr(m, "ask", lambda *a: pytest.fail("asked"))
    session(word)
    m.main()


def test_main_eof_exits(session):
    session(EOFError())
    m.main()


def test_main_blank_input_ignored(session, monkeypatch):
    monkeypatch.setattr(m, "ask", lambda *a: pytest.fail("asked"))
    session("   ", "q")
    m.main()


@pytest.mark.parametrize("word", ["new", "reset", "clear"])
def test_main_forget_clears_history(session, monkeypatch, capsys, word):
    lengths = []

    def fake_ask(model, messages, question, trace):
        lengths.append(len(messages))
        messages.append(ModelRequest(parts=[UserPromptPart(content=question)]))
        return "answer"

    monkeypatch.setattr(m, "ask", fake_ask)
    session("one", "two", word, "three", "q")
    m.main()
    assert lengths == [0, 1, 0]
    assert "(conversation forgotten)" in capsys.readouterr().out


@pytest.mark.parametrize("exc,text", [
    (RuntimeError("rate limited"), "failed: RuntimeError: rate limited"),
    (KeyboardInterrupt(), "(interrupted)"),
])
def test_main_error_rewinds_messages(session, monkeypatch, capsys, exc, text):
    seen = []

    def fake_ask(model, messages, question, trace):
        seen.append(len(messages))
        messages.append(ModelRequest(parts=[UserPromptPart(content=question)]))
        if question == "bad":
            messages.append(ModelRequest(parts=[]))  # half-finished exchange
            raise exc
        return "fine"

    monkeypatch.setattr(m, "ask", fake_ask)
    session("good", "bad", "again", "q")
    m.main()
    # After "good" there is 1 message; "bad" is rewound so "again" sees 1 again.
    assert seen == [0, 1, 1]
    assert text in capsys.readouterr().out
