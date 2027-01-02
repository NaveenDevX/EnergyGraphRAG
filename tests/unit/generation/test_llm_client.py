import pytest

from graphRAG.generation.llm_client import (
    LLMClient, LLMClientConfig, LLMTimeout, LLMUnavailable, PermanentLLMError, TransientLLMError,
)
from graphRAG.generation.models import Message
from graphRAG.generation.providers.fake import FakeProvider, Step

MSGS = [Message(role="system", content="s"), Message(role="user", content="u")]
LONG = "Hello there, this is a long answer [E1]."          # 39 chars; the fake streams 8 per piece


def make(*providers, **cfg):
    sleeps: list[float] = []
    client = LLMClient(list(providers), LLMClientConfig(**cfg), sleep=sleeps.append, jitter=lambda d: d)
    return client, sleeps


def run_stream(client):
    events = list(client.stream(MSGS))
    return events, "".join(e.text for e in events if e.type == "delta")


# ----------------------------------------------------------------------------- complete()
def test_complete_success_passes_settings_and_accounts_usage():
    p = FakeProvider("m1", ["Answer [E1]."])
    client, sleeps = make(p, max_tokens=321, temperature=0.0, timeout_s=9)
    r = client.complete(MSGS)
    assert r.text == "Answer [E1]." and r.model == "m1" and sleeps == []
    assert p.requests[0][1] == {"max_tokens": 321, "temperature": 0.0, "timeout_s": 9}
    assert (r.usage.input_tokens, r.usage.output_tokens, r.usage.final_model) == (100, 20, "m1")


def test_transient_error_is_retried_with_exponential_backoff():
    p = FakeProvider("m1", [TransientLLMError("429"), TransientLLMError("503"), "Fine."])
    client, sleeps = make(p)                                   # max_retries=2, base 0.5
    r = client.complete(MSGS)
    assert r.text == "Fine." and p.calls == 3 and sleeps == [0.5, 1.0]
    assert [a.outcome for a in r.usage.attempts] == ["error", "error", "ok"]


def test_backoff_is_capped_and_not_slept_after_the_last_try():
    p = FakeProvider("m1", [TransientLLMError("x")] * 8)
    client, sleeps = make(p, max_retries=5, backoff_base_s=0.5, backoff_max_s=4)
    with pytest.raises(LLMUnavailable):
        client.complete(MSGS)
    assert sleeps == [0.5, 1.0, 2.0, 4.0, 4.0]                 # 6 calls -> 5 sleeps, last capped


def test_exhausted_retries_fall_back_to_next_model():
    primary = FakeProvider("big", [TransientLLMError("down")] * 3)
    backup = FakeProvider("small", ["From backup."])
    client, _ = make(primary, backup)
    r = client.complete(MSGS)
    assert r.text == "From backup." and r.model == "small" and primary.calls == 3 and backup.calls == 1
    assert [a.model for a in r.usage.attempts] == ["big", "big", "big", "small"]
    assert r.usage.final_model == "small"


def test_permanent_error_skips_retries_and_goes_straight_to_fallback():
    primary = FakeProvider("big", [PermanentLLMError("context too long")])
    backup = FakeProvider("small", ["OK."])
    client, sleeps = make(primary, backup)
    assert client.complete(MSGS).model == "small" and primary.calls == 1 and sleeps == []


def test_all_models_failing_raises_with_attempts_attached():
    client, _ = make(FakeProvider("a", [PermanentLLMError("no")]), FakeProvider("b", [PermanentLLMError("no")]))
    with pytest.raises(LLMUnavailable) as e:
        client.complete(MSGS)
    assert [a.model for a in e.value.usage.attempts] == ["a", "b"] and "no" in str(e.value)


def test_timeout_is_recorded_as_timeout_and_empty_completion_is_transient():
    p = FakeProvider("m1", [LLMTimeout("slow"), Step(text="   "), "Good."])
    client, _ = make(p)
    r = client.complete(MSGS)
    assert [a.outcome for a in r.usage.attempts] == ["timeout", "error", "ok"] and r.text == "Good."


def test_client_requires_a_provider():
    with pytest.raises(ValueError):
        LLMClient([])


def test_config_from_settings_and_validation():
    cfg = LLMClientConfig.from_settings({"generation": {"llm": {"max_retries": 4, "commit_after_chars": 40}}})
    assert (cfg.max_retries, cfg.commit_after_chars, cfg.temperature) == (4, 40, 0.0)
    with pytest.raises(ValueError):
        LLMClientConfig(max_retries=-1)


# ----------------------------------------------------------------------------- stream()
def test_stream_happy_path_yields_deltas_then_done_with_usage():
    p = FakeProvider("m1", [LONG])
    client, _ = make(p)
    events, streamed = run_stream(client)
    assert streamed == LONG and events[-1].type == "done" and events[-1].full_text == LONG
    assert sum(e.type == "delta" for e in events) > 1             # really streamed in pieces
    u = events[-1].usage
    assert (u.input_tokens, u.output_tokens) == (100, 20) and u.attempts[0].streamed


def test_failure_before_first_token_retries_invisibly():
    p = FakeProvider("m1", [TransientLLMError("reset"), LONG])
    events, streamed = run_stream(make(p)[0])
    assert streamed == LONG and events[-1].type == "done" and p.calls == 2


def test_failure_before_first_token_falls_back_without_mixing_output():
    primary = FakeProvider("big", [TransientLLMError("x")] * 3)
    backup = FakeProvider("small", ["Backup answer [E1]."])
    events, streamed = run_stream(make(primary, backup)[0])
    assert streamed == "Backup answer [E1]." and events[-1].model == "small"
    assert [a.model for a in events[-1].usage.attempts] == ["big", "big", "big", "small"]


def test_failure_after_commit_is_never_retried_or_fallen_back():
    primary = FakeProvider("big", [Step(text=LONG, error=TransientLLMError("dropped"), fail_after_chars=16)])
    backup = FakeProvider("small", ["Backup."])
    events, streamed = run_stream(make(primary, backup)[0])
    last = events[-1]
    assert last.type == "error" and last.committed is True
    assert streamed == LONG[:16] and last.full_text == LONG[:16]          # exactly what the caller already got
    assert primary.calls == 1 and backup.calls == 0                       # no retry, no fallback
    assert last.usage.attempts[0].outcome == "interrupted"
    assert not any(e.type == "done" for e in events)


def test_buffered_mode_makes_early_failures_invisible():
    steps = [Step(text=LONG, error=TransientLLMError("dropped"), fail_after_chars=10)] * 3
    primary, backup = FakeProvider("big", steps), FakeProvider("small", ["Clean backup answer [E1]."])
    events, streamed = run_stream(make(primary, backup, commit_after_chars=20)[0])
    assert streamed == "Clean backup answer [E1]." and events[-1].type == "done" and primary.calls == 3


def test_buffered_mode_failure_after_threshold_is_committed():
    primary = FakeProvider("big", [Step(text=LONG, error=TransientLLMError("dropped"), fail_after_chars=25)])
    backup = FakeProvider("small", ["Backup."])
    events, streamed = run_stream(make(primary, backup, commit_after_chars=20)[0])
    assert events[-1].type == "error" and events[-1].committed and streamed == LONG[:25]
    assert backup.calls == 0


def test_short_stream_below_threshold_is_flushed_at_the_end():
    events, streamed = run_stream(make(FakeProvider("m1", ["Short [E1]."]), commit_after_chars=500)[0])
    assert streamed == "Short [E1]." and events[-1].type == "done"


def test_empty_stream_is_transient():
    p = FakeProvider("m1", [Step(text=""), "Second try [E1]."])
    events, streamed = run_stream(make(p)[0])
    assert streamed == "Second try [E1]." and p.calls == 2


def test_stream_permanent_error_skips_retries_and_uses_fallback():
    primary = FakeProvider("big", [PermanentLLMError("blocked")])
    backup = FakeProvider("small", ["Safe answer [E1]."])
    events, streamed = run_stream(make(primary, backup)[0])
    assert streamed == "Safe answer [E1]." and primary.calls == 1


def test_stream_total_failure_ends_with_uncommitted_error_event():
    events, streamed = run_stream(make(FakeProvider("a", [PermanentLLMError("no")]),
                                       FakeProvider("b", [PermanentLLMError("no")]))[0])
    assert streamed == "" and len(events) == 1
    e = events[0]
    assert e.type == "error" and e.committed is False and "all models failed" in e.error
    assert [a.model for a in e.usage.attempts] == ["a", "b"]


def test_fake_step_rejects_a_failure_point_that_can_never_trigger():
    with pytest.raises(ValueError, match="fail_after_chars"):
        Step(text="abc", error=TransientLLMError("x"), fail_after_chars=3)
    Step(text="abcd", error=TransientLLMError("x"), fail_after_chars=3)      # fine: fails after 3 of 4