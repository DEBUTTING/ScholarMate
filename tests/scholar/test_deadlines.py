import asyncio

import pytest

from nanobot.providers.base import GenerationSettings, LLMProvider, LLMResponse
from scholarmate.completion import CompletionError, structured_completion
from scholarmate.qa_models import Grounding
from scholarmate.qa_provider import RuntimeCompletion
from nanobot.utils.llm_runtime import LLMRuntime


@pytest.mark.asyncio
async def test_format_repair_shares_stage_deadline_instead_of_resetting_it():
    calls = []

    class Client:
        async def complete(self, stage, instruction, payload):
            calls.append(stage)
            await asyncio.sleep(.03)
            return "invalid json" if len(calls) == 1 else '{"claims":[]}'

    trace = []
    with pytest.raises(CompletionError, match="stage_timeout"):
        await structured_completion(Client(), "Grounding", "policy", {}, Grounding, trace, timeout_seconds=.05)
    assert len(calls) == 2 and trace[0].status == "invalid_json" and trace[-1].detail == "stage_timeout"


@pytest.mark.asyncio
async def test_external_cancellation_is_not_relabelled_as_a_timeout():
    entered = asyncio.Event()

    class Client:
        async def complete(self, *args):
            entered.set()
            await asyncio.Event().wait()

    trace = []
    task = asyncio.create_task(structured_completion(Client(), "Generate", "policy", {}, Grounding, trace,
                                                     timeout_seconds=45))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not trace


@pytest.mark.asyncio
async def test_native_retry_after_cannot_outlive_the_stage_budget():
    class BusyProvider(LLMProvider):
        def __init__(self):
            super().__init__(provider_name="test")
            self.calls = 0

        def get_default_model(self):
            return "busy"

        async def chat(self, **kwargs):
            self.calls += 1
            return LLMResponse(content="busy", finish_reason="error", error_status_code=503,
                               error_retry_after_s=120)

    provider = BusyProvider()
    runtime = LLMRuntime(provider, "busy", GenerationSettings(), 32000)
    trace = []
    with pytest.raises(CompletionError, match="stage_timeout"):
        await structured_completion(RuntimeCompletion(runtime, stream=True), "Grounding", "policy", {},
                                    Grounding, trace, timeout_seconds=.05)
    assert provider.calls == 1 and trace[-1].detail == "stage_timeout"


@pytest.mark.asyncio
async def test_buffered_stream_uses_only_completed_response():
    class Provider(LLMProvider):
        def get_default_model(self):
            return "stream"

        async def chat(self, **kwargs):
            pytest.fail("should use streaming transport")

        async def chat_stream(self, **kwargs):
            await kwargs["on_content_delta"]("not a validated answer")
            return LLMResponse(content='{"claims":[]}')

    runtime = LLMRuntime(Provider(provider_name="test"), "stream", GenerationSettings(), 32000)
    result = await RuntimeCompletion(runtime, stream=True).complete("Grounding", "policy", "{}")
    assert result == '{"claims":[]}'
