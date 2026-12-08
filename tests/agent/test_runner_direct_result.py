from unittest.mock import AsyncMock, MagicMock

import pytest

from agent.runner_helpers import make_run_spec
from nanobot.agent.runner import AgentRunner
from nanobot.agent.tools.base import ToolResult
from nanobot.providers.base import LLMProvider, LLMResponse, ToolCallRequest


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["direct", "error", "terminal_error", "mixed", "injected"])
async def test_tool_owned_final_response_preserves_citations_and_normal_continuations(mode):
    answer = "原文支持这一结论。 [1]\n\n参考文献\n[1] Paper，第 3 页\n原文：The exact quote."
    provider = MagicMock(spec=LLMProvider)
    calls = [ToolCallRequest(id="c1", name="audited_answer", arguments={})]
    if mode == "mixed":
        calls.append(ToolCallRequest(id="c2", name="other_work", arguments={}))
    provider.chat_stream_with_retry = AsyncMock(side_effect=[
        LLMResponse(content=None, tool_calls=calls), LLMResponse(content="continued")])
    tools = MagicMock()
    tools.get_definitions.return_value = []
    pending = []

    async def execute(*args, **kwargs):
        if mode == "injected":
            pending.append({"role": "user", "content": "还有一个任务"})
        return ToolResult('{"answer":"model-facing payload"}', is_error=mode in {"error", "terminal_error"},
                          final_content=None if mode == "error" else answer)

    async def inject():
        batch = pending[:]
        pending.clear()
        return batch

    tools.execute = AsyncMock(side_effect=execute)
    checkpoints = []

    async def checkpoint(state):
        checkpoints.append(state)

    result = await AgentRunner().run(make_run_spec(provider,
        initial_messages=[{"role": "user", "content": "answer with citations"}], tools=tools,
        model="test-model", max_iterations=3, max_tool_result_chars=1000,
        checkpoint_callback=checkpoint, injection_callback=inject))
    assert result.final_content == (answer if mode in {"direct", "terminal_error"} else "continued")
    assert provider.chat_stream_with_retry.await_count == (1 if mode in {"direct", "terminal_error"} else 2)
    assert tools.execute.await_count == len(calls)
    if mode in {"direct", "terminal_error", "injected"}:
        assert any(m.get("role") == "assistant" and m.get("content") == answer for m in result.messages)
        assert any(c["phase"] == "final_response" and c["assistant_message"]["content"] == answer for c in checkpoints)
    if mode == "terminal_error":
        assert result.tool_events[0]["status"] == "error"
        assert not result.tools_used
    if mode == "injected":
        assert result.had_injections
        assert any(m.get("content") == "还有一个任务" for m in result.messages)
