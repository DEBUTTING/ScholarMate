"""Use the admitted nanobot provider/model, including its usage instrumentation."""
from scholarmate.completion import CompletionError
from nanobot.utils.helpers import estimate_prompt_tokens_chain
from nanobot.utils.llm_runtime import LLMRuntime


class RuntimeCompletion:
    def __init__(self, runtime: LLMRuntime, *, routing_reasoning_effort: str | None = None,
                 generation_reasoning_effort: str | None = None, audit_reasoning_effort: str | None = None,
                 stream: bool = False):
        self.runtime = runtime
        self.routing_reasoning_effort = routing_reasoning_effort
        self.generation_reasoning_effort = generation_reasoning_effort
        self.audit_reasoning_effort = audit_reasoning_effort
        self.stream = stream

    async def complete(self, stage: str, instruction: str, payload: str) -> str:
        runtime = self.runtime
        messages = [{"role": "system", "content": instruction}, {"role": "user", "content": payload}]
        output_budget = runtime.generation.max_tokens
        effort = runtime.generation.reasoning_effort
        if stage in {"NLU", "BriefPlan"} and self.routing_reasoning_effort is not None:
            effort = self.routing_reasoning_effort
        elif stage in {"Reflect", "Generate"} and self.generation_reasoning_effort is not None:
            effort = self.generation_reasoning_effort
        elif stage == "Grounding" and self.audit_reasoning_effort is not None:
            effort = self.audit_reasoning_effort
        estimated, _ = estimate_prompt_tokens_chain(runtime.provider, runtime.model, messages)
        if estimated + output_budget + 1024 > runtime.context_window_tokens:
            raise ValueError(f"{stage}: evidence exceeds model context budget")
        # Buffer the provider's completed response locally. Never expose draft or
        # audit deltas to channels; native retry, idle detection and timing remain active.
        if self.stream:
            async def consume_delta(_delta: str) -> None:
                pass  # Native observer measures TTFT; no draft reaches the user.

            async def recover_stream() -> None:
                pass  # No published prefix to undo; use only the final attempt's response.

            response = await runtime.provider.chat_stream_with_retry(
                messages=messages, model=runtime.model, temperature=0, max_tokens=output_budget,
                reasoning_effort=effort, on_content_delta=consume_delta, on_thinking_delta=consume_delta,
                on_stream_recover=recover_stream)
        else:
            response = await runtime.provider.chat_with_retry(
                messages=messages, model=runtime.model, temperature=0, max_tokens=output_budget,
                reasoning_effort=effort)
        reasons = {"error": "provider_error", "cancelled": "cancelled", "length": "output_limit"}
        if response.finish_reason in reasons:
            raise CompletionError(reasons[response.finish_reason])
        if response.tool_calls or not response.content:
            raise CompletionError("unexpected_tool_calls" if response.tool_calls else "empty_response")
        return response.content
