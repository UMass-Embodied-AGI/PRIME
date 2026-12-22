from __future__ import annotations

import copy

from .history import drop_oldest_turn, prune_image_batches, truncation_feedback
from .model import ModelRequestError, infra_failure, summarize_usage
from .observations import model_image
from .prompt import build_prompt
from .protocol import ToolCall, ToolInfraError, ToolResult, display_dumps, tool_infra_failure

INCOMPLETE_GENERATION = ("The previous generation was incomplete. No tools were executed. "
                         "Return a complete tool call.")
EMPTY_REPLY = ("Your previous reply had no final text or tool call. No tools were executed; the environment has not "
               "advanced. Return a complete valid tool call for the next action, or call finish if you intend to end "
               "the episode.")
TEXT_WITHOUT_TOOL_CALL = ("Your previous reply had no tool call. No tools were executed; the environment has not "
                          "advanced. Return a tool call for the next action, or call finish to end the episode.")
ONE_ROBOT_CALL = ("At most one robot-control tool call is allowed per model turn; no calls in this batch executed")


def has_visible_text(content):
    return (isinstance(content, str) and bool(content.strip())) or (
        isinstance(content, list) and any(
            isinstance(block, dict) and block.get("type") == "text"
            and isinstance(block.get("text"), str) and bool(block["text"].strip())
            for block in content))


def observation_message(observation, analysis_images, model_image_size):
    content = [{"type": "text", "text": "Current permitted observation:\n" + display_dumps(observation.text())}]
    for name, url in observation.images.items():
        content.extend([{"type": "text", "text": f"Camera: {name}"},
                        {"type": "image_url", "image_url": {"url": url}}])
    for url in analysis_images:
        content.extend([{"type": "text", "text": "Tool analysis image:"},
                        {"type": "image_url", "image_url": {"url": model_image(url, model_image_size)}}])
    return {"role": "user", "content": content}


class Runner:
    def __init__(self, session, model, tools):
        self.session, self.model, self.tools = session, model, tools
        self.turns = 0
        self.total_tokens = 0
        self.model_usages = []
        self.model_requests = 0
        self.usage_complete = True
        self.history_window_active = False
        self.infra_error = None  # set when the episode ends for an infrastructure reason
        session.runner = self
        self.messages = [{"role": "system", "content": build_prompt(session, tools)}]
        self.pending_analysis_images = []

    def log(self, event, payload):
        self.session.logger.record(event, payload)

    def run(self):
        session = self.session
        try:
            while session.can_step():
                if self.turns >= session.config.max_turns:
                    session.finish("budget_exhausted", "model_turn_budget")
                    break
                self.turns += 1
                if not self.prepare_request():
                    break
                self.model_requests += 1
                reply = self.model_call("generate", self.model.generate, copy.deepcopy(self.messages),
                                        self.tools.schemas())
                if reply is None:
                    break
                self.model_usages.append(copy.deepcopy(reply.usage or {}))
                self.log("model_reply", {"turn": self.turns, "message": reply.message, "usage": reply.usage,
                                         "finish_reason": reply.finish_reason})
                self.count_usage(reply.usage)
                if not session.can_step():
                    break
                self.handle_reply(copy.deepcopy(reply.message), reply.finish_reason)
        except Exception as error:
            session.finish("error", "model_or_runner_error")  # unless model_request_failed etc. was already set
            self.log("runtime_error", {"type": type(error).__name__, "error": str(error)})
            raise
        finally:
            self.log("episode_end", self.summary())
        return self.summary()

    def prepare_request(self):
        """Append this turn's observation and budget and apply the history policy. False when the episode ended
        meanwhile."""
        session = self.session
        if self.history_window_active:
            self.messages, _ = drop_oldest_turn(self.messages)
        self.messages.append(observation_message(session.observe(), self.pending_analysis_images,
                                                 session.config.model_image_size))
        self.pending_analysis_images.clear()
        self.messages.append(self.budget_message())
        prune_image_batches(self.messages, session.config.image_history_limit)
        if self.history_window_active:
            # drop more of the oldest turns until the exact prompt length fits the window
            while True:
                preflight_tokens = self.model_call("count_tokens", self.model.count_tokens,
                                                   copy.deepcopy(self.messages), self.tools.schemas())
                if preflight_tokens is None or preflight_tokens <= session.config.history_window_tokens:
                    break
                self.messages, dropped = drop_oldest_turn(self.messages)
                if not dropped:
                    break
        return session.can_step()

    def count_usage(self, usage):
        session = self.session
        total = usage.get("total_tokens")
        if total is None:
            self.usage_complete = False
        else:
            if isinstance(total, bool) or not isinstance(total, int) or total < 0:
                raise ValueError("Invalid model token usage")
            self.total_tokens += total
        prompt_tokens = usage.get("prompt_tokens")
        if (not self.history_window_active and isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool)
                and prompt_tokens >= session.config.history_window_tokens):
            self.history_window_active = True
        if self.total_tokens >= session.config.max_total_tokens:
            session.finish("budget_exhausted", "model_token_budget")

    def handle_reply(self, message, finish_reason):
        session = self.session
        if finish_reason == "length":
            # keep the visible text, drop the thinking and any tool calls, and say which turn was truncated
            if has_visible_text(message.get("content")):
                self.messages.append({"role": "assistant", "content": message["content"]})
            self.messages.append({"role": "user",
                                  "content": truncation_feedback(self.turns, session.config.model.max_tokens)})
            return
        if finish_reason == "content_filter":
            self.messages.append({"role": "user", "content": INCOMPLETE_GENERATION})
            return
        raw_calls = message.get("tool_calls") or []
        if not raw_calls:
            if not has_visible_text(message.get("content")):
                # thinking alone is no answer: it stays in the event log, not in the history
                self.log("invalid_model_reply", {"turn": self.turns, "error": "empty_response"})
                self.messages.append({"role": "user", "content": EMPTY_REPLY})
            else:
                self.messages.append(message)
                self.log("invalid_model_reply", {"turn": self.turns, "error": "text_without_tool_call"})
                self.messages.append({"role": "user", "content": TEXT_WITHOUT_TOOL_CALL})
            return
        try:
            calls = [ToolCall.from_api(raw) for raw in raw_calls]
            if len({c.id for c in calls}) != len(calls):
                raise ValueError("Duplicate tool call ids")
        except (KeyError, TypeError, ValueError) as error:
            # no invalid or unanswered tool_calls are left in the history
            self.messages.append({"role": "user", "content": f"Invalid tool call: {error}. Return a valid tool call."})
            self.log("invalid_model_reply", {"turn": self.turns, "error": str(error)})
            return
        self.messages.append(message)
        # python_exec is the one robot-control tool: two of them in one reply both fail unexecuted
        robot_calls = sum(call.name == "python_exec" for call in calls)
        turn_images = []
        for call in calls:
            began, reward_before = session.control_steps, session.reward_total
            try:
                if robot_calls > 1:
                    raise ValueError(ONE_ROBOT_CALL)
                result = self.tools.dispatch(call)
            except ValueError as error:
                result = ToolResult(False, "invalid_tool_call", session.observe(), session.control_steps - began,
                                    session.reward_total - reward_before, details={"error": str(error)})
            except Exception as error:
                result = self.tool_failure(call, error, began, reward_before)
            self.log("tool_result", {"turn": self.turns, "call": vars(call), "result": result.to_dict()})
            payload = result.to_model_dict(call.name, call.arguments)
            # images go into the next observation message, not the tool message
            turn_images.extend(payload.get("details", {}).pop("analysis_images", []))
            self.messages.append({"role": "tool", "tool_call_id": call.id, "content": display_dumps(payload)})
        self.pending_analysis_images.extend(turn_images)

    def tool_failure(self, call, error, began, reward_before):
        """A tool call that raised something other than ValueError. Infrastructure (protocol.tool_infra_failure, or
        an environment that can no longer be observed) ends the episode as error/tool_infra_error and raises
        ToolInfraError. Anything else is reported to the model as tool_runtime_error and the episode goes on."""
        session = self.session
        kind, observation = tool_infra_failure(error), None
        if kind is None:
            try:
                observation = session.observe()
            except Exception as unobservable:
                kind, error = "environment_unusable", unobservable
        if kind is not None:
            self.infra_error = {"kind": kind, "request": "tool", "tool": call.name, "turn": self.turns,
                                "error": f"{type(error).__name__}: {error}"}
            session.finish("error", "tool_infra_error")
            self.log("tool_infra_error", self.infra_error)
            raise ToolInfraError(self.infra_error) from error
        self.log("tool_runtime_error", {"turn": self.turns, "call": vars(call), "type": type(error).__name__,
                                        "error": str(error)})
        return ToolResult(False, "tool_runtime_error", observation, session.control_steps - began,
                          session.reward_total - reward_before, details={"error": f"{type(error).__name__}: {error}"})

    def model_call(self, request, function, messages, tools):
        """One model request (generate or count_tokens) with the episode's remaining wall time as its timeout.
        A timeout once that time is spent ends the episode on the wall-time budget (returns None). Any other timeout,
        a refused or dropped connection or an HTTP 5xx ends it as error/model_request_failed and raises
        ModelRequestError, so evaluations rerun the episode instead of scoring it."""
        session = self.session
        timeout = max(0.001, session.deadline - session.clock())
        try:
            return function(messages, tools, timeout_seconds=timeout)
        except Exception as error:
            kind = infra_failure(error)
            if kind is None:
                raise
            if kind == "timeout" and not session.can_step():
                self.log("model_request_timeout", {"turn": self.turns, "request": request,
                                                   "timeout_seconds": timeout, "reason": session.reason})
                return None
            self.infra_error = {"kind": kind, "request": request, "turn": self.turns,
                                "timeout_seconds": min(timeout, session.config.model.timeout_seconds),
                                "error": f"{type(error).__name__}: {error}"}
            session.finish("error", "model_request_failed")
            self.log("model_request_failed", self.infra_error)
            raise ModelRequestError(self.infra_error) from error

    def budget_message(self):
        # Every turn's budget stays in the history, so each says which turn it belongs to.
        return {"role": "user", "content": (
            f"Budget snapshot for model turn {self.turns}. Historical snapshots describe past budgets; "
            "only the latest snapshot is current.\n"
            "Current remaining_budget:\n" + display_dumps(self.session.remaining_budget()))}

    def summary(self):
        session = self.session
        return {"status": session.status, "reason": session.reason, "success": session.status == "success",
                "model_turns": self.turns, "reported_total_tokens": self.total_tokens,
                "token_usage_complete": self.usage_complete, "control_steps": session.control_steps,
                "model_usage": summarize_usage(self.model_usages, expected_calls=self.model_requests),
                "wall_time_seconds": session.clock() - session.started,
                "infra_error": self.infra_error}
