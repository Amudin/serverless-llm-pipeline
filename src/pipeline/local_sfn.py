# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

"""Local interpreter for the subset of Amazon States Language used by
statemachine/pipeline.asl.json, so tests run the deployed definition.

Supports Task, Map (inline), Choice, Pass, Succeed and Fail; InputPath,
Parameters, ResultPath, OutputPath; Retry and Catch; JSONPath like `$.a.b[0]`
and `$$.Map.Item.Value`.
"""

from __future__ import annotations

import copy
import json
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

Handler = Callable[[dict[str, Any], Any], Any]

_TOKEN = re.compile(r"\.([A-Za-z_][\w-]*)|\[(\d+)\]")


class ExecutionFailed(Exception):
    def __init__(self, error: str, cause: str = "") -> None:
        super().__init__(f"{error}: {cause}")
        self.error = error
        self.cause = cause


class _TaskError(Exception):
    def __init__(self, name: str, cause: str) -> None:
        super().__init__(cause)
        self.name = name
        self.cause = cause


@dataclass
class ExecutionResult:
    status: str
    output: Any = None
    error: str | None = None
    cause: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)


def _tokens(path: str, root: str) -> list[str | int]:
    rest = path[len(root) :]
    out: list[str | int] = []
    pos = 0
    for m in _TOKEN.finditer(rest):
        if m.start() != pos:
            raise ValueError(f"unsupported JSONPath: {path}")
        out.append(m.group(1) if m.group(1) is not None else int(m.group(2)))
        pos = m.end()
    if pos != len(rest):
        raise ValueError(f"unsupported JSONPath: {path}")
    return out


def get_path(data: Any, path: str, context: dict[str, Any] | None = None) -> Any:
    if path.startswith("$$"):
        target, tokens = context or {}, _tokens(path, "$$")
    elif path.startswith("$"):
        target, tokens = data, _tokens(path, "$")
    else:
        raise ValueError(f"path must start with $: {path}")
    for tok in tokens:
        try:
            target = target[tok]
        except (KeyError, IndexError, TypeError):
            raise _TaskError("States.Runtime", f"path {path} not found in input") from None
    return target


def set_path(data: Any, path: str | None, value: Any) -> Any:
    if path is None:
        return data
    if path == "$":
        return value
    tokens = _tokens(path, "$")
    result = copy.deepcopy(data) if isinstance(data, dict) else {}
    target = result
    for tok in tokens[:-1]:
        target = target.setdefault(tok, {})
    target[tokens[-1]] = value
    return result


def resolve_template(template: Any, data: Any, context: dict[str, Any]) -> Any:
    if isinstance(template, dict):
        out = {}
        for key, value in template.items():
            if key.endswith(".$"):
                out[key[:-2]] = get_path(data, value, context)
            else:
                out[key] = resolve_template(value, data, context)
        return out
    if isinstance(template, list):
        return [resolve_template(v, data, context) for v in template]
    return template


_COMPARATORS: dict[str, Callable[[Any, Any], bool]] = {
    "StringEquals": lambda a, b: isinstance(a, str) and a == b,
    "NumericEquals": lambda a, b: isinstance(a, (int, float)) and a == b,
    "NumericLessThan": lambda a, b: isinstance(a, (int, float)) and a < b,
    "NumericLessThanEquals": lambda a, b: isinstance(a, (int, float)) and a <= b,
    "NumericGreaterThan": lambda a, b: isinstance(a, (int, float)) and a > b,
    "NumericGreaterThanEquals": lambda a, b: isinstance(a, (int, float)) and a >= b,
    "BooleanEquals": lambda a, b: isinstance(a, bool) and a == b,
}


def _rule_matches(rule: dict[str, Any], data: Any) -> bool:
    if "And" in rule:
        return all(_rule_matches(r, data) for r in rule["And"])
    if "Or" in rule:
        return any(_rule_matches(r, data) for r in rule["Or"])
    if "Not" in rule:
        return not _rule_matches(rule["Not"], data)
    variable = rule["Variable"]
    if "IsPresent" in rule:
        try:
            get_path(data, variable)
            present = True
        except _TaskError:
            present = False
        return present == rule["IsPresent"]
    try:
        value = get_path(data, variable)
    except _TaskError:
        return False
    for name, fn in _COMPARATORS.items():
        if name in rule:
            return fn(value, rule[name])
    raise ValueError(f"unsupported Choice rule: {rule}")


def _error_matches(error_equals: list[str], name: str) -> bool:
    return (
        "States.ALL" in error_equals
        or name in error_equals
        or ("States.TaskFailed" in error_equals and not name.startswith("States."))
    )


class LocalStateMachine:
    def __init__(
        self,
        definition: dict[str, Any],
        resources: dict[str, Handler],
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.definition = definition
        self.resources = resources
        self.sleep = sleep

    @classmethod
    def from_file(cls, path: str | Path, resources: dict[str, Handler], **kwargs: Any) -> LocalStateMachine:
        return cls(json.loads(Path(path).read_text()), resources, **kwargs)

    def run(self, payload: dict[str, Any]) -> ExecutionResult:
        history: list[dict[str, Any]] = []
        try:
            output = self._run_states(self.definition, payload, {}, history)
            return ExecutionResult("SUCCEEDED", output=output, history=history)
        except ExecutionFailed as exc:
            return ExecutionResult("FAILED", error=exc.error, cause=exc.cause, history=history)

    def _run_states(self, machine: dict, data: Any, context: dict, history: list) -> Any:
        name = machine["StartAt"]
        states = machine["States"]
        while True:
            state = states[name]
            started = time.perf_counter()
            history.append({"type": "StateEntered", "state": name})
            next_name, data = self._run_state(name, state, data, context, history)
            history.append(
                {"type": "StateExited", "state": name, "ms": round((time.perf_counter() - started) * 1000, 2)}
            )
            if next_name is None:
                return data
            name = next_name

    def _run_state(self, name: str, state: dict, data: Any, context: dict, history: list) -> tuple[str | None, Any]:
        kind = state["Type"]
        if kind == "Succeed":
            return None, data
        if kind == "Fail":
            raise ExecutionFailed(state.get("Error", "States.Fail"), state.get("Cause", ""))
        if kind == "Choice":
            for rule in state["Choices"]:
                if _rule_matches(rule, data):
                    return rule["Next"], data
            if "Default" not in state:
                raise ExecutionFailed("States.NoChoiceMatched", f"no rule matched in {name}")
            return state["Default"], data

        effective = get_path(data, state.get("InputPath", "$")) if state.get("InputPath", "$") is not None else {}
        if "Parameters" in state:
            effective = resolve_template(state["Parameters"], effective, context)

        if kind == "Pass":
            result = state.get("Result", effective)
            return self._finish(state, data, result)

        try:
            if kind == "Task":
                result = self._with_retry(state, lambda: self._invoke(state["Resource"], effective), history, name)
            elif kind == "Map":
                result = self._with_retry(state, lambda: self._map(state, effective, history), history, name)
            else:
                raise ValueError(f"unsupported state type {kind}")
        except _TaskError as err:
            for catcher in state.get("Catch", []):
                if _error_matches(catcher["ErrorEquals"], err.name):
                    history.append({"type": "Caught", "state": name, "error": err.name})
                    error_output = {"Error": err.name, "Cause": err.cause}
                    return catcher["Next"], set_path(data, catcher.get("ResultPath", "$"), error_output)
            raise ExecutionFailed(err.name, err.cause) from None
        return self._finish(state, data, result)

    def _finish(self, state: dict, data: Any, result: Any) -> tuple[str | None, Any]:
        out = set_path(data, state.get("ResultPath", "$"), result)
        if state.get("OutputPath", "$") != "$":
            out = get_path(out, state["OutputPath"])
        return (None if state.get("End") else state["Next"]), out

    def _invoke(self, resource: str, payload: Any) -> Any:
        handler = self.resources.get(resource)
        if handler is None:
            raise _TaskError("States.Runtime", f"no local handler registered for {resource}")
        try:
            # Lambda serialises payloads as JSON; do the same so bad results fail here too.
            return json.loads(json.dumps(handler(copy.deepcopy(payload), None)))
        except _TaskError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise _TaskError(type(exc).__name__, str(exc)) from exc

    def _with_retry(self, state: dict, fn: Callable[[], Any], history: list, name: str) -> Any:
        attempts: dict[int, int] = {}
        while True:
            try:
                return fn()
            except _TaskError as err:
                for i, retrier in enumerate(state.get("Retry", [])):
                    if _error_matches(retrier["ErrorEquals"], err.name):
                        used = attempts.get(i, 0)
                        if used >= retrier.get("MaxAttempts", 3):
                            raise
                        attempts[i] = used + 1
                        delay = retrier.get("IntervalSeconds", 1) * retrier.get("BackoffRate", 2.0) ** used
                        history.append({"type": "Retry", "state": name, "error": err.name, "attempt": used + 1})
                        self.sleep(delay)
                        break
                else:
                    raise

    def _map(self, state: dict, data: Any, history: list) -> list[Any]:
        items = get_path(data, state.get("ItemsPath", "$"))
        if not isinstance(items, list):
            raise _TaskError("States.Runtime", "ItemsPath did not resolve to a list")
        processor = state.get("ItemProcessor") or state["Iterator"]
        selector = state.get("ItemSelector") or state.get("Parameters")

        def run_item(index: int, item: Any) -> Any:
            context = {"Map": {"Item": {"Index": index, "Value": item}}}
            item_input = resolve_template(selector, data, context) if selector else item
            item_history: list = []
            try:
                return self._run_states(processor, item_input, context, item_history)
            except ExecutionFailed as exc:
                raise _TaskError(exc.error, exc.cause) from None
            finally:
                history.extend(dict(h, item=index) for h in item_history)

        workers = state.get("MaxConcurrency") or len(items) or 1
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(run_item, i, item) for i, item in enumerate(items)]
            return [f.result() for f in futures]
