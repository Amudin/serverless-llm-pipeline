# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

import pytest

from pipeline.local_sfn import LocalStateMachine, get_path, set_path

from .conftest import no_sleep


class Boom(Exception):
    pass


def machine(states, start="A"):
    return {"StartAt": start, "States": states}


def test_jsonpath_get_and_set():
    data = {"a": {"b": [10, 20]}}
    assert get_path(data, "$.a.b[1]") == 20
    assert get_path({}, "$$.Map.Item.Value", {"Map": {"Item": {"Value": 7}}}) == 7
    out = set_path(data, "$.a.c", 1)
    assert out["a"]["c"] == 1 and "c" not in data["a"]
    assert set_path(data, None, 99) == data


def test_task_result_path_and_choice():
    definition = machine(
        {
            "A": {"Type": "Task", "Resource": "double", "ResultPath": "$.doubled", "Next": "C"},
            "C": {
                "Type": "Choice",
                "Choices": [{"Variable": "$.doubled", "NumericGreaterThan": 10, "Next": "Big"}],
                "Default": "Small",
            },
            "Big": {"Type": "Pass", "Result": "big", "ResultPath": "$.size", "End": True},
            "Small": {"Type": "Pass", "Result": "small", "ResultPath": "$.size", "End": True},
        }
    )
    sm = LocalStateMachine(definition, {"double": lambda e, c: e["n"] * 2})
    assert sm.run({"n": 3}).output == {"n": 3, "doubled": 6, "size": "small"}
    assert sm.run({"n": 8}).output["size"] == "big"


def test_retry_then_success():
    calls = {"n": 0}

    def flaky(event, ctx):
        calls["n"] += 1
        if calls["n"] < 3:
            raise Boom("not yet")
        return "ok"

    definition = machine(
        {
            "A": {
                "Type": "Task",
                "Resource": "flaky",
                "Retry": [{"ErrorEquals": ["Boom"], "MaxAttempts": 3}],
                "End": True,
            }
        }
    )
    result = LocalStateMachine(definition, {"flaky": flaky}, sleep=no_sleep).run({})
    assert result.status == "SUCCEEDED" and result.output == "ok"
    assert sum(1 for h in result.history if h["type"] == "Retry") == 2


def test_retry_exhausted_goes_to_catch():
    def always(event, ctx):
        raise Boom("nope")

    definition = machine(
        {
            "A": {
                "Type": "Task",
                "Resource": "always",
                "Retry": [{"ErrorEquals": ["Boom"], "MaxAttempts": 1}],
                "Catch": [{"ErrorEquals": ["States.ALL"], "ResultPath": "$.err", "Next": "F"}],
                "End": True,
            },
            "F": {"Type": "Fail", "Error": "Failed", "Cause": "caught"},
        }
    )
    result = LocalStateMachine(definition, {"always": always}, sleep=no_sleep).run({})
    assert result.status == "FAILED" and result.error == "Failed"
    assert any(h["type"] == "Caught" and h["error"] == "Boom" for h in result.history)


def test_uncaught_error_fails_execution():
    def bad(event, ctx):
        raise ValueError("bad input")

    result = LocalStateMachine(machine({"A": {"Type": "Task", "Resource": "bad", "End": True}}), {"bad": bad}).run({})
    assert result.status == "FAILED" and result.error == "ValueError"


def test_map_preserves_order_and_uses_item_selector():
    definition = machine(
        {
            "A": {
                "Type": "Map",
                "ItemsPath": "$.items",
                "MaxConcurrency": 3,
                "ItemSelector": {"prefix.$": "$.prefix", "value.$": "$$.Map.Item.Value", "i.$": "$$.Map.Item.Index"},
                "ItemProcessor": {
                    "StartAt": "T",
                    "States": {"T": {"Type": "Task", "Resource": "fmt", "End": True}},
                },
                "ResultPath": "$.out",
                "End": True,
            }
        }
    )
    sm = LocalStateMachine(definition, {"fmt": lambda e, c: f"{e['prefix']}{e['i']}:{e['value']}"})
    out = sm.run({"prefix": "#", "items": ["a", "b", "c", "d"]}).output
    assert out["out"] == ["#0:a", "#1:b", "#2:c", "#3:d"]


def test_parameters_block():
    definition = machine(
        {
            "A": {
                "Type": "Task",
                "Resource": "echo",
                "Parameters": {"x.$": "$.a", "fixed": 1},
                "ResultPath": "$.r",
                "End": True,
            }
        }
    )
    out = LocalStateMachine(definition, {"echo": lambda e, c: e}).run({"a": 5}).output
    assert out["r"] == {"x": 5, "fixed": 1}


def test_unknown_resource_fails():
    result = LocalStateMachine(machine({"A": {"Type": "Task", "Resource": "nope", "End": True}}), {}).run({})
    assert result.status == "FAILED" and result.error == "States.Runtime"


@pytest.mark.parametrize("bad", ["a.b", "$.a..b", "$.a[x]"])
def test_rejects_unsupported_paths(bad):
    with pytest.raises(ValueError):
        get_path({}, bad)
