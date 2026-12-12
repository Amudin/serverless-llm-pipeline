# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

import json
import re
from pathlib import Path

import pytest

from pipeline import errors
from pipeline.config import Settings
from pipeline.orchestrator import DEFINITION_PATH, LOCAL_RESOURCES, start_execution

ROOT = Path(__file__).resolve().parents[1]
DEFINITION = json.loads(DEFINITION_PATH.read_text())


def _walk(machine):
    for name, state in machine["States"].items():
        yield name, state, machine
        processor = state.get("ItemProcessor") or state.get("Iterator")
        if processor:
            yield from _walk(processor)


def test_every_transition_targets_an_existing_state():
    for name, state, machine in _walk(DEFINITION):
        targets = [state.get("Next"), state.get("Default")]
        targets += [c["Next"] for c in state.get("Catch", [])]
        targets += [c["Next"] for c in state.get("Choices", [])]
        for target in filter(None, targets):
            assert target in machine["States"], f"{name} -> {target}"
        assert state["Type"] in {"Fail", "Succeed", "Choice"} or state.get("End") or state.get("Next"), name


def test_every_resource_has_a_local_handler_and_a_sam_substitution():
    template = (ROOT / "template.yaml").read_text()
    resources = {s["Resource"] for _, s, _ in _walk(DEFINITION) if s["Type"] == "Task"}
    assert resources <= set(LOCAL_RESOURCES)
    for placeholder in resources:
        key = re.fullmatch(r"\$\{(\w+)\}", placeholder).group(1)
        assert f"{key}:" in template, f"{key} missing from DefinitionSubstitutions"


def test_retry_error_names_match_python_exception_classes():
    names = {
        err
        for _, s, _ in _walk(DEFINITION)
        for r in s.get("Retry", [])
        for err in r["ErrorEquals"]
        if not err.startswith(("States.", "Lambda."))
    }
    assert names and all(hasattr(errors, n) for n in names)


def test_sam_handlers_point_at_real_functions():
    import importlib

    template = (ROOT / "template.yaml").read_text()
    for handler in re.findall(r"Handler: ([\w.]+)", template):
        module, func = handler.rsplit(".", 1)
        assert callable(getattr(importlib.import_module(module), func)), handler


def test_start_execution_uses_document_id_as_name():
    class FakeSfn:
        def start_execution(self, **kwargs):
            self.kwargs = kwargs
            return {"executionArn": "arn:exec"}

    sfn = FakeSfn()
    arn = start_execution({"document_id": "abc", "text": "t"}, Settings(state_machine_arn="arn:sm"), sfn_client=sfn)
    assert arn == "arn:exec"
    assert sfn.kwargs["name"] == "abc" and json.loads(sfn.kwargs["input"])["text"] == "t"
    with pytest.raises(RuntimeError):
        start_execution({"document_id": "abc"}, Settings())
