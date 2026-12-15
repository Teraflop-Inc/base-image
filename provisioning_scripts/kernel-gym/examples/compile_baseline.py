"""Example solution for any task: torch.compile of the reference. Scores about 1.0x vs torch.compile.

Grade it with: KGYM_TASK=<task> kgym grade <task> --solution examples/compile_baseline.py
"""
import importlib.util
import os

import torch

_task = os.environ["KGYM_TASK"]
_ref_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tasks", _task, "reference.py")
_spec = importlib.util.spec_from_file_location("kgym_example_ref", _ref_path)
_ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ref)


class ModelNew(_ref.Model):
    def __init__(self, *args):
        super().__init__(*args)
        self._compiled = torch.compile(super().forward)

    def forward(self, *inputs):
        return self._compiled(*inputs)
