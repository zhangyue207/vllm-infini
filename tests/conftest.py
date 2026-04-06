"""pytest configuration for vllm-infini functional tests.

Fixes two environment issues before any test module is imported:
1. sys.path collision: /workspace/vllm/ (submodule dir, no __init__.py) shadows
   the editable vllm install at /vllm-workspace/vllm/.  Inserting the real
   package root first makes PathFinder pick the proper package.
2. Platform conflict: vllm_ascend and vllm_infini both register for the
   vllm.platform_plugins group.  VLLM_PLUGINS=infini loads only ours.
"""
import os
import sys

sys.path.insert(0, "/vllm-workspace/vllm")
os.environ.setdefault("VLLM_PLUGINS", "infini")
