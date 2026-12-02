"""Learning-value-aware compute scheduler for continual on-policy distillation on an edge GPU.

Model-agnostic: the student, teacher and simulator plug in through the protocols in `types`.
The CPU path (mock, tests) never imports torch/CUDA.
"""
from .config import Config, ConfigError, load_config
from .opd_cost import OPDCostModel
from .planner import MAIN_COMPARISON, POLICY_NAMES, make_policy
from .runner import SchedulerRuntime

__all__ = ["Config", "ConfigError", "load_config", "OPDCostModel", "SchedulerRuntime", "make_policy",
           "POLICY_NAMES", "MAIN_COMPARISON"]
__version__ = "0.1.0"
