"""Rule-builder common base for the drawing-reading implementation.

See docs/SPEC.md (the specification) and docs/REFACTOR_PLAN.md
(the migration plan). Subsystems register their named conditions
and parameters through this package; behaviour is unchanged --
the registry is where values live, the existing code keeps the
logic.
"""
from .core import (BASES, Condition, Param, ParamSet, RuleSet,
                   RuleSetBuilder)

__all__ = ["BASES", "Condition", "Param", "ParamSet", "RuleSet",
           "RuleSetBuilder"]
