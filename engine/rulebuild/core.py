"""Shared rule-builder core for the drawing-reading implementation.

The builder target form (docs/REFACTOR_PLAN.md): reading rules are
named, detachable condition units; a rule set is assembled from
conditions plus their parameters, so a configuration can be chosen
per drawing set. This module is the common vocabulary for that:

- Param: one numeric (or list) parameter with a recorded basis.
  Basis values: "measured" (measured on a drawing set), "physical"
  (an absolute quantity of CAD drawing precision -- relativizing it
  breaks small symbols), "provisional" (a working value), "user_rule"
  (the user's stated design principle / decision).
- ParamSet: a dict subclass built from Param records. It behaves
  exactly like the plain dict it replaces (same keys, same insertion
  order, same values, same JSON), and additionally remembers each
  parameter's basis and note.
- Condition: one named condition unit (enabled flag, ParamSet,
  applies_to, what it does, the basis it rests on).
- RuleSet / RuleSetBuilder: an ordered collection of conditions,
  assembled fluently; enable/disable and set_param express a
  per-drawing-set configuration. RuleSet.to_dict() is JSON-able.

This module depends on the standard library only and has no import
side effects, so multiprocessing (spawn) workers can import it
safely.
"""
import dataclasses

BASES = ("measured", "physical", "provisional", "user_rule")


@dataclasses.dataclass(frozen=True)
class Param:
    name: str
    value: object
    basis: str = "provisional"
    note: str = ""

    def __post_init__(self):
        if self.basis not in BASES:
            raise ValueError(f"Param {self.name!r}: unknown basis "
                             f"{self.basis!r} (expected one of {BASES})")


class ParamSet(dict):
    """A dict of parameter values that also carries basis metadata.

    Constructed from an iterable of Param. Insertion order and values
    are exactly those of the Params given, so replacing a plain dict
    literal with a ParamSet does not change any serialized output.
    """

    def __init__(self, params=()):
        super().__init__()
        self._meta = {}
        for p in params:
            if not isinstance(p, Param):
                raise TypeError(f"ParamSet entries must be Param, "
                                f"got {type(p).__name__}")
            self[p.name] = p.value
            self._meta[p.name] = p

    def param(self, name):
        """The Param record (value + basis + note) for a name."""
        return self._meta[name]

    def basis_of(self, name):
        return self._meta[name].basis

    def describe(self):
        return [{"name": p.name, "value": p.value, "basis": p.basis,
                 "note": p.note} for p in self._meta.values()]


@dataclasses.dataclass
class Condition:
    name: str
    enabled: bool = True
    params: ParamSet = dataclasses.field(default_factory=ParamSet)
    applies_to: str = "all"
    what: str = ""
    basis: str = ""

    def to_dict(self):
        return {"name": self.name, "enabled": self.enabled,
                "applies_to": self.applies_to, "what": self.what,
                "basis": self.basis,
                "params": self.params.describe()}


class RuleSet:
    """An ordered collection of Condition units (insertion order)."""

    def __init__(self, conditions=()):
        self._conditions = {}
        for c in conditions:
            if c.name in self._conditions:
                raise ValueError(f"duplicate condition {c.name!r}")
            self._conditions[c.name] = c

    def names(self):
        return list(self._conditions)

    def conditions(self):
        return list(self._conditions.values())

    def condition(self, name):
        return self._conditions[name]

    def enabled(self, name):
        return self._conditions[name].enabled

    def params(self, name):
        return self._conditions[name].params

    def to_dict(self):
        return {"conditions": [c.to_dict()
                               for c in self._conditions.values()]}


class RuleSetBuilder:
    """Fluent assembly of a RuleSet.

    add() registers a condition; disable()/enable() toggle it;
    set_param() overrides a parameter value (the per-drawing-set
    tuning operation). build() freezes the current configuration
    into a RuleSet.
    """

    def __init__(self):
        self._conditions = {}

    def add(self, name, *, what="", basis="", applies_to="all",
            enabled=True, params=()):
        if name in self._conditions:
            raise ValueError(f"duplicate condition {name!r}")
        ps = params if isinstance(params, ParamSet) else ParamSet(params)
        self._conditions[name] = Condition(
            name=name, enabled=enabled, params=ps,
            applies_to=applies_to, what=what, basis=basis)
        return self

    def enable(self, name):
        self._conditions[name].enabled = True
        return self

    def disable(self, name):
        self._conditions[name].enabled = False
        return self

    def set_param(self, condition, param, value):
        cond = self._conditions[condition]
        old = cond.params.param(param)
        cond.params[param] = value
        cond.params._meta[param] = Param(param, value, old.basis,
                                         old.note)
        return self

    def build(self):
        return RuleSet(list(self._conditions.values()))
