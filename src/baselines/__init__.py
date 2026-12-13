"""Baseline adaptation policies, looked up by name."""
from .drift import AdwinRaw, KswinRaw, ShapDrift
from .masked import KswinMasked, PeriodicMasked
from .simple import EveryAlarm, KAlarms, KWindowPage, NoRetrain, Periodic, RecalibrateOnly

BASELINES = {p.name: p for p in (NoRetrain, Periodic, AdwinRaw, KswinRaw, ShapDrift, EveryAlarm,
                                 RecalibrateOnly, KAlarms, KWindowPage, KswinMasked, PeriodicMasked)}
