"""Opt trusted, locally imported cloud prescriptions into checkpoints."""

from dataclasses import asdict, dataclass, fields
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from types import FunctionType, ModuleType

from .cloud_ratios import MixingRatios


# Keep these separate from built-ins. A user mass law sees one launch class at a time.
_registered = {}


def _digest(path):
    try:
        return sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise ValueError(f"Cannot read cloud prescription source {path}") from error


def _parameters(choice):
    params = {f.name: getattr(choice, f.name) for f in fields(choice)}
    if set(getattr(choice, "__dict__", {})) - params.keys():
        raise ValueError("Keep all cloud prescription state in dataclass fields")
    if isinstance(params.get("ratios"), dict):
        raise ValueError("Use MixingRatios for cloud mixture parameters")
    if type(params.get("ratios")) is MixingRatios:
        params["ratios"] = asdict(params["ratios"])  # CloudTail restores this field.
    return params


@dataclass(frozen=True)
class _Prescription:
    name: str
    kind: str
    cls: type
    sources: dict

    def signature(self, kind, params):
        if kind != self.kind:
            raise ValueError(f"Use {self.name} as a cloud {self.kind}")
        if not isinstance(params, dict) or set(params) != {f.name for f in fields(self.cls)}:
            raise ValueError(f"Expected all fields of {self.name}")
        for f in fields(self.cls):
            value = params[f.name]
            if f.name == "ratios" and f.type is MixingRatios and type(value) is dict:
                continue
            if type(value) not in (bool, int, float, str, type(None)):
                raise ValueError(f"Use a plain Python scalar for cloud parameter {f.name}")
        files = {}
        for module, (path, digest) in self.sources.items():
            if _digest(path) != digest:
                raise ValueError(f"Cloud source {module} changed since registration. Restart Python")
            files[module] = digest
        code = {"class": f"{self.cls.__module__}.{self.cls.__qualname__}", "files": files}
        record = json.dumps([kind, self.name, params, code], sort_keys=True, allow_nan=False)
        code["sha256"] = sha256(record.encode()).hexdigest()
        return json.dumps(code, sort_keys=True)


def register(name, *, kind="law", helpers=()):
    """Decorate a trusted frozen dataclass for restart. See docs/cloud-api.md.

    Use kind="population" for number or binary event rates. Include imported
    Python modules in helpers if their source also controls the prescription.
    """
    from .clouds import _registry, builtin_names

    if kind not in ("law", "population"):
        raise ValueError("Choose kind='law' or kind='population'")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", name):
        raise ValueError("Give the cloud prescription a stable name such as 'lab.shedding'")
    label = "registered:" + name

    def decorate(cls):
        if not isinstance(cls, type) or "__dataclass_params__" not in vars(cls):
            raise ValueError("Register a @dataclass(frozen=True) cloud prescription")
        settings = cls.__dataclass_params__
        if not (settings.frozen and settings.init and settings.eq and settings.repr):
            raise ValueError("Use @dataclass(frozen=True) with standard construction, equality and repr")
        if any(not f.init or not f.compare for f in fields(cls)):
            raise ValueError("Cloud parameters must participate in construction and equality")
        bases = _registry(kind).values()
        if len(cls.__bases__) != 1 or cls.__base__ not in (object, *bases):
            raise ValueError("Define a plain cloud class or extend one built-in prescription")
        if (name in builtin_names(kind) or cls in bases or cls in _registered
                or any(p.name == label for p in _registered.values())):
            raise ValueError(f"Cloud class or name {name!r} already registered")
        if cls.__qualname__ != cls.__name__ or not isinstance(cls.__call__, FunctionType):
            raise ValueError("Define a top-level cloud class with a Python __call__ method")

        sources = {}
        for module in (sys.modules.get(cls.__module__), *helpers):
            file = getattr(module, "__file__", None)
            if not isinstance(module, ModuleType) or not file or Path(file).suffix != ".py":
                raise ValueError("Cloud prescriptions and helpers must be Python source modules")
            path = Path(file).absolute()
            if module.__name__ in sources:
                raise ValueError(f"Duplicate cloud source {module.__name__}")
            sources[module.__name__] = path, _digest(path)
        for key, method in vars(cls).items():
            if key.startswith("__") and key not in ("__call__", "__post_init__"):
                continue  # Skip methods generated by @dataclass.
            if isinstance(method, (classmethod, staticmethod)):
                method = method.__func__
            elif isinstance(method, property):
                method = method.fget
            if not isinstance(method, FunctionType):
                continue
            code = method.__code__
            if (Path(code.co_filename).absolute() != sources[cls.__module__][0]
                    or set(code.co_freevars) - {"__class__"}):  # super() uses __class__.
                raise ValueError(f"Define {key} in the class source without captured variables")
        _registered[cls] = _Prescription(label, kind, cls, sources)
        return cls

    return decorate


def registered(choice):
    return type(choice) in _registered


def describe(kind, choice):
    rule = _registered[type(choice)]
    params = _parameters(choice)
    return rule.name, params, rule.signature(kind, params)


def restore(kind, name, params, signature, choice):
    """Verify before construction. Archive strings never select a module to import."""
    rule = next((p for p in _registered.values() if p.name == name), None)
    if rule is None:
        raise ValueError(f"Import the trusted module registering cloud {kind} {name!r} first")
    if rule.signature(kind, params) != signature:
        raise ValueError(f"Different source or parameters for cloud {kind} {name!r}")
    if choice is None:
        choice = rule.cls(**params)
    if type(choice) is not rule.cls or rule.signature(kind, _parameters(choice)) != signature:
        raise ValueError(f"Expected the original cloud {kind} {name!r} and its parameters")
    return choice
