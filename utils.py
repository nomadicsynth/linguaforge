import os
import sys
import types
import typing


# Print the local rank
is_main_process = os.environ.get("LOCAL_RANK", 0) == "0" or os.environ.get("LOCAL_RANK", -1) == -1


# Function that prints to the console only if the process is the main process
def print_if_main_process(*args, **kwargs):
    # global is_main_process
    if is_main_process:
        print(*args, **kwargs)


def _is_dictlike_config(value):
    """Check whether a config attribute holds a nested config dict (e.g. text_config, rope_parameters)."""
    from transformers import PretrainedConfig

    if isinstance(value, PretrainedConfig):
        return True
    if isinstance(value, dict):
        return True
    # Some configs store nested dicts as plain dicts (e.g. rope_parameters)
    return False


def _set_nested(config, dotted_key, value):
    """Set a value on a config object (or nested sub-config) using a dotted key path."""
    keys = dotted_key.split(".")
    current = config
    for key in keys[:-1]:
        if isinstance(current, dict):
            if key not in current:
                raise ValueError(f"Config key path '{dotted_key}' not found: no such key '{key}'")
            current = current[key]
        else:
            if not hasattr(current, key):
                raise ValueError(f"Config key path '{dotted_key}' not found: no such key '{key}'")
            current = getattr(current, key)
    last_key = keys[-1]
    if isinstance(current, dict):
        current[last_key] = value
    else:
        setattr(current, last_key, value)


def deep_update_config(config, overrides: dict):
    """
    Recursively merge overrides into a config object (or dict).

    Nested dicts in `overrides` merge into nested sub-configs (e.g. text_config, rope_parameters)
    instead of replacing them, so partial overrides work. Keys not present in `overrides`
    keep their existing values.

    Keys may contain dot paths (e.g. "text_config.num_hidden_layers").
    """
    if not isinstance(overrides, dict):
        raise TypeError(f"overrides must be a dict, got {type(overrides)}")
    for key, value in overrides.items():
        if "." in key:
            # Dotted path: descend first, then apply the leaf (possibly a nested dict)
            _set_nested(config, key, value)
        elif isinstance(value, dict) and _is_dictlike_config(getattr(config, key, None)):
            deep_update_config(getattr(config, key), value)
        else:
            if isinstance(config, dict):
                config[key] = value
            else:
                setattr(config, key, value)
    return config


def _union_args(hint):
    """typing.get_args(hint) if `hint` is a union (typing.Union or PEP 604 `X | Y`), else None."""
    origin = typing.get_origin(hint)
    if origin is typing.Union or origin is types.UnionType:
        return typing.get_args(hint)
    return None


def type_hints_for(config_cls) -> dict:
    """
    Best-effort resolved type hints for a config class, keyed by field name.
    typing.get_type_hints() fails for the whole class if any single annotation
    references a name unresolvable in that module's namespace (happens in
    transformers config modules, e.g. `torch`), so fall back to resolving each
    annotation individually in its own class's module namespace.
    """
    try:
        return typing.get_type_hints(config_cls)
    except Exception:
        pass
    hints = {}
    for klass in reversed(config_cls.__mro__):
        module = sys.modules.get(getattr(klass, "__module__", ""))
        ns = vars(module) if module is not None else None
        if ns is None:
            continue
        for key, raw in (getattr(klass, "__annotations__", {}) or {}).items():
            try:
                hints[key] = eval(raw, ns) if isinstance(raw, str) else raw
            except Exception:
                continue  # unresolvable annotation: skip just this key
    return hints


def subconfig_class_for(hint):
    """
    Find a transformers class inside a type hint (e.g. `RopeParameters | dict | None`
    → RopeParameters) so a plain-dict sub-config's fields can be validated.
    """
    if hint is None:
        return None
    candidates = _union_args(hint)
    candidates = candidates if candidates is not None else [hint]
    for cand in candidates:
        if isinstance(cand, type) and getattr(cand, "__module__", "").startswith("transformers"):
            return cand
    return None


def validate_config_keys(config, overrides: dict, source: str = "overrides") -> None:
    """
    Validate that each key in `overrides` exists on the config, so typos are caught early.

    Accepts plain keys ("num_hidden_layers") and dotted paths ("text_config.num_hidden_layers").
    Plain keys whose value is a nested dict have their sub-keys validated against the sub-config
    too (e.g. {"text_config": {"num_hidden_layers": 8}}).
    Raises a ValueError listing all unknown keys.
    """
    unknown = []
    _NOT_FOUND = object()

    def resolve(target, dotted_key):
        for part in dotted_key.split("."):
            if isinstance(target, dict):
                if part not in target:
                    return _NOT_FOUND
                target = target[part]
            elif hasattr(target, part):
                target = getattr(target, part)
            else:
                return _NOT_FOUND
        return target

    for key, value in overrides.items():
        if "." in key:
            if resolve(config, key) is _NOT_FOUND:
                unknown.append(key)
        else:
            if not hasattr(config, key):
                unknown.append(key)
            elif isinstance(value, dict):
                from transformers import PretrainedConfig

                current = getattr(config, key, None)
                if isinstance(current, PretrainedConfig):
                    # Sub-config with a fixed field set (e.g. text_config):
                    # an unknown field is almost certainly a typo.
                    for sub_key in value:
                        if not hasattr(current, sub_key):
                            unknown.append(f"{key}.{sub_key}")
                elif isinstance(current, dict):
                    # Plain-dict sub-config (e.g. rope_parameters): free-form,
                    # deep_update merges new keys. Validate against the
                    # annotated class's fields when resolvable
                    # (RopeParameters | dict | None → RopeParameters), so
                    # typos are still caught while legitimate new fields pass.
                    hints = type_hints_for(type(config))
                    sub_cls = subconfig_class_for(hints.get(key))
                    if sub_cls is not None:
                        known = set(
                            getattr(sub_cls, "__dataclass_fields__", {})
                            or vars(sub_cls).get("__annotations__", {})
                        )
                        for sub_key in value:
                            if sub_key not in known:
                                unknown.append(f"{key}.{sub_key}")
    if unknown:
        raise ValueError(
            f"Unknown config key(s) in {source}: {', '.join(unknown)}. "
            f"Check the template model's config for valid keys."
        )


def flatten_dotted_keys(data: dict) -> dict:
    """Flatten a nested dict into dotted keys: {"a": {"b": 1}} -> {"a.b": 1}."""
    flat = {}
    for key, value in data.items():
        if isinstance(value, dict):
            for sub_key, sub_value in flatten_dotted_keys(value).items():
                flat[f"{key}.{sub_key}"] = sub_value
        else:
            flat[key] = value
    return flat


def parse_key_value_overrides(pairs: list[str]) -> dict:
    """
    Parse a list of key=value pairs into a dict, trying to parse values as JSON
    (falls back to the raw string). Supports dotted keys for nested config paths.
    """
    import json

    result = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Invalid override '{pair}': expected key=value format")
        key, value = pair.split("=", 1)
        key = key.strip()
        value = value.strip()
        try:
            parsed = json.loads(value)
            if isinstance(parsed, (dict, list)):
                value = parsed
            else:
                value = parsed
        except (json.JSONDecodeError, ValueError):
            # Keep as raw string (e.g. layer_types list values like "linear_attention" aren't valid JSON)
            pass
        result[key] = value
    return result


def load_config_overrides(path: str) -> dict:
    """Load a config overrides file (YAML or JSON) and return its dict contents."""
    import json

    with open(path, "r") as f:
        content = f.read()
    if path.endswith(".json"):
        return json.loads(content)
    import yaml
    return yaml.safe_load(content)


def load_optuna_model_config_space(path: str) -> dict:
    """
    Load and validate a search-space file for model config keys.

    Format (YAML):
        num_hidden_layers: {type: int, low: 1, high: 42}
        hidden_size: {type: categorical, choices: [128, 256, 512]}
        text_config.num_hidden_layers: {type: categorical, choices: [4, 8]}
        learning_rate: {type: float, low: 1e-5, high: 1e-3, log: true}

    Returns a dict mapping dotted config keys to their validated spec dicts.
    """
    data = load_config_overrides(path)
    if not isinstance(data, dict):
        raise ValueError(f"Search-space file {path} must contain a mapping of config keys to specs")

    valid_types = {"int", "float", "categorical"}
    validated = {}
    for key, spec in data.items():
        if not isinstance(spec, dict):
            raise ValueError(f"Search-space spec for '{key}' in {path} must be a mapping, got {type(spec)}")
        spec_type = spec.get("type")
        if spec_type not in valid_types:
            raise ValueError(f"Unknown type '{spec_type}' for '{key}' in {path}. Valid types: {sorted(valid_types)}")
        if spec_type in ("int", "float"):
            if "low" not in spec or "high" not in spec:
                raise ValueError(f"Spec for '{key}' in {path} of type '{spec_type}' requires 'low' and 'high'")
            if spec["low"] > spec["high"]:
                raise ValueError(f"Spec for '{key}' in {path} has low ({spec['low']}) > high ({spec['high']})")
            spec.setdefault("log", False)
        elif spec_type == "categorical":
            if "choices" not in spec or not spec["choices"]:
                raise ValueError(f"Spec for '{key}' in {path} of type 'categorical' requires non-empty 'choices'")
        validated[key] = spec
    return validated


