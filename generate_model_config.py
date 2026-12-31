#!/usr/bin/env python3
"""
Generate and edit transformers model configs.
Usage:
    python generate_model_config.py <ConfigClassName> [-o output.json]
    python generate_model_config.py --from_model <HF model name or path> [-o output.json]
    python generate_model_config.py <ConfigClassName> -w   # interactive wizard
    python generate_model_config.py --from_model <HF model> --verify model_configs/neon-360-1.json
    python generate_model_config.py --webui [ConfigClassName] [--from_model <HF model>] [--verify FILE]
Configs are loaded with AutoConfig.from_pretrained() (HF model name, a directory
containing config.json, or a config file path) or instantiated directly from a
config class, and written with the config object's own to_json_string()/
to_json_file() (use_diff=True — the canonical config-file format, i.e. the
class-default diff, which is what a config.json actually contains).
The second-to-last form checks a hand-written JSON config file's keys and types
against the source config (catches typos at authoring time; terminal-only —
cannot be combined with -o or -w).
The last form launches a Gradio web UI (Generate + Verify tabs); a config class
and/or --from_model, if given, is pre-loaded into the UI. --verify, if given,
pre-fills the Verify tab. Cannot be combined with -o or -w.
"""

import argparse
import dataclasses
import inspect
import json
import os
import re
import sys
import tempfile
import typing
from collections.abc import Mapping

# TODO: Remove this fallback. latest transformers versions are required anyway.
try:
    # transformers' own docstring parser: always matches the format @auto_docstring generates
    from transformers.utils import parse_docstring
except ImportError:  # older transformers without the auto_docstring export
    parse_docstring = None


def get_param_docs(doc: str) -> dict[str, dict]:
    """
    Parse a config class's docstring into {param_name: spec}, where spec has
    'description', 'type', 'default', 'optional' and 'shape'.
    Returns {} if the docstring is missing, unparseable, or transformers is
    too old to export its parser.
    """
    if parse_docstring is None or not doc:
        return {}
    try:
        params, _ = parse_docstring(doc)
    except Exception:
        return {}
    return {
        name: spec
        for name, spec in params.items()
        if isinstance(spec, dict) and str(spec.get("description", "")).strip()
    }


def coerce_scalar(raw: str):
    """Parse wizard/webui input as int or float where possible, else keep the raw string."""
    raw = raw.strip()
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            continue
    return raw


def _union_args(hint):
    """typing.get_args(hint) if `hint` is a union (typing.Union or PEP 604 `X | Y`), else None."""
    import types as _types

    origin = typing.get_origin(hint)
    if origin is typing.Union or origin is _types.UnionType:
        return typing.get_args(hint)
    return None


def format_type(hint) -> str:
    """Human-readable type string for display (handles unions, optionals, generics)."""
    if hint is type(None):
        return "None"
    if hint is None:
        return "any"
    union_args = _union_args(hint)
    if union_args is not None:
        return " | ".join(format_type(a) for a in union_args)
    origin = typing.get_origin(hint)
    if origin is not None:
        args = typing.get_args(hint)
        if args:
            return f"{origin.__name__}[{', '.join(format_type(a) for a in args)}]"
        return origin.__name__
    return getattr(hint, "__name__", str(hint))


def field_kind(value, hint) -> str:
    """
    Classify a config field as "nested", "list", "bool", "number" or "text".
    Single source of truth for the field-type branch used by both the terminal
    wizard and the webui widget builder, so the two can't drift apart.

    The runtime value is ground truth: a hint like `int | list[int]` admits
    both, but the value says which one you have (eos_token_id = 2 is a number,
    not a list). The hint only decides the shape of fields that are currently
    None, so a `list[str] | None` with no value still offers a list editor.
    """
    from transformers import PreTrainedConfig

    if isinstance(value, PreTrainedConfig):
        return "nested"
    if isinstance(value, dict):
        return "nested"
    if isinstance(value, bool):  # bool before number: bool is a subclass of int
        return "bool"
    if isinstance(value, (list, tuple)):
        return "list"
    if isinstance(value, (int, float)):
        return "number"
    if value is not None:
        return "text"
    # Value is None: fall back to the hint's shape.
    def _is_list(t) -> bool:
        # bare `list` has no origin; `list[X]` does.
        return t is list or typing.get_origin(t) is list

    if _is_list(hint):
        return "list"
    if _union_args(hint) is not None and any(_is_list(a) for a in _union_args(hint)):
        return "list"
    return "text"


def _resolve_config(class_name: str | None, from_model: str | None):
    """
    Resolve a source config object, mirroring main()'s CLI logic:
    --from_model (HF name, a dir with config.json, or a config file path) wins
    over the config class name. Returns (config, note): a live PreTrainedConfig
    and a short human-readable note (or None) when the resolution involved a
    substitution the caller should surface, e.g. a model class name resolving
    to its `config_class` instead. Each caller displays the note in its own
    medium (CLI: stdout, webui: markdown).
    Raises ValueError with a message suitable for the CLI or the webui.
    """
    from transformers import PreTrainedConfig, PreTrainedModel
    class_name = (class_name or "").strip()
    from_model = (from_model or "").strip()
    if from_model:
        from transformers import AutoConfig
        try:
            return AutoConfig.from_pretrained(from_model), None
        except Exception as e:
            raise ValueError(f"Could not load config for '{from_model}': {e}") from e
    if not class_name:
        raise ValueError("Provide a config class name or an HF model name/path.")
    from pydoc import locate
    cls = locate(f"transformers.{class_name}")
    if not cls or not inspect.isclass(cls):
        raise ValueError(f"Class '{class_name}' not found in transformers.")
    if issubclass(cls, PreTrainedConfig):
        return cls(), None
    if issubclass(cls, PreTrainedModel):
        config_class = getattr(cls, "config_class", None)
        if not (inspect.isclass(config_class) and issubclass(config_class, PreTrainedConfig)):
            raise ValueError(
                f"'{class_name}' is a model class but does not declare a usable "
                f"config_class (a PreTrainedConfig subclass)."
            )
        note = (f"'{class_name}' is a model class; "
                f"using its config class {config_class.__name__}.")
        return config_class(), note
    raise ValueError(
        f"'{class_name}' is neither a config class (a PreTrainedConfig subclass) "
        f"nor a model class (a PreTrainedModel subclass)."
    )


def _known_keys(config) -> set:
    """Top-level keys the config class accepts: its to_dict() keys (fields + model_type)."""
    return set(config.to_dict().keys())


def _unknown_keys(config, config_dict: dict) -> list[str]:
    """
    Top-level keys in `config_dict` the config class doesn't accept (typos).
    Nested dicts are checked against the corresponding sub-config when one
    exists; free-form dict fields (e.g. rope_parameters) accept any sub-keys.
    """
    unknown = []
    known = _known_keys(config)
    for key, value in config_dict.items():
        if key not in known:
            unknown.append(key)
            continue
        if isinstance(value, dict):
            sub = getattr(config, key, None)
            if hasattr(sub, "to_dict"):  # sub-config: fixed field set
                sub_known = _known_keys(sub)
                unknown.extend(f"{key}.{k}" for k in value if k not in sub_known)
    return unknown


def _check_config_dict(config, config_dict: dict, source: str) -> str:
    """
    Verify a loaded config dict against the source config: unknown top-level
    keys (and sub-config sub-keys) are typos, and constructing the class from
    the dict enforces per-field types (transformers' strict dataclasses raise
    on type mismatches). Returns a success message; raises ValueError otherwise.
    """
    if not isinstance(config_dict, Mapping):
        raise ValueError(
            f"Config {source} must contain a mapping of keys to values, "
            f"got {type(config_dict).__name__}"
        )
    unknown = _unknown_keys(config, config_dict)
    if unknown:
        raise ValueError(
            f"Unknown config key(s) in {source}: {', '.join(unknown)}. "
            f"Check the source config for valid keys."
        )
    try:
        type(config)(**dict(config_dict))
    except Exception as e:
        raise ValueError(f"Invalid config value(s) in {source}: {e}") from e
    return f"✓ Verification successful: all {len(config_dict)} key(s) in {source} are valid"


def verify_config(config, path: str) -> bool:
    """
    Verify a JSON config file against the source config: every key must exist
    on the config (catches typos) and the class must accept the dict (catches
    type errors). Returns True on success.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
    except Exception as e:
        print(f"✗ Could not read config file {path} as JSON: {e}")
        return False
    try:
        print(_check_config_dict(config, config_dict, source=path))
    except ValueError as e:
        print(f"✗ Verification failed: {e}")
        return False
    return True


def _field_hints(config) -> dict:
    """
    Type hints for one config level, keyed by field name.
    dataclasses.fields() gives the annotation exactly as written on each class
    in the MRO (resolved objects, or strings for forward references), so a
    single unresolvable name can't poison the rest.
    """
    hints: dict = {}
    for klass in reversed(type(config).__mro__):
        if not dataclasses.is_dataclass(klass):
            continue  # e.g. object, or non-dataclass base classes
        for f in dataclasses.fields(klass):
            hints[f.name] = f.type
    return hints


def _placeholder(value) -> str:
    """Render a default value as a placeholder/hint string ([] for empty containers)."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value) if value else "[]"
    if isinstance(value, Mapping):
        return "{}"
    if isinstance(value, bool):
        return "True" if value else "False"
    return str(value)


def _set_at(obj, keys, value):
    """Set `value` on a live config (or nested sub-config/dict) along a key path."""
    node = obj
    for key in keys[:-1]:
        node = node[key] if isinstance(node, Mapping) else getattr(node, key)
    last = keys[-1]
    if isinstance(node, Mapping):
        node[last] = value
    else:
        setattr(node, last, value)


def _subconfig_class_for(hint):
    """
    Find a transformers class inside a type hint (e.g. `RopeParameters | dict | None`
    → RopeParameters) so a plain-dict sub-config's fields get that class's docs.
    """
    if hint is None:
        return None
    candidates = _union_args(hint)
    candidates = candidates if candidates is not None else [hint]
    for cand in candidates:
        if isinstance(cand, type) and getattr(cand, "__module__", "").startswith("transformers"):
            return cand
    return None


def wizard(config, depth: int = 0, docs: dict | None = None):
    """
    Interactive parameter editor. Prompts for every field of the config (and
    recurses into nested sub-configs), mutating the config object in place.
    Enter keeps the current value; a typed value overrides it (scalars are
    coerced to int/float where possible, lists are comma-separated).
    The prompt shows the field's class default as a hint — values that differ
    from the class default are what end up in the generated file.
    `docs` may be pre-resolved by a recursive call (e.g. from a sub-config's
    class docstring); otherwise it's parsed from `config`'s own docstring.
    """
    output_indent = "  " * depth
    if docs is None:
        docs = get_param_docs(getattr(config, "__doc__", None) or "")
    defaults = type(config)()
    hints = _field_hints(config)

    for key, value in config.to_dict().items():
        if key == "_name_or_path":
            continue  # internal loading metadata, not part of a config file

        spec = docs.get(key)
        if spec:
            print(f"{output_indent}{key}: {str(spec['description']).strip()}")

        hint = hints.get(key)
        kind = field_kind(value, hint)
        default = getattr(defaults, key, None)

        # if it's nested, recurse. Sub-configs arrive as live objects (mutated
        # in place); plain dicts (e.g. rope_parameters) are edited as a copy
        # and written back.
        if kind == "nested":
            print(f"{output_indent}{key} is nested. Recursing into it.")
            if isinstance(value, Mapping):
                sub_cls = _subconfig_class_for(hint)
                sub_docs = get_param_docs(getattr(sub_cls, "__doc__", None) or "") if sub_cls else {}
                new_value = dict(value)
                _wizard_dict(new_value, depth + 1, docs=sub_docs)
                _set_at(config, (key,), new_value)
            else:
                wizard(value, depth=depth + 1)
            continue

        if not isinstance(value, (dict, list)):
            print(f"{output_indent}Type for {key}: {format_type(hint) if hint is not None else 'unknown'}")

        # handle lists
        if kind == "list":
            print(f"{output_indent}{key} is a list. Please enter comma-separated values.")
            user_input = input(f"{output_indent}{key} (default: {_placeholder(default)}): ")
            if user_input:
                _set_at(config, (key,), [coerce_scalar(item.strip()) for item in user_input.split(",") if item.strip()])
            continue

        # handle booleans
        if kind == "bool":
            user_input = input(f"{output_indent}{key} (default: {('Yes' if default else 'No')}) [y/n]: ")
            if user_input.lower() in ["y", "yes", "t", "true"]:
                _set_at(config, (key,), True)
            elif user_input.lower() in ["n", "no", "f", "false"]:
                _set_at(config, (key,), False)
            continue

        user_input = input(f"{output_indent}{key} (default: {_placeholder(default)}): ")
        if user_input:
            _set_at(config, (key,), coerce_scalar(user_input))


def _wizard_dict(d: dict, depth: int, docs: dict | None = None):
    """Wizard prompts for a plain-dict field (e.g. rope_parameters), in place."""
    output_indent = "  " * depth
    if docs is None:
        docs = {}
    for key in list(d.keys()):
        value = d[key]
        if isinstance(value, Mapping):
            sub = dict(value)
            _wizard_dict(sub, depth + 1)
            d[key] = sub
            continue
        kind = field_kind(value, None)
        if kind == "list":
            user_input = input(f"{output_indent}{key} (default: {_placeholder(value)}): ")
            if user_input:
                d[key] = [coerce_scalar(item.strip()) for item in user_input.split(",") if item.strip()]
        elif kind == "bool":
            user_input = input(f"{output_indent}{key} (default: {('Yes' if value else 'No')}) [y/n]: ")
            if user_input.lower() in ["y", "yes", "t", "true"]:
                d[key] = True
            elif user_input.lower() in ["n", "no", "f", "false"]:
                d[key] = False
        else:
            user_input = input(f"{output_indent}{key} (default: {_placeholder(value)}): ")
            if user_input:
                d[key] = coerce_scalar(user_input)


# ── WebUI (Gradio) ─────────────────────────────────────────────────────────────
# All webui code lives here, in this file. `import gradio` is deferred to
# launch_webui() so the terminal modes work without gradio installed.
# Targets the installed Gradio 6.x API (no gr.Codebox / gr.Download — those
# don't exist; gr.DownloadButton and gr.Code do).
#
# The live config object is the single source of truth. It is held in a
# gr.State (gen_state) that is re-emitted by the form render function, so the
# Generate and Save buttons can read it back and mutate/serialize it.


def _build_field(key, value, hint, docs, leaves, keys, defaults=None):
    """
    Build the widget for one config field, recording it in `leaves` as
    (keys, widget, kind, default_value) where `keys` is a tuple of the real
    dict keys from the root to this field — ints stay ints, so mapping keys
    like id2label {0: 'LABEL_0'} round-trip with their original type.
    `defaults` is a fresh instance of the config class for this level (or a
    dict) supplying the class-default values: a field whose current value
    differs from its default is shown filled in, one that matches is left
    empty with the default rendered as a placeholder (editing it is optional —
    leaving it empty keeps the current value). Nested fields recurse into an
    Accordion, exactly like the terminal wizard. Every widget is keyed by its
    dotted path so its value survives re-renders of the form.
    """
    import gradio as gr
    desc = str((docs.get(key) or {}).get("description", "")).strip()
    type_str = format_type(hint) if hint is not None else "unknown"
    label = f"{key}  ({type_str})"
    dotted = ".".join(str(k) for k in keys)
    if isinstance(defaults, Mapping):
        default = defaults.get(key)
    elif defaults is not None and hasattr(defaults, key):
        # hasattr() requires a string key, so it must come after the Mapping
        # check — nested-dict keys (e.g. id2label) can be ints.
        default = getattr(defaults, key, None)
    else:
        default = None
    is_set = value != default
    kind = field_kind(value, hint)

    if kind == "nested":
        if isinstance(value, Mapping):
            sub_cls = _subconfig_class_for(hint)
            sub_docs = get_param_docs(getattr(sub_cls, "__doc__", None) or "") if sub_cls is not None else {}
            with gr.Accordion(label, open=is_set, key=f"acc-{dotted}"):
                for sub_key, sub_value in value.items():
                    _build_field(sub_key, sub_value, None, sub_docs,
                                 leaves, keys + (sub_key,), defaults={})
        else:
            sub_hints = _field_hints(value)
            sub_docs = get_param_docs(getattr(value, "__doc__", None) or "")
            with gr.Accordion(label, open=is_set, key=f"acc-{dotted}"):
                for sub_key, sub_value in value.to_dict().items():
                    if sub_key == "_name_or_path":
                        continue
                    _build_field(sub_key, sub_value, sub_hints.get(sub_key), sub_docs,
                                 leaves, keys + (sub_key,), defaults=type(value)())
        return

    # interactive=True is required, not just a default: with interactive=None
    # Gradio infers it, and a component carrying a value is inferred to be an
    # output, which disables editing. These are all editable inputs.
    if kind == "list":
        widget = gr.Textbox(
            label=label,
            key=f"leaf-{dotted}",
            value=", ".join(str(v) for v in value) if (value is not None and is_set) else "",
            placeholder=_placeholder(default),
            info=(desc + " — comma-separated values." if desc else "Comma-separated values."),
            interactive=True,
        )
    elif kind == "bool":
        checkbox_info = desc
        if default is not None:
            checkbox_info = (checkbox_info + " " if checkbox_info else "") \
                + f"(default: {'Yes' if default else 'No'})"
        widget = gr.Checkbox(label=label, key=f"leaf-{dotted}",
                             value=bool(value) if value is not None else False,
                             info=checkbox_info, interactive=True)
    elif kind == "number":
        precision = 0 if isinstance(value, int) and not isinstance(value, bool) else None
        widget = gr.Number(label=label, key=f"leaf-{dotted}",
                           value=value if (value is not None and is_set) else None,
                           placeholder=_placeholder(default), precision=precision, info=desc,
                           interactive=True)
    else:  # text
        widget = gr.Textbox(label=label, key=f"leaf-{dotted}",
                            value="" if (value is None or not is_set) else str(value),
                            placeholder=_placeholder(default), info=desc,
                            interactive=True)
    leaves.append((keys, widget, kind, default))


def _apply_leaves(config, values: dict, leaves: list) -> None:
    """
    Apply leaf widget values onto the live config object. A non-blank widget
    value is parsed (coerced scalars, comma-split lists) and set along its key
    path; a blank one leaves the field untouched, so an untouched form keeps
    the source config exactly as loaded. `values` maps widgets (by their key)
    to submitted values, as delivered by a gr.render set().
    """
    for keys, widget, kind, default in leaves:
        raw = values.get(widget)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            continue
        if kind == "list":
            v = [coerce_scalar(item.strip()) for item in raw.split(",") if item.strip()]
        elif kind == "number":
            v = raw
            if isinstance(v, float) and v.is_integer() \
                    and isinstance(default, int) and not isinstance(default, bool):
                v = int(v)
        elif kind == "bool":
            v = raw
        else:  # text
            v = coerce_scalar(raw.strip())
        _set_at(config, keys, v)


def _on_save(json_text, path, overwrite):
    """Write the generated JSON to a path on the server (mirrors the CLI file-write loop).

    `json_text` is the output of `config.to_json_string()` (identical to what
    `config.to_json_file(path)` would write), so this is the canonical config
    file. The path is confined to the directory the server was started from so
    the UI can never write (or clobber) files elsewhere on the machine.
    The root is computed server-side — it must never be sent to the client,
    both to avoid leaking the server's working directory and so the
    confinement check cannot be influenced by user input.
    """
    import gradio as gr
    # Fully resolve the root too, so the containment check is resolved-to-
    # resolved (a CWD under a symlink would otherwise reject valid paths).
    root = os.path.realpath(os.getcwd())
    path = (path or "").strip()
    if not path:
        raise gr.Error("Enter an output file path.")
    if not (json_text or "").strip():
        raise gr.Error("Generate the JSON first.")
    target = os.path.realpath(os.path.join(root, path))
    if not (target == root or target.startswith(root + os.sep)):
        raise gr.Error("Paths must be relative and inside the server's current working directory.")
    if os.path.exists(target) and not overwrite:
        raise gr.Error(f"File {path} already exists. Check 'overwrite' to replace it.")
    with open(target, "w", encoding="utf-8") as f:
        f.write(json_text)
    return f"✓ Written to: {path}"


def _on_verify(class_name, from_model, file_path, pasted):
    """Verify a JSON config file path or pasted JSON contents against the source config."""
    import gradio as gr
    file_path = (file_path or "").strip()
    pasted = (pasted or "").strip()
    if bool(file_path) == bool(pasted):
        raise gr.Error("Provide exactly one of: a config file path, or pasted JSON contents.")
    try:
        config, note = _resolve_config(class_name, from_model)
    except ValueError as e:
        return f"✗ {e}"
    prefix = f"⚠️ **Note:** {note}\n" if note else ""
    if file_path:
        # Constrain to the server's working directory (computed server-side,
        # never sent to the client) so the UI can't read files elsewhere.
        root = os.path.realpath(os.getcwd())
        target = os.path.realpath(os.path.join(root, file_path))
        if not (target == root or target.startswith(root + os.sep)):
            raise gr.Error("Paths must be relative and inside the server's current working directory.")
        try:
            with open(target, "r", encoding="utf-8") as f:
                config_dict = json.load(f)
            source = file_path
        except Exception as e:
            return f"✗ Could not read config file {file_path} as JSON: {e}"
    else:
        try:
            config_dict = json.loads(pasted)
        except json.JSONDecodeError as e:
            return f"✗ Could not parse pasted contents as JSON: {e}"
        source = "pasted contents"
    try:
        return prefix + _check_config_dict(config, config_dict, source=source)
    except ValueError as e:
        return f"✗ Verification failed: {e}"


def launch_webui(preload_class: str | None = None, preload_model: str | None = None,
                 preload_verify_path: str | None = None, host: str = "127.0.0.1",
                 port: int = 7860) -> None:
    """Build and launch the Gradio app (blocking)."""
    import gradio as gr

    with gr.Blocks() as demo:
        gr.Markdown("# Model Config Generator — Web UI")

        with gr.Tabs():
            with gr.Tab("Generate"):
                with gr.Row():
                    gen_class = gr.Textbox(label="Config class", value=preload_class or "",
                                           placeholder="e.g. Qwen3MoeConfig")
                    gen_model = gr.Textbox(label="HF model (name or local path)", value=preload_model or "",
                                           placeholder="e.g. Qwen/Qwen4-35B-A3B (wins over class)")
                    gen_load = gr.Button("Load config", variant="primary")

                # The per-field form (and the Generate button with its
                # listener) is built by this render function, which re-runs on
                # page load and on "Load config". Leaf widgets are keyed by
                # field path so values survive re-renders; the listener reads
                # them via the set of widgets (delivered as a dict keyed by
                # component) and applies them to the live config of this
                # render run.
                @gr.render(inputs=[gen_class, gen_model],
                           triggers=[demo.load, gen_load.click])
                def _render_form(class_name, from_model):
                    class_name = (class_name or "").strip()
                    from_model = (from_model or "").strip()
                    if not class_name and not from_model:
                        gr.Markdown("Enter a config class name or an HF model name/path, then click **Load config**.")
                        return
                    try:
                        config, note = _resolve_config(class_name, from_model)
                    except Exception as e:
                        gr.Markdown(f"✗ {e}")
                        return
                    docs = get_param_docs(getattr(config, "__doc__", None) or "")
                    hints = _field_hints(config)
                    leaves = []
                    if note:
                        gr.Markdown(f"⚠️ **Note:** {note}")
                    gr.Markdown(
                        f"Loaded **{type(config).__name__}** (model_type: `{config.model_type}`). "
                        "Fields that differ from their class default are shown filled in; "
                        "the rest show the default as a placeholder. Edit a value to override "
                        "it, then click **Generate JSON**."
                    )
                    with gr.Group(key="gen-form"):
                        for key, value in config.to_dict().items():
                            if key == "_name_or_path":
                                continue
                            _build_field(key, value, hints.get(key), docs, leaves, (key,),
                                         defaults=type(config)())
                    gen_button = gr.Button("Generate JSON", variant="primary", key="gen-button")

                    # The live config from this render run; the bare set of
                    # leaf widgets is delivered to the handler as a dict
                    # keyed by component (Gradio's set-of-components inputs).
                    def _on_generate(data, config=config, leaves=leaves):
                        _apply_leaves(config, data, leaves)
                        json_text = config.to_json_string()
                        # model_type is user-controllable (a local config dir or an HF
                        # repo can declare anything), so it must never reach a path raw:
                        # collapse it to a safe basename.
                        safe_type = re.sub(r"[^A-Za-z0-9._-]", "_", config.model_type or "model")
                        # DownloadButton derives the download filename from Path(value).name,
                        # so write to a stable temp path whose basename is the clean name.
                        tmp_path = os.path.join(tempfile.gettempdir(), f"config_{safe_type}.json")
                        config.to_json_file(tmp_path)
                        return json_text, tmp_path

                    gen_button.click(_on_generate,
                                     set(widget for _, widget, _, _ in leaves),
                                     outputs=[gen_yaml, gen_download])

                gen_yaml = gr.Code(label="Generated JSON", language="json", interactive=False,
                                  max_lines=30)
                gen_download = gr.DownloadButton(label="Download file")
                with gr.Row():
                    gen_save_path = gr.Textbox(label="Save to path (inside server CWD)", value="",
                                               placeholder="e.g. model_configs/foo.json")
                    gen_overwrite = gr.Checkbox(label="overwrite if exists", value=False)
                    gen_save = gr.Button("Save to server path")
                gen_save_status = gr.Markdown()

            with gr.Tab("Verify"):
                with gr.Row():
                    ver_class = gr.Textbox(label="Config class", value=preload_class or "",
                                           placeholder="e.g. Qwen3MoeConfig")
                    ver_model = gr.Textbox(label="HF model (name or local path)", value=preload_model or "",
                                           placeholder="e.g. Qwen/Qwen4-35B-A3B (wins over class)")
                gr.Radio(["file path", "pasted contents"], value="file path",
                         label="Input source", interactive=True)
                ver_path = gr.Textbox(label="Config file path (JSON, inside server CWD)",
                                      value=preload_verify_path or "",
                                      placeholder="e.g. model_configs/foo.json")
                ver_pasted = gr.Textbox(label="Pasted JSON contents", lines=8, value="")
                ver_button = gr.Button("Verify", variant="primary")
                ver_result = gr.Markdown()

        gen_save.click(_on_save,
                       inputs=[gen_yaml, gen_save_path, gen_overwrite],
                       outputs=[gen_save_status])
        ver_button.click(_on_verify, inputs=[ver_class, ver_model, ver_path, ver_pasted],
                         outputs=[ver_result])

    if host not in ("127.0.0.1", "localhost"):
        print(f"Warning: serving on {host} — anyone who can reach this port can use the UI "
              "and write files inside the current directory. Prefer an SSH tunnel "
              "(ssh -L 7860:localhost:7860 <host>).")
    demo.launch(server_name=host, server_port=port)


def main():
    parser = argparse.ArgumentParser(
        description="Generate JSON config for transformers model config classes."
    )
    parser.add_argument(
        "config_class",
        nargs="?",
        default=None,
        help="Model config class name (e.g., MistralConfig, BertConfig)."
    )
    parser.add_argument(
        "--from_model",
        help="Hugging Face model name, path to a directory with config.json, or a config file path (e.g., nomadicsynth/neon-360-0.1). Dumps that model's actual config. Optionally combine with -w."
    )
    parser.add_argument(
        "-o", "--output",
        nargs="?", help="Output file name.",
        default=None
    )
    parser.add_argument(
        "-w", "--wizard",
        action="store_true",
        help="Run in wizard mode to interactively set config parameters."
    )
    parser.add_argument(
        "-v", "--verify",
        metavar="CONFIG_FILE",
        help="Verify the keys and values of an existing JSON config file against the source config, catching typos before training. Cannot be combined with -o or -w."
    )
    parser.add_argument(
        "--webui",
        action="store_true",
        help="Launch the Gradio web UI (Generate + Verify tabs). A config class and/or --from_model, if given, is pre-loaded; --verify pre-fills the Verify tab. Cannot be combined with -o or -w."
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface for --webui (default: 127.0.0.1, reachable only from this machine; use 0.0.0.0 deliberately if you need LAN access)."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port for --webui (default: 7860)."
    )

    args = parser.parse_args()

    if args.webui:
        # -o uses nargs='?' so a bare -o is indistinguishable from absent in
        # the parsed args; check the raw argv instead.
        for flag in ("-o", "--output", "-w", "--wizard"):
            if flag in sys.argv:
                print(f"Error: --webui cannot be combined with {flag}.")
                sys.exit(1)
        launch_webui(args.config_class, args.from_model, args.verify,
                     host=args.host, port=args.port)
        return

    try:
        config, note = _resolve_config(args.config_class, args.from_model)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    if note:
        print(f"Note: {note}")
    if args.from_model:
        print(f"Loaded config for model '{args.from_model}' (model_type: {config.model_type})")

    # --verify <file>: standalone key/value check for a hand-written config file.
    # It must not be combined with -o or -w (dumps/wizard build keys from the
    # source config, so there is nothing for a file check to add there).
    # (Bare --verify with no path is rejected natively by argparse.)
    if args.verify is not None:
        if args.output or args.wizard:
            print("Error: --verify is a standalone check and cannot be combined with -o or -w.")
            sys.exit(1)
        sys.exit(0 if verify_config(config, args.verify) else 1)

    # Run wizard mode if specified (mutates the config in place)
    if args.wizard:
        print(f"Running in wizard mode for {args.from_model or args.config_class}. "
              "Press Enter to keep the current value.")
        wizard(config)

    json_output = config.to_json_string()

    if args.output is None or args.output == "":
        # No output file: print the config to stdout.
        print(json_output)
        return

    # Write to file (create / overwrite / rename loop, like the old YAML writer).
    # to_json_file() writes config.to_json_string(use_diff=True) — the same
    # canonical config-file content.
    saved = False
    while not saved:
        if os.path.exists(args.output):
            overwrite = input(f"File {args.output} already exists. Overwrite? (y/N): ")
            if overwrite.lower() != "y":
                new_name = input(f"Enter a new filename for the output (or press Enter to cancel): ")
                if new_name:
                    args.output = new_name
                    continue
                print("Operation cancelled. Exiting.")
                sys.exit(0)
        config.to_json_file(args.output)
        print(f"✓ Written to: {args.output}")
        saved = True


if __name__ == "__main__":
    main()
