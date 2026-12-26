#!/usr/bin/env python3
"""
Generate default YAML config for transformers model config classes.
Usage:
    python generate_model_config.py <ConfigClassName> [-o output.yaml]
    python generate_model_config.py --from_model <HF model name or path> [-o output.yaml]
    python generate_model_config.py <ConfigClassName> -w [-k]   # interactive wizard
    python generate_model_config.py --from_model <HF model> --verify model_configs/neon-360-1.yaml
The last form checks a hand-written config file's keys against the source config
(catches typos at authoring time; standalone — cannot be combined with -o or -w).
"""

import argparse
import inspect
import sys
import typing

import yaml

from utils import validate_config_keys, type_hints_for, subconfig_class_for, _union_args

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
    """Parse wizard input as int or float where possible, else keep the raw string."""
    raw = raw.strip()
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            continue
    return raw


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


def verify_config(config, path: str) -> bool:
    """
    Verify that every key in the config file at `path` (YAML/JSON) exists on
    the source config, so typos in a hand-written file are caught at authoring
    time. Returns True on success.
    """
    from utils import load_config_overrides
    try:
        config_dict = load_config_overrides(path)
    except Exception as e:
        print(f"✗ Could not read config file {path}: {e}")
        return False
    if not isinstance(config_dict, dict):
        print(f"✗ Config file {path} must contain a mapping of keys to values, got {type(config_dict).__name__}")
        return False
    try:
        validate_config_keys(config, config_dict, source=path)
    except ValueError as e:
        print(f"✗ Verification failed: {e}")
        return False
    print(f"✓ Verification successful: all {len(config_dict)} key(s) in {path} are valid")
    return True


def wizard(config, keep_defaults: bool, ignore_keys: list, depth: int = 0, docs: dict | None = None):
    """
    Interactive parameter editor.

    `docs` may be pre-resolved by a recursive call (e.g. from a sub-config's
    class docstring); otherwise it's parsed from `config`'s own docstring.
    """
    output_indent = "  " * depth
    config_dict = {}
    if docs is None:
        docs = get_param_docs(getattr(config, "__doc__", None) or "")
    hints = type_hints_for(type(config)) if not isinstance(config, dict) else {}
    if isinstance(config, dict):
        items = config.items()
    else:
        items = config.to_dict().items()
    for key, value in items:
        if isinstance(key, str) and key in ignore_keys:
            print(f"{output_indent}Skipping {key} (internal parameter)")
            continue

        spec = docs.get(key)
        if spec:
            print(f"{output_indent}{key}: {str(spec['description']).strip()}")

        hint = hints.get(key)
        if not isinstance(value, (dict, list)):
            print(f"{output_indent}Type for {key}: {format_type(hint) if hint is not None else 'unknown'}")

        # if it's nested, recurse (sub-configs arrive as dicts via to_dict()).
        # Resolve the sub-config's class from the type hint so its fields get docs
        # (e.g. rope_parameters: RopeParameters | dict | None → RopeParameters.__doc__).
        if isinstance(value, dict):
            print(f"{output_indent}{key} is nested. Recursing into it.")
            sub_docs = {}
            sub_cls = subconfig_class_for(hint)
            if sub_cls is not None:
                sub_docs = get_param_docs(getattr(sub_cls, "__doc__", None) or "")
            ret = wizard(value, keep_defaults, ignore_keys, depth=depth + 1, docs=sub_docs)
            if len(ret) > 0:
                config_dict[key] = ret
            continue

        # handle lists
        hint_is_list = (
            isinstance(value, list)
            or typing.get_origin(hint) is list
            or (
                _union_args(hint) is not None
                and any(typing.get_origin(a) is list for a in _union_args(hint))
            )
        )
        if hint_is_list:
            print(f"{output_indent}{key} is a list. Please enter comma-separated values.")
            user_input = input(f"{output_indent}{key} (default: {value}): ")
            if user_input:
                config_dict[key] = [coerce_scalar(item) for item in user_input.split(",")]
            else:
                if keep_defaults:
                    config_dict[key] = value
            continue

        # handle booleans
        if isinstance(value, bool) or (hint is not None and hint is bool):
            user_input = input(f"{output_indent}{key} (default: {value}) [y/n]: ")
            if user_input.lower() in ["y", "yes", "t", "true"]:
                config_dict[key] = True
            elif user_input.lower() in ["n", "no", "f", "false"]:
                config_dict[key] = False
            else:
                if keep_defaults:
                    config_dict[key] = value
            continue

        user_input = input(f"{output_indent}{key} (default: {value}): ")
        if user_input:
            config_dict[key] = coerce_scalar(user_input)
        else:
            if keep_defaults:
                config_dict[key] = value

    return config_dict


def main():
    parser = argparse.ArgumentParser(
        description="Generate default YAML config for transformers model config classes."
    )
    parser.add_argument(
        "config_class",
        nargs="?",
        default=None,
        help="Model config class name (e.g., MistralConfig, BertConfig)."
    )
    parser.add_argument(
        "--from_model",
        help="Hugging Face model name or path instead of a config class (e.g., nomadicsynth/neon-360-0.1). Dumps the model's actual config. Optionally combine with -w."
    )
    parser.add_argument(
        "-o", "--output",
        help="Output file name.",
        default=None
    )
    parser.add_argument(
        "-w", "--wizard",
        action="store_true",
        help="Run in wizard mode to interactively set config parameters."
    )
    parser.add_argument(
        "-k", "--keep-defaults",
        action="store_true",
        help="Keep default values for parameters not modified in wizard mode."
    )
    parser.add_argument(
        "-v", "--verify",
        nargs="?", const=True, default=None, metavar="CONFIG_FILE",
        help="Verify the keys of an existing config file (YAML/JSON) against the source config, catching typos before training. Cannot be combined with -o or -w."
    )

    args = parser.parse_args()

    ignore_keys = ["_name_or_path", "model_type", "transformers_version"]

    if args.from_model:
        # Dump the config of an actual model (via AutoConfig)
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(args.from_model)
        print(f"Loaded config for model '{args.from_model}' (model_type: {config.model_type})")
    else:
        if args.config_class is None:
            print("Error: provide a config class name or --from_model.")
            sys.exit(1)
        # Get config class (locate() returns False, not just None, on some failures)
        from pydoc import locate
        config_class = locate(f"transformers.{args.config_class}")
        if not config_class or not inspect.isclass(config_class):
            print(f"Error: Config class '{args.config_class}' not found in transformers.")
            sys.exit(1)
        config = config_class()

    # --verify <file>: standalone key check for a hand-written config file.
    # It must not be combined with -o or -w (dumps/wizard build keys from the
    # source config, so there is nothing for a file check to add there).
    if args.verify is not None:
        if args.verify is True:
            print("Error: --verify needs a config file path to check (e.g. --verify model_configs/neon-360-1.yaml).")
            sys.exit(1)
        if args.output or args.wizard:
            print("Error: --verify is a standalone check and cannot be combined with -o or -w.")
            sys.exit(1)
        sys.exit(0 if verify_config(config, args.verify) else 1)

    # Run wizard mode if specified
    if args.wizard:
        print(f"Running in wizard mode for {args.from_model or args.config_class}. Press Enter to keep default values.")
        config_dict = wizard(config, args.keep_defaults, ignore_keys=ignore_keys)
    else:
        config_dict = config.to_dict()
        # Remove ignored keys
        for key in ignore_keys:
            config_dict.pop(key, None)

    if args.output is None or args.output == "":
        args.output = f"config_{config.model_type}.yaml"

    yaml_output = yaml.dump(config_dict, default_flow_style=False, sort_keys=False)

    # Write to file if specified
    if args.output is not None:
        saved = False
        while not saved:
            try:
                with open(args.output, "x") as f:
                    f.write(yaml_output)
                print(f"✓ Written to: {args.output}")
                saved = True
            except FileExistsError:
                overwrite = input(f"File {args.output} already exists. Overwrite? (y/N): ")
                if overwrite.lower() == "y":
                    with open(args.output, "w") as f:
                        f.write(yaml_output)
                    print(f"✓ Written to: {args.output}")
                    saved = True
                elif not overwrite or overwrite.lower() == "n":
                    new_name = input(f"Enter a new filename for the output (or press Enter to cancel): ")
                    if new_name:
                        args.output = new_name
                    else:
                        print("Operation cancelled. Exiting.")
                        sys.exit(0)


if __name__ == "__main__":
    main()
