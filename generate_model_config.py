#!/usr/bin/env python3
"""
Generate default YAML config for transformers model config classes.
Usage:
    python generate_model_config.py <ConfigClassName> [-o output.yaml]
    python generate_model_config.py --from_model <HF model name or path> [-o output.yaml]
    python generate_model_config.py <ConfigClassName> -w [-k]   # interactive wizard
    python generate_model_config.py --from_model <HF model> --verify model_configs/neon-360-1.yaml
    python generate_model_config.py --webui [ConfigClassName] [--from_model <HF model>] [--verify FILE]
The second-to-last form checks a hand-written config file's keys against the source config
(catches typos at authoring time; terminal-only — cannot be combined with -o or -w).
The last form launches a Gradio web UI (Generate + Verify tabs); a config class and/or
--from_model, if given, is pre-loaded into the UI. --verify, if given, pre-fills the
Verify tab. Cannot be combined with -o, -w or -k.
"""

import argparse
import inspect
import os
import re
import sys
import tempfile
import typing

from transformers import MistralConfig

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


def verify_dict(config, config_dict: dict, source: str = "overrides") -> str:
    """
    Verify that every key in `config_dict` exists on the source config, so typos
    in a hand-written config are caught at authoring time. Raises ValueError on
    unknown keys; returns the success message on success.
    """
    if not isinstance(config_dict, dict):
        raise ValueError(
            f"Config {source} must contain a mapping of keys to values, got {type(config_dict).__name__}"
        )
    validate_config_keys(config, config_dict, source=source)
    return f"✓ Verification successful: all {len(config_dict)} key(s) in {source} are valid"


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
        print(verify_dict(config, config_dict, source=path))
    except ValueError as e:
        print(f"✗ Verification failed: {e}")
        return False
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

        kind = field_kind(value, hint)

        # if it's nested, recurse (sub-configs arrive as dicts via to_dict()).
        # Resolve the sub-config's class from the type hint so its fields get docs
        # (e.g. rope_parameters: RopeParameters | dict | None → RopeParameters.__doc__).
        if kind == "nested":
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
        if kind == "list":
            print(f"{output_indent}{key} is a list. Please enter comma-separated values.")
            user_input = input(f"{output_indent}{key} (default: {value}): ")
            if user_input:
                config_dict[key] = [coerce_scalar(item) for item in user_input.split(",")]
            else:
                if keep_defaults:
                    config_dict[key] = value
            continue

        # handle booleans
        if kind == "bool":
            user_input = input(f"{output_indent}{key} (default: {("Yes" if value else "No")}) [y/n]: ")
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


# ── WebUI (Gradio) ─────────────────────────────────────────────────────────────
# All webui code lives here, in this file. `import gradio` is deferred to
# launch_webui() so the terminal modes work without gradio installed.
# Targets the installed Gradio 6.x API (no gr.Codebox / gr.Download — those
# don't exist; gr.DownloadButton and gr.Code do).

WEBUI_IGNORE_KEYS = ["_name_or_path", "model_type", "transformers_version"]


def _resolve_config(class_name: str | None, from_model: str | None):
    """
    Resolve a source config, mirroring main()'s CLI logic:
    --from_model (HF name or local path) wins over the config class name.
    Raises ValueError with the same message the CLI would print.
    """
    import gradio as gr
    class_name = (class_name or "").strip()
    from_model = (from_model or "").strip()
    if from_model:
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(from_model)
        return config
    if not class_name:
        raise gr.Error("Provide a config class name or an HF model name/path.")
    from pydoc import locate
    config_class = locate(f"transformers.{class_name}")
    if not config_class or not inspect.isclass(config_class):
        raise gr.Error(f"Config class '{class_name}' not found in transformers.")
    return config_class()


def _build_field(key, value, hint, docs, kind, leaves, keys):
    """
    Build the widget for one config field, recording it in `leaves` as
    (keys, widget, kind, default_value) where `keys` is a tuple of the real
    dict keys from the root to this field — ints stay ints, so mapping keys
    like id2label {0: 'LABEL_0'} round-trip with their original type.
    Nested dicts recurse into an Accordion, exactly like the terminal wizard
    (which prompts per entry for mapping dicts). Every widget is keyed by its
    dotted path so its value survives re-renders of the form.
    """
    import gradio as gr
    desc = str((docs.get(key) or {}).get("description", "")).strip()
    type_str = format_type(hint) if hint is not None else "unknown"
    label = f"{key}  ({type_str})"
    dotted = ".".join(str(k) for k in keys)

    if kind == "nested":
        with gr.Accordion(label, open=False, key=f"acc-{dotted}"):
            sub_cls = subconfig_class_for(hint)
            sub_hints = type_hints_for(sub_cls) if sub_cls is not None else {}
            sub_docs = get_param_docs(getattr(sub_cls, "__doc__", None) or "") if sub_cls is not None else {}
            for sub_key, sub_value in value.items():
                if sub_key in WEBUI_IGNORE_KEYS:
                    continue
                sub_hint = sub_hints.get(sub_key)
                _build_field(sub_key, sub_value, sub_hint, sub_docs,
                             field_kind(sub_value, sub_hint), leaves, keys + (sub_key,))
        return

    if kind == "list":
        widget = gr.Textbox(
            label=label,
            key=f"leaf-{dotted}",
            value=", ".join(str(v) for v in value) if value is not None else "",
            info=(desc + " — comma-separated values." if desc else "Comma-separated values."),
        )
    elif kind == "bool":
        widget = gr.Checkbox(label=label, key=f"leaf-{dotted}",
                             value=bool(value) if value is not None else False, info=desc)
    elif kind == "number":
        precision = 0 if isinstance(value, int) and not isinstance(value, bool) else None
        widget = gr.Number(label=label, key=f"leaf-{dotted}",
                           value=value if value is not None else None, precision=precision, info=desc)
    else:  # text
        widget = gr.Textbox(label=label, key=f"leaf-{dotted}",
                            value="" if value is None else str(value), info=desc)
    leaves.append((keys, widget, kind, value))


def _dict_from_leaves(values: dict, leaves: list) -> dict:
    """
    Fold leaf widget values back into a nested dict. An empty widget value
    (None or blank text) keeps the field's default, so an untouched form
    round-trips the source config exactly like the terminal dump (incl. null
    and [] defaults); a changed value is parsed (coerced scalars, comma-split
    lists). Keys are the real dict keys (tuples), so int mapping keys keep
    their type. Every field is always present, matching to_dict().
    """
    config_dict = {}
    for keys, widget, kind, default in leaves:
        raw = values.get(widget)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            v = default
        elif kind == "list":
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
        node = config_dict
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = v
    return config_dict


def _on_save(yaml_text, path, overwrite):
    """Write the YAML to a path on the server (mirrors the CLI file-write loop).

    The path is confined to the directory the server was started from so the
    UI can never write (or clobber) files elsewhere on the machine.
    The root is computed server-side — it must never be sent to the client,
    both to avoid leaking the server's working directory and so the
    confinement check cannot be influenced by user input.
    """
    import gradio as gr
    # Fully resolve the root as well, so the containment check compares
    # resolved-to-resolved (a CWD under a symlink would otherwise reject
    # valid paths spuriously).
    root = os.path.realpath(os.getcwd())
    path = (path or "").strip()
    if not path:
        raise gr.Error("Enter an output file path.")
    if not (yaml_text or "").strip():
        raise gr.Error("Generate the YAML first.")
    target = os.path.realpath(os.path.join(root, path))
    if not (target == root or target.startswith(root + os.sep)):
        raise gr.Error(f"Paths must be relative and inside the server's current working directory.")
    try:
        with open(target, "x") as f:
            f.write(yaml_text)
        return f"✓ Written to: {path}"
    except FileExistsError:
        if overwrite:
            with open(target, "w") as f:
                f.write(yaml_text)
            return f"✓ Overwritten: {path}"
        raise gr.Error(f"File {path} already exists. Check 'overwrite' to replace it.")


def _on_verify(class_name, from_model, file_path, pasted):
    """Verify a config file path or pasted YAML/JSON contents against the source config."""
    import gradio as gr
    file_path = (file_path or "").strip()
    pasted = (pasted or "").strip()
    if bool(file_path) == bool(pasted):
        raise gr.Error("Provide exactly one of: a config file path, or pasted YAML/JSON contents.")
    config = _resolve_config(class_name, from_model)
    if file_path:
        # Constrain to the server's working directory (computed server-side,
        # never sent to the client) so the UI can't read files elsewhere.
        root = os.path.realpath(os.getcwd())
        target = os.path.realpath(os.path.join(root, file_path))
        if not (target == root or target.startswith(root + os.sep)):
            raise gr.Error(f"Path must stay inside {root}.")
        from utils import load_config_overrides
        try:
            config_dict = load_config_overrides(target)
            source = file_path
        except Exception as e:
            return f"✗ Could not read config file {file_path}: {e}"
    else:
        try:
            config_dict = yaml.safe_load(pasted)
        except yaml.YAMLError as e:
            return f"✗ Could not parse pasted contents as YAML: {e}"
        source = "pasted contents"
    try:
        return verify_dict(config, config_dict, source=source)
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
                # them via a set() of the widgets (delivered as a dict) and
                # writes to the static components defined below.
                @gr.render(inputs=[gen_class, gen_model], triggers=[demo.load, gen_load.click])
                def _render_form(class_name, from_model):
                    class_name = (class_name or "").strip()
                    from_model = (from_model or "").strip()
                    if not class_name and not from_model:
                        gr.Markdown("Enter a config class name or an HF model name/path, then click **Load config**.")
                        return
                    try:
                        config = _resolve_config(class_name, from_model)
                    except Exception as e:
                        gr.Markdown(f"✗ {e}")
                        return
                    config_dict = config.to_dict()
                    for key in WEBUI_IGNORE_KEYS:
                        config_dict.pop(key, None)
                    hints = type_hints_for(type(config))
                    docs = get_param_docs(getattr(config, "__doc__", None) or "")
                    leaves = []
                    gr.Markdown(
                        f"Loaded **{type(config).__name__}** (model_type: `{config.model_type}`). "
                        "Leave a field blank to keep its default, change a value to override it, "
                        "then click **Generate YAML**."
                    )
                    with gr.Group(key="gen-form"):
                        for key, value in config_dict.items():
                            _build_field(key, value, hints.get(key), docs,
                                         field_kind(value, hints.get(key)), leaves, (key,))
                    gen_button = gr.Button("Generate YAML", variant="primary", key="gen-button")

                    def _on_generate(data, leaves=leaves, model_type=config.model_type):
                        config_dict = _dict_from_leaves(data, leaves)
                        yaml_text = yaml.dump(config_dict, default_flow_style=False, sort_keys=False)
                        # model_type is user-controllable (a local config dir or an HF repo
                        # can declare anything, and AutoConfig loads unknown types fine), so
                        # it must never reach a path raw: collapse it to a safe basename.
                        safe_type = re.sub(r"[^A-Za-z0-9._-]", "_", model_type or "model")
                        # DownloadButton derives the download filename from Path(value).name,
                        # so write to a stable temp path whose basename is the clean name.
                        tmp_path = os.path.join(tempfile.gettempdir(), f"config_{safe_type}.yaml")
                        with open(tmp_path, "w") as f:
                            f.write(yaml_text)
                        return yaml_text, tmp_path

                    gen_button.click(_on_generate, set(widget for _, widget, _, _ in leaves),
                                     outputs=[gen_yaml, gen_download])

                gen_yaml = gr.Code(label="Generated YAML", language="yaml", interactive=False,
                                  max_lines=30)
                gen_download = gr.DownloadButton(label="Download file")
                with gr.Row():
                    gen_save_path = gr.Textbox(label="Save to path (inside server CWD)", value="",
                                               placeholder="e.g. model_configs/foo.yaml")
                    gen_overwrite = gr.Checkbox(label="overwrite if exists", value=False)
                    gen_save = gr.Button("Save to server path")
                gen_save_status = gr.Markdown()

            with gr.Tab("Verify"):
                with gr.Row():
                    ver_class = gr.Textbox(label="Config class", value=preload_class or "",
                                           placeholder="e.g. Qwen3MoeConfig")
                    ver_model = gr.Textbox(label="HF model (name or local path)", value=preload_model or "",
                                           placeholder="e.g. Qwen/Qwen4-35B-A3B (wins over class)")
                gr.Radio(["file path", "pasted contents"], value="file path", label="Input source")
                ver_path = gr.Textbox(label="Config file path (YAML/JSON, inside server CWD)",
                                      value=preload_verify_path or "",
                                      placeholder="e.g. model_configs/foo.yaml")
                ver_pasted = gr.Textbox(label="Pasted YAML/JSON contents", lines=8, value="")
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
        nargs="?", help="Output file name.",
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
        metavar="CONFIG_FILE",
        help="Verify the keys of an existing config file (YAML/JSON) against the source config, catching typos before training. Cannot be combined with -o or -w."
    )
    parser.add_argument(
        "--webui",
        action="store_true",
        help="Launch the Gradio web UI (Generate + Verify tabs). A config class and/or --from_model, if given, is pre-loaded; --verify pre-fills the Verify tab. Cannot be combined with -o, -w or -k."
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
        for flag in ("-o", "--output", "-w", "--wizard", "-k", "--keep-defaults"):
            if flag in sys.argv:
                print(f"Error: --webui cannot be combined with {flag}.")
                sys.exit(1)
        launch_webui(args.config_class, args.from_model, args.verify,
                     host=args.host, port=args.port)
        return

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
    # (Bare --verify with no path is rejected natively by argparse.)
    if args.verify is not None:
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
