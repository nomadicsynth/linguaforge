import argparse
import sys

from utils import print_if_main_process


def int_or_float(value):
    try:
        float_value = float(value)
        if float_value.is_integer():
            return int(float_value)
        return float_value
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid value: {value}")


# Custom action to parse key-value pairs
class KeyValueAction(argparse.Action):
    def __call__(self, parser: argparse.ArgumentParser, namespace: argparse.Namespace, values: list, option_string: str | None):
        setattr(namespace, self.dest, dict())
        for item in values:
            key, value = item.split("=")
            if isinstance(value, str):
                try:
                    if "." in value or "e" in value:
                        value = float(value)
                    else:
                        value = int(value)
                except ValueError:
                    pass
            getattr(namespace, self.dest)[key] = value


def setup_arg_parser():
    parser = argparse.ArgumentParser(description="Train a model using the SFTTrainer", formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument("--config_file", type=str, default=None, help="Path to a YAML configuration file. Loaded before other arguments, so command line arguments will override the config file.")
    parser.add_argument("--save_config_file", type=str, default=None, help="Path to save the current configuration to a YAML file. Saved after all other arguments are parsed.")
    parser.add_argument("--print_args_and_exit", action="store_true", help="Print the parsed arguments and exit")

    parser.add_argument("--project_name", type=str, required=True, help="Name of the project")
    parser.add_argument(
        "--output_dir", type=str, default=f"./results", help="Directory to save the results"
    )
    parser.add_argument("--run_name", type=str, default=None, help="Name of the run")

    # Distributed Training
    parser.add_argument("--num_cpus", type=int, default=None, help="Number of CPUs to use")
    parser.add_argument("--gpu_devices", type=str, default="0", help="GPU devices to use")

    # Model
    model_name_group = parser.add_mutually_exclusive_group(required=False)
    model_name_group.add_argument("--pretrained_model_name_or_path", type=str, help="Name or path of the pretrained model")
    model_name_group.add_argument("--template_model_name", type=str, help="Template model name. Used as the config base when no --model_config is given; also the tokenizer source unless --tokenizer_name_or_path is set.")
    model_name_group.add_argument("--resume_from_checkpoint", type=str, help="Path to the checkpoint to resume training from")

    parser.add_argument("--context_length", type=int, default=None, help="Maximum sequence length")
    parser.add_argument("--model_config", type=str, default=None, help="Path to a JSON model config file (an HF model name, a directory with config.json, or a config file path) — the single source of truth for the model architecture. Loaded with AutoConfig.from_pretrained. Cannot be combined with --pretrained_model_name_or_path or --template_model_name; set --tokenizer_name_or_path in that case.")
    parser.add_argument("--model_config_overrides", type=str, nargs="+", default=None, help="Inline model config overrides as key=value pairs (values parsed as JSON where possible), deep-merged after --model_config. Dot paths allowed, e.g. 'num_hidden_layers=8' or 'text_config.num_attention_heads=16'.")
    parser.add_argument("--init_embeddings_from_model", type=str, default=None, help="Path to a model to initialize the embeddings from. Currently unimplemented.")
    parser.add_argument("--flash_attn", action="store_true", help="Use Flash Attention from the Kernels library (kernels-community/flash-attn2)")
    parser.add_argument("--use_kernels", action="store_true", default=True, help="Use layer kernels from the Kernels library (kernels-community/kernels). Default is True. Use --no_use_kernels to disable.")
    parser.add_argument("--no_use_kernels", action="store_false", dest="use_kernels", help="Do not use layer kernels from the Kernels library (kernels-community/kernels)")

    # Dataset
    parser.add_argument("--dataset_name_or_path", type=str, default=None, required=True, help="Name of the dataset to use")
    parser.add_argument("--dataset_config", type=str, default=None, help="Configuration of the dataset to use")
    parser.add_argument("--dataset_train_split_name", type=str, default="train", help="Name of the training split")
    parser.add_argument("--dataset_test_split_name", type=str, default=None, help="Name of the test split")
    parser.add_argument("--dataset_transform_script", type=str, default=None, help="Path to a Python script with functions for filtering and formatting the dataset.")
    parser.add_argument("--dataset_size_train", type=int, default=0, help="Number of examples to use for the training set. Default is to use whatever is left after the splits.")
    parser.add_argument("--dataset_size_eval", type=int, default=None, help="Number of examples to use for the validation set used during training. Keep it small so in-training evals don't take too long")
    parser.add_argument("--dataset_size_test", type=int, default=None, help="Number of examples to use for the test set used after training. Should be a decent size.")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle the dataset")
    parser.add_argument("--dataset_shuffle_seed", type=int, default=None, help="Random seed for dataset shuffling only")
    parser.add_argument("--keep_dataset_in_memory", action="store_true", help="Keep the dataset in memory")
    parser.add_argument("--dataset_streaming", action="store_true", help="Enable dataset streaming")
    parser.add_argument("--dataset_batch_size", type=int, default=1000, help="Batch size for processing the dataset")
    parser.add_argument("--dataset_packing", action="store_true", help="Enable dataset packing")
    parser.add_argument("--save_prepared_dataset", action="store_true", help="Save the prepared dataset")
    parser.add_argument("--save_prepared_dataset_only", action="store_true", help="Save the prepared dataset and exit")
    parser.add_argument("--dataset_save_path", type=str, default="dataset", help="Path to save the prepared dataset")
    parser.add_argument("--dataset_cache_path", type=str, default=None, help="Path to save the prepared dataset cache")

    # Tokenization
    parser.add_argument("--tokenizer_name_or_path", type=str, default=None, help="Name or path of the tokeniser. Required when --model_config is used without --template_model_name/--pretrained_model_name_or_path.")
    parser.add_argument("--additional_special_tokens", type=str, nargs="+",
                        default=None, help="Additional special tokens to add to the tokenizer")
    parser.add_argument("--chat_template", type=str, default=None, help="Chat template for chatbot training")
    parser.add_argument("--stride", type=int, default=150, help="Stride for splitting the input into multiple sequences")

    # Training
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--model_init_seed", type=int, default=None, help="Random seed for model initialization only")
    parser.add_argument("--dtype", type=str, default=None,
                        help="Data type to use for the model",
                        choices=["float16", "bfloat16", "float32", None])
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate for the model")
    parser.add_argument("--lr_scheduler_type", type=str, default="linear",
        choices=[
            "linear", "cosine", "cosine_with_restarts", "polynomial", "constant",
            "constant_with_warmup", "inverse_sqrt", "reduce_lr_on_plateau",
            "cosine_with_min_lr", "warmup_stable_decay"
        ],
        help="Learning rate scheduler type",
    )
    parser.add_argument("--lr_scheduler_args", nargs="+", action=KeyValueAction, help="Arguments for the learning rate scheduler")
    parser.add_argument("--num_train_epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--num_train_steps", type=int, default=-1, help="Number of training steps. Supercedes num_train_epochs")
    parser.add_argument("--logging_strategy", type=str, default="steps", help="Logging strategy", choices=["no", "steps", "epoch"])
    parser.add_argument("--logging_steps", type=int_or_float, default=10, help="Number of steps between logging")
    parser.add_argument("--include_num_input_tokens_seen", action="store_true", help="Include the number of input tokens seen in the log output")
    parser.add_argument("--eval_strategy", type=str, default="no", help="Evaluation strategy", choices=["no", "steps", "epoch"])
    parser.add_argument("--eval_steps", type=int_or_float, default=None, help="Number of steps between evaluations")
    parser.add_argument("--eval_on_start", action="store_true", help="Evaluate the model at the start of training")
    parser.add_argument("--save_steps", type=int_or_float, default=None, help="Number of steps between saving the model")
    parser.add_argument("--save_total_limit", type=int, default=None, help="Number of checkpoints to keep")
    parser.add_argument("--load_best_model_at_end", action="store_true", help="Load the best model at the end of training")
    parser.add_argument("--metric_for_best_model", type=str, default=None, help="Metric to use for the best model")
    parser.add_argument("--greater_is_better", action="store_true", help="The metric for the best model is greater when true")
    parser.add_argument("--auto_find_batch_size", action="store_true", help="Automatically find the batch size")
    parser.add_argument("--per_device_train_batch_size", type=int, default=1, help="Batch size per GPU/TPU core/CPU for training")
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1, help="Batch size per GPU/TPU core/CPU for evaluation")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="Number of steps to accumulate gradients for")
    parser.add_argument("--eval_accumulation_steps", type=int, default=None, help="Number of steps to accumulate evaluation results for before moving to CPU. Saves VRAM during eval.")
    parser.add_argument("--warmup_ratio", type=float, default=0.0, help="Ratio of the number of warmup steps to the total number of training steps")
    parser.add_argument("--warmup_steps", type=int, default=0, help="Number of warmup steps")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay for the AdamW optimizer")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Maximum gradient norm")
    parser.add_argument(
        "--gradient_checkpointing", "--activation_checkpointing",
        action="store_true",
        dest="activation_checkpointing",
        help="Enable activation (gradient) checkpointing (--gradient_checkpointing is deprecated. use --activation_checkpointing)"
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adamw_bnb_8bit",
        choices=[
            'adamw_hf', 'adamw_torch', 'adamw_torch_fused', 'adamw_torch_xla', 'adamw_torch_npu_fused',
            'adamw_apex_fused', 'adafactor', 'adamw_anyprecision', 'adamw_torch_4bit', 'ademamix',
            'sgd', 'adagrad', 'adamw_bnb_8bit', 'adamw_8bit', 'ademamix_8bit', 'lion_8bit', 'lion_32bit',
            'paged_adamw_32bit', 'paged_adamw_8bit', 'paged_ademamix_32bit', 'paged_ademamix_8bit',
            'paged_lion_32bit', 'paged_lion_8bit', 'rmsprop', 'rmsprop_bnb', 'rmsprop_bnb_8bit',
            'rmsprop_bnb_32bit', 'galore_adamw', 'galore_adamw_8bit', 'galore_adafactor',
            'galore_adamw_layerwise', 'galore_adamw_8bit_layerwise', 'galore_adafactor_layerwise',
            'lomo', 'adalomo', 'grokadamw', 'schedule_free_adamw', 'schedule_free_sgd'
        ],
        help="Optimizer to use"
    )
    parser.add_argument("--optimizer_args", nargs="+", action=KeyValueAction, help="Arguments for the optimizer")
    parser.add_argument("--torch_compile", action="store_true", help="Enable torch.compile")
    parser.add_argument("--torch_compile_backend", type=str, default="inductor", choices=["inductor", "cudagraphs", "ipex", "hpu_backend", "neuron"], help="Backend for torch.compile")
    parser.add_argument("--torch_compile_mode", type=str, default="default", choices=["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"], help="Mode for torch.compile")

    # Logging
    parser.add_argument("--wandb", action="store_true", help="Enable logging to Weights & Biases")

    # Early Stopping
    parser.add_argument("--early_stopping", action="store_true", help="Enable early stopping")
    parser.add_argument("--early_stopping_patience", type=int, default=3, help="Number of epochs to wait before early stopping")
    parser.add_argument("--early_stopping_threshold", type=float, default=0.0, help="Minimum change in the monitored quantity to qualify as an improvement")

    # Optuna Study
    parser.add_argument("--run_hyperparameter_search", action="store_true", help="Enable hyperparameter search")
    parser.add_argument("--study_name", type=str, default=f"hyperparameter_search", help="Name of the Optuna study")
    parser.add_argument("--n_trials", type=int, default=1, help="Number of hyperparameter search trials")
    parser.add_argument("--opt_lr", action="store_true", help="Optimize the learning rate")
    parser.add_argument("--lr_range", type=float, nargs=2,
                        default=[1e-5, 1e-2], help="Range of learning rates to use for hyperparameter search")
    parser.add_argument("--opt_lr_scheduler_type", action="store_true", help="Optimize the learning rate scheduler type")
    parser.add_argument("--lr_scheduler_types", type=str, nargs="+", default=[
                        "linear", "cosine", "cosine_with_restarts", "polynomial"], help="Categorical values for the learning rate scheduler type")
    parser.add_argument("--opt_model_config", type=str, default=None, help="Path to a YAML file describing a search space over model config keys (any key the config supports, dot paths for nested sub-configs). Replaces the old per-field opt_* model flags.")
    parser.add_argument("--opt_train_epochs", action="store_true", help="Optimize the number of training epochs")
    parser.add_argument("--train_epochs_range", type=int, nargs=2,
                        default=[1, 7], help="Range of training epochs to use for hyperparameter search")
    parser.add_argument("--opt_per_device_train_batch_size", action="store_true", help="Optimize the batch size per device")
    parser.add_argument("--per_device_train_batch_size_range", type=int, nargs=2,
                        default=[1, 6], help="Range of batch sizes to use for hyperparameter search")
    parser.add_argument("--opt_gradient_accumulation_steps", action="store_true",
                        help="Optimize the number of gradient accumulation steps")
    parser.add_argument("--gradient_accumulation_steps_categorical", type=int, nargs="+",
                        default=[1, 2, 4, 8], help="Categorical values for the number of gradient accumulation steps")
    parser.add_argument("--opt_weight_decay", action="store_true", help="Optimize the weight decay")
    parser.add_argument("--weight_decay_range", type=float, nargs=2,
                        default=[0.0, 0.1], help="Range of weight decay values to use for hyperparameter search")
    parser.add_argument("--opt_max_grad_norm", action="store_true", help="Optimize the maximum gradient norm")
    parser.add_argument("--max_grad_norm_range", type=float, nargs=2,
                        default=[0.5, 1.5], help="Range of maximum gradient norms to use for hyperparameter search")
    parser.add_argument("--opt_warmup_ratio", action="store_true", help="Optimize the warmup ratio")
    parser.add_argument("--warmup_ratio_range", type=float, nargs=2,
                        default=[0.01, 0.1], help="Range of warmup ratios to use for hyperparameter search")
    parser.add_argument("--opt_warmup_steps", action="store_true", help="Optimize the warmup steps")
    parser.add_argument("--warmup_steps_range", type=int, nargs=2,
                        default=[0, 1000], help="Range of warmup steps to use for hyperparameter search")

    return parser


def parse_args(args=None, namespace=None):
    parser = setup_arg_parser()

    if args is None:
        # Drop sys.argv[0] (the script name) — previously it was only stripped in
        # the --config_file branch, so any invocation without --config_file failed
        # with "unrecognized arguments: <script name>".
        args = sys.argv[1:]

    # If a config file is specified, load it
    if "--config_file" in args:
        # extract the config file path from the command line arguments
        config_file_index = args.index("--config_file") + 1
        config_file_path = args[config_file_index]
        args.pop(config_file_index)  # Remove the config file path from the args
        args.pop(config_file_index - 1)  # Remove the --config_file argument

        print_if_main_process(f"Loading configuration from {config_file_path}")
        yaml_args = load_args_from_yaml(config_file_path)

        new_args = []
        for key, value in yaml_args.items():
            if isinstance(value, bool):
                if value:
                    new_args.append(f"--{key}")
            elif isinstance(value, list):
                for item in value:
                    new_args.append(f"--{key}={item}")
            else:
                # A string may hold several values (comma- or space-separated)
                # for nargs=2/+ arguments (e.g. lr_range: "1e-5,1e-2"). Emit
                # the option followed by each value, so argparse sees
                # `--lr_range 1e-5 1e-2` rather than a single `--lr_range=...`.
                parts = str(value).replace(",", " ").split()
                if len(parts) > 1:
                    new_args.append(f"--{key}")
                    new_args.extend(parts)
                else:
                    new_args.append(f"--{key}={value}")

        new_args.extend(args)  # Append the rest of the command line arguments after the config file
        args = new_args

    parsed_args = parser.parse_args(args, namespace)

    if not (parsed_args.pretrained_model_name_or_path
            or parsed_args.template_model_name
            or parsed_args.resume_from_checkpoint
            or parsed_args.model_config):
        parser.error("One of --pretrained_model_name_or_path, --template_model_name, "
                     "--resume_from_checkpoint or --model_config must be provided.")

    if parsed_args.save_config_file is not None:
        save_args_to_yaml(parsed_args, parsed_args.save_config_file)
        print_if_main_process(f"Saved configuration to {parsed_args.save_config_file}")
        sys.exit(0)

    if parsed_args.print_args_and_exit:
        print_if_main_process(parsed_args)
        sys.exit(0)

    return parsed_args


config_yaml_banned_keys = ["config_file", "save_config_file"]
def clean_args_for_yaml(args):
    for key in config_yaml_banned_keys:
        if hasattr(args, key):
            delattr(args, key)
    return args

def save_args_to_yaml(args, file_path):
    # Copy args to a new namespace to avoid modifying the original
    import argparse
    args = argparse.Namespace(**vars(args))
    args = clean_args_for_yaml(args)
    import yaml
    with open(file_path, "w") as f:
        yaml.dump(vars(args), f)


def load_args_from_yaml(file_path):
    import yaml
    with open(file_path, "r") as f:
        yaml_args = yaml.safe_load(f)

    return clean_args_for_yaml(yaml_args)

# You can test the parser directly if this file is run as a script
if __name__ == "__main__":
    parse_args(["--help"])
