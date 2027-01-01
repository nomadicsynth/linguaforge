import os

# Set environment variables for NCCL blocking wait and error handling
os.environ['TORCH_NCCL_BLOCKING_WAIT'] = '1'
os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"

from utils import (print_if_main_process, is_main_process, deep_update_config,
                   parse_key_value_overrides,
                   load_optuna_model_config_space)

print("Main process:", is_main_process)
print("Local rank:", os.environ.get("LOCAL_RANK", -1))

from arg_parser import parse_args
args = parse_args()

# Set the number of CPUs
if args.num_cpus is None:
    args.num_cpus = 1

# Enable parallelism in the tokenizers library (if multiple CPUs are available)
if args.num_cpus > 1:
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
else:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Set devices
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_devices

print_if_main_process("Initializing PyTorch")
import torch

if torch.cuda.is_available():
    device = torch.device("cuda")
    num_gpus = torch.cuda.device_count()
    print_if_main_process(f"Detected {num_gpus} GPUs")
else:
    raise RuntimeError("No CUDA device found. Please use a CUDA-enabled device for training.")

import json
import math
import sys
import time
import warnings
from typing import Dict

import evaluate
import optuna
from datasets import DatasetDict, IterableDatasetDict, load_dataset, load_from_disk
from dataset_prep import prepare_dataset
from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer,
                          EarlyStoppingCallback, PreTrainedModel)
from transformers.tokenization_utils_base import TruncationStrategy
from transformers.trainer_utils import EvalPrediction
from transformers.utils import logging
from transformers.utils.generic import PaddingStrategy
from trl.trainer.sft_config import SFTConfig
from trl.trainer.sft_trainer import SFTTrainer

# Ignore the warning about gathering scalars
warnings.filterwarnings(
    "ignore",
    "Was asked to gather along dimension 0, but all "
    "input tensors were scalars; will instead unsqueeze "
    "and return a vector.",
    append=True,
)

# Ignore the FutureWarning about passing arguments to Accelerator
warnings.filterwarnings(
    "ignore",
    "Passing the following arguments to `Accelerator` "
    "is deprecated and will be removed in version 1.0 of Accelerate:",
    category=FutureWarning,
    append=True,
)

# Get the logger
logger = logging.get_logger(__name__)

# Set the logging level to ERROR
logger.setLevel(logging.ERROR)

# Disable the logging if not the main process
if not is_main_process:
    logger.setLevel(logging.ERROR)

timestamp = time.strftime("%Y%m%d-%H%M%S")

# Directory to save the results
if args.resume_from_checkpoint:
    results_dir = args.output_dir  # Results path is passed on the command line when resuming from a checkpoint
else:
    args.output_dir = args.output_dir + "/" + args.project_name
    if args.run_name:
        results_dir = f"{args.output_dir}/{args.run_name}-{timestamp}"
    else:
        results_dir = f"{args.output_dir}/run-{timestamp}"

# Training settings
# Set dtype to the appropriate torch dtype
args.dtype = (
    torch.bfloat16 if args.dtype == "bfloat16"
    else torch.float16 if args.dtype == "float16"
    else torch.float32
)

# Model config overrides: inline CLI key=value pairs (--model_config_overrides).
# --model_config itself is a full JSON config loaded later via AutoConfig
# (see build_model_config), not a dict of overrides.
model_config_overrides = {}
if args.model_config_overrides:
    model_config_overrides.update(parse_key_value_overrides(args.model_config_overrides))

# --model_config is a full config and cannot be combined with a pretrained
# checkpoint (the architecture must match the checkpoint) or with a template
# (it would be ambiguous which one defines the architecture; use
# --tokenizer_name_or_path for the tokenizer instead).
if args.model_config:
    if args.pretrained_model_name_or_path:
        raise ValueError(
            "--model_config cannot be combined with --pretrained_model_name_or_path "
            "(the architecture of a pretrained checkpoint must match its config)."
        )
    if args.template_model_name:
        raise ValueError(
            "--model_config cannot be combined with --template_model_name "
            "(the config file is the single source of truth for the architecture). "
            "Use --tokenizer_name_or_path to supply the tokenizer."
        )
    if not args.tokenizer_name_or_path:
        raise ValueError(
            "--model_config without --template_model_name requires --tokenizer_name_or_path."
        )

# Load the Optuna search space over model config keys (if enabled)
optuna_model_config_space = {}
if args.opt_model_config:
    if not args.run_hyperparameter_search:
        raise ValueError("--opt_model_config can only be used together with --run_hyperparameter_search")
    if not (args.template_model_name or args.model_config):
        raise ValueError("--opt_model_config requires --template_model_name or --model_config")
    optuna_model_config_space = load_optuna_model_config_space(args.opt_model_config)
    print_if_main_process(f"Optuna model config search space: {optuna_model_config_space}")

# Optuna study settings
study_dir = f"{args.output_dir}/optuna-study-{timestamp}"

# Set the final output directory
if args.run_hyperparameter_search:
    results_dir = study_dir

# Create the results directory
if is_main_process and not os.path.exists(results_dir):
    os.makedirs(results_dir)

print(f"Using device: {device}")

# Load the evaluation metrics
try:
    metric_accuracy = evaluate.load("accuracy")
except Exception as e:
    raise RuntimeError(f"Failed to load the 'accuracy' metric from the evaluate library: {e}")


# Compute the evaluation metrics
def compute_metrics(eval_pred: EvalPrediction, compute_result=False):
    with torch.no_grad():
        # Get the logits, attention mask, and labels
        logits = eval_pred.predictions.detach()
        metric_labels = eval_pred.label_ids.detach()
        attention_mask = eval_pred.inputs["attention_mask"].detach() if "attention_mask" in eval_pred.inputs else None

        # Shift the labels and attention mask to the left
        metric_labels = metric_labels[..., 1:]
        if attention_mask is not None:
            attention_mask = attention_mask[..., 1:]
        logits = logits[..., :-1, :]

        predictions = torch.argmax(logits, dim=-1)

        # Mask out the padding tokens
        if attention_mask is not None:
            mask = attention_mask.bool()
            predictions = predictions[mask]
            metric_labels = metric_labels[mask]

        # Flatten the input and move to CPU
        metric_labels = metric_labels.flatten().cpu()
        predictions = predictions.flatten().cpu()
        if attention_mask is not None:
            attention_mask = attention_mask.flatten().cpu()

        metric_accuracy.add_batch(predictions=predictions, references=metric_labels)

        del logits, metric_labels, predictions, attention_mask
        torch.cuda.empty_cache()

    if compute_result:
        return {
            "accuracy": metric_accuracy.compute()["accuracy"], # pyright: ignore[reportOptionalSubscript]
        }
    else:
        return {}


# Hyperparameter search objective function
def compute_objective(metrics: dict[str, float]) -> float:
    """
    The objective to maximize/minimize when doing a hyperparameter search. It is the evaluation loss if no
    metric is provided in args.metric_for_best_model. Otherwise, it is the metric provided in args.metric_for_best_model.

    Args:
        metrics (`Dict[str, float]`): The metrics returned by the evaluate method.

    Return:
        `float`: The objective to minimize or maximize
    """
    if args.metric_for_best_model:
        # Does it have "eval_" prefix?
        if args.metric_for_best_model.startswith("eval_"):
            metric = args.metric_for_best_model
        elif "eval_" + args.metric_for_best_model in metrics:
            metric = "eval_" + args.metric_for_best_model
        else:
            metric = args.metric_for_best_model
        return metrics[metric]
    else:
        return metrics["eval_loss"]


# Hyperparameter search space
def hp_space(trial: optuna.Trial) -> dict:
    global args
    
    space = {}

    # Training hyperparameters
    if args.opt_lr:
        space["learning_rate"] = trial.suggest_float("learning_rate", args.lr_range[0], args.lr_range[1], log=True)
    if args.opt_lr_scheduler_type:
        space["lr_scheduler_type"] = trial.suggest_categorical("lr_scheduler_type", args.lr_scheduler_types)
    if args.opt_train_epochs:
        space["num_train_epochs"] = trial.suggest_int("num_train_epochs", args.train_epochs_range[0], args.train_epochs_range[1])
    if args.opt_per_device_train_batch_size:
        space["per_device_train_batch_size"] = trial.suggest_int(
            "per_device_train_batch_size", args.per_device_train_batch_size_range[0], args.per_device_train_batch_size_range[1])
    if args.opt_gradient_accumulation_steps:
        space["gradient_accumulation_steps"] = trial.suggest_categorical(
            "gradient_accumulation_steps", args.gradient_accumulation_steps_categorical)
    if args.opt_weight_decay:
        space["weight_decay"] = trial.suggest_float("weight_decay", args.weight_decay_range[0], args.weight_decay_range[1], log=True)
    if args.opt_max_grad_norm:
        space["max_grad_norm"] = trial.suggest_float("max_grad_norm", args.max_grad_norm_range[0], args.max_grad_norm_range[1], log=True)
    if args.opt_warmup_ratio:
        space["warmup_ratio"] = trial.suggest_uniform("warmup_ratio", args.warmup_ratio_range[0], args.warmup_ratio_range[1])
    if args.opt_warmup_steps:
        space["warmup_steps"] = trial.suggest_int("warmup_steps", args.warmup_steps_range[0], args.warmup_steps_range[1])

    # Model Configuration (generic search space over any config key)
    for key, spec in optuna_model_config_space.items():
        spec_type = spec["type"]
        if spec_type == "int":
            space[key] = trial.suggest_int(key, spec["low"], spec["high"])
        elif spec_type == "float":
            space[key] = trial.suggest_float(key, spec["low"], spec["high"], log=spec["log"])
        elif spec_type == "categorical":
            space[key] = trial.suggest_categorical(key, spec["choices"])

    return space


# Set up the tokenizer
def tokenizer_init(model_name_or_path: str) -> AutoTokenizer:
    from collections import OrderedDict
    global args

    # Load tokenizer
    print_if_main_process(f"Loading the tokenizer from {model_name_or_path}...")

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    tokenizer.pad_token_id = tokenizer.eos_token_id  # Set pad token to end-of-sequence token
    tokenizer.padding_side = 'right'
    tokenizer.model_max_length = args.context_length

    # Set up truncation and padding
    tokenizer.set_truncation_and_padding(
        padding_strategy=PaddingStrategy.LONGEST,
        truncation_strategy=TruncationStrategy.LONGEST_FIRST,
        max_length=args.context_length,
        stride=args.stride,
        pad_to_multiple_of=8,
        padding_side="right"
    )

    # Add special tokens to the tokenizer
    additional_special_tokens = []

    # Add additional special tokens from args
    if args.additional_special_tokens:
        additional_special_tokens.extend(list(OrderedDict.fromkeys(args.additional_special_tokens)))

    # Add <|spare_1|>, <|spare_2|>, etc. to the tokenizer to make the vocab size a multiple of 8
    if (len(additional_special_tokens) + len(tokenizer)) % 8 != 0:
        for i in range(1, 8 - (len(tokenizer) + len(additional_special_tokens)) % 8 + 1):
            additional_special_tokens.append(f"<|spare_{i}|>")

    # Add the special tokens to the tokenizer
    tokenizer.add_special_tokens(additional_special_tokens)

    if len(additional_special_tokens) > 0 and is_main_process:
        print(f"Additional special tokens added to the tokenizer.")

        # Print the token IDs of the special tokens
        for token in additional_special_tokens:
            print(f"{token}: {tokenizer(token)}")

    print(f"Vocabulary size is {len(tokenizer)}")
    
    # Assert that the vocab size is a multiple of 8
    assert (
        len(tokenizer)
    ) % 8 == 0, "The vocabulary size is not a multiple of 8. Fix the padding code!"

    # Set up the chat template
    if args.chat_template:
        tokenizer.chat_template = args.chat_template

    return tokenizer


# Build the model config (architecture). The base is either --model_config — a full
# JSON config (an HF model name, a directory with config.json, or a config file
# path, the same three forms generate_model_config.py accepts) — or, when no
# --model_config is given, the template model's config. The training-time base
# values, the user's inline overrides, the Optuna trial values and the context
# length are applied on top, and the result is ready for
# AutoModelForCausalLM.from_config().
def build_model_config(trial: optuna.Trial | None = None):
    global tokenizer

    model_kwargs = {}
    if args.activation_checkpointing:
        model_kwargs.update({"use_cache": False})
    if tokenizer:
        model_kwargs.update({"pad_token_id": tokenizer.pad_token_id})
    if args.dtype:
        model_kwargs.update({"dtype": args.dtype})

    if args.model_config:
        print_if_main_process(f"Loading model config from {args.model_config}...")
        config_source = args.model_config
    else:
        # TODO: Experiment with initialising the input embeddings from another model. Inspired by "Let Me Grok for You: Accelerating Grokking via Embedding Transfer from a Weaker Model", Xu et al (2025). arXiv:2504.13292v1 [cs.LG] 17 Apr 2025
        print_if_main_process(f"Loading model config from template model {args.template_model_name}...")
        config_source = args.template_model_name

    model_config, unused_kwargs = AutoConfig.from_pretrained(config_source, return_unused_kwargs=True, **model_kwargs)

    # If any unused kwargs remain, raise an error. This may indicate a typo or misconfiguration in the config file or command line.
    if unused_kwargs:
        raise ValueError(f"Unused kwargs when loading model config from {config_source}: {unused_kwargs}. This may indicate a typo or misconfiguration in the config file or command line.")

    # Apply the user's inline overrides (--model_config_overrides), deep-merged
    if model_config_overrides:
        deep_update_config(model_config, model_config_overrides)

    # Apply the trial's suggested values for any model config keys in the search space
    if trial is not None:
        trial_overrides = {key: value for key, value in trial.params.items() if key in optuna_model_config_space}
        if "dtype" in trial_overrides:
            # Convert string dtype names to torch dtypes
            dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
            trial_overrides["dtype"] = dtype_map.get(trial_overrides["dtype"], trial_overrides["dtype"])
        if trial_overrides:
            deep_update_config(model_config, trial_overrides)

    # Apply context length last so it wins over any override, on the top level
    # and on any sub-config that defines max_position_embeddings (e.g. text_config)
    if args.context_length is not None:
        from transformers import PretrainedConfig
        if hasattr(model_config, "max_position_embeddings"):
            model_config.max_position_embeddings = args.context_length
        for value in vars(model_config).values():
            if isinstance(value, PretrainedConfig) and hasattr(value, "max_position_embeddings"):
                value.max_position_embeddings = args.context_length

    return model_config


# Initialize the model
def model_init(trial: optuna.Trial | None=None) -> PreTrainedModel:
    global tokenizer
    
    if trial is not None:
        print_if_main_process("\033[93m" + f"Trial {trial.number}" + "\033[0m")
        # Print the hyperparameters as a single-line JSON string
        print_if_main_process("\033[93m" + json.dumps(trial.params) + "\033[0m")

    print_if_main_process("Initialising the model...")

    ## TODO: Seems like a sketchy claim. probably not true. training **should** work fine in float16.
    if args.dtype == torch.float16:
        print_if_main_process("Can't train in float16. Switching to float32")
        args.dtype = torch.float32

    model_kwargs = {"dtype":args.dtype}

    if args.flash_attn:
        model_kwargs.update({"attn_implementation":"kernels-community/flash-attn2"})

    # If a pretrained model is provided, load it
    if args.pretrained_model_name_or_path:
        model_kwargs.update({"use_kernels":args.use_kernels})
        model = AutoModelForCausalLM.from_pretrained(
            args.pretrained_model_name_or_path,
            **model_kwargs,
        )
    elif args.template_model_name or args.model_config:
        model_config = build_model_config(trial)
        model = AutoModelForCausalLM.from_config(model_config, **model_kwargs)
        if args.use_kernels:
            model.set_use_kernels(True)
        else:
            model.set_use_kernels(False)

    # Move the model to the device
    model = model.to(device)

    # Resize the token embeddings to match the tokenizer
    model.resize_token_embeddings(len(tokenizer))

    # Print the number of model parameter with suffix 'B' for billion or 'M' for million
    model_size = sum(p.numel() for p in model.parameters())
    model_size_suffix = "B" if model_size > 1e9 else "M"
    model_size = model_size / 1e9 if model_size > 1e9 else model_size / 1e6

    print_if_main_process(f"Model size: {model_size:.2f}{model_size_suffix}")

    # Print the model configuration
    print_if_main_process(f"Model configuration: {model.config.to_dict()}")

    return model


# transformers re-initialises the model via `model_init` at the start of every
# train() call, and again for each hyperparameter-search trial. TRL's SFTTrainer
# only applies its fused LM head to the model instance it is given in __init__,
# so every model built here must get the fused head applied too — otherwise
# compute_loss would run a stock forward and fail with "no attribute
# 'log_probs'".
def model_init_for_trial(trial: optuna.Trial | None = None) -> PreTrainedModel:
    from trl.trainer.utils import add_fused_lm_head
    model = model_init(trial)
    add_fused_lm_head(model, outputs=("log_probs", "entropy", "is_top1"))
    return model


def save_model(path: str) -> str:
    model_path = f"{path}/model"
    trainer.save_model(model_path)
    # print(f"Model saved to {model_path}")

    return model_path


# Save the command-line arguments to a file
if is_main_process:
    with open(f"{results_dir}/command_line_args.txt", "w") as f:
        f.write(" ".join(sys.argv[1:]))

# Load the dataset
print_if_main_process(f"Loading the dataset from {args.dataset_name_or_path} ({args.dataset_config})...")
dataset = None
try:
    dataset = load_from_disk(args.dataset_name_or_path, keep_in_memory=args.keep_dataset_in_memory)
except:
    dataset = load_dataset(args.dataset_name_or_path, args.dataset_config, keep_in_memory=args.keep_dataset_in_memory, streaming=args.dataset_streaming)

if dataset is None:
    raise ValueError(
        f"Could not load dataset from {args.dataset_name_or_path} ({args.dataset_config})."
    )

# Prepare the dataset
if (isinstance(dataset, DatasetDict) or isinstance(dataset, IterableDatasetDict)) and "val" in dataset:
    dataset["validation"] = dataset["val"]
    del dataset["val"]

split_sizes={}
split_priority=[]
if args.dataset_size_test is not None:
    split_sizes["test"] = args.dataset_size_test
    split_priority.append("test")
if args.dataset_size_eval is not None:
    split_sizes["validation"] = args.dataset_size_eval
    split_priority.append("validation")
if args.dataset_size_train is not None:
    split_sizes["train"] = args.dataset_size_train
    split_priority.append("train")

dataset = prepare_dataset(
    dataset=dataset,
    transform_script=args.dataset_transform_script,
    split_sizes=split_sizes,
    split_priority=split_priority,
    shuffle=args.shuffle,
    seed=args.dataset_shuffle_seed if args.dataset_shuffle_seed is not None else args.seed
)

# Save the prepared dataset
if args.save_prepared_dataset or args.save_prepared_dataset_only:
    # Only save if main process
    if is_main_process:
        dataset.save_to_disk(args.dataset_save_path)
    print_if_main_process(f"Prepared dataset saved to {args.dataset_save_path}")
    if args.save_prepared_dataset_only:
        print_if_main_process("Exiting...")
        exit()

# Save the dataset configuration
if is_main_process:
    with open(f"{results_dir}/dataset_config.json", "w") as f:
        json.dump(
            {
                "dataset_name_or_path": args.dataset_name_or_path,
                "dataset_config": args.dataset_config,
                "dataset_split_sizes": split_sizes,
                "dataset_shuffle_seed": args.dataset_shuffle_seed if args.dataset_shuffle_seed is not None else args.seed,
                "dataset_transform_script": args.dataset_transform_script,
                "dataset_save_path": args.dataset_save_path,
                "shuffle": args.shuffle,
                "batch_size": args.dataset_batch_size if args.dataset_batch_size is not None else args.batch_size,
                "stride": args.stride,
                "num_cpus": args.num_cpus,
            },
            f,
            indent=2,
        )

# TrainingArguments setup
training_kwargs = {}

# Set the output directory
training_kwargs.update({"output_dir": results_dir})

training_kwargs.update({
    "eval_strategy": args.eval_strategy,
    "eval_steps": args.eval_steps
})

print_if_main_process(f"eval_strategy = {training_kwargs["eval_strategy"]}")
if training_kwargs["eval_strategy"] == "steps":
    print_if_main_process(f"eval_steps = {training_kwargs["eval_steps"]}")

if args.save_steps is None:
    training_kwargs.update({"save_strategy": "no"})
elif args.save_steps == 0:
    training_kwargs.update({"save_strategy": "epoch"})
else:
    training_kwargs.update({"save_strategy": "steps", "save_steps": args.save_steps})
    
print_if_main_process(f"save_strategy = {training_kwargs["save_strategy"]}")
if training_kwargs["save_strategy"] == "steps":
    print_if_main_process(f"save_steps = {training_kwargs["save_steps"]}")

training_kwargs.update({
    "logging_strategy": args.logging_strategy,
    "logging_steps": args.logging_steps,
})

print_if_main_process(f"logging_strategy = {training_kwargs["logging_strategy"]}")
print_if_main_process(f"logging_steps = {training_kwargs["logging_steps"]}")

# Set the run name
if args.run_name:
    training_kwargs.update({"run_name": f"{args.run_name}-{timestamp}"})
elif args.resume_from_checkpoint and args.wandb:
    print_if_main_process("When resuming from a checkpoint and logging to Weights & Biases, a run name must be provided with the --run_name argument.")
    exit()
else:
    training_kwargs.update({"run_name": f"run-{timestamp}"})

if args.wandb:
    # set the wandb project where this run will be logged
    os.environ["WANDB_PROJECT"] = args.project_name

    # save your trained model checkpoint to wandb
    os.environ["WANDB_LOG_MODEL"] = "false"

    # turn off watch to log faster
    os.environ["WANDB_WATCH"] = "false"

    # init wandb run with code-saving enabled. wandb ARIA auto-research uses the code.
    import wandb
    wandb.init(
        project=args.project_name,
        name=training_kwargs["run_name"],
        settings=wandb.Settings(save_code=True, code_dir="."),
    )

if args.torch_compile:
    training_kwargs.update(
        {
            "torch_compile": True,
            "torch_compile_backend": args.torch_compile_backend,
            "torch_compile_mode": args.torch_compile_mode,
        })

sfttrainer_args = {}
tokenizer = None

if args.resume_from_checkpoint:
    sfttrainer_args["model"] = f"{results_dir}/{args.resume_from_checkpoint}"
else:
    # Tokenizer setup
    if args.pretrained_model_name_or_path:
        # Load the tokenizer from the pretrained model
        tokenizer = tokenizer_init(args.pretrained_model_name_or_path)
        sfttrainer_args.update({"processing_class": tokenizer})
    elif args.template_model_name:
        # Load the tokenizer from the template model
        tokenizer = tokenizer_init(args.template_model_name)
        sfttrainer_args.update({"processing_class": tokenizer})

if args.tokenizer_name_or_path:
    tokenizer = tokenizer_init(args.tokenizer_name_or_path)
    sfttrainer_args["processing_class"] = tokenizer

if not args.resume_from_checkpoint:
    # TRL 1.20.0 removed the `model_init` argument: pass a built model. Built
    # only now that the tokenizer exists (model_init resizes embeddings to it).
    # The trainer applies its fused LM head to this instance in __init__.
    sfttrainer_args["model"] = model_init()

training_args = SFTConfig(
    num_train_epochs=args.num_train_epochs,
    max_steps=args.num_train_steps,
    auto_find_batch_size=args.auto_find_batch_size,
    per_device_train_batch_size=args.per_device_train_batch_size,
    per_device_eval_batch_size=args.per_device_eval_batch_size,
    gradient_accumulation_steps=args.gradient_accumulation_steps,
    activation_checkpointing=args.activation_checkpointing,
    max_grad_norm=args.max_grad_norm,
    warmup_steps=args.warmup_ratio if args.warmup_ratio > 0 else args.warmup_steps,
    save_total_limit=args.save_total_limit,
    learning_rate=args.learning_rate,
    lr_scheduler_type=args.lr_scheduler_type,
    lr_scheduler_kwargs=args.lr_scheduler_args,
    optim=args.optimizer,
    optim_args=args.optimizer_args,
    weight_decay=args.weight_decay,
    seed=args.seed,
    data_seed=args.dataset_shuffle_seed if args.dataset_shuffle_seed else args.seed,
    bf16=(args.dtype == torch.bfloat16),
    bf16_full_eval=(args.dtype == torch.bfloat16),
    fp16=(args.dtype == torch.float16),
    fp16_full_eval=(args.dtype == torch.float16),
    report_to="wandb" if args.wandb else "none",
    remove_unused_columns=True,
    load_best_model_at_end=args.load_best_model_at_end,
    metric_for_best_model=args.metric_for_best_model,
    dataset_text_field="text",
    packing=args.dataset_packing,
    max_length=args.context_length,
    dataset_num_proc=args.num_cpus,
    dataloader_num_workers=args.num_cpus,
    accelerator_config={"split_batches": True},
    ddp_find_unused_parameters=False,
    batch_eval_metrics=True,
    include_num_input_tokens_seen=True,
    eval_on_start=args.eval_on_start,
    include_for_metrics=["inputs"],
    **training_kwargs
)

# Initialize the trainer. TRL 1.20.0 takes a built model (see above); the
# `model_init` constructor argument was removed from SFTTrainer, so there is no
# subclass shim.
trainer = SFTTrainer(
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"] if "validation" in dataset else None,
    **sfttrainer_args
)

if args.run_hyperparameter_search:
    # For hyperparameter search, point the trainer's model_init at the
    # per-trial builder. transformers re-inits the model from it on every
    # train() call (per trial); model_init_for_trial re-applies the fused LM
    # head so compute_loss's fused path works on the fresh model.
    trainer.model_init = model_init_for_trial

# If early stopping is enabled, add the callback
if args.early_stopping:
    trainer.add_callback(
        EarlyStoppingCallback(
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_threshold=args.early_stopping_threshold,
        )
    )


def run_training():
    global args, dataset, num_gpus, results_dir

    # Print the hyperparameters
    print_if_main_process("Hyperparameters:")
    print_if_main_process(f"  Learning rate: {args.learning_rate}")
    print_if_main_process(f"  Learning rate scheduler: {args.lr_scheduler_type}")
    print_if_main_process(f"  Per-device train batch size: {args.per_device_train_batch_size}")
    print_if_main_process(f"  Per-device eval batch size: {args.per_device_eval_batch_size}")
    print_if_main_process(f"  Gradient accumulation steps: {args.gradient_accumulation_steps}")
    effective_batch_size = args.per_device_train_batch_size * args.gradient_accumulation_steps * num_gpus
    print_if_main_process(f"  Effective batch size: {effective_batch_size}")
    print_if_main_process(f"  Epochs: {args.num_train_epochs}")
    if args.warmup_steps > 0:
        print_if_main_process(f"  Warmup steps: {args.warmup_steps}")
    elif args.warmup_ratio > 0:
        print_if_main_process(f"  Warmup ratio: {args.warmup_ratio}")
    print_if_main_process(f"  Weight decay: {args.weight_decay}")
    print_if_main_process(f"  Results directory: {results_dir}")
    print_if_main_process(f"  Optimizer: {args.optimizer}")
    print_if_main_process(f"  Optimizer args: {args.optimizer_args}")
    print_if_main_process()

    # Save the SFTConfig to a file
    training_args_path = f"{results_dir}/training_args.json"
    with open(training_args_path, "w") as f:
        json.dump(training_args.to_dict(), f, indent=2)

    # Train the model
    try:
        trainer.train(resume_from_checkpoint=bool(args.resume_from_checkpoint))
    except KeyboardInterrupt:
        # Save the training progress if main process
        if is_main_process:
            print("\nSaving the training progress...")
            save_model(results_dir)
            print("Training progress saved.")
            print("Training interrupted by user.")
            # Replace output dir in sys.argv with results_dir
            if "--output_dir" in sys.argv:
                sys.argv[sys.argv.index("--output_dir") + 1] = results_dir
            else:
                sys.argv.extend(["--output_dir", results_dir])
            print(f"Resume training by running the following command:\npython {" ".join(sys.argv[1:])} --resume_from_checkpoint")
        else:
            time.sleep(5)
        exit()

    print_if_main_process("Training complete!")
    print_if_main_process()

    # Save the model
    print_if_main_process("Saving the model...")
    model_path = save_model(results_dir)

    # Evaluation
    eval_results = None
    if "test" in dataset:
        print_if_main_process("Evaluating the model on the heldout test dataset...")
        # Tokenize the test dataset
        def tokenize_function(examples):
            global tokenizer
            tokenized_data = tokenizer(
                examples["text"],  # Adjust this to match your dataset's column name
                padding="max_length",
                truncation=True,
                max_length=args.context_length,
                return_tensors="pt"
            )

            tokenized_data["labels"] = tokenized_data["input_ids"].clone()
            return tokenized_data

        # Tokenize the test dataset
        tokenized_test_dataset = dataset["test"].map(
            tokenize_function,
            batched=True,
            batch_size=args.dataset_batch_size if args.dataset_batch_size is not None else args.batch_size,
            remove_columns=dataset["test"].column_names
        )
        eval_results = trainer.evaluate(tokenized_test_dataset)

    # Display the results
    log_history = trainer.state.log_history

    # Find the last evaluation log in the log history
    last_eval_log = None
    for entry in reversed(log_history):
        if "eval_loss" in entry:
            last_eval_log = entry
            break

    # Find the last training log in the log history
    last_train_log = None
    for entry in reversed(log_history):
        if "loss" in entry:
            last_train_log = entry
            break
    
    print_if_main_process()
    print_if_main_process("--- Final results ---")
    print_if_main_process("Training results:")
    if last_train_log:
        print_if_main_process(f"Train Loss: {last_train_log['loss']:.4f}")
        print_if_main_process(f"Train PPL: {math.exp(last_train_log['loss']):.4f}")
    else:
        print_if_main_process(f"Train Loss: {log_history[-1]['train_loss']:.4f}")
        print_if_main_process(f"Train PPL: {math.exp(log_history[-1]['train_loss']):.4f}")
    print_if_main_process(f"Training runtime: {log_history[-1]['train_runtime']:.2f} seconds")
    print_if_main_process(f"Training samples per second: {log_history[-1]['train_samples_per_second']:.2f}")
    print_if_main_process(f"Training steps per second: {log_history[-1]['train_steps_per_second']:.2f}")
    print_if_main_process(f"Total FLOPs: {log_history[-1]['total_flos']:.2e}")
    print_if_main_process(f"Epochs: {log_history[-1]['epoch']:.2f}")
    print_if_main_process(f"Num input tokens seen: {log_history[-1]['num_input_tokens_seen']}")
    print_if_main_process(f"Num steps: {log_history[-1]['step']}")
    if last_eval_log:
        print_if_main_process()
        print_if_main_process("Validation results:")
        print_if_main_process(f"Validation Loss: {last_eval_log['eval_loss']:.4f}")
        print_if_main_process(f"Validation PPL: {math.exp(last_eval_log['eval_loss']):.4f}")
        if "eval_accuracy" in last_eval_log:
            print_if_main_process(f"Validation Accuracy: {last_eval_log['eval_accuracy']:.4f}")
        if "eval_mean_token_accuracy" in last_eval_log:
            print_if_main_process(f"Validation Mean Token Accuracy: {last_eval_log['eval_mean_token_accuracy']:.4f}")
    if eval_results:
        print_if_main_process(f"Evaluation Loss: {eval_results['eval_loss']:.4f}")
        print_if_main_process(f"Evaluation PPL: {math.exp(eval_results['eval_loss']):.4f}")
    print_if_main_process()
    print_if_main_process("Results directory:", results_dir)
    print_if_main_process("Model saved to:", model_path)
    print_if_main_process()
    print_if_main_process("You can now fine-tune the model further or use it for generating text.")


## TODO: move to a separate file
def run_study():
    """
    Run a hyperparameter optimization study using Optuna.

    This function sets up the study, runs the hyperparameter search, loads the study results,
    visualizes the study results, and saves the best run.
    """
    global args

    study_db_path = f"{results_dir}/optuna.db"
    study_storage = f"sqlite:///{study_db_path}"

    optuna_kwargs = {
        "study_name": args.study_name,
        "storage": study_storage,
        "gc_after_trial": True,
    }

    # Set up the pruner
    # TODO: Pruning is currently inert. The pruner reads trial.intermediate_values /
    # trial.last_step, but nothing ever reports intermediate values: OptunaPruningCallback
    # (see OptunaPruningCallback.py) is never registered with the trainer, so trial.report()
    # is never called, trial.last_step stays None, and prune() always returns False. To make
    # pruning actually work, the callback (which needs the live per-trial optuna.Trial) must be
    # wired in around the per-trial train() call. Note also that prune() would KeyError on
    # trial.intermediate_values[step] if last_step were not a reported step, so guard that too.
    class CustomPruner(optuna.pruners.BasePruner):
        def __init__(self, n_warmup_steps: int=500):
            self.n_warmup_steps = n_warmup_steps
            self.median_pruner = optuna.pruners.MedianPruner(n_warmup_steps=n_warmup_steps)

        def prune(self, study, trial):
            step = trial.last_step

            if step < self.n_warmup_steps:
                return False

            value = trial.intermediate_values[step]
            if value is None:
                return False
            
            # Check for NaN or zero
            if math.isnan(value) or value == 0.0:
                return True

            return self.median_pruner.prune(study, trial)

    # Create an instance of the custom pruner
    pruner = CustomPruner(n_warmup_steps=args.warmup_steps)

    # Run the hyperparameter search
    best_run = trainer.hyperparameter_search(
        hp_space=hp_space,
        compute_objective=compute_objective,
        n_trials=args.n_trials,
        direction="minimize" if not args.greater_is_better else "maximize",
        backend="optuna",
        pruner=pruner,
        **optuna_kwargs,
    )

    if is_main_process:
        # Load the study from the database
        study = optuna.load_study(study_name=args.study_name, storage=study_storage)

        # Visualize the study, saving the plots to the study directory
        vis_dir = f"{results_dir}/study-visualizations/"
        os.makedirs(vis_dir, exist_ok=True)
        optuna.visualization.plot_optimization_history(study).write_html(f"{vis_dir}/optimization_history.html")
        if len(study.trials) > 1:
            optuna.visualization.plot_parallel_coordinate(study).write_html(f"{vis_dir}/parallel_coordinate.html")
        optuna.visualization.plot_slice(study).write_html(f"{vis_dir}/slice.html")
        optuna.visualization.plot_contour(study).write_html(f"{vis_dir}/contour.html")
        optuna.visualization.plot_edf(study).write_html(f"{vis_dir}/edf.html")

        # Save the best run
        best_run_path = f"{results_dir}/best_run.json"
        with open(best_run_path, "w") as f:
            json.dump(best_run, f, indent=4)
        print_if_main_process(f"Best run saved to {best_run_path}")

        # No model is saved: the optuna search frees trainer.model after every trial
        # (accelerate's release_memory sets it to None), so the trained best model no
        # longer exists in memory. Only the best run's hyperparameters (best_run.json)
        # and the visualisations are kept. To train with the best hyperparameters, re-run
        # linguaforge.py with those values set explicitly.

        # Print the best run
        print_if_main_process("Best run:")
        print_if_main_process(json.dumps(best_run, indent=4))

        # Display the results
        print_if_main_process("Results directory:", results_dir)
        print_if_main_process("Best run saved to:", best_run_path)
        print_if_main_process("Study saved to:", study_db_path)
        print_if_main_process("Visualizations saved to:", vis_dir)
        print_if_main_process("Logs saved to:", f"{results_dir}/logs/")
        print_if_main_process()
        print_if_main_process("To view the training logs, run the following command:")
        print_if_main_process(f"tensorboard --logdir {results_dir}/logs/")


# Run whatever is needed
if args.run_hyperparameter_search:
    run_study()
else:
    run_training()
