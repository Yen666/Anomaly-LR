"""Plain prediction-only SFT entrypoint (no LVR latent-visual reasoning).

This is a stripped copy of `train_lvr_globalfirst.py`. It trains a vanilla
Qwen2.5-VL with standard next-token cross-entropy loss on the assistant text
only -- there is no `<lvr>` latent objective and no bbox->visual-token mapping.

It consumes the same flat-list json layout, but the data must already be
cleaned (no `<lvr>` tag, no `bboxes`); use `scripts/make_sft_pred_data.py` to
produce such a file from an LVR-format json.

The original LVR pipeline (`train_lvr_globalfirst.py`, `lvr_sft_dataset.py`,
`QwenLVRSFTTrainer`) is left untouched.
"""

import json
import os
import re
from collections import Counter

import torch
from transformers import (
    AutoConfig,
    AutoProcessor,
    HfArgumentParser,
    Qwen2_5_VLForConditionalGeneration,
)

from src.dataset import make_supervised_data_module_pred
from src.params_vanilla import DataArguments, ModelArguments, TrainingArguments
from src.s3_checkpoints_lvr import OCIFolderCheckpointHandler, create_temp_dir
from src.train.monkey_patch_patch_emb import replace_qwen_2_5_vl_patch_emb
from src.trainer import QwenSFTTrainer
from train.train_utils import safe_save_model_for_hf_trainer
from monkey_patch_forward import replace_qwen2_5_with_mixed_modality_forward

local_rank = None


def rank0_print(*args):
    if local_rank == 0 or local_rank == "0" or local_rank is None:
        print(*args)


def set_requires_grad(parameters, requires_grad):
    for p in parameters:
        p.requires_grad = requires_grad


def configure_vision_tower(model, training_args, compute_dtype, device):
    vision_tower = model.visual
    vision_tower.to(dtype=compute_dtype, device=device)

    vision_model_params = model.visual.parameters()
    set_requires_grad(vision_model_params, not training_args.freeze_vision_tower)

    merger_params = model.visual.merger.parameters()
    set_requires_grad(merger_params, not training_args.freeze_merger)


def configure_llm(model, training_args):
    lm_head = model.lm_head.parameters()
    set_requires_grad(lm_head, not training_args.freeze_llm)

    llm_params = model.model.parameters()
    set_requires_grad(llm_params, not training_args.freeze_llm)


def validate_pred_sft_json(data_path: str) -> dict:
    """Validate a plain prediction-SFT json (flat list, no <lvr>, no bboxes)."""
    with open(data_path, "r") as f:
        data = json.load(f)

    if not isinstance(data, list) or len(data) == 0:
        raise ValueError(f"Expected non-empty list in {data_path}")

    unique_images = set()
    label_counter = Counter()
    qtype_counter = Counter()
    issues = Counter()
    think_lengths = []

    for idx, record in enumerate(data):
        if not isinstance(record, dict):
            raise ValueError(f"Record {idx} is not a dict")

        image = record.get("image")
        if not isinstance(image, list) or not image or not isinstance(image[0], str):
            raise ValueError(f"Record {idx} has invalid image field: {image}")
        unique_images.add(image[0])

        if "bboxes" in record:
            issues["has_bboxes"] += 1

        if "question_type" in record:
            qtype_counter[record["question_type"]] += 1

        if "is_defect" in record:
            label_counter["defect" if record["is_defect"] else "normal"] += 1

        conversations = record.get("conversations")
        if not isinstance(conversations, list) or len(conversations) != 2:
            raise ValueError(f"Record {idx} expected exactly 2 conversations")

        human, assistant = conversations
        if human.get("from") != "human" or assistant.get("from") != "gpt":
            raise ValueError(f"Record {idx} has unexpected speaker order")

        assistant_value = assistant.get("value", "")
        if "<answer>" not in assistant_value:
            issues["missing_answer"] += 1
        if "<lvr>" in assistant_value:
            issues["text_lvr_tag"] += 1
        if "<bbox>" in assistant_value:
            issues["text_bbox_tag"] += 1

        think_matches = re.findall(r"<think>(.*?)</think>", assistant_value, flags=re.S)
        if len(think_matches) >= 1:
            think_lengths.append(len(think_matches[0].split()))

    if issues["has_bboxes"] > 0:
        raise ValueError(
            f"Found {issues['has_bboxes']} records still carrying `bboxes`; "
            f"run scripts/make_sft_pred_data.py first."
        )
    if issues["text_lvr_tag"] > 0:
        raise ValueError(
            f"Found {issues['text_lvr_tag']} records still containing the <lvr> tag; "
            f"run scripts/make_sft_pred_data.py first."
        )

    summary = {
        "records": len(data),
        "unique_images": len(unique_images),
        "label_counts": dict(label_counter),
        "question_types": dict(qtype_counter),
        "issues": dict(issues),
        "avg_think_words": round(sum(think_lengths) / len(think_lengths), 2) if think_lengths else 0.0,
    }
    return summary


def train():
    global local_rank

    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    summary = validate_pred_sft_json(data_args.data_path)
    rank0_print("Validated plain prediction-SFT data:")
    rank0_print(json.dumps(summary, indent=2, ensure_ascii=False))

    oci_handler = None
    temp_folder = None
    if training_args.online_checkpoint:
        access_key_id = os.environ.get("ACCESS_KEY_ID")
        secret_access_key = os.environ.get("SECRET_ACCESS_KEY")
        endpoint_url = os.environ.get("ENDPOINT_URL")
        bucket_name = os.environ.get("BUCKET_NAME")
        region_name = os.environ.get("REGION_NAME")

        model_name = model_args.model_id.split("/")[-1]
        cache_dir = os.getenv("CACHE_DIR")
        local_model_name_or_path = create_temp_dir(
            base_path=os.path.join(cache_dir, model_name),
            prefix=training_args.run_name + "-",
        )
        temp_folder = local_model_name_or_path

        remote_dir = training_args.output_dir
        remote_dir = os.path.join(remote_dir, model_name, training_args.run_name)
        training_args.remote_output_dir = remote_dir
        training_args.output_dir = local_model_name_or_path.name

        oci_handler = OCIFolderCheckpointHandler(
            access_key_id,
            secret_access_key,
            endpoint_url,
            bucket_name,
            region_name,
        )

    local_rank = training_args.local_rank

    compute_dtype = (
        torch.float16
        if training_args.fp16
        else (torch.bfloat16 if training_args.bf16 else torch.float32)
    )

    if training_args.checkpoint_name:
        if training_args.online_checkpoint:
            model_name = model_args.model_id.split("/")[-1]
            cache_dir = os.getenv("CACHE_DIR")
            local_pth_to_download_chkpt = create_temp_dir(
                base_path=os.path.join(cache_dir, model_name),
                prefix="warmed_pred-",
            )
            oci_handler.load_checkpoint(
                training_args.checkpoint_name,
                local_pth_to_download_chkpt,
                inference_mode=True,
            )
            model_pth = local_pth_to_download_chkpt.name
        else:
            model_pth = training_args.checkpoint_name
    else:
        model_pth = model_args.model_id

    config = AutoConfig.from_pretrained(model_pth, trust_remote_code=True)

    if "Qwen2.5" in model_args.model_id:
        replace_qwen2_5_with_mixed_modality_forward(use_liger=False)

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_pth,
            config=config,
            torch_dtype=compute_dtype,
            attn_implementation="flash_attention_2"
            if not training_args.disable_flash_attn2
            else "sdpa",
        )

        replace_qwen_2_5_vl_patch_emb()
    else:
        raise ValueError("Unsupported model type. Only Qwen2.5-VL based models are supported.")

    model.config.use_cache = False
    configure_llm(model, training_args)
    configure_vision_tower(model, training_args, compute_dtype, training_args.device)

    def output_nan_sanitizer_hook(module, input, output):
        if isinstance(output, torch.Tensor) and torch.isnan(output).any():
            print(f"[Sanitizer] {module.__class__.__name__}: NaN or Inf detected.")
            return torch.nan_to_num(output, nan=0.0, posinf=1e4, neginf=-1e4)
        return output

    model.visual.patch_embed.register_forward_hook(output_nan_sanitizer_hook)

    if training_args.gradient_checkpointing:
        model.enable_input_require_grads()
        training_args.gradient_checkpointing_kwargs = {"use_reentrant": True}

    processor = AutoProcessor.from_pretrained(
        model_args.model_id,
        min_pixels=data_args.image_min_pixels,
        max_pixels=data_args.image_max_pixels,
    )

    data_module = make_supervised_data_module_pred(
        model_id=model_args.model_id,
        processor=processor,
        data_args=data_args,
    )

    trainer = QwenSFTTrainer(
        model=model,
        processing_class=processor,
        args=training_args,
        temp_folder=temp_folder,
        oci_handler=oci_handler,
        **data_module,
    )

    trainer.train()
    trainer.save_state()

    model.config.use_cache = True
    safe_save_model_for_hf_trainer(trainer, output_dir=training_args.output_dir)


if __name__ == "__main__":
    train()
