import json
import os
import re
from collections import Counter

import torch
from transformers import AutoConfig, AutoProcessor, HfArgumentParser

from src.dataset import (
    make_packed_supervised_data_module_lvr,
    make_packed_supervised_data_module_lvr_fixedToken,
    make_supervised_data_module_lvr,
)
from src.model.qwen_lvr_model import QwenWithLVR
from src.params import DataArguments, ModelArguments, TrainingArguments
from src.s3_checkpoints_lvr import OCIFolderCheckpointHandler, create_temp_dir
from src.train.monkey_patch_dataloader import replace_train_dataloader
from src.train.monkey_patch_forward_lvr import replace_qwen2_5_with_mixed_modality_forward_lvr
from src.train.monkey_patch_patch_emb import replace_qwen_2_5_vl_patch_emb
from src.trainer import QwenLVRSFTTrainer
from train.train_utils import safe_save_model_for_hf_trainer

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


def infer_variant_from_record(record: dict) -> str:
    conversations = record.get("conversations", [])
    if len(conversations) < 2:
        return "unknown"
    assistant_value = conversations[1].get("value", "")
    think_blocks = re.findall(r"<think>.*?</think>", assistant_value, flags=re.S)
    if "<lvr>" not in assistant_value:
        # No <lvr> AND no bbox = LVR deliberately gated off for this record (e.g. a
        # defect-free image, where there is no ROI to reconstruct). No <lvr> but a
        # bbox present is a genuine inconsistency.
        if not record.get("bboxes"):
            n = len(think_blocks)
            return "global_and_local_nolvr" if n >= 2 else "global_only_nolvr"
        return "missing_lvr"
    if len(think_blocks) >= 2:
        return "global_and_local"
    if len(think_blocks) == 1:
        return "global_only"
    if "<answer>" in assistant_value:
        # Paper-format global-only target: <lvr>\n<answer> ... </answer>
        return "global_only_paperfmt"
    return "unknown"


def validate_generated_sft_json(
    data_path: str,
    expected_variant: str | None = None,
    fail_on_missing_bbox: bool = True,
) -> dict:
    with open(data_path, "r") as f:
        data = json.load(f)

    if not isinstance(data, list) or len(data) == 0:
        raise ValueError(f"Expected non-empty list in {data_path}")

    unique_images = set()
    label_counter = Counter()
    qtype_counter = Counter()
    variant_counter = Counter()
    issues = Counter()
    global_lengths = []
    local_lengths = []

    for idx, record in enumerate(data):
        if not isinstance(record, dict):
            raise ValueError(f"Record {idx} is not a dict")

        image = record.get("image")
        if not isinstance(image, list) or not image or not isinstance(image[0], str):
            raise ValueError(f"Record {idx} has invalid image field: {image}")
        unique_images.add(image[0])

        bboxes = record.get("bboxes", [])
        has_bbox = isinstance(bboxes, list) and len(bboxes) > 0
        # A record legitimately has no bbox when it also has no <lvr> (LVR gated off,
        # e.g. defect-free Anomaly Detection images where no ROI exists). What is
        # actually broken is <lvr> WITHOUT a bbox, so only flag that.
        wants_lvr = "<lvr>" in (record.get("conversations") or [{}])[-1].get("value", "")
        if fail_on_missing_bbox and wants_lvr and not has_bbox:
            issues["missing_bbox"] += 1
        if not wants_lvr and not has_bbox:
            issues["lvr_gated_off"] = issues.get("lvr_gated_off", 0) + 1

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
        variant = infer_variant_from_record(record)
        variant_counter[variant] += 1

        if "<answer>" not in assistant_value:
            issues["missing_answer"] += 1
        if "<lvr>" not in assistant_value and (isinstance(bboxes, list) and len(bboxes) > 0):
            # only a problem when a bbox exists but is never consumed
            issues["missing_lvr"] += 1
        if "<bbox>" in assistant_value:
            issues["text_bbox_tag"] += 1

        think_matches = re.findall(r"<think>(.*?)</think>", assistant_value, flags=re.S)
        if len(think_matches) >= 1:
            global_lengths.append(len(think_matches[0].split()))
        if len(think_matches) >= 2:
            local_lengths.append(len(think_matches[1].split()))

    if fail_on_missing_bbox and issues["missing_bbox"] > 0:
        raise ValueError(f"Found {issues['missing_bbox']} records without bbox in {data_path}")

    if expected_variant is not None:
        allowed_variants = {expected_variant, f"{expected_variant}_nolvr"}
        if expected_variant == "global_only":
            allowed_variants.add("global_only_paperfmt")
        unexpected = {
            key: value
            for key, value in variant_counter.items()
            if key not in allowed_variants and value > 0
        }
        if unexpected:
            raise ValueError(
                f"Expected variant={expected_variant}, but found mixed variants: {unexpected}"
            )

    summary = {
        "records": len(data),
        "unique_images": len(unique_images),
        "label_counts": dict(label_counter),
        "question_types": dict(qtype_counter),
        "variants": dict(variant_counter),
        "issues": dict(issues),
        "avg_global_words": round(sum(global_lengths) / len(global_lengths), 2) if global_lengths else 0.0,
        "avg_local_words": round(sum(local_lengths) / len(local_lengths), 2) if local_lengths else 0.0,
    }
    return summary


def infer_variant_from_path(data_path: str) -> str | None:
    lower = os.path.basename(data_path).lower()
    if "global_and_local" in lower:
        return "global_and_local"
    if "global_only" in lower:
        return "global_only"
    return None


def train():
    global local_rank

    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    expected_variant = infer_variant_from_path(data_args.data_path)
    summary = validate_generated_sft_json(
        data_path=data_args.data_path,
        expected_variant=expected_variant,
        fail_on_missing_bbox=True,
    )
    rank0_print("Validated generated global-first SFT data:")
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
                prefix=f"warmed_{model_args.lvr_head_type}" + "-",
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
    # LVR-7B's config was written by transformers 4.54.1, which nests a `text_config`
    # dict. The version in this container treats that as a decoder config and calls
    # .to_dict() on it -> AttributeError on a plain dict. Its contents duplicate the
    # top level, so dropping it is safe. (3B checkpoints have no text_config.)
    if isinstance(getattr(config, "text_config", None), dict):
        delattr(config, "text_config")
    config.latent_end_token = model_args.latent_end_token
    config.lvr_head = model_args.lvr_head
    config.lvr_head_type = model_args.lvr_head_type

    # The gate used to be a substring test on the model PATH ("Qwen2.5" in model_id),
    # which rejects the official LVR-7B checkpoint purely because its directory is
    # named LVR-7B. Trust the config instead: model_type is qwen2_5_vl and the
    # architecture is QwenWithLVR, i.e. exactly what this script builds.
    _is_qwen25_vl = (
        getattr(config, "model_type", "") == "qwen2_5_vl"
        or "QwenWithLVR" in (getattr(config, "architectures", None) or [])
        or "Qwen2.5" in model_args.model_id
    )
    if _is_qwen25_vl:
        replace_qwen2_5_with_mixed_modality_forward_lvr(
            coconut=model_args.coconut,
            lvr_head=model_args.lvr_head,
            mode_switch_loss=training_args.mode_switch_loss,
            latent_end_token=model_args.latent_end_token,
        )

        model = QwenWithLVR.from_pretrained(
            model_pth,
            config=config,
            torch_dtype=compute_dtype,
            attn_implementation="flash_attention_2"
            if not training_args.disable_flash_attn2
            else "sdpa",
        )

        if model_args.lvr_head:
            model._init_lvr_head(lvr_head_type=model_args.lvr_head_type)

        if model_args.latent_end_token:
            model._init_lvr_latent_end_emb()

        if model_args.lvr_pos_embed:
            model._init_lvr_pos_embed(n_freq=model_args.lvr_pos_n_freq)
            model.config.loss_mode_switch_fct = training_args.loss_mode_switch_fct

        replace_qwen_2_5_vl_patch_emb()
    else:
        raise ValueError("Unsupported model type. Only Qwen2.5-VL based models are supported.")

    model.config.use_cache = False
    configure_llm(model, training_args)
    configure_vision_tower(model, training_args, compute_dtype, training_args.device)

    if training_args.gradient_checkpointing:
        model.enable_input_require_grads()
        training_args.gradient_checkpointing_kwargs = {"use_reentrant": True}

    processor = AutoProcessor.from_pretrained(
        model_args.model_id,
        min_pixels=data_args.image_min_pixels,
        max_pixels=data_args.image_max_pixels,
    )

    processor.tokenizer.add_tokens("<|lvr_start|>", special_tokens=True)
    processor.tokenizer.add_tokens("<|lvr|>", special_tokens=True)
    processor.tokenizer.add_tokens("<|lvr_latent_end|>", special_tokens=True)
    processor.tokenizer.add_tokens("<|lvr_end|>", special_tokens=True)

    model.config.lvr_id = processor.tokenizer.convert_tokens_to_ids("<|lvr|>")
    model.config.lvr_latent_end_id = processor.tokenizer.convert_tokens_to_ids("<|lvr_latent_end|>")
    model.config.lvr_start_id = processor.tokenizer.convert_tokens_to_ids("<|lvr_start|>")
    model.config.lvr_end_id = processor.tokenizer.convert_tokens_to_ids("<|lvr_end|>")

    if model.config.vocab_size < len(processor.tokenizer):
        model.resize_token_embeddings(len(processor.tokenizer))

    model.config.loss_lvr_fct = training_args.loss_lvr_fct

    if training_args.enable_data_packing:
        training_args.per_device_train_batch_size = 1
        if model_args.max_lvr_tokens is not None:
            data_module, total_data_len = make_packed_supervised_data_module_lvr_fixedToken(
                model_id=model_args.model_id,
                processor=processor,
                max_lvr_tokens=model_args.max_lvr_tokens,
                data_args=data_args,
                training_args=training_args,
                latent_end_token=model_args.latent_end_token,
            )
        else:
            data_module, total_data_len = make_packed_supervised_data_module_lvr(
                model_id=model_args.model_id,
                processor=processor,
                data_args=data_args,
                training_args=training_args,
                latent_end_token=model_args.latent_end_token,
            )
        if not training_args.max_steps:
            training_args.max_steps = total_data_len // (
                training_args.gradient_accumulation_steps
                * training_args.world_size
                * training_args.per_device_train_batch_size
            )
        replace_train_dataloader()
    else:
        data_module = make_supervised_data_module_lvr(
            model_id=model_args.model_id,
            processor=processor,
            data_args=data_args,
            latent_end_token=model_args.latent_end_token,
        )

    trainer = QwenLVRSFTTrainer(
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
