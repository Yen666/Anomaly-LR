import argparse
import gc
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import torch
from tqdm import tqdm
from transformers import AutoConfig, AutoProcessor

from qwen_vl_utils import process_vision_info

from src.constants import LVR_END_TOKEN, LVR_LATENT_END_TOKEN, LVR_START_TOKEN, LVR_TOKEN
from src.model.qwen_lvr_model import QwenWithLVR
from src.train.monkey_patch_forward_lvr import replace_qwen2_5_with_mixed_modality_forward_lvr


MMAD_INSTRUCTION = (
    "Answer using the most appropriate option content from the given choices."
)

MMAD_FORMAT_ALIGNED_INSTRUCTION = (
    "Return the answer in exactly the specified tag format."
)


def normalize_answer(response_text: str, options: Optional[Dict[str, str]] = None) -> str:
    text = response_text.strip()
    matches = re.findall(r"<answer>(.*?)</answer>", text, flags=re.IGNORECASE | re.DOTALL)
    if matches:
        text = matches[-1].strip()

    if not options:
        return text

    upper = text.upper().strip().strip(".")
    lower = text.lower().strip().strip(".")

    # Match the option CONTENT before any single-letter heuristic: the model
    # usually answers with the full option text ("A tea leaf"), and a leading
    # "A"/"An" would otherwise be mistaken for option A.
    for key, value in options.items():
        if lower == value.strip().strip(".").lower():
            return key

    letter_match = re.search(r"(?:Answer\s*:\s*)?([A-Z])(?:[\.\s]|$)", text)
    if letter_match and letter_match.group(1) in options and len(lower) <= 2:
        return letter_match.group(1)

    if upper in options:
        return upper

    explicit_letter = re.search(r"answer\s*[:：]\s*([A-Za-z])\b", text, flags=re.IGNORECASE)
    if explicit_letter and explicit_letter.group(1).upper() in options:
        return explicit_letter.group(1).upper()

    # Longest option first so a short option cannot shadow a longer superstring.
    for key, value in sorted(options.items(), key=lambda kv: -len(kv[1])):
        option_text = value.strip().strip(".").lower()
        if option_text and (lower in option_text or option_text in lower):
            return key

    if upper and upper[0] in options and len(lower) <= 2:
        return upper[0]

    yes_no_matches = re.findall(r"\b(yes|no)\b", text, flags=re.IGNORECASE)
    if yes_no_matches:
        final_yes_no = yes_no_matches[-1].lower()
        for key, value in options.items():
            option_text = value.strip().strip(".").lower()
            if option_text == final_yes_no:
                return key

    return text


def ensure_lvr_config_defaults(config: AutoConfig) -> AutoConfig:
    defaults = {
        "coconut": True,
        "lvr_head": False,
        "lvr_head_type": "simple",
        "latent_end_token": False,
        "loss_lvr_fct": "mse",
        "loss_mode_switch_fct": "mse",
    }
    for key, value in defaults.items():
        if not hasattr(config, key):
            setattr(config, key, value)

    # The official LVR-7B config was written by transformers 4.54.1, which nests a
    # `text_config` dict. The version in this container treats that as a decoder
    # config and calls .to_dict() on it -> AttributeError on a plain dict. Its
    # contents duplicate the top level, so dropping it is safe. (The 3B checkpoints
    # were saved by an older transformers and have no text_config.)
    if isinstance(getattr(config, "text_config", None), dict):
        delattr(config, "text_config")
    return config


def sync_lvr_token_ids(config: AutoConfig, processor: AutoProcessor) -> AutoConfig:
    tokenizer = processor.tokenizer

    def _safe_token_id(token: str) -> int:
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is None:
            return -1
        if isinstance(token_id, list):
            return token_id[0] if token_id else -1
        return int(token_id)

    config.lvr_id = _safe_token_id(LVR_TOKEN)
    config.lvr_latent_end_id = _safe_token_id(LVR_LATENT_END_TOKEN)
    config.lvr_start_id = _safe_token_id(LVR_START_TOKEN)
    config.lvr_end_id = _safe_token_id(LVR_END_TOKEN)
    return config


def load_model_and_processor(
    model_path: str,
    disable_flash_attn2: bool = False,
    image_min_pixels: Optional[int] = None,
    image_max_pixels: Optional[int] = None,
):
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    config = ensure_lvr_config_defaults(config)

    replace_qwen2_5_with_mixed_modality_forward_lvr(
        inference_mode=True,
        lvr_head=config.lvr_head,
    )

    model = QwenWithLVR.from_pretrained(
        model_path,
        config=config,
        trust_remote_code=True,
        torch_dtype="auto",
        attn_implementation="sdpa" if disable_flash_attn2 else "flash_attention_2",
        device_map="auto",
    )
    processor_kwargs = {}
    if image_min_pixels is not None:
        processor_kwargs["min_pixels"] = image_min_pixels
    if image_max_pixels is not None:
        processor_kwargs["max_pixels"] = image_max_pixels
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True, **processor_kwargs)
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"
    model.config = sync_lvr_token_ids(model.config, processor)
    model.eval()
    return model, processor


def build_question_text(
    question: str,
    options: Optional[Dict[str, str]],
    format_aligned: bool = False,
    no_extra_prompt: bool = False,
) -> str:
    lines = [question]
    if options:
        lines.append("Options:")
        for key, value in options.items():
            lines.append(f"{key}: {value}")
    if no_extra_prompt:
        return "\n".join(lines)
    if format_aligned:
        lines.extend(
            [
                "Return exactly this format:",
                "<think>",
                "[global reasoning]",
                "</think>",
                "<lvr>",
                "<think>",
                "[local reasoning]",
                "</think>",
                "<answer>[final answer]</answer>",
                "",
                "The final answer must be either:",
                "<answer>Yes.</answer>",
                "or",
                "<answer>No.</answer>",
            ]
        )
    else:
        lines.append("Answer with only the final answer content or option letter.")
    return "\n".join(lines)


def get_yes_no_token_ids(processor):
    """Token ids for the first token of a Yes/No answer, with and without a
    leading space (the tokenizer emits different ids for the two)."""
    yes_ids, no_ids = set(), set()
    for s_ in ["Yes", "yes", "YES", " Yes", " yes"]:
        ids = processor.tokenizer.encode(s_, add_special_tokens=False)
        if ids:
            yes_ids.add(ids[0])
    for s_ in ["No", "no", "NO", " No", " no"]:
        ids = processor.tokenizer.encode(s_, add_special_tokens=False)
        if ids:
            no_ids.add(ids[0])
    return sorted(yes_ids), sorted(no_ids)


def _p_yes_from_scores(scores, seq_ids, b, yes_ids, no_ids, eps=1e-9):
    """P(Yes) at the position where the model actually emitted its Yes/No token.

    Returns None when that position cannot be located. IMPORTANT: do NOT fall back
    to a hard 1.0/0.0 (eval_auroc_A_mmad.py does, which collapsed the score
    distribution to two values and made its AUROC meaningless).
    """
    allyn = set(yes_ids) | set(no_ids)
    pos = next((i for i, t in enumerate(seq_ids) if int(t) in allyn), None)
    if pos is None or pos >= len(scores):
        return None
    lg = scores[pos][b].float()
    y = max(float(lg[i]) for i in yes_ids)
    n = max(float(lg[i]) for i in no_ids)
    m = max(y, n)
    ey, en = math.exp(y - m), math.exp(n - m)
    # The softmax saturates to exactly 1.0 for a fine-tuned model (the Yes/No margin
    # is tens of nats), which destroys the ranking AUROC needs. Keep the raw margin
    # as the actual score; it is unbounded and order-equivalent to the probability.
    return {"p_yes": ey / (ey + en + eps), "margin": y - n}


FS_PREFIX = ("Following is/are {n} image of normal sample, which can be used as a "
             "template to compare the image being queried.")


def create_messages(
    image_path: str,
    question: str,
    options: Optional[Dict[str, str]],
    format_aligned: bool = False,
    no_extra_prompt: bool = False,
    image_min_pixels: Optional[int] = None,
    image_max_pixels: Optional[int] = None,
    template_paths: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    content: List[Dict[str, Any]] = []
    if not no_extra_prompt:
        content.append(
            {
                "type": "text",
                "text": MMAD_FORMAT_ALIGNED_INSTRUCTION if format_aligned else MMAD_INSTRUCTION,
            }
        )
    def _img(path: str) -> Dict[str, Any]:
        e: Dict[str, Any] = {"type": "image", "image": path}
        if image_min_pixels is not None:
            e["min_pixels"] = image_min_pixels
        if image_max_pixels is not None:
            e["max_pixels"] = image_max_pixels
        return e

    # 1-shot: normal reference image(s) BEFORE the query image, matching MMAD's
    # official few_shot default and run_mmad_iadr1.py's ordering.
    if template_paths:
        content.append({"type": "text", "text": FS_PREFIX.format(n=len(template_paths))})
        content.extend(_img(t) for t in template_paths)

    image_entry: Dict[str, Any] = _img(image_path)
    content.extend(
        [
            image_entry,
            {
                "type": "text",
                "text": build_question_text(
                    question,
                    options,
                    format_aligned=format_aligned,
                    no_extra_prompt=no_extra_prompt,
                ),
            },
        ]
    )
    return [
        {
            "role": "user",
            "content": content,
        }
    ]


def run_batch_inference(
    model,
    processor,
    image_paths: List[str],
    questions: List[str],
    options_list: List[Optional[Dict[str, str]]],
    max_new_tokens: int,
    decoding_strategy: str,
    lvr_steps: int,
    format_aligned: bool,
    no_extra_prompt: bool,
    image_min_pixels: Optional[int] = None,
    image_max_pixels: Optional[int] = None,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
    templates_list: Optional[List[List[str]]] = None,
    score_yes_no: Optional[tuple] = None,
) -> List[str]:
    texts: List[str] = []
    image_inputs_all: List[Any] = []
    video_inputs_all: List[Any] = []

    if templates_list is None:
        templates_list = [None] * len(image_paths)
    for image_path, question, options, tpls in zip(image_paths, questions, options_list, templates_list):
        messages = create_messages(
            image_path,
            question,
            options,
            template_paths=tpls,
            format_aligned=format_aligned,
            no_extra_prompt=no_extra_prompt,
            image_min_pixels=image_min_pixels,
            image_max_pixels=image_max_pixels,
        )
        texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        image_inputs, video_inputs = process_vision_info(messages)
        if image_inputs:
            image_inputs_all.extend(image_inputs)
        if video_inputs:
            video_inputs_all.extend(video_inputs)

    inputs = processor(
        text=texts,
        images=image_inputs_all if image_inputs_all else None,
        videos=video_inputs_all if video_inputs_all else None,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to("cuda")

    generated_ids = None
    generated_ids_trimmed = None
    try:
        with torch.no_grad():
            gen_kwargs = dict(
                max_new_tokens=max_new_tokens,
                decoding_strategy=decoding_strategy,
                lvr_steps=[lvr_steps] * len(texts),
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )
            if score_yes_no is not None:
                gen_kwargs.update(output_scores=True, return_dict_in_generate=True)
            generated_ids = model.generate(**inputs, **gen_kwargs)
            if score_yes_no is not None:
                gen_out = generated_ids
                generated_ids = gen_out.sequences
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        if score_yes_no is not None:
            yes_ids, no_ids = score_yes_no
            p_yes = [
                _p_yes_from_scores(gen_out.scores, trimmed.tolist(), b, yes_ids, no_ids)
                for b, trimmed in enumerate(generated_ids_trimmed)
            ]
            p_yes = [None if d is None else d for d in p_yes]
            return output_text, p_yes
        return output_text
    finally:
        del inputs
        if generated_ids is not None:
            del generated_ids
        if generated_ids_trimmed is not None:
            del generated_ids_trimmed
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_excluded_image_keys(exclude_manifest: Optional[Path]) -> Set[str]:
    if exclude_manifest is None:
        return set()
    manifest = json.load(exclude_manifest.open())
    return {record["key"] for record in manifest if isinstance(record, dict) and "key" in record}


def load_train_image_keys(train_json: Optional[Path]) -> Set[str]:
    """Mirror run_mmad_sft_pred.py's holdout exclusion so the LVR eval uses the
    EXACT same held-out split as the plain-SFT eval (source_key + image fields)."""
    if train_json is None:
        return set()
    data = json.load(Path(train_json).open())
    keys: Set[str] = set()
    for r in data:
        sk = r.get("source_key")
        if sk:
            keys.add(sk)
        img = r.get("image")
        if isinstance(img, list):
            keys.update(img)
        elif isinstance(img, str):
            keys.add(img)
    return keys


def load_mmad_holdout_examples(
    mmad_json_path: Path,
    image_root: Path,
    excluded_image_keys: Set[str],
    categories: Optional[List[str]] = None,
    question_types: Optional[Set[str]] = None,
    max_samples: Optional[int] = None,
    few_shot: int = 0,
    template_mode: str = "similar",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    data = json.load(mmad_json_path.open())
    examples: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    counters = defaultdict(int)

    for image_key, item in data.items():
        if image_key in excluded_image_keys:
            counters["excluded_train_images"] += 1
            continue

        category = image_key.split("/")[1] if "/" in image_key else "unknown"
        if categories and category not in categories:
            counters["filtered_by_category"] += 1
            continue

        resolved_image = image_root / image_key
        if not resolved_image.exists():
            counters["missing_image"] += 1
            skipped.append(
                {
                    "image": image_key,
                    "reason": "missing_image",
                    "resolved_image": str(resolved_image),
                }
            )
            continue

        template_paths: List[str] = []
        if few_shot > 0:
            key = "similar_templates" if template_mode == "similar" else "random_templates"
            for rel in (item.get(key) or [])[:few_shot]:
                tp = image_root / rel
                if tp.exists():
                    template_paths.append(str(tp))
            if not template_paths:
                counters["missing_template"] += 1

        conversation = item.get("conversation", [])
        for turn_idx, turn in enumerate(conversation):
            qtype = turn.get("type", "unknown")
            if question_types and qtype not in question_types:
                counters["filtered_by_qtype"] += 1
                continue

            examples.append(
                {
                    "image": image_key,
                    "resolved_image": str(resolved_image),
                    "dataset_name": image_key.split("/")[0] if "/" in image_key else "unknown",
                    "category": category,
                    "turn_index": turn_idx,
                    "question_type": qtype,
                    "question": turn["Question"],
                    "options": turn.get("Options"),
                    "correct_answer": turn["Answer"],
                    "templates": template_paths,
                }
            )
            counters["kept_questions"] += 1

            if max_samples is not None and len(examples) >= max_samples:
                return examples[:max_samples], skipped, counters

    return examples, skipped, counters


def evaluate_mmad_holdout(
    model,
    processor,
    model_path: str,
    mmad_json_path: Path,
    image_root: Path,
    exclude_manifest: Optional[Path],
    output_dir: Path,
    max_new_tokens: int,
    decoding_strategy: str,
    lvr_steps: int,
    batch_size: int,
    categories: Optional[List[str]],
    question_types: Optional[Set[str]],
    max_samples: Optional[int],
    format_aligned: bool,
    no_extra_prompt: bool,
    exclude_train_json: Optional[Path] = None,
    num_shards: int = 1,
    shard_id: int = 0,
    image_min_pixels: Optional[int] = None,
    image_max_pixels: Optional[int] = None,
    sort_by_size: bool = True,
    few_shot: int = 0,
    template_mode: str = "similar",
    score_yes_no: bool = False,
):
    excluded_image_keys = load_excluded_image_keys(exclude_manifest)
    excluded_image_keys |= load_train_image_keys(exclude_train_json)
    examples, skipped, counters = load_mmad_holdout_examples(
        mmad_json_path=mmad_json_path,
        image_root=image_root,
        excluded_image_keys=excluded_image_keys,
        categories=categories,
        question_types=question_types,
        max_samples=max_samples,
        few_shot=few_shot,
        template_mode=template_mode,
    )

    # Deterministic order, then a fixed-seed shuffle so big/slow images are spread
    # evenly across shards (same scheme as run_mmad_sft_pred.py's full eval).
    examples.sort(key=lambda e: (e["image"], e["question_type"], e["question"]))
    if num_shards > 1:
        import random
        random.Random(12345).shuffle(examples)
        examples = examples[shard_id::num_shards]
        print(f"shard {shard_id}/{num_shards}: evaluating {len(examples)} questions (holdout)")

    # Within this shard, group similar-sized inputs into the same batch so we do not
    # pad every batch out to its largest image. Image byte size proxies the vision
    # token count, which dominates sequence length for Qwen-VL. This must happen
    # AFTER sharding, so the cross-shard load balancing above is preserved; results
    # are restored to the pre-sort order before saving.
    if sort_by_size and len(examples) > batch_size:
        for i, ex in enumerate(examples):
            ex["_orig_idx"] = i
            try:
                ex["_size"] = os.path.getsize(ex["resolved_image"])
            except OSError:
                ex["_size"] = 0
        examples.sort(key=lambda e: e["_size"])
        print(f"length-bucketed {len(examples)} examples by image size "
              f"({examples[0]['_size'] / 1024:.0f}KB .. {examples[-1]['_size'] / 1024:.0f}KB)")

    results: List[Dict[str, Any]] = []
    total_questions = 0
    correct_questions = 0

    yn_ids = get_yes_no_token_ids(processor) if score_yes_no else None

    for start in tqdm(range(0, len(examples), batch_size), desc="MMAD holdout"):
        batch = examples[start : start + batch_size]
        raw_responses = run_batch_inference(
            model=model,
            processor=processor,
            image_paths=[example["resolved_image"] for example in batch],
            questions=[example["question"] for example in batch],
            options_list=[example["options"] for example in batch],
            max_new_tokens=max_new_tokens,
            decoding_strategy=decoding_strategy,
            lvr_steps=lvr_steps,
            format_aligned=format_aligned,
            no_extra_prompt=no_extra_prompt,
            image_min_pixels=image_min_pixels,
            image_max_pixels=image_max_pixels,
            templates_list=[example.get("templates") for example in batch],
            score_yes_no=yn_ids,
        )
        if yn_ids is not None:
            raw_responses, p_yes_batch = raw_responses
        else:
            p_yes_batch = [None] * len(batch)

        for example, raw_response, p_yes in zip(batch, raw_responses, p_yes_batch):
            pred_answer = normalize_answer(raw_response, example["options"])
            is_correct = pred_answer == example["correct_answer"]

            results.append(
                {
                    "p_yes": None if p_yes is None else p_yes["p_yes"],
                    "yes_minus_no": None if p_yes is None else p_yes["margin"],
                    "image": example["image"],
                    "resolved_image": example["resolved_image"],
                    "dataset_name": example["dataset_name"],
                    "category": example["category"],
                    "turn_index": example["turn_index"],
                    "question_type": example["question_type"],
                    "question": example["question"],
                    "options": example["options"],
                    "correct_answer": example["correct_answer"],
                    "model_answer": pred_answer,
                    "raw_response": raw_response,
                    "is_correct": is_correct,
                    "_orig_idx": example.get("_orig_idx"),
                }
            )

            total_questions += 1
            correct_questions += int(is_correct)

    # Undo the length-bucketing permutation so saved results keep the original
    # order (downstream merge/analysis scripts index positionally).
    if sort_by_size and results and results[0].get("_orig_idx") is not None:
        results.sort(key=lambda r: r["_orig_idx"])
    for r in results:
        r.pop("_orig_idx", None)

    by_question_type: Dict[str, Dict[str, Any]] = {}
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in results:
        grouped[r["question_type"]].append(r)

    for qtype, items in grouped.items():
        total = len(items)
        correct = sum(int(x["is_correct"]) for x in items)
        by_question_type[qtype] = {
            "total_questions": total,
            "correct_questions": correct,
            "accuracy": correct / total if total else 0.0,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = output_dir / "mmad_holdout_answers_zero_shot.json"
    summary_path = output_dir / "mmad_holdout_summary_zero_shot.json"
    skipped_path = output_dir / "mmad_holdout_skipped_zero_shot.json"

    detail = {
        "model_path": model_path,
        "mmad_json_path": str(mmad_json_path),
        "image_root": str(image_root),
        "few_shot": few_shot,
        "template_mode": template_mode,
        "exclude_manifest": str(exclude_manifest) if exclude_manifest else None,
        "excluded_train_images": len(excluded_image_keys),
        "decoding_strategy": decoding_strategy,
        "lvr_steps": lvr_steps,
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "format_aligned": format_aligned,
        "categories": categories,
        "question_types": sorted(question_types) if question_types else None,
        "max_samples": max_samples,
        "sampling_counters": dict(counters),
        "total_questions": total_questions,
        "correct_questions": correct_questions,
        "accuracy": correct_questions / total_questions if total_questions else 0.0,
        "results": results,
    }
    summary = {
        "model_path": model_path,
        "mmad_json_path": str(mmad_json_path),
        "image_root": str(image_root),
        "few_shot": few_shot,
        "template_mode": template_mode,
        "exclude_manifest": str(exclude_manifest) if exclude_manifest else None,
        "excluded_train_images": len(excluded_image_keys),
        "decoding_strategy": decoding_strategy,
        "lvr_steps": lvr_steps,
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "format_aligned": format_aligned,
        "categories": categories,
        "question_types": sorted(question_types) if question_types else None,
        "max_samples": max_samples,
        "sampling_counters": dict(counters),
        "total_questions": total_questions,
        "correct_questions": correct_questions,
        "accuracy": correct_questions / total_questions if total_questions else 0.0,
        "by_question_type": by_question_type,
        "skipped_count": len(skipped),
    }

    with detail_path.open("w") as f:
        json.dump(detail, f, indent=2, ensure_ascii=False)
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with skipped_path.open("w") as f:
        json.dump(skipped, f, indent=2, ensure_ascii=False)

    print(f"Saved detailed MMAD holdout results to {detail_path}")
    print(f"Saved MMAD holdout summary to {summary_path}")
    print(f"Saved skipped MMAD holdout entries to {skipped_path}")
    print(
        f"MMAD holdout zero-shot: {correct_questions}/{total_questions} "
        f"({(correct_questions / total_questions) if total_questions else 0.0:.4f})"
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        default="/path/to/workspace/lvr_globalfirst_checkpoints_global_and_local_ad_only",
        help="Checkpoint or model path to evaluate.",
    )
    parser.add_argument(
        "--mmad-json",
        default="/path/to/workspace/MMAD/mmad.json",
        help="Path to MMAD json file.",
    )
    parser.add_argument(
        "--image-root",
        default="/path/to/workspace/MMAD",
        help="Root directory for MMAD images.",
    )
    parser.add_argument(
        "--exclude-manifest",
        default=None,
        help="Manifest of training images to exclude (records with a 'key' field). "
        "Prefer --exclude-train-json to match the SFT holdout split.",
    )
    parser.add_argument(
        "--output-dir",
        default="/path/to/workspace/mmad_holdout_zero_shot_results",
        help="Directory to save MMAD holdout inference outputs.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument(
        "--decoding-strategy",
        default="steps",
        choices=["steps", "latent"],
    )
    parser.add_argument("--lvr-steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--disable-flash-attn2", action="store_true")
    parser.add_argument(
        "--format-aligned",
        action="store_true",
        help="Ask the model to answer in the trained global/LVR/local/<answer> format.",
    )
    parser.add_argument(
        "--no-extra-prompt",
        action="store_true",
        help="Use only the MMAD question and options, without any added instruction text.",
    )
    parser.add_argument(
        "--categories",
        nargs="*",
        default=None,
        help="Optional category filter, e.g. bottle cable drink_can.",
    )
    parser.add_argument(
        "--question-types",
        nargs="*",
        default=None,
        help="Optional question type filter, e.g. 'Anomaly Detection' 'Defect Localization'.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on total flattened question count for quick tests.",
    )
    parser.add_argument(
        "--exclude-train-json",
        default=None,
        help="Training json (e.g. mmad_global_only.json) whose images are excluded, "
        "matching run_mmad_sft_pred.py's holdout split for a fair LVR-vs-SFT comparison.",
    )
    parser.add_argument("--num-shards", type=int, default=1,
                        help="Split the holdout example list into this many shards for data-parallel eval.")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--image-min-pixels", type=int, default=None)
    parser.add_argument("--image-max-pixels", type=int, default=None,
                        help="Cap eval image resolution (pixels). Mirror the SFT eval (1280*28*28) for fairness.")
    parser.add_argument("--score-yes-no", action="store_true",
                        help="Record P(Yes) at the emitted Yes/No token as an anomaly "
                             "score, for AUROC / threshold calibration.")
    parser.add_argument("--few-shot", type=int, default=0,
                        help="N normal reference images to prepend. MMAD's official "
                             "evaluator defaults to 1; our 0-shot runs use 0.")
    parser.add_argument("--template-mode", choices=["similar", "random"], default="similar")
    parser.add_argument("--no-sort-by-size", action="store_true",
                        help="Disable within-shard length bucketing (batches then pad to the "
                             "largest image in each batch, which is slower but matches the "
                             "pre-2026-07 eval order exactly).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    model, processor = load_model_and_processor(
        args.model_path,
        disable_flash_attn2=args.disable_flash_attn2,
        image_min_pixels=args.image_min_pixels,
        image_max_pixels=args.image_max_pixels,
    )

    question_types = set(args.question_types) if args.question_types else None

    evaluate_mmad_holdout(
        model=model,
        processor=processor,
        model_path=args.model_path,
        mmad_json_path=Path(args.mmad_json),
        image_root=Path(args.image_root),
        exclude_manifest=Path(args.exclude_manifest) if args.exclude_manifest else None,
        exclude_train_json=Path(args.exclude_train_json) if args.exclude_train_json else None,
        output_dir=Path(args.output_dir),
        max_new_tokens=args.max_new_tokens,
        decoding_strategy=args.decoding_strategy,
        lvr_steps=args.lvr_steps,
        batch_size=args.batch_size,
        categories=args.categories,
        question_types=question_types,
        max_samples=args.max_samples,
        format_aligned=args.format_aligned,
        no_extra_prompt=args.no_extra_prompt,
        num_shards=args.num_shards,
        shard_id=args.shard_id,
        image_min_pixels=args.image_min_pixels,
        image_max_pixels=args.image_max_pixels,
        sort_by_size=not args.no_sort_by_size,
        score_yes_no=args.score_yes_no,
        few_shot=args.few_shot,
        template_mode=args.template_mode,
    )
