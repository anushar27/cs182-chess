"""Write canonical frozen predictions for the prepared composition panel."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import torch

from scripts_v2 import eval_long_study as evaluation
from scripts_v2.score_compositional_long_study import (
    PREPARED,
    evaluation_plan,
    read_json,
    sha256,
    verify_prepared,
    write_json,
)
from chess_icl_v2.models.qwen_model import load_qwen_tokenizer, resolve_qwen_model_path


def predict(
    *,
    plan_path: Path,
    output_path: Path,
    prepared: Path = PREPARED,
    gpu: int = 0,
    model_path: str | None = None,
) -> dict[str, Any]:
    plan = read_json(plan_path)
    verify_prepared(prepared)
    expected_plan = evaluation_plan(prepared, Path(plan["manifest_path"]), int(plan["model_seed"]))
    if plan != expected_plan:
        raise ValueError("Evaluation plan no longer matches the frozen prompt and validation artifacts")
    checkpoint = Path(plan["selected_checkpoint_path"])
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if evaluation.compute_checkpoint_sha256(checkpoint) != plan["selected_checkpoint_sha256"]:
        raise ValueError("Selected checkpoint hash differs from the pinned plan")
    if not torch.cuda.is_available():
        raise RuntimeError("Composition prediction requires canonical CUDA BF16 inference")
    device = evaluation.resolve_device(gpu)
    model_path = resolve_qwen_model_path(model_path)
    tokenizer = evaluation.load_qwen_tokenizer(model_path, local_files_only=True)
    model = evaluation._default_model_loader(
        checkpoint,
        tokenizer=tokenizer,
        model_path=model_path,
        device=device,
        arch=plan["arch"],
    )
    predictor = evaluation.CanonicalQwenPredictor(
        model=model,
        tokenizer=tokenizer,
        model_sha256=plan["selected_checkpoint_sha256"],
        notation="san",
        max_seq_len=32768,
        device=device,
    )

    prompts_path = prepared / "prompts.jsonl.gz"
    with gzip.open(prompts_path, "rt", encoding="utf-8") as handle:
        first = [json.loads(next(handle))["prompt"] for _ in range(3)]
    determinism = predictor.verify_uncached_repeat_determinism(first, tol=1e-5)

    rows: list[dict[str, Any]] = []
    with gzip.open(prompts_path, "rt", encoding="utf-8") as handle:
        for i, line in enumerate(handle, 1):
            prompt = json.loads(line)
            input_ids, attention_mask, token_sha = predictor._encode_prompt_unpadded(prompt["prompt"])
            if token_sha != prompt["input_ids_sha256"] or input_ids.shape[1] != prompt["num_tokens"]:
                raise ValueError(f"Frozen tokenization mismatch for {(prompt['variant'], prompt['root_id'], prompt['k'], prompt['condition'])}")
            with torch.no_grad():
                probabilities = predictor._predict_unpadded(input_ids, attention_mask).tolist()
            rows.append({
                "variant": prompt["variant"],
                "root_id": prompt["root_id"],
                "k": int(prompt["k"]),
                "demo_draw": int(prompt["demo_draw"]),
                "condition": prompt["condition"],
                "input_ids_sha256": token_sha,
                "num_demos_kept": int(prompt["k"]),
                "num_demos_dropped": 0,
                "p_pred": probabilities,
            })
            if i % 1000 == 0:
                print(f"Predicted {i}/{plan['n_prompts']} frozen prompts", flush=True)
    if len(rows) != plan["n_prompts"]:
        raise ValueError(f"Expected {plan['n_prompts']} prompts, found {len(rows)}")
    receipt = {
        "evaluation_plan_sha256": sha256(plan_path),
        "preparation_manifest_sha256": plan["preparation_manifest_sha256"],
        "selected_checkpoint_sha256": plan["selected_checkpoint_sha256"],
        "model_seed": plan["model_seed"],
        "inference_mode": plan["inference_mode"],
        "inference_autocast_dtype": plan["inference_autocast_dtype"],
        "inference_device": predictor.inference_metadata()["inference_device"],
        "determinism_check": determinism,
    }
    payload = {"metadata": receipt, "per_root_predictions": rows}
    write_json(output_path, payload, prepared)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, default=PREPARED)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--model-path", type=str, default=None)
    args = parser.parse_args()
    payload = predict(
        plan_path=args.plan,
        output_path=args.output,
        prepared=args.prepared,
        gpu=args.gpu,
        model_path=args.model_path,
    )
    print(f"Wrote {len(payload['per_root_predictions'])} predictions to {args.output}", flush=True)


if __name__ == "__main__":
    main()
