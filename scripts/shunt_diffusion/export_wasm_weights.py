#!/usr/bin/env python3
"""Export pruned Stack B (ContextualShuntDiffuser, 1.65M) for R2 + WASM & verify parity.

Strips dead ``reg_*`` register parameters (~149,760 params proven redundant/harmful in
Iter 3 leave-one-out), packs raw weights into R2-ready binary blobs:
  - ``shunt_iter3_pruned_fp32.bin`` (+ .gz)
  - ``shunt_iter3_pruned_fp16.bin`` (+ .gz)
  - ``shunt_iter3_pruned_int8.bin`` (+ .gz) [per-output-channel symmetric int8 on 2D matrices]
  - ``manifest.json`` (shapes, offsets, dtypes, scales)

Then verifies numerical logit parity and full 6-language PHM ``chrF++`` / ``TermCons`` /
``OOV Blank F1`` parity across fp32, fp16-dequantized, and int8-dequantized models.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from constrained_translation.shunt_hybrid import (
    ShuntHybridPlanner,
    compute_surface_epistemic_metrics,
    compute_surface_term_consistency,
)
from constrained_translation.macro_speculator import _surface_words
from scripts.constrained_translation.run_hermes_benchmark import (
    DEFAULT_CORPUS_DIR,
    PANEL_LANGUAGES,
    prepare_language_split,
)
from metrics.chrf import chrF_plus_plus
from shunt_diffusion.align import build_book_episode, render_book_drafts
from shunt_diffusion.stage2_infer import _forward_episode, decode_neural_shunt, load_stage2_model

DEFAULT_CHECKPOINT = Path(
    "/home/clear/frontierrnd/slipstream-bench/runs/checkpoints/cumulative_iter3_sfl_ctx.pt"
)
DEFAULT_OUT_DIR = Path(
    "/home/clear/frontierrnd/slipstream-bench/runs/ebible_factory_iter6_wasm"
)
DEFAULT_MANIFEST_ROOT = Path(
    "/home/clear/frontierrnd/slipstream-bench/runs/manifests"
)
DEFAULT_CACHE_DIR = Path(
    "/home/clear/frontierrnd/slipstream-bench/runs/support_cache"
)


def _is_register_param(name: str) -> bool:
    return (
        name.startswith("reg_queries")
        or name.startswith("reg_attn.")
        or name.startswith("reg_norm_q.")
        or name.startswith("reg_norm_kv.")
    )


def _write_gzip(src: Path) -> int:
    gz_path = Path(str(src) + ".gz")
    with src.open("rb") as f_in, gzip.open(gz_path, "wb", compresslevel=9) as f_out:
        f_out.write(f_in.read())
    return gz_path.stat().st_size


def pack_weights(
    state_dict: dict[str, torch.Tensor],
    out_dir: Path,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Serialize pruned state_dict to fp32/fp16/int8 blobs and return dequantized dicts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    kept_keys = [k for k in state_dict.keys() if not _is_register_param(k)]
    dropped_keys = [k for k in state_dict.keys() if _is_register_param(k)]

    orig_params = sum(int(v.numel()) for v in state_dict.values())
    pruned_params = sum(int(state_dict[k].numel()) for k in kept_keys)

    fp32_buf = bytearray()
    fp16_buf = bytearray()
    int8_buf = bytearray()
    manifest_tensors: list[dict[str, Any]] = []

    fp16_state = dict(state_dict)
    int8_state = dict(state_dict)

    for k in kept_keys:
        t_fp32 = state_dict[k].detach().cpu().to(torch.float32).contiguous()
        arr32 = t_fp32.numpy()
        arr16 = arr32.astype(np.float16)

        fp32_off = len(fp32_buf)
        fp32_buf.extend(arr32.tobytes(order="C"))
        fp16_off = len(fp16_buf)
        fp16_buf.extend(arr16.tobytes(order="C"))

        fp16_state[k] = torch.from_numpy(arr16.astype(np.float32))

        entry: dict[str, Any] = {
            "name": k,
            "shape": list(arr32.shape),
            "numel": int(arr32.size),
            "fp32_offset": fp32_off,
            "fp32_bytes": int(arr32.nbytes),
            "fp16_offset": fp16_off,
            "fp16_bytes": int(arr16.nbytes),
        }

        if arr32.ndim == 2 and arr32.shape[0] >= 8 and arr32.shape[1] >= 8:
            max_abs = np.max(np.abs(arr32), axis=1)
            scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0 / 127.0).astype(np.float16)
            scales_32 = scales.astype(np.float32)[:, None]
            q = np.clip(np.round(arr32 / scales_32), -127, 127).astype(np.int8)
            deq = q.astype(np.float32) * scales_32
            int8_state[k] = torch.from_numpy(deq)

            q_off = len(int8_buf)
            int8_buf.extend(q.tobytes(order="C"))
            s_off = len(int8_buf)
            int8_buf.extend(scales.tobytes(order="C"))
            entry["int8_dtype"] = "qint8_per_row"
            entry["int8_offset"] = q_off
            entry["int8_bytes"] = int(q.nbytes)
            entry["int8_scale_offset"] = s_off
            entry["int8_scale_bytes"] = int(scales.nbytes)
        else:
            int8_state[k] = torch.from_numpy(arr16.astype(np.float32))
            off16 = len(int8_buf)
            int8_buf.extend(arr16.tobytes(order="C"))
            entry["int8_dtype"] = "fp16"
            entry["int8_offset"] = off16
            entry["int8_bytes"] = int(arr16.nbytes)

        manifest_tensors.append(entry)

    p_fp32 = out_dir / "shunt_iter3_pruned_fp32.bin"
    p_fp16 = out_dir / "shunt_iter3_pruned_fp16.bin"
    p_int8 = out_dir / "shunt_iter3_pruned_int8.bin"
    p_fp32.write_bytes(bytes(fp32_buf))
    p_fp16.write_bytes(bytes(fp16_buf))
    p_int8.write_bytes(bytes(int8_buf))

    gz32 = _write_gzip(p_fp32)
    gz16 = _write_gzip(p_fp16)
    gz8 = _write_gzip(p_int8)

    sizes = {
        "orig_params": orig_params,
        "pruned_params": pruned_params,
        "dropped_register_params": orig_params - pruned_params,
        "dropped_keys": dropped_keys,
        "fp32_bytes": p_fp32.stat().st_size,
        "fp32_gz_bytes": gz32,
        "fp16_bytes": p_fp16.stat().st_size,
        "fp16_gz_bytes": gz16,
        "int8_bytes": p_int8.stat().st_size,
        "int8_gz_bytes": gz8,
    }
    manifest = {
        "format": "shunt_wasm_pack_v1",
        "arch": "contextual_pruned_reg",
        "sizes": sizes,
        "tensors": manifest_tensors,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return sizes, fp16_state, int8_state


def main() -> None:
    parser = argparse.ArgumentParser(description="Export pruned Stack B WASM/R2 pack & verify parity")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--manifest-root", type=Path, default=DEFAULT_MANIFEST_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model_fp32 = load_stage2_model(str(args.checkpoint), dev)
    sd_fp32 = {k: v.detach().cpu().clone() for k, v in model_fp32.state_dict().items()}

    sizes, sd_fp16, sd_int8 = pack_weights(sd_fp32, args.out_dir)
    print(
        f"[WASM Export] orig={sizes['orig_params']:,} -> pruned={sizes['pruned_params']:,} "
        f"| fp32={sizes['fp32_bytes']/1048576:.2f} MiB (gz {sizes['fp32_gz_bytes']/1048576:.2f}) "
        f"| fp16={sizes['fp16_bytes']/1048576:.2f} MiB (gz {sizes['fp16_gz_bytes']/1048576:.2f}) "
        f"| int8={sizes['int8_bytes']/1048576:.2f} MiB (gz {sizes['int8_gz_bytes']/1048576:.2f})",
        flush=True,
    )

    # Build roundtripped models in memory
    model_fp16 = load_stage2_model(str(args.checkpoint), dev)
    model_fp16.load_state_dict(sd_fp16)
    model_int8 = load_stage2_model(str(args.checkpoint), dev)
    model_int8.load_state_dict(sd_int8)

    planner = ShuntHybridPlanner(
        checkpoint_path=str(args.checkpoint),
        device=str(dev),
        tok_mode="sfl_skippheme",
        ablate_register=True,
        ablate_rel_bias=True,
        support_cache_dir=str(args.cache_dir),
    )

    per_lang: dict[str, dict[str, Any]] = {}
    max_prob_diffs_16: list[float] = []
    max_prob_diffs_8: list[float] = []

    for lang in PANEL_LANGUAGES:
        split = prepare_language_split(lang, args.corpus_dir, args.manifest_root, 25)
        items = split["items"]
        vrefs = [it["item_id"] for it in items]
        srcs = [it["source_text"] for it in items]
        refs = [it["target_text"] for it in items]
        sup_src = Path(split["support_src_path"]).read_text(encoding="utf-8").splitlines()
        sup_tgt = Path(split["support_tgt_path"]).read_text(encoding="utf-8").splitlines()
        sup_vocab = {w for ln in sup_tgt for w in _surface_words(ln)}

        _, sup = planner.plan_book(
            book=f"WASM_{lang}",
            vrefs=vrefs,
            src_texts=srcs,
            support_src=sup_src,
            support_tgt=sup_tgt,
        )
        ep = build_book_episode(
            book="PHM",
            vrefs=vrefs,
            src_texts=srcs,
            tgt_texts=list(srcs),
            support=sup,
            use_gold_lengths=False,
        )

        # Compare single-step forward prob difference at state=-1
        v_c, l_c = ep.static_feats.shape[:2]
        st0 = np.full((v_c, l_c), -1, dtype=np.int64)
        cf0 = np.zeros((v_c, l_c), dtype=np.float32)
        sl0 = np.zeros((v_c, l_c), dtype=np.float32)
        p32, b32, _ = _forward_episode(model_fp32, sup, ep, st0, cf0, sl0, 1.0, dev, True, False, True, True)
        p16, b16, _ = _forward_episode(model_fp16, sup, ep, st0, cf0, sl0, 1.0, dev, True, False, True, True)
        p8, b8, _ = _forward_episode(model_int8, sup, ep, st0, cf0, sl0, 1.0, dev, True, False, True, True)
        max_prob_diffs_16.append(float(np.max(np.abs(p32 - p16))))
        max_prob_diffs_8.append(float(np.max(np.abs(p32 - p8))))

        lang_res: dict[str, Any] = {
            "max_prob_diff_fp16": round(max_prob_diffs_16[-1], 6),
            "max_prob_diff_int8": round(max_prob_diffs_8[-1], 6),
        }
        for label, mdl in (("fp32", model_fp32), ("fp16", model_fp16), ("int8", model_int8)):
            res = decode_neural_shunt(
                mdl,
                sup,
                ep,
                device=dev,
                num_rounds=6,
                ablate_register=True,
                ablate_rel_bias=True,
            )
            clean, annot = render_book_drafts(ep, res.state)
            chrf = float(np.mean([chrF_plus_plus(h, r) for h, r in zip(clean, refs)]))
            tc = compute_surface_term_consistency(srcs, clean, sup, min_verses=2)
            epm = compute_surface_epistemic_metrics(srcs, annot, refs, sup, support_surface_vocab=sup_vocab)
            lang_res[label] = {
                "chrf_pp": round(chrf, 3),
                "term_cons": round(tc, 4),
                "oov_blank_f1": epm["oov_blank_f1"],
            }
        per_lang[lang] = lang_res
        print(
            f"[Parity][{lang}] fp32={lang_res['fp32']['chrf_pp']:.2f} "
            f"fp16={lang_res['fp16']['chrf_pp']:.2f} (dProb={lang_res['max_prob_diff_fp16']:.2e}) "
            f"int8={lang_res['int8']['chrf_pp']:.2f} (dProb={lang_res['max_prob_diff_int8']:.2e})",
            flush=True,
        )

    macro = {}
    for label in ("fp32", "fp16", "int8"):
        macro[label] = {
            "macro_chrf_pp": round(float(np.mean([per_lang[l][label]["chrf_pp"] for l in PANEL_LANGUAGES])), 4),
            "macro_term_cons": round(float(np.mean([per_lang[l][label]["term_cons"] for l in PANEL_LANGUAGES])), 4),
            "macro_oov_blank_f1": round(float(np.mean([per_lang[l][label]["oov_blank_f1"] for l in PANEL_LANGUAGES])), 4),
        }
    macro["max_prob_diff_fp16"] = round(max(max_prob_diffs_16), 6)
    macro["max_prob_diff_int8"] = round(max(max_prob_diffs_8), 6)

    out_json = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "sizes": sizes,
        "macro_parity": macro,
        "per_lang": per_lang,
    }
    parity_path = args.out_dir / "wasm_export_parity.json"
    parity_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\n[WASM Parity Summary] fp32={macro['fp32']['macro_chrf_pp']:.2f} | fp16={macro['fp16']['macro_chrf_pp']:.2f} | int8={macro['int8']['macro_chrf_pp']:.2f}")
    print(f"Saved: {parity_path}")


if __name__ == "__main__":
    main()
