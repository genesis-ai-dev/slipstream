"""10x unique-data & compute scaling experiment (1x -> 2x -> 5x -> 10x) across 6 unseen families."""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import math
import os
import pickle
import random
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from shunt_diffusion.align import (
    BLANK_IDX,
    CAND_POOL_SIZE,
    BookEpisode,
    LeanSupport,
    SupportModel,
    build_book_episode,
    compute_dynamic_features,
)
from shunt_diffusion.data import (
    HELD_OUT_FAMILIES,
    SOURCE_FILE,
    CorpusMeta,
    VrefIndex,
    build_train_test_split,
    discover_open_corpora,
    extract_book_verses,
    load_corpus_lines,
    load_vref_index,
    sample_support_pairs,
)
from shunt_diffusion.fast_bridge import FastBridgeSession
from shunt_diffusion.metrics import compute_local_metrics
from shunt_diffusion.stage1_nonneural import decode_shunt_nonneural
from shunt_diffusion.stage2_infer import (
    decode_neural_micro_only,
    decode_neural_shunt,
    load_stage2_model,
)
from shunt_diffusion.stage2_model import HierarchicalShuntDiffuser, count_parameters
from shunt_diffusion.stage2_train import (
    EPISODE_BOOKS,
    SUPPORT_EXCL_BOOKS,
    _corrupt_and_mask_episode,
    compute_slot_sup_log,
    compute_true_epistemic_gap,
    get_device,
)

# Worker globals for fast multiprocessing without re-pickling source corpus per task
_W_VREF: Optional[VrefIndex] = None
_W_SRC_LINES: Optional[List[str]] = None


def _init_worker(vref_idx: VrefIndex, src_lines: List[str]) -> None:
    global _W_VREF, _W_SRC_LINES
    _W_VREF = vref_idx
    _W_SRC_LINES = src_lines


@dataclass
class CompactTrainItem:
    lang_iso: str
    family_name: str
    n_support: int
    support: LeanSupport
    episode: BookEpisode


def _select_10x_corpora(
    vref_idx: VrefIndex,
    max_corpora: int = 125,
    ie_cap: int = 55,
    seed: int = 42,
) -> Tuple[List[CorpusMeta], List[CorpusMeta]]:
    """Select up to 125 open-licensed zero-leakage corpora (split into ~117 train + 8 val)."""
    all_open = discover_open_corpora(vref_idx)
    eligible = [c for c in all_open if c.family_name not in HELD_OUT_FAMILIES]

    rng = random.Random(seed)
    # Prefer unique ISO-639-3 codes first, then secondary translations if needed
    by_iso: Dict[str, List[CorpusMeta]] = collections.defaultdict(list)
    for c in eligible:
        by_iso[c.iso].append(c)

    primary: List[CorpusMeta] = []
    secondary: List[CorpusMeta] = []
    for iso in sorted(by_iso.keys()):
        group = list(by_iso[iso])
        rng.shuffle(group)
        primary.append(group[0])
        secondary.extend(group[1:])

    rng.shuffle(primary)
    rng.shuffle(secondary)
    ordered = primary + secondary

    by_family: Dict[str, List[CorpusMeta]] = collections.defaultdict(list)
    selected: List[CorpusMeta] = []
    for c in ordered:
        cap = ie_cap if c.family_name == "Indo-European" else 999
        if len(by_family[c.family_name]) >= cap:
            continue
        by_family[c.family_name].append(c)
        selected.append(c)
        if len(selected) >= max_corpora:
            break

    # Pick 8 diverse validation corpora (distinct ISOs across multiple families)
    val_corpora: List[CorpusMeta] = []
    val_isos: set = set()
    fams_by_size = sorted(by_family.keys(), key=lambda f: -len(by_family[f]))
    for fam in fams_by_size:
        if len(val_corpora) >= 8:
            break
        for c in by_family[fam]:
            if c.iso not in val_isos and len(by_family[fam]) >= 2:
                val_corpora.append(c)
                val_isos.add(c.iso)
                break

    val_fns = {c.filename for c in val_corpora}
    train_corpora = [c for c in selected if c.filename not in val_fns]
    return train_corpora, val_corpora


def _build_chapter_slices(
    vref_idx: VrefIndex,
    block_len: int = 42,
    stride: int = 42,
) -> List[Tuple[str, int, int]]:
    """Return non-overlapping (book, offset, max_verses) blocks across EPISODE_BOOKS."""
    slices: List[Tuple[str, int, int]] = []
    for book in EPISODE_BOOKS:
        n_v = len(vref_idx.book_indices[book])
        if n_v <= block_len + 6:
            slices.append((book, 0, n_v))
        else:
            off = 0
            while off < n_v:
                rem = n_v - off
                if rem < 18 and slices and slices[-1][0] == book:
                    break
                take = min(block_len, rem)
                slices.append((book, off, take))
                off += stride
    return slices


def _process_one_language(
    task: Tuple[CorpusMeta, int, int, List[Tuple[str, int, int]], bool],
) -> List[CompactTrainItem]:
    meta, n_sup, seed, slices, is_val = task
    assert _W_VREF is not None and _W_SRC_LINES is not None
    tgt_lines = load_corpus_lines(meta.path)
    _, s_sup, t_sup = sample_support_pairs(
        _W_VREF,
        _W_SRC_LINES,
        tgt_lines,
        n_support=n_sup,
        exclude_books=SUPPORT_EXCL_BOOKS,
        seed=seed,
    )
    support = SupportModel(s_sup, t_sup, em_iters=5, top_k_ibm=24)
    lean = support.to_lean()

    out: List[CompactTrainItem] = []
    for book, offset, max_v in slices:
        vr, s_bk, t_bk = extract_book_verses(
            _W_VREF, _W_SRC_LINES, tgt_lines, book, max_verses=max_v, offset=offset
        )
        if len(vr) < 15:
            continue
        ep = build_book_episode(support, book, vr, s_bk, t_bk, use_gold_lengths=True)
        # Compact static_feats to float16 and drop heavy raw text lists not needed during training
        ep.static_feats = ep.static_feats.astype(np.float16)
        out.append(
            CompactTrainItem(
                lang_iso=meta.iso,
                family_name=meta.family_name,
                n_support=n_sup,
                support=lean,
                episode=ep,
            )
        )
    return out


def build_or_load_10x_episodes(
    cache_path: str,
    episodes_per_train_lang: int = 14,
    episodes_per_val_lang: int = 5,
    max_workers: int = 8,
    seed: int = 42,
) -> Tuple[List[CompactTrainItem], List[CompactTrainItem]]:
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        return data["train_items"], data["val_items"]

    t0 = time.time()
    vref_idx = load_vref_index()
    src_lines = load_corpus_lines(SOURCE_FILE)
    train_corpora, val_corpora = _select_10x_corpora(vref_idx, seed=seed)
    all_slices = _build_chapter_slices(vref_idx, block_len=42, stride=42)

    rng = random.Random(seed)
    support_sizes = [250, 600, 1500]
    tasks: List[Tuple[CorpusMeta, int, int, List[Tuple[str, int, int]], bool]] = []

    for i, meta in enumerate(train_corpora):
        n_sup = support_sizes[i % len(support_sizes)]
        sl = list(all_slices)
        rng.shuffle(sl)
        tasks.append((meta, n_sup, seed + i, sl[:episodes_per_train_lang], False))

    for i, meta in enumerate(val_corpora):
        n_sup = 600 if (i % 2 == 0) else 250
        sl = list(all_slices)
        rng.shuffle(sl)
        tasks.append((meta, n_sup, seed + 5000 + i, sl[:episodes_per_val_lang], True))

    print(
        f"Building 10x episodes across {len(train_corpora)} train + {len(val_corpora)} val corpora "
        f"({len(all_slices)} available chapter blocks/lang) using {max_workers} workers..."
    )

    train_items: List[CompactTrainItem] = []
    val_items: List[CompactTrainItem] = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_init_worker,
        initargs=(vref_idx, src_lines),
    ) as ex:
        for task, items in zip(tasks, ex.map(_process_one_language, tasks)):
            if task[4]:
                val_items.extend(items)
            else:
                train_items.extend(items)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump({"train_items": train_items, "val_items": val_items}, f)
    print(
        f"Built & cached {len(train_items)} train + {len(val_items)} val episodes "
        f"in {time.time() - t0:.1f}s -> {cache_path}"
    )
    return train_items, val_items


V_FIXED = 48


def _pad_v_float(x: np.ndarray, pad_val: float = 0.0) -> np.ndarray:
    v_cnt = x.shape[0]
    if v_cnt > V_FIXED:
        return x[:V_FIXED]
    if v_cnt == V_FIXED:
        return x
    pad_shape = [(0, V_FIXED - v_cnt)] + [(0, 0)] * (x.ndim - 1)
    return np.pad(x, pad_shape, mode="constant", constant_values=pad_val)


def _pad_v_bool(x: np.ndarray) -> np.ndarray:
    v_cnt = x.shape[0]
    if v_cnt > V_FIXED:
        return x[:V_FIXED]
    if v_cnt == V_FIXED:
        return x
    pad_shape = [(0, V_FIXED - v_cnt)] + [(0, 0)] * (x.ndim - 1)
    return np.pad(x, pad_shape, mode="constant", constant_values=False)


def _pad_v_a_src(a_src: np.ndarray) -> np.ndarray:
    v_cnt = a_src.shape[0]
    if v_cnt >= V_FIXED:
        return a_src[:V_FIXED, :V_FIXED]
    out = np.zeros((V_FIXED, V_FIXED), dtype=np.float32)
    out[:v_cnt, :v_cnt] = a_src
    return out


def _step_loss(
    model: HierarchicalShuntDiffuser,
    item: CompactTrainItem,
    device: torch.device,
    rng: random.Random,
    fixed_t: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    ep = item.episode
    assert ep.gold_labels is not None
    state_np, conf_np, corr_np, eval_np, t = _corrupt_and_mask_episode(item, rng, noise_t=fixed_t)
    dyn_np = compute_dynamic_features(item.support, ep, state_np)
    sup_log_np = compute_slot_sup_log(item.support, ep)
    true_gap_np = compute_true_epistemic_gap(item.support, ep)

    v_raw, max_slots = ep.gold_labels.shape
    slot_mask_np = np.zeros((v_raw, max_slots), dtype=bool)
    for v in range(v_raw):
        slot_mask_np[v, : int(ep.slot_lengths[v])] = True

    # Pad to static [V_FIXED, MAX_SLOTS, ...] so MPS reuses compiled Metal shader graphs
    static_np = _pad_v_float(ep.static_feats.astype(np.float32), 0.0)
    dyn_np_p = _pad_v_float(dyn_np, 0.0)
    state_np_p = np.pad(
        state_np[:V_FIXED], ((0, max(0, V_FIXED - v_raw)), (0, 0)), mode="constant", constant_values=-1
    )
    slot_mask_p = _pad_v_bool(slot_mask_np)
    conf_p = _pad_v_float(conf_np, 0.0)
    sup_log_p = _pad_v_float(sup_log_np, 0.0)
    a_src_p = _pad_v_a_src(ep.a_src)
    gold_p = np.pad(
        ep.gold_labels[:V_FIXED], ((0, max(0, V_FIXED - v_raw)), (0, 0)), mode="constant", constant_values=-1
    )
    eval_p = _pad_v_bool(eval_np)
    corr_p = _pad_v_bool(corr_np)
    true_gap_p = _pad_v_bool(true_gap_np)

    static_t = torch.from_numpy(static_np).to(device=device, dtype=torch.float32)
    dyn_t = torch.from_numpy(dyn_np_p).to(device=device, dtype=torch.float32)
    state_t = torch.from_numpy(state_np_p).to(device=device, dtype=torch.long)
    slot_mask_t = torch.from_numpy(slot_mask_p).to(device=device, dtype=torch.bool)
    conf_t = torch.from_numpy(conf_p).to(device=device, dtype=torch.float32)
    sup_log_t = torch.from_numpy(sup_log_p).to(device=device, dtype=torch.float32)
    a_src_t = torch.from_numpy(a_src_p).to(device=device, dtype=torch.float32)
    gold_t = torch.from_numpy(gold_p).to(device=device, dtype=torch.long)
    eval_t = torch.from_numpy(eval_p).to(device=device, dtype=torch.bool) & slot_mask_t
    corr_t = torch.from_numpy(corr_p).to(device=device, dtype=torch.bool)
    true_gap_t = torch.from_numpy(true_gap_p).to(device=device, dtype=torch.bool) & slot_mask_t
    unmasked_t = (state_t >= 0) & (state_t < CAND_POOL_SIZE) & slot_mask_t
    in_pool_t = (gold_t >= 0) & (gold_t < CAND_POOL_SIZE) & slot_mask_t
    v_count = V_FIXED

    out = model(
        static_feats=static_t,
        dyn_feats=dyn_t,
        state=state_t,
        slot_mask=slot_mask_t,
        slot_conf=conf_t,
        slot_sup_log=sup_log_t,
        step_t=t,
        a_src=a_src_t,
        use_macro=True,
    )
    cand_logits = out["cand_logits"]
    blank_logits = out["blank_logits"]
    remask_logits = out["remask_logits"]

    eval_in_pool = eval_t & in_pool_t
    clean_in_pool = slot_mask_t & (~eval_t) & in_pool_t
    safe_gold = torch.where(in_pool_t, gold_t, torch.zeros_like(gold_t))

    ce_all = F.cross_entropy(
        cand_logits.view(-1, CAND_POOL_SIZE),
        safe_gold.view(-1),
        reduction="none",
    ).view(v_count, max_slots)

    ce_eval = ce_all[eval_in_pool].mean() if eval_in_pool.any() else cand_logits.sum() * 0.0
    ce_clean = ce_all[clean_in_pool].mean() if clean_in_pool.any() else cand_logits.sum() * 0.0
    ce_loss = ce_eval + 0.15 * ce_clean

    if eval_t.any():
        gap_pos_w = torch.tensor([2.5], device=device, dtype=torch.float32)
        blank_bce = F.binary_cross_entropy_with_logits(
            blank_logits[eval_t], true_gap_t[eval_t].float(), pos_weight=gap_pos_w
        )
    else:
        blank_bce = blank_logits.sum() * 0.0

    if unmasked_t.any():
        rem_pos_w = torch.tensor([4.0], device=device, dtype=torch.float32)
        remask_bce = F.binary_cross_entropy_with_logits(
            remask_logits[unmasked_t], corr_t[unmasked_t].float(), pos_weight=rem_pos_w
        )
    else:
        remask_bce = remask_logits.sum() * 0.0

    loss = ce_loss + 0.50 * blank_bce + 0.50 * remask_bce

    with torch.no_grad():
        cand_preds = cand_logits.argmax(dim=-1)
        cand_acc = (
            (cand_preds[eval_in_pool] == gold_t[eval_in_pool]).float().mean().item()
            if eval_in_pool.any()
            else 0.0
        )
        pred_blank = (torch.sigmoid(blank_logits) >= 0.55) & eval_t
        true_blank = true_gap_t & eval_t
        tp = (pred_blank & true_blank).float().sum().item()
        fp = (pred_blank & (~true_blank)).float().sum().item()
        fn = ((~pred_blank) & true_blank).float().sum().item()
        remask_acc = (
            ((torch.sigmoid(remask_logits[unmasked_t]) > 0.5) == corr_t[unmasked_t]).float().mean().item()
            if unmasked_t.any()
            else 0.0
        )

    return loss, {
        "loss": float(loss.item()),
        "cand_acc": cand_acc,
        "remask_acc": remask_acc,
        "blank_tp": tp,
        "blank_fp": fp,
        "blank_fn": fn,
    }


@torch.no_grad()
def _eval_validation(
    model: HierarchicalShuntDiffuser,
    val_items: List[CompactTrainItem],
    device: torch.device,
    seed: int = 1042,
) -> Dict[str, float]:
    model.eval()
    val_rng = random.Random(seed)
    loss_sum = acc_sum = rem_sum = 0.0
    tp = fp = fn = 0.0
    for item in val_items:
        loss, st = _step_loss(model, item, device, val_rng, fixed_t=0.55)
        loss_sum += float(loss.item())
        acc_sum += st["cand_acc"]
        rem_sum += st["remask_acc"]
        tp += st["blank_tp"]
        fp += st["blank_fp"]
        fn += st["blank_fn"]
    n = max(1, len(val_items))
    bp = tp / max(1.0, tp + fp)
    br = tp / max(1.0, tp + fn)
    bf1 = (2 * bp * br / (bp + br)) if (bp + br) > 0 else 0.0
    model.train()
    return {
        "val_loss": loss_sum / n,
        "val_cand_acc": acc_sum / n,
        "val_remask_acc": rem_sum / n,
        "val_blank_f1": bf1,
    }


def train_10x_curve(
    train_items: List[CompactTrainItem],
    val_items: List[CompactTrainItem],
    ckpt_dir: str,
    total_steps: int = 15900,
    seed: int = 42,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    device = get_device()

    model = HierarchicalShuntDiffuser(d_model=192, nhead=6, dim_ff=512, dropout=0.1).to(
        device=device, dtype=torch.float32
    )
    n_params = count_parameters(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    warmup_steps = 200
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return 0.05 + 0.95 * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    milestones = {1590: "1x", 3180: "2x", 7950: "5x", 15900: "10x"}
    eval_every = 1590
    os.makedirs(ckpt_dir, exist_ok=True)

    print(
        f"10x Scaling Train: HierarchicalShuntDiffuser ({n_params:,} params) on {device} | "
        f"train_ep={len(train_items)} val_ep={len(val_items)} total_steps={total_steps}"
    )

    history: List[Dict[str, Any]] = []
    ckpt_paths: Dict[str, str] = {}

    order: List[int] = []
    cursor = 0
    tr_loss = tr_acc = tr_rem = 0.0
    t0 = time.time()
    t_win = time.time()

    model.train()
    for step in range(1, total_steps + 1):
        if cursor >= len(order):
            order = list(range(len(train_items)))
            rng.shuffle(order)
            cursor = 0
        item = train_items[order[cursor]]
        cursor += 1

        optimizer.zero_grad(set_to_none=True)
        loss, st = _step_loss(model, item, device, rng)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        tr_loss += st["loss"]
        tr_acc += st["cand_acc"]
        tr_rem += st["remask_acc"]

        if step == 200:
            if device.type == "mps":
                torch.mps.synchronize()
            ms_200 = (time.time() - t_win) / 200.0 * 1000.0
            print(f"  [Warmup check @ step 200] {ms_200:.1f} ms/step | loss={st['loss']:.4f}")

        if step % eval_every == 0 or step in milestones:
            if device.type == "mps":
                torch.mps.synchronize()
            val_m = _eval_validation(model, val_items, device)
            ms_step = (time.time() - t_win) / eval_every * 1000.0
            t_win = time.time()
            row = {
                "step": step,
                "scale": f"{step / 1590.0:.1f}x",
                "tr_loss": tr_loss / eval_every,
                "tr_cand_acc": tr_acc / eval_every,
                "tr_remask_acc": tr_rem / eval_every,
                "ms_per_step": ms_step,
                "elapsed_sec": time.time() - t0,
                **val_m,
            }
            history.append(row)
            tr_loss = tr_acc = tr_rem = 0.0
            print(
                f"  Step {step:5d}/{total_steps} ({row['scale']:>4s}) | "
                f"tr_loss={row['tr_loss']:.4f} tr_acc={row['tr_cand_acc']:.3f} | "
                f"val_loss={row['val_loss']:.4f} val_acc={row['val_cand_acc']:.3f} "
                f"val_remask={row['val_remask_acc']:.3f} val_blankF1={row['val_blank_f1']:.3f} "
                f"({ms_step:.1f} ms/step)"
            )

            if step in milestones:
                tag = milestones[step]
                cpath = os.path.join(ckpt_dir, f"ckpt_{tag}.pt")
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "n_params": n_params,
                        "step": step,
                        "tag": tag,
                        "val_metrics": val_m,
                        "config": {"d_model": 192, "nhead": 6, "dim_ff": 512, "dropout": 0.1},
                    },
                    cpath,
                )
                ckpt_paths[tag] = cpath

    return {
        "n_params": n_params,
        "device": str(device),
        "train_episodes": len(train_items),
        "val_episodes": len(val_items),
        "total_steps": total_steps,
        "elapsed_sec": time.time() - t0,
        "history": history,
        "ckpt_paths": ckpt_paths,
    }


def evaluate_scaling_curve(
    ckpt_paths: Dict[str, str],
    out_dir: str,
) -> Dict[str, Any]:
    """Evaluate Stage 1B, Stage 2B+Fast at 1x/2x/5x/10x, and 10x Stage 2A across 6 unseen families."""
    device = get_device()
    models = {tag: load_stage2_model(path, device=device) for tag, path in ckpt_paths.items()}

    vref_idx = load_vref_index()
    src_lines = load_corpus_lines(SOURCE_FILE)
    _, test_corpora = build_train_test_split(vref_idx)

    regimes = [("1JN", 1500), ("1JN", 250), ("PHM", 1500)]
    variants = [
        ("1B_nonneural_shunt", "Stage 1B: Non-neural shunting"),
        ("2B_fast_1x", "Stage 2B+Fast @ 1x (1,590 steps)"),
        ("2B_fast_2x", "Stage 2B+Fast @ 2x (3,180 steps)"),
        ("2B_fast_5x", "Stage 2B+Fast @ 5x (7,950 steps)"),
        ("2B_fast_10x", "Stage 2B+Fast @ 10x (15,900 steps)"),
        ("2A_micro_10x", "Stage 2A: Neural micro-only @ 10x"),
    ]

    records: List[Dict[str, Any]] = []
    sample_verses: List[Dict[str, Any]] = []

    t0 = time.time()
    for meta in test_corpora:
        tgt_lines = load_corpus_lines(meta.path)
        by_sup: Dict[int, List[str]] = collections.defaultdict(list)
        for bk, ns in regimes:
            by_sup[ns].append(bk)

        for n_sup, books_for_sup in by_sup.items():
            _, s_sup, t_sup = sample_support_pairs(
                vref_idx, src_lines, tgt_lines, n_support=n_sup, seed=42
            )
            sup = SupportModel(s_sup, t_sup, em_iters=5, top_k_ibm=24)

            with FastBridgeSession(s_sup, t_sup) as fb:
                for book in books_for_sup:
                    vr, s_bk, t_bk = extract_book_verses(vref_idx, src_lines, tgt_lines, book)
                    ep = build_book_episode(sup, book, vr, s_bk, t_bk, use_gold_lengths=False)

                    res_map = {
                        "1B_nonneural_shunt": decode_shunt_nonneural(sup, ep, fast_bridge=fb),
                        "2B_fast_1x": decode_neural_shunt(model=models["1x"], support=sup, episode=ep, device=device, fast_bridge=fb),
                        "2B_fast_2x": decode_neural_shunt(model=models["2x"], support=sup, episode=ep, device=device, fast_bridge=fb),
                        "2B_fast_5x": decode_neural_shunt(model=models["5x"], support=sup, episode=ep, device=device, fast_bridge=fb),
                        "2B_fast_10x": decode_neural_shunt(model=models["10x"], support=sup, episode=ep, device=device, fast_bridge=fb),
                        "2A_micro_10x": decode_neural_micro_only(model=models["10x"], support=sup, episode=ep, device=device),
                    }

                    local_by_var = {}
                    eval_payload = []
                    for v_key, _ in variants:
                        lm = compute_local_metrics(ep, sup, res_map[v_key].state, t_sup)
                        local_by_var[v_key] = lm
                        eval_payload.append(
                            {
                                "name": v_key,
                                "sources": s_bk,
                                "clean_drafts": lm["clean_drafts"],
                                "references": t_bk,
                            }
                        )
                    fast_eval = {x["name"]: x for x in fb.eval_drafts(eval_payload)}

                    for v_key, v_label in variants:
                        lm = local_by_var[v_key]
                        fm = fast_eval[v_key]
                        records.append(
                            {
                                "iso": meta.iso,
                                "language": meta.language_name,
                                "family": meta.family_name,
                                "book": book,
                                "n_support": n_sup,
                                "variant": v_key,
                                "variant_label": v_label,
                                "chrfAll": fm["chrfAll"],
                                "fastnatMean": fm["fastnatMean"],
                                "fastisoWin3": fm["fastisoWin3"],
                                "fastisoTermCons": fm["fastisoTermCons"],
                                "book_lex_entropy": lm["book_lex_entropy"],
                                "filled_token_precision": lm["filled_token_precision"],
                                "blank_rate": lm["blank_rate"],
                                "oov_blank_f1": lm["oov_blank_f1"],
                                "max_char4_jaccard_support": lm["max_char4_jaccard_support"],
                            }
                        )

                    if book == "1JN" and n_sup == 1500 and meta.iso in ("ceb", "quc", "arb"):
                        idx_s = min(4, len(vr) - 1)
                        sample_verses.append(
                            {
                                "iso": meta.iso,
                                "family": meta.family_name,
                                "vref": vr[idx_s],
                                "source": s_bk[idx_s],
                                "gold": t_bk[idx_s],
                                "2B_fast_1x": local_by_var["2B_fast_1x"]["annot_drafts"][idx_s],
                                "2B_fast_10x": local_by_var["2B_fast_10x"]["annot_drafts"][idx_s],
                                "2A_micro_10x": local_by_var["2A_micro_10x"]["annot_drafts"][idx_s],
                            }
                        )

            print(f"Evaluated {meta.iso} ({meta.family_name}) N_support={n_sup} on {books_for_sup}")

    return {
        "eval_elapsed_sec": time.time() - t0,
        "variants": variants,
        "regimes": regimes,
        "records": records,
        "sample_verses": sample_verses,
    }


def _write_scaling_report(
    train_info: Dict[str, Any],
    eval_info: Dict[str, Any],
    report_path: str,
) -> None:
    lines: List[str] = []
    lines.append("# 10x Scaling Curve Report: Hierarchical Shunting Masked-Diffusion")
    lines.append("")
    lines.append(
        f"- **Model:** `HierarchicalShuntDiffuser` ({train_info['n_params']:,} params, `F_DYN=8` with verse coverage, zero language-ID embeddings, device `{train_info['device']}`)"
    )
    lines.append(
        f"- **10x Dataset:** {train_info['train_episodes']} unique zero-leakage train episodes + {train_info['val_episodes']} val episodes (156-language pool across 11 disjoint families)"
    )
    lines.append(
        f"- **Training Runtime:** {train_info['elapsed_sec']:.1f}s ({train_info['total_steps']:,} steps) | **Eval Runtime:** {eval_info['eval_elapsed_sec']:.1f}s"
    )
    lines.append("")

    lines.append("## 1. Training & Validation Trajectory (`1x → 10x`)")
    lines.append("")
    lines.append("| Step | Scale | Train Loss | Val Loss | Val CandAcc | Val RemaskAcc | Val Blank F1 | ms/step |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for h in train_info["history"]:
        lines.append(
            f"| {h['step']} | {h['scale']} | {h['tr_loss']:.4f} | {h['val_loss']:.4f} | "
            f"{h['val_cand_acc']:.3f} | {h['val_remask_acc']:.3f} | {h['val_blank_f1']:.3f} | {h['ms_per_step']:.1f} |"
        )
    lines.append("")

    cols = [
        "chrfAll",
        "fastnatMean",
        "fastisoWin3",
        "fastisoTermCons",
        "book_lex_entropy",
        "filled_token_precision",
        "blank_rate",
        "oov_blank_f1",
    ]
    records = eval_info["records"]
    variants = eval_info["variants"]

    for book, n_sup in eval_info["regimes"]:
        lines.append(f"## 2. Zero-Shot 6-Family Scaling — `{book}` (`N_support={n_sup}`)")
        lines.append("")
        lines.append("| Variant | chrF++ | FastNat | FastIso Win3 | TermCons | LexEnt↓ | FillPrec | Blank% | OOV Blank F1 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for v_key, v_label in variants:
            sub = [
                r
                for r in records
                if r["book"] == book and r["n_support"] == n_sup and r["variant"] == v_key
            ]
            m = {k: float(np.mean([r[k] for r in sub])) for k in cols}
            lines.append(
                f"| {v_label} | {m['chrfAll']:.2f} | {m['fastnatMean']:.2f} | {m['fastisoWin3']:.2f} | "
                f"{m['fastisoTermCons']:.3f} | {m['book_lex_entropy']:.3f} | {m['filled_token_precision']:.3f} | "
                f"{100*m['blank_rate']:.1f}% | {m['oov_blank_f1']:.3f} |"
            )
        lines.append("")

    lines.append("## 3. Per-Language `1x → 10x` Delta (`1JN`, `N_support=1500`)")
    lines.append("")
    lines.append("| ISO | Family | 1x chrF++ | 10x chrF++ | 1x FastNat | 10x FastNat | 1x Win3 | 10x Win3 | 10x TermCons | 10x Blank% |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    isos_seen: List[Tuple[str, str]] = []
    for r in records:
        pair = (r["iso"], r["family"])
        if pair not in isos_seen:
            isos_seen.append(pair)
    for iso, fam in isos_seen:
        r1 = next(r for r in records if r["iso"] == iso and r["book"] == "1JN" and r["n_support"] == 1500 and r["variant"] == "2B_fast_1x")
        r10 = next(r for r in records if r["iso"] == iso and r["book"] == "1JN" and r["n_support"] == 1500 and r["variant"] == "2B_fast_10x")
        lines.append(
            f"| `{iso}` | {fam} | {r1['chrfAll']:.2f} | {r10['chrfAll']:.2f} | "
            f"{r1['fastnatMean']:.2f} | {r10['fastnatMean']:.2f} | {r1['fastisoWin3']:.2f} | {r10['fastisoWin3']:.2f} | "
            f"{r10['fastisoTermCons']:.3f} | {100*r10['blank_rate']:.1f}% |"
        )
    lines.append("")

    lines.append("## 4. Qualitative `1JN 1:5` Progression (`1x → 10x` vs `10x Micro-only`)")
    lines.append("")
    for sv in eval_info["sample_verses"]:
        lines.append(f"### `{sv['iso']}` ({sv['family']}) — {sv['vref']}")
        lines.append(f"- **Source (BSB):** {sv['source']}")
        lines.append(f"- **Gold:** {sv['gold']}")
        lines.append(f"- **10x Micro-only (`2A`):** {sv['2A_micro_10x']}")
        lines.append(f"- **1x Shunt (`2B+Fast`):** {sv['2B_fast_1x']}")
        lines.append(f"- **10x Shunt (`2B+Fast`):** {sv['2B_fast_10x']}")
        lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-steps", type=int, default=15900)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--out-dir", type=str, default="runs/shunt_diffusion")
    args = parser.parse_args()

    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    out_dir = os.path.join(root_dir, args.out_dir)
    cache_path = os.path.join(out_dir, "cache", "train_episodes_10x.pkl")
    ckpt_dir = os.path.join(out_dir, "checkpoints_10x")

    if args.rebuild_cache and os.path.exists(cache_path):
        os.remove(cache_path)

    train_items, val_items = build_or_load_10x_episodes(cache_path)
    train_info = train_10x_curve(
        train_items, val_items, ckpt_dir=ckpt_dir, total_steps=args.total_steps
    )
    eval_info = evaluate_scaling_curve(train_info["ckpt_paths"], out_dir=out_dir)

    json_path = os.path.join(out_dir, "scaling_10x_results.json")
    report_path = os.path.join(out_dir, "scaling_10x_report.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"train_info": train_info, "eval_info": eval_info}, f, indent=2, ensure_ascii=False)
    _write_scaling_report(train_info, eval_info, report_path)
    print(f"Wrote {json_path} and {report_path}")


if __name__ == "__main__":
    main()
