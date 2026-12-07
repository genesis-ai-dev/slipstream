"""Stage 2 episodic meta-training on open-licensed eBible languages (MPS)."""

from __future__ import annotations

import math
import os
import pickle
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from shunt_diffusion.align import (
    BLANK_IDX,
    CAND_POOL_SIZE,
    BookEpisode,
    SupportModel,
    build_book_episode,
    compute_dynamic_features,
)
from shunt_diffusion.data import (
    SOURCE_FILE,
    build_train_test_split,
    extract_book_verses,
    load_corpus_lines,
    load_vref_index,
    sample_support_pairs,
)
from shunt_diffusion.sfl_tokenizer import SFLTokenizer
from shunt_diffusion.stage2_model import (
    ContextualShuntDiffuser,
    HierarchicalShuntDiffuser,
    count_parameters,
)

EPISODE_BOOKS: List[str] = [
    "JHN",
    "GAL",
    "EPH",
    "PHP",
    "COL",
    "1TH",
    "2TH",
    "HEB",
    "JAS",
    "1PE",
    "2PE",
]
SUPPORT_EXCL_BOOKS = set(EPISODE_BOOKS) | {"1JN", "PHM", "TIT"}


@dataclass
class CachedTrainItem:
    lang_iso: str
    family_name: str
    n_support: int
    support: SupportModel
    episode: BookEpisode


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_slot_src_ids(episode: BookEpisode) -> np.ndarray:
    """Assign intra-episode positive integer IDs to each aligned source token (`0` for empty/padding)."""
    v_count, max_slots = episode.static_feats.shape[:2]
    out = np.zeros((v_count, max_slots), dtype=np.int64)
    tok_to_id: Dict[str, int] = {}
    next_id = 1
    for v in range(v_count):
        l_v = int(episode.slot_lengths[v])
        for j in range(l_v):
            sw = episode.slot_src_tok[v][j].strip().casefold()
            if not sw:
                continue
            tid = tok_to_id.get(sw)
            if tid is None:
                tid = next_id
                tok_to_id[sw] = tid
                next_id += 1
            out[v, j] = tid
    return out


def compute_slot_sup_log(support: SupportModel, episode: BookEpisode) -> np.ndarray:
    """Compute [V, L] normalized support log-count for each slot's aligned source word."""
    v_count, max_slots = episode.static_feats.shape[:2]
    out = np.zeros((v_count, max_slots), dtype=np.float32)
    for v in range(v_count):
        l_v = int(episode.slot_lengths[v])
        for j in range(l_v):
            sw = episode.slot_src_tok[v][j]
            if sw:
                out[v, j] = math.log1p(support.src_support_count.get(sw, 0)) / 8.0
    return out


def compute_true_epistemic_gap(support: SupportModel, episode: BookEpisode) -> np.ndarray:
    """Compute [V, L] bool ground-truth epistemic gap (unseen target OR ungrounded source)."""
    v_count, max_slots = episode.static_feats.shape[:2]
    assert episode.gold_labels is not None and episode.is_true_oov is not None
    max_loc = episode.static_feats[..., 0].max(axis=-1)
    gap = np.zeros((v_count, max_slots), dtype=bool)
    for v in range(v_count):
        l_v = int(episode.slot_lengths[v])
        for j in range(l_v):
            sw = episode.slot_src_tok[v][j]
            sup_cnt = support.src_support_count.get(sw, 0) if sw else 0
            is_oov = bool(episode.is_true_oov[v, j])
            is_missing = int(episode.gold_labels[v, j]) == BLANK_IDX
            if is_oov or sup_cnt <= 1 or (is_missing and float(max_loc[v, j]) < 0.05):
                gap[v, j] = True
    return gap


def build_or_load_training_episodes(
    cache_path: str,
    max_train_langs: int = 45,
    episodes_per_lang: int = 4,
    seed: int = 42,
    tok_mode: str = "whole_word",
    max_slots: int = 40,
) -> Tuple[List[CachedTrainItem], List[CachedTrainItem]]:
    """Build or load cached zero-leakage training & validation episodes."""
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        return data["train_items"], data["val_items"]

    vref_idx = load_vref_index()
    src_lines = load_corpus_lines(SOURCE_FILE)
    train_corpora, _ = build_train_test_split(
        vref_idx, max_train_langs=max_train_langs, max_per_family=15, seed=seed
    )

    rng = random.Random(seed)
    val_isos = {c.iso for c in train_corpora[:5]}
    support_sizes = [250, 600, 1500]

    train_items: List[CachedTrainItem] = []
    val_items: List[CachedTrainItem] = []

    t0 = time.time()
    for i, meta in enumerate(train_corpora):
        tgt_lines = load_corpus_lines(meta.path)
        n_sup = support_sizes[i % len(support_sizes)]
        if meta.iso in val_isos:
            n_sup = 600 if (i % 2 == 0) else 250

        _, s_sup, t_sup = sample_support_pairs(
            vref_idx,
            src_lines,
            tgt_lines,
            n_support=n_sup,
            exclude_books=SUPPORT_EXCL_BOOKS,
            seed=seed + i,
        )
        if tok_mode != "whole_word":
            s_tok = SFLTokenizer.fit(s_sup, mode=tok_mode)
            t_tok = SFLTokenizer.fit(t_sup, mode=tok_mode)
            support = SupportModel(
                s_sup,
                t_sup,
                em_iters=5,
                top_k_ibm=24,
                src_tokenizer=s_tok,
                tgt_tokenizer=t_tok,
            )
        else:
            support = SupportModel(s_sup, t_sup, em_iters=5, top_k_ibm=24)

        books_pool = list(EPISODE_BOOKS)
        rng.shuffle(books_pool)
        chosen_books = books_pool[:episodes_per_lang]
        for book in chosen_books:
            total_b = len(vref_idx.book_indices[book])
            offset = 0
            if total_b > 50:
                offset = rng.randint(0, max(0, total_b - 45))
            vr, s_bk, t_bk = extract_book_verses(
                vref_idx, src_lines, tgt_lines, book, max_verses=45, offset=offset
            )
            if len(vr) < 15:
                continue
            ep = build_book_episode(
                support, book, vr, s_bk, t_bk, use_gold_lengths=True, max_slots=max_slots
            )
            item = CachedTrainItem(
                lang_iso=meta.iso,
                family_name=meta.family_name,
                n_support=n_sup,
                support=support,
                episode=ep,
            )
            if meta.iso in val_isos:
                val_items.append(item)
            else:
                train_items.append(item)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump({"train_items": train_items, "val_items": val_items}, f)
    print(
        f"Built & cached {len(train_items)} train + {len(val_items)} val episodes "
        f"across {len(train_corpora)} languages in {time.time() - t0:.1f}s"
    )
    return train_items, val_items


def _corrupt_and_mask_episode(
    item: CachedTrainItem,
    rng: random.Random,
    noise_t: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Sample masked+corrupted diffusion state for training."""
    ep = item.episode
    assert ep.gold_labels is not None
    gold = ep.gold_labels
    v_count, max_slots = gold.shape
    c_size = len(ep.cand_pool[0])

    t = float(noise_t if noise_t is not None else rng.uniform(0.15, 1.0))
    state = gold.copy()
    slot_conf = np.zeros((v_count, max_slots), dtype=np.float32)
    corrupted_mask = np.zeros((v_count, max_slots), dtype=bool)
    masked_mask = np.zeros((v_count, max_slots), dtype=bool)

    for v in range(v_count):
        l_v = int(ep.slot_lengths[v])
        valid_cands = [idx for idx, w in enumerate(ep.cand_pool[v]) if w]
        for j in range(l_v):
            g = int(gold[v, j])
            if rng.random() < t:
                state[v, j] = -1
                masked_mask[v, j] = True
                slot_conf[v, j] = 0.0
            else:
                if 0 <= g < c_size and len(valid_cands) > 1 and rng.random() < 0.16:
                    top_pool = [c for c in valid_cands[:12] if c != g]
                    if not top_pool:
                        top_pool = [c for c in valid_cands if c != g]
                    wrong_c = rng.choice(top_pool)
                    state[v, j] = wrong_c
                    corrupted_mask[v, j] = True
                    slot_conf[v, j] = rng.uniform(0.25, 0.75)
                else:
                    slot_conf[v, j] = rng.uniform(0.60, 0.98)

    eval_mask = masked_mask | corrupted_mask
    return state, slot_conf, corrupted_mask, eval_mask, t


def _episode_loss(
    model: torch.nn.Module,
    item: CachedTrainItem,
    device: torch.device,
    rng: random.Random,
    fixed_t: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    ep = item.episode
    assert ep.gold_labels is not None
    state_np, conf_np, corr_np, eval_np, t = _corrupt_and_mask_episode(item, rng, noise_t=fixed_t)
    dyn_np = compute_dynamic_features(item.support, ep, state_np)
    sup_log_np = compute_slot_sup_log(item.support, ep)
    src_ids_np = compute_slot_src_ids(ep)
    true_gap_np = compute_true_epistemic_gap(item.support, ep)

    v_count, max_slots = ep.gold_labels.shape
    slot_mask_np = np.zeros((v_count, max_slots), dtype=bool)
    for v in range(v_count):
        slot_mask_np[v, : int(ep.slot_lengths[v])] = True

    static_t = torch.from_numpy(ep.static_feats).to(device=device, dtype=torch.float32)
    dyn_t = torch.from_numpy(dyn_np).to(device=device, dtype=torch.float32)
    state_t = torch.from_numpy(state_np).to(device=device, dtype=torch.long)
    slot_mask_t = torch.from_numpy(slot_mask_np).to(device=device, dtype=torch.bool)
    conf_t = torch.from_numpy(conf_np).to(device=device, dtype=torch.float32)
    sup_log_t = torch.from_numpy(sup_log_np).to(device=device, dtype=torch.float32)
    src_ids_t = torch.from_numpy(src_ids_np).to(device=device, dtype=torch.long)
    a_src_t = torch.from_numpy(ep.a_src).to(device=device, dtype=torch.float32)
    gold_t = torch.from_numpy(ep.gold_labels).to(device=device, dtype=torch.long)
    eval_t = torch.from_numpy(eval_np).to(device=device, dtype=torch.bool) & slot_mask_t
    corr_t = torch.from_numpy(corr_np).to(device=device, dtype=torch.bool)
    true_gap_t = torch.from_numpy(true_gap_np).to(device=device, dtype=torch.bool) & slot_mask_t
    unmasked_t = (state_t >= 0) & (state_t < CAND_POOL_SIZE) & slot_mask_t
    in_pool_t = (gold_t >= 0) & (gold_t < CAND_POOL_SIZE) & slot_mask_t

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
        slot_src_ids=src_ids_t,
    )
    cand_logits = out["cand_logits"]  # [V, L, C]
    blank_logits = out["blank_logits"]  # [V, L]
    remask_logits = out["remask_logits"]  # [V, L]

    # 1. C-way Candidate Cross-Entropy strictly on in-pool slots
    eval_in_pool = eval_t & in_pool_t
    clean_in_pool = slot_mask_t & (~eval_t) & in_pool_t
    safe_gold = torch.where(in_pool_t, gold_t, torch.zeros_like(gold_t))

    ce_all = F.cross_entropy(
        cand_logits.view(-1, CAND_POOL_SIZE),
        safe_gold.view(-1),
        reduction="none",
    ).view(v_count, max_slots)

    if eval_in_pool.any():
        ce_eval = ce_all[eval_in_pool].mean()
    else:
        ce_eval = cand_logits.sum() * 0.0
    if clean_in_pool.any():
        ce_clean = ce_all[clean_in_pool].mean()
    else:
        ce_clean = cand_logits.sum() * 0.0
    ce_loss = ce_eval + 0.15 * ce_clean

    # 2. Epistemic [BLANK] binary BCE against true epistemic gaps
    if eval_t.any():
        gap_pos_w = torch.tensor([2.5], device=device, dtype=torch.float32)
        blank_bce = F.binary_cross_entropy_with_logits(
            blank_logits[eval_t],
            true_gap_t[eval_t].float(),
            pos_weight=gap_pos_w,
        )
    else:
        blank_bce = blank_logits.sum() * 0.0

    # 3. Macro Remask Critic BCE loss on unmasked candidate slots
    if unmasked_t.any():
        rem_pos_w = torch.tensor([4.0], device=device, dtype=torch.float32)
        remask_bce = F.binary_cross_entropy_with_logits(
            remask_logits[unmasked_t],
            corr_t[unmasked_t].float(),
            pos_weight=rem_pos_w,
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

        remask_acc = 0.0
        if unmasked_t.any():
            r_pred = torch.sigmoid(remask_logits[unmasked_t]) > 0.5
            remask_acc = (r_pred == corr_t[unmasked_t]).float().mean().item()

    stats = {
        "loss": float(loss.item()),
        "ce": float(ce_loss.item()),
        "blank_bce": float(blank_bce.item()),
        "remask_bce": float(remask_bce.item()),
        "cand_acc": cand_acc,
        "remask_acc": remask_acc,
        "blank_tp": tp,
        "blank_fp": fp,
        "blank_fn": fn,
    }
    return loss, stats


def train_stage2_model(
    checkpoint_path: str,
    cache_path: str,
    epochs: int = 10,
    lr: float = 1e-3,
    seed: int = 42,
    arch: str = "pooled",
    model_kwargs: Optional[Dict[str, Any]] = None,
    tok_mode: str = "whole_word",
    max_slots: int = 40,
) -> Dict[str, object]:
    """Train Stage 2 Shunt Diffuser (`pooled` or `contextual`) on MPS and save checkpoint."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    device = get_device()
    train_items, val_items = build_or_load_training_episodes(
        cache_path, seed=seed, tok_mode=tok_mode, max_slots=max_slots
    )

    cfg: Dict[str, Any] = {
        "d_model": 192,
        "nhead": 6,
        "dim_ff": 512,
        "dropout": 0.1,
        "max_slots": max_slots,
    }
    if model_kwargs:
        cfg.update(model_kwargs)
    if arch == "contextual":
        model: torch.nn.Module = ContextualShuntDiffuser(**cfg).to(
            device=device, dtype=torch.float32
        )
    elif arch == "pooled":
        model = HierarchicalShuntDiffuser(**cfg).to(device=device, dtype=torch.float32)
    else:
        raise ValueError(f"Unknown arch={arch!r}; expected 'pooled' or 'contextual'")
    n_params = count_parameters(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    total_steps = max(1, epochs * len(train_items))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=5e-5)

    history: List[Dict[str, float]] = []
    best_val_loss = float("inf")
    t_start = time.time()

    print(
        f"Training {model.__class__.__name__} (arch={arch}, {n_params:,} params) on {device} | "
        f"train_ep={len(train_items)} val_ep={len(val_items)} epochs={epochs}"
    )

    for ep_idx in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_items)))
        rng.shuffle(order)

        tr_loss = 0.0
        tr_acc = 0.0
        tr_remask = 0.0
        tp_sum = fp_sum = fn_sum = 0.0

        for idx in order:
            optimizer.zero_grad(set_to_none=True)
            loss, st = _episode_loss(model, train_items[idx], device, rng)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            tr_loss += st["loss"]
            tr_acc += st["cand_acc"]
            tr_remask += st["remask_acc"]
            tp_sum += st["blank_tp"]
            fp_sum += st["blank_fp"]
            fn_sum += st["blank_fn"]

        n_tr = max(1, len(order))
        tr_bp = tp_sum / max(1.0, tp_sum + fp_sum)
        tr_br = tp_sum / max(1.0, tp_sum + fn_sum)
        tr_blank_f1 = (2 * tr_bp * tr_br / (tr_bp + tr_br)) if (tr_bp + tr_br) > 0 else 0.0

        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        val_remask = 0.0
        v_tp = v_fp = v_fn = 0.0
        val_rng = random.Random(seed + 1000)
        with torch.no_grad():
            for v_item in val_items:
                v_loss, vst = _episode_loss(
                    model, v_item, device, val_rng, fixed_t=0.55
                )
                val_loss += float(v_loss.item())
                val_acc += vst["cand_acc"]
                val_remask += vst["remask_acc"]
                v_tp += vst["blank_tp"]
                v_fp += vst["blank_fp"]
                v_fn += vst["blank_fn"]

        n_val = max(1, len(val_items))
        val_loss /= n_val
        val_acc /= n_val
        val_remask /= n_val
        vb_p = v_tp / max(1.0, v_tp + v_fp)
        vb_r = v_tp / max(1.0, v_tp + v_fn)
        vb_f1 = (2 * vb_p * vb_r / (vb_p + vb_r)) if (vb_p + vb_r) > 0 else 0.0

        row = {
            "epoch": ep_idx,
            "train_loss": tr_loss / n_tr,
            "train_cand_acc": tr_acc / n_tr,
            "train_remask_acc": tr_remask / n_tr,
            "train_blank_f1": tr_blank_f1,
            "val_loss": val_loss,
            "val_cand_acc": val_acc,
            "val_remask_acc": val_remask,
            "val_blank_f1": vb_f1,
        }
        history.append(row)
        print(
            f"  Epoch {ep_idx:2d}/{epochs} | "
            f"tr_loss={row['train_loss']:.4f} tr_candAcc={row['train_cand_acc']:.3f} tr_blankF1={tr_blank_f1:.3f} | "
            f"val_loss={val_loss:.4f} val_candAcc={val_acc:.3f} val_remask={val_remask:.3f} val_blankF1={vb_f1:.3f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            torch.save(
                {
                    "arch": arch,
                    "tok_mode": tok_mode,
                    "model_state": model.state_dict(),
                    "n_params": n_params,
                    "history": history,
                    "config": cfg,
                },
                checkpoint_path,
            )

    elapsed = time.time() - t_start
    print(f"Finished training in {elapsed:.1f}s | best_val_loss={best_val_loss:.4f} | saved={checkpoint_path}")
    return {
        "arch": arch,
        "n_params": n_params,
        "device": str(device),
        "elapsed_sec": elapsed,
        "best_val_loss": best_val_loss,
        "history": history,
    }
