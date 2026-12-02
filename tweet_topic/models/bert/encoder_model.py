"""Direction 2: Transformer Encoder Baseline (BERT / RoBERTa / DeBERTa).

Two head variants, selected purely by config:
* ``pooling: cls`` and ``msd_samples: 1``  -> stock ``AutoModelForSequenceClassification`` head.
* anything else                            -> ``_PooledEncoder``: backbone + (attention|mean|cls) pooling
                                              + Multi-Sample-Dropout head.
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from tweet_topic.core.base import BaseTopicClassifier
from tweet_topic.core.registry import get_loss_fn, register_model
from tweet_topic.data.taxonomy import NUM_CLASSES
from tweet_topic.evaluation.metrics import compute_metrics
from tweet_topic.evaluation.thresholding import (
    calibrate_global_threshold,
    calibrate_per_class_thresholds,
    calibrate_shrinkage_thresholds,
)
from tweet_topic.models._backbone import pool_tokens
from tweet_topic.models.bert.pooling import (
    AttentionPooling,
    LABEL_DESCRIPTIONS,
    LabelSpecificAttentionHead,
    LayerWeightedFusion,
    MultiSampleDropoutHead,
    ResidualHybridPooling,
    ResidualLabelInteractionHead,
    reduce_multisample_loss,
)

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT = "bert-base-uncased"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _TorchTweetDataset(Dataset):
    def __init__(self, texts: List[str], labels: Optional[np.ndarray], tokenizer, max_length: int = 128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        encoding = self.tokenizer(
            str(self.texts[idx]),
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in encoding.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float)
        return item


class _PooledEncoder(nn.Module):
    """Encoder backbone + optional top-4 layer fusion + configurable pooling + MSD + optional label interaction."""

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        num_classes: int,
        pooling: str = "attention",
        attn_dim: int = 256,
        msd_samples: int = 5,
        msd_p: float = 0.2,
        use_last4_layers: bool = False,
        label_interaction: bool = False,
        label_hidden_dim: int = 64,
        label_dropout: float = 0.1,
    ):
        super().__init__()
        if pooling not in {"cls", "mean", "attention", "hybrid", "label_attn"}:
            raise ValueError(f"Unknown pooling '{pooling}'. Choose cls | mean | attention | hybrid | label_attn.")
        self.backbone = backbone
        self.pooling = pooling
        self.use_last4_layers = bool(use_last4_layers)
        self.layer_fusion: Optional[nn.Module] = LayerWeightedFusion(4) if self.use_last4_layers else None
        if pooling == "attention":
            self.pool: Optional[nn.Module] = AttentionPooling(hidden_size, attn_dim)
        elif pooling == "hybrid":
            self.pool = ResidualHybridPooling(hidden_size, attn_dim)
        else:
            self.pool = None
        if pooling == "label_attn":
            self.head: nn.Module = LabelSpecificAttentionHead(
                hidden_size, num_classes, attn_dim=attn_dim, num_samples=msd_samples, dropout=msd_p
            )
        else:
            self.head = MultiSampleDropoutHead(hidden_size, num_classes, num_samples=msd_samples, dropout=msd_p)
        self.label_refine: Optional[nn.Module] = (
            ResidualLabelInteractionHead(num_classes, hidden_dim=label_hidden_dim, dropout=label_dropout)
            if label_interaction
            else None
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.use_last4_layers:
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            hidden = self.layer_fusion(out.hidden_states)
        else:
            hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.pooling == "label_attn":
            logits = self.head(hidden, attention_mask)
        else:
            if self.pooling in {"attention", "hybrid"}:
                pooled, _ = self.pool(hidden, attention_mask)
            elif self.pooling == "mean":
                pooled = pool_tokens(hidden, attention_mask, "mean")
            else:
                pooled = hidden[:, 0, :]
            logits = self.head(pooled)
        if self.label_refine is not None:
            logits = self.label_refine(logits)
        return logits


@register_model("bert_encoder")
class TransformerEncoderClassifier(BaseTopicClassifier):
    """Transformer Encoder for Multi-label Sequence Classification."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.model_name = config.get("model_name", DEFAULT_CHECKPOINT)
        self.max_length = int(config.get("max_length", 128))
        self.batch_size = int(config.get("batch_size", 32))
        self.eval_batch_size = int(config.get("eval_batch_size", 64))
        self.grad_accum = max(1, int(config.get("grad_accum", 1)))
        self.epochs = int(config.get("epochs", 5))
        self.lr = float(config.get("lr", 2e-5))
        self.head_lr = float(config.get("head_lr", self.lr))
        self.weight_decay = float(config.get("weight_decay", 0.01))
        self.warmup_ratio = float(config.get("warmup_ratio", 0.1))
        self.scheduler_type = config.get("scheduler", "linear")  # linear | cosine | plateau
        self.lr_decay_factor = float(config.get("lr_decay_factor", 0.5))
        self.lr_patience = int(config.get("lr_patience", 1))
        self.min_lr = float(config.get("min_lr", 1e-7))
        self.llrd = float(config.get("llrd", 1.0))  # Layer-wise LR decay (<1.0 enables LLRD across BERT layers)
        self.grad_clip = float(config.get("grad_clip", 1.0))
        self.pooling = config.get("pooling", "cls")
        self.msd_samples = int(config.get("msd_samples", 1))
        self.msd_p = float(config.get("msd_p", 0.2))
        self.attn_dim = int(config.get("attn_dim", 256))
        self.use_last4_layers = bool(config.get("use_last4_layers", False))
        self.label_interaction = bool(config.get("label_interaction", False))
        self.label_hidden_dim = int(config.get("label_hidden_dim", 64))
        self.label_dropout = float(config.get("label_dropout", 0.1))
        self.rdrop_alpha = float(config.get("rdrop_alpha", 0.0))
        self.ema_decay = float(config.get("ema_decay", 0.0))
        self.fgm_eps = float(config.get("fgm_eps", 0.0))
        self.tapt_epochs = int(config.get("tapt_epochs", 0))
        self.tapt_lr = float(config.get("tapt_lr", 5e-5))
        self.tapt_batch_size = int(config.get("tapt_batch_size", 32))
        self.tapt_mlm_prob = float(config.get("tapt_mlm_prob", 0.15))
        self.label_semantic_init = bool(config.get("label_semantic_init", True))
        # Ablation control: keep the custom pooling/MSD head even for CLS + one branch, so that
        # pooling comparisons share exactly the same classifier head.
        self.force_custom_head = bool(config.get("force_custom_head", False))
        self.seed = int(config.get("seed", 42))
        self.save_best = bool(config.get("save_best", True))
        self.select_metric = config.get("select_metric", "val_macro_f1_tuned")
        patience = config.get("early_stopping_patience")
        self.early_stopping_patience = int(patience) if patience is not None else None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.history: List[Dict[str, Any]] = []
        self.best_epoch: Optional[int] = None
        self.efficiency_stats: Dict[str, Any] = {}
        self.last_infer_sec: Optional[float] = None

        # Fix seed before initializing randomly-weighted pooling / classification heads
        _set_seed(self.seed)

        # Pluggable loss function
        loss_type = config.get("loss_type", "bce")
        loss_params = dict(config.get("loss_params") or {})
        loss_cls = get_loss_fn(loss_type)
        self.criterion = loss_cls(**loss_params)

        logger.info("Initializing Tokenizer & Model '%s' on %s (loss=%s)...", self.model_name, self.device, loss_type)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        self.custom_head = self.force_custom_head or not (self.pooling == "cls" and self.msd_samples <= 1)
        if self.custom_head:
            backbone = AutoModel.from_pretrained(self.model_name)
            hidden_size = backbone.config.hidden_size
            self.model = _PooledEncoder(
                backbone,
                hidden_size,
                NUM_CLASSES,
                pooling=self.pooling,
                attn_dim=self.attn_dim,
                msd_samples=self.msd_samples,
                msd_p=self.msd_p,
                use_last4_layers=self.use_last4_layers,
                label_interaction=self.label_interaction,
                label_hidden_dim=self.label_hidden_dim,
                label_dropout=self.label_dropout,
            ).to(self.device)
            logger.info(
                "Custom head: pooling=%s, msd_samples=%d, msd_p=%.2f, last4=%s, label_interact=%s",
                self.pooling,
                self.msd_samples,
                self.msd_p,
                self.use_last4_layers,
                self.label_interaction,
            )
        else:
            model_config = AutoConfig.from_pretrained(
                self.model_name,
                num_labels=NUM_CLASSES,
                problem_type="multi_label_classification",
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                config=model_config,
            ).to(self.device)

    def _logits(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return out if torch.is_tensor(out) else out.logits

    @staticmethod
    def _bernoulli_rdrop_kl(logits1: torch.Tensor, logits2: torch.Tensor) -> torch.Tensor:
        """Bidirectional symmetric Bernoulli KL divergence across two stochastic forward passes."""
        if logits1.dim() == 3:
            logits1 = logits1.mean(dim=0)
        if logits2.dim() == 3:
            logits2 = logits2.mean(dim=0)
        p1 = torch.sigmoid(logits1.float()).clamp(1e-6, 1.0 - 1e-6)
        p2 = torch.sigmoid(logits2.float()).clamp(1e-6, 1.0 - 1e-6)
        kl12 = p1 * torch.log(p1 / p2) + (1.0 - p1) * torch.log((1.0 - p1) / (1.0 - p2))
        kl21 = p2 * torch.log(p2 / p1) + (1.0 - p2) * torch.log((1.0 - p2) / (1.0 - p1))
        return (0.5 * (kl12 + kl21)).mean()

    def _head_param_list(self) -> List[torch.nn.Parameter]:
        """Returns parameters belonging to the classification head/pooling modules."""
        if self.custom_head:
            head_params = list(self.model.head.parameters())
            if self.model.pool is not None:
                head_params += list(self.model.pool.parameters())
            if self.model.layer_fusion is not None:
                head_params += list(self.model.layer_fusion.parameters())
            if self.model.label_refine is not None:
                head_params += list(self.model.label_refine.parameters())
            return head_params
        return list(self.model.classifier.parameters()) if hasattr(self.model, "classifier") else []

    def _param_groups(self) -> List[Dict[str, Any]]:
        """Gives freshly-initialised head parameters their own LR and optionally applies LLRD across encoder layers."""
        if not self.custom_head and self.llrd >= 1.0 and abs(self.head_lr - self.lr) < 1e-12:
            return [{"params": list(self.model.parameters()), "lr": self.lr}]

        head_params = self._head_param_list()
        head_ids = {id(p) for p in head_params}

        if self.llrd >= 1.0:
            body = [p for p in self.model.parameters() if id(p) not in head_ids]
            return [{"params": body, "lr": self.lr}, {"params": head_params, "lr": self.head_lr}]

        # Layer-Wise Learning Rate Decay (Sun et al., CCL 2019): top encoder layer uses self.lr,
        # lower layers decay exponentially as self.lr * (llrd ** (num_layers - 1 - layer_idx)).
        cfg_obj = getattr(self.model, "backbone", self.model).config
        num_layers = int(getattr(cfg_obj, "num_hidden_layers", 12))
        buckets: Dict[float, List[torch.nn.Parameter]] = {}
        for name, param in self.model.named_parameters():
            if id(param) in head_ids:
                continue
            m = re.search(r"encoder\.layer\.(\d+)\.", name)
            if m:
                layer_idx = int(m.group(1))
                depth = max(0, num_layers - 1 - layer_idx)
                pg_lr = self.lr * (self.llrd ** depth)
            elif "embeddings" in name:
                pg_lr = self.lr * (self.llrd ** num_layers)
            else:
                pg_lr = self.lr
            buckets.setdefault(pg_lr, []).append(param)

        groups: List[Dict[str, Any]] = [{"params": buckets[k], "lr": k} for k in sorted(buckets)]
        if head_params:
            groups.append({"params": head_params, "lr": self.head_lr})
        total_grouped = sum(len(g["params"]) for g in groups)
        total_model = sum(1 for _ in self.model.parameters())
        assert total_grouped == total_model, f"LLRD param mismatch: {total_grouped} != {total_model}"
        logger.info(
            "Enabled Layer-Wise LR Decay (llrd=%.2f): %d param groups (emb_lr=%.2e -> top_lr=%.2e, head_lr=%.2e).",
            self.llrd,
            len(groups),
            groups[0]["lr"],
            self.lr,
            self.head_lr,
        )
        return groups

    @torch.no_grad()
    def _eval_loader(self, loader: DataLoader, y_true: np.ndarray) -> Dict[str, Any]:
        self.model.eval()
        all_logits = []
        for batch in loader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                logits = self._logits(input_ids, attention_mask)
            all_logits.append(logits.float().cpu())
        logits_t = torch.cat(all_logits, dim=0)
        targets_t = torch.as_tensor(y_true, dtype=torch.float32)

        val_loss = float(self.criterion(logits_t.to(self.device), targets_t.to(self.device)).item())
        val_bce = float(nn.functional.binary_cross_entropy_with_logits(logits_t, targets_t).item())
        probs = torch.sigmoid(logits_t).numpy()

        m05 = compute_metrics(y_true, (probs >= 0.5).astype(int))
        taus = calibrate_per_class_thresholds(y_true, probs)
        mtuned = compute_metrics(y_true, (probs >= taus[None, :]).astype(int))
        tau_global, _ = calibrate_global_threshold(y_true, probs)
        m_global = compute_metrics(y_true, (probs >= tau_global).astype(int))
        taus_shrink = calibrate_shrinkage_thresholds(y_true, probs)
        m_shrink = compute_metrics(y_true, (probs >= taus_shrink[None, :]).astype(int))
        val_f1_balanced = round(0.5 * m_shrink["micro_f1"] + 0.5 * m_shrink["macro_f1"], 5)
        val_f1_05_balanced = round(0.5 * m05["micro_f1"] + 0.5 * m05["macro_f1"], 5)
        return {
            "val_loss": round(val_loss, 5),
            "val_bce_loss": round(val_bce, 5),
            "val_micro_f1_05": m05["micro_f1"],
            "val_macro_f1_05": m05["macro_f1"],
            "val_f1_05_balanced": val_f1_05_balanced,
            "val_micro_precision_05": m05["micro_precision"],
            "val_micro_recall_05": m05["micro_recall"],
            "val_macro_precision_05": m05["macro_precision"],
            "val_macro_recall_05": m05["macro_recall"],
            "val_micro_f1_global": m_global["micro_f1"],
            "val_macro_f1_global": m_global["macro_f1"],
            "val_micro_precision_global": m_global["micro_precision"],
            "val_micro_recall_global": m_global["micro_recall"],
            "val_macro_precision_global": m_global["macro_precision"],
            "val_macro_recall_global": m_global["macro_recall"],
            "val_micro_f1_tuned": mtuned["micro_f1"],
            "val_macro_f1_tuned": mtuned["macro_f1"],
            "val_micro_f1_shrinkage": m_shrink["micro_f1"],
            "val_macro_f1_shrinkage": m_shrink["macro_f1"],
            "val_f1_balanced": val_f1_balanced,
        }

    def _run_tapt(self, train_texts: List[str]) -> Tuple[float, float]:
        """Runs Task-Adaptive Masked Language Modeling on unlabeled train_texts before fine-tuning."""
        t0 = time.perf_counter()
        mlm = AutoModelForMaskedLM.from_pretrained(self.model_name).to(self.device)
        vocab_size = int(getattr(mlm.config, "vocab_size", len(self.tokenizer)))
        mask_token_id = int(self.tokenizer.mask_token_id)
        special_ids = set(self.tokenizer.all_special_ids)

        ds = _TorchTweetDataset(train_texts, None, self.tokenizer, self.max_length)
        gen = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(ds, batch_size=self.tapt_batch_size, shuffle=True, generator=gen)
        opt = torch.optim.AdamW(mlm.parameters(), lr=self.tapt_lr, weight_decay=0.01)
        total_steps = max(1, len(loader) * self.tapt_epochs)
        sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.1 * total_steps)), total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=(self.device.type == "cuda"))

        logger.info("Running TAPT MLM pretraining for %d epochs on %d unlabeled train tweets...", self.tapt_epochs, len(train_texts))
        final_loss = 0.0
        mlm.train()
        for ep in range(1, self.tapt_epochs + 1):
            run_loss = 0.0
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                is_special = torch.zeros_like(input_ids, dtype=torch.bool)
                for sid in special_ids:
                    is_special |= (input_ids == sid)
                if attention_mask is not None:
                    is_special |= (attention_mask == 0)
                mask_arr = (torch.rand(input_ids.shape, device=self.device) < self.tapt_mlm_prob) & (~is_special)
                mlm_labels = input_ids.clone()
                mlm_labels[~mask_arr] = -100
                masked_ids = input_ids.clone()
                if mask_arr.any():
                    choice = torch.rand(input_ids.shape, device=self.device)
                    rep_m = mask_arr & (choice < 0.8)
                    rnd_m = mask_arr & (choice >= 0.8) & (choice < 0.9)
                    masked_ids[rep_m] = mask_token_id
                    if rnd_m.any():
                        masked_ids[rnd_m] = torch.randint(
                            0, vocab_size, (int(rnd_m.sum().item()),), device=self.device, dtype=input_ids.dtype
                        )

                opt.zero_grad()
                with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                    out = mlm(input_ids=masked_ids, attention_mask=attention_mask, labels=mlm_labels)
                    loss = out.loss
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(mlm.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                run_loss += float(loss.item())
            final_loss = run_loss / max(1, len(loader))
            if ep in (1, self.tapt_epochs) or ep % 4 == 0:
                logger.info("TAPT Epoch %d/%d | mlm_loss=%.4f", ep, self.tapt_epochs, final_loss)

        target_backbone = self.model.backbone if self.custom_head else self.model.base_model
        incompatible = target_backbone.load_state_dict(mlm.base_model.state_dict(), strict=False)
        unexpected = list(incompatible.unexpected_keys)
        missing = [k for k in incompatible.missing_keys if not k.startswith("pooler.")]
        if unexpected or missing:
            raise RuntimeError(f"TAPT weight load mismatch: missing={missing}, unexpected={unexpected}")
        del mlm
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        tapt_sec = round(time.perf_counter() - t0, 3)
        logger.info("TAPT complete in %.1fs (final mlm_loss=%.4f).", tapt_sec, final_loss)
        return tapt_sec, round(final_loss, 5)

    def _init_semantic_label_queries(self) -> None:
        if self.custom_head and self.pooling == "label_attn" and self.label_semantic_init:
            enc = self.tokenizer(
                LABEL_DESCRIPTIONS[:NUM_CLASSES],
                truncation=True,
                padding=True,
                max_length=64,
                return_tensors="pt",
            ).to(self.device)
            self.model.backbone.eval()
            with torch.no_grad():
                hs = self.model.backbone(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
                emb = pool_tokens(hs, enc["attention_mask"], "mean")
            self.model.head.set_semantic_queries(emb)
            logger.info("Initialized LSAN label queries from semantic topic descriptions.")

    def fit(
        self,
        train_texts: List[str],
        train_labels: np.ndarray,
        val_texts: Optional[List[str]] = None,
        val_labels: Optional[np.ndarray] = None,
    ) -> TransformerEncoderClassifier:
        self.history = []
        self.best_epoch = None
        self.efficiency_stats = {}
        if self.epochs <= 0:
            logger.info("Epochs = 0, skipping training (zero-shot/evaluation mode).")
            return self

        _set_seed(self.seed)
        tapt_sec: Optional[float] = None
        tapt_loss: Optional[float] = None
        if self.tapt_epochs > 0:
            tapt_sec, tapt_loss = self._run_tapt(train_texts)
            _set_seed(self.seed)
        self._init_semantic_label_queries()
        if hasattr(self.criterion, "set_pos_weight_from_labels"):
            self.criterion.set_pos_weight_from_labels(train_labels)
            logger.info("Computed train pos_weight (max=%.1f).", self.criterion.pos_weight_max)

        train_ds = _TorchTweetDataset(train_texts, train_labels, self.tokenizer, self.max_length)
        gen = torch.Generator().manual_seed(self.seed)
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, generator=gen)

        val_loader = None
        if val_texts is not None and val_labels is not None:
            val_ds = _TorchTweetDataset(val_texts, None, self.tokenizer, self.max_length)
            val_loader = DataLoader(val_ds, batch_size=self.eval_batch_size, shuffle=False)

        optimizer = torch.optim.AdamW(self._param_groups(), weight_decay=self.weight_decay)
        steps_per_epoch = max(1, (len(train_loader) + self.grad_accum - 1) // self.grad_accum)
        total_steps = steps_per_epoch * self.epochs
        warmup_steps = int(total_steps * self.warmup_ratio)
        minimise = self.select_metric in {"val_loss", "val_bce_loss"}

        plateau_scheduler = None
        scheduler = None
        base_lrs = [pg["lr"] for pg in optimizer.param_groups]
        if self.scheduler_type == "plateau":
            warmup_steps = max(1, warmup_steps)
            plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min" if minimise else "max",
                factor=self.lr_decay_factor,
                patience=self.lr_patience,
                threshold=1e-4,
                min_lr=self.min_lr,
            )
            for pg, blr in zip(optimizer.param_groups, base_lrs):
                pg["lr"] = blr / warmup_steps
            logger.info(
                "Using Warmup (%d steps) + ReduceLROnPlateau (factor=%.2f, patience=%d, min_lr=%.1e).",
                warmup_steps,
                self.lr_decay_factor,
                self.lr_patience,
                self.min_lr,
            )
        elif self.scheduler_type == "cosine":
            scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        else:
            scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=(self.device.type == "cuda"))

        head_params_list = self._head_param_list()
        head_ids = {id(p) for p in head_params_list}
        best_score = float("inf") if minimise else float("-inf")
        best_state: Optional[Dict[str, torch.Tensor]] = None
        ema_shadow: Optional[Dict[str, torch.Tensor]] = None
        if self.ema_decay > 0.0:
            ema_shadow = {
                k: v.detach().float().clone()
                for k, v in self.model.state_dict().items()
                if v.is_floating_point()
            }
            logger.info("Enabled Warmup EMA weight averaging (ema_decay=%.4f).", self.ema_decay)
        bad_epochs = 0
        global_step = 0

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        train_wall_t0 = time.perf_counter()

        logger.info("Starting Transformer Encoder training for %d epochs (seed=%d)...", self.epochs, self.seed)
        for epoch in range(1, self.epochs + 1):
            t0 = time.perf_counter()
            self.model.train()
            running_loss = 0.0
            running_bce_loss = 0.0
            b_norm_sum = 0.0
            h_norm_sum = 0.0
            finite_grad_steps = 0
            optimizer.zero_grad()

            for step, batch in enumerate(train_loader, start=1):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                    logits = self._logits(input_ids, attention_mask)
                    if self.rdrop_alpha > 0.0:
                        logits2 = self._logits(input_ids, attention_mask)
                        loss1 = reduce_multisample_loss(self.criterion, logits.float(), labels)
                        loss2 = reduce_multisample_loss(self.criterion, logits2.float(), labels)
                        loss = 0.5 * (loss1 + loss2) + self.rdrop_alpha * self._bernoulli_rdrop_kl(logits, logits2)
                    else:
                        logits2 = None
                        loss = reduce_multisample_loss(self.criterion, logits.float(), labels)

                with torch.no_grad():
                    bce_val = reduce_multisample_loss(
                        nn.functional.binary_cross_entropy_with_logits, logits.detach().float(), labels
                    )
                    if logits2 is not None:
                        bce_val2 = reduce_multisample_loss(
                            nn.functional.binary_cross_entropy_with_logits, logits2.detach().float(), labels
                        )
                        bce_val = 0.5 * (bce_val + bce_val2)

                running_loss += float(loss.item())
                running_bce_loss += float(bce_val.item())
                scaler.scale(loss / self.grad_accum).backward()

                if self.fgm_eps > 0.0:
                    emb_backups: Dict[torch.nn.Parameter, torch.Tensor] = {}
                    for pname, param in self.model.named_parameters():
                        if param.requires_grad and "word_embeddings" in pname and param.grad is not None:
                            g = param.grad.detach().float()
                            if torch.isfinite(g).all():
                                g_norm = g.norm()
                                if g_norm > 1e-12:
                                    emb_backups[param] = param.data.clone()
                                    param.data.add_((self.fgm_eps * g / g_norm).to(dtype=param.dtype))
                    if emb_backups:
                        try:
                            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                                logits_adv = self._logits(input_ids, attention_mask)
                                loss_adv = reduce_multisample_loss(self.criterion, logits_adv.float(), labels)
                            scaler.scale(loss_adv / self.grad_accum).backward()
                        finally:
                            for param, bak in emb_backups.items():
                                param.data.copy_(bak)

                if step % self.grad_accum == 0 or step == len(train_loader):
                    scaler.unscale_(optimizer)
                    sq_b, sq_h = 0.0, 0.0
                    all_finite = True
                    for p in self.model.parameters():
                        if p.grad is None:
                            continue
                        g_sq = float(p.grad.detach().float().pow(2).sum().item())
                        if not np.isfinite(g_sq):
                            all_finite = False
                            break
                        if id(p) in head_ids:
                            sq_h += g_sq
                        else:
                            sq_b += g_sq
                    if all_finite:
                        b_norm_sum += float(np.sqrt(sq_b))
                        h_norm_sum += float(np.sqrt(sq_h))
                        finite_grad_steps += 1

                    if self.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    global_step += 1
                    if ema_shadow is not None:
                        d_ema = min(self.ema_decay, (1.0 + global_step) / (10.0 + global_step))
                        with torch.no_grad():
                            for k, v in self.model.state_dict().items():
                                if k in ema_shadow:
                                    ema_shadow[k].mul_(d_ema).add_(v.detach().float(), alpha=1.0 - d_ema)
                    if plateau_scheduler is not None:
                        if global_step <= warmup_steps:
                            scale = min(1.0, float(global_step) / float(warmup_steps))
                            for pg, blr in zip(optimizer.param_groups, base_lrs):
                                pg["lr"] = blr * scale
                    elif scheduler is not None:
                        scheduler.step()
                    optimizer.zero_grad()

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

            avg_loss = running_loss / max(1, len(train_loader))
            avg_bce_loss = running_bce_loss / max(1, len(train_loader))
            lr_backbone_epoch = optimizer.param_groups[0]["lr"]
            lr_head_epoch = optimizer.param_groups[-1]["lr"]
            record: Dict[str, Any] = {
                "epoch": epoch,
                "train_loss": round(avg_loss, 5),
                "train_bce_loss": round(avg_bce_loss, 5),
                "grad_norm_backbone": round(b_norm_sum / max(1, finite_grad_steps), 4) if finite_grad_steps else None,
                "grad_norm_head": round(h_norm_sum / max(1, finite_grad_steps), 4) if finite_grad_steps else None,
                "lr_backbone": lr_backbone_epoch,
                "lr_head": lr_head_epoch,
                "epoch_time_sec": round(time.perf_counter() - t0, 2),
            }

            if val_loader is not None and val_labels is not None:
                live_state = None
                if ema_shadow is not None:
                    live_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                    self.model.load_state_dict(
                        {
                            k: (ema_shadow[k].to(dtype=v.dtype) if k in ema_shadow else v)
                            for k, v in live_state.items()
                        }
                    )
                try:
                    val_stats = self._eval_loader(val_loader, val_labels)
                    record.update(val_stats)
                    score = float(val_stats[self.select_metric])
                    improved = (score < best_score - 1e-5) if minimise else (score > best_score + 1e-5)
                    if improved:
                        best_score = score
                        self.best_epoch = epoch
                        bad_epochs = 0
                        if self.save_best:
                            best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                    else:
                        bad_epochs += 1
                finally:
                    if live_state is not None:
                        self.model.load_state_dict(live_state)

                if plateau_scheduler is not None and global_step >= warmup_steps:
                    prev_head_lr = optimizer.param_groups[-1]["lr"]
                    plateau_scheduler.step(score)
                    new_head_lr = optimizer.param_groups[-1]["lr"]
                    if new_head_lr < prev_head_lr - 1e-12:
                        logger.info(
                            "ReduceLROnPlateau triggered after epoch %d: head_lr %.2e -> %.2e | backbone_lr %.2e -> %.2e",
                            epoch,
                            prev_head_lr,
                            new_head_lr,
                            lr_backbone_epoch,
                            optimizer.param_groups[0]["lr"],
                        )

                logger.info(
                    "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_macro_05=%.4f | val_macro_tuned=%.4f | P_g=%.4f R_g=%.4f | (%.1fs)",
                    epoch,
                    self.epochs,
                    avg_loss,
                    val_stats["val_loss"],
                    val_stats["val_macro_f1_05"],
                    val_stats["val_macro_f1_tuned"],
                    val_stats["val_macro_precision_global"],
                    val_stats["val_macro_recall_global"],
                    record["epoch_time_sec"],
                )
            else:
                logger.info("Epoch %d/%d | train_loss=%.4f (%.1fs)", epoch, self.epochs, avg_loss, record["epoch_time_sec"])

            self.history.append(record)
            if self.early_stopping_patience is not None and bad_epochs >= self.early_stopping_patience:
                logger.info("Early stopping triggered at epoch %d (best epoch=%s).", epoch, self.best_epoch)
                break

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        total_train_sec = round(time.perf_counter() - train_wall_t0, 3)
        epochs_ran = len(self.history)
        self.efficiency_stats = {
            "gpu_name": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "CPU",
            "total_params": sum(p.numel() for p in self.model.parameters()),
            "trainable_params": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            "head_params": sum(p.numel() for p in head_params_list),
            "total_train_sec": total_train_sec,
            "epochs_ran": epochs_ran,
            "avg_epoch_sec": round(total_train_sec / max(1, epochs_ran), 3),
            "train_samples_per_sec": round((len(train_texts) * epochs_ran) / max(1e-6, total_train_sec), 2),
            "peak_train_gpu_mem_mb": round(
                torch.cuda.max_memory_allocated(self.device) / (1024 ** 2), 1
            )
            if self.device.type == "cuda"
            else 0.0,
        }
        if tapt_sec is not None:
            self.efficiency_stats["tapt_sec"] = tapt_sec
            self.efficiency_stats["tapt_final_loss"] = tapt_loss

        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
            logger.info("Restored best checkpoint from epoch %s (%s=%.4f).", self.best_epoch, self.select_metric, best_score)

        return self

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        self.model.eval()
        ds = _TorchTweetDataset(texts, None, self.tokenizer, self.max_length)
        loader = DataLoader(ds, batch_size=self.eval_batch_size, shuffle=False)
        all_probs = []

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                    logits = self._logits(input_ids, attention_mask)
                    probs = torch.sigmoid(logits.float()).cpu().numpy()
                    all_probs.append(probs)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.last_infer_sec = round(time.perf_counter() - t0, 4)

        return np.vstack(all_probs)

    def save(self, output_path: Union[str, Path]) -> None:
        p = Path(output_path)
        p.mkdir(parents=True, exist_ok=True)
        if self.custom_head:
            torch.save(self.model.state_dict(), p / "pooled_encoder.pt")
            (p / "head_config.json").write_text(
                json.dumps(
                    {
                        "model_name": self.model_name,
                        "pooling": self.pooling,
                        "msd_samples": self.msd_samples,
                        "msd_p": self.msd_p,
                        "attn_dim": self.attn_dim,
                        "force_custom_head": self.force_custom_head,
                        "use_last4_layers": self.use_last4_layers,
                        "label_interaction": self.label_interaction,
                        "label_hidden_dim": self.label_hidden_dim,
                        "label_dropout": self.label_dropout,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        else:
            self.model.save_pretrained(p)
        self.tokenizer.save_pretrained(p)

    def load(self, model_path: Union[str, Path]) -> None:
        p = Path(model_path)
        if self.custom_head:
            self.model.load_state_dict(torch.load(p / "pooled_encoder.pt", map_location=self.device))
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(p).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(p)
