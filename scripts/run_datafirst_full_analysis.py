"""Full Pure-CPU Analysis for the Data-First Pure-BERT System (S0 -> S1 -> S2 -> S3 -> S4a vs S4).

Data-First Spine (TweetErrorFixCleaner enabled from Step 1, 100% single-factor-at-a-time):
  S0  : b_s0_stock_bce          (Raw text, Stock BertPooler tanh + Uniform LR + BCE)
  S1  : bf_s0c_errfix_stock     (+ TweetErrorFixCleaner ONLY -> targets G2)
  S2  : bf_s1_errfix_head       (+ Direct Linear Head + DiffLR 25x -> targets G1)
  S3  : bf_s2_errfix_hyb_wbce   (+ LLRD 0.95 + ResidualHybridPool + MSD K=5 + Soft W-BCE -> targets G1, G3)
  S4a : bf_2_errfix_cleaner Raw (+ Warmup EMA 0.995, Raw @ 0.50 -> targets Flat Minimum / Drift)
  S4  : bf_2_errfix_cleaner Deb (+ ValNLL Bayes Prior De-Bias beta*=0.657 @ 0.50 -> targets G4 Calibration)

Computes ALL metrics on validation_2020 (N=573), test_2020 (N=573), and test_2021 (N=1,679),
deep S4a vs S4 decision audit, 19-class audit, 17-slice progression, 6-state sample modes,
linguistic polysemy triggers, controlled hypothesis verification (including rejected branches),
and real qualitative tweet tracking across all 6 checkpoints.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import analyze_bert_research as abr  # noqa: E402
import run_val_error_analysis_6stage as ea  # noqa: E402

ROOT = ea.ROOT
DATA_DIR = ea.DATA_DIR
OUT_DIR = ea.OUT_DIR
LABELS = ea.LABELS
SHORT_LABELS = ea.SHORT_LABELS

SPINE = [
    ("S0", "b_s0_stock_bce", "raw", "Baseline gốc (Raw text, BertPooler tanh + BCE)"),
    ("S1", "bf_s0c_errfix_stock", "raw", "+ TweetErrorFixCleaner ngay bước đầu (G2)"),
    ("S2", "bf_s1_errfix_head", "raw", "+ Gỡ BertPooler (tanh) & Direct Head + DiffLR 25x (G1)"),
    ("S3", "bf_s2_errfix_hyb_wbce", "deb", "+ LLRD 0.95 + HybridPool + MSD (K=5) + Soft W-BCE (G1, G3)"),
    ("S4a", "bf_2_errfix_cleaner", "raw", "+ Warmup EMA 0.995 (Raw @ 0.50, chưa De-Bias)"),
    ("S4", "bf_2_errfix_cleaner", "deb", "+ Warmup EMA 0.995 + ValNLL Bayes Prior De-Bias β*=0.657 (G4)"),
]

CONTROLS_AND_REJECTED = [
    ("F1_cleanv1", "bf_1_10ep_valf1", "deb", "Control: F2 cấu trúc nhưng dùng Cleaner v1"),
    ("B6_ema_v1", "bc_s6_ema_only", "deb", "Control: Cleaner v1 + EMA (no Last-4)"),
    ("B6_last4", "bc_s6_last4_ema", "deb", "Rejected: + Last-4 Layer Fusion"),
    ("F3_zlpr", "bf_3_zlpr", "raw", "Rejected: ZLPR Ranking Loss"),
    ("F5_fgm", "bf_5_wbce_fgm", "deb", "Rejected: + FGM Adversarial (eps=0.5)"),
    ("F7_cased", "bf_7_cased_wbce_fgm", "deb", "Rejected: bert-base-cased"),
    ("TAPT20", "bc_s7_tapt20", "deb", "Rejected: TAPT 20ep MLM (4.5K tweets)"),
    ("B15_1", "b15_1_errfix_15ep", "deb", "Rejected: Train dài 15ep / patience=5"),
    ("B15_6_bce", "b15_6_tapt20_bce_15ep", "raw", "Rejected: Pure BCE + TAPT 15ep"),
    ("HF_Cardiff", "tw_pub_cardiffnlp_raw", "raw", "External Ref: CardiffNLP HF (90M tweets)"),
]


def load_full_art(rname: str) -> Dict[str, Any]:
    rdir = OUT_DIR / rname
    ms = json.loads((rdir / "metrics_summary.json").read_text(encoding="utf-8"))
    vp = json.loads((rdir / "val_probabilities.json").read_text(encoding="utf-8"))
    tp = json.loads((rdir / "test_predictions.json").read_text(encoding="utf-8"))
    mc = (ms.get("config") or {}).get("model") or {}
    lpw = abr.compute_log_pw(mc)

    yv = np.asarray(vp["y_true"], dtype=int)
    pv_raw = np.asarray(vp["y_probs_raw"], dtype=float)
    beta = abr.fit_beta(abr.p2z(pv_raw), yv, lpw)

    def _deb(p_raw: np.ndarray) -> np.ndarray:
        if lpw is None:
            return p_raw.copy()
        return abr.sig(abr.p2z(p_raw) - beta * lpw.reshape(1, -1))

    y20 = np.asarray(tp["test_2020"]["y_true"], dtype=int)
    p20_raw = np.asarray(tp["test_2020"].get("y_probs_raw", tp["test_2020"].get("y_probs")), dtype=float)
    y21 = np.asarray(tp["test_2021"]["y_true"], dtype=int)
    p21_raw = np.asarray(tp["test_2021"].get("y_probs_raw", tp["test_2021"].get("y_probs")), dtype=float)

    eff = ms.get("efficiency") or {}
    hist = ms.get("training_history") or []
    return {
        "run_name": rname,
        "best_epoch": ms.get("best_epoch"),
        "total_epochs": len(hist),
        "beta": round(float(beta), 4),
        "preprocessor": (ms.get("config") or {}).get("preprocessor"),
        "eff": eff,
        "y_val": yv,
        "p_val_raw": pv_raw,
        "p_val_deb": _deb(pv_raw),
        "y_t20": y20,
        "p_t20_raw": p20_raw,
        "p_t20_deb": _deb(p20_raw),
        "y_t21": y21,
        "p_t21_raw": p21_raw,
        "p_t21_deb": _deb(p21_raw),
    }


def sample_modes(yt: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    pr = (probs >= 0.5).astype(int)
    tp = ((pr == 1) & (yt == 1)).sum(axis=1)
    fp = ((pr == 1) & (yt == 0)).sum(axis=1)
    fn = ((pr == 0) & (yt == 1)).sum(axis=1)
    empty = pr.sum(axis=1) == 0
    exact = (fp == 0) & (fn == 0)
    under = (~empty) & (fp == 0) & (fn > 0)
    over = (~empty) & (fp > 0) & (fn == 0)
    partial = (~empty) & (fp > 0) & (fn > 0) & (tp > 0)
    disjoint = (~empty) & (tp == 0)
    n = len(yt)
    return {
        "exact": int(exact.sum()),
        "exact_pct": round(100.0 * exact.sum() / n, 2),
        "under_fn": int(under.sum()),
        "under_fn_pct": round(100.0 * under.sum() / n, 2),
        "over_fp": int(over.sum()),
        "over_fp_pct": round(100.0 * over.sum() / n, 2),
        "partial_mix": int(partial.sum()),
        "partial_mix_pct": round(100.0 * partial.sum() / n, 2),
        "empty": int(empty.sum()),
        "empty_pct": round(100.0 * empty.sum() / n, 2),
        "disjoint": int(disjoint.sum()),
        "disjoint_pct": round(100.0 * disjoint.sum() / n, 2),
    }


def main() -> None:
    train_rows = ea.load_jsonl(DATA_DIR / "train_2020.jsonl")
    val_rows = ea.load_jsonl(DATA_DIR / "validation_2020.jsonl")
    t21_rows = ea.load_jsonl(DATA_DIR / "test_2021.jsonl")

    y_val = np.asarray([r["label"] for r in val_rows], dtype=int)
    y_t21 = np.asarray([r["label"] for r in t21_rows], dtype=int)
    sup_t21 = y_t21.sum(axis=0)
    tiers = {
        "head": [i for i in range(19) if sup_t21[i] >= 200],
        "mid": [i for i in range(19) if 50 <= sup_t21[i] < 200],
        "tail": [i for i in range(19) if sup_t21[i] < 50],
    }

    # Train vocab & features on val_2020 and test_2021
    tok_cnt = Counter()
    for r in train_rows:
        txt = ea.RE_URL.sub(" ", ea.RE_USER.sub(" ", r["text"]))
        for w in ea.RE_WORD.findall(txt):
            if len(w) >= 3:
                tok_cnt[w.lower()] += 1
    train_vocab = {w for w, c in tok_cnt.items() if c >= 2}
    val_feats = ea.extract_features(val_rows, train_vocab)
    t21_feats = ea.extract_features(t21_rows, train_vocab)

    arts = {}
    for _, rname, _, _ in SPINE + CONTROLS_AND_REJECTED:
        if rname not in arts and (OUT_DIR / rname / "metrics_summary.json").exists():
            arts[rname] = load_full_art(rname)

    # 1. Spine Summary Table (val_2020, test_2020, test_2021)
    spine_summary = []
    for code, rname, mode, desc in SPINE:
        a = arts[rname]
        mv = ea.compute_core_metrics(a["y_val"], a["p_val_" + mode], 0.5, tiers)
        m20 = ea.compute_core_metrics(a["y_t20"], a["p_t20_" + mode], 0.5, tiers)
        m21 = ea.compute_core_metrics(a["y_t21"], a["p_t21_" + mode], 0.5, tiers)
        spine_summary.append(
            {
                "stage": code,
                "run_name": rname,
                "mode": mode,
                "desc": desc,
                "best_epoch": a["best_epoch"],
                "total_epochs": a["total_epochs"],
                "beta": a["beta"] if mode == "deb" else 0.0,
                "ms_per_tweet": a["eff"].get("inference_ms_per_sample"),
                "train_sec": a["eff"].get("train_seconds"),
                "val": mv,
                "t20": m20,
                "t21": m21,
                "val_modes": sample_modes(a["y_val"], a["p_val_" + mode]),
                "t21_modes": sample_modes(a["y_t21"], a["p_t21_" + mode]),
                "drift_ma_pt": round((m21["macro_f1"] - m20["macro_f1"]) * 100, 2),
                "drift_mi_pt": round((m21["micro_f1"] - m20["micro_f1"]) * 100, 2),
            }
        )

    # 2. Deep S4a (Raw) vs S4 (De-Biased) Head-to-Head Audit
    a_f2 = arts["bf_2_errfix_cleaner"]
    s4a_vs_s4 = {}
    for sp_name, y_sp, p_raw, p_deb in [
        ("val_2020", a_f2["y_val"], a_f2["p_val_raw"], a_f2["p_val_deb"]),
        ("test_2020", a_f2["y_t20"], a_f2["p_t20_raw"], a_f2["p_t20_deb"]),
        ("test_2021", a_f2["y_t21"], a_f2["p_t21_raw"], a_f2["p_t21_deb"]),
    ]:
        pr_a = (p_raw >= 0.5).astype(int)
        pr_b = (p_deb >= 0.5).astype(int)
        mc = ea.mcnemar_cells(y_sp, pr_a, pr_b)
        bt = ea.paired_bootstrap_macro_f1(y_sp, pr_a, pr_b, n_boot=2000)
        # Per-class delta S4 - S4a
        ma_a = ea.compute_core_metrics(y_sp, p_raw, 0.5, tiers)
        ma_b = ea.compute_core_metrics(y_sp, p_deb, 0.5, tiers)
        cls_diffs = []
        for c_idx, lbl in enumerate(LABELS):
            sl = SHORT_LABELS[lbl]
            cls_diffs.append(
                {
                    "class": sl,
                    "tier": "Head" if c_idx in tiers["head"] else ("Mid" if c_idx in tiers["mid"] else "Tail"),
                    "s4a_f1": ma_a["per_class_f1"][sl],
                    "s4_f1": ma_b["per_class_f1"][sl],
                    "delta_f1_pt": round((ma_b["per_class_f1"][sl] - ma_a["per_class_f1"][sl]) * 100, 2),
                    "s4a_fp": ma_a["per_class_fp"][sl],
                    "s4_fp": ma_b["per_class_fp"][sl],
                    "s4a_fn": ma_a["per_class_fn"][sl],
                    "s4_fn": ma_b["per_class_fn"][sl],
                }
            )
        s4a_vs_s4[sp_name] = {
            "mcnemar": mc,
            "bootstrap_macro_f1": bt,
            "s4a": ma_a,
            "s4": ma_b,
            "s4a_modes": sample_modes(y_sp, p_raw),
            "s4_modes": sample_modes(y_sp, p_deb),
            "per_class": cls_diffs,
        }

    # 3. Step-by-Step Controlled Gap Verification (McNemar + Bootstrap + Target Slice Proof)
    step_pairs = [
        ("S0->S1 (G2: Data-First Clean)", "b_s0_stock_bce", "raw", "bf_s0c_errfix_stock", "raw"),
        ("S1->S2 (G1: Head + DiffLR 25x)", "bf_s0c_errfix_stock", "raw", "bf_s1_errfix_head", "raw"),
        ("S2->S3 (G1/G3: Hyb+MSD+W-BCE)", "bf_s1_errfix_head", "raw", "bf_s2_errfix_hyb_wbce", "deb"),
        ("S3->S4a (Flat Min: Warmup EMA)", "bf_s2_errfix_hyb_wbce", "deb", "bf_2_errfix_cleaner", "raw"),
        ("S4a->S4 (G4: Prior De-Bias β*)", "bf_2_errfix_cleaner", "raw", "bf_2_errfix_cleaner", "deb"),
        ("S3->S4 (Combined EMA + De-Bias)", "bf_s2_errfix_hyb_wbce", "deb", "bf_2_errfix_cleaner", "deb"),
        ("End-to-End S0->S4a (Raw)", "b_s0_stock_bce", "raw", "bf_2_errfix_cleaner", "raw"),
        ("End-to-End S0->S4 (De-Biased)", "b_s0_stock_bce", "raw", "bf_2_errfix_cleaner", "deb"),
    ]
    step_stats = []
    for name, ra, ma, rb, mb in step_pairs:
        aa, ab = arts[ra], arts[rb]
        mc_v = ea.mcnemar_cells(y_val, (aa["p_val_" + ma] >= 0.5).astype(int), (ab["p_val_" + mb] >= 0.5).astype(int))
        mc_t = ea.mcnemar_cells(y_t21, (aa["p_t21_" + ma] >= 0.5).astype(int), (ab["p_t21_" + mb] >= 0.5).astype(int))
        bt_t = ea.paired_bootstrap_macro_f1(y_t21, (aa["p_t21_" + ma] >= 0.5).astype(int), (ab["p_t21_" + mb] >= 0.5).astype(int), n_boot=2000)
        step_stats.append({"step": name, "val_mcnemar": mc_v, "t21_mcnemar": mc_t, "t21_bootstrap_ma": bt_t})

    # 4. Slice-Based Progression across the NEW Data-First Spine on val_2020 & test_2021
    def build_slice_table(yt: np.ndarray, feats: Dict[str, np.ndarray], p_key: str) -> List[Dict[str, Any]]:
        tc = yt.sum(axis=1)
        defs = [
            ("Card: c=1", tc == 1),
            ("Card: c=2", tc == 2),
            ("Card: c>=3", tc >= 3),
            ("Len: Short (<=12w)", feats["n_words"] <= 12),
            ("Len: Med (13-28w)", (feats["n_words"] >= 13) & (feats["n_words"] <= 28)),
            ("Len: Long (>=29w)", feats["n_words"] >= 29),
            ("Entity: None (0)", feats["n_ent"] == 0),
            ("Entity: Single (1)", feats["n_ent"] == 1),
            ("Entity: Multi (>=2)", feats["n_ent"] >= 2),
            ("Surface: {{URL}}", feats["has_url"]),
            ("Surface: URL+Short", feats["has_url"] & (feats["n_words"] <= 12)),
            ("Surface: {{USERNAME}}", feats["has_user"]),
            ("Hashtag: #PascalCase", feats["has_pascal_ht"]),
            ("Noise: Emoji/Non-ASCII", feats["has_non_ascii"]),
            ("Novelty: High OOV >30%", feats["oov_rate"] > 0.30),
            ("Ling: Negation", feats["has_neg"]),
            ("Ling: Expressive/CAPS", feats["has_expressive"]),
        ]
        out_rows = []
        for sname, smask in defs:
            row = {"slice": sname, "n": int(smask.sum()), "pct": round(100.0 * smask.sum() / len(yt), 1)}
            for code, rname, mode, _ in SPINE:
                res = ea.eval_slice(yt, arts[rname][f"{p_key}_{mode}"], smask)
                row[f"{code}_mi"] = res["micro_f1"]
                row[f"{code}_em"] = res["exact_match"]
            row["delta_s1_s0_pt"] = round((row["S1_mi"] - row["S0_mi"]) * 100, 2)
            row["delta_s4a_s0_pt"] = round((row["S4a_mi"] - row["S0_mi"]) * 100, 2)
            row["delta_s4_s0_pt"] = round((row["S4_mi"] - row["S0_mi"]) * 100, 2)
            out_rows.append(row)
        return out_rows

    val_slices = build_slice_table(y_val, val_feats, "p_val")
    t21_slices = build_slice_table(y_t21, t21_feats, "p_t21")

    # 5. Rejected / Control runs summary
    rejected_summary = []
    for code, rname, mode, desc in CONTROLS_AND_REJECTED:
        if rname not in arts:
            continue
        a = arts[rname]
        mv = ea.compute_core_metrics(a["y_val"], a["p_val_" + mode], 0.5, tiers)
        m21 = ea.compute_core_metrics(a["y_t21"], a["p_t21_" + mode], 0.5, tiers)
        rejected_summary.append(
            {
                "code": code,
                "run_name": rname,
                "desc": desc,
                "best_epoch": a["best_epoch"],
                "val_mi": mv["micro_f1"],
                "val_ma": mv["macro_f1"],
                "t21_mi": m21["micro_f1"],
                "t21_ma": m21["macro_f1"],
                "t21_em": m21["exact_match"],
                "t21_ece": m21["micro_ece"],
                "t21_err": m21["errors"],
            }
        )

    # 6. Qualitative real tweet tracking on test_2021 across S0 -> S1 -> S2 -> S3 -> S4a -> S4
    qual_idxs = [46, 48, 51, 105, 154, 179, 212, 8, 13]
    qual_cases = []
    for idx in qual_idxs:
        txt = t21_rows[idx]["text"]
        gt = [SHORT_LABELS[LABELS[c]] for c in np.where(y_t21[idx] == 1)[0]]
        stage_preds = {}
        for code, rname, mode, _ in SPINE:
            p = arts[rname]["p_t21_" + mode][idx]
            on = [f"{SHORT_LABELS[LABELS[c]]}({p[c]:.2f})" for c in np.where(p >= 0.5)[0]]
            stage_preds[code] = on if on else ["[]"]
        qual_cases.append({"idx": idx, "gt": gt, "text": txt, "preds": stage_preds})

    out_payload = {
        "tiers": {k: [SHORT_LABELS[LABELS[i]] for i in v] for k, v in tiers.items()},
        "spine_summary": spine_summary,
        "s4a_vs_s4": s4a_vs_s4,
        "step_stats": step_stats,
        "val_slices": val_slices,
        "t21_slices": t21_slices,
        "rejected_summary": rejected_summary,
        "qual_cases": qual_cases,
    }
    out_json = OUT_DIR / "datafirst_full_report_data.json"
    out_json.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact console summary for verification
    print("=== 1. DATA-FIRST SPINE SUMMARY ===")
    for s in spine_summary:
        mv, m21 = s["val"], s["t21"]
        print(
            "{:4s} ep={:2d}/{:2d} b={:.3f} ms={} | VAL Mi={:.4f} Ma={:.4f} EM={:.3f} ECE={:.4f} Err={:3d} | "
            "T21 Mi={:.4f} Ma={:.4f} EM={:.4f} JI={:.4f} mAP={:.3f}/{:.3f} ECE={:.4f} Err={:4d}({}FP/{}FN) Emp={:3d} H/M/T={:.3f}/{:.3f}/{:.3f} DriftMa={:+.2f}".format(
                s["stage"], s["best_epoch"], s["total_epochs"], s["beta"], s["ms_per_tweet"],
                mv["micro_f1"], mv["macro_f1"], mv["exact_match"], mv["micro_ece"], mv["errors"],
                m21["micro_f1"], m21["macro_f1"], m21["exact_match"], m21["jaccard"], m21["map_micro"], m21["map_macro"],
                m21["micro_ece"], m21["errors"], m21["fp"], m21["fn"], m21["empty_preds"],
                m21["head_f1"], m21["mid_f1"], m21["tail_f1"], s["drift_ma_pt"]
            )
        )

    print("\n=== 2. S4a (RAW) vs S4 (DE-BIASED) HEAD-TO-HEAD ===")
    for sp in ("val_2020", "test_2020", "test_2021"):
        b = s4a_vs_s4[sp]
        print(
            "  {:9s} | Ma {:.4f}->{:.4f} ({:+.2f}) | Mi {:.4f}->{:.4f} ({:+.2f}) | EM {:.2f}%->{:.2f}% | "
            "ECE {:.4f}->{:.4f} | Err {}->{} ({:+d}) | FP {}->{} ({:+d}) | FN {}->{} ({:+d}) | McNemar p={:.5f} | BootMa={:+.4f} [{:+.4f},{:+.4f}]".format(
                sp,
                b["s4a"]["macro_f1"], b["s4"]["macro_f1"], (b["s4"]["macro_f1"] - b["s4a"]["macro_f1"]) * 100,
                b["s4a"]["micro_f1"], b["s4"]["micro_f1"], (b["s4"]["micro_f1"] - b["s4a"]["micro_f1"]) * 100,
                b["s4a"]["exact_match"] * 100, b["s4"]["exact_match"] * 100,
                b["s4a"]["micro_ece"], b["s4"]["micro_ece"],
                b["s4a"]["errors"], b["s4"]["errors"], b["s4"]["errors"] - b["s4a"]["errors"],
                b["s4a"]["fp"], b["s4"]["fp"], b["s4"]["fp"] - b["s4a"]["fp"],
                b["s4a"]["fn"], b["s4"]["fn"], b["s4"]["fn"] - b["s4a"]["fn"],
                b["mcnemar"]["p_value"], b["bootstrap_macro_f1"]["mean_diff"],
                b["bootstrap_macro_f1"]["ci_low"], b["bootstrap_macro_f1"]["ci_high"],
            )
        )

    print("\n=== 3. STEP-BY-STEP STATISTICAL TESTS ===")
    for st in step_stats:
        print(
            "  {:34s} | val net={:+3d} p={:.4f} | t21 net={:+4d} chi2={:6.2f} p={:.5f} | t21 bootMa={:+.4f} [{:+.4f},{:+.4f}]".format(
                st["step"], st["val_mcnemar"]["net_cells"], st["val_mcnemar"]["p_value"],
                st["t21_mcnemar"]["net_cells"], st["t21_mcnemar"]["chi2"], st["t21_mcnemar"]["p_value"],
                st["t21_bootstrap_ma"]["mean_diff"], st["t21_bootstrap_ma"]["ci_low"], st["t21_bootstrap_ma"]["ci_high"],
            )
        )

    print("\n=== 4. KEY DATA-FIRST SLICE GAINS (S0 -> S1 -> S2 -> S3 -> S4a -> S4 on val_2020) ===")
    for r in val_slices:
        print(
            "  {:24s} (n={:3d}) | S0={:.3f} S1={:.3f}({:+.1f}) S2={:.3f} S3={:.3f} S4a={:.3f} S4={:.3f} (S4-S0={:+.1f})".format(
                r["slice"], r["n"], r["S0_mi"], r["S1_mi"], r["delta_s1_s0_pt"], r["S2_mi"], r["S3_mi"], r["S4a_mi"], r["S4_mi"], r["delta_s4_s0_pt"]
            )
        )

    print("\n=== 5. QUALITATIVE REAL TWEETS (test_2021) ===")
    for q in qual_cases:
        print(f"  Idx {q['idx']:3d} GT={q['gt']} | S0={q['preds']['S0']} -> S1={q['preds']['S1']} -> S3={q['preds']['S3']} -> S4a={q['preds']['S4a']} -> S4={q['preds']['S4']}")

    print(f"\nSaved: {out_json}")


if __name__ == "__main__":
    main()
