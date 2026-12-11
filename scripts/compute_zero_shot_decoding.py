#!/usr/bin/env python3
"""
Zero-shot cross-embryo single-cell shape sequencing benchmark (Table 2 and Figure 6e,f).

Trains class-weighted Random Forest classifiers exclusively on Astec-Phmamm1
post-112-cell clonal shape sequences (S_0 .. S_8 across horizons H = 1 .. 48,
frames 33 .. 90) and evaluates zero-shot on unseen Astec-Phmamm5 (frames 33 .. 90)
without spatial coordinates, cell volume, neighbor context, or spatial registration.
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.paths import BENCHMARKS_DIR, DATA_DIR, log_stage


def build_ancestor_table(df_in: pd.DataFrame, pmap: dict, h_max: int = 48) -> np.ndarray:
    rmap = {(int(r.fr), int(r.id)): i for i, r in enumerate(df_in[["fr", "id"]].itertuples(index=False))}
    anc = np.zeros((len(df_in), h_max), dtype=np.int32)
    for i, r in enumerate(df_in[["fr", "id"]].itertuples(index=False)):
        curr = (int(r.fr), int(r.id))
        for h in range(h_max):
            anc[i, h] = rmap.get(curr, i)
            if curr in pmap:
                curr = pmap[curr]
    return anc


def main() -> None:
    log_stage("Loading Astec-Phmamm1 (train) and Astec-Phmamm5 (zero-shot test) shape tables...")
    s8_cols = [f"S{l}" for l in range(9)]
    gl6 = ["Endoderm", "Notochord", "Epidermis", "Neural Plate", "Muscle / Trunk Mesoderm", "Mesenchyme"]

    df1 = pd.read_parquet(DATA_DIR / "clean_emb1_master.parquet", columns=["fr", "id", "cx", "cy", "cz", "germ_layer"] + s8_cols)
    df5 = pd.read_parquet(DATA_DIR / "clean_emb5_master.parquet", columns=["fr", "id", "cx", "cy", "cz", "germ_layer"] + s8_cols)

    lin1 = pd.read_csv(DATA_DIR / "lineage_emb1.csv", sep=r"\s+")
    pm1 = {(int(r.frp1), int(r.ch)): (int(r.fr), int(r.id)) for r in lin1.itertuples(index=False)}
    lin5 = pd.read_csv(DATA_DIR / "lineage_emb5.csv", sep=r"\s+")
    pm5 = {(int(r.frp1) + 1, int(r.ch)): (int(r.fr) + 1, int(r.id)) for r in lin5.itertuples(index=False)}

    scaler = StandardScaler().fit(df1[s8_cols].values)
    z1 = scaler.transform(df1[s8_cols].values).astype(np.float32)
    z5 = scaler.transform(df5[s8_cols].values).astype(np.float32)

    h_max = 48
    anc1 = build_ancestor_table(df1, pm1, h_max)
    anc5 = build_ancestor_table(df5, pm5, h_max)

    idx_tr = np.where((df1["fr"].between(33, 90)) & (df1["germ_layer"].isin(gl6)))[0]
    idx_te = np.where((df5["fr"].between(33, 90)) & (df5["germ_layer"].isin(gl6)))[0]
    y_tr = df1.loc[idx_tr, "germ_layer"].values
    y_te = df5.loc[idx_te, "germ_layer"].values

    dt_min = 4.70 * 60.0 / 191.0
    h_list = [1, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48]
    results = {}

    for h in h_list:
        x_tr = z1[anc1[idx_tr, :h]].reshape(len(idx_tr), -1)
        x_te = z5[anc5[idx_te, :h]].reshape(len(idx_te), -1)
        rf = RandomForestClassifier(
            n_estimators=180, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
        ).fit(x_tr, y_tr)
        pred = rf.predict(x_te)
        prob = rf.predict_proba(x_te)
        cls_rf = list(rf.classes_)
        per_auc = {c: round(float(roc_auc_score((y_te == c).astype(int), prob[:, i])), 3) for i, c in enumerate(cls_rf)}
        acc = round(100.0 * float(accuracy_score(y_te, pred)), 2)
        bal = round(100.0 * float(balanced_accuracy_score(y_te, pred)), 2)
        m_auc = round(float(np.mean(list(per_auc.values()))), 3)
        w_min = round((h - 1) * dt_min, 1)
        results[str(h)] = {
            "window_min": w_min,
            "self_acc": acc,
            "self_bal": bal,
            "self_macro_auc": m_auc,
            "per_tissue_auc": per_auc,
        }
        print(f"  H={h:2d} ({w_min:4.1f} min) | Raw={acc:5.2f}% | Bal={bal:5.2f}% | MacroAUC={m_auc:.3f}")

    out_p = BENCHMARKS_DIR / "paper1_pure_self_only_stats.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump({"sweep": results, "n_train": int(len(idx_tr)), "n_test": int(len(idx_te))}, f, indent=2)
    log_stage(f"Saved zero-shot decoding statistics to {out_p}")


if __name__ == "__main__":
    main()
