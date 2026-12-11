#!/usr/bin/env python3
"""
Completed cell-cycle lap summary control (1 biological cell cycle = 1 sample).

Collapses each post-112-cell birth-to-division cycle into a single time-free
shape summary vector (mean, standard deviation, 10th/50th/90th percentiles,
interdecile swing, and four normalized cell-cycle phase quartiles of S_0 .. S_8,
excluding cell volume, spatial coordinates, and cycle duration), trains on
Astec-Phmamm1, and evaluates zero-shot on unseen Astec-Phmamm5.
"""

from collections import defaultdict
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.paths import DATA_DIR, log_stage


def build_neighbor_context(df_in: pd.DataFrame, x_in: np.ndarray) -> np.ndarray:
    nb = np.zeros_like(x_in)
    for _, grp in df_in.groupby("fr"):
        ixs = grp.index.values
        coords = grp[["cx", "cy", "cz"]].values
        k = min(7, len(ixs))
        ds, nn = cKDTree(coords).query(coords, k=k)
        w = 1.0 / (ds[:, 1:] + 1e-6)
        w /= w.sum(axis=1, keepdims=True)
        nb[ixs] = np.einsum("ij,ijk->ik", w, x_in[ixs[nn[:, 1:]]])
    return nb


def extract_cell_laps(df_in: pd.DataFrame, pmap: dict, max_fr: int) -> list:
    ch_map = defaultdict(list)
    for ch_k, p_k in pmap.items():
        if ch_k[0] <= max_fr and p_k[0] <= max_fr:
            ch_map[p_k].append(ch_k)

    sub = df_in[df_in["fr"] <= max_fr]
    rmap = {(int(r.fr), int(r.id)): i for i, r in enumerate(df_in[["fr", "id"]].itertuples(index=False))}

    starts = []
    for r in sub[["fr", "id"]].itertuples(index=False):
        k = (int(r.fr), int(r.id))
        p = pmap.get(k)
        if p is None or len(ch_map.get(p, [])) != 1:
            starts.append(k)

    laps = []
    for st in sorted(starts):
        chain = [st]
        curr = st
        while len(ch_map.get(curr, [])) == 1:
            curr = ch_map[curr][0]
            chain.append(curr)
        divided_at_end = len(ch_map.get(chain[-1], [])) >= 2
        born_from_div = (pmap.get(st) is not None) and (len(ch_map.get(pmap[st], [])) >= 2)
        row_idxs = [rmap[k] for k in chain if k in rmap]
        if not row_idxs:
            continue
        laps.append({
            "t_start": chain[0][0],
            "t_end": chain[-1][0],
            "len": len(row_idxs),
            "complete_lap": born_from_div and divided_at_end,
            "gl": df_in.iloc[row_idxs[-1]]["germ_layer"],
            "idxs": np.array(row_idxs, dtype=int),
        })
    return laps


def summarize_laps(laps, z_self, z_nb, gl6, min_end_fr=33, min_len=6, only_complete=False):
    x_snap_s, x_lap_s, x_lap_sn, y, lens = [], [], [], [], []
    rng = np.random.default_rng(42)
    for lp in laps:
        if lp["gl"] not in gl6 or lp["t_end"] < min_end_fr or lp["len"] < min_len:
            continue
        if only_complete and not lp["complete_lap"]:
            continue
        ixs = lp["idxs"]
        zs = z_self[ixs]
        zn = z_nb[ixs]
        mid_i = int(rng.integers(0, len(ixs)))
        x_snap_s.append(zs[mid_i])

        q_edges = np.linspace(0, len(zs), 5).astype(int)
        phase_s = np.hstack([zs[q_edges[b]:max(q_edges[b + 1], q_edges[b] + 1)].mean(axis=0) for b in range(4)])
        phase_n = np.hstack([zn[q_edges[b]:max(q_edges[b + 1], q_edges[b] + 1)].mean(axis=0) for b in range(4)])

        p10_s, p50_s, p90_s = np.percentile(zs, [10, 50, 90], axis=0)
        p10_n, p50_n, p90_n = np.percentile(zn, [10, 50, 90], axis=0)
        feat_s = np.hstack([zs.mean(0), zs.std(0), p10_s, p50_s, p90_s, p90_s - p10_s, phase_s])
        feat_n = np.hstack([zn.mean(0), zn.std(0), p10_n, p50_n, p90_n, p90_n - p10_n, phase_n])

        x_lap_s.append(feat_s)
        x_lap_sn.append(np.hstack([feat_s, feat_n]))
        y.append(lp["gl"])
        lens.append(lp["len"])
    return np.array(x_snap_s), np.array(x_lap_s), np.array(x_lap_sn), np.array(y), np.array(lens)


def main() -> None:
    log_stage("Evaluating 1-cell = 1-lap time-free zero-shot control (Astec-Phmamm1 -> Astec-Phmamm5)...")
    s8_cols = [f"S{l}" for l in range(9)]
    gl6 = ["Endoderm", "Notochord", "Epidermis", "Neural Plate", "Muscle / Trunk Mesoderm", "Mesenchyme"]

    df1 = pd.read_parquet(DATA_DIR / "clean_emb1_master.parquet", columns=["fr", "id", "cx", "cy", "cz", "germ_layer"] + s8_cols)
    df5 = pd.read_parquet(DATA_DIR / "clean_emb5_master.parquet", columns=["fr", "id", "cx", "cy", "cz", "germ_layer"] + s8_cols)

    lin1 = pd.read_csv(DATA_DIR / "lineage_emb1.csv", sep=r"\s+")
    pm1 = {(int(r.frp1), int(r.ch)): (int(r.fr), int(r.id)) for r in lin1.itertuples(index=False)}
    for fn in range(181, 193):
        p_df, c_df = df1[df1["fr"] == fn - 1], df1[df1["fr"] == fn]
        _, ix = cKDTree(p_df[["cx", "cy", "cz"]].values).query(c_df[["cx", "cy", "cz"]].values)
        for cid, pi in zip(c_df["id"].values, ix):
            pm1[(fn, int(cid))] = (fn - 1, int(p_df["id"].values[pi]))

    lin5 = pd.read_csv(DATA_DIR / "lineage_emb5.csv", sep=r"\s+")
    pm5 = {(int(r.frp1) + 1, int(r.ch)): (int(r.fr) + 1, int(r.id)) for r in lin5.itertuples(index=False)}

    scaler = StandardScaler().fit(df1[s8_cols].values)
    z1 = scaler.transform(df1[s8_cols].values)
    z5 = scaler.transform(df5[s8_cols].values)
    nb1 = build_neighbor_context(df1, z1)
    nb5 = build_neighbor_context(df5, z5)

    laps1_90 = extract_cell_laps(df1, pm1, max_fr=90)
    laps1_180 = extract_cell_laps(df1, pm1, max_fr=180)
    laps5_90 = extract_cell_laps(df5, pm5, max_fr=90)

    for title, l_tr, l_te, min_l, comp_only in [
        ("Complete birth-to-division laps (Emb1 fr<=90 -> Emb5 fr<=90)", laps1_90, laps5_90, 6, True),
        ("Complete birth-to-division laps (Emb1 fr<=180 -> Emb5 fr<=90)", laps1_180, laps5_90, 6, True),
        ("All post-112 cell cycles >= 8 frames (Emb1 fr<=90 -> Emb5 fr<=90)", laps1_90, laps5_90, 8, False),
    ]:
        xs_tr, xls_tr, xlsn_tr, y_tr, len_tr = summarize_laps(l_tr, z1, nb1, gl6, min_len=min_l, only_complete=comp_only)
        xs_te, xls_te, xlsn_te, y_te, len_te = summarize_laps(l_te, z5, nb5, gl6, min_len=min_l, only_complete=comp_only)
        print(f"\n  {title}")
        print(f"    Train cells = {len(y_tr)} (median {np.median(len_tr):.0f} fr) | Test cells = {len(y_te)} (median {np.median(len_te):.0f} fr)")
        for m_lbl, xtr, xte in [
            ("Single-frame snapshot (self only)", xs_tr, xs_te),
            ("Lap-aggregated (self only)", xls_tr, xls_te),
            ("Lap-aggregated (self + 3D neighbors)", xlsn_tr, xlsn_te),
        ]:
            rf = RandomForestClassifier(n_estimators=250, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1).fit(xtr, y_tr)
            pred = rf.predict(xte)
            prob = rf.predict_proba(xte)
            aucs = [
                roc_auc_score((y_te == c_name).astype(int), prob[:, i_c])
                for i_c, c_name in enumerate(rf.classes_)
                if (y_te == c_name).sum() > 0 and (y_te != c_name).sum() > 0
            ]
            print(
                f"    {m_lbl:36s} | Raw={100.0 * accuracy_score(y_te, pred):5.1f}% "
                f"| Bal={100.0 * balanced_accuracy_score(y_te, pred):5.1f}% | MacroAUC={np.mean(aucs):.3f}"
            )


if __name__ == "__main__":
    main()
