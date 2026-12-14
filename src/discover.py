import json
from pathlib import Path
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from causallearn.search.ConstraintBased.FCI import fci
from causallearn.search.ConstraintBased.PC import pc
import lingam

TIMESCALES = ["1s", "10s", "1min", "5min"]
TARGET_COL = "BTC_ret_next"
ALPHA = 0.01         
LINGAM_THRESH = 0.01 

DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
GRAPH_DIR = RESULTS_DIR / "graphs"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)


def standardize(df: pd.DataFrame) -> np.ndarray:
    arr = df.to_numpy(dtype=float)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    std[std == 0] = 1.0
    return (arr - mean) / std


def parse_causallearn_graph(adj: np.ndarray, cols: list[str], target: str) -> dict:
    n = len(cols)
    t_idx = cols.index(target)

    counts = {"directed": 0, "undirected": 0, "bidirected": 0, "partial": 0}
    directed_edges, undirected_edges, bidirected_edges, partial_edges = [], [], [], []

    for i in range(n):
        for j in range(i + 1, n):
            a_ij, a_ji = adj[i, j], adj[j, i]
            if a_ij == 0 and a_ji == 0:
                continue
            if a_ji == 1 and a_ij == -1:
                counts["directed"] += 1
                directed_edges.append((cols[i], cols[j]))
            elif a_ij == 1 and a_ji == -1:
                counts["directed"] += 1
                directed_edges.append((cols[j], cols[i]))
            elif a_ij == -1 and a_ji == -1:
                counts["undirected"] += 1
                undirected_edges.append((cols[i], cols[j]))
            elif a_ij == 1 and a_ji == 1:
                counts["bidirected"] += 1
                bidirected_edges.append((cols[i], cols[j]))
            else:
                counts["partial"] += 1
                partial_edges.append((cols[i], cols[j]))

    definite_parents = []
    undirected_neighbors = []
    possible_parents = []
    confounded_with_target = []

    for i, col in enumerate(cols):
        if i == t_idx:
            continue
        a_it, a_ti = adj[i, t_idx], adj[t_idx, i]
        if a_ti == 1 and a_it == -1:
            definite_parents.append(col)
        elif a_ti == -1 and a_it == -1:
            undirected_neighbors.append(col)
        elif a_ti == 1 and a_it == 1:
            confounded_with_target.append(col)
        elif a_ti == 1 and a_it == 2:
            possible_parents.append(col)

    return {
        "counts": counts,
        "total_edges": sum(counts.values()),
        "directed_edges": directed_edges,
        "undirected_edges": undirected_edges,
        "bidirected_edges": bidirected_edges,
        "partial_edges": partial_edges,
        "definite_parents": definite_parents,
        "undirected_neighbors": undirected_neighbors,
        "possible_parents": possible_parents,
        "confounded_with_target": confounded_with_target,
    }


def plot_graph(
    cols: list[str],
    directed: list[tuple],
    undirected: list[tuple] = None,
    bidirected: list[tuple] = None,
    title: str = "",
    out_path: Path = None,
) -> None:
    undirected = undirected or []
    bidirected = bidirected or []

    G = nx.DiGraph()
    G.add_nodes_from(cols)
    pos = nx.circular_layout(G)

    fig, ax = plt.subplots(figsize=(9, 7))
    node_size = 1800
    node_colors = ["#ff9999" if c == TARGET_COL else "#a6cee3" for c in cols]
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_size, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=8, font_weight="bold", ax=ax)

    if directed:
        d_edges = [(u, v) for u, v, *_ in directed]
        nx.draw_networkx_edges(
            G, pos, edgelist=d_edges, edge_color="#1f78b4",
            node_size=node_size, arrows=True, arrowstyle="-|>", arrowsize=18,
            min_source_margin=15, min_target_margin=18,
            width=1.6, ax=ax, connectionstyle="arc3,rad=0.08"
        )


    if undirected:
        nx.draw_networkx_edges(
            G, pos, edgelist=undirected, edge_color="#7f7f7f",
            node_size=node_size, style="dashed", arrows=False, width=1.4, ax=ax
        )

    if bidirected:
        nx.draw_networkx_edges(
            G, pos, edgelist=bidirected, edge_color="#e31a1c",
            node_size=node_size, style="dotted", arrows=True,
            arrowstyle="<|-|>", arrowsize=16,
            min_source_margin=18, min_target_margin=18,
            width=1.8, ax=ax, connectionstyle="arc3,rad=0.12"
        )

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def run_for_timescale(freq: str) -> tuple[dict, dict]:
    print(f"\n{'='*60}\nRunning causal discovery for timescale: {freq}\n{'='*60}")
    df = pd.read_csv(DATA_DIR / f"train_{freq}.csv", index_col=0)
    cols = list(df.columns)
    feature_cols = [c for c in cols if c != TARGET_COL]
    t_idx = cols.index(TARGET_COL)

    X_all = standardize(df)
    X_feat = standardize(df[feature_cols])

    print("  [1/4] Running PC (Fisher-Z)...")
    pc_res = pc(X_all, alpha=ALPHA, indep_test="fisherz", show_progress=False)
    pc_info = parse_causallearn_graph(pc_res.G.graph, cols, TARGET_COL)
  
    pc_parents = sorted(set(pc_info["definite_parents"] + pc_info["undirected_neighbors"]))
    plot_graph(
        cols,
        directed=pc_info["directed_edges"],
        undirected=pc_info["undirected_edges"],
        title=f"PC (CPDAG) - {freq} | Directed: {pc_info['counts']['directed']}, Undirected: {pc_info['counts']['undirected']}",
        out_path=GRAPH_DIR / f"pc_{freq}.png",
    )

  
    print("  [2/4] Running FCI (Fisher-Z)...")
    fci_graph, _ = fci(X_all, independence_test_method="fisherz", alpha=ALPHA, show_progress=False)
    fci_info = parse_causallearn_graph(fci_graph.graph, cols, TARGET_COL)

    fci_parents_strict = sorted(fci_info["definite_parents"])
    fci_parents_possible = sorted(set(fci_info["definite_parents"] + fci_info["possible_parents"]))
    plot_graph(
        cols,
        directed=fci_info["directed_edges"],
        undirected=fci_info["partial_edges"],
        bidirected=fci_info["bidirected_edges"],
        title=f"FCI (PAG) - {freq} | Dir: {fci_info['counts']['directed']}, Bidir (<->): {fci_info['counts']['bidirected']}, Partial: {fci_info['counts']['partial']}",
        out_path=GRAPH_DIR / f"fci_{freq}.png",
    )


    print("  [3/4] Running DirectLiNGAM...")
    d_lingam = lingam.DirectLiNGAM()
    d_lingam.fit(X_all)
    B = d_lingam.adjacency_matrix_

    lingam_edges = []
    for i in range(len(cols)):
        for j in range(len(cols)):
            if abs(B[i, j]) >= LINGAM_THRESH:
                lingam_edges.append((cols[j], cols[i], float(B[i, j])))

    lingam_parents = [
        cols[j] for j in range(len(cols))
        if j != t_idx and abs(B[t_idx, j]) >= LINGAM_THRESH
    ]
    plot_graph(
        cols,
        directed=lingam_edges,
        title=f"DirectLiNGAM - {freq} | Total Edges: {len(lingam_edges)} (|B| >= {LINGAM_THRESH})",
        out_path=GRAPH_DIR / f"directlingam_{freq}.png",
    )

    
    print("  [4/4] Running VAR-LiNGAM (lags=1)...")
    var_lingam = lingam.VARLiNGAM(lags=1, criterion=None, prune=True)
    var_lingam.fit(X_feat)
    B0 = var_lingam.adjacency_matrices_[0] 
    B1 = var_lingam.adjacency_matrices_[1] 

    b0_count = int((np.abs(B0) >= LINGAM_THRESH).sum())
    b1_count = int((np.abs(B1) >= LINGAM_THRESH).sum())
    btc_idx = feature_cols.index("BTC_ret")
    var_lingam_parents = [
        feature_cols[j] for j in range(len(feature_cols))
        if abs(B1[btc_idx, j]) >= LINGAM_THRESH
    ]

    b0_edges = [
        (feature_cols[j], feature_cols[i], float(B0[i, j]))
        for i in range(len(feature_cols))
        for j in range(len(feature_cols))
        if abs(B0[i, j]) >= LINGAM_THRESH
    ]
    plot_graph(
        feature_cols,
        directed=b0_edges,
        title=f"VAR-LiNGAM Instantaneous (B0) - {freq} | B0 Edges: {b0_count}, B1 Lagged Edges: {b1_count}",
        out_path=GRAPH_DIR / f"varlingam_B0_{freq}.png",
    )

    summary_row = {
        "timescale": freq,
        "train_rows": len(df),
        "pc_total_edges": pc_info["total_edges"],
        "pc_directed": pc_info["counts"]["directed"],
        "pc_undirected": pc_info["counts"]["undirected"],
        "fci_total_edges": fci_info["total_edges"],
        "fci_directed": fci_info["counts"]["directed"],
        "fci_bidirected_confounders": fci_info["counts"]["bidirected"],
        "fci_partial": fci_info["counts"]["partial"],
        "directlingam_total_edges": len(lingam_edges),
        "varlingam_B0_instantaneous": b0_count,
        "varlingam_B1_lagged": b1_count,
        "varlingam_inst_ratio": round(b0_count / max(1, b0_count + b1_count), 3),
    }

    parents_entry = {
        "all_features": feature_cols,
        "pc_parents": pc_parents,
        "fci_parents_strict": fci_parents_strict,
        "fci_parents_possible": fci_parents_possible,
        "fci_confounded_with_target": sorted(fci_info["confounded_with_target"]),
        "directlingam_parents": sorted(lingam_parents),
        "varlingam_parents": sorted(var_lingam_parents),
    }

    print(f"  PC parents of {TARGET_COL}:           {pc_parents}")
    print(f"  FCI strict parents:                    {fci_parents_strict}")
    print(f"  FCI possible (o->) parents:            {fci_parents_possible}")
    print(f"  FCI confounded (<->) with target:      {fci_info['confounded_with_target']}")
    print(f"  DirectLiNGAM parents:                  {sorted(lingam_parents)}")
    print(f"  VAR-LiNGAM (B1) parents of BTC_ret:    {sorted(var_lingam_parents)}")

    return summary_row, parents_entry


def main() -> None:
    summary_rows = []
    all_parents = {}

    for freq in TIMESCALES:
        row, parents = run_for_timescale(freq)
        summary_rows.append(row)
        all_parents[freq] = parents

    summary_df = pd.DataFrame(summary_rows)
    summary_path = RESULTS_DIR / "summary_metrics.csv"
    summary_df.to_csv(summary_path, index=False)

    parents_path = RESULTS_DIR / "discovered_parents.json"
    with open(parents_path, "w") as f:
        json.dump(all_parents, f, indent=2)

    print(f"\n{'='*60}\nSUMMARY ACROSS TIMESCALES\n{'='*60}")
    print(summary_df.to_string(index=False))
    print(f"\nSaved summary table to: {summary_path}")
    print(f"Saved discovered parents to: {parents_path}")
    print(f"Saved 16 graph plots to: {GRAPH_DIR}/")


if __name__ == "__main__":
    main()