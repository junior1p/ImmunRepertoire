#!/usr/bin/env python3
"""
ImmunRepertoire: Pure Python TCR/BCR Immune Repertoire Analysis Engine
No external bioinformatics dependencies — only NumPy, SciPy, pandas, matplotlib.
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import hamming
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.stats import entropy as scipy_entropy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import Counter
import json, os, sys, argparse, warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# GENE DATABASES (minimal built-in reference)
# ─────────────────────────────────────────────────────────────────────────────

TRAV_GENES = [f"TRAV{i}" for i in range(1, 42)]
TRAJ_GENES = [f"TRAJ{i}" for i in range(1, 62)]
TRBV_GENES = [f"TRBV{i}" for i in range(1, 31)]
TRBD_GENES = [f"TRBD{i}" for i in range(1, 3)]
TRBJ_GENES = [f"TRBJ{i}-{j}" for i in range(1, 3) for j in range(1, 8)]
IGHV_GENES = [f"IGHV{i}-{j}" for i in range(1, 8) for j in range(1, 5)]
IGHJ_GENES = [f"IGHJ{i}" for i in range(1, 7)]
IGHD_GENES = [f"IGHD{i}-{j}" for i in range(1, 7) for j in range(1, 5)]

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")

# ─────────────────────────────────────────────────────────────────────────────
# 1. SYNTHETIC DATA GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def generate_cdr3(length, rng):
    """Generate a random CDR3 amino acid sequence."""
    return "".join(rng.choice(AMINO_ACIDS, size=length))

def generate_repertoire(n_clonotypes=500, n_cells=5000, chain="TRB",
                        n_expanded=20, rng_seed=42):
    """
    Generate a synthetic immune repertoire with realistic clonal expansion.

    Parameters
    ----------
    n_clonotypes : int
        Number of unique clonotypes
    n_cells : int
        Total number of sequenced cells
    chain : str
        Receptor chain type: TRA, TRB, IGH
    n_expanded : int
        Number of expanded clones (power-law distributed)
    rng_seed : int
        Random seed for reproducibility

    Returns
    -------
    pd.DataFrame with columns: cell_id, cdr3_aa, cdr3_nt, v_gene, d_gene, j_gene,
                                clonotype_id, count, chain
    """
    rng = np.random.default_rng(rng_seed)

    # Select gene sets
    if chain == "TRA":
        v_genes, d_genes, j_genes = TRAV_GENES, [], TRAJ_GENES
    elif chain == "TRB":
        v_genes, d_genes, j_genes = TRBV_GENES, TRBD_GENES, TRBJ_GENES
    else:  # IGH
        v_genes, d_genes, j_genes = IGHV_GENES, IGHD_GENES, IGHJ_GENES

    # Generate clonotypes
    clonotypes = []
    for i in range(n_clonotypes):
        cdr3_len = int(rng.integers(8, 18))
        cdr3_aa = generate_cdr3(cdr3_len, rng)
        # Nucleotide: 3 nt per AA (simplified)
        cdr3_nt = "".join(rng.choice(list("ACGT"), size=cdr3_len * 3))
        v = rng.choice(v_genes)
        d = rng.choice(d_genes) if d_genes else None
        j = rng.choice(j_genes)
        clonotypes.append({
            "clonotype_id": f"clone_{i:04d}",
            "cdr3_aa": cdr3_aa,
            "cdr3_nt": cdr3_nt,
            "v_gene": v,
            "d_gene": d if d else "None",
            "j_gene": j,
            "chain": chain,
        })

    # Assign cell counts: power-law for expanded clones, uniform for rest
    counts = np.ones(n_clonotypes, dtype=int)
    expanded_idx = rng.choice(n_clonotypes, size=n_expanded, replace=False)
    # Power-law expansion: top clone gets ~10% of cells
    expansion_sizes = (n_cells * 0.6 * (np.arange(n_expanded, 0, -1) /
                       np.arange(n_expanded, 0, -1).sum())).astype(int)
    expansion_sizes = np.maximum(expansion_sizes, 2)
    for idx, size in zip(expanded_idx, expansion_sizes):
        counts[idx] = size

    # Distribute remaining cells uniformly
    remaining = n_cells - counts.sum()
    if remaining > 0:
        extra = rng.multinomial(remaining, np.ones(n_clonotypes) / n_clonotypes)
        counts += extra

    # Build DataFrame
    rows = []
    cell_id = 0
    for clone, count in zip(clonotypes, counts):
        for _ in range(count):
            row = clone.copy()
            row["cell_id"] = f"cell_{cell_id:06d}"
            row["count"] = count
            rows.append(row)
            cell_id += 1

    df = pd.DataFrame(rows)
    return df

# ─────────────────────────────────────────────────────────────────────────────
# 2. CDR3 ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def analyze_cdr3(df):
    """
    Analyze CDR3 length distribution and amino acid composition.

    Returns
    -------
    dict with keys: length_dist, aa_freq, mean_length, std_length
    """
    clones = df.drop_duplicates("clonotype_id")
    lengths = clones["cdr3_aa"].str.len()

    length_dist = lengths.value_counts().sort_index()

    # AA frequency
    all_cdr3 = "".join(clones["cdr3_aa"].values)
    aa_counts = Counter(all_cdr3)
    total = sum(aa_counts.values())
    aa_freq = {aa: aa_counts.get(aa, 0) / total for aa in AMINO_ACIDS}

    return {
        "length_dist": length_dist,
        "aa_freq": aa_freq,
        "mean_length": float(lengths.mean()),
        "std_length": float(lengths.std()),
        "n_unique_cdr3": int(clones["cdr3_aa"].nunique()),
    }

# ─────────────────────────────────────────────────────────────────────────────
# 3. V/D/J GENE USAGE
# ─────────────────────────────────────────────────────────────────────────────

def analyze_gene_usage(df):
    """
    Compute V, D, J gene usage frequencies (clone-level, not cell-level).

    Returns
    -------
    dict with v_usage, d_usage, j_usage DataFrames
    """
    clones = df.drop_duplicates("clonotype_id")

    v_usage = (clones["v_gene"].value_counts(normalize=True)
               .rename("frequency").reset_index()
               .rename(columns={"index": "gene"}))
    j_usage = (clones["j_gene"].value_counts(normalize=True)
               .rename("frequency").reset_index()
               .rename(columns={"index": "gene"}))

    d_usage = None
    if "d_gene" in clones.columns and (clones["d_gene"] != "None").any():
        d_usage = (clones[clones["d_gene"] != "None"]["d_gene"]
                   .value_counts(normalize=True)
                   .rename("frequency").reset_index()
                   .rename(columns={"index": "gene"}))

    return {"v_usage": v_usage, "d_usage": d_usage, "j_usage": j_usage}

# ─────────────────────────────────────────────────────────────────────────────
# 4. CLONOTYPE DEFINITION & CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────

def define_clonotypes(df, method="exact", distance_threshold=0.15):
    """
    Define clonotypes by grouping similar CDR3 sequences.

    Parameters
    ----------
    method : str
        'exact' — identical CDR3 AA sequence
        'hamming' — cluster by normalized Hamming distance (same-length only)
    distance_threshold : float
        Max normalized Hamming distance for clustering (used if method='hamming')

    Returns
    -------
    pd.DataFrame with added 'cluster_id' column
    """
    clones = df.drop_duplicates("clonotype_id").copy()

    if method == "exact":
        # Group by CDR3 AA + V gene
        clones["cluster_id"] = (clones["cdr3_aa"] + "_" + clones["v_gene"])

    elif method == "hamming":
        # Cluster same-length CDR3s by Hamming distance
        cluster_ids = np.full(len(clones), -1, dtype=int)
        cluster_counter = 0

        for length in clones["cdr3_aa"].str.len().unique():
            mask = clones["cdr3_aa"].str.len() == length
            subset = clones[mask]
            if len(subset) == 1:
                cluster_ids[mask.values] = cluster_counter
                cluster_counter += 1
                continue

            seqs = subset["cdr3_aa"].values
            n = len(seqs)
            # Compute pairwise Hamming distance matrix
            dist_matrix = np.zeros((n, n))
            for i in range(n):
                for j in range(i + 1, n):
                    d = sum(a != b for a, b in zip(seqs[i], seqs[j])) / length
                    dist_matrix[i, j] = d
                    dist_matrix[j, i] = d

            # Single-linkage clustering
            if n > 1:
                Z = linkage(dist_matrix[np.triu_indices(n, k=1)], method='single')
                labels = fcluster(Z, t=distance_threshold, criterion='distance')
            else:
                labels = np.array([1])

            idx = np.where(mask.values)[0]
            for i, label in enumerate(labels):
                cluster_ids[idx[i]] = cluster_counter + label
            cluster_counter += labels.max() + 1

        clones["cluster_id"] = [f"cluster_{c:05d}" for c in cluster_ids]

    return clones

# ─────────────────────────────────────────────────────────────────────────────
# 5. CLONAL EXPANSION METRICS
# ─────────────────────────────────────────────────────────────────────────────

def compute_diversity_metrics(df):
    """
    Compute clonal diversity and expansion indices.

    Metrics
    -------
    - Shannon entropy (H): -Σ p_i * log(p_i)
    - Normalized Shannon (H_norm): H / log(S) where S = richness
    - Gini coefficient: inequality of clone sizes
    - D50: number of clones comprising top 50% of cells
    - Clonality: 1 - H_norm
    - Simpson index: Σ p_i²
    - Richness: number of unique clonotypes

    Returns
    -------
    dict of diversity metrics
    """
    clone_counts = df.groupby("clonotype_id")["cell_id"].count()
    freqs = clone_counts.values / clone_counts.sum()

    # Shannon entropy
    H = float(scipy_entropy(freqs, base=np.e))
    S = len(freqs)
    H_norm = H / np.log(S) if S > 1 else 0.0

    # Gini coefficient
    sorted_f = np.sort(freqs)
    n = len(sorted_f)
    cumsum = np.cumsum(sorted_f)
    gini = float(1 - 2 * cumsum.sum() / (n * cumsum[-1]) + 1 / n)

    # D50: minimum clones covering 50% of repertoire
    sorted_desc = np.sort(freqs)[::-1]
    cumulative = np.cumsum(sorted_desc)
    d50 = int(np.searchsorted(cumulative, 0.5) + 1)

    # Simpson index
    simpson = float(np.sum(freqs ** 2))

    # Top clone fraction
    top1_frac = float(freqs.max())
    top10_frac = float(sorted_desc[:10].sum())

    return {
        "richness": S,
        "shannon_entropy": round(H, 4),
        "normalized_shannon": round(H_norm, 4),
        "clonality": round(1 - H_norm, 4),
        "gini_coefficient": round(gini, 4),
        "d50": d50,
        "simpson_index": round(simpson, 6),
        "top1_clone_fraction": round(top1_frac, 4),
        "top10_clone_fraction": round(top10_frac, 4),
    }

# ─────────────────────────────────────────────────────────────────────────────
# 6. PUBLIC CLONOTYPE DETECTION (cross-sample sharing)
# ─────────────────────────────────────────────────────────────────────────────

def find_public_clonotypes(sample_dfs, min_samples=2):
    """
    Identify clonotypes shared across multiple samples.

    Parameters
    ----------
    sample_dfs : dict of {sample_name: DataFrame}
    min_samples : int
        Minimum number of samples a clonotype must appear in

    Returns
    -------
    pd.DataFrame of public clonotypes with sharing statistics
    """
    # Build CDR3 → sample mapping
    cdr3_samples = {}
    for sample_name, df in sample_dfs.items():
        clones = df.drop_duplicates("clonotype_id")
        for cdr3 in clones["cdr3_aa"].unique():
            if cdr3 not in cdr3_samples:
                cdr3_samples[cdr3] = set()
            cdr3_samples[cdr3].add(sample_name)

    # Filter to public clonotypes
    public = []
    for cdr3, samples in cdr3_samples.items():
        if len(samples) >= min_samples:
            public.append({
                "cdr3_aa": cdr3,
                "n_samples": len(samples),
                "samples": ",".join(sorted(samples)),
                "cdr3_length": len(cdr3),
            })

    if not public:
        return pd.DataFrame(columns=["cdr3_aa", "n_samples", "samples", "cdr3_length"])

    df_public = pd.DataFrame(public).sort_values("n_samples", ascending=False)
    return df_public

# ─────────────────────────────────────────────────────────────────────────────
# 7. VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────

def plot_dashboard(df, cdr3_stats, gene_usage, diversity, public_df,
                   sample_name="sample", out_path="immunrepertoire_dashboard.png"):
    """
    Generate a 6-panel analysis dashboard.

    Panels
    ------
    1. CDR3 length distribution
    2. Top V gene usage (bar)
    3. Top J gene usage (bar)
    4. Clonal expansion (top 20 clones)
    5. Diversity metrics summary
    6. Public clonotype sharing (if available)
    """
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(f"ImmunRepertoire Analysis — {sample_name}", fontsize=14, fontweight='bold')

    colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0', '#00BCD4']

    # Panel 1: CDR3 length distribution
    ax = axes[0, 0]
    ld = cdr3_stats["length_dist"]
    ax.bar(ld.index, ld.values, color=colors[0], alpha=0.8, edgecolor='white')
    ax.axvline(cdr3_stats["mean_length"], color='red', linestyle='--', linewidth=1.5,
               label=f'Mean={cdr3_stats["mean_length"]:.1f}')
    ax.set_xlabel("CDR3 Length (AA)")
    ax.set_ylabel("Number of Clonotypes")
    ax.set_title("CDR3 Length Distribution")
    ax.legend(fontsize=9)

    # Panel 2: Top V gene usage
    ax = axes[0, 1]
    v_top = gene_usage["v_usage"].head(15)
    ax.barh(v_top["v_gene"], v_top["frequency"], color=colors[1], alpha=0.8)
    ax.set_xlabel("Frequency")
    ax.set_title("Top V Gene Usage")
    ax.invert_yaxis()

    # Panel 3: Top J gene usage
    ax = axes[0, 2]
    j_top = gene_usage["j_usage"].head(15)
    ax.barh(j_top["j_gene"], j_top["frequency"], color=colors[2], alpha=0.8)
    ax.set_xlabel("Frequency")
    ax.set_title("Top J Gene Usage")
    ax.invert_yaxis()

    # Panel 4: Clonal expansion (top 20 clones)
    ax = axes[1, 0]
    clone_counts = df.groupby("clonotype_id")["cell_id"].count().sort_values(ascending=False)
    top20 = clone_counts.head(20)
    total_cells = len(df)
    ax.bar(range(len(top20)), top20.values / total_cells * 100,
           color=colors[3], alpha=0.8)
    ax.set_xlabel("Clone Rank")
    ax.set_ylabel("% of Repertoire")
    ax.set_title(f"Top 20 Clones (D50={diversity['d50']})")
    ax.set_xticks(range(0, len(top20), 5))
    ax.set_xticklabels(range(1, len(top20) + 1, 5))

    # Panel 5: Diversity metrics
    ax = axes[1, 1]
    ax.axis('off')
    metrics = [
        ("Richness (unique clones)", f"{diversity['richness']:,}"),
        ("Shannon Entropy", f"{diversity['shannon_entropy']:.3f}"),
        ("Normalized Shannon", f"{diversity['normalized_shannon']:.3f}"),
        ("Clonality", f"{diversity['clonality']:.3f}"),
        ("Gini Coefficient", f"{diversity['gini_coefficient']:.3f}"),
        ("D50", f"{diversity['d50']}"),
        ("Simpson Index", f"{diversity['simpson_index']:.5f}"),
        ("Top 1 Clone", f"{diversity['top1_clone_fraction']*100:.1f}%"),
        ("Top 10 Clones", f"{diversity['top10_clone_fraction']*100:.1f}%"),
    ]
    y = 0.95
    ax.text(0.05, y, "Diversity Metrics", fontsize=11, fontweight='bold',
            transform=ax.transAxes)
    for label, val in metrics:
        y -= 0.09
        ax.text(0.05, y, label, fontsize=9, transform=ax.transAxes, color='#555')
        ax.text(0.75, y, val, fontsize=9, fontweight='bold', transform=ax.transAxes)

    # Panel 6: Public clonotypes or AA composition
    ax = axes[1, 2]
    if public_df is not None and len(public_df) > 0:
        sharing_counts = public_df["n_samples"].value_counts().sort_index()
        ax.bar(sharing_counts.index, sharing_counts.values, color=colors[5], alpha=0.8)
        ax.set_xlabel("Number of Samples Sharing")
        ax.set_ylabel("Number of Clonotypes")
        ax.set_title(f"Public Clonotypes (n={len(public_df)})")
    else:
        # AA frequency heatmap
        aa_freq = cdr3_stats["aa_freq"]
        freqs = [aa_freq.get(aa, 0) for aa in AMINO_ACIDS]
        ax.bar(AMINO_ACIDS, freqs, color=colors[4], alpha=0.8)
        ax.set_xlabel("Amino Acid")
        ax.set_ylabel("Frequency")
        ax.set_title("CDR3 Amino Acid Composition")
        ax.tick_params(axis='x', labelsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    return out_path


def generate_multi_sample_with_public(n_clonotypes=500, n_cells=5000, chain="TRB",
                                       n_expanded=20, n_samples=3, n_public=25,
                                       rng_seed=42):
    """
    Generate multiple samples with injected public clonotypes.
    Public clonotypes simulate convergent recombination (shared across individuals).
    """
    rng = np.random.default_rng(rng_seed)

    # Generate shared public clonotypes first
    if chain == "TRA":
        v_genes, d_genes, j_genes = TRAV_GENES, [], TRAJ_GENES
    elif chain == "TRB":
        v_genes, d_genes, j_genes = TRBV_GENES, TRBD_GENES, TRBJ_GENES
    else:
        v_genes, d_genes, j_genes = IGHV_GENES, IGHD_GENES, IGHJ_GENES

    public_clones = []
    for i in range(n_public):
        cdr3_len = int(rng.integers(8, 14))  # public clones tend to be shorter
        cdr3_aa = generate_cdr3(cdr3_len, rng)
        cdr3_nt = "".join(rng.choice(list("ACGT"), size=cdr3_len * 3))
        public_clones.append({
            "cdr3_aa": cdr3_aa,
            "cdr3_nt": cdr3_nt,
            "v_gene": rng.choice(v_genes[:5]),  # biased toward common V genes
            "d_gene": rng.choice(d_genes) if d_genes else "None",
            "j_gene": rng.choice(j_genes[:5]),
        })

    sample_dfs = {}
    for s in range(n_samples):
        df = generate_repertoire(n_clonotypes=n_clonotypes - n_public,
                                  n_cells=n_cells, chain=chain,
                                  n_expanded=n_expanded, rng_seed=rng_seed + s * 100)
        # Inject public clonotypes
        pub_rows = []
        for i, pc in enumerate(public_clones):
            count = int(rng.integers(2, 15))
            for _ in range(count):
                row = pc.copy()
                row["clonotype_id"] = f"public_{i:04d}"
                row["chain"] = chain
                row["cell_id"] = f"pub_s{s}_{i:04d}"
                row["count"] = count
                pub_rows.append(row)
        pub_df = pd.DataFrame(pub_rows)
        df = pd.concat([df, pub_df], ignore_index=True)
        sample_dfs[f"sample_{s+1}"] = df

    return sample_dfs

# ─────────────────────────────────────────────────────────────────────────────
# 8. MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_immunrepertoire(
    out_dir="immunrepertoire_output",
    chain="TRB",
    n_clonotypes=500,
    n_cells=5000,
    n_expanded=20,
    n_samples=3,
    clonotype_method="exact",
    rng_seed=42,
):
    """
    Run the full ImmunRepertoire analysis pipeline.

    Parameters
    ----------
    out_dir : str
        Output directory
    chain : str
        Receptor chain: TRA, TRB, IGH
    n_clonotypes : int
        Unique clonotypes per sample
    n_cells : int
        Total cells per sample
    n_expanded : int
        Number of expanded clones
    n_samples : int
        Number of samples to generate (for public clonotype analysis)
    clonotype_method : str
        'exact' or 'hamming'
    rng_seed : int
        Random seed

    Returns
    -------
    dict with all analysis results
    """
    os.makedirs(out_dir, exist_ok=True)

    print(f"[ImmunRepertoire] Generating {n_samples} synthetic {chain} repertoires...")

    # Generate multi-sample data with injected public clonotypes
    n_public = max(5, n_clonotypes // 20)  # ~5% public clonotypes
    sample_dfs = generate_multi_sample_with_public(
        n_clonotypes=n_clonotypes,
        n_cells=n_cells,
        chain=chain,
        n_expanded=n_expanded,
        n_samples=n_samples,
        n_public=n_public,
        rng_seed=rng_seed,
    )

    # Use first sample as primary
    primary_df = sample_dfs["sample_1"]

    print(f"[ImmunRepertoire] Analyzing CDR3 sequences...")
    cdr3_stats = analyze_cdr3(primary_df)

    print(f"[ImmunRepertoire] Computing V/D/J gene usage...")
    gene_usage = analyze_gene_usage(primary_df)

    print(f"[ImmunRepertoire] Defining clonotypes (method={clonotype_method})...")
    clones_df = define_clonotypes(primary_df, method=clonotype_method)

    print(f"[ImmunRepertoire] Computing diversity metrics...")
    diversity = compute_diversity_metrics(primary_df)

    print(f"[ImmunRepertoire] Finding public clonotypes across {n_samples} samples...")
    public_df = find_public_clonotypes(sample_dfs, min_samples=2)

    # Save outputs
    primary_df.drop_duplicates("clonotype_id").to_csv(
        f"{out_dir}/clonotypes.csv", index=False)
    gene_usage["v_usage"].to_csv(f"{out_dir}/v_gene_usage.csv", index=False)
    gene_usage["j_usage"].to_csv(f"{out_dir}/j_gene_usage.csv", index=False)
    public_df.to_csv(f"{out_dir}/public_clonotypes.csv", index=False)

    diversity_df = pd.DataFrame([diversity])
    diversity_df.to_csv(f"{out_dir}/diversity_metrics.csv", index=False)

    # Dashboard
    print(f"[ImmunRepertoire] Generating dashboard...")
    plot_dashboard(
        primary_df, cdr3_stats, gene_usage, diversity, public_df,
        sample_name=f"{chain} Repertoire (n={n_cells} cells)",
        out_path=f"{out_dir}/immunrepertoire_dashboard.png",
    )

    # Summary JSON
    summary = {
        "chain": chain,
        "n_samples": n_samples,
        "n_cells_per_sample": n_cells,
        "n_clonotypes_input": n_clonotypes,
        "cdr3_mean_length": cdr3_stats["mean_length"],
        "cdr3_std_length": cdr3_stats["std_length"],
        "n_unique_cdr3": cdr3_stats["n_unique_cdr3"],
        "diversity": diversity,
        "n_public_clonotypes": len(public_df),
        "public_clonotype_rate": round(len(public_df) / n_clonotypes, 4),
    }
    with open(f"{out_dir}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[ImmunRepertoire] ✓ Analysis complete. Results in: {out_dir}/")
    print(f"  Richness:          {diversity['richness']} clonotypes")
    print(f"  Shannon entropy:   {diversity['shannon_entropy']:.4f}")
    print(f"  Clonality:         {diversity['clonality']:.4f}")
    print(f"  Gini coefficient:  {diversity['gini_coefficient']:.4f}")
    print(f"  D50:               {diversity['d50']}")
    print(f"  Public clonotypes: {len(public_df)} ({summary['public_clonotype_rate']*100:.1f}%)")
    print(f"  CDR3 mean length:  {cdr3_stats['mean_length']:.1f} ± {cdr3_stats['std_length']:.1f} AA")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ImmunRepertoire: Pure Python Immune Repertoire Analysis")
    parser.add_argument("--chain", default="TRB", choices=["TRA", "TRB", "IGH"],
                        help="Receptor chain type")
    parser.add_argument("--n-clonotypes", type=int, default=500,
                        help="Number of unique clonotypes per sample")
    parser.add_argument("--n-cells", type=int, default=5000,
                        help="Total cells per sample")
    parser.add_argument("--n-expanded", type=int, default=20,
                        help="Number of expanded clones")
    parser.add_argument("--n-samples", type=int, default=3,
                        help="Number of samples for public clonotype analysis")
    parser.add_argument("--method", default="exact", choices=["exact", "hamming"],
                        help="Clonotype definition method")
    parser.add_argument("--out-dir", default="immunrepertoire_output",
                        help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    run_immunrepertoire(
        out_dir=args.out_dir,
        chain=args.chain,
        n_clonotypes=args.n_clonotypes,
        n_cells=args.n_cells,
        n_expanded=args.n_expanded,
        n_samples=args.n_samples,
        clonotype_method=args.method,
        rng_seed=args.seed,
    )
