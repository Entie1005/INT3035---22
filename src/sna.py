"""Bước 10 (cuối kỳ) — Phân tích mạng xã hội trên đồ thị tri thức.

Ba nhóm phân tích theo yêu cầu đề bài:
  (1) Thế giới nhỏ: độ dài đường đi ngắn nhất trung bình (tính ĐỦ mọi cặp nút trong thành phần liên thông
      lớn nhất), đường kính, phân bố khoảng cách, tỷ lệ cặp nút cách nhau <= 6 bước; so sánh với đồ thị
      ngẫu nhiên Erdős–Rényi G(n, m) và mô hình cấu hình (giữ nguyên dãy bậc); hệ số small-world sigma.
  (2) Xếp hạng nút: PageRank (có hướng, trọng số support), so sánh với bậc, betweenness, closeness,
      eigenvector, HITS; tương quan hạng Spearman/Kendall giữa các độ đo; top theo từng loại nút.
  (3) Cộng đồng và hạt nhân: Louvain (10 seed, đo độ ổn định NMI), Leiden, Label Propagation;
      modularity; đặt tên cộng đồng theo nút PageRank cao nhất; phân rã k-core (hạt nhân toàn mạng)
      và hạt nhân của từng cộng đồng (nút có coreness + PageRank cao nhất).

Phân tích chạy trên hai góc nhìn: đồ thị đầy đủ (gồm bài hát/album) và đồ thị lõi
(nghệ sĩ – nhóm – công ty – nhãn hàng – giải thưởng – sự kiện).

Đầu ra: <graph_dir>/sna/sna.json, node_metrics.csv, communities.csv và hình trong <graph_dir>/sna/figures/
  python sna.py [--graph-dir ../data/graph_v2]
"""
import argparse
import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
from networkx.algorithms.community import label_propagation_communities, louvain_communities, modularity  # noqa: E402
from scipy.stats import kendalltau, spearmanr  # noqa: E402
from sklearn.metrics import normalized_mutual_info_score  # noqa: E402

from common import DATA  # noqa: E402

WORKS = {"Song", "Album"}
TYPE_COLOR = {"Artist": "#e8618c", "Group": "#7c5cff", "Company": "#2a9d8f", "Brand": "#f4a261",
              "Award": "#e9c46a", "Event": "#4ea8de", "Song": "#b0b7c3", "Album": "#8d99ae"}
plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})


def load(graph_dir):
    nodes = {r["id"]: r for r in csv.DictReader(open(graph_dir / "nodes.csv", encoding="utf-8"))}
    edges = list(csv.DictReader(open(graph_dir / "edges.csv", encoding="utf-8")))
    D = nx.DiGraph()   # có hướng, gộp cạnh song song, trọng số = tổng support
    for nid, n in nodes.items():
        D.add_node(nid, name=n["name"], type=n["type"])
    for e in edges:
        s, t, w = e["src"], e["dst"], int(e["support"])
        if D.has_edge(s, t):
            D[s][t]["weight"] += w
            D[s][t]["rels"].append(e["rel"])
        else:
            D.add_edge(s, t, weight=w, rels=[e["rel"]])
        if e["rel"] == "COLLABORATED_WITH":  # quan hệ đối xứng
            if D.has_edge(t, s):
                D[t][s]["weight"] += w
            else:
                D.add_edge(t, s, weight=w, rels=[e["rel"]])
    return nodes, edges, D


def undirected(D):
    U = nx.Graph()
    U.add_nodes_from(D.nodes(data=True))
    for s, t, d in D.edges(data=True):
        if U.has_edge(s, t):
            U[s][t]["weight"] = max(U[s][t]["weight"], d["weight"])
        else:
            U.add_edge(s, t, weight=d["weight"])
    return U


# ------------------------------------------------------------------ (1) thế giới nhỏ
def distance_profile(G):
    """Phân bố khoảng cách trên MỌI cặp nút (BFS từ mỗi nút) — G phải liên thông."""
    hist = Counter()
    for _, lengths in nx.all_pairs_shortest_path_length(G):
        for d in lengths.values():
            if d > 0:
                hist[d] += 1
    pairs = sum(hist.values())
    apl = sum(d * c for d, c in hist.items()) / pairs
    return apl, max(hist), dict(sorted(hist.items())), pairs


def lcc(G):
    return G.subgraph(max(nx.connected_components(G), key=len)).copy()


def random_baselines(L, trials=5, seed=0):
    """APL và hệ số phân cụm của đồ thị ngẫu nhiên cùng n, m: Erdős–Rényi và mô hình cấu hình."""
    n, m = L.number_of_nodes(), L.number_of_edges()
    er, cm = [], []
    for i in range(trials):
        R = lcc(nx.gnm_random_graph(n, m, seed=seed + i))
        er.append((distance_profile(R)[0], nx.transitivity(R), nx.average_clustering(R)))
        C = nx.Graph(nx.configuration_model([d for _, d in L.degree()], seed=seed + i))
        C.remove_edges_from(nx.selfloop_edges(C))
        C = lcc(C)
        cm.append((distance_profile(C)[0], nx.transitivity(C), nx.average_clustering(C)))
    avg = lambda xs, k: statistics.mean(x[k] for x in xs)  # noqa: E731
    std = lambda xs, k: statistics.pstdev(x[k] for x in xs)  # noqa: E731
    return {"erdos_renyi": {"apl": avg(er, 0), "apl_std": std(er, 0), "transitivity": avg(er, 1),
                            "avg_clustering": avg(er, 2)},
            "configuration": {"apl": avg(cm, 0), "apl_std": std(cm, 0), "transitivity": avg(cm, 1),
                              "avg_clustering": avg(cm, 2)},
            "trials": trials}


def small_world(U, label):
    L = lcc(U)
    apl, diam, hist, pairs = distance_profile(L)
    n, m = L.number_of_nodes(), L.number_of_edges()
    k = 2 * m / n
    base = random_baselines(L)
    C, Cer = nx.transitivity(L), base["erdos_renyi"]["transitivity"]
    Lr = base["erdos_renyi"]["apl"]
    within6 = sum(c for d, c in hist.items() if d <= 6) / pairs
    return {
        "view": label, "lcc_nodes": n, "lcc_edges": m, "lcc_ratio": n / U.number_of_nodes(),
        "avg_degree": k, "apl": apl, "diameter": diam, "pairs": pairs, "distance_hist": hist,
        "share_pairs_within_6": within6, "ln_n_over_ln_k": math.log(n) / math.log(k),
        "transitivity": C, "avg_clustering": nx.average_clustering(L), "random": base,
        # sigma > 1: mạng thế giới nhỏ (Humphries & Gurney 2008), dùng transitivity để ổn định với mạng thưa
        "sigma": (C / Cer) / (apl / Lr) if Cer > 0 else None,
        "degree_assortativity": nx.degree_assortativity_coefficient(L),
    }


# ------------------------------------------------------------------ (2) xếp hạng
def rankings(D, U):
    # PageRank tính trên thành phần liên thông (yếu) lớn nhất: các cụm nhỏ khép kín (vd. 2 nút trỏ lẫn nhau) giữ lại
    # khối lượng bước ngẫu nhiên và nhận điểm cao giả; nút ngoài LCC nhận PageRank 0.
    keep = max(nx.weakly_connected_components(D), key=len)
    Dl = D.subgraph(keep)
    pr = {n: 0.0 for n in D}
    pr.update(nx.pagerank(Dl, alpha=0.85, weight="weight"))
    pr_unw = {n: 0.0 for n in D}
    pr_unw.update(nx.pagerank(Dl, alpha=0.85, weight=None))
    deg = dict(U.degree())
    wdeg = dict(U.degree(weight="weight"))
    btw = nx.betweenness_centrality(U, normalized=True)
    L = lcc(U)
    clo = nx.closeness_centrality(L)
    eig = nx.eigenvector_centrality_numpy(L)
    hubs, auth = nx.hits(D, max_iter=1000, normalized=True)
    return {"pagerank": pr, "pagerank_unweighted": pr_unw, "degree": deg, "weighted_degree": wdeg,
            "betweenness": btw, "closeness": clo, "eigenvector": eig, "hits_hub": hubs, "hits_authority": auth}


def rank_correlations(metrics, ids):
    keys = ["pagerank", "degree", "weighted_degree", "betweenness", "closeness", "eigenvector", "hits_authority"]
    out = {}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            xa = [metrics[a].get(n, 0) for n in ids]
            xb = [metrics[b].get(n, 0) for n in ids]
            out[f"{a}~{b}"] = {"spearman": spearmanr(xa, xb).statistic, "kendall": kendalltau(xa, xb).statistic}
    return out


def top_overlap(metrics, k=20):
    top = {m: [n for n, _ in sorted(v.items(), key=lambda x: -x[1])[:k]] for m, v in metrics.items()}
    base = set(top["pagerank"])
    return {m: len(base & set(t)) / k for m, t in top.items()}


# ------------------------------------------------------------------ (3) cộng đồng + hạt nhân
def as_labels(comms, ids):
    lab = {}
    for i, c in enumerate(comms):
        for n in c:
            lab[n] = i
    return [lab[n] for n in ids]


def communities(U, seeds=10):
    ids = list(U.nodes())
    runs = []
    for s in range(seeds):
        cs = louvain_communities(U, weight="weight", resolution=1.0, seed=s)
        runs.append((modularity(U, cs, weight="weight"), cs))
    runs.sort(key=lambda x: -x[0])
    best_q, best = runs[0]
    labs = [as_labels(cs, ids) for _, cs in runs]
    nmi = [normalized_mutual_info_score(labs[0], labs[i]) for i in range(1, len(labs))]
    res = {"louvain": {"modularity": best_q, "count": len(best), "modularity_mean": statistics.mean(q for q, _ in runs),
                       "modularity_std": statistics.pstdev(q for q, _ in runs), "stability_nmi_mean": statistics.mean(nmi),
                       "sizes": sorted((len(c) for c in best), reverse=True)}}
    try:
        import igraph as ig
        import leidenalg
        g = ig.Graph.from_networkx(U)
        names = g.vs["_nx_name"]
        part = leidenalg.find_partition(g, leidenalg.ModularityVertexPartition, weights="weight", seed=0, n_iterations=-1)
        lc = [{names[v] for v in c} for c in part]
        res["leiden"] = {"modularity": modularity(U, lc, weight="weight"), "count": len(lc),
                         "nmi_vs_louvain": normalized_mutual_info_score(labs[0], as_labels(lc, ids))}
    except ImportError:
        pass
    lp = list(label_propagation_communities(U))
    res["label_propagation"] = {"modularity": modularity(U, lp, weight="weight"), "count": len(lp),
                                "nmi_vs_louvain": normalized_mutual_info_score(labs[0], as_labels(lp, ids))}
    best = sorted(best, key=len, reverse=True)
    return res, best


def kcore(U):
    G = nx.Graph(U)
    G.remove_edges_from(nx.selfloop_edges(G))
    core = nx.core_number(G)
    kmax = max(core.values())
    return core, kmax


# ------------------------------------------------------------------ hình
def fig_distance(sw_full, sw_core, out):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for sw, c, lab in ((sw_full, "#7c5cff", "Đồ thị đầy đủ"), (sw_core, "#e8618c", "Đồ thị lõi")):
        h = {int(k): v for k, v in sw["distance_hist"].items()}
        xs = sorted(h)
        ys = [h[x] / sw["pairs"] for x in xs]
        ax.plot(xs, ys, "o-", color=c, label=f"{lab} (L = {sw['apl']:.2f})")
    ax.axvline(6, color="#999", ls="--", lw=1)
    ax.text(6.1, ax.get_ylim()[1] * 0.9, "6 bước", color="#666", fontsize=8)
    ax.set_xlabel("Khoảng cách ngắn nhất (số bước)")
    ax.set_ylabel("Tỷ lệ cặp nút")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "distance_distribution.png")
    plt.close(fig)


def fig_small_world_bars(sw_full, sw_core, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))
    for ax, key, title in ((axes[0], "apl", "Độ dài đường đi TB (L)"), (axes[1], "transitivity", "Hệ số phân cụm (C)")):
        labels = ["Đầy đủ", "Lõi"]
        real = [sw_full[key], sw_core[key]]
        er = [sw_full["random"]["erdos_renyi"][key], sw_core["random"]["erdos_renyi"][key]]
        cm = [sw_full["random"]["configuration"][key], sw_core["random"]["configuration"][key]]
        x = np.arange(2)
        ax.bar(x - 0.27, real, 0.27, label="Mạng thực", color="#7c5cff")
        ax.bar(x, er, 0.27, label="Erdős–Rényi", color="#b0b7c3")
        ax.bar(x + 0.27, cm, 0.27, label="Mô hình cấu hình", color="#f4a261")
        ax.set_xticks(x, labels)
        ax.set_title(title, fontsize=10)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "small_world_vs_random.png")
    plt.close(fig)


def fig_degree(U, out):
    degs = np.array([d for _, d in U.degree() if d > 0])
    vals, cnts = np.unique(degs, return_counts=True)
    ccdf = np.array([(degs >= v).mean() for v in vals])
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.loglog(vals, ccdf, "o", ms=3, color="#7c5cff")
    # ước lượng số mũ power-law bằng MLE rời rạc xấp xỉ (Clauset et al. 2009), kmin = 3
    kmin = 3
    tail = degs[degs >= kmin]
    alpha = 1 + len(tail) / np.sum(np.log(tail / (kmin - 0.5)))
    xs = np.array([kmin, vals.max()])
    ax.loglog(xs, (tail.size / degs.size) * (xs / kmin) ** (1 - alpha), "--", color="#e8618c",
              label=f"power-law α ≈ {alpha:.2f} (k ≥ {kmin})")
    ax.set_xlabel("Bậc k")
    ax.set_ylabel("P(K ≥ k)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "degree_ccdf.png")
    plt.close(fig)
    return float(alpha)


def fig_top_pagerank(D, pr, out, k=20):
    top = [n for n, _ in sorted(pr.items(), key=lambda x: -x[1]) if D.nodes[n]["type"] not in WORKS][:k][::-1]
    fig, ax = plt.subplots(figsize=(6, 5.2))
    ax.barh([D.nodes[n]["name"] for n in top], [pr[n] * 1000 for n in top],
            color=[TYPE_COLOR[D.nodes[n]["type"]] for n in top])
    ax.set_xlabel("PageRank (×10⁻³)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for t, c in TYPE_COLOR.items() if t not in WORKS]
    ax.legend(handles, [t for t in TYPE_COLOR if t not in WORKS], frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "top_pagerank.png")
    plt.close(fig)


def fig_communities(U, comms, names, pr, out, k=8):
    top = comms[:k]
    S = U.subgraph(set().union(*top)).copy()
    keep = {n for c in top for n in sorted(c, key=lambda x: -pr.get(x, 0))[:40]}
    S = S.subgraph(keep).copy()
    S = S.subgraph(max(nx.connected_components(S), key=len)).copy()
    pal = ["#7c5cff", "#e8618c", "#2a9d8f", "#f4a261", "#4ea8de", "#e9c46a", "#8d99ae", "#c77dff"]
    cid = {n: i for i, c in enumerate(top) for n in c}
    pos = nx.spring_layout(S, seed=3, k=0.35, iterations=120, weight=None)
    fig, ax = plt.subplots(figsize=(9, 7))
    nx.draw_networkx_edges(S, pos, ax=ax, alpha=0.15, width=0.6)
    sizes = [30 + 3e4 * pr.get(n, 0) for n in S]
    nx.draw_networkx_nodes(S, pos, ax=ax, node_size=sizes, node_color=[pal[cid[n] % 8] for n in S],
                           linewidths=0.3, edgecolors="white")
    lab = {n: names[n] for n in sorted(S, key=lambda x: -pr.get(x, 0))[:30]}
    nx.draw_networkx_labels(S, pos, labels=lab, font_size=7, ax=ax)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "communities_top8.png")
    plt.close(fig)


def fig_kcore(core, out):
    c = Counter(core.values())
    fig, ax = plt.subplots(figsize=(5, 3.2))
    xs = sorted(c)
    ax.bar(xs, [c[x] for x in xs], color="#2a9d8f")
    ax.set_yscale("log")
    ax.set_xlabel("Coreness k")
    ax.set_ylabel("Số nút (log)")
    fig.tight_layout()
    fig.savefig(out / "kcore_distribution.png")
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    default = DATA / "graph_v2" if (DATA / "graph_v2" / "edges.csv").exists() else DATA / "graph"
    ap.add_argument("--graph-dir", type=Path, default=default)
    args = ap.parse_args()
    gdir = args.graph_dir.resolve()
    out = gdir / "sna"
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    random.seed(0)

    nodes, edges, D = load(gdir)
    U = undirected(D)
    core_ids = [n for n in D if D.nodes[n]["type"] not in WORKS]
    Dc = D.subgraph(core_ids).copy()
    Dc.remove_nodes_from([n for n in list(Dc) if Dc.degree(n) == 0])
    Uc = undirected(Dc)
    names = {n: D.nodes[n]["name"] for n in D}
    res = {"graph_dir": str(gdir.relative_to(DATA.parent)), "nodes": D.number_of_nodes(), "edges": len(edges),
           "core_nodes": Uc.number_of_nodes(), "core_edges": sum(1 for e in edges if e["src"] in Dc and e["dst"] in Dc)}

    print("(1) thế giới nhỏ ...")
    res["small_world"] = {"full": small_world(U, "full"), "core": small_world(Uc, "core")}
    fig_distance(res["small_world"]["full"], res["small_world"]["core"], figs)
    fig_small_world_bars(res["small_world"]["full"], res["small_world"]["core"], figs)
    res["powerlaw_alpha"] = fig_degree(U, figs)

    print("(2) xếp hạng ...")
    met = rankings(D, U)
    ids = core_ids
    res["rank_correlation_core"] = rank_correlations(met, [n for n in ids if n in Uc])
    res["top20_overlap_with_pagerank"] = top_overlap({k: {n: v for n, v in m.items() if n in Uc} for k, m in met.items()})
    pr = met["pagerank"]
    def top(metric, k=15, types=None):
        it = [(n, v) for n, v in met[metric].items() if D.nodes[n]["type"] not in WORKS
              and (types is None or D.nodes[n]["type"] in types)]
        return [{"id": n, "name": names[n], "type": D.nodes[n]["type"], "value": v}
                for n, v in sorted(it, key=lambda x: -x[1])[:k]]
    res["top"] = {m: top(m) for m in ["pagerank", "degree", "betweenness", "eigenvector", "closeness", "hits_authority"]}
    res["top_by_type"] = {t: top("pagerank", 10, {t}) for t in ["Artist", "Group", "Company", "Brand", "Award", "Event"]}
    fig_top_pagerank(D, pr, figs)

    print("(3) cộng đồng + hạt nhân ...")
    cres, comms = communities(U)
    cres_core, comms_core = communities(Uc)
    res["communities"] = {"full": cres, "core": cres_core}
    core, kmax = kcore(U)
    core_c, kmax_c = kcore(Uc)
    nucleus = [n for n, k in core_c.items() if k == kmax_c]
    res["kcore"] = {"full_kmax": kmax, "core_kmax": kmax_c, "core_nucleus_size": len(nucleus),
                    "core_nucleus": sorted(({"name": names[n], "type": D.nodes[n]["type"], "pagerank": pr[n]}
                                            for n in nucleus), key=lambda x: -x["pagerank"]),
                    "core_shell_sizes": dict(sorted(Counter(core_c.values()).items()))}
    comm_of = {n: i for i, c in enumerate(comms_core) for n in c}
    clist = []
    for i, c in enumerate(comms_core[:25]):
        mem = sorted(c, key=lambda x: -pr[x])
        tc = Counter(D.nodes[n]["type"] for n in c)
        sub = Uc.subgraph(c)
        kc = nx.core_number(nx.Graph(sub)) if sub.number_of_edges() else {n: 0 for n in c}
        kc_max = max(kc.values())
        nuc = sorted([n for n in c if kc[n] == kc_max], key=lambda x: -pr[x])
        clist.append({"id": i, "size": len(c), "label": " / ".join(names[n] for n in mem[:3]),
                      "types": dict(tc.most_common()), "density": nx.density(sub),
                      "top_members": [names[n] for n in mem[:10]],
                      "nucleus_k": kc_max, "nucleus": [names[n] for n in nuc[:12]],
                      "companies": [names[n] for n in mem if D.nodes[n]["type"] == "Company"][:5],
                      "brands": [names[n] for n in mem if D.nodes[n]["type"] == "Brand"][:5]})
    res["core_communities_top"] = clist
    fig_communities(Uc, comms_core, names, pr, figs)
    fig_kcore(core_c, figs)

    # bảng chỉ số cho từng nút (dùng cho Neo4j, giao diện và báo cáo)
    full_comm = {n: i for i, c in enumerate(comms) for n in c}
    with open(out / "node_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "name", "type", "pagerank", "pagerank_rank", "degree", "weighted_degree", "betweenness",
                    "closeness", "eigenvector", "hits_authority", "coreness", "community", "core_community", "core_coreness"])
        order = {n: i + 1 for i, (n, _) in enumerate(sorted(pr.items(), key=lambda x: -x[1]))}
        for n in D:
            w.writerow([n, names[n], D.nodes[n]["type"], f"{pr[n]:.6g}", order[n], met["degree"].get(n, 0),
                        met["weighted_degree"].get(n, 0), f"{met['betweenness'].get(n, 0):.6g}",
                        f"{met['closeness'].get(n, 0):.6g}", f"{met['eigenvector'].get(n, 0):.6g}",
                        f"{met['hits_authority'].get(n, 0):.6g}", core.get(n, 0), full_comm.get(n, -1),
                        comm_of.get(n, -1), core_c.get(n, 0)])
    with open(out / "communities.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["core_community", "size", "label", "nucleus_k", "nucleus", "top_members", "types"])
        for c in clist:
            w.writerow([c["id"], c["size"], c["label"], c["nucleus_k"], "; ".join(c["nucleus"]),
                        "; ".join(c["top_members"]), json.dumps(c["types"], ensure_ascii=False)])
    json.dump(res, open(out / "sna.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=float)
    sw = res["small_world"]
    for v in ("full", "core"):
        s = sw[v]
        print(f"[{v}] LCC {s['lcc_nodes']} nút | L = {s['apl']:.3f} (ER {s['random']['erdos_renyi']['apl']:.3f}, "
              f"CM {s['random']['configuration']['apl']:.3f}) | đường kính {s['diameter']} | C = {s['transitivity']:.4f} "
              f"(ER {s['random']['erdos_renyi']['transitivity']:.4f}) | sigma {s['sigma']:.2f} | <=6 bước {s['share_pairs_within_6']:.1%}")
    print("Louvain lõi:", {k: v for k, v in cres_core["louvain"].items() if k != "sizes"})
    print("k-core lõi kmax", kmax_c, "hạt nhân", [x["name"] for x in res["kcore"]["core_nucleus"][:15]])
    print("Top PageRank:", [x["name"] for x in res["top"]["pagerank"][:10]])


if __name__ == "__main__":
    main()
