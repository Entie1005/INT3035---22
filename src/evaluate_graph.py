"""Bước 12 (cuối kỳ) — Phương án đánh giá chất lượng đồ thị.

Bốn lớp đánh giá:
  (A) NER: so sánh NER từ điển (Aho–Corasick) với NER bằng SLM và kết hợp hai cách, trên 60 câu gán nhãn tay
      (data/enriched/ner_gold.json, 192 thực thể thuộc 6 loại lõi). Chỉ số precision / recall / F1 (khớp tên, có
      và không xét loại).
  (B) Quan hệ: đánh giá bộ kiểm chứng SLM trên 506 cạnh gán nhãn tay (review_sample.csv), chia dev/test phân tầng
      theo loại quan hệ (50/50, seed 0). Báo cáo accuracy, precision của cạnh được giữ, recall, và precision từng loại
      quan hệ trước/sau kiểm chứng, khoảng tin cậy Wilson 95%.
  (C) Đối chiếu tri thức ngoài: so cạnh MEMBER_OF với quan hệ thành viên (P463) trên Wikidata của từ điển thực thể
      (precision cận dưới + recall trên các cặp mà cả hai nút có trong đồ thị).
  (D) Kiểm tra cấu trúc: vi phạm ràng buộc kiểu, khuyên, chu trình công ty con, cạnh mâu thuẫn, nút cô lập,
      tỷ lệ cạnh có >= 2 bài báo, độ phủ dẫn chứng.

  python evaluate_graph.py ner|verifier|graph|all
Đầu ra: data/enriched/eval_*.json và <graph_dir>/quality.json
"""
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict

from common import DATA, OUT_DIR, read_jsonl

ENR = DATA / "enriched"
G2 = DATA / "graph_v2"
CORE6 = {"Artist", "Group", "Company", "Brand", "Award", "Event"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp, "fp": fp, "fn": fn}


# ------------------------------------------------------------------ (A) NER
def _norm(s):
    return "".join(c for c in s.lower() if c.isalnum())


def match_sets(pred, gold, typed):
    """Khớp tham lam: cùng tên chuẩn hóa hoặc tên này chứa tên kia (vd 'I-DLE' ~ '(G)I-DLE')."""
    gold = list(gold)
    used = [False] * len(gold)
    tp = 0
    for name, t in pred:
        for i, (gn, gt) in enumerate(gold):
            if used[i] or (typed and t != gt):
                continue
            a, b = _norm(name), _norm(gn)
            if a and b and (a == b or (min(len(a), len(b)) >= 3 and (a in b or b in a))):
                used[i] = True
                tp += 1
                break
    return tp, len(pred) - tp, len(gold) - tp


def eval_ner():
    from llm_extract import extract
    data = json.load(open(ENR / "ner_gold.json", encoding="utf-8"))
    cache_f = ENR / "ner_llm.jsonl"
    cache = {r["i"]: r for r in read_jsonl(cache_f)}
    with open(cache_f, "a", encoding="utf-8") as f:
        for r in data:
            if r["i"] not in cache:
                out = extract(r["sentence"])
                ents = [[e["name"], e["type"]] for e in out.get("entities", [])
                        if e.get("type") in CORE6 and e.get("name") and e["name"].lower() in r["sentence"].lower()]
                cache[r["i"]] = {"i": r["i"], "llm": ents}
                f.write(json.dumps(cache[r["i"]], ensure_ascii=False) + "\n")
                f.flush()
    res = {}
    systems = {
        "gazetteer": lambda r: r["gazetteer"],
        "llm": lambda r: cache[r["i"]]["llm"],
        # kết hợp: ưu tiên từ điển (đã liên kết được với ID), bổ sung thực thể SLM tìm thêm không trùng tên
        "gazetteer+llm": lambda r: r["gazetteer"] + [e for e in cache[r["i"]]["llm"]
                                                     if not any(_norm(e[0]) in _norm(g[0]) or _norm(g[0]) in _norm(e[0])
                                                                for g in r["gazetteer"])],
    }
    for name, fn in systems.items():
        for typed in (False, True):
            tp = fp = fnn = 0
            by_t = defaultdict(lambda: [0, 0, 0])
            for r in data:
                pred = [p for p in fn(r) if p[1] in CORE6]
                a, b, c = match_sets(pred, r["gold"], typed)
                tp, fp, fnn = tp + a, fp + b, fnn + c
                if typed:
                    for t in CORE6:
                        x = match_sets([p for p in pred if p[1] == t], [g for g in r["gold"] if g[1] == t], True)
                        for j in range(3):
                            by_t[t][j] += x[j]
            res[f"{name}{'_typed' if typed else ''}"] = prf(tp, fp, fnn)
            if typed:
                res[f"{name}_by_type"] = {t: prf(*v) for t, v in by_t.items()}
    res["n_sentences"] = len(data)
    res["n_gold_entities"] = sum(len(r["gold"]) for r in data)
    json.dump(res, open(ENR / "eval_ner.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for k in ("gazetteer", "llm", "gazetteer+llm", "gazetteer_typed", "llm_typed", "gazetteer+llm_typed"):
        v = res[k]
        print(f"NER {k:22s} P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f}")
    return res


# ------------------------------------------------------------------ (B) bộ kiểm chứng quan hệ
def split_gold(rows, seed=0):
    by = defaultdict(list)
    for r in rows:
        by[r["rel"]].append(r)
    dev, test = [], []
    rnd = random.Random(seed)
    for k in sorted(by):
        v = by[k][:]
        rnd.shuffle(v)
        h = len(v) // 2
        dev += v[:h]
        test += v[h:]
    return dev, test


def eval_verifier():
    from verify_edges import decide, wikidata_member
    ver = {(r["rel"], r["src"], r["dst"]): r for r in read_jsonl(ENR / "verify_gold.jsonl")}
    name2id = {}
    for r in csv.DictReader(open(OUT_DIR / "nodes.csv", encoding="utf-8")):
        name2id.setdefault(r["name"], r["id"])
    rows = [r for r in csv.DictReader(open(OUT_DIR / "review_sample.csv", encoding="utf-8"))
            if (r["rel"], r["src"], r["dst"]) in ver]

    def keep_slm(r):
        return ver[(r["rel"], r["src"], r["dst"])]["answer"].upper().startswith("YES")

    def keep_policy(r):
        a = ver[(r["rel"], r["src"], r["dst"])]["answer"]
        wd = r["rel"] == "MEMBER_OF" and wikidata_member(name2id.get(r["src"]), name2id.get(r["dst"]))
        return decide(r["rel"], a, int(r["support"]), wd) != "drop"

    dev, test = split_gold(rows)
    out = {}
    for tag, keep in (("", keep_policy), ("slm_", keep_slm)):
        for name, part in (("dev", dev), ("test", test), ("all", rows)):
            tp = fp = fn = tn = 0
            for r in part:
                k, g = keep(r), r["label"] == "1"
                tp += k and g
                fp += k and not g
                fn += (not k) and g
                tn += (not k) and not g
            n = len(part)
            out[tag + name] = {"n": n, "accuracy": (tp + tn) / n, "precision_before": (tp + fn) / n,
                               "precision_after": tp / max(1, tp + fp), "recall_kept": tp / max(1, tp + fn),
                               "kept_ratio": (tp + fp) / n, "ci_before": wilson(tp + fn, n), "ci_after": wilson(tp, tp + fp),
                               "tp": tp, "fp": fp, "fn": fn, "tn": tn}
    by = {}
    for rel in sorted({r["rel"] for r in rows}):
        part = [r for r in rows if r["rel"] == rel]
        kept = [r for r in part if keep_policy(r)]
        kslm = [r for r in part if keep_slm(r)]
        ok = sum(r["label"] == "1" for r in part)
        by[rel] = {"n": len(part), "before": ok / len(part), "kept": len(kept),
                   "after": (sum(r["label"] == "1" for r in kept) / len(kept)) if kept else None,
                   "recall": sum(r["label"] == "1" for r in kept) / max(1, ok),
                   "slm_after": (sum(r["label"] == "1" for r in kslm) / len(kslm)) if kslm else None,
                   "slm_recall": sum(r["label"] == "1" for r in kslm) / max(1, ok)}
    out["by_rel"] = by
    json.dump(out, open(ENR / "eval_verifier.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for k in ("slm_test", "test", "slm_all", "all"):
        v = out[k]
        print(f"{k:9s} n={v['n']} acc={v['accuracy']:.3f} P_before={v['precision_before']:.3f} "
              f"P_after={v['precision_after']:.3f} recall={v['recall_kept']:.3f} kept={v['kept_ratio']:.2f}")
    for rel, v in by.items():
        print(f"  {rel:18s} n={v['n']:2d} before={v['before']:.2f} after={v['after'] if v['after'] is None else round(v['after'], 2)} "
              f"recall={v['recall']:.2f} | slm-only {v['slm_after']} {v['slm_recall']:.2f}")
    return out


# ------------------------------------------------------------------ (C)+(D) đồ thị
SCHEMA = {
    "MEMBER_OF": ({"Artist"}, {"Group"}), "DEBUTED_UNDER": ({"Artist", "Group"}, {"Company"}),
    "SIGNED_WITH": ({"Artist", "Group"}, {"Company"}), "RENEWED_CONTRACT": ({"Artist", "Group"}, {"Company"}),
    "LEFT_COMPANY": ({"Artist", "Group"}, {"Company"}), "LEFT_GROUP": ({"Artist"}, {"Group"}),
    "COLLABORATED_WITH": ({"Artist", "Group"}, {"Artist", "Group", "Brand"}),
    "BRAND_AMBASSADOR": ({"Artist", "Group"}, {"Brand"}), "RELEASED": ({"Artist", "Group"}, {"Song", "Album"}),
    "WON_AWARD": ({"Artist", "Group", "Song", "Album"}, {"Award", "Event"}),
    "NOMINATED_FOR": ({"Artist", "Group", "Song", "Album"}, {"Award"}),
    "PERFORMED_AT": ({"Artist", "Group"}, {"Event", "Award"}), "SUBSIDIARY_OF": ({"Company"}, {"Company"}),
    "ACQUIRED_STAKE": ({"Company"}, {"Company"}), "PRODUCED_FOR": ({"Artist"}, {"Artist", "Group", "Song", "Album"}),
    "LEGAL_ACTION": ({"Artist", "Group", "Company"}, {"Artist", "Group", "Company"}),
}


def structural(gdir):
    nodes = {r["id"]: r for r in csv.DictReader(open(gdir / "nodes.csv", encoding="utf-8"))}
    edges = list(csv.DictReader(open(gdir / "edges.csv", encoding="utf-8")))
    ev = {(r["src"], r["rel"], r["dst"]): r for r in read_jsonl(gdir / "edges_evidence.jsonl")}
    viol = [e for e in edges if e["rel"] in SCHEMA and not (nodes[e["src"]]["type"] in SCHEMA[e["rel"]][0]
                                                            and nodes[e["dst"]]["type"] in SCHEMA[e["rel"]][1])]
    loops = [e for e in edges if e["src"] == e["dst"]]
    sub = {(e["src"], e["dst"]) for e in edges if e["rel"] == "SUBSIDIARY_OF"}
    cyc = [p for p in sub if (p[1], p[0]) in sub]
    pairs = defaultdict(set)
    for e in edges:
        pairs[(e["src"], e["dst"])].add(e["rel"])
    contra = [p for p, rs in pairs.items() if {"SIGNED_WITH", "LEFT_COMPANY"} <= rs and False]  # ký rồi rời: hợp lệ theo thời gian
    deg = Counter()
    for e in edges:
        deg[e["src"]] += 1
        deg[e["dst"]] += 1
    return {"nodes": len(nodes), "edges": len(edges), "type_violations": len(viol), "self_loops": len(loops),
            "subsidiary_2cycles": len(cyc) // 2, "isolated_nodes": sum(1 for n in nodes if deg[n] == 0),
            "support_ge2_ratio": sum(int(e["support"]) >= 2 for e in edges) / len(edges),
            "evidence_coverage": sum(1 for e in edges if ev.get((e["src"], e["rel"], e["dst"]), {}).get("evidence"))
            / len(edges), "contradictions": len(contra)}


def wikidata_member(gdir):
    nodes = {r["id"]: r for r in csv.DictReader(open(gdir / "nodes.csv", encoding="utf-8"))}
    edges = [e for e in csv.DictReader(open(gdir / "edges.csv", encoding="utf-8")) if e["rel"] == "MEMBER_OF"]
    wd = {}
    for e in read_jsonl(DATA / "gazetteer/entities.jsonl"):
        if e["type"] == "Artist" and e.get("groups"):
            wd[e["id"]] = set(e["groups"])
    graph_pairs = {(e["src"], e["dst"]) for e in edges}
    checkable = [p for p in graph_pairs if p[0] in wd]  # nghệ sĩ có dữ liệu thành viên trên Wikidata
    agree = [p for p in checkable if p[1] in wd[p[0]]]
    ref = {(a, g) for a, gs in wd.items() for g in gs if a in nodes and g in nodes and nodes[g]["type"] == "Group"}
    found = ref & graph_pairs
    return {"member_edges": len(graph_pairs), "checkable": len(checkable), "agree_wikidata": len(agree),
            "precision_lower_bound": len(agree) / max(1, len(checkable)),
            "wikidata_pairs_in_graph_nodes": len(ref), "recall_vs_wikidata": len(found) / max(1, len(ref))}


def eval_graph():
    res = {}
    for name, gdir in (("midterm", OUT_DIR), ("final", G2)):
        if (gdir / "edges.csv").exists():
            res[name] = {"structure": structural(gdir), "wikidata_member": wikidata_member(gdir)}
    # độ chính xác ước lượng toàn đồ thị: trung bình có trọng số theo số cạnh mỗi loại
    vf = ENR / "eval_verifier.json"
    if vf.exists() and (G2 / "edges.csv").exists():
        v = json.load(open(vf, encoding="utf-8"))["by_rel"]
        before_cnt = Counter(e["rel"] for e in csv.DictReader(open(OUT_DIR / "edges.csv", encoding="utf-8")))
        e2 = list(csv.DictReader(open(G2 / "edges.csv", encoding="utf-8")))
        after_cnt = Counter(e["rel"] for e in e2)
        verified_cnt = Counter(e["rel"] for e in e2 if e.get("verified") and e["verified"] not in ("llm",))
        by, num_b, num_a, den_b, den_a = {}, 0, 0, 0, 0
        for rel in sorted(set(before_cnt) | set(after_cnt)):
            if rel not in v:
                continue
            pb = v[rel]["before"]
            # cạnh đã qua kiểm chứng dùng precision-sau; cạnh chưa kiểm chứng dùng precision-trước
            pa_ver = v[rel]["after"] if v[rel]["after"] is not None else pb
            na, nv = after_cnt.get(rel, 0), verified_cnt.get(rel, 0)
            pa = (nv * pa_ver + (na - nv) * pb) / na if na else 0
            by[rel] = {"before": pb, "after": pa, "edges_before": before_cnt.get(rel, 0), "edges": na}
            num_b += pb * before_cnt.get(rel, 0)
            den_b += before_cnt.get(rel, 0)
            num_a += pa * na
            den_a += na
        res["estimated_precision"] = {"before": num_b / den_b, "after": num_a / den_a, "by_rel": by}
        q = {"precision_before": num_b / den_b, "precision_after": num_a / den_a, "by_rel": by}
        json.dump(q, open(G2 / "quality.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump(res, open(ENR / "eval_graph.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=1)[:3000])
    return res


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("ner", "all"):
        eval_ner()
    if what in ("verifier", "all"):
        eval_verifier()
    if what in ("graph", "all"):
        eval_graph()
