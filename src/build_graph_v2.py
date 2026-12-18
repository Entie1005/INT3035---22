"""Bước 13 (cuối kỳ) — Dựng đồ thị đã làm giàu data/graph_v2 từ đồ thị giữa kỳ + kết quả SLM.

Quy tắc hợp nhất:
  1. Cạnh đã gán nhãn tay (review_sample.csv): nhãn 0 -> loại, nhãn 1 -> giữ (verified = human).
  2. Cạnh do luật sinh ra: áp dụng chính sách verify_edges.decide() trên kết quả SLM (verify_graph.jsonl)
       + xác nhận Wikidata cho MEMBER_OF (xem docstring của decide).
  3. Cạnh chưa được kiểm chứng (lớp bài hát/album nếu chưa chạy) -> giữ nguyên, verified = "".
  4. Cạnh mới do SLM trích xuất (llm_extract.jsonl): thêm nếu đúng ràng buộc kiểu, hai đầu khác nhau,
     không thuộc lớp bài hát/album, gắn origin = llm. Nút mới (thực thể ngoài từ điển) được tạo với id NEW:...
     LEGAL_ACTION chỉ được thêm từ SLM (luật cũ đã bị loại do độ chính xác thấp).
Đầu ra: data/graph_v2/nodes.csv, edges.csv, edges_evidence.jsonl, summary.json
"""
import csv
import json
import re
from collections import Counter, defaultdict

from common import DATA, OUT_DIR, read_jsonl, write_jsonl
from verify_edges import decide, needs_llm, wikidata_member

G2 = DATA / "graph_v2"
G2.mkdir(exist_ok=True)
ENR = DATA / "enriched"
SYMMETRIC = {"COLLABORATED_WITH"}
KEEP_SUPPORT = 5
LLM_RELS_ALLOWED = {"MEMBER_OF", "DEBUTED_UNDER", "SIGNED_WITH", "RENEWED_CONTRACT", "LEFT_COMPANY", "LEFT_GROUP",
                    "COLLABORATED_WITH", "BRAND_AMBASSADOR", "WON_AWARD", "NOMINATED_FOR", "PERFORMED_AT",
                    "SUBSIDIARY_OF", "ACQUIRED_STAKE", "PRODUCED_FOR", "LEGAL_ACTION"}


WORK_TYPES = {"Song", "Album"}


def _norm_title(t):
    import unicodedata
    t = unicodedata.normalize("NFKD", t.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return "".join(c for c in t if c.isalnum())


def clean_works(out, evid, nodes, log):
    """Làm sạch lớp bài hát/album:
    (a) gộp các nút tác phẩm trùng tên (khác hoa/thường, dấu chấm, khoảng trắng: APT / Apt. / APT.) cùng loại và cùng
        "gia đình" nghệ sĩ (nhóm + thành viên); cạnh trùng sau khi gộp được cộng support;
    (b) quy đúng chủ thể RELEASED giữa nhóm và thành viên: nếu cả nhóm G và thành viên m cùng "phát hành" tác phẩm X thì
        X là bài solo của m khi support(m) >= support(G) hoặc mọi câu dẫn chứng của cạnh G có nhắc tên m
        (mẫu "Jennie (BLACKPINK) phát hành SOLO"); ngược lại X là bài của nhóm và cạnh thành viên bị loại."""
    members = defaultdict(set)  # nhóm -> thành viên
    group_of = defaultdict(set)
    for (s, r, d) in out:
        if r == "MEMBER_OF":
            members[d].add(s)
            group_of[s].add(d)

    def family(a):
        return frozenset(group_of[a]) or frozenset([a])

    # (a) gộp nút trùng
    buckets = defaultdict(set)
    for (s, r, d) in out:
        if r == "RELEASED" and nodes.get(d, {}).get("type") in WORK_TYPES:
            for fam in family(s):
                buckets[(fam, nodes[d]["type"], _norm_title(nodes[d]["name"]))].add(d)
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x
    for ids in buckets.values():
        ids = sorted(ids)
        for x in ids[1:]:
            a, b = find(ids[0]), find(x)
            if a != b:
                parent[b] = a
    groups = defaultdict(list)
    for x in list(parent):
        groups[find(x)].append(x)
    sup_in = Counter()
    for (s, r, d), e in out.items():
        sup_in[d] += int(e["support"] or 0)
    canon = {}
    for root, xs in groups.items():
        allx = set(xs) | {root}
        best = max(allx, key=lambda i: (sup_in[i], nodes[i]["name"].isupper(), i))
        for x in allx:
            canon[x] = best
        log["works_merged"] += len(allx) - 1
    if canon:
        new_out, new_ev = {}, {}
        for (s, r, d), e in out.items():
            key = (canon.get(s, s), r, canon.get(d, d))
            if key[0] == key[2]:
                continue
            if key in new_out:
                ne = new_out[key]
                ne["support"] = str(int(ne["support"] or 0) + int(e["support"] or 0))
                ne["first_date"] = min(x for x in (ne["first_date"], e["first_date"]) if x) if (ne["first_date"] or e["first_date"]) else ""
                ne["last_date"] = max(ne["last_date"] or "", e["last_date"] or "")
                new_ev[key]["evidence"] = (new_ev[key]["evidence"] + evid.get((s, r, d), {}).get("evidence", []))[:3]
                new_ev[key]["support"] = int(ne["support"])
            else:
                new_out[key] = dict(e, src=key[0], dst=key[2])
                ev = dict(evid.get((s, r, d)) or {"support": int(e["support"] or 0), "evidence": []})
                new_ev[key] = dict(ev, src=key[0], rel=r, dst=key[2])
        out.clear(); out.update(new_out)
        evid.update(new_ev)

    # (b) nhóm hay thành viên phát hành
    releasers = defaultdict(dict)
    for (s, r, d), e in out.items():
        if r == "RELEASED":
            releasers[d][s] = int(e["support"] or 0)
    aliases = defaultdict(set)
    for nid in {m for ms in members.values() for m in ms}:
        aliases[nid].add(nodes[nid]["name"].lower())
    for g in read_jsonl(DATA / "gazetteer/entities.jsonl"):
        if g["id"] in aliases:
            aliases[g["id"]] |= {a.lower() for a in g["aliases"] if len(a) >= 3}

    def mentions(sent, m):
        low = sent.lower()
        return any(a in low for a in aliases[m])
    for w, rs in releasers.items():
        for g in [x for x in rs if x in members]:
            ms = [m for m in rs if m in members[g]]
            if not ms:
                continue
            top = max(ms, key=lambda m: rs[m])
            ev_g = [x["sentence"] for x in evid.get((g, "RELEASED", w), {}).get("evidence", [])]
            memberish = lambda sn: any(mentions(sn, m) for m in ms) or re.search(r"\bsolo\b|thành viên|\bmember", sn, re.I)  # noqa: E731
            solo = rs[top] >= rs[g] or (ev_g and all(memberish(sn) for sn in ev_g))
            if solo:
                out.pop((g, "RELEASED", w), None)
                log["released_group_to_member"] += 1
            else:
                for m in ms:
                    out.pop((m, "RELEASED", w), None)
                    log["released_member_dropped"] += 1



GROUP_LEVEL_RELS = ("BRAND_AMBASSADOR", "SIGNED_WITH", "LEFT_COMPANY")


def fix_semantics(out, evid, nodes, log):
    """Sửa lỗi ngữ nghĩa sau khi rà thủ công đồ thị (xem data/enriched/manual_corrections.csv):
    (a) luật nhóm/thành viên cho quan hệ cá nhân (đại sứ, ký hợp đồng, rời công ty): cạnh của NHÓM bị loại khi một thành
        viên có cùng quan hệ và (support thành viên lớn hơn hoặc mọi câu dẫn chứng của nhóm nhắc tới thành viên); cạnh
        nhóm rời công ty bị loại khi nhóm tái ký với chính công ty đó nhiều bài báo hơn;
    (b) danh sách sửa tay: loại cạnh sai (đồng tham chiếu, nhầm thực thể, không phải hợp tác âm nhạc...) và gộp nút trùng."""
    members = defaultdict(set)
    for (s, r, d) in out:
        if r == "MEMBER_OF":
            members[d].add(s)
    aliases = defaultdict(set)
    for g in read_jsonl(DATA / "gazetteer/entities.jsonl"):
        if g["id"] in nodes:
            aliases[g["id"]] |= {a.lower() for a in g["aliases"] + [g["name"]] if len(a) >= 3}
    for nid in nodes:
        aliases[nid].add(nodes[nid]["name"].lower())

    def memberish(sent, ms):
        low = sent.lower()
        return any(re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", low) for m in ms for a in aliases[m]) or \
            re.search(r"thành viên|\bmember", low)
    for (g, r, d), e in list(out.items()):
        if r not in GROUP_LEVEL_RELS or g not in members:
            continue
        ms = [m for m in members[g] if (m, r, d) in out]
        ev = [x["sentence"] for x in evid.get((g, r, d), {}).get("evidence", [])]
        sup = int(e["support"] or 0)
        drop = False
        if ms and (max(int(out[(m, r, d)]["support"] or 0) for m in ms) > sup or (ev and all(memberish(x, ms) for x in ev))):
            drop = True
        if r == "LEFT_COMPANY" and int(out.get((g, "RENEWED_CONTRACT", d), {}).get("support") or 0) >= sup:
            drop = True
        if not ms and r != "BRAND_AMBASSADOR" and ev and all(memberish(x, members[g]) for x in ev) and \
                (g, "DEBUTED_UNDER", d) in out:
            drop = True  # "Taemin (SHINee) rời SM" -> không phải cả nhóm SHINee rời SM
        if drop:
            out.pop((g, r, d))
            log[f"group_member_fix_{r}"] += 1

    by_name = defaultdict(list)
    for nid, n in nodes.items():
        by_name[n["name"]].append(nid)
    fix_file = ENR / "manual_corrections.csv"
    if not fix_file.exists():
        return
    rows = list(csv.DictReader(open(fix_file, encoding="utf-8")))
    canon = {}
    for row in rows:
        if row["action"] == "merge":
            for a in by_name.get(row["src"], []):
                for b in by_name.get(row["dst"], [])[:1]:
                    canon[a] = b
    if canon:
        for (s, r, d), e in list(out.items()):
            if s in canon or d in canon:
                key = (canon.get(s, s), r, canon.get(d, d))
                out.pop((s, r, d))
                if key in out:
                    out[key]["support"] = str(int(out[key]["support"] or 0) + int(e["support"] or 0))
                else:
                    out[key] = dict(e, src=key[0], dst=key[2])
                    evid[key] = dict(evid.get((s, r, d)) or {"evidence": []}, src=key[0], rel=r, dst=key[2])
                log["manual_merge_edges"] += 1
    for row in rows:
        if row["action"] != "drop":
            continue
        srcs = list(out) if row["src"] == "*" else None
        for key in list(out):
            s, r, d = key
            if r != row["rel"] or nodes[d]["name"] != row["dst"] and nodes[s]["name"] != row["dst"]:
                continue
            names = {nodes[s]["name"], nodes[d]["name"]}
            if row["dst"] in names and (srcs is not None or row["src"] in names):
                out.pop(key)
                log["manual_drop"] += 1


def main():
    nodes = {r["id"]: r for r in csv.DictReader(open(OUT_DIR / "nodes.csv", encoding="utf-8"))}
    edges = {(e["src"], e["rel"], e["dst"]): e for e in csv.DictReader(open(OUT_DIR / "edges.csv", encoding="utf-8"))}
    evid = {(r["src"], r["rel"], r["dst"]): r for r in read_jsonl(OUT_DIR / "edges_evidence.jsonl")}
    name2id = defaultdict(list)
    for nid, n in nodes.items():
        name2id[n["name"]].append(nid)

    log = Counter()
    # (1) nhãn tay
    human = {}
    for r in csv.DictReader(open(OUT_DIR / "review_sample.csv", encoding="utf-8")):
        for s in name2id.get(r["src"], []):
            for d in name2id.get(r["dst"], []):
                for key in ((s, r["rel"], d), (d, r["rel"], s)):
                    if key in edges:
                        human[key] = r["label"] == "1"
    # (2) SLM kiểm chứng
    ver = {(r["src"], r["rel"], r["dst"]): r for r in read_jsonl(ENR / "verify_graph.jsonl")}

    out = {}
    for key, e in edges.items():
        e = dict(e, origin="rule", verified="", p_yes="")
        v = ver.get(key)
        if v:
            e["p_yes"] = f"{v['p'].get('YES', 0):.3f}"
        if key in human:
            if not human[key]:
                log["drop_human"] += 1
                continue
            e["verified"] = "human"
        else:
            wd_ok = key[1] == "MEMBER_OF" and wikidata_member(key[0], key[2])
            if v or not needs_llm(key[1], int(e["support"]), wd_ok):
                d = decide(key[1], v["answer"] if v else "", int(e["support"]), wd_ok)
                if d == "drop":
                    log["drop_verifier"] += 1
                    continue
                if d == "reverse":
                    key = (key[2], key[1], key[0])
                    e.update(src=key[0], dst=key[2])
                    log["reversed"] += 1
                e["verified"] = ("wikidata" if wd_ok and not v else "rule_policy" if not v
                                 else "reversed" if d == "reverse" else "yes" if v["answer"].upper().startswith("YES")
                                 else "no_kept")
            else:
                log["unverified"] += 1
        if key in out:
            continue
        out[key] = e
        ev = evid.get((e["src"], e["rel"], e["dst"])) or evid.get((key[2], key[1], key[0]))
        evid[key] = {"src": key[0], "rel": key[1], "dst": key[2], "support": int(e["support"]),
                     "evidence": ev["evidence"] if ev else []}

    # (4) cạnh mới từ SLM
    new_nodes = {}
    for r in read_jsonl(ENR / "llm_extract.jsonl"):
        for rel in r["relations"]:
            if not rel["type_ok"] or rel["rel"] not in LLM_RELS_ALLOWED:
                continue
            s, d = rel["src"], rel["dst"]
            ends = [(s, rel["src_name"], rel["src_type"]), (d, rel["dst_name"], rel["dst_type"])]
            if rel["rel"] in SYMMETRIC and s > d:
                s, d = d, s
            key = (s, rel["rel"], d)
            ev_item = {"sentence": r["sentence"], "url": r["url"], "date": r.get("date"), "trigger": "llm"}
            if key in out:
                if out[key]["origin"] == "rule":
                    out[key]["origin"] = "rule+llm"
                    log["llm_confirms_rule"] += 1
                continue
            if (d, rel["rel"], s) in out:
                continue
            for nid, nm, tp in ends:
                if nid not in nodes and nid not in new_nodes:
                    new_nodes[nid] = {"id": nid, "name": nm, "type": tp, "wikidata": nid if nid.startswith("Q") else "",
                                      "popularity": 0, "mentions": 0}
            out[key] = {"src": s, "rel": rel["rel"], "dst": d, "support": 1, "first_date": r.get("date") or "",
                        "last_date": r.get("date") or "", "langs": "vi" if "kenh14" in r["url"] or ".vn" in r["url"] else "en",
                        "sources": r["url"].split("/")[2].replace("www.", "").split(".")[0], "coref_only": 0,
                        "origin": "llm", "verified": "llm", "p_yes": ""}
            evid[key] = {"src": s, "rel": rel["rel"], "dst": d, "support": 1, "evidence": [ev_item]}
            log["llm_new_edges"] += 1
            log[f"llm_new_{rel['rel']}"] += 1
    nodes.update(new_nodes)
    log["new_nodes"] = len(new_nodes)
    log["new_nodes_not_in_gazetteer"] = sum(1 for n in new_nodes if n.startswith("NEW:"))

    clean_works(out, evid, nodes, log)
    fix_semantics(out, evid, nodes, log)
    used = {k[0] for k in out} | {k[2] for k in out}
    mentions = Counter()
    for k in out:
        mentions[k[0]] += 1
        mentions[k[2]] += 1
    fields = ["id", "name", "type", "wikidata", "popularity", "mentions"]
    with open(G2 / "nodes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for nid in sorted(used):
            n = dict(nodes[nid])
            n["mentions"] = mentions[nid]
            w.writerow({k: n.get(k, "") for k in fields})
    efields = ["src", "rel", "dst", "support", "first_date", "last_date", "langs", "sources", "coref_only", "origin",
               "verified", "p_yes"]
    with open(G2 / "edges.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=efields)
        w.writeheader()
        for e in out.values():
            w.writerow({k: e.get(k, "") for k in efields})
    write_jsonl(G2 / "edges_evidence.jsonl", [evid[k] for k in out])
    summary = {"nodes": len(used), "edges": len(out),
               "node_types": dict(Counter(nodes[n]["type"] for n in used).most_common()),
               "edge_types": dict(Counter(k[1] for k in out).most_common()),
               "origin": dict(Counter(e["origin"] for e in out.values())),
               "verified": dict(Counter(e["verified"] or "unverified" for e in out.values())),
               "log": dict(log)}
    json.dump(summary, open(G2 / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
