"""Đánh giá chatbot trên bộ câu hỏi multi-hop có đáp án lấy từ đồ thị (KGQA).

Mỗi câu hỏi có một truy vấn Cypher "đáp án chuẩn" do nhóm viết tay; đáp án = tập tên thực thể trả về.
So sánh 4 hệ thống trên cùng SLM Qwen2.5-7B:
  llm      : chỉ hỏi SLM, không truy xuất (kiến thức có sẵn trong tham số)
  textrag  : RAG văn bản — BM25 lấy 12 câu báo liên quan nhất rồi hỏi SLM
  cypher   : bản đầu (giữa kỳ) — SLM sinh Cypher + đồ thị con
  graphrag : bản cuối kỳ — SLM định tuyến sang công cụ multi-hop + đồ thị con + chỉ số mạng
Chỉ số: recall đáp án (tỷ lệ thực thể đúng xuất hiện trong câu trả lời, tối đa 10 thực thể đầu),
Hit (recall >= 0.5), thời gian trả lời.
  python eval_qa.py [--systems graphrag cypher textrag llm] [--limit N]
Đầu ra: data/enriched/eval_qa.jsonl (từng câu) và eval_qa_summary.json
"""
import argparse
import json
import re
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graphrag import ROOT, GraphRAG  # noqa: E402

OUT = ROOT / "data/enriched"

# (mã, loại suy luận, số bước, câu hỏi, Cypher đáp án chuẩn trả về cột `x`)
QA = [
    ("Q01", "1-hop", 1, "Các thành viên của BLACKPINK là ai?",
     "MATCH (a:Artist)-[:MEMBER_OF]->(:Group {name:'Blackpink'}) RETURN a.name AS x"),
    ("Q02", "1-hop", 1, "Jennie là đại sứ của những nhãn hàng nào?",
     "MATCH (:Artist {name:'Jennie'})-[:BRAND_AMBASSADOR]->(b) RETURN b.name AS x"),
    ("Q03", "1-hop", 1, "NewJeans ra mắt dưới trướng công ty nào?",
     "MATCH (:Group {name:'NewJeans'})-[:DEBUTED_UNDER]->(c) RETURN c.name AS x"),
    ("Q04", "1-hop", 1, "Những nghệ sĩ hoặc nhóm nào là đại sứ của Dior?",
     "MATCH (a)-[:BRAND_AMBASSADOR]->(:Brand {name:'Dior'}) RETURN a.name AS x"),
    ("Q05", "1-hop", 1, "Những ai đã rời YG Entertainment?",
     "MATCH (a)-[:LEFT_COMPANY]->(:Company {name:'YG Entertainment'}) RETURN a.name AS x"),
    ("Q06", "1-hop", 1, "Các công ty con của HYBE là những công ty nào?",
     "MATCH (c:Company)-[:SUBSIDIARY_OF]->(:Company {name:'Hybe'}) RETURN c.name AS x"),
    ("Q07", "1-hop", 1, "Stray Kids đã biểu diễn tại những sự kiện nào?",
     "MATCH (:Group {name:'Stray Kids'})-[:PERFORMED_AT]->(e) RETURN e.name AS x"),
    ("Q08", "1-hop", 1, "Taylor Swift đã hợp tác âm nhạc với những ai?",
     "MATCH (:Artist {name:'Taylor Swift'})-[:COLLABORATED_WITH]-(o) RETURN o.name AS x"),
    ("Q09", "2-hop", 2, "Thành viên của BLACKPINK là đại sứ của những nhãn hàng nào?",
     "MATCH (:Group {name:'Blackpink'})<-[:MEMBER_OF]-(a)-[:BRAND_AMBASSADOR]->(b) RETURN DISTINCT b.name AS x"),
    ("Q10", "2-hop", 2, "Những ai đã rời SM Entertainment và sau đó ký với công ty nào?",
     "MATCH (a)-[:LEFT_COMPANY]->(:Company {name:'SM Entertainment'}) RETURN a.name AS x"),
    ("Q11", "2-hop", 2, "Đại sứ của Chanel thuộc những công ty quản lý nào?",
     "MATCH (a)-[:BRAND_AMBASSADOR]->(:Brand {name:'Chanel'}) MATCH (a)-[:MEMBER_OF*0..1]->()-[:DEBUTED_UNDER|SIGNED_WITH|RENEWED_CONTRACT]->(c:Company) "
     "RETURN DISTINCT c.name AS x"),
    ("Q12", "2-hop", 2, "IVE và aespa có điểm chung gì (cùng giải thưởng, sự kiện, nhãn hàng)?",
     "MATCH (:Group {name:'Ive'})-[]-(x)-[]-(:Group {name:'Aespa'}) WHERE NOT x:Song AND NOT x:Album RETURN DISTINCT x.name AS x"),
    ("Q13", "2-hop", 2, "Những nhóm nhạc nào ra mắt dưới các công ty con của HYBE?",
     "MATCH (s:Company)-[:SUBSIDIARY_OF]->(:Company {name:'Hybe'}) MATCH (g:Group)-[:DEBUTED_UNDER]->(s) RETURN DISTINCT g.name AS x"),
    ("Q14", "2-hop", 2, "Ai là thành viên của nhóm nhạc đã thắng giải Grammy?",
     "MATCH (a:Artist)-[:MEMBER_OF]->(g:Group)-[:WON_AWARD]->(:Award {name:'Grammy Awards'}) RETURN DISTINCT a.name AS x"),
    ("Q15", "2-hop", 2, "Ai cùng công ty quản lý với Jungkook?",
     "MATCH (:Artist {name:'Jung Kook'})-[:MEMBER_OF*0..1]->(x)-[:DEBUTED_UNDER|SIGNED_WITH|RENEWED_CONTRACT]->(c:Company) "
     "MATCH (o)-[:MEMBER_OF*0..1]->(y)-[:DEBUTED_UNDER|SIGNED_WITH|RENEWED_CONTRACT]->(c) WHERE (o:Artist OR o:Group) "
     "AND o.name <> 'Jung Kook' AND o <> x RETURN DISTINCT o.name AS x"),
    ("Q16", "3-hop", 3, "Nhãn hàng nào có đại sứ là nghệ sĩ cùng công ty với Jennie?",
     "MATCH (:Artist {name:'Jennie'})-[:MEMBER_OF*0..1]->(x)-[:DEBUTED_UNDER|SIGNED_WITH|RENEWED_CONTRACT]->(c:Company) "
     "MATCH (o)-[:MEMBER_OF*0..1]->(y)-[:DEBUTED_UNDER|SIGNED_WITH|RENEWED_CONTRACT]->(c) WHERE o.name <> 'Jennie' AND o <> x "
     "MATCH (o)-[:BRAND_AMBASSADOR]->(b:Brand) RETURN DISTINCT b.name AS x"),
    ("Q17", "3-hop", 3, "Thành viên các nhóm thuộc JYP Entertainment là đại sứ của những nhãn hàng nào?",
     "MATCH (a:Artist)-[:MEMBER_OF]->(g:Group)-[:DEBUTED_UNDER|SIGNED_WITH|RENEWED_CONTRACT]->(:Company {name:'JYP Entertainment'}) "
     "MATCH (a)-[:BRAND_AMBASSADOR]->(b) RETURN DISTINCT b.name AS x"),
    ("Q18", "path", 3, "Jisoo và Taylor Swift liên hệ với nhau như thế nào?",
     "MATCH p=allShortestPaths((a:Artist {name:'Jisoo'})-[*..5]-(b:Artist {name:'Taylor Swift'})) "
     "WHERE none(n IN nodes(p)[1..-1] WHERE n:Song OR n:Album) UNWIND nodes(p)[1..-1] AS n RETURN DISTINCT n.name AS x"),
    ("Q19", "path", 3, "Taylor Swift và BTS có liên hệ gì với nhau trong mạng lưới?",
     "MATCH p=allShortestPaths((a:Artist {name:'Taylor Swift'})-[*..5]-(b:Group {name:'BTS'})) "
     "WHERE none(n IN nodes(p)[1..-1] WHERE n:Song OR n:Album) UNWIND nodes(p)[1..-1] AS n RETURN DISTINCT n.name AS x"),
    ("Q20", "path", 3, "NewJeans và HYBE liên quan với nhau qua những thực thể nào?",
     "MATCH p=allShortestPaths((a:Group {name:'NewJeans'})-[*..5]-(b:Company {name:'Hybe'})) "
     "WHERE length(p) > 1 AND none(n IN nodes(p)[1..-1] WHERE n:Song OR n:Album) UNWIND nodes(p)[1..-1] AS n RETURN DISTINCT n.name AS x"),
    ("Q21", "SNA", 1, "Công ty nào có PageRank cao nhất trong mạng?",
     "MATCH (n:Company) RETURN n.name AS x ORDER BY n.pagerank DESC LIMIT 5"),
    ("Q22", "SNA", 1, "Nhóm nhạc nào có ảnh hưởng nhất mạng lưới theo PageRank?",
     "MATCH (n:Group) RETURN n.name AS x ORDER BY n.pagerank DESC LIMIT 5"),
    ("Q23", "SNA", 1, "Ai là nút cầu nối quan trọng nhất (betweenness cao nhất) trong mạng?",
     "MATCH (n:Entity) WHERE NOT n:Song AND NOT n:Album RETURN n.name AS x ORDER BY n.betweenness DESC LIMIT 5"),
    ("Q24", "SNA", 2, "Cộng đồng của Stray Kids gồm những thực thể quan trọng nào?",
     "MATCH (a:Group {name:'Stray Kids'}) MATCH (n:Entity) WHERE n.core_community = a.core_community AND n <> a "
     "RETURN n.name AS x ORDER BY n.pagerank DESC LIMIT 10"),
    ("Q25", "SNA", 2, "Nhãn hàng nào có nhiều đại sứ nhất?",
     "MATCH (a)-[:BRAND_AMBASSADOR]->(b:Brand) WITH b, count(a) AS n RETURN b.name AS x ORDER BY n DESC LIMIT 3"),
    ("Q26", "SNA", 2, "Thương hiệu thời trang nào có PageRank cao nhất?",
     "MATCH (n:Brand) RETURN n.name AS x ORDER BY n.pagerank DESC LIMIT 5"),
    ("Q27", "giao", 2, "Nhóm hoặc nghệ sĩ nào vừa biểu diễn ở Coachella vừa thắng giải MAMA?",
     "MATCH (g)-[:PERFORMED_AT]->(:Event {name:'Coachella'}) MATCH (g)-[:WON_AWARD]->(:Award {name:'MAMA Awards'}) RETURN DISTINCT g.name AS x"),
    ("Q28", "giao", 2, "Nghệ sĩ nào vừa là đại sứ của Chanel vừa là thành viên một nhóm nhạc K-pop?",
     "MATCH (a:Artist)-[:BRAND_AMBASSADOR]->(:Brand {name:'Chanel'}) MATCH (a)-[:MEMBER_OF]->(:Group) RETURN DISTINCT a.name AS x"),
    ("Q29", "giao", 2, "Công ty nào có nhiều nghệ sĩ rời đi nhất?",
     "MATCH (a)-[:LEFT_COMPANY]->(c:Company) WITH c, count(a) AS n RETURN c.name AS x ORDER BY n DESC LIMIT 3"),
    ("Q30", "giao", 2, "Nghệ sĩ nào vừa biểu diễn tại Waterbomb vừa là đại sứ của một nhãn hàng?",
     "MATCH (a)-[:PERFORMED_AT]->(:Event {name:'Waterbomb'}) MATCH (a)-[:BRAND_AMBASSADOR]->(:Brand) "
     "RETURN DISTINCT a.name AS x"),
]


def strip(s):
    s = unicodedata.normalize("NFD", s.lower().replace("đ", "d"))
    return re.sub(r"[^a-z0-9]", "", "".join(c for c in s if unicodedata.category(c) != "Mn"))


def found(name, answer_norm, aliases):
    for a in [name] + aliases.get(name, []):
        k = strip(a)
        if len(k) >= 2 and k in answer_norm:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="*", default=["graphrag", "cypher", "textrag", "llm"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    rag = GraphRAG()
    aliases = defaultdict(list)
    from common import read_jsonl
    for e in read_jsonl(ROOT / "data/gazetteer/entities.jsonl"):
        if e["type"] not in ("Song", "Album"):
            aliases[e["name"]] += [x for x in e["aliases"] if x.isascii() and len(x) > 2][:6]
    out_f = OUT / "eval_qa.jsonl"
    done = {(r["id"], r["system"]) for r in map(json.loads, open(out_f, encoding="utf-8"))} if out_f.exists() else set()
    qs = [q for q in QA if not a.only or q[0] in a.only][: a.limit]
    with open(out_f, "a", encoding="utf-8") as f:
        for qid, kind, hops, q, gold_q in qs:
            gold = [r["x"] for r in rag.run(gold_q) if r["x"]]
            if "ORDER BY" not in gold_q:  # nhiều đáp án: giữ 10 thực thể nổi bật nhất (PageRank cao nhất)
                pr = {n["name"]: float(n.get("pagerank") or 0) for n in rag.nodes.values()}
                gold = sorted(dict.fromkeys(gold), key=lambda x: -pr.get(x, 0))
            gold = gold[:10]
            if not gold:
                print(qid, "đáp án rỗng — bỏ qua", flush=True)
                continue
            for sysname in a.systems:
                if (qid, sysname) in done:
                    continue
                t = time.time()
                try:
                    res = rag.ask(q, mode=sysname)
                    ans = res["answer"]
                    tool = res.get("route", {}).get("tool") if isinstance(res.get("route"), dict) else None
                except Exception as e:  # noqa: BLE001
                    ans, tool = f"LỖI: {e}", None
                an = strip(ans)
                hit = [g for g in gold if found(g, an, aliases)]
                row = {"id": qid, "kind": kind, "hops": hops, "question": q, "system": sysname, "gold": gold,
                       "found": hit, "recall": len(hit) / len(gold), "answer": ans, "tool": tool,
                       "seconds": round(time.time() - t, 1)}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{qid} {sysname:8s} recall={row['recall']:.2f} ({len(hit)}/{len(gold)}) {row['seconds']}s tool={tool}",
                      flush=True)
    summarize()


def summarize():
    rows = [json.loads(l) for l in open(OUT / "eval_qa.jsonl", encoding="utf-8")]
    by = defaultdict(list)
    for r in rows:
        by[(r["system"], "all")].append(r)
        by[(r["system"], r["kind"])].append(r)
    summ = {}
    for (s, k), rs in sorted(by.items()):
        summ.setdefault(s, {})[k] = {"n": len(rs), "recall": sum(r["recall"] for r in rs) / len(rs),
                                     "hit": sum(r["recall"] >= 0.5 for r in rs) / len(rs),
                                     "seconds": sum(r["seconds"] for r in rs) / len(rs)}
    json.dump(summ, open(OUT / "eval_qa_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for s, v in summ.items():
        print(s, {k: (round(x["recall"], 3), round(x["hit"], 3), x["n"]) for k, x in v.items()})
    return summ


if __name__ == "__main__":
    main()
