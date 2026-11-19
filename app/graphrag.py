"""GraphRAG trên đồ thị tri thức Neo4j + mô hình ngôn ngữ nhỏ (Qwen2.5-7B qua Ollama).

Luồng xử lý một câu hỏi:
  1. Nhận dạng thực thể trong câu hỏi (từ điển bí danh, chỉ giữ thực thể có trong đồ thị).
  2. SLM sinh truy vấn Cypher (text-to-Cypher) -> chạy chỉ đọc trên Neo4j: suy luận multi-hop.
  3. Truy xuất đồ thị con quanh thực thể + đường đi ngắn nhất giữa các cặp thực thể (GraphRAG).
  4. SLM tổng hợp câu trả lời tiếng Việt chỉ từ dữ kiện đồ thị, trích dẫn câu báo chí [n].
"""
import csv
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import ahocorasick
import requests
from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import read_jsonl  # noqa: E402
from extract import STOP_ALIASES  # noqa: E402

OLLAMA = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:7b"
WORK_TYPES = {"Song", "Album"}
CORE_RELS = ["MEMBER_OF", "DEBUTED_UNDER", "SIGNED_WITH", "RENEWED_CONTRACT", "LEFT_COMPANY", "LEFT_GROUP",
             "COLLABORATED_WITH", "BRAND_AMBASSADOR", "WON_AWARD", "NOMINATED_FOR", "PERFORMED_AT",
             "SUBSIDIARY_OF", "ACQUIRED_STAKE", "PRODUCED_FOR"]
REL_VI = {
    "MEMBER_OF": "là thành viên của", "DEBUTED_UNDER": "ra mắt dưới trướng", "SIGNED_WITH": "ký hợp đồng với",
    "RENEWED_CONTRACT": "tái ký hợp đồng với", "LEFT_COMPANY": "rời công ty", "LEFT_GROUP": "rời nhóm",
    "COLLABORATED_WITH": "hợp tác với", "BRAND_AMBASSADOR": "là đại sứ của", "RELEASED": "phát hành",
    "WON_AWARD": "đoạt giải", "NOMINATED_FOR": "được đề cử", "PERFORMED_AT": "biểu diễn tại",
    "SUBSIDIARY_OF": "là công ty con của", "ACQUIRED_STAKE": "mua cổ phần/thâu tóm",
    "PRODUCED_FOR": "sản xuất âm nhạc cho",
}
QWORDS = {w.lower() for w in STOP_ALIASES} | set("""
ai gì nào những các của với và là có không bao nhiêu được đã từng nhóm công ty nghệ sĩ nhãn hàng giải thưởng
sự kiện thành viên đại sứ hợp tác ra mắt rời ký hợp đồng the and who what which how many is are of with to in
on for a an me show list top giải sự kiện album bài hát""".split())

SCHEMA = """Đồ thị Neo4j về nghệ sĩ K-pop/US-UK, công ty giải trí, nhãn hàng (xây dựng từ báo chí).
Nhãn nút: :Entity và một trong :Artist :Group :Company :Brand :Award :Event :Song :Album
Thuộc tính nút: id, name, type, pagerank, community, degree, mentions
Quan hệ (luôn theo chiều nguồn -> đích):
 (Artist)-[:MEMBER_OF]->(Group)            (Artist|Group)-[:DEBUTED_UNDER]->(Company)
 (Artist|Group)-[:SIGNED_WITH]->(Company)  (Artist|Group)-[:RENEWED_CONTRACT]->(Company)
 (Artist|Group)-[:LEFT_COMPANY]->(Company) (Artist)-[:LEFT_GROUP]->(Group)
 (Artist|Group)-[:COLLABORATED_WITH]-(Artist|Group|Brand)  (vô hướng)
 (Artist|Group)-[:BRAND_AMBASSADOR]->(Brand)
 (Artist|Group)-[:RELEASED]->(Song|Album)
 (Artist|Group|Song|Album)-[:WON_AWARD]->(Award)  (Artist|Group|Song|Album)-[:NOMINATED_FOR]->(Award)
 (Artist|Group)-[:PERFORMED_AT]->(Event)
 (Company)-[:SUBSIDIARY_OF]->(Company)     (Company)-[:ACQUIRED_STAKE]->(Company)
 (Artist)-[:PRODUCED_FOR]->(Artist|Group)
Thuộc tính quan hệ: support (số bài báo dẫn chứng), first_date, last_date, evidence_sentences (list), evidence_urls (list)"""

FEWSHOT = """Ví dụ:
Câu hỏi: Jennie là đại sứ của những nhãn hàng nào? [Jennie id=Q1]
MATCH (a {id:'Q1'})-[r:BRAND_AMBASSADOR]->(b:Brand) RETURN a.name AS nguon, b.name AS ket_qua, r.support AS so_bai ORDER BY so_bai DESC LIMIT 20

Câu hỏi: Những nhãn hàng nào có đại sứ là nghệ sĩ cùng công ty với Jennie? [Jennie id=Q1]
MATCH (a {id:'Q1'})-[:MEMBER_OF*0..1]->(x)-[:DEBUTED_UNDER|SIGNED_WITH|RENEWED_CONTRACT]->(c:Company)
MATCH (o)-[:MEMBER_OF*0..1]->(y)-[:DEBUTED_UNDER|SIGNED_WITH|RENEWED_CONTRACT]->(c)
MATCH (o)-[r:BRAND_AMBASSADOR]->(b:Brand) WHERE o.id <> 'Q1'
RETURN c.name AS cong_ty, o.name AS nghe_si, b.name AS ket_qua, r.support AS so_bai ORDER BY so_bai DESC LIMIT 30

Câu hỏi: Những ai từng rời HYBE và sau đó ký với công ty nào? [HYBE id=Q2]
MATCH (a)-[:LEFT_COMPANY]->(h {id:'Q2'}) OPTIONAL MATCH (a)-[r:SIGNED_WITH]->(c:Company) WHERE c.id <> 'Q2'
RETURN a.name AS nghe_si, c.name AS cong_ty_moi, r.first_date AS ngay LIMIT 30

Câu hỏi: Công ty con của HYBE quản lý những nhóm nào? [HYBE id=Q2]
MATCH (s:Company)-[:SUBSIDIARY_OF*1..2]->(h {id:'Q2'}) WHERE s.id <> 'Q2' MATCH (g:Group)-[:DEBUTED_UNDER|SIGNED_WITH]->(s)
RETURN s.name AS cong_ty_con, collect(DISTINCT g.name) AS nhom LIMIT 30

Câu hỏi: Nghệ sĩ nào có PageRank cao nhất trong cộng đồng của BTS? [BTS id=Q3]
MATCH (b {id:'Q3'}) MATCH (n:Entity) WHERE n.community = b.community AND NOT n:Song AND NOT n:Album
RETURN n.name AS ten, n.type AS loai, round(n.pagerank,2) AS pagerank ORDER BY pagerank DESC LIMIT 15

Câu hỏi: BLACKPINK và Dior liên hệ với nhau như thế nào? [BLACKPINK id=Q4, Dior id=Q5]
MATCH p=allShortestPaths((a {id:'Q4'})-[*..4]-(b {id:'Q5'}))
RETURN [n IN nodes(p) | n.name] AS duong_di, [r IN relationships(p) | type(r)] AS quan_he LIMIT 5"""

FORBIDDEN = re.compile(r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD\s+CSV|CALL\s+dbms|CALL\s+gds|apoc\.(?!coll))",
                       re.I)


def env():
    cfg = {}
    for line in open(ROOT / ".env", encoding="utf-8"):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            cfg[k] = v
    return cfg


def llm(messages, temperature=0.0, max_tokens=700):
    r = requests.post(OLLAMA, json={"model": MODEL, "messages": messages, "stream": False,
                                    "options": {"temperature": temperature, "num_predict": max_tokens, "repeat_penalty": 1.15,
                                                "num_ctx": 8192}}, timeout=300)
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


class Linker:
    """Nhận dạng thực thể trong câu hỏi bằng Aho–Corasick trên bí danh của các nút có trong đồ thị."""

    def __init__(self, nodes):
        self.nodes = nodes
        names = defaultdict(set)
        for e in read_jsonl(ROOT / "data/gazetteer/entities.jsonl"):
            if e["id"] in nodes:
                for a in e["aliases"] + [e["name"]]:
                    names[a.strip()].add(e["id"])
        for nid, n in nodes.items():
            names[n["name"].strip()].add(nid)
        self.auto = ahocorasick.Automaton()
        table = defaultdict(set)
        for a, ids in names.items():
            k = a.lower()
            if len(k) < 2 or k in QWORDS:
                continue
            ids = {i for i in ids if nodes[i]["type"] not in WORK_TYPES} or ids
            if all(nodes[i]["type"] in WORK_TYPES for i in ids) and len(k) < 5:
                continue
            table[k] |= ids
        for k, ids in table.items():
            self.auto.add_word(k, (k, tuple(ids)))
        self.auto.make_automaton()
        self.short = {k for k in table if len(k) <= 3}

    def find(self, text):
        low = text.lower()
        cands = []
        for end, (k, ids) in self.auto.iter(low):
            s, e = end - len(k) + 1, end + 1
            if (s > 0 and low[s - 1].isalnum()) or (e < len(low) and low[e].isalnum()):
                continue
            if k in self.short and not text[s:e].isupper():  # 'SM', 'YG' phải viết hoa
                continue
            cands.append((s, e, ids))
        cands.sort(key=lambda c: (-(c[1] - c[0]), c[0]))
        taken, out = [], []
        for s, e, ids in cands:
            if any(s < te and e > ts for ts, te in taken):
                continue
            taken.append((s, e))
            # ưu tiên thực thể lõi, rồi thực thể được nhắc nhiều nhất trong báo
            best = max(ids, key=lambda i: (self.nodes[i]["type"] not in WORK_TYPES, int(self.nodes[i]["mentions"])))
            out.append((s, best, text[s:e]))
        seen, res = set(), []
        for _, nid, surf in sorted(out):
            if nid not in seen:
                seen.add(nid)
                res.append({"id": nid, "name": self.nodes[nid]["name"], "type": self.nodes[nid]["type"],
                            "surface": surf})
        return res


class GraphRAG:
    def __init__(self):
        cfg = env()
        self.drv = GraphDatabase.driver(cfg["NEO4J_URI"], auth=(cfg["NEO4J_USER"], cfg["NEO4J_PASSWORD"]))
        self.nodes = {r["id"]: r for r in csv.DictReader(open(ROOT / "data/graph/nodes.csv", encoding="utf-8"))}
        self.linker = Linker(self.nodes)
        self.by_name = defaultdict(list)
        for nid, n in self.nodes.items():
            self.by_name[n["name"].lower()].append(nid)
        self.gds = json.load(open(ROOT / "data/graph/neo4j_gds.json", encoding="utf-8"))
        with self.drv.session() as s:
            self.rank = {r["id"]: r["rk"] for r in s.run(
                "MATCH (n:Entity) WITH n ORDER BY n.pagerank DESC WITH collect(n.id) AS ids "
                "UNWIND range(0, size(ids)-1) AS i RETURN ids[i] AS id, i+1 AS rk")}

    # ---------------------------------------------------------------- truy vấn
    def run(self, cypher, **params):
        with self.drv.session(default_access_mode="READ") as s:
            return [dict(r) for r in s.run(cypher, **params)]

    def text2cypher(self, question, ents):
        tag = ", ".join(f"{e['name']} id={e['id']} ({e['type']})" for e in ents) or "không có"
        msgs = [
            {"role": "system", "content": "Bạn là chuyên gia Neo4j. Viết MỘT truy vấn Cypher chỉ đọc để trả lời "
             "câu hỏi. Luôn khớp thực thể bằng thuộc tính id đã cho. Đặt LIMIT <= 30. Chỉ in ra Cypher, không giải "
             "thích, không dùng ```.\n\n" + SCHEMA + "\n\n" + FEWSHOT},
            {"role": "user", "content": f"Câu hỏi: {question} [{tag}]"},
        ]
        q = llm(msgs, max_tokens=400)
        q = re.sub(r"^```\w*|```$", "", q.strip(), flags=re.M).strip().rstrip(";")
        return q

    def safe_cypher(self, q):
        if not q or FORBIDDEN.search(q) or not re.match(r"\s*(MATCH|OPTIONAL|WITH|CALL\s*\{|UNWIND|RETURN)", q, re.I):
            raise ValueError("Truy vấn không hợp lệ hoặc không phải chỉ đọc")
        if not re.search(r"\bLIMIT\s+\d+", q, re.I):
            q += " LIMIT 30"
        return self.run(q)

    def node_profile(self, nid):
        r = self.run("MATCH (n:Entity {id:$id}) OPTIONAL MATCH (n)-[x]-() "
                     "RETURN n.pagerank AS pr, n.community AS c, count(x) AS deg", id=nid)[0]
        size = self.run("MATCH (n:Entity {community:$c}) RETURN count(n) AS k", c=r["c"])[0]["k"]
        return {"pagerank": round(r["pr"] or 0, 2), "rank": self.rank.get(nid), "community": r["c"],
                "community_size": size, "degree": r["deg"]}

    def neighbourhood(self, nid, k=14):
        return self.run(
            "MATCH (a:Entity {id:$id})-[r]-(b:Entity) WHERE type(r) IN $rels "
            "RETURN startNode(r).id AS s, type(r) AS rel, endNode(r).id AS t, r.support AS support, "
            "r.evidence_sentences AS ev, r.evidence_urls AS urls, r.first_date AS d "
            "ORDER BY r.support DESC, b.pagerank DESC LIMIT $k", id=nid, rels=CORE_RELS, k=k)

    def paths(self, a, b):
        return self.run(
            "MATCH (a:Entity {id:$a}), (b:Entity {id:$b}) "
            "MATCH p = allShortestPaths((a)-[*..4]-(b)) "
            "WHERE none(n IN nodes(p)[1..-1] WHERE n:Song OR n:Album) "
            "RETURN [n IN nodes(p) | n.id] AS ns, "
            "[r IN relationships(p) | {s: startNode(r).id, rel: type(r), t: endNode(r).id, support: r.support, "
            "ev: r.evidence_sentences, urls: r.evidence_urls, d: r.first_date}] AS rs LIMIT 4", a=a, b=b)

    def edges_among(self, ids):
        return self.run(
            "MATCH (a:Entity)-[r]->(b:Entity) WHERE a.id IN $ids AND b.id IN $ids "
            "RETURN a.id AS s, type(r) AS rel, b.id AS t, r.support AS support, r.evidence_sentences AS ev, "
            "r.evidence_urls AS urls, r.first_date AS d", ids=list(ids))

    # ---------------------------------------------------------------- hỏi đáp
    def ask(self, question):
        t0 = time.time()
        steps = []
        ents = self.linker.find(question)[:5]
        steps.append({"title": "Nhận dạng thực thể",
                      "detail": ", ".join(f"{e['name']} ({e['type']})" for e in ents) or "Không tìm thấy thực thể"})

        # (2) text-to-Cypher: suy luận multi-hop trực tiếp trên đồ thị
        cypher, rows, err = "", [], None
        try:
            cypher = self.text2cypher(question, ents)
            rows = self.safe_cypher(cypher)
            seen = set()  # bỏ dòng trùng do nhiều đường khớp cùng kết quả
            rows = [r for r in rows if not (json.dumps(r, sort_keys=True, default=str) in seen
                                            or seen.add(json.dumps(r, sort_keys=True, default=str)))]
        except Exception as e:  # noqa: BLE001
            err = str(e).split("\n")[0][:300]
        steps.append({"title": "SLM sinh truy vấn Cypher (multi-hop)",
                      "detail": f"{len(rows)} dòng kết quả" if not err else "Lỗi: " + err})

        # (3) GraphRAG: đồ thị con quanh thực thể + đường đi giữa các cặp
        facts, path_list = {}, []

        def add(e):
            key = (e["s"], e["rel"], e["t"])
            if key not in facts and e["s"] in self.nodes and e["t"] in self.nodes:
                facts[key] = e

        profiles = {}
        for e in ents[:4]:
            profiles[e["id"]] = self.node_profile(e["id"])
            for x in self.neighbourhood(e["id"]):
                add(x)
        for i in range(len(ents)):
            for j in range(i + 1, len(ents)):
                for p in self.paths(ents[i]["id"], ents[j]["id"]):
                    for r in p["rs"]:
                        add(r)
                    path_list.append(p)
        # nút xuất hiện trong kết quả Cypher -> đưa vào đồ thị con
        result_ids = set()
        for row in rows:
            for v in row.values():
                for s in (v if isinstance(v, list) else [v]):
                    if isinstance(s, str) and s.lower() in self.by_name:
                        result_ids.add(max(self.by_name[s.lower()], key=lambda i: int(self.nodes[i]["mentions"])))
        sub_ids = {e["id"] for e in ents} | {k[0] for k in facts} | {k[2] for k in facts} | result_ids
        if result_ids:
            for x in self.edges_among(sub_ids):
                add(x)
        steps.append({"title": "Truy xuất đồ thị con (GraphRAG)",
                      "detail": f"{len(sub_ids)} nút, {len(facts)} cạnh, {len(path_list)} đường đi ngắn nhất"})

        # đánh số dẫn chứng: ưu tiên cạnh trên đường đi và cạnh chạm kết quả Cypher
        on_path = {(r["s"], r["rel"], r["t"]) for p in path_list for r in p["rs"]}

        def prio(k):
            return (k not in on_path, not (k[0] in result_ids or k[2] in result_ids), -(facts[k]["support"] or 0))
        ordered = sorted(facts, key=prio)
        evidence = []
        for k in ordered[:14]:
            f = facts[k]
            if f.get("ev"):
                evidence.append({"n": len(evidence) + 1, "s": self.nodes[k[0]]["name"], "rel": k[1],
                                 "t": self.nodes[k[2]]["name"], "sentence": f["ev"][0], "url": (f.get("urls") or [""])[0],
                                 "date": f.get("d"), "support": f["support"]})

        # (4) sinh câu trả lời
        nm = lambda i: self.nodes[i]["name"]  # noqa: E731
        ctx = []
        for nid, pf in profiles.items():
            ctx.append(f"- {nm(nid)} ({self.nodes[nid]['type']}): PageRank {pf['pagerank']} (hạng {pf['rank']}), "
                       f"bậc {pf['degree']}, cộng đồng #{pf['community']} gồm {pf['community_size']} nút")
        for p in path_list[:4]:
            chain = nm(p["ns"][0])
            for r, nxt in zip(p["rs"], p["ns"][1:]):
                chain += f" -[{REL_VI.get(r['rel'], r['rel'])}]- {nm(nxt)}"
            ctx.append("- Đường đi: " + chain)
        ev_lines = [f"[{e['n']}] {e['s']} {REL_VI.get(e['rel'], e['rel'])} {e['t']} (support {e['support']}): \"{e['sentence'][:220]}\""
                    for e in evidence]
        other = [f"- {nm(k[0])} {REL_VI.get(k[1], k[1])} {nm(k[2])} (support {facts[k]['support']})" for k in ordered[14:60]]
        prompt = (f"Câu hỏi: {question}\n\nKết quả truy vấn Cypher (đây là kết quả suy luận multi-hop chính, "
                  "hãy dựa vào nó để trả lời):\n{cypher or '(không có)'}\n"
                  f"{json.dumps(rows[:30], ensure_ascii=False, default=str)[:3500] if rows else '(rỗng)'}\n\n"
                  "Chỉ số mạng và đường đi:\n" + "\n".join(ctx) + "\n\nDữ kiện có dẫn chứng:\n" + "\n".join(ev_lines)
                  + ("\n\nDữ kiện khác:\n" + "\n".join(other) if other else ""))
        answer = llm([
            {"role": "system", "content": "Bạn là trợ lý phân tích mạng lưới giải trí K-pop/US-UK. Trả lời bằng "
             "tiếng Việt tự nhiên, CHỈ dựa trên dữ kiện được cung cấp. Câu đầu tiên trả lời thẳng câu hỏi (liệt kê các "
             "kết quả chính từ truy vấn Cypher). Sau đó viết mục 'Chuỗi suy luận:' nêu các bước nối thực thể bằng tên "
             "thật, ví dụ 'Jennie → thành viên BLACKPINK → ra mắt dưới YG Entertainment'. Gắn số dẫn chứng [n] sau ý "
             "tương ứng nếu có. Nếu dữ kiện không đủ, nói rõ đồ thị chưa có thông tin. Không bịa thêm, không dùng "
             "tên quan hệ tiếng Anh viết hoa."},
            {"role": "user", "content": prompt},
        ], temperature=0.1, max_tokens=600)
        answer = re.sub(r"(, ([^,\n]{1,60}))(?:, \2)+", r"\1", answer)  # SLM nhỏ đôi khi lặp lại một mục
        steps.append({"title": "SLM tổng hợp câu trả lời", "detail": MODEL})

        # đồ thị con để hiển thị
        vis_nodes = []
        for nid in sub_ids:
            n = self.nodes[nid]
            vis_nodes.append({"id": nid, "label": n["name"], "type": n["type"],
                              "focus": nid in {e["id"] for e in ents}, "result": nid in result_ids,
                              "rank": self.rank.get(nid)})
        vis_edges = [{"from": k[0], "to": k[2], "label": k[1], "support": facts[k]["support"],
                      "path": k in on_path} for k in facts]
        paths_out = [{"nodes": [nm(i) for i in p["ns"]], "rels": [r["rel"] for r in p["rs"]]} for p in path_list[:4]]
        return {"question": question, "answer": answer, "entities": ents, "profiles": profiles,
                "cypher": cypher, "rows": rows[:30], "cypher_error": err, "paths": paths_out,
                "evidence": evidence, "steps": steps, "graph": {"nodes": vis_nodes, "edges": vis_edges},
                "seconds": round(time.time() - t0, 1)}

    def overview(self):
        r = self.run("MATCH (n:Entity) WITH count(n) AS n MATCH ()-[r]->() RETURN n, count(r) AS e")[0]
        return {"nodes": r["n"], "edges": r["e"], "rel_types": self.gds.get("rel_types"),
                "communities": self.gds.get("louvain_communities"), "model": MODEL}
