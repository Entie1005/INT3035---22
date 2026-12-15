"""GraphRAG + suy luận multi-hop trên đồ thị tri thức Neo4j với mô hình ngôn ngữ nhỏ Qwen2.5-7B (Ollama).

Luồng xử lý một câu hỏi (phiên bản cuối kỳ):
  1. Liên kết thực thể: Aho–Corasick trên bí danh của các nút trong đồ thị.
  2. Định tuyến (router): SLM đọc câu hỏi và chọn MỘT công cụ suy luận trên đồ thị (structured output JSON):
       facts, member_facts, labelmates, labelmate_brands, company_roster, company_alumni, brand_network, company_brands, path, common,
       community, ranking, recommend_ambassadors, recommend_brands, portrait, cypher
     Mỗi công cụ là một mẫu Cypher multi-hop (1–4 bước) đã kiểm thử; 'cypher' = SLM tự sinh Cypher chỉ đọc
     (text-to-Cypher, có kiểm tra an toàn) cho câu hỏi ngoài các mẫu.
  3. GraphRAG: truy xuất đồ thị con quanh thực thể + đường đi ngắn nhất giữa các cặp thực thể + chỉ số mạng
     (PageRank, betweenness, coreness, cộng đồng) tính bằng sna.py.
  4. SLM tổng hợp câu trả lời tiếng Việt CHỈ từ dữ kiện đồ thị, kèm chuỗi suy luận và trích dẫn câu báo [n].
"""
import csv
import json
import os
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

GRAPH_DIR = ROOT / "data/graph_v2" if (ROOT / "data/graph_v2/nodes.csv").exists() else ROOT / "data/graph"
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/chat"
MODEL = os.environ.get("LLM_MODEL", "qwen2.5:7b")
WORK_TYPES = {"Song", "Album"}
CONTRACT = "DEBUTED_UNDER|SIGNED_WITH|RENEWED_CONTRACT"
CORE_RELS = ["MEMBER_OF", "DEBUTED_UNDER", "SIGNED_WITH", "RENEWED_CONTRACT", "LEFT_COMPANY", "LEFT_GROUP",
             "COLLABORATED_WITH", "BRAND_AMBASSADOR", "WON_AWARD", "NOMINATED_FOR", "PERFORMED_AT",
             "SUBSIDIARY_OF", "ACQUIRED_STAKE", "PRODUCED_FOR", "LEGAL_ACTION"]
REL_VI = {
    "MEMBER_OF": "là thành viên của", "DEBUTED_UNDER": "ra mắt dưới trướng", "SIGNED_WITH": "ký hợp đồng với",
    "RENEWED_CONTRACT": "tái ký hợp đồng với", "LEFT_COMPANY": "rời công ty", "LEFT_GROUP": "rời nhóm",
    "COLLABORATED_WITH": "hợp tác với", "BRAND_AMBASSADOR": "là đại sứ của", "RELEASED": "phát hành",
    "WON_AWARD": "đoạt giải", "NOMINATED_FOR": "được đề cử", "PERFORMED_AT": "biểu diễn tại",
    "SUBSIDIARY_OF": "là công ty con của", "ACQUIRED_STAKE": "mua cổ phần/thâu tóm",
    "PRODUCED_FOR": "sản xuất âm nhạc cho", "LEGAL_ACTION": "kiện/tố cáo",
}
QWORDS = {w.lower() for w in STOP_ALIASES} | set("""
ai gì nào những các của với và là có không bao nhiêu được đã từng nhóm công ty nghệ sĩ nhãn hàng giải thưởng
sự kiện thành viên đại sứ hợp tác ra mắt rời ký hợp đồng the and who what which how many is are of with to in
on for a an me show list top giải sự kiện album bài hát cộng đồng hạt nhân""".split())

SCHEMA = """Đồ thị Neo4j về nghệ sĩ K-pop/US-UK, công ty giải trí, nhãn hàng (xây dựng từ báo chí).
Nhãn nút: :Entity và một trong :Artist :Group :Company :Brand :Award :Event :Song :Album
Thuộc tính nút: id, name, type, pagerank, pagerank_rank, degree, betweenness, coreness, core_community, core_coreness
Quan hệ (luôn theo chiều nguồn -> đích):
 (Artist)-[:MEMBER_OF]->(Group)            (Artist|Group)-[:DEBUTED_UNDER]->(Company)
 (Artist|Group)-[:SIGNED_WITH]->(Company)  (Artist|Group)-[:RENEWED_CONTRACT]->(Company)
 (Artist|Group)-[:LEFT_COMPANY]->(Company) (Artist)-[:LEFT_GROUP]->(Group)
 (Artist|Group)-[:COLLABORATED_WITH]-(Artist|Group)  (vô hướng)
 (Artist|Group)-[:BRAND_AMBASSADOR]->(Brand)
 (Artist|Group)-[:RELEASED]->(Song|Album)
 (Artist|Group|Song|Album)-[:WON_AWARD]->(Award|Event)  (Artist|Group|Song|Album)-[:NOMINATED_FOR]->(Award)
 (Artist|Group)-[:PERFORMED_AT]->(Event|Award)
 (Company)-[:SUBSIDIARY_OF]->(Company)     (Company)-[:ACQUIRED_STAKE]->(Company)
 (Artist)-[:PRODUCED_FOR]->(Artist|Group)  (Artist|Group|Company)-[:LEGAL_ACTION]->(Artist|Group|Company)
Thuộc tính quan hệ: support (số bài báo dẫn chứng), first_date, last_date, evidence_sentences (list), evidence_urls (list)"""

FEWSHOT = """Ví dụ:
Câu hỏi: Jimin là đại sứ của những thương hiệu nào? [Jimin id=Q1]
MATCH (a {id:'Q1'})-[r:BRAND_AMBASSADOR]->(b:Brand) RETURN a.name AS nguon, b.name AS ket_qua, r.support AS so_bai ORDER BY so_bai DESC LIMIT 20

Câu hỏi: Những ai từng rời HYBE và sau đó ký với công ty nào? [HYBE id=Q2]
MATCH (a)-[:LEFT_COMPANY]->(h {id:'Q2'}) OPTIONAL MATCH (a)-[r:SIGNED_WITH]->(c:Company) WHERE c.id <> 'Q2'
RETURN a.name AS nghe_si, c.name AS cong_ty_moi, r.first_date AS ngay LIMIT 30

Câu hỏi: Ai vừa biểu diễn ở Lollapalooza vừa thắng giải Golden Disc? [Lollapalooza id=Q6, Golden Disc Awards id=Q7]
MATCH (g)-[:PERFORMED_AT]->({id:'Q6'}) MATCH (g)-[:WON_AWARD]->({id:'Q7'}) RETURN g.name AS ket_qua LIMIT 30

Câu hỏi: TWICE và Nike liên hệ với nhau như thế nào? [TWICE id=Q4, Nike id=Q5]
MATCH p=allShortestPaths((a {id:'Q4'})-[*..4]-(b {id:'Q5'}))
RETURN [n IN nodes(p) | n.name] AS duong_di, [r IN relationships(p) | type(r)] AS quan_he LIMIT 5"""

FORBIDDEN = re.compile(r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD\s+CSV|CALL\s+dbms|CALL\s+gds|apoc\.(?!coll))",
                       re.I)

# ------------------------------------------------------------------ công cụ suy luận multi-hop
TOOLS = {
    "facts": "Các quan hệ trực tiếp (1 bước) của MỘT thực thể, có thể lọc theo loại quan hệ. VD: thành viên của nhóm X, "
             "X là đại sứ nhãn nào, X thắng giải gì, X ra mắt dưới công ty nào, X hợp tác với ai.",
    "member_facts": "Quan hệ của các THÀNH VIÊN nhóm X (2 bước: thành viên -> đại sứ/giải/hợp tác/công ty...).",
    "labelmates": "Nghệ sĩ/nhóm CÙNG CÔNG TY với X (2–3 bước: X -> nhóm -> công ty <- nghệ sĩ khác).",
    "labelmate_brands": "Nhãn hàng có đại sứ là nghệ sĩ cùng công ty với X (3–4 bước).",
    "company_roster": "Nghệ sĩ/nhóm thuộc công ty X và các công ty con của X (2–3 bước qua SUBSIDIARY_OF).",
    "company_alumni": "Ai đã rời công ty X và sau đó ký với công ty nào (2 bước).",
    "brand_network": "Các CÔNG TY quản lý những đại sứ của nhãn hàng X; nhãn hàng X gắn với công ty nào (2–3 bước).",
    "company_brands": "Các NHÃN HÀNG có đại sứ là nghệ sĩ/nhóm (kể cả thành viên) thuộc công ty X và công ty con (3–4 bước).",
    "path": "Hai thực thể liên hệ với nhau thế nào: đường đi ngắn nhất giữa A và B.",
    "common": "Điểm chung của A và B: các nút cùng nối với cả hai (cùng giải, cùng sự kiện, cùng nhãn hàng, cùng công ty).",
    "community": "Cộng đồng (Louvain) chứa X: các thành viên quan trọng nhất và hạt nhân k-core của cộng đồng.",
    "ranking": "Xếp hạng toàn mạng theo PageRank/betweenness/bậc, có thể lọc theo loại nút (Artist, Group, Company, Brand...). "
               "VD: nhóm nhạc có ảnh hưởng nhất, công ty trung tâm nhất, nút cầu nối quan trọng nhất.",
    "recommend_ambassadors": "Gợi ý nghệ sĩ/nhóm tiềm năng làm đại sứ cho nhãn hàng X (dự đoán liên kết).",
    "recommend_brands": "Gợi ý nhãn hàng tiềm năng cho nghệ sĩ/nhóm X (dự đoán liên kết).",
    "portrait": "Chân dung tổng quan của X: chỉ số mạng, vai trò, các quan hệ chính.",
    "cypher": "Câu hỏi phức tạp khác không khớp các công cụ trên (giao/hợp nhiều điều kiện, đếm, lọc thời gian...).",
}
METRICS = {"pagerank": "pagerank", "betweenness": "betweenness", "degree": "degree", "coreness": "core_coreness"}
ROUTER_SCHEMA = {"type": "object", "properties": {
    "tool": {"type": "string", "enum": list(TOOLS)},
    "relations": {"type": "array", "items": {"type": "string", "enum": CORE_RELS + ["RELEASED"]}},
    "node_type": {"type": "string", "enum": ["Any", "Artist", "Group", "Company", "Brand", "Award", "Event"]},
    "metric": {"type": "string", "enum": list(METRICS)}},
    "required": ["tool"]}
ROUTER_FEWSHOT = """Ví dụ (câu hỏi -> JSON):
"Nhóm SEVENTEEN gồm những thành viên nào?" -> {"tool":"facts","relations":["MEMBER_OF"]}
"V của BTS làm đại sứ cho thương hiệu nào?" -> {"tool":"facts","relations":["BRAND_AMBASSADOR"]}
"BTS từng thắng những giải nào?" -> {"tool":"facts","relations":["WON_AWARD"]}
"Các thành viên TWICE từng hợp tác với ai?" -> {"tool":"member_facts","relations":["COLLABORATED_WITH"]}
"Những nghệ sĩ nào cùng công ty với Karina?" -> {"tool":"labelmates"}
"Đồng nghiệp cùng công ty của Wonyoung làm đại sứ cho nhãn nào?" -> {"tool":"labelmate_brands"}
"Kakao Entertainment quản lý những nghệ sĩ nào?" -> {"tool":"company_roster"}
"Cube Entertainment đã mất những nghệ sĩ nào và họ chuyển đi đâu?" -> {"tool":"company_alumni"}
"Các đại sứ của Prada do công ty nào quản lý?" -> {"tool":"brand_network"}
"Nghệ sĩ của Starship là đại sứ những nhãn hàng nào?" -> {"tool":"company_brands"}
"Ed Sheeran và IU liên quan với nhau thế nào?" -> {"tool":"path"}
"TWICE và Red Velvet có điểm gì chung?" -> {"tool":"common"}
"BIGBANG thuộc cộng đồng nào trong mạng?" -> {"tool":"community"}
"Giải thưởng nào quan trọng nhất trong mạng?" -> {"tool":"ranking","node_type":"Award","metric":"pagerank"}
"Nghệ sĩ nào kết nối nhiều cụm khác nhau nhất?" -> {"tool":"ranking","node_type":"Artist","metric":"betweenness"}
"Dior nên chọn ai làm đại sứ tiếp theo?" -> {"tool":"recommend_ambassadors"}
"Nhãn hàng nào phù hợp với IU?" -> {"tool":"recommend_brands"}
"Cho tôi biết tổng quan về NewJeans" -> {"tool":"portrait"}
"Có bao nhiêu nghệ sĩ ký hợp đồng mới trong năm 2025?" -> {"tool":"cypher"}"""


def env():
    cfg = dict(NEO4J_URI="bolt://localhost:7687", NEO4J_USER="neo4j", NEO4J_PASSWORD="neo4j")
    f = ROOT / ".env"
    if f.exists():
        for line in open(f, encoding="utf-8"):
            if "=" in line:
                k, v = line.strip().split("=", 1)
                cfg[k] = v
    cfg.update({k: v for k, v in os.environ.items() if k.startswith("NEO4J_")})
    return cfg


def llm(messages, temperature=0.0, max_tokens=700, fmt=None):
    body = {"model": MODEL, "messages": messages, "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens, "repeat_penalty": 1.1,
                        "num_ctx": 8192, "seed": 42}}
    if fmt:
        body["format"] = fmt
    r = requests.post(OLLAMA, json=body, timeout=600)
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
            best = max(ids, key=lambda i: (self.nodes[i]["type"] not in WORK_TYPES, float(self.nodes[i].get("pagerank") or 0),
                                           int(self.nodes[i]["mentions"])))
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
        self.nodes = {r["id"]: r for r in csv.DictReader(open(GRAPH_DIR / "nodes.csv", encoding="utf-8"))}
        mf = GRAPH_DIR / "sna/node_metrics.csv"
        if mf.exists():
            for r in csv.DictReader(open(mf, encoding="utf-8")):
                if r["id"] in self.nodes:
                    self.nodes[r["id"]].update(pagerank=r["pagerank"], rank=int(r["pagerank_rank"]))
        self.linker = Linker(self.nodes)
        self.by_name = defaultdict(list)
        for nid, n in self.nodes.items():
            self.by_name[n["name"].lower()].append(nid)
        sf = GRAPH_DIR / "sna/sna.json"
        self.sna = json.load(open(sf, encoding="utf-8")) if sf.exists() else {}

    # ---------------------------------------------------------------- RAG văn bản (baseline BM25)
    def bm25_search(self, q, k=10):
        if not hasattr(self, "_bm25"):
            from rank_bm25 import BM25Okapi
            seen, self._docs = set(), []
            for r in read_jsonl(GRAPH_DIR / "edges_evidence.jsonl"):
                for x in r["evidence"]:
                    if x["sentence"] not in seen:
                        seen.add(x["sentence"])
                        self._docs.append(x)
            self._bm25 = BM25Okapi([re.findall(r"\w+", d["sentence"].lower()) for d in self._docs])
        sc = self._bm25.get_scores(re.findall(r"\w+", q.lower()))
        top = sorted(range(len(sc)), key=lambda i: -sc[i])[:k]
        return [{"sentence": self._docs[i]["sentence"], "url": self._docs[i]["url"]} for i in top]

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
        return re.sub(r"^```\w*|```$", "", q.strip(), flags=re.M).strip().rstrip(";")

    def safe_cypher(self, q):
        if not q or FORBIDDEN.search(q) or not re.match(r"\s*(MATCH|OPTIONAL|WITH|CALL\s*\{|UNWIND|RETURN)", q, re.I):
            raise ValueError("Truy vấn không hợp lệ hoặc không phải chỉ đọc")
        if not re.search(r"\bLIMIT\s+\d+", q, re.I):
            q += " LIMIT 30"
        return self.run(q)

    def route(self, question, ents):
        tag = ", ".join(f"{e['name']} ({e['type']})" for e in ents) or "không có"
        sys_p = ("Bạn là bộ định tuyến cho chatbot hỏi đáp trên đồ thị tri thức K-pop/US-UK. Chọn MỘT công cụ phù hợp nhất "
                 "với câu hỏi và trả về JSON.\nCông cụ:\n" + "\n".join(f"- {k}: {v}" for k, v in TOOLS.items())
                 + "\n\n" + ROUTER_FEWSHOT)
        out = llm([{"role": "system", "content": sys_p},
                   {"role": "user", "content": f"Câu hỏi: \"{question}\" (thực thể nhận dạng được: {tag})"}],
                  max_tokens=80, fmt=ROUTER_SCHEMA)
        try:
            r = json.loads(out)
        except json.JSONDecodeError:
            r = {"tool": "cypher"}
        if r.get("tool") not in TOOLS:
            r["tool"] = "cypher"
        need = {"path": 2, "common": 2, "ranking": 0, "cypher": 0}
        if len(ents) < need.get(r["tool"], 1):  # thiếu thực thể -> dùng text-to-Cypher
            r["tool"] = "ranking" if not ents and r["tool"] != "cypher" else "cypher"
        return r

    def tool(self, name, ents, args, question):
        """Chạy công cụ suy luận; trả về (cypher, params, rows)."""
        ids = [e["id"] for e in ents]
        a = ids[0] if ids else None
        rels = [x for x in (args.get("relations") or []) if x] or None
        T = {
            "facts": ("MATCH (a:Entity {id:$a})-[r]-(b:Entity) WHERE ($rels IS NULL OR type(r) IN $rels) "
                      "AND ($rels IS NOT NULL OR NOT b:Song AND NOT b:Album) "
                      "RETURN a.name AS chu_the, type(r) AS quan_he, CASE WHEN startNode(r)=a THEN '->' ELSE '<-' END AS chieu, "
                      "b.name AS ket_qua, b.type AS loai, r.support AS so_bai, r.first_date AS ngay "
                      "ORDER BY so_bai DESC, b.pagerank DESC LIMIT 40"),
            "member_facts": ("MATCH (g:Entity {id:$a})<-[:MEMBER_OF]-(m:Artist)-[r]-(b:Entity) "
                             "WHERE ($rels IS NULL OR type(r) IN $rels) AND b <> g AND NOT b:Song AND NOT b:Album "
                             "AND type(r) <> 'MEMBER_OF' "
                             "WITH b, type(r) AS quan_he, collect(DISTINCT m.name) AS thanh_vien, sum(r.support) AS so_bai "
                             "RETURN b.name AS ket_qua, b.type AS loai, quan_he, thanh_vien, so_bai "
                             "ORDER BY size(thanh_vien) DESC, so_bai DESC LIMIT 30"),
            "labelmates": (f"MATCH (a:Entity {{id:$a}})-[:MEMBER_OF*0..1]->(x)-[:{CONTRACT}]->(c:Company) "
                           "WHERE NOT (x)-[:LEFT_COMPANY]->(c) "
                           f"MATCH (o)-[:MEMBER_OF*0..1]->(y)-[:{CONTRACT}]->(c) WHERE (o:Artist OR o:Group) AND o <> a AND o <> x "
                           "AND NOT (y)-[:LEFT_COMPANY]->(c) AND NOT (a)-[:MEMBER_OF]->(o) AND NOT (o)-[:MEMBER_OF]->(x) "
                           "AND NOT (a)-[:MEMBER_OF]->()<-[:MEMBER_OF]-(o) "
                           "WITH c, o ORDER BY o.pagerank DESC "
                           "RETURN c.name AS cong_ty, collect(DISTINCT o.name)[..25] AS ket_qua, count(DISTINCT o) AS so_luong "
                           "ORDER BY so_luong DESC LIMIT 5"),
            "labelmate_brands": (f"MATCH (a:Entity {{id:$a}})-[:MEMBER_OF*0..1]->(x)-[:{CONTRACT}]->(c:Company) "
                                 f"MATCH (o)-[:MEMBER_OF*0..1]->(y)-[:{CONTRACT}]->(c) WHERE o <> a AND o <> x "
                                 "MATCH (o)-[r:BRAND_AMBASSADOR]->(b:Brand) "
                                 "RETURN c.name AS cong_ty, o.name AS nghe_si, b.name AS ket_qua, r.support AS so_bai "
                                 "ORDER BY so_bai DESC LIMIT 30"),
            "company_roster": (f"MATCH (s:Company)-[:SUBSIDIARY_OF*0..2]->(c:Entity {{id:$a}}) "
                               f"MATCH (g)-[r:{CONTRACT}]->(s) WHERE (g:Group OR g:Artist) AND NOT (g)-[:LEFT_COMPANY]->(s) "
                               "RETURN s.name AS cong_ty, collect(DISTINCT g.name)[..30] AS ket_qua, count(DISTINCT g) AS so_luong "
                               "ORDER BY so_luong DESC LIMIT 15"),
            "company_alumni": ("MATCH (a)-[l:LEFT_COMPANY]->(c:Entity {id:$a}) "
                               "OPTIONAL MATCH (a)-[r:SIGNED_WITH]->(n:Company) WHERE n <> c "
                               "WITH a, l, collect(DISTINCT n.name) AS cong_ty_moi "
                               "RETURN a.name AS ket_qua, l.first_date AS ngay_roi, cong_ty_moi, l.support AS so_bai "
                               "ORDER BY so_bai DESC, a.pagerank DESC LIMIT 30"),
            "brand_network": ("MATCH (a)-[r:BRAND_AMBASSADOR]->(b:Entity {id:$a}) "
                              f"MATCH (a)-[:MEMBER_OF*0..1]->()-[:{CONTRACT}]->(c:Company) "
                              "WITH c, collect(DISTINCT a.name) AS dai_su, sum(r.support) AS so_bai "
                              "RETURN c.name AS ket_qua, dai_su, so_bai ORDER BY size(dai_su) DESC, c.pagerank DESC LIMIT 20"),
            "company_brands": (f"MATCH (s:Company)-[:SUBSIDIARY_OF*0..2]->(c:Entity {{id:$a}}) "
                               f"MATCH (o)-[:MEMBER_OF*0..1]->(y)-[:{CONTRACT}]->(s) WHERE (o:Artist OR o:Group) "
                               "MATCH (o)-[r:BRAND_AMBASSADOR]->(b:Brand) "
                               "WITH b, collect(DISTINCT o.name) AS dai_su, sum(r.support) AS so_bai "
                               "RETURN b.name AS ket_qua, dai_su, so_bai ORDER BY size(dai_su) DESC, so_bai DESC, b.pagerank DESC LIMIT 25"),
            "path": ("MATCH (a:Entity {id:$a}), (b:Entity {id:$b}) MATCH p = allShortestPaths((a)-[*..5]-(b)) "
                     "WHERE none(n IN nodes(p)[1..-1] WHERE n:Song OR n:Album) "
                     "RETURN [n IN nodes(p) | n.name] AS duong_di, [r IN relationships(p) | type(r)] AS quan_he, "
                     "length(p) AS so_buoc LIMIT 6"),
            "common": ("MATCH (a:Entity {id:$a})-[r1]-(x:Entity)-[r2]-(b:Entity {id:$b}) WHERE NOT x:Song AND NOT x:Album "
                       "RETURN x.name AS ket_qua, x.type AS loai, type(r1) AS quan_he_a, type(r2) AS quan_he_b "
                       "ORDER BY x.pagerank DESC LIMIT 30"),
            "community": ("MATCH (a:Entity {id:$a}) MATCH (n:Entity) WHERE n.core_community = a.core_community "
                          "WITH a, n ORDER BY n.pagerank DESC "
                          "WITH a, collect(n) AS ms, max(n.core_coreness) AS kmax "
                          "RETURN a.core_community AS cong_dong, size(ms) AS kich_thuoc, "
                          "[m IN ms[..15] | m.name + ' (' + m.type + ')'] AS thanh_vien_hang_dau, "
                          "[m IN ms WHERE m.core_coreness = kmax | m.name][..12] AS hat_nhan, kmax AS k_hat_nhan"),
            "ranking": None,
            "recommend_ambassadors": (
                "MATCH (b:Entity {id:$a})<-[:BRAND_AMBASSADOR]-(amb) "
                f"MATCH (amb)-[:MEMBER_OF|COLLABORATED_WITH|{CONTRACT}|BRAND_AMBASSADOR]-(x)-[:MEMBER_OF|COLLABORATED_WITH|{CONTRACT}|BRAND_AMBASSADOR]-(c) "
                "WHERE (c:Artist OR c:Group) AND c <> amb AND NOT (c)-[:BRAND_AMBASSADOR]->(b) AND NOT x:Award "
                "WITH c, count(DISTINCT x) + count(DISTINCT amb) AS diem, collect(DISTINCT x.name)[..4] AS qua "
                "RETURN c.name AS ket_qua, c.type AS loai, diem, qua, round(c.pagerank*1000, 2) AS pagerank_x1000 "
                "ORDER BY diem DESC, c.pagerank DESC LIMIT 10"),
            "recommend_brands": (
                f"MATCH (a:Entity {{id:$a}})-[:MEMBER_OF|COLLABORATED_WITH|{CONTRACT}]-(x)-[:MEMBER_OF|COLLABORATED_WITH|{CONTRACT}]-(peer) "
                "WHERE peer <> a AND (peer:Artist OR peer:Group) "
                "MATCH (peer)-[:BRAND_AMBASSADOR]->(b:Brand) WHERE NOT (a)-[:BRAND_AMBASSADOR]->(b) "
                "WITH b, count(DISTINCT peer) AS diem, collect(DISTINCT peer.name)[..4] AS dai_su_tuong_dong "
                "RETURN b.name AS ket_qua, diem, dai_su_tuong_dong ORDER BY diem DESC, b.pagerank DESC LIMIT 10"),
            "portrait": ("MATCH (a:Entity {id:$a})-[r]-(b:Entity) WHERE NOT b:Song AND NOT b:Album "
                         "WITH a, type(r) AS quan_he, collect(b.name)[..8] AS ds, count(*) AS n "
                         "RETURN a.name AS chu_the, quan_he, n AS so_luong, ds AS ket_qua ORDER BY n DESC LIMIT 15"),
        }
        if name == "ranking":
            metric = METRICS.get(args.get("metric") or "pagerank", "pagerank")
            nt = args.get("node_type") or "Any"
            q = (f"MATCH (n:Entity) WHERE ($t = 'Any' AND NOT n:Song AND NOT n:Album) OR n.type = $t "
                 f"RETURN n.name AS ket_qua, n.type AS loai, round(n.{metric}*1e4)/1e4 AS {metric}, n.pagerank_rank AS hang_pagerank "
                 f"ORDER BY n.{metric} DESC LIMIT 15")
            return q, {"t": nt}, self.run(q, t=nt)
        if name == "cypher":
            q = self.text2cypher(question, ents)
            return q, {}, self.safe_cypher(q)
        q = T[name]
        params = {"a": a, "b": ids[1] if len(ids) > 1 else None, "rels": rels}
        return q, params, self.run(q, **params)

    def node_profile(self, nid):
        r = self.run("MATCH (n:Entity {id:$id}) OPTIONAL MATCH (n)-[x]-() "
                     "RETURN n.pagerank AS pr, n.pagerank_rank AS rk, n.betweenness AS btw, n.core_community AS c, "
                     "n.core_coreness AS k, count(x) AS deg", id=nid)[0]
        size = self.run("MATCH (n:Entity {core_community:$c}) RETURN count(n) AS k", c=r["c"])[0]["k"] if r["c"] is not None else 0
        return {"pagerank": round((r["pr"] or 0) * 1000, 3), "rank": r["rk"], "betweenness": round(r["btw"] or 0, 4),
                "community": r["c"], "community_size": size, "coreness": r["k"], "degree": r["deg"]}

    def neighbourhood(self, nid, k=14):
        return self.run(
            "MATCH (a:Entity {id:$id})-[r]-(b:Entity) WHERE type(r) IN $rels "
            "RETURN startNode(r).id AS s, type(r) AS rel, endNode(r).id AS t, r.support AS support, "
            "r.evidence_sentences AS ev, r.evidence_urls AS urls, r.first_date AS d "
            "ORDER BY r.support DESC, b.pagerank DESC LIMIT $k", id=nid, rels=CORE_RELS, k=k)

    def paths(self, a, b):
        return self.run(
            "MATCH (a:Entity {id:$a}), (b:Entity {id:$b}) "
            "MATCH p = allShortestPaths((a)-[*..5]-(b)) "
            "WHERE none(n IN nodes(p)[1..-1] WHERE n:Song OR n:Album) "
            "RETURN [n IN nodes(p) | n.id] AS ns, "
            "[r IN relationships(p) | {s: startNode(r).id, rel: type(r), t: endNode(r).id, support: r.support, "
            "ev: r.evidence_sentences, urls: r.evidence_urls, d: r.first_date}] AS rs LIMIT 4", a=a, b=b)

    def edges_among(self, ids):
        return self.run(
            "MATCH (a:Entity)-[r]->(b:Entity) WHERE a.id IN $ids AND b.id IN $ids "
            "RETURN a.id AS s, type(r) AS rel, b.id AS t, r.support AS support, r.evidence_sentences AS ev, "
            "r.evidence_urls AS urls, r.first_date AS d", ids=list(ids))

    def result_ids(self, rows):
        out = []
        for row in rows:
            for v in row.values():
                for s in (v if isinstance(v, list) else [v]):
                    if isinstance(s, str):
                        s = re.sub(r" \((Artist|Group|Company|Brand|Award|Event)\)$", "", s)
                        if s.lower() in self.by_name:
                            out.append(max(self.by_name[s.lower()], key=lambda i: int(self.nodes[i]["mentions"])))
        return list(dict.fromkeys(out))

    # ---------------------------------------------------------------- hỏi đáp
    def ask(self, question, mode="graphrag"):
        """mode: graphrag (router + công cụ + đồ thị con) | cypher (chỉ text-to-Cypher + đồ thị con, bản đầu)
        | textrag (RAG văn bản BM25 trên câu báo) | llm (không truy xuất)."""
        t0 = time.time()
        steps = []
        if mode == "textrag":
            hits = self.bm25_search(question, k=12)
            ctx = "\n".join(f"[{i + 1}] {h['sentence']}" for i, h in enumerate(hits))
            ans = llm([{"role": "system", "content": "Bạn là trợ lý về K-pop/US-UK. Trả lời bằng tiếng Việt CHỈ dựa trên các "
                        "đoạn văn được cung cấp, gắn số [n] của đoạn dùng làm dẫn chứng. Nếu không đủ thông tin, nói rõ."},
                       {"role": "user", "content": f"Đoạn văn:\n{ctx}\n\nCâu hỏi: {question}"}], temperature=0.1, max_tokens=420)
            return {"question": question, "answer": ans, "mode": mode, "passages": hits, "seconds": round(time.time() - t0, 1)}
        if mode == "llm":
            ans = llm([{"role": "system", "content": "Bạn là trợ lý về K-pop/US-UK. Trả lời ngắn gọn bằng tiếng Việt."},
                       {"role": "user", "content": question}], temperature=0.1, max_tokens=420)
            return {"question": question, "answer": ans, "mode": mode, "seconds": round(time.time() - t0, 1)}
        ents = self.linker.find(question)[:5]
        steps.append({"title": "Liên kết thực thể",
                      "detail": ", ".join(f"{e['name']} ({e['type']})" for e in ents) or "Không tìm thấy thực thể"})

        # (2) định tuyến + công cụ suy luận multi-hop
        cypher, rows, err, route = "", [], None, {"tool": "cypher"}
        try:
            if mode == "graphrag":
                route = self.route(question, ents)
                steps.append({"title": "SLM định tuyến câu hỏi", "detail": json.dumps(route, ensure_ascii=False)})
            cypher, params, rows = self.tool(route["tool"], ents, route, question)
            if not rows and route["tool"] not in ("cypher",) and mode == "graphrag":
                steps.append({"title": f"Công cụ {route['tool']} không có kết quả", "detail": "Chuyển sang text-to-Cypher"})
                route["tool"] = "cypher"
                cypher, params, rows = self.tool("cypher", ents, route, question)
            seen = set()
            rows = [r for r in rows if not (json.dumps(r, sort_keys=True, default=str) in seen
                                            or seen.add(json.dumps(r, sort_keys=True, default=str)))]
        except Exception as e:  # noqa: BLE001
            err = str(e).split("\n")[0][:300]
            if mode == "graphrag" and route.get("tool") != "cypher":
                steps.append({"title": f"Công cụ {route['tool']} lỗi", "detail": "Chuyển sang text-to-Cypher"})
                route["tool"] = "cypher"
                try:
                    cypher, params, rows = self.tool("cypher", ents, route, question)
                    err = None
                except Exception as e2:  # noqa: BLE001
                    err = str(e2).split("\n")[0][:300]
        steps.append({"title": f"Suy luận multi-hop trên Neo4j ({route['tool']})",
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
            for x in self.neighbourhood(e["id"], k=10 if rows else 16):
                add(x)
        for i in range(len(ents)):
            for j in range(i + 1, len(ents)):
                for p in self.paths(ents[i]["id"], ents[j]["id"]):
                    for r in p["rs"]:
                        add(r)
                    path_list.append(p)
        res_ids = set(self.result_ids(rows)[:40])
        sub_ids = {e["id"] for e in ents} | {k[0] for k in facts} | {k[2] for k in facts} | res_ids
        if res_ids:
            for x in self.edges_among(sub_ids):
                add(x)
        steps.append({"title": "Truy xuất đồ thị con (GraphRAG)",
                      "detail": f"{len(sub_ids)} nút, {len(facts)} cạnh, {len(path_list)} đường đi ngắn nhất"})

        on_path = {(r["s"], r["rel"], r["t"]) for p in path_list for r in p["rs"]}

        def prio(k):
            return (k not in on_path, not (k[0] in res_ids or k[2] in res_ids), -(facts[k]["support"] or 0))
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
            ctx.append(f"- {nm(nid)} ({self.nodes[nid]['type']}): PageRank {pf['pagerank']}e-3 (hạng {pf['rank']}/"
                       f"{len(self.nodes)}), bậc {pf['degree']}, betweenness {pf['betweenness']}, coreness {pf['coreness']}, "
                       f"cộng đồng #{pf['community']} gồm {pf['community_size']} nút")
        for p in path_list[:4]:
            chain = nm(p["ns"][0])
            for r, nxt in zip(p["rs"], p["ns"][1:]):
                chain += f" -[{REL_VI.get(r['rel'], r['rel'])}]- {nm(nxt)}"
            ctx.append("- Đường đi: " + chain)
        ev_lines = [f"[{e['n']}] {e['s']} {REL_VI.get(e['rel'], e['rel'])} {e['t']} (support {e['support']}): \"{e['sentence'][:220]}\""
                    for e in evidence]
        other = [f"- {nm(k[0])} {REL_VI.get(k[1], k[1])} {nm(k[2])} (support {facts[k]['support']})" for k in ordered[14:50]]
        main_vals = []
        for row in rows:
            for k in ("ket_qua", "duong_di", "thanh_vien_hang_dau", "hat_nhan"):
                v = row.get(k)
                for x in (v if isinstance(v, list) else [v]):
                    if isinstance(x, str) and x not in main_vals:
                        main_vals.append(x)
        summary = (f"DANH SÁCH KẾT QUẢ CHÍNH ({len(main_vals)}): " + ", ".join(main_vals[:40]) + "\n\n") if main_vals else ""
        prompt = (f"Câu hỏi: {question}\n\n{summary}Kết quả suy luận trên đồ thị (công cụ {route['tool']}; đây là kết quả chính, "
                  f"hãy dựa vào nó để trả lời):\n"
                  f"{json.dumps(rows[:30], ensure_ascii=False, default=str)[:3500] if rows else '(rỗng)'}\n\n"
                  "Chỉ số mạng và đường đi:\n" + "\n".join(ctx) + "\n\nDữ kiện có dẫn chứng:\n" + "\n".join(ev_lines)
                  + ("\n\nDữ kiện khác:\n" + "\n".join(other) if other else ""))
        answer = llm([
            {"role": "system", "content": "Bạn là trợ lý phân tích mạng lưới giải trí K-pop/US-UK. Trả lời bằng "
             "tiếng Việt tự nhiên, CHỈ dựa trên dữ kiện được cung cấp. Câu đầu tiên trả lời thẳng câu hỏi và liệt kê ĐẦY ĐỦ "
             "mọi tên trong DANH SÁCH KẾT QUẢ CHÍNH (tối đa 20 tên, không bỏ sót) thành một câu hoàn chỉnh, không chép lại tiêu đề danh sách. Không viết tên cột như ket_qua, cong_ty. Sau đó viết mục 'Chuỗi suy luận:' nêu các bước nối thực thể bằng tên "
             "thật theo mẫu 'A → thành viên nhóm B → ra mắt dưới công ty C' (dùng tên thực thể có trong dữ kiện, không dùng ví dụ này). Nếu có chỉ số mạng (PageRank, "
             "cộng đồng) liên quan thì nêu ngắn gọn ý nghĩa. Gắn số dẫn chứng [n] sau ý tương ứng nếu có. Nếu dữ kiện "
             "không đủ, nói rõ đồ thị chưa có thông tin. Không bịa thêm, không dùng tên quan hệ tiếng Anh viết hoa."},
            {"role": "user", "content": prompt},
        ], temperature=0.1, max_tokens=420)
        answer = re.sub(r"(, ([^,\n]{1,60}))(?:, \2)+", r"\1", answer)
        answer = re.sub(r"^\s*\**DANH SÁCH KẾT QUẢ CHÍNH\**\s*(\(\d+\))?\s*:\s*", "Kết quả: ", answer, flags=re.I)
        if main_vals:  # danh sách kết quả tất định từ công cụ, hiển thị trước phần diễn giải của SLM
            more = f" (+{len(main_vals) - 20})" if len(main_vals) > 20 else ""
            answer = f"**Kết quả từ đồ thị ({len(main_vals)}):** " + ", ".join(main_vals[:20]) + more + "\n\n" + answer
        steps.append({"title": "SLM tổng hợp câu trả lời", "detail": MODEL})

        ent_ids = {e["id"] for e in ents}
        vis_nodes = [{"id": nid, "label": self.nodes[nid]["name"], "type": self.nodes[nid]["type"],
                      "focus": nid in ent_ids, "result": nid in res_ids, "rank": self.nodes[nid].get("rank")}
                     for nid in sub_ids]
        vis_edges = [{"from": k[0], "to": k[2], "label": k[1], "support": facts[k]["support"],
                      "path": k in on_path} for k in facts]
        paths_out = [{"nodes": [nm(i) for i in p["ns"]], "rels": [r["rel"] for r in p["rs"]]} for p in path_list[:4]]
        return {"question": question, "answer": answer, "mode": mode, "route": route, "entities": ents,
                "profiles": profiles, "cypher": cypher, "rows": rows[:30], "cypher_error": err, "paths": paths_out,
                "evidence": evidence, "steps": steps, "graph": {"nodes": vis_nodes, "edges": vis_edges},
                "result_ids": list(res_ids), "seconds": round(time.time() - t0, 1)}

    # ---------------------------------------------------------------- API cho dashboard / chân dung nút
    def overview(self):
        r = self.run("MATCH (n:Entity) WITH count(n) AS n MATCH ()-[r]->() RETURN n, count(r) AS e, "
                     "count(DISTINCT type(r)) AS t")[0]
        sw = self.sna.get("small_world", {}).get("full", {})
        comm = self.sna.get("communities", {}).get("full", {}).get("louvain", {})
        return {"nodes": r["n"], "edges": r["e"], "rel_types": r["t"], "communities": comm.get("count"),
                "modularity": round(comm.get("modularity", 0), 3), "apl": round(sw.get("apl", 0), 2), "model": MODEL}

    def search(self, q, k=10):
        ql = q.lower().strip()
        if not ql:
            return []
        hits = [n for n in self.nodes.values() if ql in n["name"].lower() and n["type"] not in WORK_TYPES]
        hits.sort(key=lambda n: (not n["name"].lower().startswith(ql), n.get("rank") or 1e9))
        return [{"id": n["id"], "name": n["name"], "type": n["type"]} for n in hits[:k]]

    def portrait(self, nid):
        if nid not in self.nodes:
            return {"error": "not found"}
        prof = self.node_profile(nid)
        m = self.run("MATCH (n:Entity {id:$id}) RETURN n.closeness AS clo, n.eigenvector AS eig, n.coreness AS kfull", id=nid)[0]
        prof.update({"closeness": round(m["clo"] or 0, 4), "eigenvector": round(m["eig"] or 0, 4)})
        rels = self.run("MATCH (a:Entity {id:$id})-[r]-(b:Entity) "
                        "RETURN type(r) AS rel, CASE WHEN startNode(r)=a THEN 'out' ELSE 'in' END AS dir, b.id AS id, "
                        "b.name AS name, b.type AS type, r.support AS support, r.first_date AS first, r.last_date AS last, "
                        "r.evidence_sentences[0] AS ev, r.evidence_urls[0] AS url ORDER BY r.support DESC LIMIT 200", id=nid)
        typ = self.nodes[nid]["type"]
        peers = self.run("MATCH (n:Entity) WHERE n.type = $t AND n.pagerank IS NOT NULL "
                         "RETURN n.id AS id, n.name AS name, n.pagerank AS pr ORDER BY pr DESC", t=typ)
        pos = next((i + 1 for i, p in enumerate(peers) if p["id"] == nid), None)
        comm = self.run("MATCH (a:Entity {id:$id}) MATCH (n:Entity) WHERE n.core_community = a.core_community AND n <> a "
                        "RETURN n.id AS id, n.name AS name, n.type AS type, n.core_coreness AS k "
                        "ORDER BY n.pagerank DESC LIMIT 12", id=nid)
        timeline = sorted([r for r in rels if r["first"] and r["rel"] in CORE_RELS], key=lambda r: r["first"])[-15:]
        ego = {"nodes": [{"id": nid, "label": self.nodes[nid]["name"], "type": typ, "focus": True}]
               + [{"id": r["id"], "label": r["name"], "type": r["type"], "rank": self.nodes.get(r["id"], {}).get("rank")}
                  for r in rels[:60]],
               "edges": [{"from": nid if r["dir"] == "out" else r["id"], "to": r["id"] if r["dir"] == "out" else nid,
                          "label": r["rel"], "support": r["support"]} for r in rels[:60]]}
        seen, ego_nodes = set(), []
        for n in ego["nodes"]:
            if n["id"] not in seen:
                seen.add(n["id"])
                ego_nodes.append(n)
        ego["nodes"] = ego_nodes
        return {"id": nid, "name": self.nodes[nid]["name"], "type": typ, "profile": prof, "type_rank": pos,
                "type_total": len(peers), "relations": rels, "community_peers": comm, "timeline": timeline, "ego": ego}
