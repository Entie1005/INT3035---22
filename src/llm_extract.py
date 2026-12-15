"""Bước 11b (cuối kỳ) — Mô hình NER + trích xuất quan hệ bằng SLM (Qwen2.5-7B), bổ sung cho luật.

Với mỗi câu, SLM được yêu cầu trả về JSON (structured output của Ollama, ràng buộc bằng JSON Schema):
  entities:  [{name, type}]                   type ∈ 8 loại nút
  relations: [{head, relation, tail}]         relation ∈ 16 loại quan hệ của lược đồ (kể cả LEGAL_ACTION)
Sau đó:
  - Liên kết thực thể (entity linking): khớp tên với bí danh trong từ điển (chuẩn hóa chữ thường, bỏ dấu,
    bỏ khoảng trắng/gạch nối); không khớp -> thực thể MỚI (mã nội bộ NEW:<type>:<tên chuẩn hóa>).
  - Kiểm tra ràng buộc kiểu nguồn/đích của lược đồ; bỏ quan hệ sai kiểu.

Nguồn câu:
  --source evidence : các câu dẫn chứng có trong repo (mặc định, chạy được không cần toàn văn bài báo)
  --source articles : toàn bộ câu trong data/raw/articles.jsonl (cần tải lại bài báo bằng fetch_articles.py)
Đầu ra: data/enriched/llm_extract.jsonl (mỗi dòng một câu, tiếp tục được khi bị ngắt)
"""
import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import defaultdict

from common import DATA, OUT_DIR, RAW_DIR, read_jsonl, strip_accents
from llm import chat, parse_json

ENR = DATA / "enriched"
ENR.mkdir(exist_ok=True)

NODE_TYPES = ["Artist", "Group", "Company", "Brand", "Award", "Event", "Song", "Album"]
ART = ("Artist", "Group")
SCHEMA_RELS = {
    "MEMBER_OF": (("Artist",), ("Group",)),
    "DEBUTED_UNDER": (ART, ("Company",)),
    "SIGNED_WITH": (ART, ("Company",)),
    "RENEWED_CONTRACT": (ART, ("Company",)),
    "LEFT_COMPANY": (ART, ("Company",)),
    "LEFT_GROUP": (("Artist",), ("Group",)),
    "COLLABORATED_WITH": (ART, ART),
    "BRAND_AMBASSADOR": (ART, ("Brand",)),
    "RELEASED": (ART, ("Song", "Album")),
    "WON_AWARD": (ART + ("Song", "Album"), ("Award", "Event")),
    "NOMINATED_FOR": (ART + ("Song", "Album"), ("Award",)),
    "PERFORMED_AT": (ART, ("Event", "Award")),
    "SUBSIDIARY_OF": (("Company",), ("Company",)),
    "ACQUIRED_STAKE": (("Company",), ("Company",)),
    "PRODUCED_FOR": (("Artist",), ART + ("Song", "Album")),
    "LEGAL_ACTION": (ART + ("Company",), ART + ("Company",)),
}

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "entities": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "type": {"type": "string", "enum": NODE_TYPES}},
            "required": ["name", "type"]}},
        "relations": {"type": "array", "items": {"type": "object", "properties": {
            "head": {"type": "string"}, "relation": {"type": "string", "enum": list(SCHEMA_RELS)},
            "tail": {"type": "string"}}, "required": ["head", "relation", "tail"]}},
    },
    "required": ["entities", "relations"],
}

SYSTEM = """Bạn trích xuất thông tin cho đồ thị tri thức ngành giải trí K-pop/US-UK từ một câu báo (tiếng Việt hoặc Anh).
1) entities: mọi thực thể có tên thuộc các loại:
   Artist (ca sĩ, idol, rapper, nhạc sĩ, nhà sản xuất — người thật), Group (nhóm nhạc, ban nhạc),
   Company (công ty quản lý, hãng đĩa, tập đoàn giải trí, đài truyền hình), Brand (nhãn hàng thời trang, mỹ phẩm, tiêu dùng),
   Award (giải thưởng âm nhạc), Event (lễ hội, concert, show âm nhạc, tuần lễ thời trang), Song, Album.
   Không lấy diễn viên chỉ đóng phim, nhân vật phim, tên phim, địa danh, người thường.
2) relations: CHỈ những quan hệ được câu KHẲNG ĐỊNH là sự thật (bỏ tin đồn, giả định, mong muốn, phủ định), chọn trong:
   MEMBER_OF (Artist->Group), DEBUTED_UNDER (ra mắt dưới công ty), SIGNED_WITH (ký mới/đầu quân công ty),
   RENEWED_CONTRACT (tái ký), LEFT_COMPANY (rời công ty), LEFT_GROUP (rời nhóm), COLLABORATED_WITH (hợp tác âm nhạc),
   BRAND_AMBASSADOR (đại sứ nhãn hàng), RELEASED (phát hành bài hát/album), WON_AWARD, NOMINATED_FOR,
   PERFORMED_AT (biểu diễn tại sự kiện), SUBSIDIARY_OF (công ty con -> công ty mẹ), ACQUIRED_STAKE (công ty mua lại/đầu tư
   vào công ty), PRODUCED_FOR (sáng tác/sản xuất cho), LEGAL_ACTION (bên đi kiện -> bên bị kiện).
   head/tail phải là tên đã liệt kê trong entities. Nếu câu nói về một thành viên thì head là thành viên, không phải cả nhóm.
Trả về JSON. Nếu không có gì, trả về {"entities": [], "relations": []}."""


def norm(s):
    s = strip_accents(s).lower()
    s = re.sub(r"[\s\-_.'’·*]+", "", s)
    return s


class EntityLinker:
    def __init__(self):
        self.idx = defaultdict(list)
        self.info = {}
        nodes = {}
        import csv
        for r in csv.DictReader(open(OUT_DIR / "nodes.csv", encoding="utf-8")):
            nodes[r["id"]] = r
        for e in read_jsonl(DATA / "gazetteer/entities.jsonl"):
            self.info[e["id"]] = (e["name"], e["type"], e.get("popularity", 0))
            for a in set(e["aliases"] + [e["name"]]):
                self.idx[norm(a)].append(e["id"])
        for nid, r in nodes.items():  # bài hát/album sinh từ regex không có trong từ điển
            if nid not in self.info:
                self.info[nid] = (r["name"], r["type"], 0)
                self.idx[norm(r["name"])].append(nid)
        self.in_graph = set(nodes)

    def link(self, name, etype):
        cands = [i for i in self.idx.get(norm(name), []) if self.info[i][1] == etype]
        if not cands:
            # cho phép Artist<->Group lệch loại khi tên khớp duy nhất
            cands = [i for i in self.idx.get(norm(name), []) if {self.info[i][1], etype} <= set(ART)]
        if cands:
            best = max(cands, key=lambda i: (i in self.in_graph, self.info[i][2]))
            return best, self.info[best][0], self.info[best][1], False
        return f"NEW:{etype}:{norm(name)}", name.strip(), etype, True


def sentences(source, n, seed=0):
    if source == "articles":
        from extract import normalize, split_sentences
        out = []
        for a in read_jsonl(RAW_DIR / "articles.jsonl"):
            for s in split_sentences(normalize(" ".join([a.get("title", "")] + a.get("paragraphs", [])))):
                out.append({"sentence": s, "url": a["url"], "date": a.get("date"), "lang": a.get("lang")})
        random.Random(seed).shuffle(out)
        return out[:n] if n else out
    # evidence: phân tầng theo loại quan hệ lõi, mỗi loại tối đa n/14 câu; bỏ lớp bài hát/album
    by = defaultdict(list)
    seen = set()
    for e in read_jsonl(OUT_DIR / "edges_evidence.jsonl"):
        if e["rel"] == "RELEASED":
            continue
        for x in e["evidence"]:
            if x["sentence"] not in seen:
                seen.add(x["sentence"])
                by[e["rel"]].append({"sentence": x["sentence"], "url": x["url"], "date": x["date"], "from_rel": e["rel"]})
    rnd = random.Random(seed)
    for v in by.values():
        rnd.shuffle(v)
    out, i = [], 0
    while len(out) < (n or 10 ** 9) and any(i < len(v) for v in by.values()):
        for v in by.values():
            if i < len(v):
                out.append(v[i])
        i += 1
    return out[:n] if n else out


def extract(sentence):
    resp = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Câu: {sentence}"}],
                max_tokens=400, fmt=JSON_SCHEMA)
    return parse_json(resp["message"]["content"]) or {"entities": [], "relations": []}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["evidence", "articles"], default="evidence")
    ap.add_argument("-n", type=int, default=1000)
    ap.add_argument("--time-budget", type=float, default=0, help="giây; 0 = không giới hạn")
    a = ap.parse_args()
    out = ENR / "llm_extract.jsonl"
    done = {r["sid"] for r in read_jsonl(out)}
    linker = EntityLinker()
    t0, k = time.time(), 0
    with open(out, "a", encoding="utf-8") as f:
        for s in sentences(a.source, a.n):
            sid = hashlib.md5(s["sentence"].encode()).hexdigest()[:12]
            if sid in done:
                continue
            res = extract(s["sentence"])
            ents = {}
            for e in res.get("entities", []):
                if not e.get("name") or e.get("type") not in NODE_TYPES or len(e["name"]) > 60:
                    continue
                if e["name"].lower() not in s["sentence"].lower():  # SLM bịa tên không có trong câu
                    continue
                nid, cname, ctype, new = e_link = linker.link(e["name"], e["type"])
                ents[e["name"]] = {"surface": e["name"], "id": nid, "name": cname, "type": ctype, "new": new}
            rels = []
            for r in res.get("relations", []):
                h, t, rel = ents.get(r.get("head")), ents.get(r.get("tail")), r.get("relation")
                if not h or not t or rel not in SCHEMA_RELS or h["id"] == t["id"]:
                    continue
                st, dt = SCHEMA_RELS[rel]
                ok = h["type"] in st and t["type"] in dt
                rels.append({"src": h["id"], "src_name": h["name"], "src_type": h["type"], "rel": rel, "dst": t["id"],
                             "dst_name": t["name"], "dst_type": t["type"], "type_ok": ok})
            f.write(json.dumps({"sid": sid, **s, "entities": list(ents.values()), "relations": rels},
                               ensure_ascii=False) + "\n")
            f.flush()
            k += 1
            if k % 20 == 0:
                print(f"{k} câu, {(time.time() - t0) / k:.1f}s/câu", file=sys.stderr, flush=True)
            if a.time_budget and time.time() - t0 > a.time_budget:
                break


if __name__ == "__main__":
    main()
