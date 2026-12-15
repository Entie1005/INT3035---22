"""Bước 7 — Nạp đồ thị vào Neo4j và chạy thử thuật toán đồ thị bằng Graph Data Science (GDS).

Mô hình lưu trữ:
  (:Entity:<Type> {id, name, type, wikidata, popularity, mentions})
  -[:<REL> {support, first_date, last_date, langs, sources, evidence_sentences, evidence_urls}]->

Cấu hình kết nối đọc từ file .env (NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD).

Cuối kỳ: nạp đồ thị đã làm giàu (data/graph_v2) và ghi các chỉ số phân tích mạng tính bằng sna.py
(PageRank, betweenness, coreness, cộng đồng Louvain...) thành thuộc tính nút — không bắt buộc cài GDS.
  python load_neo4j.py [--graph-dir ../data/graph_v2]
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from neo4j import GraphDatabase

from common import DATA, ROOT, read_jsonl

OUT_DIR = DATA / "graph_v2" if (DATA / "graph_v2" / "edges.csv").exists() else DATA / "graph"


def env():
    cfg = {}
    for line in open(ROOT / ".env", encoding="utf-8"):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            cfg[k] = v
    return cfg


def chunks(xs, n=2000):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def write_sna(s, out_dir):
    """Ghi chỉ số SNA (sna.py) vào thuộc tính nút."""
    f = out_dir / "sna" / "node_metrics.csv"
    if not f.exists():
        print("Chưa có", f, "- hãy chạy sna.py trước")
        return False
    rows = []
    for r in csv.DictReader(open(f, encoding="utf-8")):
        rows.append({"id": r["id"], "pagerank": float(r["pagerank"]), "pagerank_rank": int(r["pagerank_rank"]),
                     "degree": int(r["degree"]), "betweenness": float(r["betweenness"]),
                     "closeness": float(r["closeness"]), "eigenvector": float(r["eigenvector"]),
                     "coreness": int(r["coreness"]), "community": int(r["community"]),
                     "core_community": int(r["core_community"]), "core_coreness": int(r["core_coreness"])})
    for c in chunks(rows):
        s.run("UNWIND $rows AS r MATCH (n:Entity {id: r.id}) SET n += r", rows=c)
    s.run("CREATE INDEX entity_name IF NOT EXISTS FOR (n:Entity) ON (n.name)")
    s.run("CREATE INDEX entity_comm IF NOT EXISTS FOR (n:Entity) ON (n.core_community)")
    return True


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--gds", action="store_true", help="chạy thêm PageRank/Louvain bằng plugin GDS (nếu đã cài)")
    OUT_DIR = ap.parse_args().graph_dir.resolve()
    use_gds = ap.parse_args().gds
    cfg = env()
    drv = GraphDatabase.driver(cfg["NEO4J_URI"], auth=(cfg["NEO4J_USER"], cfg["NEO4J_PASSWORD"]))
    nodes = list(csv.DictReader(open(OUT_DIR / "nodes.csv", encoding="utf-8")))
    edges = list(csv.DictReader(open(OUT_DIR / "edges.csv", encoding="utf-8")))
    ev = {(r["src"], r["rel"], r["dst"]): r["evidence"] for r in read_jsonl(OUT_DIR / "edges_evidence.jsonl")}

    with drv.session() as s:
        s.run("MATCH (n) DETACH DELETE n")
        s.run("CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE")
        by_type = defaultdict(list)
        for n in nodes:
            n["popularity"] = int(n["popularity"] or 0)
            n["mentions"] = int(n["mentions"] or 0)
            by_type[n["type"]].append(n)
        for t, rows in by_type.items():
            for c in chunks(rows):
                s.run(f"UNWIND $rows AS r CREATE (n:Entity:{t}) SET n = r", rows=c)
        by_rel = defaultdict(list)
        for e in edges:
            evid = ev.get((e["src"], e["rel"], e["dst"]), [])
            by_rel[e["rel"]].append({
                "src": e["src"], "dst": e["dst"], "support": int(e["support"]),
                "first_date": e["first_date"], "last_date": e["last_date"],
                "coref_only": e.get("coref_only") == "1", "origin": e.get("origin", "rule"),
                "verified": e.get("verified", ""), "p_yes": float(e.get("p_yes") or 0), "langs": e["langs"].split("|"), "sources": e["sources"].split("|"),
                "evidence_sentences": [x["sentence"] for x in evid],
                "evidence_urls": [x["url"] for x in evid],
            })
        for rel, rows in by_rel.items():
            for c in chunks(rows):
                s.run(f"""UNWIND $rows AS r
                          MATCH (a:Entity {{id: r.src}}), (b:Entity {{id: r.dst}})
                          CREATE (a)-[x:{rel}]->(b)
                          SET x.support = r.support, x.coref_only = r.coref_only, x.origin = r.origin, x.verified = r.verified, x.first_date = r.first_date, x.last_date = r.last_date,
                              x.langs = r.langs, x.sources = r.sources, x.p_yes = r.p_yes,
                              x.evidence_sentences = r.evidence_sentences, x.evidence_urls = r.evidence_urls""",
                      rows=c)
        n_nodes = s.run("MATCH (n:Entity) RETURN count(n) AS c").single()["c"]
        n_edges = s.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
        n_types = s.run("MATCH ()-[r]->() RETURN count(DISTINCT type(r)) AS c").single()["c"]
        print(f"Neo4j: {n_nodes} nút, {n_edges} cạnh, {n_types} loại quan hệ")

        gds = {"sna_written": write_sna(s, OUT_DIR)}
        if not use_gds:
            json.dump({"nodes": n_nodes, "edges": n_edges, "rel_types": n_types, **gds},
                      open(OUT_DIR / "neo4j_load.json", "w"), ensure_ascii=False, indent=2)
            drv.close()
            return
        # ---- (tùy chọn) Chạy thuật toán GDS: PageRank, Louvain, Degree
        try:
            s.run("CALL gds.graph.drop('kpop', false)")
            s.run("""CALL gds.graph.project('kpop', 'Entity', {ALL: {type: '*', orientation: 'UNDIRECTED',
                       properties: {support: {property: 'support', defaultValue: 1}}}})""")
            s.run("CALL gds.pageRank.write('kpop', {writeProperty: 'gds_pagerank', relationshipWeightProperty: 'support'})")
            r = s.run("CALL gds.louvain.write('kpop', {writeProperty: 'gds_community'}) "
                      "YIELD communityCount, modularity RETURN communityCount, modularity").single()
            gds["louvain_communities"] = r["communityCount"]
            gds["louvain_modularity"] = r["modularity"]
            s.run("CALL gds.degree.write('kpop', {writeProperty: 'gds_degree'})")
            gds["top_pagerank"] = [dict(x) for x in s.run(
                "MATCH (n:Entity) RETURN n.name AS name, n.type AS type, round(n.pagerank, 3) AS pagerank, "
                "toInteger(n.degree) AS degree ORDER BY n.pagerank DESC LIMIT 20")]
            gds["top_communities"] = [dict(x) for x in s.run(
                "MATCH (n:Entity) WITH n.community AS c, count(*) AS size, collect(n) AS ms "
                "ORDER BY size DESC LIMIT 8 "
                "RETURN c AS community, size, [m IN ms | m.name][..0] + "
                "[x IN apoc.coll.sortNodes(ms, 'pagerank')[..6] | x.name] AS top_members")]
            s.run("CALL gds.graph.drop('kpop', false)")
        except Exception as e:  # noqa: BLE001
            gds["error"] = str(e)
        json.dump({"nodes": n_nodes, "edges": n_edges, "rel_types": n_types, **gds},
                  open(OUT_DIR / "neo4j_gds.json", "w"), ensure_ascii=False, indent=2, default=str)
        print(json.dumps(gds, ensure_ascii=False, indent=2, default=str)[:3000])
    drv.close()


if __name__ == "__main__":
    main()
