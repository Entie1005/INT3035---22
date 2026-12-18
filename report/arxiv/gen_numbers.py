"""Sinh numbers.tex, tables/*.tex, figures/ cho báo cáo LaTeX từ các file kết quả JSON của pipeline.

  python report/arxiv/gen_numbers.py && cd report/arxiv && pdflatex main && bibtex main && pdflatex main && pdflatex main
"""
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data"
G1 = DATA / "graph"
G2 = DATA / "graph_v2" if (DATA / "graph_v2/edges.csv").exists() else DATA / "graph"
ENR = DATA / "enriched"
sys.path.insert(0, str(ROOT / "src"))
(HERE / "tables").mkdir(exist_ok=True)
(HERE / "figures").mkdir(exist_ok=True)


def J(p, default=None):
    p = Path(p)
    return json.load(open(p, encoding="utf-8")) if p.exists() else (default if default is not None else {})


def vn(x, d=0):
    """Định dạng số kiểu Việt Nam: 4.429 ; 72,8."""
    if x is None:
        return "--"
    if isinstance(x, int) or d == 0:
        return f"{int(round(x + 1e-9)):,}".replace(",", ".")
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x, d=1):
    return "--" if x is None else vn(100 * x, d) + "\\%"


def esc(s):
    return str(s).replace("&", "\\&").replace("_", "\\_").replace("%", "\\%").replace("#", "\\#").replace("$", "\\$")


M = {}
pre = J(DATA / "processed/preprocess_stats.json")
M.update(NArticles=vn(pre.get("articles", 33118)), NArticlesVi=vn(pre.get("articles_vi", 0)),
         NArticlesEn=vn(pre.get("articles_en", 0)), NSentences=vn(pre.get("sentences", 0)))
M["NGazetteer"] = vn(sum(1 for _ in open(DATA / "gazetteer/entities.jsonl", encoding="utf-8")))
s1 = J(G1 / "summary.json")
M.update(VoneNodes=vn(s1["nodes"]), VoneEdges=vn(s1["edges"]))
q1 = J(G1 / "quality_check.json")
M["VonePrecSample"] = pct(q1.get("precision"))
M["GithubURL"] = (ROOT / "report/github_url.txt").read_text().strip() if (ROOT / "report/github_url.txt").exists() else ""

# ----- làm giàu
seen = set()
for l in open(G1 / "edges_evidence.jsonl", encoding="utf-8"):
    for x in json.loads(l)["evidence"]:
        seen.add(x["sentence"])
M["NEvidSent"] = vn(len(seen))
llm_rows = [json.loads(l) for l in open(ENR / "llm_extract.jsonl", encoding="utf-8")] if (ENR / "llm_extract.jsonl").exists() else []
M["NLLMSent"] = vn(len(llm_rows))
s2 = J(G2 / "summary.json")
M.update(VtwoNodes=vn(s2.get("nodes", 0)), VtwoEdges=vn(s2.get("edges", 0)))
sna = J(G2 / "sna/sna.json")
M["VtwoCoreNodes"] = vn(sna.get("core_nodes", 0))
M["VtwoCoreEdges"] = vn(sna.get("core_edges", 0))

ner = J(ENR / "eval_ner.json")
M["NerSent"] = vn(ner.get("n_sentences", 60))
M["NerGold"] = vn(ner.get("n_gold_entities", 192))
ver = J(ENR / "eval_verifier.json")
for k, name in (("test", "Test"), ("dev", "Dev"), ("all", "All")):
    v = ver.get(k, {})
    M[f"Ver{name}N"] = vn(v.get("n", 0))
    M[f"Ver{name}Acc"] = pct(v.get("accuracy"))
    M[f"Ver{name}Pb"] = pct(v.get("precision_before"))
    M[f"Ver{name}Pa"] = pct(v.get("precision_after"))
    M[f"Ver{name}Rec"] = pct(v.get("recall_kept"))
qual = J(G2 / "quality.json")
M["PrecBefore"] = pct(qual.get("precision_before", q1.get("weighted_precision")))
M["PrecAfter"] = pct(qual.get("precision_after"))

# ----- SNA
sw = sna.get("small_world", {}).get("full", {})
M.update(APL=vn(sw.get("apl"), 2), Diam=vn(sw.get("diameter")), SWsigma=vn(sw.get("sigma"), 1),
         ERapl=vn(sw.get("random", {}).get("erdos_renyi", {}).get("apl"), 2),
         CMapl=vn(sw.get("random", {}).get("configuration", {}).get("apl"), 2),
         Clust=vn(sw.get("transitivity"), 4), ERclust=vn(sw.get("random", {}).get("erdos_renyi", {}).get("transitivity"), 4),
         ClustRatio=vn(sw.get("transitivity", 0) / max(1e-9, sw.get("random", {}).get("erdos_renyi", {}).get("transitivity", 1))),
         WithinSix=pct(sw.get("share_pairs_within_6")), LnN=vn(sw.get("ln_n_over_ln_k"), 2),
         LCCnodes=vn(sw.get("lcc_nodes")), LCCratio=pct(sw.get("lcc_ratio")), NPairs=vn(sw.get("pairs")),
         PLalpha=vn(sna.get("powerlaw_alpha"), 2))
cm = sna.get("communities", {}).get("full", {})
M.update(LouvainCount=vn(cm.get("louvain", {}).get("count")), LouvainQ=vn(cm.get("louvain", {}).get("modularity"), 3),
         LouvainNMI=vn(cm.get("louvain", {}).get("stability_nmi_mean"), 3),
         LeidenQ=vn(cm.get("leiden", {}).get("modularity"), 3), LeidenNMI=vn(cm.get("leiden", {}).get("nmi_vs_louvain"), 3),
         LPQ=vn(cm.get("label_propagation", {}).get("modularity"), 3))
kc = sna.get("kcore", {})
M.update(KmaxCore=vn(kc.get("core_kmax")), NucleusSize=vn(kc.get("core_nucleus_size")))
rc = sna.get("rank_correlation_core", {})
M.update(SpPRdeg=vn(rc.get("pagerank~degree", {}).get("spearman"), 2),
         SpPRbtw=vn(rc.get("pagerank~betweenness", {}).get("spearman"), 2),
         SpDegBtw=vn(rc.get("degree~betweenness", {}).get("spearman"), 2))

# ----- QA
qa = J(ENR / "eval_qa_summary.json")
for s, key in (("graphrag", "QAgr"), ("cypher", "QAcy"), ("textrag", "QAtr"), ("llm", "QAllm")):
    M[key] = pct(qa.get(s, {}).get("all", {}).get("recall"))

with open(HERE / "numbers.tex", "w", encoding="utf-8") as f:
    for k, v in M.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# ================================================================== bảng
def write(name, s):
    (HERE / "tables" / f"{name}.tex").write_text(s, encoding="utf-8")


# NER
rows = []
for k, lab in (("gazetteer", "Từ điển (Aho--Corasick)"), ("llm", "SLM Qwen2.5-7B"), ("gazetteer+llm", "Kết hợp từ điển + SLM")):
    a, b = ner.get(k, {}), ner.get(k + "_typed", {})
    rows.append(f"{lab} & {pct(a.get('precision'))} & {pct(a.get('recall'))} & {pct(a.get('f1'))} & "
                f"{pct(b.get('precision'))} & {pct(b.get('recall'))} & {pct(b.get('f1'))} \\\\")
write("ner", r"""\begin{table}[t]\centering\small
\caption{Đánh giá NER trên """ + M["NerSent"] + " câu (" + M["NerGold"] + r""" thực thể thuộc 6 loại lõi, gán nhãn tay).}
\label{tab:ner}
\begin{tabular}{lcccccc}\toprule
 & \multicolumn{3}{c}{Khớp tên} & \multicolumn{3}{c}{Khớp tên + loại}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Mô hình & P & R & F1 & P & R & F1\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}
""")

# độ chính xác theo quan hệ
by = ver.get("by_rel", {})
qby = qual.get("by_rel", {})
rows = []
for rel in sorted(by, key=lambda r: -(by[r]["n"])):
    v = by[rel]
    q = qby.get(rel, {})
    rows.append(f"\\texttt{{{esc(rel)}}} & {v['n']} & {pct(v['before'], 0)} & {pct(v['after'], 0)} & {pct(v['recall'], 0)} & "
                f"{vn(q.get('edges_before')) if q else '--'} & {vn(q.get('edges')) if q else '--'} \\\\")
t = ver.get("test", {})
a = ver.get("all", {})
write("prec", r"""\begin{table}[t]\centering\small
\caption{Bộ kiểm chứng quan hệ bằng SLM trên cạnh gán nhãn tay: precision của cạnh trước/sau kiểm chứng, recall của cạnh đúng
được giữ lại và số cạnh mỗi loại trong đồ thị v1/v2. Dòng cuối: tập test tách riêng, kèm khoảng tin cậy Wilson 95\%.}
\label{tab:prec}
\begin{tabular}{lrcccrr}\toprule
Quan hệ & Mẫu & P trước & P sau & Recall & Cạnh v1 & Cạnh v2\\\midrule
""" + "\n".join(rows) + r"""
\midrule
Tất cả (""" + vn(a.get("n")) + r""") & & """ + pct(a.get("precision_before")) + " & " + pct(a.get("precision_after")) + " & " + pct(a.get("recall_kept")) + r""" & & \\
Test (""" + vn(t.get("n")) + r""") & & """ + pct(t.get("precision_before")) + " & " + pct(t.get("precision_after")) + " & " + pct(t.get("recall_kept")) + r""" & & \\
\multicolumn{7}{l}{\footnotesize CI 95\% test: trước [""" + (", ".join(pct(x) for x in t.get("ci_before", [0, 0]))) + "], sau [" + (", ".join(pct(x) for x in t.get("ci_after", [0, 0]))) + r"""]}\\
\bottomrule\end{tabular}\end{table}
""")

# làm giàu
lg = s2.get("log", {})
ver_cnt = s2.get("verified", {})
et1, et2 = s1.get("edge_types", {}), s2.get("edge_types", {})
write("enrich", r"""Bảng~\ref{tab:enrich} tóm tắt tác động của làm giàu. Trong đồ thị v2, """ + vn(ver_cnt.get("yes", 0))
      + r""" cạnh được SLM xác nhận, """ + vn(ver_cnt.get("wikidata", 0)) + r""" cạnh \texttt{MEMBER\_OF} khớp Wikidata, """
      + vn(ver_cnt.get("human", 0)) + r""" cạnh có nhãn tay và """ + vn(ver_cnt.get("rule_policy", 0))
      + r""" cạnh \texttt{RELEASED} có $\ge 2$ bài báo được giữ theo chính sách; """ + vn(lg.get("drop_verifier", 0))
      + r""" cạnh bị SLM loại, """ + vn(lg.get("drop_human", 0)) + r""" cạnh bị loại theo nhãn tay; """
      + vn(ver_cnt.get("unverified", 0)) + r""" cạnh \texttt{RELEASED} chỉ có một bài báo chưa được kiểm chứng (do giới hạn CPU).
SLM trích xuất thêm """
      + vn(lg.get("llm_new_edges", 0)) + r""" cạnh mới (trong đó """ + vn(lg.get("llm_new_LEGAL_ACTION", 0)) + r""" cạnh \texttt{LEGAL\_ACTION})
và """ + vn(lg.get("new_nodes", 0)) + r""" nút mới, gồm """ + vn(lg.get("new_nodes_not_in_gazetteer", 0)) + r""" thực thể không có trong từ điển
(nghệ sĩ mới, nhóm dự án, công ty nhỏ) -- điều mà NER từ điển không thể làm; """ + vn(lg.get("llm_confirms_rule", 0)) + r""" cạnh luật được SLM
xác nhận độc lập. Cuối cùng, lớp bài hát/album được làm sạch: """ + vn(lg.get("works_merged", 0)) + r""" nút tác phẩm trùng
tên (vd.\ \emph{APT / Apt. / APT.}) được gộp; khi cả nhóm và thành viên cùng ``phát hành'' một tác phẩm, tác phẩm được quy
cho thành viên nếu thành viên có nhiều bài báo hơn hoặc mọi câu dẫn chứng của nhóm nhắc tới thành viên/``solo''
(""" + vn(lg.get("released_group_to_member", 0)) + r""" cạnh, vd.\ \emph{SOLO} của Jennie, \emph{APT.} của Rosé), ngược lại cạnh
của thành viên bị loại (""" + vn(lg.get("released_member_dropped", 0)) + r""" cạnh). Sau đó nhóm \emph{rà soát thủ công} các quan hệ lõi theo từng mẫu lỗi:
quan hệ cá nhân (đại sứ, ký hợp đồng, rời công ty) bị gán cho cả nhóm thay vì thành viên được sửa bằng luật nhóm/thành viên
(""" + vn(sum(v for k, v in lg.items() if k.startswith("group_member_fix"))) + r""" cạnh, vd.\ ``BLACKPINK là đại sứ Chanel'', ``BLACKPINK rời YG''); """ + vn(lg.get("manual_drop", 0)) + r""" cạnh
sai do đồng tham chiếu, nhầm thực thể trùng tên, ``hợp tác'' không phải âm nhạc (đóng phim, quảng cáo, tin đồn), sai chiều
công ty con hay ``đoạt giải'' tại lễ hội bị loại theo danh sách sửa tay có ghi lý do
(\texttt{manual\_corrections.csv}); 4 nút trùng (vd.\ \emph{Grammy} / \emph{Grammy Awards}) được gộp. Quan hệ
\texttt{MEMBER\_OF} được rà toàn bộ: 659 cạnh khớp Wikidata, 49 cạnh còn lại kiểm tra tay đều đúng.
\begin{table}[h]\centering\small
\caption{Đồ thị trước (v1, giữa kỳ) và sau làm giàu (v2, cuối kỳ).}\label{tab:enrich}
\begin{tabular}{lrr}\toprule
Chỉ số & v1 & v2\\\midrule
Số nút & """ + M["VoneNodes"] + " & " + M["VtwoNodes"] + r"""\\
Số cạnh & """ + M["VoneEdges"] + " & " + M["VtwoEdges"] + r"""\\
Số loại quan hệ & """ + str(len(et1)) + " & " + str(len(et2)) + r"""\\
Cạnh đã kiểm chứng (người, SLM hoặc Wikidata) & 0 & """ + vn(sum(v for k, v in ver_cnt.items() if k in ("human", "yes", "reversed", "wikidata"))) + r"""\\
Cạnh do SLM trích xuất & 0 & """ + vn(s2.get("origin", {}).get("llm", 0)) + r"""\\
Độ chính xác ước lượng (theo tỷ trọng cạnh) & """ + M["PrecBefore"] + " & " + M["PrecAfter"] + r"""\\
\bottomrule\end{tabular}\end{table}
""")

# chất lượng 4 lớp
eg = J(ENR / "eval_graph.json")
rows = []
for name, lab in (("midterm", "v1"), ("final", "v2")):
    if name in eg:
        st, wd = eg[name]["structure"], eg[name]["wikidata_member"]
        rows.append(f"{lab} & {st['type_violations']} & {st['self_loops']} & {st['subsidiary_2cycles']} & "
                    f"{pct(st['support_ge2_ratio'])} & {pct(st['evidence_coverage'], 0)} & {pct(wd['precision_lower_bound'])} & "
                    f"{pct(wd['recall_vs_wikidata'])} \\\\")
write("quality", r"""\begin{table}[t]\centering\small
\caption{Kiểm tra cấu trúc và đối chiếu Wikidata. Vi phạm kiểu / khuyên / chu trình công ty con hai chiều; tỷ lệ cạnh có
$\ge 2$ bài báo; độ phủ dẫn chứng; precision cận dưới và recall của \texttt{MEMBER\_OF} so với Wikidata.}
\label{tab:quality}
\begin{tabular}{lccccccc}\toprule
Đồ thị & Sai kiểu & Khuyên & Chu trình & Support$\ge$2 & Dẫn chứng & P$_{WD}$ & R$_{WD}$\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}
""")

# xếp hạng
top = sna.get("top", {})
rows = []
for i in range(10):
    cells = []
    for m in ("pagerank", "degree", "betweenness"):
        L = top.get(m, [])
        cells.append(esc(L[i]["name"]) + f" \\textcolor{{gray}}{{\\scriptsize {esc(L[i]['type'])}}}" if i < len(L) else "")
    rows.append(f"{i + 1} & " + " & ".join(cells) + " \\\\")
tbt = sna.get("top_by_type", {})
rows2 = []
for i in range(5):
    rows2.append(f"{i + 1} & " + " & ".join(esc(tbt.get(t, [])[i]["name"]) if i < len(tbt.get(t, [])) else ""
                                          for t in ("Artist", "Group", "Company", "Brand")) + " \\\\")
write("rank", r"""\begin{table}[t]\centering\small
\caption{Top 10 nút (không gồm bài hát/album) theo PageRank, bậc và betweenness; dưới: top 5 PageRank theo loại nút.}
\label{tab:rank}
\begin{tabular}{rlll}\toprule
\# & PageRank & Bậc & Betweenness\\\midrule
""" + "\n".join(rows) + r"""
\midrule
\# & Artist & Group & Company \;/\; \emph{Brand}\\\midrule
""" + "\n".join(r.rsplit(" & ", 1)[0] + " \\;/\\; \\emph{" + r.rsplit(" & ", 1)[1].replace(" \\\\", "") + "} \\\\" for r in rows2) + r"""
\bottomrule\end{tabular}\end{table}
""")

# cộng đồng
rows = []
for c in sna.get("core_communities_top", [])[:8]:
    rows.append(f"{c['id']} & {c['size']} & {esc(c['label'])} & {c['nucleus_k']} & {esc(', '.join(c['nucleus'][:5]))} \\\\")
write("comm", r"""\begin{table}[t]\centering\small
\caption{8 cộng đồng Louvain lớn nhất của đồ thị lõi: tên theo 3 nút PageRank cao nhất, bậc k của hạt nhân và các nút hạt nhân.}
\label{tab:comm}
\begin{tabularx}{\linewidth}{rrXcX}\toprule
\# & Cỡ & Cộng đồng & $k$ & Hạt nhân (coreness cực đại)\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabularx}\end{table}
""")

# QA
kinds = ["1-hop", "2-hop", "3-hop", "path", "SNA", "giao", "all"]
klab = {"1-hop": "1 bước", "2-hop": "2 bước", "3-hop": "3 bước", "path": "Đường đi", "SNA": "Phân tích mạng",
        "giao": "Giao điều kiện", "all": "\\textbf{Tất cả}"}
rows = []
for k in kinds:
    n = next((qa[s][k]["n"] for s in qa if k in qa[s]), 0)
    cells = []
    for s in ("llm", "textrag", "cypher", "graphrag"):
        v = qa.get(s, {}).get(k)
        cells.append(f"{pct(v['recall'], 0)} / {pct(v['hit'], 0)}" if v else "--")
    rows.append(f"{klab[k]} & {n} & " + " & ".join(cells) + " \\\\")
secs = " & ".join(vn(qa.get(s, {}).get("all", {}).get("seconds"), 1) + " s" for s in ("llm", "textrag", "cypher", "graphrag"))
write("qa", r"""\begin{table}[t]\centering\small
\caption{Kết quả hỏi đáp đa bước: recall đáp án / Hit@0,5 theo nhóm câu hỏi (cùng SLM Qwen2.5-7B, CPU 4 nhân).}
\label{tab:qa}
\begin{tabular}{lrcccc}\toprule
Nhóm câu hỏi & N & Chỉ LLM & RAG văn bản & Text2Cypher & \textbf{GraphRAG}\\\midrule
""" + "\n".join(rows) + r"""
\midrule Thời gian TB & & """ + secs + r"""\\
\bottomrule\end{tabular}\end{table}
""")

# hình + prompt
for f in (G2 / "sna/figures").glob("*.png"):
    shutil.copy(f, HERE / "figures" / f.name)
for f in (ROOT / "report/screenshots").glob("*.png") if (ROOT / "report/screenshots").exists() else []:
    shutil.copy(f, HERE / "figures" / f.name)
from verify_edges import SYSTEM  # noqa: E402
(HERE / "prompt_verifier.txt").write_text(SYSTEM, encoding="utf-8")
print("OK:", len(M), "macro;", G2)
