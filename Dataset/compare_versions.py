"""Compare two enriched dataset files document by document.

Typical use: check whether a new model (e.g. Qwen on ELM) produces graphs of
similar quality to the existing Gemini v6 output before running it on the
whole split.

    python Dataset/compare_versions.py \
        --a Dataset/HypeRelDocRED/train/train_enriched_v6.jsonl --a-name gemini \
        --b Dataset/HypeRelDocRED/train/train_enriched_v6_qwen_sample.jsonl --b-name qwen

Documents are matched by title. Only documents present in both files count.
"""

import argparse
import json
from collections import Counter

VALID_QUALIFIER_TYPES = {"WHO", "WHAT", "WHEN", "WHERE", "WHY", "HOW"}


def load(path: str, sources: set | None = None) -> dict:
    """Load a JSONL file keyed by title. With `sources`, keep only labels whose
    "source" field (v7: gold / llm / both) is in the set."""
    docs = {}
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                print(f"[warn] {path}: line {i+1} is not JSON, skipped: {line.strip()[:40]!r}")
                continue
            if sources is not None:
                d["labels"] = [l for l in d["labels"] if l.get("source", "llm") in sources]
            docs[d["title"]] = d
    return docs


def norm(name: str) -> str:
    return " ".join(name.lower().split())


def triples(doc: dict) -> set:
    vs = doc["vertexSet"]
    return {(norm(vs[l["h"]][0]["name"]), l["r"], norm(vs[l["t"]][0]["name"])) for l in doc["labels"]}


def entity_pairs(doc: dict) -> set:
    """(head, tail) pairs regardless of relation: a looser overlap measure."""
    return {(h, t) for h, _, t in triples(doc)}


def components(doc: dict) -> int:
    used = {l["h"] for l in doc["labels"]} | {l["t"] for l in doc["labels"]}
    parent = {v: v for v in used}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for l in doc["labels"]:
        parent[find(l["h"])] = find(l["t"])
    return len({find(v) for v in used})


def stats(doc: dict) -> dict:
    quals = [q for l in doc["labels"] for q in l.get("qualifiers", [])]
    used = {l["h"] for l in doc["labels"]} | {l["t"] for l in doc["labels"]}
    return {
        "triples": len(doc["labels"]),
        "entities": len(used),
        "qualifiers": len(quals),
        "edges_without_qualifier": sum(1 for l in doc["labels"] if not l.get("qualifiers")),
        "long_qualifier_values": sum(1 for q in quals if len(q["qualifier_value"].split()) > 7),
        "components": components(doc),
        "qualifier_types": Counter(q["qualifier"] for q in quals),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--a-name", default="A")
    ap.add_argument("--b-name", default="B")
    ap.add_argument("--per-doc", action="store_true", help="print a row per document")
    ap.add_argument("--b-sources", default=None,
                    help="comma list of label sources to keep in --b, e.g. llm,both (v7 files)")
    args = ap.parse_args()

    A = load(args.a)
    B = load(args.b, set(args.b_sources.split(",")) if args.b_sources else None)
    titles = [t for t in B if t in A]
    if not titles:
        raise SystemExit("No documents in common (matched by title).")

    keys = ["triples", "entities", "qualifiers", "edges_without_qualifier",
            "long_qualifier_values", "components"]
    tot = {n: Counter() for n in (args.a_name, args.b_name)}
    qtypes = {n: Counter() for n in (args.a_name, args.b_name)}
    shared_t = shared_p = 0
    n_a_t = n_b_t = n_a_p = n_b_p = 0

    if args.per_doc:
        print(f"{'title':40s} " + " ".join(f"{k[:10]:>12s}" for k in ["triples", "qualifiers", "overlap"]))

    for t in titles:
        sa, sb = stats(A[t]), stats(B[t])
        for name, s in ((args.a_name, sa), (args.b_name, sb)):
            for k in keys:
                tot[name][k] += s[k]
            qtypes[name].update(s["qualifier_types"])
        ta, tb = triples(A[t]), triples(B[t])
        pa, pb = entity_pairs(A[t]), entity_pairs(B[t])
        shared_t += len(ta & tb); n_a_t += len(ta); n_b_t += len(tb)
        shared_p += len(pa & pb); n_a_p += len(pa); n_b_p += len(pb)
        if args.per_doc:
            ov = len(ta & tb) / max(1, len(ta | tb))
            print(f"{t[:40]:40s} {sa['triples']:>5d}/{sb['triples']:<6d} "
                  f"{sa['qualifiers']:>5d}/{sb['qualifiers']:<6d} {ov:>11.2f}")

    n = len(titles)
    print(f"\nDocuments compared: {n}\n")
    print(f"{'metric (per document)':28s} {args.a_name:>10s} {args.b_name:>10s}")
    for k in keys:
        print(f"{k:28s} {tot[args.a_name][k]/n:>10.2f} {tot[args.b_name][k]/n:>10.2f}")

    print("\nQualifier type share")
    for qt in sorted(VALID_QUALIFIER_TYPES | set(qtypes[args.a_name]) | set(qtypes[args.b_name])):
        fa = qtypes[args.a_name][qt] / max(1, sum(qtypes[args.a_name].values()))
        fb = qtypes[args.b_name][qt] / max(1, sum(qtypes[args.b_name].values()))
        print(f"  {qt:26s} {fa:>10.1%} {fb:>10.1%}")

    print("\nAgreement (names normalised, matched by exact string)")
    print(f"  same (h, r, t):  {shared_t} shared | {shared_t/max(1,n_a_t):.1%} of {args.a_name}, "
          f"{shared_t/max(1,n_b_t):.1%} of {args.b_name}")
    print(f"  same (h, t):     {shared_p} shared | {shared_p/max(1,n_a_p):.1%} of {args.a_name}, "
          f"{shared_p/max(1,n_b_p):.1%} of {args.b_name}")
    print("\nAgreement is a rough signal only: entity names that differ slightly count as different.")
    print("Read a few documents side by side (src/buildKG/) before deciding.")


if __name__ == "__main__":
    main()
