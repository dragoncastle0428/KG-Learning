"""v7 pipeline: v6 (recall pass + correction pass) with stricter post-processing.

Changes from v6:
- A new triple is dropped if its head or tail cannot be found in the document.
- Merged vertices: the removed vertex's mentions move into the kept vertex and
  the removed vertex is deleted (v6 left it in vertexSet as an orphan).
- MISC demotion is skipped when the MISC entity is used by more than one other triple.
- Entity names are matched against every mention, not only the first one.
- Call 2 no longer asks the LLM for duplicate edges; duplicates are merged in code.
- New triples are no longer required to carry a qualifier.
- Each output document records the pipeline version and model in "meta".
- Re-DocRED gold triples are merged into every document before the LLM calls.
  Each label carries "source": "gold" (Re-DocRED only), "llm" (LLM only) or
  "both". Gold triples are protected: their P-ID is never changed, they are never
  deleted by MISC demotion, a gold entity is never merged away, and gold
  triples are kept even if a merge would make them self-loops.
- Call 3 (qualifier fill): triples still without qualifiers after Call 2
  (mostly gold) are listed by number, and the LLM returns 5W1H context for the
  ones the document gives context for.
"""
import argparse
import os
import json
import time
import re
import difflib
from pydantic import BaseModel, Field
from typing import List, Literal

from llm_backend import llm_call, last_call_info, BACKEND, SLEEP_BETWEEN_DOCS


RELATION_MAP = {
    "P571": "founded in", "P112": "founded by", "P159": "headquarters", "P127": "owned by",
    "P749": "parent org", "P355": "subsidiary", "P155": "preceded by", "P156": "followed by",
    "P1365": "replaces", "P1366": "replaced by", "P1416": "affiliation", "P452": "industry",
    "P7888": "merged into", "P121": "operated", "P569": "date of birth", "P570": "date of death",
    "P19": "place of birth", "P20": "place of death", "P106": "occupation", "P108": "employer",
    "P69": "educated at", "P26": "spouse", "P22": "father", "P25": "mother", "P17": "country",
    "P131": "located in", "P36": "capital", "P47": "shares border", "P1992": "proximate points",
    "P585": "point in time", "P577": "publication date", "P50": "author", "P57": "director",
    "P175": "performer", "P166": "award received", "P1411": "nominated for",
    "P1056": "product or material produced", "P1444": "destination point",
    "P6": "head of government", "P27": "country of citizenship", "P30": "continent",
    "P31": "instance of", "P35": "head of state", "P37": "official language",
    "P39": "position held", "P40": "child", "P54": "member of sports team",
    "P58": "screenwriter", "P86": "composer", "P102": "member of political party",
    "P118": "league", "P123": "publisher", "P136": "genre", "P137": "operator",
    "P140": "religion", "P150": "contains administrative territorial entity",
    "P161": "cast member", "P162": "producer", "P170": "creator",
    "P171": "parent taxon", "P172": "ethnic group", "P176": "manufacturer",
    "P178": "developer", "P179": "series", "P194": "legislative body",
    "P205": "basin country", "P206": "located in or next to body of water",
    "P241": "military branch", "P264": "record label", "P272": "production company",
    "P276": "location", "P279": "subclass of", "P361": "part of",
    "P364": "original language", "P400": "platform", "P403": "mouth of the watercourse",
    "P449": "original network", "P463": "member of", "P488": "chair",
    "P495": "country of origin", "P527": "has part", "P551": "residence",
    "P576": "dissolved or abolished date", "P580": "start time", "P582": "end time",
    "P607": "conflict", "P674": "characters", "P676": "lyrics by",
    "P706": "located on terrain feature", "P710": "participant",
    "P737": "influenced by", "P740": "location of formation", "P800": "notable work",
    "P807": "separated from", "P840": "narrative location", "P937": "work location",
    "P1001": "legal jurisdiction", "P1198": "unemployment rate",
    "P1336": "territory claimed by", "P1344": "participant in",
    "P1376": "capital of", "P1412": "languages spoken or written",
    "P1441": "present in work", "P3373": "sibling", "P190": "sister city"
}

# Direction hints shown in the relation menu: (head) → (tail).
RELATION_DIRECTION = {
    "P112": "organization → its founder", "P127": "thing → its owner",
    "P749": "organization → its parent org", "P355": "organization → its subsidiary",
    "P159": "organization → place of its headquarters", "P108": "person → employer",
    "P69": "person → school", "P50": "written work → its author", "P57": "film → its director",
    "P58": "film → its screenwriter", "P86": "work → its composer", "P162": "work → its producer",
    "P170": "work → its creator", "P175": "work or song → its performer",
    "P161": "film → cast member", "P676": "song → its lyricist", "P176": "product → manufacturer",
    "P178": "product → developer", "P264": "artist or album → record label",
    "P272": "film → production company", "P123": "work → publisher",
    "P22": "child → father", "P25": "child → mother", "P40": "parent → child",
    "P6": "place → head of government", "P35": "country → head of state",
    "P131": "place → larger place it is in", "P150": "larger place → place it contains",
    "P361": "part → the whole", "P527": "whole → its part",
    "P710": "event → participant", "P1344": "person or team → event",
    "P1365": "new thing → thing it replaced", "P1366": "old thing → thing that replaced it",
    "P155": "item → previous item", "P156": "item → next item",
}

def relation_menu_text() -> str:
    return "\n".join(
        f"  - {pid}: {desc}" + (f"  ({RELATION_DIRECTION[pid]})" if pid in RELATION_DIRECTION else "")
        for pid, desc in RELATION_MAP.items())

# Relations whose head and tail are often swapped in the v4 input. If an LLM
# triple has exactly the reversed entity types, head and tail are swapped back.
WORK_RELS = {"P50", "P57", "P58", "P86", "P162", "P170", "P175", "P161", "P676"}
EXPECTED_TYPES = {r: ({"MISC", "EVENT"}, {"PER"}) for r in WORK_RELS}
EXPECTED_TYPES.update({"P112": ({"ORG"}, {"PER"}), "P108": ({"PER"}, {"ORG"}), "P69": ({"PER"}, {"ORG"})})

def fix_llm_labels(vertex_set: list, labels: list) -> dict:
    """Clean LLM triples before the calls: drop P-IDs not in the menu and swap
    head/tail of triples whose entity types show they are reversed."""
    stats = {"invalid_pid": 0, "flipped": 0}
    keep = []
    for l in labels:
        if l.get("source", "llm") != "llm":
            keep.append(l)
            continue
        if l["r"] not in RELATION_MAP:
            stats["invalid_pid"] += 1
            continue
        if l["r"] in EXPECTED_TYPES:
            ht, tt = vertex_set[l["h"]][0]["type"], vertex_set[l["t"]][0]["type"]
            exp_h, exp_t = EXPECTED_TYPES[l["r"]]
            if ht in exp_t and tt in exp_h:
                l["h"], l["t"] = l["t"], l["h"]
                stats["flipped"] += 1
        keep.append(l)
    labels[:] = keep
    return stats

VALID_QUALIFIER_TYPES = {"WHO", "WHAT", "WHEN", "WHERE", "WHY", "HOW"}

MAX_DOC_FAILURES = 5  # consecutive failed LLM calls on one document before the run stops

# ── 스키마: LLM Call 1 (누락 추가 + MISC 처리) ───────────────────────────────

QualifierType = Literal["WHO", "WHAT", "WHEN", "WHERE", "WHY", "HOW"]
EntityType    = Literal["ORG", "LOC", "PER", "TIME", "NUM", "EVENT", "MISC"]

class Qualifier(BaseModel):
    qualifier: QualifierType
    qualifier_value: str = Field(description="Contextual detail (within 7 words)")

class NewLabel(BaseModel):
    h: str = Field(description="Exact head entity text from the document")
    h_type: EntityType
    r: str  = Field(description="Wikidata P-ID from the relation menu")
    t: str  = Field(description="Exact tail entity text from the document")
    t_type: EntityType
    qualifiers: List[Qualifier] = Field(default_factory=list)

class MiscDemotion(BaseModel):
    misc_entity: str  = Field(description="MISC entity name to demote")
    attach_to_h: str  = Field(description="Head entity of the triple to attach qualifier to")
    attach_to_r: str  = Field(description="P-ID of the triple to attach qualifier to")
    attach_to_t: str  = Field(description="Tail entity of the triple to attach qualifier to")
    qualifier: Qualifier

class MiscRetype(BaseModel):
    misc_entity: str = Field(description="MISC entity name to retype")
    new_type: Literal["EVENT", "ORG", "LOC", "PER", "TIME", "NUM"]
    reason: str      = Field(description="One sentence reason")

class Call1Result(BaseModel):
    new_labels:     List[NewLabel]     = Field(default_factory=list)
    misc_demotions: List[MiscDemotion] = Field(default_factory=list)
    misc_retypes:   List[MiscRetype]   = Field(default_factory=list)

# ── 스키마: LLM Call 2 (교정 패스) ───────────────────────────────────────────

class CorrectedLabel(BaseModel):
    h: str     = Field(description="Exact head entity name from existing triples (for matching)")
    r: str     = Field(description="Original P-ID (for matching)")
    t: str     = Field(description="Exact tail entity name from existing triples (for matching)")
    new_r: str = Field(description="Corrected P-ID. Same as r if no change needed.")
    qualifiers: List[Qualifier] = Field(description="Corrected full qualifier list for this edge")

class MergeVertex(BaseModel):
    keep:   str = Field(description="Entity name to keep")
    remove: str = Field(description="Entity name to remove and merge into keep")

class Call2Result(BaseModel):
    corrected_labels: List[CorrectedLabel] = Field(default_factory=list)
    merge_vertices:   List[MergeVertex]    = Field(default_factory=list)

# ── 스키마: LLM Call 3 (qualifier 채우기) ──────────────────────────────────

class QualifierFill(BaseModel):
    id: int = Field(description="Triple number from the list")
    qualifiers: List[Qualifier] = Field(description="5W1H context for this triple stated in the document")

class Call3Result(BaseModel):
    fills: List[QualifierFill] = Field(default_factory=list)

# ── 유틸 ─────────────────────────────────────────────────────────────────────

def flatten_document(sents: list) -> str:
    return " ".join([" ".join(sent) for sent in sents])

def format_triples(vertex_set: list, labels: list) -> str:
    lines = []
    for lbl in labels:
        h_name = vertex_set[lbl["h"]][0]["name"]
        h_type = vertex_set[lbl["h"]][0]["type"]
        t_name = vertex_set[lbl["t"]][0]["name"]
        t_type = vertex_set[lbl["t"]][0]["type"]
        r_desc = RELATION_MAP.get(lbl["r"], lbl["r"])
        qs     = lbl.get("qualifiers", [])
        q_str  = ", ".join(f"{q['qualifier']}: {q['qualifier_value']}" for q in qs) or "none"
        gold   = " [gold]" if is_gold(lbl) else ""
        lines.append(
            f"  ({h_name} [{h_type}]) --[{lbl['r']}: {r_desc}]--> ({t_name} [{t_type}]) | qualifiers: [{q_str}]{gold}"
        )
    return "\n".join(lines)

def get_misc_entities(vertex_set: list, labels: list) -> list[dict]:
    misc_list, seen = [], set()
    for lbl in labels:
        for role, idx in [("h", lbl["h"]), ("t", lbl["t"])]:
            entity = vertex_set[idx][0]
            if entity["type"] == "MISC" and entity["name"] not in seen:
                seen.add(entity["name"])
                h_name = vertex_set[lbl["h"]][0]["name"]
                t_name = vertex_set[lbl["t"]][0]["name"]
                misc_list.append({
                    "name":   entity["name"],
                    "role":   role,
                    "triple": f"({h_name}, {lbl['r']}, {t_name})"
                })
    return misc_list

def is_gold(lbl: dict) -> bool:
    return lbl.get("source") in ("gold", "both")

def gold_vertices(labels: list) -> set:
    return {i for l in labels if is_gold(l) for i in (l["h"], l["t"])}

def _mention(m: dict) -> dict:
    return {"name": m["name"], "type": m["type"], "sent_id": m["sent_id"], "pos": list(m["pos"])}

def merge_gold(sample: dict, gold: dict) -> tuple[dict, dict]:
    """Add Re-DocRED gold triples to an LLM-extracted document.

    Gold entities are matched to existing vertices by an identical mention span or
    an identical normalised name ("the" and punctuation ignored); unmatched ones are
    appended as new vertices. A gold triple that already
    exists becomes source "both"; otherwise it is added as source "gold".
    """
    vertex_set = [list(g) for g in sample["vertexSet"]]
    labels     = [dict(l, source=l.get("source", "llm")) for l in sample["labels"]]
    stats      = {"gold": len(gold["labels"]), "gold_matched": 0}

    def norm(name: str) -> str:
        name = re.sub(r"[^a-z0-9 ]", "", name.lower())
        return re.sub(r"^the ", "", " ".join(name.split()))

    by_name, by_span = {}, {}
    for i, vg in enumerate(vertex_set):
        for m in vg:
            by_name.setdefault(norm(m["name"]), i)
            if m.get("sent_id", -1) != -1:
                by_span.setdefault((m["sent_id"], tuple(m["pos"])), i)

    # Exact span first, then exact normalised name, over all mentions. A partial
    # overlap is not enough ("Abraham Lincoln" inside "last Abraham Lincoln and
    # Stephen Douglas debate"): such gold entities stay separate vertices, and
    # Call 2 may still merge an LLM-only duplicate into them.
    gmap, claimed = {}, set()
    for gi, gvg in enumerate(gold["vertexSet"]):
        target = None
        cands = [by_span.get((m["sent_id"], tuple(m["pos"]))) for m in gvg]
        cands += [by_name.get(norm(m["name"])) for m in gvg]
        for cand in cands:
            if cand is not None and cand not in claimed:
                target = cand
                break
        if target is None:  # new vertex with the gold mentions
            vertex_set.append([_mention(m) for m in gvg])
            target = len(vertex_set) - 1
        else:               # existing vertex: add gold mentions as aliases
            seen = {(m.get("sent_id"), tuple(m.get("pos", []))) for m in vertex_set[target]}
            for m in gvg:
                if (m["sent_id"], tuple(m["pos"])) not in seen:
                    vertex_set[target].append(_mention(m))
        claimed.add(target)
        gmap[gi] = target

    index = {(l["h"], l["r"], l["t"]): l for l in labels}
    for gl in gold["labels"]:
        key = (gmap[gl["h"]], gl["r"], gmap[gl["t"]])
        if key in index:
            index[key]["source"] = "both"
            stats["gold_matched"] += 1
        else:
            new = {"h": key[0], "r": key[1], "t": key[2],
                   "evidence": list(gl.get("evidence", [])), "qualifiers": [], "source": "gold"}
            labels.append(new)
            index[key] = new

    sample = dict(sample)
    sample["vertexSet"] = vertex_set
    sample["labels"]    = labels
    return sample, stats

def build_name_index(vertex_set: list) -> dict:
    """Lower-cased name -> vertex index. First mentions win over later mentions."""
    idx = {}
    for i, vg in enumerate(vertex_set):
        idx.setdefault(vg[0]["name"].strip().lower(), i)
    for i, vg in enumerate(vertex_set):
        for m in vg[1:]:
            idx.setdefault(m["name"].strip().lower(), i)
    return idx

def drop_vertices(vertex_set: list, labels: list, drop: set) -> tuple[list, list]:
    """Delete vertices in `drop` that no label uses, and renumber label h/t."""
    used = {l["h"] for l in labels} | {l["t"] for l in labels}
    drop = {i for i in drop if i not in used}
    if not drop:
        return vertex_set, labels
    new_idx, kept = {}, []
    for i, vg in enumerate(vertex_set):
        if i not in drop:
            new_idx[i] = len(kept)
            kept.append(vg)
    for l in labels:
        l["h"], l["t"] = new_idx[l["h"]], new_idx[l["t"]]
    return kept, labels

def clean_text(text: str) -> str:
    return re.sub(r'[^a-zA-Z0-9\s]', '', text).lower().strip()

def find_pos(sents: list, target: str) -> dict:
    target_tokens = target.lower().split()
    target_len    = len(target_tokens)
    for si, sent in enumerate(sents):
        lower = [t.lower() for t in sent]
        for i in range(len(lower) - target_len + 1):
            if lower[i:i+target_len] == target_tokens:
                return {"sent_id": si, "pos": [i, i + target_len]}
    target_clean = clean_text(target)
    best = {"sent_id": -1, "pos": [-1, -1], "score": 0.0}
    for si, sent in enumerate(sents):
        for ws in [target_len - 1, target_len, target_len + 1]:
            if ws <= 0:
                continue
            for i in range(len(sent) - ws + 1):
                w   = " ".join(clean_text(t) for t in sent[i:i+ws]).strip()
                scr = difflib.SequenceMatcher(None, target_clean, w).ratio()
                if scr > best["score"]:
                    best = {"sent_id": si, "pos": [i, i + ws], "score": scr}
    return best if best["score"] >= 0.80 else {"sent_id": -1, "pos": [-1, -1]}

def normalize_qualifiers(qualifiers: list) -> list:
    """qualifier 타입 대소문자 정규화 + 유효하지 않은 타입 필터링"""
    result = []
    for q in qualifiers:
        q_type = q.get("qualifier", "").upper()
        if q_type in VALID_QUALIFIER_TYPES:
            result.append({"qualifier": q_type, "qualifier_value": q["qualifier_value"]})
    return result

# ── 후처리: Call 1 결과 적용 ─────────────────────────────────────────────────

def apply_call1(sample: dict, result: Call1Result) -> tuple[dict, dict]:
    vertex_set = [list(g) for g in sample["vertexSet"]]
    labels     = [dict(l) for l in sample["labels"]]
    stats      = {"added": 0, "ungrounded": 0, "demoted": 0, "retyped": 0}

    name_to_idx = build_name_index(vertex_set)

    def locate(name: str):
        """Existing vertex index, a new grounded mention dict, or None if not in the text."""
        key = name.strip().lower()
        if key in name_to_idx:
            return name_to_idx[key]
        loc = find_pos(sample["sents"], name)
        if loc["sent_id"] == -1:
            return None
        return {"sent_id": loc["sent_id"], "pos": loc["pos"]}

    def get_or_create(name: str, etype: str, found) -> int:
        if isinstance(found, int):
            return found
        key = name.strip().lower()
        if key in name_to_idx:  # created earlier in this loop
            return name_to_idx[key]
        vertex_set.append([{"name": name.strip(), "type": etype, **found}])
        name_to_idx[key] = len(vertex_set) - 1
        return name_to_idx[key]

    # 1. 누락 관계 추가
    existing_keys = {(l["h"], l["r"], l["t"]) for l in labels}
    for nl in result.new_labels:
        if nl.r not in RELATION_MAP:
            continue
        h_found, t_found = locate(nl.h), locate(nl.t)
        if h_found is None or t_found is None:
            stats["ungrounded"] += 1
            continue
        h_idx = get_or_create(nl.h, nl.h_type, h_found)
        t_idx = get_or_create(nl.t, nl.t_type, t_found)
        key   = (h_idx, nl.r, t_idx)
        if key in existing_keys or h_idx == t_idx:
            continue
        h_sent = vertex_set[h_idx][0]["sent_id"]
        t_sent = vertex_set[t_idx][0]["sent_id"]
        ev     = sorted({s for s in [h_sent, t_sent] if s != -1})
        labels.append({
            "h": h_idx, "r": nl.r, "t": t_idx,
            "evidence": ev,
            "qualifiers": normalize_qualifiers([q.model_dump() for q in nl.qualifiers]),
            "source": "llm",
        })
        existing_keys.add(key)
        stats["added"] += 1

    # 2. MISC → qualifier 강등
    demoted_vertices = set()
    for dm in result.misc_demotions:
        h_key = dm.attach_to_h.strip().lower()
        t_key = dm.attach_to_t.strip().lower()
        if h_key not in name_to_idx or t_key not in name_to_idx:
            continue
        h_idx = name_to_idx[h_key]
        t_idx = name_to_idx[t_key]
        misc_idx = name_to_idx.get(dm.misc_entity.strip().lower())
        if misc_idx is not None:
            # Only demote an entity that describes a single relation: deleting it
            # must not remove more than one other triple.
            others = [l for l in labels
                      if (l["h"] == misc_idx or l["t"] == misc_idx)
                      and not (l["h"] == h_idx and l["r"] == dm.attach_to_r and l["t"] == t_idx)]
            if len(others) > 1 or any(is_gold(l) for l in others):
                continue  # never delete a gold triple
        for lbl in labels:
            if lbl["h"] == h_idx and lbl["r"] == dm.attach_to_r and lbl["t"] == t_idx:
                new_q  = dm.qualifier.model_dump()
                new_q["qualifier"] = new_q["qualifier"].upper()
                if new_q["qualifier"] not in VALID_QUALIFIER_TYPES:
                    break
                seen_q = {(q["qualifier"], q["qualifier_value"])
                          for q in lbl.get("qualifiers", [])}
                if (new_q["qualifier"], new_q["qualifier_value"]) not in seen_q:
                    lbl.setdefault("qualifiers", []).append(new_q)
                if misc_idx is not None:
                    demoted_vertices.add(misc_idx)
                    labels[:] = [
                        l for l in labels
                        if not (l["h"] == misc_idx or l["t"] == misc_idx)
                        or (l["h"] == h_idx and l["r"] == dm.attach_to_r and l["t"] == t_idx)
                    ]
                stats["demoted"] += 1
                break

    # 3. MISC → 타입 재분류
    for rt in result.misc_retypes:
        key = rt.misc_entity.strip().lower()
        if key in name_to_idx:
            vertex_set[name_to_idx[key]][0]["type"] = rt.new_type
            stats["retyped"] += 1

    vertex_set, labels = drop_vertices(vertex_set, labels, demoted_vertices)
    sample = dict(sample)
    sample["vertexSet"] = vertex_set
    sample["labels"]    = labels
    return sample, stats

# ── 후처리: Call 2 결과 적용 ─────────────────────────────────────────────────

def apply_call2(sample: dict, result: Call2Result) -> tuple[dict, dict]:
    vertex_set = [list(g) for g in sample["vertexSet"]]
    labels     = [dict(l) for l in sample["labels"]]
    stats      = {"merged": 0, "deduped": 0, "r_changed": 0, "q_changed": 0}

    name_to_idx = build_name_index(vertex_set)
    gold_v      = gold_vertices(labels)

    # 1. 버텍스 병합
    remap = {}

    def resolve(idx):
        while idx in remap:
            idx = remap[idx]
        return idx

    for mv in result.merge_vertices:
        keep_key   = mv.keep.strip().lower()
        remove_key = mv.remove.strip().lower()
        if keep_key in name_to_idx and remove_key in name_to_idx:
            keep_idx, remove_idx = name_to_idx[keep_key], name_to_idx[remove_key]
            if keep_idx == remove_idx or resolve(keep_idx) == remove_idx or remove_idx in remap:
                continue  # same vertex, a cycle, or already merged elsewhere
            if remove_idx in gold_v:
                if resolve(keep_idx) in gold_v:
                    continue  # Re-DocRED keeps these apart: do not merge two gold entities
                # keep the gold vertex and merge the LLM-only one into it
                keep_idx, remove_idx = remove_idx, resolve(keep_idx)
                if remove_idx in remap or resolve(keep_idx) == remove_idx:
                    continue
            remap[remove_idx] = keep_idx
            stats["merged"] += 1

    for lbl in labels:
        lbl["h"] = resolve(lbl["h"])
        lbl["t"] = resolve(lbl["t"])

    # Move the merged-away vertex's mentions into the kept vertex (aliases).
    for removed in remap:
        keep = resolve(removed)
        if keep == removed:
            continue
        seen_m = {(m["sent_id"], tuple(m["pos"])) for m in vertex_set[keep]}
        for m in vertex_set[removed]:
            if (m["sent_id"], tuple(m["pos"])) not in seen_m:
                vertex_set[keep].append(m)
                seen_m.add((m["sent_id"], tuple(m["pos"])))

    # 3. 엣지 교정 + qualifier 정규화
    correction_map = {}
    for cl in result.corrected_labels:
        h_key = cl.h.strip().lower()
        t_key = cl.t.strip().lower()
        if h_key in name_to_idx and t_key in name_to_idx:
            h_idx = resolve(name_to_idx[h_key])
            t_idx = resolve(name_to_idx[t_key])
            correction_map[(h_idx, cl.r, t_idx)] = cl

    for lbl in labels:
        # qualifier 정규화 (전체 적용)
        lbl["qualifiers"] = normalize_qualifiers(lbl.get("qualifiers", []))
        # 교정 적용
        key = (lbl["h"], lbl["r"], lbl["t"])
        if key in correction_map:
            cl = correction_map[key]
            if cl.new_r != lbl["r"] and cl.new_r in RELATION_MAP and not is_gold(lbl):
                lbl["r"] = cl.new_r
                stats["r_changed"] += 1
            old_q = lbl.get("qualifiers", [])
            new_q = normalize_qualifiers([q.model_dump() for q in cl.qualifiers])
            if old_q != new_q:
                lbl["qualifiers"] = new_q
                stats["q_changed"] += 1

    # 4. 셀프 루프 제거
    labels = [l for l in labels if l["h"] != l["t"] or is_gold(l)]

    # 5. 최종 중복 병합 (버텍스 병합 후 생긴 중복)
    seen, deduped = {}, []
    for lbl in labels:
        key = (lbl["h"], lbl["r"], lbl["t"])
        if key not in seen:
            seen[key] = len(deduped)
            deduped.append(lbl)
        else:
            existing = deduped[seen[key]]
            if {existing.get("source"), lbl.get("source")} >= {"gold", "llm"} or "both" in (existing.get("source"), lbl.get("source")):
                existing["source"] = "both"
            existing["evidence"] = sorted(set(existing.get("evidence", [])) | set(lbl.get("evidence", [])))
            seen_q   = {(q["qualifier"], q["qualifier_value"])
                        for q in existing.get("qualifiers", [])}
            for q in lbl.get("qualifiers", []):
                qk = (q["qualifier"], q["qualifier_value"])
                if qk not in seen_q:
                    existing.setdefault("qualifiers", []).append(q)
                    seen_q.add(qk)
            stats["deduped"] += 1

    vertex_set, deduped = drop_vertices(vertex_set, deduped, set(remap))
    sample = dict(sample)
    sample["vertexSet"] = vertex_set
    sample["labels"]    = deduped
    return sample, stats

# ── Call 3: qualifier가 없는 트리플에 qualifier 채우기 ─────────────────────

def entity_names(vertex_set: list, lbl: dict) -> set:
    """Normalised mention names of a triple's head and tail (for filtering qualifiers)."""
    return {clean_text(m["name"]) for i in (lbl["h"], lbl["t"]) for m in vertex_set[i]
            if len(clean_text(m["name"])) > 2}

def drop_entity_qualifiers(vertex_set: list, labels: list) -> int:
    """Remove qualifiers whose value is just the head or tail entity name."""
    removed = 0
    for l in labels:
        names = entity_names(vertex_set, l)
        keep = [q for q in l.get("qualifiers", []) if clean_text(q["qualifier_value"]) not in names]
        removed += len(l.get("qualifiers", [])) - len(keep)
        l["qualifiers"] = keep
    return removed

# Static geographic / membership-in-category relations. In the v7.1 sample most
# Call 3 qualifiers on these were times of other events ("Mackenzie located in
# British Columbia, WHEN 1974" = the year a person moved there), so Call 3 skips them.
STATIC_RELS = {"P17", "P131", "P150", "P30", "P361", "P527", "P27", "P172", "P1001", "P206",
               "P205", "P706", "P403", "P36", "P1376", "P37", "P364", "P495", "P31", "P279",
               "P171", "P140", "P47", "P1336"}

def triples_without_qualifiers(labels: list) -> list[int]:
    return [i for i, l in enumerate(labels) if not l.get("qualifiers") and l["r"] not in STATIC_RELS]

def apply_call3(sample: dict, ids: list[int], result: Call3Result) -> tuple[dict, dict]:
    labels = [dict(l) for l in sample["labels"]]
    stats  = {"q_filled": 0}
    allowed = set(ids)
    for fill in result.fills:
        if fill.id in allowed and not labels[fill.id].get("qualifiers"):
            qs = normalize_qualifiers([q.model_dump() for q in fill.qualifiers])
            ends = entity_names(sample["vertexSet"], labels[fill.id])
            qs = [q for q in qs if not any(n in clean_text(q["qualifier_value"]) for n in ends)]
            if qs:
                labels[fill.id]["qualifiers"] = qs
                stats["q_filled"] += 1
    sample = dict(sample)
    sample["labels"] = labels
    return sample, stats

def build_call3_prompt(doc_text: str, doc_title: str, vertex_set: list, labels: list, ids: list[int]) -> str:
    lines = []
    for i in ids:
        l = labels[i]
        lines.append(f"  [{i}] ({vertex_set[l['h']][0]['name']}) --[{RELATION_MAP.get(l['r'], l['r'])}]--> "
                     f"({vertex_set[l['t']][0]['name']})")
    triples = "\n".join(lines)
    return f"""
You are annotating context for knowledge-graph triples extracted from the document below.

For each numbered triple, decide whether the document states extra context for THAT fact:
  WHEN  - time or date of the fact
  WHERE - place where it happened (if not already the head or tail)
  WHO   - other person or organisation involved
  WHAT  - what exactly, in what role or capacity
  WHY   - reason or purpose
  HOW   - manner or means

Rules:
- A qualifier describes the circumstances of THIS relation (when it held, where it
  happened, in what role, why, how). It must NOT describe the head or tail entity itself.
    Bad:  (Tomas Berg) --[country of citizenship]--> (Norway)  WHAT: jazz pianist
          (that describes Tomas Berg, not his citizenship)
    Bad:  (Golden Reel Award) --[part of]--> (Lisbon Film Week)  WHERE: Lisbon Film Week
          (repeats the tail)
    Bad:  (Maria Lind) --[located in]--> (Ontario)   WHEN: 1981
          (1981 is when Maria Lind moved there, a different event; the place
          relation itself has no date)
    Good: (Maria Lind) --[employer]--> (Northfield Bank)  WHAT: chief economist; WHEN: 1985 to 1992
    Good: (Harbour Bridge) --[date of official opening]--> (4 May 1932)  WHO: the Duke of Kent
    For each qualifier, there must be a sentence in the document that links this value
    to THIS relation, not just a sentence that contains the value.
- The type must fit the value: WHEN only for times or dates, WHERE only for places.
- Only use information the document states about this specific fact. Do not infer or invent.
- qualifier_value: at most 7 words, copied from the document where possible.
- Never use the head or tail entity (or a phrase containing it) as a qualifier value.
- Return an entry only for triples that get at least one qualifier. Most triples, especially
  simple location or citizenship facts, should get none.

[TRIPLES]
{{triples}}

[Document Title]: {{doc_title}}
[Document]
{{doc_text}}
""".replace("{triples}", triples).replace("{doc_title}", doc_title).replace("{doc_text}", doc_text)

# ── 프롬프트 빌더 ─────────────────────────────────────────────────────────────

def build_call1_prompt(doc_text: str, doc_title: str,
                       existing_triples_str: str, misc_entities: list[dict]) -> str:
    relation_menu = relation_menu_text()
    misc_str = "\n".join(
        f"  - \"{m['name']}\" (appears as {m['role']} in {m['triple']})"
        for m in misc_entities
    ) or "  (none)"

    return f"""
You are a Knowledge Graph auditor performing two tasks on the document below.

════════════════════════════════════════════
TASK A — ADD MISSING RELATIONS
════════════════════════════════════════════
[EXISTING TRIPLES]  (triples marked [gold] are human-annotated)
{existing_triples_str}

Rules for new_labels:
- Only add if the relation is explicitly stated in the text.
- Do NOT re-extract or rephrase existing triples.
- Do NOT add generic located-in / instance-of chains unless they carry
  meaningful new information beyond what is already captured.
- Add qualifiers (5W1H) only for context the text actually states, using the
  document's own words where possible. Leave qualifiers empty rather than invent one.
- h and t MUST be exact entity names from the text (≤5 words unless proper noun).
- r MUST be a P-ID from the relation menu below.
- Entity types: ORG / LOC / PER / TIME / NUM / EVENT / MISC

════════════════════════════════════════════
TASK B — HANDLE MISC ENTITIES
════════════════════════════════════════════
[MISC ENTITIES]
{misc_str}

For each MISC entity, choose EXACTLY ONE action:

① DEMOTE TO QUALIFIER (misc_demotions)
   → Only if the entity solely describes one specific relation and does not
     appear independently elsewhere in the document.
   → 5W1H types: WHO / WHAT / WHEN / WHERE / WHY / HOW
   → Specify which triple absorbs it (attach_to_h, attach_to_r, attach_to_t).

② RETYPE (misc_retypes)
   → If clearly belongs to: EVENT / ORG / LOC / PER / TIME / NUM
   → Provide a one-sentence reason.

③ KEEP AS MISC — simply omit from both lists.

════════════════════════════════════════════
RELATION MENU
════════════════════════════════════════════
{relation_menu}

[Document Title]: {doc_title}
[Document]
{doc_text}
"""

def build_call2_prompt(doc_text: str, doc_title: str,
                       existing_triples_str: str) -> str:
    relation_menu = relation_menu_text()

    return f"""
You are a Knowledge Graph editor performing a CORRECTION pass.
Fix errors in the existing triples. Only return triples that need correction.

[EXISTING TRIPLES]
{existing_triples_str}

[WHAT TO FIX]

Triples marked [gold] are human-annotated (Re-DocRED): never change their P-ID,
only their qualifiers.

1. WRONG P-ID:
   - Replace with the correct one from the menu if semantically wrong (not for [gold]).

2. DUPLICATE VERTICES:
   - If two vertices refer to the same real-world entity → merge_vertices.
   - keep: more complete/official name. remove: shorter/less precise.
   - Do NOT merge genuinely different entities (e.g. different time periods).

3. QUALIFIER CORRECTION:
   - Fix wrong 5W1H types (WHO/WHAT/WHEN/WHERE/WHY/HOW — uppercase only).
   - Remove qualifiers that restate the relation or are too vague.
   - qualifier_value MUST be within 7 words, using the document's own words where possible.
   - Same-type qualifiers: merge if same info, keep both if genuinely different.

4. DO NOT add new triples or change correct triples.
   If nothing needs correction, return empty lists.

[RELATION MENU]
{relation_menu}

[Document Title]: {doc_title}
[Document]
{doc_text}
"""

# ── 메인 ─────────────────────────────────────────────────────────────────────

PIPELINE_VERSION = "v7.2"


def check_resume(output_file: str, documents: list, start: int, meta: dict) -> int:
    """Number of documents already in output_file, after checking that they are
    the same documents, in the same order, made by the same pipeline and model."""
    if not os.path.exists(output_file):
        return 0
    done = 0
    with open(output_file, encoding="utf-8") as f:
        for k, line in enumerate(f):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                raise SystemExit(f"🛑 {output_file} {k+1}번째 줄이 깨져 있습니다(중간에 꺼진 경우). "
                                 "그 줄을 지우고 다시 실행하세요.")
            want = documents[start + k]["title"] if start + k < len(documents) else None
            m = d.get("meta", {})
            if d.get("title") != want or m.get("pipeline") != meta["pipeline"] or m.get("model") != meta["model"]:
                raise SystemExit(
                    f"🛑 {output_file} 의 {k+1}번째 문서가 지금 실행과 맞지 않습니다 "
                    f"(제목 {d.get('title')!r} / 버전 {m.get('pipeline')} / 모델 {m.get('model')}). "
                    "다른 버전이나 입력으로 만든 파일이니 출력 파일 이름을 바꾸거나 지우고 다시 실행하세요.")
            done += 1
    return done


def call_with_retry(prompt: str, schema, label: str, title: str):
    for attempt in range(1, MAX_DOC_FAILURES + 1):
        result = llm_call(prompt, schema)
        if result is not None:
            return result, last_call_info()
        print(f"❌ {label} 실패 ({attempt}/{MAX_DOC_FAILURES}) - 10초 후 재시도...", end=" ", flush=True)
        time.sleep(10)
    raise SystemExit(f"\n🛑 '{title}' 문서의 {label}에서 {MAX_DOC_FAILURES}번 연속 실패해서 중단합니다. "
                     "위의 에러 메시지를 확인하세요. 다시 실행하면 이 문서부터 이어집니다.")


def process(input_file: str, output_file: str, start: int = 0, limit: int | None = None,
            gold_file: str | None = None):
    with open(input_file, "r", encoding="utf-8") as f:
        documents = [json.loads(line) for line in f]
    gold = {}
    if gold_file:
        with open(gold_file, encoding="utf-8") as f:
            gold = {d["title"]: d for d in json.load(f)}
    end = len(documents) if limit is None else min(len(documents), start + limit)
    documents = documents[:end]
    if gold:
        missing = [d["title"] for d in documents[start:] if d["title"] not in gold]
        if missing:
            raise SystemExit(f"🛑 Re-DocRED에 없는 문서: {missing[:5]}")

    meta = {"pipeline": PIPELINE_VERSION, "backend": BACKEND, "model": os.getenv("LLM_MODEL", ""),
            "input": os.path.basename(input_file),
            "thinking": os.getenv("LLM_THINKING", "1"), "thinking_budget": os.getenv("LLM_THINKING_BUDGET", "")}

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    start_idx = start + check_resume(output_file, documents, start, meta)
    n = len(documents)
    print(f"🚀 {PIPELINE_VERSION} backend={BACKEND} | {start_idx}번 문서부터 {n}번까지")

    totals = {"gold": 0, "gold_matched": 0, "invalid_pid": 0, "flipped": 0,
              "added": 0, "ungrounded": 0, "demoted": 0, "retyped": 0,
              "merged": 0, "deduped": 0, "r_changed": 0, "q_changed": 0, "q_filled": 0}

    run_t0, run_done = time.time(), 0
    for i in range(start_idx, n):
        sample = dict(documents[i])
        title = sample["title"]
        doc_text = flatten_document(sample["sents"])
        t0 = time.time()
        sample["labels"] = [dict(l, source=l.get("source", "llm")) for l in sample["labels"]]
        stats_fix = fix_llm_labels(sample["vertexSet"], sample["labels"])
        stats0 = {"gold": 0, "gold_matched": 0}
        if gold:
            sample, stats0 = merge_gold(sample, gold[title])
        print(f"[{i+1}/{n}] '{title}' [정답:{stats0['gold']} 일치:{stats0['gold_matched']} "
              f"P-ID삭제:{stats_fix['invalid_pid']} 방향수정:{stats_fix['flipped']}]", end=" ", flush=True)

        # ── LLM Call 1: 누락 추가 + MISC 처리 ──
        result1, info = call_with_retry(build_call1_prompt(
            doc_text, title,
            format_triples(sample["vertexSet"], sample["labels"]),
            get_misc_entities(sample["vertexSet"], sample["labels"])), Call1Result, "Call1", title)
        after_c1, stats1 = apply_call1(sample, result1)
        fix_llm_labels(after_c1["vertexSet"], after_c1["labels"])  # same checks on new triples
        print(f"({info}) [C1 추가:{stats1['added']} 근거없음:{stats1['ungrounded']} "
              f"강등:{stats1['demoted']} 재분류:{stats1['retyped']}]", end=" ", flush=True)

        # ── LLM Call 2: 교정 패스 ──
        result2, info = call_with_retry(build_call2_prompt(
            doc_text, title,
            format_triples(after_c1["vertexSet"], after_c1["labels"])), Call2Result, "Call2", title)
        after_c2, stats2 = apply_call2(after_c1, result2)
        print(f"({info}) [C2 병합:{stats2['merged']} 중복:{stats2['deduped']} "
              f"P-ID:{stats2['r_changed']} Q:{stats2['q_changed']}]", end=" ", flush=True)

        # ── LLM Call 3: qualifier가 없는 트리플에 qualifier 채우기 ──
        ids = triples_without_qualifiers(after_c2["labels"])
        stats3, final = {"q_filled": 0}, after_c2
        if ids:
            result3, info = call_with_retry(build_call3_prompt(
                doc_text, title, after_c2["vertexSet"], after_c2["labels"], ids), Call3Result, "Call3", title)
            final, stats3 = apply_call3(after_c2, ids, result3)
            print(f"({info})", end=" ", flush=True)
        print(f"[C3 채움:{stats3['q_filled']}/{len(ids)}] ✅ {time.time() - t0:.0f}초")

        drop_entity_qualifiers(final["vertexSet"], final["labels"])
        final["meta"] = meta
        with open(output_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(final, ensure_ascii=False) + "\n")

        for st in (stats_fix, stats0, stats1, stats2, stats3):
            for k, v in st.items():
                totals[k] = totals.get(k, 0) + v
        run_done += 1
        left = n - i - 1
        if left:
            avg = (time.time() - run_t0) / run_done
            print(f"   ⏳ 문서당 평균 {avg:.0f}초 · 남은 {left}개 예상 {avg * left / 3600:.1f}시간")
        time.sleep(SLEEP_BETWEEN_DOCS)

    print(f"\n✅ 완료: {n}개 문서")
    print(f"   [입력 정리] 메뉴에 없는 P-ID 삭제: {totals['invalid_pid']} | 방향 수정: {totals['flipped']}")
    print(f"   [정답 병합] Re-DocRED 트리플: {totals['gold']} | LLM 트리플과 일치: {totals['gold_matched']}")
    print(f"   [Call 1] 관계 추가: {totals['added']} | 근거 없음(버림): {totals['ungrounded']} | MISC 강등: {totals['demoted']} | 재분류: {totals['retyped']}")
    print(f"   [Call 2] 병합: {totals['merged']} | 중복 병합: {totals['deduped']} | P-ID 교정: {totals['r_changed']} | Q 교정: {totals['q_changed']}")
    print(f"   [Call 3] qualifier 채움: {totals['q_filled']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="v7 pipeline: recall pass + correction pass, stricter post-processing")
    parser.add_argument("--input",  default="./Dataset/HypeRelDocRED/train/train_enriched_v4_clean.jsonl")
    parser.add_argument("--output", default="./Dataset/HypeRelDocRED/train/train_enriched_v7.jsonl")
    parser.add_argument("--gold", default="./Dataset/Re-DocRED/train_revised.json",
                        help="Re-DocRED file whose triples are merged in (empty string to skip)")
    parser.add_argument("--start", type=int, default=0,
                        help="index of the first input document (the output file is resumed from here)")
    parser.add_argument("--limit", type=int, default=None, help="process at most this many documents")
    args = parser.parse_args()
    process(args.input, args.output, args.start, args.limit, args.gold or None)
