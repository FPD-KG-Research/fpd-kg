"""Conservative structural identity for imported Freebase caches."""
import json


def canonical_unit_key(row):
    # Do not identify programs through relation bags. If full structure is
    # available, preserve it verbatim (including literal whitespace and scope).
    structure = {key: row[key] for key in (
        "program", "sparql", "logical_form", "s_expression", "relations",
        "directions", "topic_entities", "source_id", "bindings", "constraints",
        "operator", "decision_sequence", "grounded_edges",
    ) if row.get(key) is not None}
    if not structure:
        structure = {"trajectory_id": row.get("trajectory_id")}
    return (json.dumps(structure, ensure_ascii=False, sort_keys=True, separators=(",", ":")),)


def stable_unique(rows, identity):
    output, seen = [], set()
    for row in rows:
        key = identity(row)
        if key in seen:
            continue
        seen.add(key)
        output.append(row)
    return output
