"""Prepare same-range replacement labels for human review using local metadata."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from .clean import author_surnames, extract_arxiv_id, normalize_doi, normalize_text
from .data import index_corpora, load_joined_paper
from .manual_handoff import AI_DRAFT_NOTE_PREFIX, MINIMUM_MANUAL_MATCHES, import_reviewed_labels
from .run_m3 import _atomic_csv, _atomic_text
from .split_dataset import load_assignments


def propose_match(entry, references):
    """Return a unique same-paper reference supported by metadata."""
    explicit = None
    for value in (entry.url, entry.doi, entry.journal):
        if value and "arxiv" in value.lower():
            explicit = extract_arxiv_id(value)
            if explicit:
                break
    doi = normalize_doi(entry.doi)
    title = normalize_text(entry.title)
    surnames = author_surnames(entry.authors)
    candidates = {}
    for ref in references:
        if explicit and ref.ref_arxiv_id != explicit:
            continue
        if explicit:
            candidates[ref.ref_arxiv_id] = (ref, "explicit arXiv ID")
        elif doi and doi == normalize_doi(ref.doi):
            candidates[ref.ref_arxiv_id] = (ref, "same DOI")
        elif len(title.split()) >= 3 and title == normalize_text(ref.title):
            if surnames & author_surnames(ref.authors):
                candidates[ref.ref_arxiv_id] = (ref, "exact normalized title and shared author surname")
    if len(candidates) == 1:
        return next(iter(candidates.values()))
    return None


def read_rows(path):
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def propose(args):
    assignments, _, _ = load_assignments(args.range_manifest)
    previous_auto = {row["arxiv_id"] for row in read_rows(args.automatic_pool)}
    inventory = {row["arxiv_id"]: row for row in read_rows(args.inventory)}
    m1, m2 = index_corpora(args.m1, args.m2)
    old_rows, shortfalls = {}, {}
    for name, ids in sorted(assignments.items()):
        with (args.entries_dir / f"{name}_manual_entries.csv").open(encoding="utf-8-sig", newline="") as file:
            old_rows[name] = list(csv.DictReader(file))
        counts = Counter(row["arxiv_id"] for row in old_rows[name]
                         if row["match_status"] == "matched" and row["groundtruth_arxiv_id"])
        papers = {row["arxiv_id"] for row in old_rows[name]}
        if len(papers) != 5 or not papers <= ids:
            raise ValueError(f"{name} must have exactly five papers from its assigned manifest")
        shortfalls[name] = {pid: counts[pid] for pid in sorted(papers) if counts[pid] < MINIMUM_MANUAL_MATCHES}
    previous_manual = {r["arxiv_id"] for rows in old_rows.values() for r in rows}
    replacements, evidence, by_range = [], [], {}
    for name, ids in sorted(assignments.items()):
        by_range[name] = [row for row in old_rows[name] if row["arxiv_id"] not in shortfalls[name]]
        available = sorted(ids - previous_auto - previous_manual)
        # Rank by available metadata and then by stable ID. Selection precedes any modelling.
        available = [pid for pid in available if pid in inventory
                     and 20 <= inventory[pid]["bibtex_entries"] <= 100
                     and inventory[pid]["arxiv_references"] >= MINIMUM_MANUAL_MATCHES]
        available.sort(key=lambda pid: (abs(inventory[pid]["bibtex_entries"] - 42), pid))
        for old_pid, old_count in shortfalls[name].items():
            for new_pid in available:
                entries, references = load_joined_paper(new_pid, m1, m2)
                proposed = [(entry, propose_match(entry, references)) for entry in entries]
                reference_ids = {match[0].ref_arxiv_id for _, match in proposed if match}
                if len(reference_ids) >= MINIMUM_MANUAL_MATCHES:
                    available.remove(new_pid)
                    break
            else:
                raise ValueError(f"No eligible replacement found for {name}/{old_pid}")
            matched = 0
            for entry, match in proposed:
                ref, reason = match if match else (None, "unresolved after conservative metadata comparison")
                matched += ref is not None
                by_range[name].append({
                    "range": name, "arxiv_id": new_pid, "citation_key": entry.citation_key,
                    "bib_title": entry.title or "", "bib_authors": " | ".join(entry.authors),
                    "bib_year": entry.year or "", "bib_doi": entry.doi or "",
                    "bib_journal": entry.journal or "", "bib_url": entry.url or "",
                    "match_status": "matched" if ref else "no_match",
                    "groundtruth_arxiv_id": ref.ref_arxiv_id if ref else "",
                    "annotator_notes": f"{AI_DRAFT_NOTE_PREFIX} {reason}. Human review pending.",
                })
                if ref:
                    evidence.append({
                        "range": name, "arxiv_id": new_pid, "citation_key": entry.citation_key,
                        "bib_title": entry.title, "bib_authors": " | ".join(entry.authors),
                        "bib_year": entry.year, "ref_arxiv_id": ref.ref_arxiv_id,
                        "ref_title": ref.title, "ref_authors": " | ".join(ref.authors),
                        "ref_year": ref.year, "reason": reason,
                    })
            replacements.append({
                "range": name, "previous_paper": old_pid, "previous_matches": old_count,
                "replacement_paper": new_pid, "proposed_matches": matched,
                "distinct_matched_references": len(reference_ids), "entries": len(entries),
                "review_status": "pending",
            })
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in sorted(by_range.items()):
        _atomic_csv(args.output / f"{name}_manual_entries.csv", rows)
    labels, pool = import_reviewed_labels(args.output, m1, m2)
    _atomic_csv(args.output / "match_evidence.csv", evidence)
    report = {
        "status": "ai_assisted_draft_pending_human_review",
        "replacements": replacements, "papers": len(pool), "entries": len(labels),
        "matched_entries": sum(row["matched_labels"] for row in pool),
        "matches_per_paper": {row["arxiv_id"]: row["matched_labels"] for row in pool},
    }
    _atomic_text(args.output / "replacement_report.json", json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("m1", "m2", "entries-dir", "automatic-pool", "inventory", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--range-manifest", action="append", required=True)
    propose(parser.parse_args())


if __name__ == "__main__":
    main()
