"""Minimal GO / GAF handling: OBO parsing, ancestor propagation, GAF filtering."""
import gzip
from collections import defaultdict
from functools import lru_cache

NAMESPACE_TO_ASPECT = {
    "molecular_function": "F",
    "biological_process": "P",
    "cellular_component": "C",
}
ROOTS = {"GO:0003674", "GO:0008150", "GO:0005575"}


class Ontology:
    """GO graph restricted to is_a and part_of edges (standard for propagation)."""

    def __init__(self, obo_path):
        self.parents = defaultdict(set)
        self.aspect = {}
        self.name = {}
        self.alt = {}          # alt_id -> primary id
        self.obsolete = set()
        self.version = None
        self._parse(obo_path)
        self._ancestors = lru_cache(maxsize=None)(self._ancestors_uncached)

    def _parse(self, path):
        term = None
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.rstrip("\n")
                if line.startswith("data-version:"):
                    self.version = line.split(":", 1)[1].strip()
                if line == "[Term]":
                    term = {}
                    continue
                if line.startswith("[") and line.endswith("]"):  # [Typedef] etc.
                    self._store(term)
                    term = None
                    continue
                if term is None:
                    continue
                if not line:
                    self._store(term)
                    term = None
                    continue
                key, _, val = line.partition(": ")
                if key == "id":
                    term["id"] = val
                elif key == "name":
                    term["name"] = val
                elif key == "namespace":
                    term["ns"] = val
                elif key == "alt_id":
                    term.setdefault("alt", []).append(val)
                elif key == "is_obsolete" and val == "true":
                    term["obsolete"] = True
                elif key == "is_a":
                    term.setdefault("par", []).append(val.split(" ! ")[0].strip())
                elif key == "relationship" and val.startswith("part_of "):
                    term.setdefault("par", []).append(val.split()[1])
        self._store(term)

    def _store(self, t):
        if not t or "id" not in t:
            return
        tid = t["id"]
        self.name[tid] = t.get("name", "")
        self.aspect[tid] = NAMESPACE_TO_ASPECT.get(t.get("ns"), "?")
        for a in t.get("alt", []):
            self.alt[a] = tid
        if t.get("obsolete"):
            self.obsolete.add(tid)
        for p in t.get("par", []):
            self.parents[tid].add(p)

    def primary(self, tid):
        """Map alt ids to primary ids; return None for obsolete/unknown terms."""
        tid = self.alt.get(tid, tid)
        if tid in self.obsolete or tid not in self.aspect:
            return None
        return tid

    def _ancestors_uncached(self, tid):
        out = {tid}
        for p in self.parents.get(tid, ()):
            # part_of can cross namespaces (rare); keep the same aspect only
            if self.aspect.get(p) == self.aspect.get(tid):
                out |= self._ancestors(p)
        return frozenset(out)

    def ancestors(self, tid):
        return self._ancestors(tid)

    def propagate(self, terms):
        out = set()
        for t in terms:
            out |= self.ancestors(t)
        return out


def read_gaf(path, evidence_codes, aspects):
    """Yield (accession, go_id) for positive experimental annotations.

    Columns (GAF 2.2): 0 DB, 1 DB_Object_ID, 3 Qualifier, 4 GO_ID, 6 Evidence, 8 Aspect.
    Rows with a NOT qualifier are removed; isoform ids (P12345-2) are mapped to the canonical entry.
    """
    evidence_codes, aspects = set(evidence_codes), set(aspects)
    header = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("!"):
                if ":" in line:
                    k, _, v = line[1:].partition(":")
                    header.setdefault(k.strip(), v.strip())
                continue
            c = line.rstrip("\n").split("\t")
            if len(c) < 15 or c[0] != "UniProtKB":
                continue
            if "NOT" in c[3].split("|"):
                continue
            if c[6] not in evidence_codes or c[8] not in aspects:
                continue
            yield c[1].split("-")[0], c[4]
    read_gaf.last_header = header
