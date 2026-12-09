#!/usr/bin/env python3
"""Source-edit variants for ablations and candidates.

A variant is the checked-in baseline source plus a list of named edits. An edit is a list of
[old, new] text pairs; each old must occur exactly once in the text it is applied to (so an edit
fails loudly once the baseline changes). Variants are written next to the run, never over the
baseline, and named "base+edit_a+edit_b" (edits applied in that order).

Edit file (JSON):
    {
      "nomask": {"kind": "ablation", "note": "no key mask (wrong output, timing only)",
                 "pairs": [["p = mask(raw)\\n", "p = raw\\n"]]},
      "pfirst": [["...old...", "...new..."], ["...", "..."]]
    }
A bare list is a candidate. "kind" is "ablation" (removes work; output is not checked against the
baseline, only timed) or "candidate" (default).

Commands:
    source_variants.py check --base kernel.py --edits edits.json [--variant base+a+b ...]
        Apply every listed variant (default: each edit alone) and report what does not apply.
    source_variants.py write --base kernel.py --edits edits.json --variant base+a+b --out runs/v
        Write the variant source and a unified diff against the baseline into --out.

Library:
    from source_variants import load_edits, materialize, import_variant
    edits = load_edits(["edits.json"])
    path = materialize("pkg/kernel.py", "base+pfirst", edits, "runs/variants")
    mod = import_variant(path, "pkg")          # relative imports resolve inside package "pkg"
"""

from __future__ import annotations

import argparse
import difflib
import importlib.util
import json
import re
import sys
from pathlib import Path


class EditError(ValueError):
    pass


def load_edits(paths) -> dict[str, dict]:
    """{name: {"kind": ..., "note": ..., "pairs": [(old, new), ...]}} from one or more JSON files."""
    edits: dict[str, dict] = {}
    for p in paths:
        for name, spec in json.loads(Path(p).read_text()).items():
            if name in edits:
                raise EditError(f"edit {name!r} defined twice")
            if isinstance(spec, list):
                spec = {"pairs": spec}
            pairs = [tuple(x) for x in spec["pairs"]]
            if not pairs or any(len(x) != 2 for x in pairs):
                raise EditError(f"edit {name!r}: pairs must be [old, new] lists")
            edits[name] = {"kind": spec.get("kind", "candidate"), "note": spec.get("note", ""),
                           "pairs": pairs}
    return edits


def _shift(text: str, delta: int) -> str:
    """Indent (delta > 0) or dedent (delta < 0) every non-empty line by |delta| spaces."""
    out = []
    for line in text.split("\n"):
        if not line.strip():
            out.append(line)
        elif delta > 0:
            out.append(" " * delta + line)
        elif line.startswith(" " * -delta):
            out.append(line[-delta:])
        else:
            return ""
    return "\n".join(out)


def apply_pairs(text: str, pairs, name: str = "edit", indent_tolerant: bool = False) -> str:
    """Apply [old, new] pairs in order; each old must occur exactly once. With indent_tolerant, a
    pair that does not match as written may match after shifting old and new by the same multiple
    of 4 spaces (code moved into or out of a block)."""
    for i, (old, new) in enumerate(pairs):
        n = text.count(old)
        if n != 1 and indent_tolerant:
            for delta in (-4, 4, -8, 8, -12, 12):
                o2 = _shift(old, delta)
                if o2 and text.count(o2) == 1:
                    old, new, n = o2, _shift(new, delta), 1
                    break
        if n != 1:
            raise EditError(f"{name}: pair {i} old text found {n} times (needs exactly 1): "
                            f"{old[:80]!r}")
        text = text.replace(old, new)
    return text


def parse_variant(variant: str) -> list[str]:
    """'base+a+b' -> ['a', 'b']; 'base' -> []."""
    parts = variant.split("+")
    if parts[0] != "base" or any(not re.fullmatch(r"\w+", p) for p in parts[1:]):
        raise EditError(f"variant {variant!r} must look like base+edit_a+edit_b")
    return parts[1:]


def build_source(base_text: str, variant: str, edits: dict, indent_tolerant: bool = False) -> str:
    text = base_text
    for name in parse_variant(variant):
        if name not in edits:
            raise EditError(f"unknown edit {name!r}")
        text = apply_pairs(text, edits[name]["pairs"], name, indent_tolerant)
    return text


def variant_kind(variant: str, edits: dict) -> str:
    """'ablation' when any edit of the variant is an ablation, else 'candidate' ('base' for none)."""
    names = parse_variant(variant)
    if not names:
        return "base"
    return "ablation" if any(edits[n]["kind"] == "ablation" for n in names) else "candidate"


def materialize(base_path, variant: str, edits: dict, out_dir, indent_tolerant: bool = False) -> Path:
    """Write the variant's source to out_dir/<stem>__<variant tag>.py and return the path."""
    base_path = Path(base_path)
    src = build_source(base_path.read_text(), variant, edits, indent_tolerant)
    tag = variant.replace("+", "_")
    out = Path(out_dir) / f"{base_path.stem}__{tag}{base_path.suffix}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(src)
    return out


def import_variant(path, package: str):
    """Import a materialized file as a submodule of ``package`` (relative imports resolve there) and
    set it as an attribute of the package, as code generators that re-import through the package
    expect."""
    path = Path(path)
    pkg = importlib.import_module(package)
    name = f"{package}.{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    setattr(pkg, path.stem, mod)
    spec.loader.exec_module(mod)
    return mod


def _cmd_check(a) -> int:
    edits = load_edits(a.edits)
    base = Path(a.base).read_text()
    variants = a.variant or [f"base+{n}" for n in edits]
    bad = 0
    for v in variants:
        try:
            src = build_source(base, v, edits, a.indent_tolerant)
            changed = sum(1 for x, y in zip(base.splitlines(), src.splitlines()) if x != y)
            print(f"ok    {v:40s} {variant_kind(v, edits):10s} {len(src.splitlines()) - len(base.splitlines()):+d} lines, "
                  f"{changed} changed in the common prefix")
        except EditError as e:
            bad += 1
            print(f"FAIL  {v:40s} {e}")
    return 1 if bad else 0


def _cmd_write(a) -> int:
    edits = load_edits(a.edits)
    path = materialize(a.base, a.variant, edits, a.out, a.indent_tolerant)
    base = Path(a.base).read_text().splitlines(keepends=True)
    diff = difflib.unified_diff(base, path.read_text().splitlines(keepends=True),
                                f"a/{Path(a.base).name}", f"b/{Path(a.base).name}")
    diff_path = path.with_suffix(path.suffix + ".diff")
    diff_path.write_text("".join(diff))
    print(f"{variant_kind(a.variant, edits)} {a.variant}: {path} ({diff_path.name})")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("check", "write"):
        s = sub.add_parser(name)
        s.add_argument("--base", required=True, help="the checked-in baseline source file")
        s.add_argument("--edits", nargs="+", required=True, help="edit JSON files")
        s.add_argument("--indent-tolerant", action="store_true")
        if name == "check":
            s.add_argument("--variant", nargs="*", help="variants to check (default: every edit alone)")
        else:
            s.add_argument("--variant", required=True)
            s.add_argument("--out", required=True, help="output directory (not the source tree)")
    a = p.parse_args()
    try:
        return _cmd_check(a) if a.cmd == "check" else _cmd_write(a)
    except EditError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
