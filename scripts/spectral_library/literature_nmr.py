"""Literature, application-note and nmrshiftdb2 NMR records for compounds without an HMDB peak list (2026-10-26).

HMDB (via PubChem) holds no experimental 1H/13C list for several reagents and products of the world tasks and the planned
syntheses (acetic anhydride, acetanilide, ascaridole, cinnamyl alcohol, 3-phenyl-1-propanol, iodobenzene ...).  Their
records come from three kinds of public sources, cached under ``references/spectral_raw/<id>/``:

* ``literature_nmr.json`` -> ``records[]`` of kind
    - ``reference_table_row``: a row of a published shift table (Fulmer et al. 2010, trace impurities), header + row verbatim;
      the signal is given with its column and checked against the row;
    - ``literature_table``: an open-access paper (CC BY) whose characterisation line ("1H NMR (400 MHz, CDCl3) d 7.38 (d,
      J = 7.3 Hz, 2H), ...") is stored verbatim (cut out of the Europe PMC full-text XML by anchor strings); the signals are
      parsed here from that text, never transcribed by hand;
    - ``literature_text``: a shift stated in the running text of an open-access paper (sentence + context verbatim);
    - ``application_note_text``: an instrument maker's application note that states a shift in prose (benchtop spectra of
      acetic anhydride hydrolysis); the verbatim sentence is stored, the signal (shift, multiplicity, n_h) is given with
      the rule that fixes n_h, and the shift is checked against the sentence;
* ``nmrshiftdb2.nmredata.sd`` (+ ``nmrshiftdb2.meta.json``): the compound's records from the nmrshiftdb2 NMReDATA dump
  (open-content data licence); assigned shifts per signal, n_h / n_c from the assigned atoms of the stored structure.

Each becomes an nmr.json spectrum with ``source_kind``, ``signals`` (shift, multiplicity, J, n_h or n_c, assignment),
``peaks_ppm_intensity`` (the first-order line list at the source field: derived) and ``multiplets`` (the same shape as the
HMDB entries), plus citation, licence and locator.  First-order lines: each coupling of a multiplicity letter splits every
line into n+1 lines (d 1, t 2, q 3, p/quint 4, sext 5, sept/hept 6) with binomial heights, using the reported J values in
the reported order; signals reported without J ('m', ranges, 'br s') stay one line at the reported centre (a range: its
midpoint).
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "references" / "spectral_raw"

SPLIT_N = {"d": 1, "t": 2, "q": 3, "p": 4}
WORD_N = {"quint": 4, "quin": 4, "pent": 4, "sext": 5, "sex": 5, "sept": 6, "hept": 6, "oct": 7}
NO_J = {"s", "br s", "bs", "brs", "br", "m", "br m", "bm", "app s"}
SOLVENTS = {"cdcl3": "CDCl3", "chloroform-d": "CDCl3", "cdcl 3": "CDCl3", "d2o": "D2O", "h2o": "H2O", "cd3od": "CD3OD",
            "dmso-d6": "DMSO-d6", "c6d6": "C6D6", "cd2cl2": "CD2Cl2", "acetone-d6": "acetone-d6"}
UNREPORTED = "unreported"


def norm_solvent(text: str | None) -> str:
    t = re.sub(r"\s+", "", (text or "").strip().rstrip("\\")).lower()
    if not t or t in ("unreported", "unknown"):
        return UNREPORTED
    return SOLVENTS.get(t, (text or "").strip().rstrip("\\"))


def header_of(text: str) -> tuple[float | None, str]:
    """(frequency MHz, solvent) from '1H NMR (400 MHz, CDCl3)' style headers."""
    m = re.search(r"\(\s*([\d.]+)\s*MHz\s*,\s*([^)]+?)\s*\)", text)
    if not m:
        return None, UNREPORTED
    return float(m.group(1)), norm_solvent(m.group(2))


def couplings(mult: str, j_hz: list[float]) -> list[tuple[int, float]] | None:
    """[(n_neighbours, J)] in reported order, or None when the pattern cannot be built from the reported J values."""
    m = mult.strip().lower()
    if m in NO_J or not j_hz and m == "s":
        return []
    if m in WORD_N:
        return [(WORD_N[m], j_hz[0])] if len(j_hz) == 1 else None
    if re.fullmatch(r"[dtqp]+", m) and len(m) == len(j_hz):
        return [(SPLIT_N[c], j) for c, j in zip(m, j_hz)]
    return None


def first_order_lines(coup: list[tuple[int, float]]) -> list[tuple[float, float]]:
    """(offset Hz from the centre, relative height) of a first-order multiplet; heights sum to 1."""
    lines = {0.0: 1.0}
    for n, j in coup:
        new: dict[float, float] = {}
        for off, h in lines.items():
            for k in range(n + 1):
                o = round(off + (k - n / 2.0) * j, 6)
                new[o] = new.get(o, 0.0) + h * math.comb(n, k)
        lines = new
    tot = sum(lines.values())
    return sorted((o, h / tot) for o, h in lines.items())


SIGNAL_1H = re.compile(r"(?P<a>\d+\.\d+)(?:\s*[–\-]\s*(?P<b>\d+\.\d+))?\s*\((?P<body>[^()]*)\)")


def parse_1h(verbatim: str) -> list[dict]:
    """Signals of a '1H NMR (...) d 7.82 (s, 1H), 7.54-7.47 (m, 2H), ...' line (text after the first delta)."""
    body = verbatim.split("δ", 1)[1] if "δ" in verbatim else verbatim
    body = body.replace("[ppm]", " ")
    out = []
    for m in SIGNAL_1H.finditer(body):
        parts = m.group("body")
        mult = parts.split(",")[0].strip()
        jm = re.search(r"J\s*[=:]\s*([\d.]+(?:\s*,\s*[\d.]+)*)\s*Hz", parts)
        j = [float(x) for x in re.findall(r"[\d.]+", jm.group(1))] if jm else []
        nm = re.search(r"(?<![\w.])(\d+(?:\.\d+)?)\s*H\b", parts)
        if not nm:
            continue
        rest = parts[nm.end():].strip(" ,;")
        a = float(m.group("a"))
        b = float(m.group("b")) if m.group("b") else None
        out.append({"shift_ppm": round((a + b) / 2.0, 4) if b is not None else a, "range_ppm": sorted([a, b]) if b is not None else None,
                    "multiplicity": mult, "j_hz": j, "n_h": float(nm.group(1)), "assignment": rest or None, "reported": m.group(0)})
    return out


SIGNAL_13C = re.compile(r"(?<![\w.‐\-])(\d{1,3}\.\d+)(?:\s*\(([^()]*)\))?")


def parse_13c(verbatim: str) -> list[dict]:
    body = verbatim.split("δ", 1)[1] if "δ" in verbatim else verbatim
    body = body.replace("[ppm]", " ")
    out = []
    for m in SIGNAL_13C.finditer(body):
        note = (m.group(2) or "").strip() or None
        nc = re.search(r"(\d+)\s*C\b", note or "")
        out.append({"shift_ppm": float(m.group(1)), "n_c": float(nc.group(1)) if nc else None, "assignment": note, "reported": m.group(0)})
    return out


def spectrum_from_signals(nucleus: str, signals: list[dict], f_mhz: float | None) -> tuple[list[list[float]], list[dict]]:
    """peaks_ppm_intensity (first-order lines at the source field) and HMDB-shaped multiplets."""
    peaks, mults = [], []
    for s in signals:
        if nucleus == "1H":
            coup = couplings(s["multiplicity"], s["j_hz"])
            s["pattern"] = "first_order_from_reported_J" if coup else ("singlet" if coup == [] and s["multiplicity"].lower() in ("s", "br s", "bs", "brs") else "collapsed_no_J")
            lines = first_order_lines(coup) if coup and f_mhz else [(0.0, 1.0)]
            weight = s["n_h"]
        else:
            lines, weight = [(0.0, 1.0)], s.get("n_c") or 1.0
        pl = [[round(s["shift_ppm"] + (o / f_mhz if f_mhz else 0.0), 5), round(h * weight, 6)] for o, h in lines]
        s["lines_offset_hz"] = [[round(o, 4), round(h, 6)] for o, h in lines]
        peaks += pl
        mults.append({"center_ppm": s["shift_ppm"], "integral": weight, "n_lines": len(pl),
                      "range_ppm": s.get("range_ppm") or [pl[0][0], pl[-1][0]]})
    return sorted(peaks), mults


def literature_spectra(sid: str) -> dict[str, list[dict]]:
    path = RAW / sid / "literature_nmr.json"
    if not path.exists():
        return {}
    out: dict[str, list[dict]] = {}
    for r in json.loads(path.read_text(encoding="utf-8"))["records"]:
        nuc = r["nucleus"]
        if r["kind"] == "literature_table":
            f_mhz, solvent = header_of(r["verbatim"])
            signals = parse_1h(r["verbatim"]) if nuc == "1H" else parse_13c(r["verbatim"])
            parsed = "parsed from the verbatim text (literature_nmr.parse_%s)" % ("1h" if nuc == "1H" else "13c")
        else:
            f_mhz, solvent = r.get("frequency_mhz"), norm_solvent(r.get("solvent"))
            signals = [dict(s) for s in r["signals"]]
            for s in signals:
                if not any(re.search(r"(?<![\d.])%s(?![\d])" % re.escape(f), r["verbatim"]) for f in ("%.2f" % s["shift_ppm"], "%g" % s["shift_ppm"])):
                    raise ValueError("%s %s: shift %s not in the cited text" % (sid, r["record_id"], s["shift_ppm"]))
            parsed = "shift checked against the cited text; multiplicity and n_h: %s" % r.get("n_h_rule")
        if not signals:
            raise ValueError("%s %s: no signals parsed" % (sid, r["record_id"]))
        peaks, mults = spectrum_from_signals(nuc, signals, f_mhz)
        out.setdefault(nuc, []).append({
            "source_kind": r["kind"], "source_id": r["record_id"], "hmdb_spectrum_id": None, "instrument": None,
            "frequency": ("%g MHz" % f_mhz) if f_mhz else None, "solvent": solvent, "pH": None,
            "signals": signals, "peaks_ppm_intensity": peaks, "multiplets": mults,
            "source": r["citation"], "url": r["url"], "doi": r.get("doi"), "licence": r["licence"], "locator": r["locator"],
            "verbatim": r["verbatim"], "note": "; ".join(x for x in (r.get("note"), r.get("field_note")) if x) or None,
            "field_independent": all(sg.get("pattern") == "singlet" for sg in signals) if nuc == "1H" else None,
            "accessed": r["accessed"], "evidence": r["evidence"],
            "derivation": "signals %s; peaks_ppm_intensity = first-order lines at the source field from the reported J (derived); "
                          "13C heights: n_c when reported, else 1 (source gives no intensities)" % parsed,
        })
    return out


# ------------------------------------------------------------------------------------------------ nmrshiftdb2 NMReDATA
def _records(text: str) -> list[str]:
    return [r for r in text.split("$$$$") if "NMREDATA" in r]


def _tag(rec: str, name: str) -> str | None:
    m = re.search(r"> <%s>\n(.*?)\n\n" % re.escape(name), rec + "\n\n", re.S)
    return m.group(1) if m else None


def _molfile_atoms(rec: str) -> tuple[list[str], dict[int, list[int]]]:
    lines = rec.strip("\n").split("\n")
    i = next(k for k, l in enumerate(lines) if l.rstrip().endswith("V2000"))
    na, nb = int(lines[i][0:3]), int(lines[i][3:6])
    sym = [lines[i + 1 + k].split()[3] for k in range(na)]
    nbr: dict[int, list[int]] = {k: [] for k in range(1, na + 1)}
    for k in range(nb):
        a, b = int(lines[i + 1 + na + k][0:3]), int(lines[i + 1 + na + k][3:6])
        nbr[a].append(b)
        nbr[b].append(a)
    return sym, nbr


# records checked and left out (the reason is written to nmr.json -> excluded_spectra)
NMRSHIFTDB2_EXCLUDED = {
    ("iodobenzene", "1H"): "nmrshiftdb2 20036225 (CD3OD, 400.13 MHz) assigns 7.32 ppm to the two ortho H and 7.68 ppm to the single para H, so "
                           "n_h from the assignment is 2/2/1 for 7.09/7.32/7.68 ppm; the H ortho to iodine are the most deshielded pair "
                           "(iodobenzene 2:1:2 pattern), so the integrals would be wrong; not used",
}
EXCLUDED: dict[str, list[dict]] = {}


def _pick(specs: list[dict]) -> list[dict]:
    """Per nucleus: the records with a stated solvent; else those citing literature; else the first record."""
    with_solvent = [s for s in specs if s["solvent"] != UNREPORTED]
    if with_solvent:
        return with_solvent
    with_lit = [s for s in specs if "; literature: " in s["source"]]
    return with_lit or specs[:1]


def nmrshiftdb2_spectra(sid: str) -> dict[str, list[dict]]:
    out = _nmrshiftdb2_all(sid)
    EXCLUDED.pop(sid, None)
    picked = {}
    for nuc, specs in out.items():
        if (sid, nuc) in NMRSHIFTDB2_EXCLUDED:
            EXCLUDED.setdefault(sid, []).extend({"source_id": s["source_id"], "nucleus": nuc, "reason": NMRSHIFTDB2_EXCLUDED[(sid, nuc)]} for s in specs)
            continue
        keep = _pick(specs)
        EXCLUDED.setdefault(sid, []).extend({"source_id": s["source_id"], "nucleus": nuc,
                                             "reason": "duplicate nmrshiftdb2 record of the same molecule (kept: records with a stated solvent, else "
                                                       "with a literature citation, else the first)"} for s in specs if s not in keep)
        picked[nuc] = keep
    if not EXCLUDED.get(sid):
        EXCLUDED.pop(sid, None)
    return picked


def _nmrshiftdb2_all(sid: str) -> dict[str, list[dict]]:
    path = RAW / sid / "nmrshiftdb2.nmredata.sd"
    if not path.exists():
        return {}
    meta = json.loads((RAW / sid / "nmrshiftdb2.meta.json").read_text(encoding="utf-8"))
    out: dict[str, list[dict]] = {}
    seen = set()
    for k_rec, rec in enumerate(_records(path.read_text(encoding="utf-8")), 1):
        sym, nbr = _molfile_atoms(rec)
        assign = {}
        for line in (_tag(rec, "NMREDATA_ASSIGNMENT") or "").split("\n"):
            parts = [p.strip() for p in line.rstrip("\\").split(",")]
            if len(parts) >= 3:
                assign[parts[0]] = [int(a) for a in parts[2:] if a.isdigit()]
        solvent = norm_solvent(_tag(rec, "NMREDATA_SOLVENT"))
        lit = (_tag(rec, "AUTHOR_LITERATURE") or "").strip() or None
        dbid = re.search(r"DB_ID=(\d+)", rec)
        for tag in sorted(set(re.findall(r"> <(NMREDATA_1D_(?:1H|13C)(?:#\d+)?)>", rec))):
            nuc = "1H" if "_1H" in tag else "13C"
            body = _tag(rec, tag) or ""
            larmor = re.search(r"Larmor=([\d.]+)", body)
            f = float(larmor.group(1)) if larmor and float(larmor.group(1)) > 0 else None
            signals, labels = [], set()
            for line in body.split("\n"):
                m = re.match(r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(.*)", line.rstrip("\\"))
                if not m:
                    continue
                fields = dict(kv.split("=", 1) for kv in [p.strip() for p in m.group(2).split(",")] if "=" in kv)
                label = fields.get("L")
                if label in labels:
                    continue
                labels.add(label)
                atoms = assign.get(label, [])
                if nuc == "1H":
                    n = sum(1 for a in atoms if sym[a - 1] == "H") or sum(1 for a in atoms for b in nbr[a] if sym[b - 1] == "H")
                    signals.append({"shift_ppm": float(m.group(1)), "range_ppm": None, "multiplicity": fields.get("S") or "unreported",
                                    "j_hz": [], "n_h": float(n), "assignment": "atoms %s" % atoms, "reported": line.rstrip("\\")})
                else:
                    n = sum(1 for a in atoms if sym[a - 1] == "C") or len(atoms) or None
                    signals.append({"shift_ppm": float(m.group(1)), "n_c": float(n) if n else None, "assignment": "atoms %s" % atoms,
                                    "reported": line.rstrip("\\")})
            if not signals:
                continue
            key = (nuc, solvent, tuple(sorted((s["shift_ppm"], s.get("n_h") or s.get("n_c")) for s in signals)))
            if key in seen:
                continue
            seen.add(key)
            f_mhz = (f if nuc == "1H" else f) if f else None
            peaks, mults = spectrum_from_signals(nuc, signals, f_mhz if nuc == "1H" else None)
            out.setdefault(nuc, []).append({
                "source_kind": "nmrshiftdb2", "source_id": "nmrshiftdb2:%s:record%d:%s" % (dbid.group(1) if dbid else meta["molecule_id"], k_rec, tag),
                "hmdb_spectrum_id": None, "instrument": None, "frequency": ("%g MHz" % f) if f else None, "solvent": solvent, "pH": None,
                "signals": signals, "peaks_ppm_intensity": peaks, "multiplets": mults,
                "source": "nmrshiftdb2 molecule %s, %s%s" % (meta["molecule_id"], tag, ("; literature: " + lit) if lit else ""),
                "url": meta["url"], "doi": (re.search(r"Doi=([^\\\n]+)", rec).group(1) if re.search(r"Doi=([^\\\n]+)", rec) else None),
                "licence": meta["licence"], "locator": "%s; record %d of the extract, %s, signals %s" % (meta["source"], k_rec, tag, ", ".join(sorted(labels - {None}))),
                "verbatim": body, "note": None, "accessed": meta["accessed"], "evidence": "measured",
                "derivation": "assigned shifts from the NMReDATA record; n_h / n_c = assigned H / C atoms of the stored structure (derived); "
                              "no multiplicity or J in the record -> one line per signal",
            })
    return out


def extra_spectra(sid: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for part in (literature_spectra(sid), nmrshiftdb2_spectra(sid)):
        for nuc, specs in part.items():
            out.setdefault(nuc, []).extend(specs)
    return out
