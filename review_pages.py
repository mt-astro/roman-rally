"""One PDF page per matched TNS object: cutout, light curve, and TNS dump.

The notebook has already written the stamp and light-curve PNGs. This
script only reads those files, ``transient_matches.csv``, and
``tns/tns_public_objects.csv``. It does not query MAST and it does not
recompute photometry.

A page is one cutout PNG whose object is inside ``--sep`` (default 0.25
arcsec, the same cut the cutout cell uses). The stamp is the closest
catalog match. The light curve, when the PNG exists, is every match
inside that separation, so the plotted epochs are not the stamp visit.
Prompt-catalog Kron magnitudes are autoscaled; a flat host can fill the
panel. Objects with fewer than two Kron points have a stamp and no curve.

Reporter lists and internal names in the dump run long enough to crowd
the page. Each of those fields is clipped. The CSV still has the full text.
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from crossmatch import DEFAULT_CUTOUT_MATCH_ARCSEC, object_summary, read_match_tables

ROOT = Path(__file__).resolve().parent

# Columns the page caption uses. ``name`` is the TNS name without the prefix.
_DUMP_COLUMNS = (
    "name_prefix",
    "name",
    "type",
    "redshift",
    "discoverydate",
    "discoverymag",
    "filter",
    "reporting_group",
    "source_group",
    "internal_names",
    "reporters",
    "Discovery_ADS_bibcode",
    "Class_ADS_bibcodes",
)

_WRAP_WIDTH = 108
_FIELD_CHARS = 280


def _parse_cutout(path):
    """``{tns}_{band}_{visit}_transient.png`` -> name, band, visit.

    TNS names in this list have no underscore. The visit id is the last
    field, so a name is whatever remains in front of the band.
    """
    stem = path.stem
    if not stem.endswith("_transient"):
        return None
    parts = stem[: -len("_transient")].rsplit("_", 2)
    if len(parts) != 3 or not parts[0]:
        return None
    return parts


def _text(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except TypeError:
        pass
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "<na>"}:
        return ""
    return text


def _number(value, spec) -> str:
    text = _text(value)
    if not text:
        return ""
    try:
        return format(float(text), spec)
    except ValueError:
        return text


def _flag(value) -> str:
    text = _text(value)
    if not text:
        return ""
    try:
        number = float(text)
    except ValueError:
        return text
    if number == int(number):
        return str(int(number))
    return text


def _clip(text, limit=_FIELD_CHARS) -> str:
    text = " ".join(_text(text).split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _field(label, text) -> str:
    body = _clip(text)
    if not body:
        return f"{label}:"
    return textwrap.fill(
        f"{label}: {body}",
        width=_WRAP_WIDTH,
        subsequent_indent=" " * (len(label) + 2),
    )


def _pick(primary, fallback) -> str:
    text = _text(primary)
    return text if text else _text(fallback)


def _load_dump(path) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=list(_DUMP_COLUMNS), low_memory=False, encoding="utf-8-sig")
    frame = frame.rename(columns={"name": "tns_name", "filter": "discovery_filter"})
    frame["tns_name"] = frame["tns_name"].astype(str)
    return frame.drop_duplicates("tns_name", keep="first").set_index("tns_name")


def _pages(products, dump, sep_arcsec, require_lightcurve):
    """One record per cutout PNG that the object summary marks as a match."""
    products = Path(products)
    transient_matches, _host = read_match_tables(products)
    summary = object_summary(transient_matches, max_sep_arcsec=sep_arcsec)
    if len(summary) == 0 or "cutout" not in summary.columns:
        summary = summary.iloc[0:0]
    else:
        summary = summary.loc[summary["cutout"]].drop_duplicates("tns_name", keep="first")
    summary = summary.set_index("tns_name") if len(summary) else summary

    cut_dir = products / "cutouts"
    lc_dir = products / "lightcurves"
    records = []
    skipped = []
    if cut_dir.is_dir():
        paths = sorted(cut_dir.glob("*_transient.png"))
    else:
        paths = []
    for path in paths:
        parsed = _parse_cutout(path)
        if parsed is None:
            skipped.append(path.name)
            continue
        name, band, visit = parsed
        if len(summary) == 0 or name not in summary.index:
            skipped.append(path.name)
            continue
        row = summary.loc[name]
        meta = dump.loc[name] if name in dump.index else None
        lightcurve = lc_dir / f"{name}.png"
        kind = _pick(None if meta is None else meta.get("type"), row.get("type"))
        records.append(
            {
                "tns_name": name,
                "type": kind,
                "band": band,
                "visit_id": visit,
                "cutout": path,
                "lightcurve": lightcurve if lightcurve.is_file() else None,
                "summary": row,
                "dump": meta,
            }
        )
    records.sort(key=lambda rec: (rec["type"] == "", rec["type"], rec["tns_name"]))
    if require_lightcurve:
        records = [rec for rec in records if rec["lightcurve"] is not None]
    return records, skipped


def _caption(rec, sep_arcsec) -> str:
    meta = rec["dump"]
    row = rec["summary"]

    def dump_get(column):
        if meta is None:
            return ""
        return meta.get(column)

    prefix = _text(dump_get("name_prefix"))
    title = f"{prefix} {rec['tns_name']}".strip()
    redshift = _number(_pick(dump_get("redshift"), row.get("redshift")), ".4f")
    mag = _number(_pick(dump_get("discoverymag"), row.get("discoverymag")), ".2f")
    disc_filter = _pick(dump_get("discovery_filter"), row.get("discovery_filter"))
    mag_text = " ".join(part for part in (f"mag {mag}" if mag else "", disc_filter) if part)
    groups = " / ".join(
        part
        for part in (_text(dump_get("reporting_group")), _text(dump_get("source_group")))
        if part
    )
    discovered = "   ".join(
        part for part in (_text(dump_get("discoverydate")), mag_text, groups) if part
    )
    sep = _number(row.get("best_sep_arcsec"), ".3f")
    kron = _number(row.get("kron_abmag"), ".2f")
    summary_visit = _text(row.get("visit_id"))
    head = f"{title}   {rec['type'] or 'untyped'}"
    if redshift:
        head += f"   z={redshift}"
    lines = [
        head,
        _field("discovered", discovered),
        _field("internal", dump_get("internal_names")),
        _field("reporters", dump_get("reporters")),
        _field(
            "ADS",
            " ".join(
                part
                for part in (
                    f"discovery {_text(dump_get('Discovery_ADS_bibcode'))}".rstrip()
                    if _text(dump_get("Discovery_ADS_bibcode"))
                    else "",
                    f"class {_text(dump_get('Class_ADS_bibcodes'))}".rstrip()
                    if _text(dump_get("Class_ADS_bibcodes"))
                    else "",
                )
                if part
            ),
        ),
        (
            f"Roman {rec['band']}  {_text(row.get('dataset'))}  visit {rec['visit_id']}   "
            f"sep {sep} arcsec   Kron {kron}   extended {_flag(row.get('is_extended'))}"
        ),
        (
            f"matched visits {_flag(row.get('n_matched'))}   "
            f"within {sep_arcsec:g} arcsec {_flag(row.get('n_within'))}"
            + (f"   summary visit {summary_visit}" if summary_visit and summary_visit != rec["visit_id"] else "")
        ),
    ]
    return "\n".join(lines)


def _draw(pdf, rec, sep_arcsec):
    fig = plt.figure(figsize=(11, 8.5))
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[4.0, 1.8],
        left=0.02,
        right=0.98,
        top=0.98,
        bottom=0.02,
        hspace=0.05,
        wspace=0.04,
    )
    panels = (
        (fig.add_subplot(grid[0, 0]), rec["cutout"]),
        (fig.add_subplot(grid[0, 1]), rec["lightcurve"]),
    )
    for ax, image in panels:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if image is None:
            ax.text(
                0.5,
                0.5,
                "no light curve\n(fewer than 2 Kron points)",
                ha="center",
                va="center",
                fontsize=12,
                transform=ax.transAxes,
            )
            continue
        ax.imshow(plt.imread(image))
        ax.set_anchor("C")
    tax = fig.add_subplot(grid[1, :])
    tax.axis("off")
    tax.text(
        0.0,
        1.0,
        _caption(rec, sep_arcsec),
        va="top",
        ha="left",
        family="monospace",
        fontsize=8,
        transform=tax.transAxes,
    )
    pdf.savefig(fig)
    plt.close(fig)


def write_review_pages(
    products,
    tns_path,
    output,
    sep_arcsec=DEFAULT_CUTOUT_MATCH_ARCSEC,
    require_lightcurve=False,
    limit=None,
) -> Path | None:
    """Write ``output``. Returns the path, or None when nothing was selected."""
    products = Path(products)
    output = Path(output)
    dump = _load_dump(tns_path)
    records, skipped = _pages(products, dump, sep_arcsec, require_lightcurve)
    n_lc = sum(rec["lightcurve"] is not None for rec in records)
    print(
        f"review pages: {len(records)} objects, {n_lc} with a light curve, "
        f"{len(skipped)} cutouts not on a matched object",
        flush=True,
    )
    if limit is not None:
        records = records[: int(limit)]
        print(f"review pages: limited to {len(records)}", flush=True)
    if not records:
        print("review pages: nothing to write", flush=True)
        return None
    output.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(output) as pdf:
        for index, rec in enumerate(records, start=1):
            _draw(pdf, rec, sep_arcsec)
            if index == 1 or index % 50 == 0 or index == len(records):
                print(f"review pages: {index}/{len(records)} {rec['tns_name']}", flush=True)
    print(f"review pages: wrote {output}", flush=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--products", type=Path, default=ROOT / "products" / "tns")
    parser.add_argument("--tns", type=Path, default=ROOT / "tns" / "tns_public_objects.csv")
    parser.add_argument("--output", type=Path, default=None, help="default: {products}/matched_pages.pdf")
    parser.add_argument("--sep", type=float, default=DEFAULT_CUTOUT_MATCH_ARCSEC)
    parser.add_argument(
        "--require-lightcurve",
        action="store_true",
        help="drop objects that have a stamp but fewer than two Kron points",
    )
    parser.add_argument("--limit", type=int, default=None, help="stop after this many pages")
    args = parser.parse_args(argv)
    output = args.output
    if output is None:
        output = args.products / "matched_pages.pdf"
    write_review_pages(
        args.products,
        args.tns,
        output,
        sep_arcsec=args.sep,
        require_lightcurve=args.require_lightcurve,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
