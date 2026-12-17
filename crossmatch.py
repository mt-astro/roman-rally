"""TNS positions against Roman commissioning imaging.

The footprint step uses numpy and pandas only. MAST queries, L4 catalog
streaming, and cutouts run on the Roman Research Nexus, where astroquery's
Roman client and astrocut are installed. Those imports happen inside the
functions that need them so this file can be imported locally.

Each MAST query is one visit. Each occupied skycell catalog is streamed and
discarded before the next file is opened. Prompt skycell names look like
``r01087_p_v01001001001001_274p42x3y4_f146``. The 19-digit ``visit_id`` is
program (5 digits) plus subset (14 digits), so the wildcard is
``r{visit_id[:5]}_p_v{visit_id[5:]}_*``.

SCAT DR1 still loads, including its host columns. This pass matches the
transient coordinate only.
"""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd


# Coarse prefilter only. A WFI corner can sit farther than 0.25 deg from the
# visit center (the focal-plane half-diagonal is about 0.43 deg). s_region
# is the real footprint test and runs before any catalog or coadd is opened.
DEFAULT_MAX_SEP_DEG = 0.25
TNS_MAX_SEP_DEG = 0.45
DEFAULT_MAX_SOURCES = 5
DEFAULT_DATASETS = ("E",)
DEFAULT_MATCH_RADIUS_ARCSEC = 1.0
DEFAULT_CUTOUT_ARCSEC = 15.0
# One stamp per object: the closest catalog match at or below this
# separation. Pass None to cut every in-footprint row, including non-detections.
DEFAULT_CUTOUT_MATCH_ARCSEC = 0.25

# Nominal WFI scale. Used to place a 0.4 arcsec aperture on a cutout,
# not to calibrate fluxes. Lite cutouts do not carry a zeropoint, so the
# aperture sum stays in image units. The sky annulus is still subtracted:
# it is the local background for that sum and for the 5-sigma limit.
NOMINAL_PIXEL_SCALE_ARCSEC = 0.11
APERTURE_RADIUS_ARCSEC = 0.4
# The old 2.4–2.8 arcsec ring was about four pixels wide and hugged the
# source. 3.5–6.5 arcsec is a real background sample and still fits in a
# 15 arcsec stamp (half-width 7.5).
ANNULUS_ARCSEC = (3.5, 6.5)

# MAST mission cone searches reject radii above this.
MAST_MAX_RADIUS_ARCMIN = 30.0

# Cap on a visit-level fileSetName query. A result this long may be truncated.
VISIT_QUERY_LIMIT = 500

IMAGING_EXPOSURE = "WFI_IMAGE"

_SCAT_COLUMNS = (
    "tns_name",
    "ra",
    "dec",
    "sptype",
    "subtype",
    "host_name",
    "tentative_host",
    "host_ra",
    "host_dec",
    "host_sep_arcsec",
)

# Copied onto a candidate row only when the source table actually has them.
# Host columns are not invented for TNS.
_SOURCE_COPY = _SCAT_COLUMNS + (
    "type",
    "redshift",
    "discoverydate",
    "discoverymag",
    "discovery_filter",
)

_PHOT_COLUMNS = (
    "kron_abmag",
    "kron_abmag_err",
    "psf_flux",
    "psf_flux_err",
    "aper04_flux",
    "aper04_flux_err",
    "is_extended",
    "phot_columns",
    "limit_value",
    "limit_unit",
    "cutout_flux",
    "cutout_png",
)

TRANSIENT_COLUMNS = (
    "tns_name",
    "sptype",
    "subtype",
    "type",
    "redshift",
    "discoverydate",
    "discoverymag",
    "discovery_filter",
    "ra",
    "dec",
    "dataset",
    "visit_id",
    "filters",
    "sep_deg",
    "fileset",
    "catalog_file",
    "optical_element",
    "matched",
    "match_sep_arcsec",
    *_PHOT_COLUMNS,
    "note",
)

HOST_COLUMNS = (
    "tns_name",
    "host_name",
    "tentative_host",
    "host_ra",
    "host_dec",
    "host_sep_arcsec",
    "dataset",
    "visit_id",
    "fileset",
    "catalog_file",
    "optical_element",
    "matched",
    "match_sep_arcsec",
    *_PHOT_COLUMNS,
    "note",
)

# One row per TNS name, built from the visit-level match table.
_OBJECT_ID_COLUMNS = (
    "ra",
    "dec",
    "type",
    "redshift",
    "discoverymag",
    "discovery_filter",
)
_OBJECT_MATCH_COLUMNS = (
    "visit_id",
    "dataset",
    "optical_element",
    "kron_abmag",
    "psf_flux",
    "aper04_flux",
    "is_extended",
)
_OBJECT_SUMMARY_COLUMNS = (
    "tns_name",
    *_OBJECT_ID_COLUMNS,
    "n_rows",
    "n_footprint",
    "n_matched",
    "best_sep_arcsec",
    "n_within",
    "cutout",
    *_OBJECT_MATCH_COLUMNS,
)

# A missing newline glues the previous note onto the next TNS name.
_GLUED_TNS_NAME = re.compile(r"^(?P<note>.*?)(?P<name>(?:AT|SN)?20\d{2}[A-Za-z0-9]+)$")


def load_scat(path) -> pd.DataFrame:
    """Read a SCAT DR1 source table.

    The v2.0.0 file starts with a ``# scat_dr1 v2.0.0`` comment line.
    Host coordinates are already associated; this module does not assign
    a new host.
    """
    frame = pd.read_csv(path, comment="#")
    for column in ("ra", "dec", "host_ra", "host_dec", "host_sep_arcsec"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "tns_name" in frame.columns:
        frame["tns_name"] = frame["tns_name"].astype(str)
    return frame


def _text_series(series) -> pd.Series:
    """String column with missing values as empty text, not the word ``nan``."""
    text = series.where(series.notna(), "")
    text = text.astype(str).str.strip()
    return text.replace({"": "", "nan": "", "None": "", "NaT": "", "<NA>": ""})


def load_tns(path) -> pd.DataFrame:
    """Read the trimmed public TNS object list.

    ``tns_list_trim.csv`` has the same objects as ``tns_public_objects.csv``.
    ``name`` becomes ``tns_name``, ``declination`` becomes ``dec``, and the
    discovery band is ``discovery_filter`` so it does not collide with a
    visit's ``filters`` column. One non-numeric coordinate is dropped by
    later finite checks. Host columns are not added.
    """
    frame = pd.read_csv(path, low_memory=False)
    rename = {}
    if "name" in frame.columns and "tns_name" not in frame.columns:
        rename["name"] = "tns_name"
    if "declination" in frame.columns and "dec" not in frame.columns:
        rename["declination"] = "dec"
    if "filter" in frame.columns and "discovery_filter" not in frame.columns:
        rename["filter"] = "discovery_filter"
    if rename:
        frame = frame.rename(columns=rename)
    for column in ("ra", "dec", "redshift", "discoverymag"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "tns_name" in frame.columns:
        frame["tns_name"] = frame["tns_name"].astype(str)
    if "discoverydate" in frame.columns:
        frame["discoverydate"] = _text_series(frame["discoverydate"])
    if "type" in frame.columns:
        frame["type"] = _text_series(frame["type"])
        if "sptype" not in frame.columns:
            frame["sptype"] = frame["type"]
    if "discovery_filter" in frame.columns:
        frame["discovery_filter"] = _text_series(frame["discovery_filter"])
    keep = [column for column in _SOURCE_COPY if column in frame.columns]
    return frame.loc[:, keep].reset_index(drop=True)


def visit_id_str(value) -> str:
    """Return a 19-digit visit id.

    The visit-list CSVs are zero-padded. Reading ``visit_id`` as an integer
    drops the leading zero, and ``r0`` plus that integer is not a reliable
    fileSetName. Callers should pass the original text.
    """
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if text.isdigit() and len(text) == 18:
        text = "0" + text
    return text


def load_visits(directory) -> pd.DataFrame:
    """Load commissioning visit lists A–R.

    ``visits_A (1).csv`` is a duplicate download and is skipped.
    ``visit_id`` stays a zero-padded string.
    """
    frames = []
    for path in sorted(Path(directory).glob("visits_*.csv")):
        if "(1)" in path.name:
            continue
        frame = pd.read_csv(path, dtype={"visit_id": str})
        frame["visit_id"] = frame["visit_id"].map(visit_id_str)
        frame["dataset"] = path.stem.split("_")[-1]
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"no visit lists in {directory}")
    visits = pd.concat(frames, ignore_index=True)
    for column in ("wfi_cen_ra", "wfi_cen_dec", "pa_v3"):
        if column in visits.columns:
            visits[column] = pd.to_numeric(visits[column], errors="coerce")
    return visits


def separation_deg(ra1, dec1, ra2, dec2):
    """Great-circle separation in degrees. Inputs are degrees and broadcast."""
    ra1 = np.deg2rad(np.asarray(ra1, dtype=float))
    dec1 = np.deg2rad(np.asarray(dec1, dtype=float))
    ra2 = np.deg2rad(np.asarray(ra2, dtype=float))
    dec2 = np.deg2rad(np.asarray(dec2, dtype=float))
    dra = ra2 - ra1
    a = (
        np.sin((dec2 - dec1) / 2.0) ** 2
        + np.cos(dec1) * np.cos(dec2) * np.sin(dra / 2.0) ** 2
    )
    return np.rad2deg(2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def _empty_frame(columns) -> pd.DataFrame:
    return pd.DataFrame(columns=list(columns))


_VISIT_COLUMNS = [
    "dataset",
    "visit_id",
    "filters",
    "start_utc",
    "sep_deg",
    "wfi_cen_ra",
    "wfi_cen_dec",
]


def _candidate_columns(sources) -> list:
    copied = [column for column in _SOURCE_COPY if column in getattr(sources, "columns", [])]
    if "tns_name" not in copied:
        copied = ["tns_name", "ra", "dec"] + copied
    return copied + list(_VISIT_COLUMNS)


def candidate_sources(
    sources,
    visits,
    max_sep_deg=DEFAULT_MAX_SEP_DEG,
    datasets=DEFAULT_DATASETS,
    max_sources=DEFAULT_MAX_SOURCES,
    exposure_type=IMAGING_EXPOSURE,
    nearest_only=True,
) -> pd.DataFrame:
    """Imaging visits within ``max_sep_deg`` of each source.

    ``sources`` is a SCAT or TNS table with ``ra``, ``dec``, and
    ``tns_name``. ``datasets`` is a letter or a sequence of letters
    (default ``E``). ``None`` keeps every letter. ``nearest_only`` keeps
    the single closest visit; otherwise every imaging visit inside the
    radius is a row. ``max_sources`` trims rows after the separation cut.
    ``None`` keeps every row.

    Sources are sorted by declination. Each visit searches only the band
    ``dec ± max_sep_deg``, then runs a haversine on that slice. A source
    outside the band cannot lie inside the radius, so the full
    source-by-visit block is never allocated. Host columns are copied
    when present and are not created when they are absent.
    """
    columns = _candidate_columns(sources)
    if isinstance(datasets, str):
        datasets = (datasets,)

    imaging = visits.loc[visits["exposure_type"] == exposure_type].copy()
    if datasets is not None:
        imaging = imaging.loc[imaging["dataset"].isin(list(datasets))]
    imaging = imaging.sort_values(["dataset", "visit_id"]).reset_index(drop=True)
    if imaging.empty:
        return _empty_frame(columns)

    usable = sources.loc[np.isfinite(sources["ra"]) & np.isfinite(sources["dec"])].reset_index(drop=True)
    if usable.empty:
        return _empty_frame(columns)
    usable = usable.sort_values("dec", kind="mergesort").reset_index(drop=True)
    source_columns = [column for column in _SOURCE_COPY if column in usable.columns]

    visit_ra = imaging["wfi_cen_ra"].to_numpy(dtype=float)
    visit_dec = imaging["wfi_cen_dec"].to_numpy(dtype=float)
    src_ra = usable["ra"].to_numpy(dtype=float)
    src_dec = usable["dec"].to_numpy(dtype=float)
    radius = float(max_sep_deg)

    if nearest_only:
        best_sep = np.full(len(usable), np.inf)
        best_visit = np.full(len(usable), -1, dtype=int)
        for visit_i in range(len(imaging)):
            lo = int(np.searchsorted(src_dec, visit_dec[visit_i] - radius, side="left"))
            hi = int(np.searchsorted(src_dec, visit_dec[visit_i] + radius, side="right"))
            if hi <= lo:
                continue
            sep = separation_deg(src_ra[lo:hi], src_dec[lo:hi], visit_ra[visit_i], visit_dec[visit_i])
            closer = np.flatnonzero(sep < best_sep[lo:hi])
            if closer.size == 0:
                continue
            best_sep[lo + closer] = sep[closer]
            best_visit[lo + closer] = visit_i
        keep = np.flatnonzero((best_visit >= 0) & (best_sep <= radius))
        if keep.size == 0:
            return _empty_frame(columns)
        src_index = keep
        visit_index = best_visit[keep]
        separations = best_sep[keep]
    else:
        src_parts = []
        visit_parts = []
        sep_parts = []
        for visit_i in range(len(imaging)):
            lo = int(np.searchsorted(src_dec, visit_dec[visit_i] - radius, side="left"))
            hi = int(np.searchsorted(src_dec, visit_dec[visit_i] + radius, side="right"))
            if hi <= lo:
                continue
            sep = separation_deg(src_ra[lo:hi], src_dec[lo:hi], visit_ra[visit_i], visit_dec[visit_i])
            hit = np.flatnonzero(sep <= radius)
            if hit.size == 0:
                continue
            src_parts.append(lo + hit)
            visit_parts.append(np.full(hit.size, visit_i, dtype=int))
            sep_parts.append(sep[hit])
        if not src_parts:
            return _empty_frame(columns)
        src_index = np.concatenate(src_parts)
        visit_index = np.concatenate(visit_parts)
        separations = np.concatenate(sep_parts)

    out = usable.iloc[src_index].loc[:, source_columns].reset_index(drop=True)
    picked = imaging.iloc[visit_index].reset_index(drop=True)
    out["dataset"] = picked["dataset"].to_numpy()
    out["visit_id"] = picked["visit_id"].map(visit_id_str).to_numpy()
    out["filters"] = picked["filters"].to_numpy()
    out["start_utc"] = picked["start_utc"].to_numpy()
    out["sep_deg"] = np.asarray(separations, dtype=float)
    out["wfi_cen_ra"] = picked["wfi_cen_ra"].to_numpy(dtype=float)
    out["wfi_cen_dec"] = picked["wfi_cen_dec"].to_numpy(dtype=float)
    out = out.sort_values(["sep_deg", "tns_name", "visit_id"], kind="mergesort").reset_index(drop=True)
    if max_sources is not None:
        out = out.iloc[: int(max_sources)].reset_index(drop=True)
    return out


def skycell_fileset_pattern(visit_id) -> str:
    """Prompt L3/L4 fileSetName wildcard for one visit.

    Example: visit ``0108701001001001001`` -> ``r01087_p_v01001001001001_*``.
    """
    text = visit_id_str(visit_id)
    if not text.isdigit() or len(text) != 19:
        raise ValueError(f"visit_id must be 19 digits, got {visit_id!r}")
    return f"r{text[:5]}_p_v{text[5:]}_*"


def filter_name(filters):
    """``F146×2`` -> ``F146``. Prism and grism visits are returned too."""
    match = re.search(r"(F\d{3}|PRISM|GRISM)", str(filters), flags=re.IGNORECASE)
    if match is None:
        return None
    return match.group(1).upper()


def _unwrap_ra(ra, origin):
    ra = np.asarray(ra, dtype=float)
    origin = float(origin)
    return origin + (ra - origin + 180.0) % 360.0 - 180.0


def polygon_vertices(s_region):
    """STC-S footprint as an (N, 2) array of RA, Dec degrees, or None."""
    if s_region is None:
        return None
    text = str(s_region).strip()
    if text.lower() in {"", "nan", "none", "--", "masked"}:
        return None
    numbers = re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", text)
    if len(numbers) < 6 or len(numbers) % 2:
        return None
    values = np.asarray(numbers, dtype=float)
    return np.column_stack([values[0::2], values[1::2]])


def _point_in_polygon(x, y, xs, ys) -> bool:
    """Even-odd test. ``x``/``y`` are already in a local tangent plane."""
    inside = False
    j = len(xs) - 1
    for i in range(len(xs)):
        yi, yj = ys[i], ys[j]
        xi, xj = xs[i], xs[j]
        crosses = (yi > y) != (yj > y)
        if crosses and (yj != yi):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def footprint_contains(ra, dec, vertices) -> bool:
    """True if (ra, dec) in degrees lies inside a small footprint polygon.

    Vertices are projected onto a tangent plane about the polygon. That is
    appropriate for one skycell, not for a hemisphere-sized region.
    """
    origin = _unwrap_ra(vertices[:, 0], vertices[0, 0]).mean()
    dra = _unwrap_ra(vertices[:, 0], origin) - origin
    dec0 = float(np.mean(vertices[:, 1]))
    xs = dra * np.cos(np.deg2rad(dec0))
    ys = vertices[:, 1] - dec0
    px = (_unwrap_ra(ra, origin) - origin) * np.cos(np.deg2rad(dec0))
    py = float(dec) - dec0
    return _point_in_polygon(float(px), float(py), xs, ys)


def _polygon_area(vertices) -> float:
    origin = _unwrap_ra(vertices[:, 0], vertices[0, 0]).mean()
    dra = _unwrap_ra(vertices[:, 0], origin) - origin
    dec0 = float(np.mean(vertices[:, 1]))
    xs = dra * np.cos(np.deg2rad(dec0))
    ys = vertices[:, 1] - dec0
    return float(0.5 * np.abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))


def _colnames(table):
    if hasattr(table, "colnames"):
        return list(table.colnames)
    return list(getattr(table, "columns", []))


def _cell(row, name):
    names = _colnames(row) if hasattr(row, "colnames") else None
    if names is not None and name not in names:
        try:
            if name not in row.colnames:
                return None
        except Exception:
            return None
    try:
        value = row[name]
    except Exception:
        return None
    try:
        if np.ma.is_masked(value):
            return None
    except Exception:
        pass
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return value


def _query_criteria(missions, **kwargs):
    """Call ``query_criteria``, dropping ``select_cols`` once if it is rejected.

    Column sets differ slightly between the Nexus astroquery build and the
    public client. ``s_region`` is what the footprint test needs; the default
    column set on Nexus already includes it.
    """
    try:
        return missions.query_criteria(**kwargs)
    except Exception as exc:
        if "select_cols" not in kwargs:
            raise
        message = str(exc).lower()
        if "column" not in message and "select" not in message and "field" not in message:
            raise
        kwargs = dict(kwargs)
        kwargs.pop("select_cols", None)
        return missions.query_criteria(**kwargs)


def _mast_radius():
    import astropy.units as u

    return MAST_MAX_RADIUS_ARCMIN * u.arcmin


def _skycoord(ra, dec):
    from astropy.coordinates import SkyCoord

    return SkyCoord(ra=float(ra) * u_deg(), dec=float(dec) * u_deg(), frame="icrs")


def u_deg():
    import astropy.units as u

    return u.deg


_SELECT_COLS = [
    "visit_id",
    "optical_element",
    "exposure_type",
    "detector",
    "productLevel",
    "s_region",
    "fileSetName",
]


def query_skycell_datasets(missions, visit_id, ra, dec):
    """Datasets for one visit near one coordinate.

    The cone radius is the MAST maximum, 30 arcmin. A skycell center can
    sit that far from a source that is still on the skycell. Rows are
    filtered with ``s_region`` afterwards.

    ``visit_id`` is included when the service accepts it. Prompt skycell
    rows are not always tagged with it, so an empty result is retried
    with the fileSetName wildcard alone, then without the cone.
    """
    pattern = skycell_fileset_pattern(visit_id)
    coord = _skycoord(ra, dec)
    radius = _mast_radius()
    queries = (
        {"visit_id": visit_id_str(visit_id), "fileSetName": pattern, "coordinates": coord, "radius": radius},
        {"fileSetName": pattern, "coordinates": coord, "radius": radius},
        {"fileSetName": pattern, "limit": VISIT_QUERY_LIMIT},
    )
    last_error = None
    for extra in queries:
        try:
            table = _query_criteria(missions, select_cols=list(_SELECT_COLS), **extra)
        except Exception as exc:
            last_error = exc
            continue
        if table is not None and len(table) > 0:
            return table, pattern, None
    if last_error is not None:
        return None, pattern, f"{type(last_error).__name__}: {last_error}"
    return None, pattern, f"no skycell dataset for {pattern}"


def choose_skycell(datasets, ra, dec, filters):
    """Pick one fileSetName whose footprint contains the coordinate.

    Returns ``(file_set_name, one_row_table, note)``. Prefer the visit
    filter (``F146`` in ``F146×2``) and, among overlaps, the smallest polygon.
    """
    if datasets is None or len(datasets) == 0:
        return None, None, "no skycell dataset"

    band = filter_name(filters)
    parsed = []
    unparsed = []
    names = _colnames(datasets)
    has_region = "s_region" in names
    for index in range(len(datasets)):
        row = datasets[index]
        vertices = polygon_vertices(_cell(row, "s_region")) if has_region else None
        if vertices is None:
            unparsed.append(index)
        else:
            parsed.append(index)

    if parsed:
        containing = [
            index
            for index in parsed
            if footprint_contains(ra, dec, polygon_vertices(_cell(datasets[index], "s_region")))
        ]
        if not containing:
            return None, None, f"coordinate is outside s_region ({len(datasets)} datasets)"
        pool = containing
        footprint_note = ""
    else:
        pool = unparsed
        footprint_note = "s_region unavailable; cone-search dataset kept"

    def sort_key(index):
        row = datasets[index]
        fileset = str(_cell(row, "fileSetName") or "")
        optical = str(_cell(row, "optical_element") or "")
        band_miss = 1
        if band is not None:
            token = band.lower()
            band_miss = 0 if (token in fileset.lower() or token in optical.lower()) else 1
        vertices = polygon_vertices(_cell(row, "s_region")) if has_region else None
        area = _polygon_area(vertices) if vertices is not None else np.inf
        return (band_miss, area, fileset)

    # If the filter token misses every row, still take the smallest footprint.
    chosen = min(pool, key=sort_key)
    fileset = str(_cell(datasets[chosen], "fileSetName"))
    one = datasets[chosen : chosen + 1]
    return fileset, one, footprint_note


def _keep_catalog_column(name) -> bool:
    low = str(name).lower()
    if low in {"ra", "dec", "label"}:
        return True
    return low.startswith(("is_extended", "kron", "psf", "aper04"))


def _as_dataframe(product) -> pd.DataFrame:
    if isinstance(product, pd.DataFrame):
        return product
    if hasattr(product, "to_pandas"):
        return product.to_pandas()
    if isinstance(product, (str, Path)):
        return pd.read_parquet(product)
    return pd.DataFrame(product)


def load_catalog_columns(missions, filename) -> pd.DataFrame:
    """Stream one catalog and drop every column the match does not use.

    ``MastMissions.get_product`` materializes the full parquet (a single
    detector catalog in the tutorials has ~1e5 rows). Subset immediately
    and do not concatenate catalogs.
    """
    product = missions.get_product(filename)
    frame = _as_dataframe(product)
    columns = [column for column in frame.columns if _keep_catalog_column(column)]
    slim = frame.loc[:, columns].copy()
    del frame, product
    return slim


def _product_filename(missions, dataset_table, suffix, band=None):
    products = missions.get_product_list(dataset_table)
    filtered = missions.filter_products(products, file_suffix=suffix)
    if filtered is None or len(filtered) == 0:
        if "filename" not in _colnames(products):
            return None
        names = [str(_cell(products[i], "filename") or "") for i in range(len(products))]
        keep = [
            i
            for i, name in enumerate(names)
            if name.endswith(suffix + ".parquet") or name.endswith(suffix + ".asdf") or f"_{suffix[1:]}" in name
        ]
        if not keep:
            return None
        filtered = products[keep]
    filenames = [str(_cell(filtered[i], "filename") or "") for i in range(len(filtered))]
    if band:
        token = band.lower()
        banded = [name for name in filenames if token in name.lower()]
        if banded:
            filenames = banded
    return filenames[0] if filenames else None


def pick_column(columns, includes, band=None, excludes=()):
    """Shortest column whose name contains every token in ``includes``.

    PSF-matched columns (``f146m``) and ``forced_`` measurements are skipped
    when an unforced, unmatched column exists. ``band`` (for example
    ``F146``) breaks ties when the catalog is multi-band.
    """
    hits = []
    for column in columns:
        low = str(column).lower()
        if any(token not in low for token in includes):
            continue
        if any(token in low for token in excludes):
            continue
        if re.search(r"f\d{3}m", low):
            continue
        hits.append(column)
    if not hits:
        return None
    if band:
        token = band.lower()
        banded = [column for column in hits if token in str(column).lower()]
        if banded:
            hits = banded
    unforced = [column for column in hits if not str(column).lower().startswith("forced")]
    if unforced:
        hits = unforced
    hits.sort(key=lambda column: (len(str(column)), str(column)))
    return hits[0]


def _scalar(value):
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    try:
        if pd.isna(value):
            return np.nan
    except Exception:
        pass
    return value


def photometry_fields(row, band=None) -> dict:
    """Kron AB mag, PSF flux, and aper04 flux from one catalog row.

    Missing columns stay NaN. ``phot_columns`` records the names that were
    used so a first Nexus run can show whether the file was banded
    (``aper04_f146_flux``) or not (``aper04_flux``).
    """
    empty = {
        "kron_abmag": np.nan,
        "kron_abmag_err": np.nan,
        "psf_flux": np.nan,
        "psf_flux_err": np.nan,
        "aper04_flux": np.nan,
        "aper04_flux_err": np.nan,
        "is_extended": np.nan,
        "phot_columns": "",
    }
    if row is None:
        return empty
    columns = list(row.index)
    specs = (
        ("kron_abmag", ("kron", "abmag"), ("err",)),
        ("kron_abmag_err", ("kron", "abmag", "err"), ()),
        ("psf_flux", ("psf", "flux"), ("err", "flag", "gof")),
        ("psf_flux_err", ("psf", "flux", "err"), ("flag", "gof")),
        ("aper04_flux", ("aper04", "flux"), ("err",)),
        ("aper04_flux_err", ("aper04", "flux", "err"), ()),
    )
    used = []
    for key, includes, excludes in specs:
        column = pick_column(columns, includes, band=band, excludes=excludes)
        used.append(f"{key}={column or 'missing'}")
        if column is None:
            continue
        empty[key] = _scalar(row[column])
    extended = [
        column for column in columns if str(column).lower().startswith("is_extended")
    ]
    if band and extended:
        token = band.lower()
        banded = [column for column in extended if token in str(column).lower()]
        if banded:
            extended = banded
    if extended:
        column = sorted(extended, key=lambda name: len(str(name)))[0]
        empty["is_extended"] = _scalar(row[column])
        used.append(f"is_extended={column}")
    empty["phot_columns"] = ", ".join(used)
    return empty


def nearest_catalog_row(catalog, ra, dec, radius_arcsec):
    """Nearest catalog row within ``radius_arcsec``, or ``(None, nan)``."""
    if catalog is None or len(catalog) == 0 or not np.isfinite(ra) or not np.isfinite(dec):
        return None, np.nan
    ra_name = pick_column(catalog.columns, ("ra",), excludes=("err", "psf", "centroid", "win"))
    dec_name = pick_column(catalog.columns, ("dec",), excludes=("err", "psf", "centroid", "win"))
    # pick_column requires every token. "ra" as a single token matches "ra"
    # but also "ra_centroid" unless excluded. Exact names win by shortest length.
    if ra_name is None or dec_name is None:
        raise RuntimeError("catalog has no ra/dec column")
    sep = separation_deg(ra, dec, catalog[ra_name].to_numpy(dtype=float), catalog[dec_name].to_numpy(dtype=float))
    sep_arcsec = sep * 3600.0
    sep_arcsec = np.where(np.isfinite(sep_arcsec), sep_arcsec, np.inf)
    index = int(np.argmin(sep_arcsec))
    if not np.isfinite(sep_arcsec[index]) or sep_arcsec[index] > radius_arcsec:
        return None, np.nan
    return catalog.iloc[index], float(sep_arcsec[index])


def _blank_photometry():
    return {
        "matched": False,
        "match_sep_arcsec": np.nan,
        **photometry_fields(None),
        "limit_value": np.nan,
        "limit_unit": "",
        "cutout_flux": np.nan,
        "cutout_png": "",
        "note": "",
    }


def _field(row, name):
    """Series, mapping, or itertuples() record."""
    if isinstance(row, dict):
        return row[name]
    try:
        return row[name]
    except Exception:
        return getattr(row, name)


def _has_host(row) -> bool:
    try:
        ra = float(_field(row, "host_ra"))
        dec = float(_field(row, "host_dec"))
    except (TypeError, ValueError, KeyError, AttributeError):
        return False
    return bool(np.isfinite(ra) and np.isfinite(dec))


def _missing(value) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _text_attr(record, name) -> str:
    try:
        value = getattr(record, name)
    except AttributeError:
        return ""
    if _missing(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "nat", "<na>"}:
        return ""
    return text


def _num_attr(record, name):
    try:
        value = getattr(record, name)
    except AttributeError:
        return np.nan
    if _missing(value):
        return np.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _add_note(row, extra):
    extra = str(extra or "").strip()
    if not extra or extra.lower() == "nan":
        return
    previous = str(row.get("note") or "").strip()
    if previous.lower() in {"", "nan"}:
        row["note"] = extra
        return
    if extra in previous:
        return
    row["note"] = f"{previous}; {extra}"


def _transient_shell(record) -> dict:
    sptype = _text_attr(record, "sptype") or _text_attr(record, "type")
    return {
        "tns_name": _text_attr(record, "tns_name"),
        "sptype": sptype,
        "subtype": _text_attr(record, "subtype"),
        "type": _text_attr(record, "type") or sptype,
        "redshift": _num_attr(record, "redshift"),
        "discoverydate": _text_attr(record, "discoverydate"),
        "discoverymag": _num_attr(record, "discoverymag"),
        "discovery_filter": _text_attr(record, "discovery_filter"),
        "ra": _num_attr(record, "ra"),
        "dec": _num_attr(record, "dec"),
        "dataset": _text_attr(record, "dataset"),
        "visit_id": visit_id_str(getattr(record, "visit_id")),
        "filters": _text_attr(record, "filters"),
        "sep_deg": _num_attr(record, "sep_deg"),
        "fileset": "",
        "catalog_file": "",
        "optical_element": "",
        **_blank_photometry(),
    }


def query_visit_datasets(missions, visit_id):
    """Prompt datasets for one visit. No per-source cone.

    Returns ``(table, pattern, note, truncated)``. ``truncated`` is true
    when the service returns ``VISIT_QUERY_LIMIT`` rows. If ``limit`` is
    rejected, the query is retried once without it and ``note`` says that
    truncation was not checked.
    """
    pattern = skycell_fileset_pattern(visit_id)
    select = list(_SELECT_COLS)
    try:
        table = _query_criteria(
            missions,
            select_cols=select,
            fileSetName=pattern,
            limit=VISIT_QUERY_LIMIT,
        )
    except Exception as exc:
        if "limit" not in str(exc).lower():
            raise
        table = _query_criteria(missions, select_cols=select, fileSetName=pattern)
        return table, pattern, "query limit was rejected; truncation was not checked", False
    truncated = table is not None and len(table) >= VISIT_QUERY_LIMIT
    return table, pattern, None, truncated


def _footprints(datasets):
    """Unique fileSetName rows, or a note that products must be skipped.

    A visit with no parseable ``s_region`` is not fanned out across every
    returned dataset. Duplicate fileSetNames keep the row that has a polygon.
    """
    if datasets is None or len(datasets) == 0:
        return [], "no skycell dataset"
    rows = []
    seen = {}
    parsed = 0
    for index in range(len(datasets)):
        row = datasets[index]
        fileset = str(_cell(row, "fileSetName") or "")
        if not fileset or fileset.lower() in {"none", "nan"}:
            continue
        vertices = polygon_vertices(_cell(row, "s_region"))
        item = {
            "index": index,
            "fileset": fileset,
            "vertices": vertices,
            "optical": str(_cell(row, "optical_element") or ""),
            "area": _polygon_area(vertices) if vertices is not None else np.inf,
        }
        if vertices is not None:
            parsed += 1
        if fileset in seen:
            if rows[seen[fileset]]["vertices"] is None and vertices is not None:
                rows[seen[fileset]] = item
            continue
        seen[fileset] = len(rows)
        rows.append(item)
    if not rows:
        return [], "no skycell dataset"
    if parsed == 0:
        return [], "s_region unavailable; products skipped"
    return rows, None


def _best_footprint(ra, dec, footprints, band):
    """Smallest containing polygon, preferring the visit filter."""
    containing = []
    for item in footprints:
        if item["vertices"] is None:
            continue
        if footprint_contains(ra, dec, item["vertices"]):
            containing.append(item)
    if not containing:
        return None

    def sort_key(item):
        band_miss = 1
        if band:
            token = band.lower()
            if token in item["fileset"].lower() or token in item["optical"].lower():
                band_miss = 0
        return (band_miss, item["area"], item["fileset"])

    return min(containing, key=sort_key)


def neighborhood_path(outdir, fileset) -> Path:
    """Local marker catalog for one skycell. Not a second MAST download."""
    safe = re.sub(r"[^A-Za-z0-9._+-]+", "_", str(fileset)) or "fileset"
    return Path(outdir) / "neighborhoods" / f"{safe}.csv"


def _write_neighborhood(path, parts):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["ra", "dec", "is_extended"]
    frames = [part for part in parts if part is not None and len(part)]
    if not frames:
        pd.DataFrame(columns=columns).to_csv(path, index=False)
        return
    frame = pd.concat(frames, ignore_index=True)
    extended = frame["extended"] if "extended" in frame.columns else False
    out = pd.DataFrame(
        {
            "ra": pd.to_numeric(frame["ra"], errors="coerce"),
            "dec": pd.to_numeric(frame["dec"], errors="coerce"),
            "is_extended": np.asarray(extended, dtype=bool).astype(int),
        }
    )
    out = out.dropna(subset=["ra", "dec"]).drop_duplicates(subset=["ra", "dec"]).reset_index(drop=True)
    out.to_csv(path, index=False)


def load_neighborhood(outdir, fileset):
    """Read the marker table written while the skycell catalog was open."""
    path = neighborhood_path(outdir, fileset)
    if not path.exists():
        return None
    return pd.read_csv(path)


_MATCH_DTYPES = {"visit_id": str, "tns_name": str, "fileset": str, "catalog_file": str}

# Blank in the CSV until a cutout is written. pandas reads an all-empty
# column as float64, then refuses to store a path or a unit string there.
_MATCH_TEXT_COLUMNS = (
    "sptype",
    "subtype",
    "type",
    "discoverydate",
    "discovery_filter",
    "dataset",
    "filters",
    "optical_element",
    "phot_columns",
    "limit_unit",
    "cutout_png",
    "note",
)


def _ensure_text_column(frame, column):
    """Store ``column`` as text when an all-blank CSV field arrived as float.

    pandas reads an empty ``cutout_png`` or ``limit_unit`` column as
    float64. Assigning a path then raises ``TypeError: Invalid value ...
    for dtype 'float64'``.
    """
    if frame is None or column not in getattr(frame, "columns", []):
        return
    series = frame[column]
    if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
        return
    frame[column] = _text_series(series)


def _as_bool(series) -> pd.Series:
    if getattr(series, "dtype", None) == bool:
        return series
    return series.map(lambda value: str(value).strip().lower() in {"1", "true", "t", "yes"})


def _match_csv(outdir) -> Path:
    return Path(outdir) / "transient_matches.csv"


def _repair_glued_match_csv(path):
    """Split a row whose note was concatenated with the next TNS name.

    A missing newline makes one record of length ``2 * n_columns - 1``.
    Returns CSV text when that row splits, otherwise None. Does not write
    the file.
    """
    import csv
    import io

    target = Path(path)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    repaired = False
    with target.open(newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            return None
        writer.writerow(header)
        ncols = len(header)
        for line_no, row in enumerate(reader, start=2):
            if len(row) == 2 * ncols - 1:
                found = _GLUED_TNS_NAME.match(row[ncols - 1])
                rest = row[ncols:]
                if found is not None and len(rest) == ncols - 1:
                    name = found.group("name")
                    writer.writerow(row[: ncols - 1] + [found.group("note")])
                    writer.writerow([name] + rest)
                    print(
                        f"transient_matches: split glued row before {name} (line {line_no})",
                        flush=True,
                    )
                    repaired = True
                    continue
            if len(row) != ncols:
                return None
            writer.writerow(row)
    if not repaired:
        return None
    return out.getvalue()


def _load_match_table(path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return _empty_frame(TRANSIENT_COLUMNS)
    try:
        frame = pd.read_csv(path, dtype=_MATCH_DTYPES)
    except pd.errors.ParserError as exc:
        import io

        repaired = _repair_glued_match_csv(path)
        if repaired is None:
            raise exc
        frame = pd.read_csv(io.StringIO(repaired), dtype=_MATCH_DTYPES)
    for column in _MATCH_TEXT_COLUMNS:
        _ensure_text_column(frame, column)
    if "visit_id" in frame.columns:
        frame["visit_id"] = frame["visit_id"].map(visit_id_str)
    if "tns_name" in frame.columns:
        frame["tns_name"] = frame["tns_name"].astype(str)
    if "matched" in frame.columns:
        frame["matched"] = _as_bool(frame["matched"])
    return frame


def _rows_frame(rows) -> pd.DataFrame:
    if not rows:
        return _empty_frame(TRANSIENT_COLUMNS)
    frame = pd.DataFrame(rows).reindex(columns=list(TRANSIENT_COLUMNS))
    frame["visit_id"] = frame["visit_id"].map(visit_id_str)
    return frame


def _ensure_trailing_newline(path) -> None:
    """Append a newline when a previous write stopped mid-line."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("ab+") as handle:
        handle.seek(-1, 2)
        if handle.read(1) != b"\n":
            handle.write(b"\n")


def _append_match_rows(path, rows):
    if not rows:
        return
    frame = _rows_frame(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = not path.exists() or path.stat().st_size == 0
    if not header:
        _ensure_trailing_newline(path)
    frame.to_csv(path, mode="a", header=header, index=False)


def _match_one_visit(missions, group, match_radius_arcsec, neighborhood_radius_arcsec, outdir):
    """One metadata query, then one catalog per skycell that contains a source."""
    records = list(group.itertuples(index=False))
    visit_id = visit_id_str(records[0].visit_id)
    rows = [_transient_shell(record) for record in records]
    band = filter_name(records[0].filters)
    try:
        datasets, pattern, query_note, truncated = query_visit_datasets(missions, visit_id)
    except Exception as exc:
        note = f"{type(exc).__name__}: {exc}"
        for row in rows:
            row["note"] = note
        print(f"{visit_id}: {note}", flush=True)
        return rows

    footprints, skip_note = _footprints(datasets)
    extras = []
    if query_note:
        extras.append(query_note)
    if truncated:
        extras.append(f"query returned {VISIT_QUERY_LIMIT} rows; visit may be truncated")
    if skip_note:
        extras.append(skip_note)
    shared_note = "; ".join(extras)

    if skip_note or not footprints:
        note = shared_note or f"no skycell dataset for {pattern}"
        for row in rows:
            row["note"] = note
        print(f"{visit_id}: {note} ({len(rows)} sources)", flush=True)
        return rows

    outside = f"coordinate is outside s_region ({len(footprints)} datasets)"
    by_fileset = {}
    n_in = 0
    for row in rows:
        chosen = _best_footprint(row["ra"], row["dec"], footprints, band)
        if chosen is None:
            row["note"] = outside
        else:
            n_in += 1
            row["fileset"] = chosen["fileset"]
            row["optical_element"] = chosen["optical"]
            by_fileset.setdefault(chosen["fileset"], []).append((row, chosen))
        if shared_note:
            _add_note(row, shared_note)

    for fileset, assigned in by_fileset.items():
        chosen = assigned[0][1]
        one_row = datasets[chosen["index"] : chosen["index"] + 1]
        catalog = None
        wrote_cache = False
        parts = []
        try:
            filename = _product_filename(missions, one_row, "_cat", band=band)
            if not filename:
                for row, _item in assigned:
                    _add_note(row, f"no _cat product in {fileset}")
                wrote_cache = True
            else:
                catalog = load_catalog_columns(missions, filename)
                for row, _item in assigned:
                    row["catalog_file"] = filename
                    matched, sep = nearest_catalog_row(
                        catalog, row["ra"], row["dec"], match_radius_arcsec
                    )
                    _fill_match(row, matched, sep, band, match_radius_arcsec)
                    if shared_note:
                        _add_note(row, shared_note)
                    parts.append(
                        _catalog_near(
                            catalog,
                            row["ra"],
                            row["dec"],
                            neighborhood_radius_arcsec,
                            band=band,
                        )
                    )
                wrote_cache = True
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            for row, _item in assigned:
                _add_note(row, err)
            print(f"{visit_id}: {fileset} {err}", flush=True)
        finally:
            del catalog
        if outdir is not None and wrote_cache:
            _write_neighborhood(neighborhood_path(outdir, fileset), parts)

    print(
        f"{visit_id}: {len(rows)} sources, {n_in} in footprint, {len(by_fileset)} skycells",
        flush=True,
    )
    return rows


def crossmatch_candidates(
    missions,
    candidates,
    match_radius_arcsec=DEFAULT_MATCH_RADIUS_ARCSEC,
    outdir=None,
    recompute=False,
    neighborhood_radius_arcsec=None,
):
    """Match source coordinates one visit at a time.

    One metadata query per ``visit_id``. Sources outside every ``s_region``
    keep an empty ``fileset`` and do not download a catalog. Each occupied
    skycell is loaded once, matched, and deleted before the next file.
    Host coordinates are not matched; the returned host frame is empty.

    ``outdir`` appends ``transient_matches.csv`` after each visit and writes
    ``neighborhoods/``. The stamp does not mark those rows. A later run skips visit ids already
    in that file unless ``recompute`` is true.
    """
    if neighborhood_radius_arcsec is None:
        neighborhood_radius_arcsec = DEFAULT_CUTOUT_ARCSEC / 2.0 + 1.0
    empty_host = _empty_frame(HOST_COLUMNS)
    path = _match_csv(outdir) if outdir is not None else None

    if candidates is None or len(candidates) == 0:
        if path is not None:
            return _load_match_table(path), empty_host
        return _empty_frame(TRANSIENT_COLUMNS), empty_host

    work = candidates.copy()
    work["visit_id"] = work["visit_id"].map(visit_id_str)
    work["tns_name"] = work["tns_name"].astype(str)

    if path is not None and recompute and path.exists():
        existing = _load_match_table(path)
        drop = set(work["visit_id"])
        kept = existing.loc[~existing["visit_id"].isin(drop)] if len(existing) else existing
        if len(kept):
            kept.to_csv(path, index=False)
        else:
            path.unlink()

    done = set()
    if path is not None and path.exists():
        done = set(_load_match_table(path)["visit_id"].map(visit_id_str))

    pending = []
    new_rows = []
    for visit_id, group in work.groupby("visit_id", sort=False):
        if visit_id in done:
            continue
        pending.append((visit_id, group))
    print(
        f"catalog: {len(pending)} visits to query, {len(done)} already saved",
        flush=True,
    )
    for _visit_id, group in pending:
        rows = _match_one_visit(
            missions,
            group,
            match_radius_arcsec=match_radius_arcsec,
            neighborhood_radius_arcsec=neighborhood_radius_arcsec,
            outdir=outdir,
        )
        if path is not None:
            _append_match_rows(path, rows)
        else:
            new_rows.extend(rows)

    if path is not None:
        return _load_match_table(path), empty_host
    return _rows_frame(new_rows), empty_host


def _fill_match(row, matched, sep_arcsec, band, radius_arcsec):
    if matched is None:
        row["matched"] = False
        row["match_sep_arcsec"] = np.nan
        row["note"] = f"no catalog source within {radius_arcsec:g} arcsec"
        row.update(photometry_fields(None))
        row["limit_value"] = np.nan
        row["limit_unit"] = ""
        row["cutout_flux"] = np.nan
        row["cutout_png"] = ""
        return
    row["matched"] = True
    row["match_sep_arcsec"] = sep_arcsec
    row.update(photometry_fields(matched, band=band))
    row["note"] = ""


def _host_row(record, transient, note) -> dict:
    phot = _blank_photometry()
    phot["note"] = note
    return {
        "tns_name": record.tns_name,
        "host_name": record.host_name,
        "tentative_host": record.tentative_host,
        "host_ra": record.host_ra,
        "host_dec": record.host_dec,
        "host_sep_arcsec": record.host_sep_arcsec,
        "dataset": transient.get("dataset", getattr(record, "dataset", "")),
        "visit_id": transient.get("visit_id", visit_id_str(record.visit_id)),
        "fileset": transient.get("fileset", ""),
        "catalog_file": transient.get("catalog_file", ""),
        "optical_element": transient.get("optical_element", ""),
        **phot,
    }


def write_tables(directory, candidates=None, transient=None, host=None):
    """Write CSV products. ``visit_id`` is text, so the leading zero survives."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    if candidates is not None:
        path = directory / "candidates.csv"
        candidates.to_csv(path, index=False)
        written.append(path)
    if transient is not None:
        path = directory / "transient_matches.csv"
        transient.to_csv(path, index=False)
        written.append(path)
    if host is not None:
        path = directory / "host_matches.csv"
        host.to_csv(path, index=False)
        written.append(path)
    return written


def read_match_tables(directory):
    """Reload match tables written by :func:`write_tables`.

    ``host_matches.csv`` is optional. The TNS pass does not write one.
    """
    directory = Path(directory)
    transient_path = directory / "transient_matches.csv"
    if not transient_path.exists():
        raise FileNotFoundError(transient_path)
    transient = _load_match_table(transient_path)
    host_path = directory / "host_matches.csv"
    if host_path.exists():
        host = pd.read_csv(host_path, dtype=_MATCH_DTYPES)
        if "visit_id" in host.columns:
            host["visit_id"] = host["visit_id"].map(visit_id_str)
    else:
        host = _empty_frame(HOST_COLUMNS)
    return transient, host


def _bare_ndarray(data):
    """Numeric array without calling ``__array__(dtype=...)``.

    ``np.array(table, dtype=float)`` and ``np.array(table, dtype=object)``
    both raise ``ValueError: Datatype coercion is not allowed``. A real
    ``ndarray`` can be cast afterwards. ASDF ``NDArrayType`` only accepts
    ``__array__()`` with no arguments.
    """
    if np.ma.isMaskedArray(data):
        return data
    if type(data) is np.ndarray:
        return data
    # Subclasses and ASDF wrappers may reject __array__(dtype=...).
    # Call with no dtype, then view the result as a base ndarray.
    method = getattr(type(data), "__array__", None)
    if method is not None and method is not getattr(np.ndarray, "__array__", None):
        bare = data.__array__()
        if isinstance(bare, np.ndarray) and bare is not data:
            return _bare_ndarray(bare)
    if isinstance(data, np.ndarray):
        return np.ndarray.view(data, np.ndarray)
    raise TypeError(f"no numeric image in {type(data).__name__}")


def _float_image(data):
    """Copy a cutout to float64. The input must already be cutout-sized."""
    bare = _bare_ndarray(data)
    if np.ma.isMaskedArray(bare):
        bare = bare.filled(np.nan)
    if getattr(bare.dtype, "kind", "") not in "fiu":
        raise TypeError(f"cutout data dtype is {bare.dtype}, not a numeric image")
    return np.array(bare, dtype=np.float64, copy=True)


def measure_aperture(data, position, pixel_scale_arcsec=NOMINAL_PIXEL_SCALE_ARCSEC):
    """0.4 arcsec aperture sum and a 5-sigma limit on a cutout array.

    Sky is the median in a 3.5–6.5 arcsec annulus. The limit is
    ``5 * robust_rms * sqrt(aperture area)`` in image units. Lite ASDF
    cutouts do not include a photometric zeropoint, so AB mag is left blank.
    The missing zeropoint does not skip the sky subtraction.
    """
    from photutils.aperture import CircularAnnulus, CircularAperture, aperture_photometry

    image = _float_image(data)
    x, y = float(position[0]), float(position[1])
    radius = APERTURE_RADIUS_ARCSEC / pixel_scale_arcsec
    inner = ANNULUS_ARCSEC[0] / pixel_scale_arcsec
    outer = ANNULUS_ARCSEC[1] / pixel_scale_arcsec
    annulus = CircularAnnulus((x, y), r_in=inner, r_out=outer)
    try:
        ann_mask = annulus.to_mask(method="center")
    except Exception:
        ann_mask = annulus.to_mask(method="exact")
    sky_values = _float_image(ann_mask.get_values(image))
    sky_values = sky_values[np.isfinite(sky_values)]
    result = {
        "cutout_flux": np.nan,
        "limit_value": np.nan,
        "limit_unit": "image",
        "note": "",
    }
    if sky_values.size < 10:
        result["note"] = "too few sky pixels in the cutout annulus"
        return result
    sky = float(np.median(sky_values))
    rms = float(1.4826 * np.median(np.abs(sky_values - sky)))
    if not np.isfinite(rms) or rms <= 0:
        result["note"] = "sky rms is zero"
        return result
    work = image - sky
    aperture = CircularAperture((x, y), r=radius)
    phot = aperture_photometry(work, aperture, mask=~np.isfinite(image))
    result["cutout_flux"] = float(phot["aperture_sum"][0])
    result["limit_value"] = float(5.0 * rms * np.sqrt(np.pi * radius ** 2))
    return result


def _cutout_position(cutout_2d, shape):
    position = getattr(cutout_2d, "position_cutout", None)
    if position is None:
        return (shape[1] / 2.0, shape[0] / 2.0)
    if hasattr(position, "x") and hasattr(position, "y"):
        return (float(position.x), float(position.y))
    return (float(position[0]), float(position[1]))


class _PlainCutouts:
    """Cutout2D objects keyed like ``ASDFCutout.cutouts_by_file``."""

    def __init__(self, uri, cuts):
        self.cutouts_by_file = {str(uri): {str(index): cut for index, cut in enumerate(cuts)}}


class _CoaddCutter:
    """One open coadd. ``cut`` copies a single stamp and drops it afterward.

    The science array stays a memmap. ``ASDFCutout`` is not used here: it
    builds every requested stamp before returning, which is the wrong shape
    for a skycell that holds many TNS positions.
    """

    def __init__(self, uri, size_pix):
        self.uri = str(uri)
        self.size_pix = int(size_pix)
        self.image = None
        self.gwcs = None
        self._source_cm = None
        self._handle = None
        self._af = None
        self._get_center = None
        self._fill = 0

    def __enter__(self):
        try:
            self._open()
        except Exception:
            self.close()
            raise
        return self

    def _open(self):
        import asdf

        try:
            from astrocut import get_center_pixel
            self._get_center = get_center_pixel
        except ImportError:
            self._get_center = None

        uri_s = self.uri
        _log(f"cutout: plain open {_uri_label(uri_s)}")
        if uri_s.startswith("s3://"):
            import fsspec

            self._source_cm = fsspec.open(uri_s, mode="rb", anon=True)
            self._handle = self._source_cm.__enter__()
        elif uri_s.startswith(("http://", "https://")):
            import fsspec

            self._source_cm = fsspec.open(uri_s, mode="rb")
            self._handle = self._source_cm.__enter__()
        opener = self._handle if self._handle is not None else uri_s
        self._af = asdf.open(opener)
        roman = self._af.tree.get("roman")
        if roman is None or "data" not in roman:
            raise RuntimeError("ASDF file has no roman.data array")
        _log(
            "cutout: roman.data "
            f"type={type(roman['data']).__name__} "
            f"shape={getattr(roman['data'], 'shape', None)} "
            f"dtype={getattr(roman['data'], 'dtype', None)}"
        )
        self.image = _bare_ndarray(roman["data"])
        _log(
            f"cutout: unwrapped image type={type(self.image).__name__} "
            f"shape={self.image.shape} dtype={self.image.dtype}"
        )
        self.gwcs = roman.get("meta", {}).get("wcs")
        if self.gwcs is None:
            raise RuntimeError("ASDF file has no roman.meta.wcs")
        if np.issubdtype(self.image.dtype, np.floating):
            self._fill = np.array(np.nan, dtype=self.image.dtype).item()
        else:
            self._fill = 0

    def cut(self, ra, dec):
        """Copy one stamp. The parent gwcs is attached for marker shifts."""
        from astropy.nddata import Cutout2D
        from types import SimpleNamespace

        ra = float(ra)
        dec = float(dec)
        if self._get_center is not None:
            position = self._get_center(self.gwcs, ra, dec)
        else:
            xy = self.gwcs.invert(ra, dec, with_bounding_box=False)
            position = (
                float(xy[0].value if hasattr(xy[0], "value") else xy[0]),
                float(xy[1].value if hasattr(xy[1], "value") else xy[1]),
            )
        position = (float(position[0]), float(position[1]))
        _log(f"cutout: plain position {position}")
        if not np.all(np.isfinite(position)):
            raise RuntimeError("coordinate is outside this coadd")
        cut = Cutout2D(
            self.image,
            position=position,
            size=self.size_pix,
            mode="partial",
            fill_value=self._fill,
            copy=True,
        )
        # Parent-image pixel of stamp pixel (0, 0). Negative when the
        # stamp hangs off the coadd and the border is fill.
        origin = (
            float(cut._origin_original_true[0]),
            float(cut._origin_original_true[1]),
        )
        return SimpleNamespace(
            data=cut.data,
            wcs=self.gwcs,
            position_cutout=getattr(cut, "position_cutout", None),
            origin_xy=origin,
        )

    def close(self):
        self.image = None
        self.gwcs = None
        if self._af is not None:
            self._af.close()
            self._af = None
        if self._source_cm is not None and self._handle is not None:
            self._source_cm.__exit__(None, None, None)
        self._source_cm = None
        self._handle = None

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def _plain_cutouts(uri, coordinates, size_pix):
    """Cut a coadd after unwrapping ASDF data to a plain ndarray.

    ``ASDFCutout`` builds an astropy ``Table`` and casts the science array
    with a dtype. On the Nexus stack that raises ``Datatype coercion is not
    allowed``. ``__array__()`` with no dtype returns the memmap; ``Cutout2D``
    then copies only the stamp.
    """
    coords = list(coordinates) if isinstance(coordinates, (list, tuple)) else [coordinates]
    _log(f"cutout: plain open ncoord={len(coords)}")
    with _CoaddCutter(uri, size_pix) as cutter:
        cuts = [cutter.cut(float(coord.ra.deg), float(coord.dec.deg)) for coord in coords]
    return _PlainCutouts(uri, cuts)


def _log(message):
    """Progress line. Flushed so a hard crash still leaves the last step."""
    print(message, flush=True)


def _uri_label(uri):
    text = str(uri).split("?", 1)[0]
    if len(text) > 140:
        return text[:50] + " ... " + text[-70:]
    return text


def _open_cutout(uri, coordinates, size_pix):
    from astrocut import ASDFCutout

    ncoord = len(coordinates) if isinstance(coordinates, (list, tuple)) else 1
    _log(f"cutout: ASDFCutout ncoord={ncoord} size_pix={size_pix}")
    try:
        try:
            made = ASDFCutout(uri, coordinates, size_pix, lite=True)
        except TypeError as exc:
            _log(f"cutout: ASDFCutout lite=True rejected ({exc}); retrying without lite")
            made = ASDFCutout(uri, coordinates, size_pix)
    except ValueError as exc:
        if "Datatype coercion" not in str(exc):
            raise
        _log(f"cutout: ASDFCutout ValueError: {exc}")
        _log("cutout: falling back to an unwrapped science array")
        return _plain_cutouts(uri, coordinates, size_pix)
    _log(f"cutout: ASDFCutout returned {type(made).__name__}")
    return made


def _cutout_arrays(made):
    """Science cutouts from an ``ASDFCutout``.

    ``cutouts`` is a ``Table`` property. Building or iterating that table
    calls ``np.array(..., dtype=...)`` and raises ``Datatype coercion is
    not allowed``. The ``Cutout2D`` objects are already on
    ``cutouts_by_file``.
    """
    by_file = getattr(made, "cutouts_by_file", None) or {}
    found = []
    for per_coord in by_file.values():
        if isinstance(per_coord, dict):
            found.extend(per_coord.values())
        else:
            found.append(per_coord)
    _log(
        "cutout: cutouts_by_file "
        f"nfile={len(by_file)} ncut={len(found)} "
        f"types={[type(item).__name__ for item in found]}"
    )
    if found:
        return found
    cached = getattr(made, "__dict__", {}).get("cutouts")
    if isinstance(cached, dict) and "cutout" in cached:
        return list(cached["cutout"])
    raise RuntimeError("ASDFCutout returned no cutout arrays")


def _coadd_uri(missions, dataset_table):
    products = missions.get_product_list(dataset_table)
    filtered = missions.filter_products(products, file_suffix="_coadd")
    if filtered is None or len(filtered) == 0:
        raise RuntimeError("no _coadd product for this skycell")
    uri_map = missions.get_cloud_uri_map(filtered, full_url=True, include_bucket=False)
    return next(iter(uri_map.values()))


def _flat_pix(value):
    if hasattr(value, "value") and not isinstance(value, np.ndarray):
        value = value.value
    return np.asarray(value, dtype=float).reshape(-1)


def _wcs_pixels(wcs, ra, dec):
    """Raw ``(x, y)`` from a cutout WCS. ``(None, None, reason)`` on failure.

    ``x`` is the column and ``y`` the row. These may still be parent-image
    pixels; :func:`_anchor_shift` moves them onto the stamp.
    """
    if wcs is None:
        return None, None, "cutout has no .wcs"
    ra = np.atleast_1d(np.asarray(ra, dtype=float))
    dec = np.atleast_1d(np.asarray(dec, dtype=float))
    errors = []
    if hasattr(wcs, "world_to_pixel"):
        from astropy.coordinates import SkyCoord

        try:
            x, y = wcs.world_to_pixel(SkyCoord(ra, dec, unit="deg"))
            return _flat_pix(x), _flat_pix(y), None
        except Exception as exc:
            errors.append(f"SkyCoord: {type(exc).__name__}: {exc}")
        try:
            x, y = wcs.world_to_pixel(ra, dec)
            return _flat_pix(x), _flat_pix(y), None
        except Exception as exc:
            errors.append(f"arrays: {type(exc).__name__}: {exc}")
    if hasattr(wcs, "invert"):
        try:
            xy = wcs.invert(ra, dec, with_bounding_box=False)
            return _flat_pix(xy[0]), _flat_pix(xy[1]), None
        except Exception as exc:
            errors.append(f"invert: {type(exc).__name__}: {exc}")
    if not errors:
        errors.append(f"no world_to_pixel on {type(wcs).__name__}")
    return None, None, "; ".join(errors)


def _anchor_shift(cut, ra, dec, anchor_xy):
    """Pixel offset that puts ``(ra, dec)`` on ``anchor_xy``.

    ``Cutout2D.wcs`` is sometimes still in the parent-image frame. A constant
    shift then brings catalog rows and the other SCAT position onto the stamp.
    """
    x, y, err = _wcs_pixels(getattr(cut, "wcs", None), [ra], [dec])
    if err:
        return None, err
    shift = (float(anchor_xy[0]) - float(x[0]), float(anchor_xy[1]) - float(y[0]))
    return shift, None


def _cutout_pixels(cut, ra, dec, shift=None):
    """Stamp ``(x, y)``, or None when the WCS cannot be evaluated."""
    x, y, err = _wcs_pixels(getattr(cut, "wcs", None), ra, dec)
    if err:
        return None
    if shift is not None:
        x = x + shift[0]
        y = y + shift[1]
    return x, y


def _inside_image(x, y, shape):
    """Pixels that land on the stamp. One pixel of slack at the border."""
    ny, nx = shape[:2]
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return (
        np.isfinite(x)
        & np.isfinite(y)
        & (x >= -0.5)
        & (x <= nx - 0.5)
        & (y >= -0.5)
        & (y <= ny - 0.5)
    )


def _extended_flags(catalog, band=None):
    columns = [column for column in catalog.columns if str(column).lower().startswith("is_extended")]
    if band:
        token = str(band).lower()
        banded = [column for column in columns if token in str(column).lower()]
        if banded:
            columns = banded
    if not columns:
        return np.zeros(len(catalog), dtype=bool)
    column = sorted(columns, key=lambda name: len(str(name)))[0]
    values = pd.to_numeric(catalog[column], errors="coerce").to_numpy(dtype=float)
    return np.isfinite(values) & (values != 0)


def _catalog_near(catalog, ra, dec, radius_arcsec, band=None):
    """Catalog rows within ``radius_arcsec`` of one sky position."""
    empty = pd.DataFrame(columns=["ra", "dec", "sep_arcsec", "extended"])
    if catalog is None or len(catalog) == 0 or not np.isfinite(ra) or not np.isfinite(dec):
        return empty
    ra_name = pick_column(catalog.columns, ("ra",), excludes=("err", "psf", "centroid", "win"))
    dec_name = pick_column(catalog.columns, ("dec",), excludes=("err", "psf", "centroid", "win"))
    if ra_name is None or dec_name is None:
        return empty
    cra = catalog[ra_name].to_numpy(dtype=float)
    cdec = catalog[dec_name].to_numpy(dtype=float)
    sep = separation_deg(ra, dec, cra, cdec) * 3600.0
    keep = np.isfinite(sep) & (sep <= radius_arcsec)
    return pd.DataFrame(
        {
            "ra": cra[keep],
            "dec": cdec[keep],
            "sep_arcsec": sep[keep],
            "extended": _extended_flags(catalog, band=band)[keep],
        }
    )


def _overlay_catalog(cut, shape, nearby, shift=None):
    """Project nearby catalog rows onto the stamp. None means no WCS."""
    empty = pd.DataFrame(columns=["x", "y", "sep_arcsec", "extended"])
    if nearby is None or len(nearby) == 0:
        return empty
    pixels = _cutout_pixels(cut, nearby["ra"].to_numpy(), nearby["dec"].to_numpy(), shift=shift)
    if pixels is None:
        return None
    x, y = pixels
    keep = _inside_image(x, y, shape)
    return pd.DataFrame(
        {
            "x": x[keep],
            "y": y[keep],
            "sep_arcsec": nearby["sep_arcsec"].to_numpy()[keep],
            "extended": nearby["extended"].to_numpy()[keep],
        }
    )


def _marker_if_inside(cut, shape, ra, dec, label, shift=None):
    """``(x, y, label)`` when the sky position falls on this stamp.

    Returns ``('no-wcs', None)`` or ``('off', (x, y))`` otherwise.
    """
    pixels = _cutout_pixels(cut, ra, dec, shift=shift)
    if pixels is None:
        return "no-wcs", None
    x, y = float(pixels[0][0]), float(pixels[1][0])
    if not bool(np.asarray(_inside_image(x, y, shape))):
        return "off", (x, y)
    return "on", (x, y, label)


def _display_limits(image):
    """Zscale limits. A flat or failed stretch falls back to percentiles."""
    finite = np.isfinite(image)
    if not np.any(finite):
        return None, None
    sample = np.where(finite, image, np.median(image[finite]))
    try:
        from astropy.visualization import ZScaleInterval

        vmin, vmax = ZScaleInterval(contrast=0.25).get_limits(sample)
    except Exception:
        vmin, vmax = np.percentile(sample, [20, 99])
    vmin, vmax = float(vmin), float(vmax)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin >= vmax:
        vmin, vmax = np.percentile(image[finite], [20, 99])
        vmin, vmax = float(vmin), float(vmax)
    return vmin, vmax


def _plot_circle(ax, x, y, radius, color, lw=0.8, ls="-", halo=True):
    """Circle as a line. The halo is a thin understroke, not a second ring."""
    theta = np.linspace(0.0, 2.0 * np.pi, 360)
    xs = float(x) + float(radius) * np.cos(theta)
    ys = float(y) + float(radius) * np.sin(theta)
    if halo:
        ax.plot(xs, ys, color="k", lw=lw + 0.6, ls=ls, solid_capstyle="round", zorder=4)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=5)


def _source_ticks(ax, x, y, radius, color):
    """Ticks just below and just to the right of the source.

    Image pixels, origin lower. The gap is the aperture plus a couple
    of pixels, so the marks sit next to the source and do not cross it.
    They are not axis ticks.
    """
    gap = float(radius) + 2.0
    length = 4.0
    x = float(x)
    y = float(y)
    segments = (
        ([x + gap, x + gap + length], [y, y]),
        ([x, x], [y - gap - length, y - gap]),
    )
    for xs, ys in segments:
        ax.plot(xs, ys, color="k", lw=2.2, solid_capstyle="butt", zorder=7)
        ax.plot(xs, ys, color=color, lw=1.3, solid_capstyle="butt", zorder=8)


def _save_preview(path, data, title, measured_xy, center_label, other=None):
    """PNG of the stamp. The aperture and sky annulus are not drawn.

    The source is marked with ticks just below it and just to its right.
    Nearby catalog sources are not marked. A position that misses the
    stamp is not drawn.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    image = _float_image(data)
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    vmin, vmax = _display_limits(image)
    ax.imshow(
        image,
        origin="lower",
        cmap="gray",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
        zorder=0,
    )
    scale = NOMINAL_PIXEL_SCALE_ARCSEC
    radius = APERTURE_RADIUS_ARCSEC / scale
    x, y = float(measured_xy[0]), float(measured_xy[1])
    handles = []
    _source_ticks(ax, x, y, radius, "#e69f00")
    handles.append(Line2D([0], [0], color="#e69f00", lw=1.6, label=f"{center_label} (ticks)"))

    try:
        if other is not None:
            ox, oy, olabel = other
            _plot_circle(ax, ox, oy, radius, "C3", lw=2.0, ls="-")
            ax.plot(ox, oy, marker="*", color="k", ms=14, zorder=5)
            ax.plot(ox, oy, marker="*", color="C3", ms=9, zorder=6)
            ax.annotate(
                olabel,
                (ox, oy),
                textcoords="offset points",
                xytext=(6, -10),
                color="w",
                fontsize=8,
                zorder=7,
                bbox={"boxstyle": "round,pad=0.15", "fc": "k", "ec": "C3", "alpha": 0.8},
            )
            handles.append(Line2D([0], [0], marker="*", color="C3", lw=0, label=olabel))
    except Exception as exc:
        _log(f"cutout: marker draw failed: {type(exc).__name__}: {exc}")

    ax.set_xlim(-0.5, image.shape[1] - 0.5)
    ax.set_ylim(-0.5, image.shape[0] - 0.5)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.tick_params(
        axis="both",
        which="both",
        direction="in",
        top=False,
        left=False,
        right=True,
        bottom=True,
        labelsize=7,
        length=3.0,
        width=0.6,
        colors="0.25",
    )
    for spine in ax.spines.values():
        spine.set_color("0.35")
        spine.set_linewidth(0.6)
    if handles:
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=7, frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    _log(
        f"cutout: wrote {path.name} ({path.stat().st_size} bytes) "
        f"ticks at ({x:.1f}, {y:.1f})"
    )


def _sky_pair(value):
    """``(ra, dec)`` in degrees from a gwcs world return."""
    if hasattr(value, "ra") and hasattr(value, "dec"):
        ra = value.ra.deg if hasattr(value.ra, "deg") else value.ra
        dec = value.dec.deg if hasattr(value.dec, "deg") else value.dec
        return float(np.asarray(ra, dtype=float).reshape(-1)[0]), float(np.asarray(dec, dtype=float).reshape(-1)[0])
    ra = value[0].value if hasattr(value[0], "value") else value[0]
    dec = value[1].value if hasattr(value[1], "value") else value[1]
    return float(np.asarray(ra, dtype=float).reshape(-1)[0]), float(np.asarray(dec, dtype=float).reshape(-1)[0])


def _sky_at(gwcs, x, y):
    """Sky position of one parent-image pixel. ``(None, None)`` on failure."""
    if hasattr(gwcs, "pixel_to_world"):
        try:
            return _sky_pair(gwcs.pixel_to_world(x, y))
        except Exception:
            pass
    try:
        return _sky_pair(gwcs(x, y))
    except Exception:
        return None, None


def _parent_pixels(gwcs, ra, dec):
    """Parent-image ``(x, y)`` for sky coordinates, shaped like ``ra``."""
    shape = np.shape(ra)
    ra = np.asarray(ra, dtype=float).ravel()
    dec = np.asarray(dec, dtype=float).ravel()
    if hasattr(gwcs, "invert"):
        try:
            xy = gwcs.invert(ra, dec, with_bounding_box=False)
            return _flat_pix(xy[0]).reshape(shape), _flat_pix(xy[1]).reshape(shape)
        except Exception:
            pass
    if hasattr(gwcs, "world_to_pixel"):
        from astropy.coordinates import SkyCoord

        x, y = gwcs.world_to_pixel(SkyCoord(ra, dec, unit="deg"))
        return _flat_pix(x).reshape(shape), _flat_pix(y).reshape(shape)
    raise RuntimeError(f"{type(gwcs).__name__} has no invert or world_to_pixel")


def _local_pixel_scale_arcsec(gwcs, parent_x, parent_y):
    """On-sky arcsec per pixel at one parent pixel. Nominal scale on failure."""
    from astropy.coordinates import SkyCoord

    center = _sky_at(gwcs, parent_x, parent_y)
    east = _sky_at(gwcs, parent_x + 1.0, parent_y)
    north = _sky_at(gwcs, parent_x, parent_y + 1.0)
    if None in center or None in east or None in north:
        return NOMINAL_PIXEL_SCALE_ARCSEC
    here = SkyCoord(*center, unit="deg")
    step_x = here.separation(SkyCoord(*east, unit="deg")).arcsec
    step_y = here.separation(SkyCoord(*north, unit="deg")).arcsec
    scale = float(np.sqrt(step_x * step_y))
    if not np.isfinite(scale) or scale <= 0:
        return NOMINAL_PIXEL_SCALE_ARCSEC
    return scale


def _tan_wcs(x, y, ra, dec, scale_arcsec, shape):
    """North-up, east-left TAN WCS. ``(x, y)`` is 0-based and holds ``(ra, dec)``."""
    from astropy.wcs import WCS

    scale_deg = float(scale_arcsec) / 3600.0
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.cunit = ["deg", "deg"]
    wcs.wcs.crpix = [float(x) + 1.0, float(y) + 1.0]
    wcs.wcs.crval = [float(ra), float(dec)]
    # Tangent-plane degrees per pixel. The projection supplies cos(dec).
    wcs.wcs.cdelt = [-scale_deg, scale_deg]
    wcs.wcs.pc = np.array([[1.0, 0.0], [0.0, 1.0]])
    wcs.array_shape = shape
    return wcs


def _reproject_north_up(image, gwcs, origin_xy, source_xy, ra, dec):
    """Resample ``image`` so north is up and east is left.

    ``origin_xy`` is the parent-image pixel of stamp pixel (0, 0). The
    returned WCS is the TAN grid the pixels were sampled onto. Sampling
    is bilinear. Pixels that fall off the native stamp are NaN.
    """
    from scipy.ndimage import map_coordinates

    image = _float_image(image)
    ny, nx = image.shape
    x0 = float(source_xy[0])
    y0 = float(source_xy[1])
    scale = _local_pixel_scale_arcsec(gwcs, origin_xy[0] + x0, origin_xy[1] + y0)
    wcs = _tan_wcs(x0, y0, ra, dec, scale, image.shape)
    yy, xx = np.indices(image.shape)
    sky_ra, sky_dec = wcs.all_pix2world(xx, yy, 0)
    parent_x, parent_y = _parent_pixels(gwcs, sky_ra, sky_dec)
    stamp_x = parent_x - float(origin_xy[0])
    stamp_y = parent_y - float(origin_xy[1])
    sampled = map_coordinates(
        image,
        [stamp_y.ravel(), stamp_x.ravel()],
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    ).reshape(image.shape)
    off = (
        ~np.isfinite(stamp_x)
        | ~np.isfinite(stamp_y)
        | (stamp_x < -0.5)
        | (stamp_y < -0.5)
        | (stamp_x > nx - 0.5)
        | (stamp_y > ny - 0.5)
    )
    sampled[off] = np.nan
    return sampled, wcs, scale


def _write_cutout_fits(path, data, gwcs, origin_xy, position, name, ra, dec, band, visit_id):
    """Write the stamp resampled north-up and east-left.

    Returns an error string, or '' on success. The WCS is a TAN grid at
    the local pixel scale, with the TNS coordinate on the source pixel.
    The PNG stays in the native coadd orientation.
    """
    try:
        from astropy.io import fits
    except Exception as exc:
        return f"fits not written: {type(exc).__name__}: {exc}"
    if gwcs is None or origin_xy is None:
        return "fits not written: cutout has no gwcs origin"
    if not np.isfinite(ra) or not np.isfinite(dec):
        return "fits not written: TNS coordinate is not finite"
    try:
        image, wcs, scale = _reproject_north_up(data, gwcs, origin_xy, position, float(ra), float(dec))
        header = wcs.to_header()
    except Exception as exc:
        return f"fits not written: {type(exc).__name__}: {exc}"
    header["OBJECT"] = (str(name), "TNS name")
    header["FILTER"] = (str(band), "WFI filter")
    header["VISIT"] = (str(visit_id), "visit id")
    header["RA_OBJ"] = (float(ra), "TNS RA deg")
    header["DEC_OBJ"] = (float(dec), "TNS Dec deg")
    header["XSRC"] = (float(position[0]), "source column, 0-based")
    header["YSRC"] = (float(position[1]), "source row, 0-based")
    header["PIXSCAL"] = (float(scale), "arcsec/pixel, north up")
    header.add_comment("Resampled north-up, east-left. TAN approximation.")
    header.add_comment("PNG is the native coadd orientation.")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fits.PrimaryHDU(image, header=header).writeto(path, overwrite=True)
    except Exception as exc:
        return f"fits not written: {type(exc).__name__}: {exc}"
    return ""


def _write_asdf(made, stem_path):
    iterator = getattr(made, "iter_asdf_cutouts", None)
    if iterator is None:
        return "ASDF write is unavailable on this astrocut; PNG only"
    written = []
    for index, obj in enumerate(iterator()):
        dest = stem_path.parent / f"{stem_path.name}_{index}.asdf"
        if hasattr(obj, "write_to"):
            obj.write_to(dest)
        elif hasattr(obj, "write"):
            obj.write(dest)
        else:
            return "cutout object has no write method; PNG only"
        written.append(dest.name)
    if not written:
        return "iter_asdf_cutouts was empty; PNG only"
    return "wrote " + ", ".join(written)


def _match_source_rows(table, name, visit_id=None):
    """Rows for one SCAT name. ``visit_id`` keeps a second visit from using the first fileset."""
    if table is None or len(table) == 0:
        return table
    match = table["tns_name"].astype(str) == str(name)
    if visit_id is not None and "visit_id" in getattr(table, "columns", []):
        match = match & (table["visit_id"].astype(str) == str(visit_id))
    return table.loc[match]


def _apply_limit(table, name, role, measurement, png_path, visit_id=None):
    if table is None or len(table) == 0:
        return
    matched_rows = _match_source_rows(table, name, visit_id=visit_id)
    if len(matched_rows) == 0:
        return
    for column in ("cutout_png", "limit_unit", "note"):
        _ensure_text_column(table, column)
    for index in matched_rows.index:
        table.at[index, "cutout_png"] = str(png_path)
        table.at[index, "cutout_flux"] = measurement["cutout_flux"]
        if not bool(table.at[index, "matched"]):
            table.at[index, "limit_value"] = measurement["limit_value"]
            table.at[index, "limit_unit"] = measurement["limit_unit"]
            extra = measurement.get("note") or ""
            if extra:
                previous = str(table.at[index, "note"] or "")
                table.at[index, "note"] = (previous + "; " + extra).strip("; ")


def select_cutout_targets(candidates, names=None, max_objects=1) -> pd.DataFrame:
    """Candidate rows for a small SCAT-style selection.

    ``max_objects=None`` keeps every row. An integer keeps that many rows
    and prefers a row that has a SCAT host. The TNS cutout path does not
    use this helper. It keeps in-footprint rows, or, when a separation is
    set, the closest match per object.
    """
    if candidates is None or len(candidates) == 0:
        return candidates
    chosen = candidates
    if names:
        wanted = [str(name) for name in names]
        chosen = candidates.loc[candidates["tns_name"].astype(str).isin(wanted)]
    if max_objects is None:
        return chosen.reset_index(drop=True)
    if "host_ra" in chosen.columns and "host_dec" in chosen.columns:
        hosts = chosen.loc[np.isfinite(chosen["host_ra"]) & np.isfinite(chosen["host_dec"])]
        if len(hosts):
            chosen = hosts
    return chosen.head(max_objects).reset_index(drop=True)


def _nonempty_fileset(series) -> pd.Series:
    text = series.fillna("").astype(str).str.strip()
    return ~text.str.lower().isin(["", "nan", "none"])


def object_summary(transient_matches, max_sep_arcsec=DEFAULT_CUTOUT_MATCH_ARCSEC) -> pd.DataFrame:
    """One row per TNS object.

    ``best_sep_arcsec`` is the closest catalog match. ``cutout`` is true
    when a matched row has a fileset and a separation at or below
    ``max_sep_arcsec``. The visit and photometry columns are that closest
    row. ``max_sep_arcsec is None`` marks every in-footprint object, and
    the visit columns are then the closest match, or any in-footprint row
    when the object was not matched. Unmatched objects outside the
    footprint stay in the frame with a null separation and ``cutout`` false.
    """
    if (
        transient_matches is None
        or len(transient_matches) == 0
        or "tns_name" not in getattr(transient_matches, "columns", [])
    ):
        return _empty_frame(_OBJECT_SUMMARY_COLUMNS)

    frame = transient_matches.copy().reset_index(drop=True)
    frame["tns_name"] = frame["tns_name"].astype(str)
    if "matched" in frame.columns:
        frame["matched"] = _as_bool(frame["matched"])
    else:
        frame["matched"] = False
    if "match_sep_arcsec" in frame.columns:
        frame["match_sep_arcsec"] = pd.to_numeric(frame["match_sep_arcsec"], errors="coerce")
    else:
        frame["match_sep_arcsec"] = np.nan
    if "fileset" in frame.columns:
        has_fileset = _nonempty_fileset(frame["fileset"])
    else:
        has_fileset = pd.Series(False, index=frame.index)
    if max_sep_arcsec is None:
        eligible = has_fileset
    else:
        eligible = (
            frame["matched"]
            & has_fileset
            & frame["match_sep_arcsec"].notna()
            & (frame["match_sep_arcsec"] <= max_sep_arcsec)
        )

    grouped = frame.groupby("tns_name", sort=False)
    id_cols = [column for column in _OBJECT_ID_COLUMNS if column in frame.columns]
    if id_cols:
        summary = grouped[id_cols].first()
    else:
        summary = pd.DataFrame(index=grouped.size().index)
    summary["n_rows"] = grouped.size()
    summary["n_footprint"] = has_fileset.groupby(frame["tns_name"], sort=False).sum().astype(int)
    summary["n_matched"] = frame["matched"].groupby(frame["tns_name"], sort=False).sum().astype(int)
    matched_sep = frame["match_sep_arcsec"].where(frame["matched"])
    summary["best_sep_arcsec"] = matched_sep.groupby(frame["tns_name"], sort=False).min()
    summary["n_within"] = eligible.groupby(frame["tns_name"], sort=False).sum().astype(int)
    summary["cutout"] = summary["n_within"] > 0

    match_cols = [column for column in _OBJECT_MATCH_COLUMNS if column in frame.columns]
    if bool(eligible.any()) and match_cols:
        chosen = frame.loc[eligible.to_numpy()].sort_values(
            "match_sep_arcsec", kind="mergesort", na_position="last"
        )
        chosen = chosen.drop_duplicates("tns_name", keep="first").set_index("tns_name")
        summary = summary.join(chosen[match_cols], how="left")
    summary = summary.reset_index()
    if "visit_id" in summary.columns:
        summary["visit_id"] = summary["visit_id"].map(
            lambda value: "" if pd.isna(value) else visit_id_str(value)
        )
    summary = summary.reindex(columns=list(_OBJECT_SUMMARY_COLUMNS))
    summary = summary.sort_values("best_sep_arcsec", kind="mergesort", na_position="last")
    return summary.reset_index(drop=True)


# Stable across objects so F146 is the same color on every light curve.
_FILTER_COLORS = {
    "F062": "#1f77b4",
    "F087": "#17becf",
    "F106": "#2ca02c",
    "F129": "#bcbd22",
    "F146": "#ff7f0e",
    "F158": "#d62728",
    "F184": "#9467bd",
    "F213": "#8c564b",
}

_LIGHTCURVE_COLUMNS = (
    "tns_name",
    "type",
    "visit_id",
    "dataset",
    "band",
    "mjd",
    "kron_abmag",
    "kron_abmag_err",
    "match_sep_arcsec",
)


def _measurement_band(optical_element, filters) -> str:
    band = filter_name(optical_element) or filter_name(filters)
    if band:
        return band
    text = str(optical_element or "").strip()
    if text.lower() in {"", "nan", "none"}:
        return "unknown"
    return text


def _mjd_from_utc(times) -> pd.Series:
    """MJD from visit ``start_utc``. Unparseable values are NaN."""
    utc = pd.to_datetime(times, utc=True, errors="coerce")
    epoch = pd.Timestamp("1858-11-17", tz="UTC")
    return (utc - epoch) / pd.Timedelta(days=1)


def _within_cutout_match(frame, max_sep_arcsec) -> pd.Series:
    """Catalog matches the cutout cell would accept, before the photometry cut."""
    if "matched" in frame.columns:
        keep = _as_bool(frame["matched"])
    else:
        keep = pd.Series(False, index=frame.index)
    if "fileset" in frame.columns:
        keep = keep & _nonempty_fileset(frame["fileset"])
    if max_sep_arcsec is None:
        return keep
    if "match_sep_arcsec" not in frame.columns:
        return pd.Series(False, index=frame.index)
    sep = pd.to_numeric(frame["match_sep_arcsec"], errors="coerce")
    return keep & sep.notna() & (sep <= float(max_sep_arcsec))


def _visit_starts(candidates) -> pd.DataFrame:
    columns = ["tns_name", "visit_id", "start_utc"]
    if candidates is None or len(candidates) == 0:
        return _empty_frame(columns)
    if any(column not in candidates.columns for column in columns):
        return _empty_frame(columns)
    times = candidates.loc[:, columns].copy()
    times["tns_name"] = times["tns_name"].astype(str)
    times["visit_id"] = times["visit_id"].map(visit_id_str)
    return times.drop_duplicates(["tns_name", "visit_id"], keep="first")


def light_curve_rows(
    transient_matches,
    candidates,
    max_sep_arcsec=DEFAULT_CUTOUT_MATCH_ARCSEC,
    min_points=2,
) -> pd.DataFrame:
    """Kron AB measurements to plot, one row per visit.

    A point is a catalog match at or below ``max_sep_arcsec`` with a
    fileset and a finite ``kron_abmag``. ``None`` keeps every catalog
    match. Time is
    ``candidates.start_utc`` joined on ``tns_name`` and ``visit_id``.
    Rows with no parseable start are dropped. Objects with fewer than
    ``min_points`` remaining rows are dropped. A repeated visit keeps
    the closer separation.
    """
    if (
        transient_matches is None
        or len(transient_matches) == 0
        or "tns_name" not in getattr(transient_matches, "columns", [])
        or "kron_abmag" not in transient_matches.columns
    ):
        print("light curves: no Kron magnitudes in the match table", flush=True)
        return _empty_frame(_LIGHTCURVE_COLUMNS)

    frame = transient_matches.loc[_within_cutout_match(transient_matches, max_sep_arcsec)].copy()
    if len(frame) == 0:
        print("light curves: no catalog matches inside the separation cut", flush=True)
        return _empty_frame(_LIGHTCURVE_COLUMNS)
    frame["tns_name"] = frame["tns_name"].astype(str)
    frame["visit_id"] = frame["visit_id"].map(visit_id_str)
    frame["kron_abmag"] = pd.to_numeric(frame["kron_abmag"], errors="coerce")
    frame = frame.loc[frame["kron_abmag"].notna()]
    if "match_sep_arcsec" in frame.columns:
        frame["match_sep_arcsec"] = pd.to_numeric(frame["match_sep_arcsec"], errors="coerce")
        frame = frame.sort_values("match_sep_arcsec", kind="mergesort", na_position="last")
    frame = frame.drop_duplicates(["tns_name", "visit_id"], keep="first")
    n_mag = len(frame)
    if n_mag == 0:
        print("light curves: no finite Kron magnitudes inside the separation cut", flush=True)
        return _empty_frame(_LIGHTCURVE_COLUMNS)

    starts = _visit_starts(candidates)
    frame = frame.merge(starts, on=["tns_name", "visit_id"], how="left")
    frame["mjd"] = _mjd_from_utc(frame["start_utc"]) if "start_utc" in frame.columns else np.nan
    n_no_time = int(frame["mjd"].isna().sum())
    frame = frame.loc[frame["mjd"].notna()]
    if len(frame) == 0:
        print(
            f"light curves: {n_mag} magnitudes, none with a visit start",
            flush=True,
        )
        return _empty_frame(_LIGHTCURVE_COLUMNS)

    sizes = frame.groupby("tns_name", sort=False).size()
    keep = sizes[sizes >= int(min_points)].index
    n_short = int((sizes < int(min_points)).sum())
    frame = frame.loc[frame["tns_name"].isin(keep)]
    n_obj = int(frame["tns_name"].nunique()) if len(frame) else 0
    print(
        f"light curves: {n_obj} objects, {len(frame)} points; "
        f"{n_no_time} matches had no visit start; "
        f"{n_short} objects had fewer than {int(min_points)} points",
        flush=True,
    )
    if len(frame) == 0:
        return _empty_frame(_LIGHTCURVE_COLUMNS)

    if "optical_element" in frame.columns:
        optical = frame["optical_element"].tolist()
    else:
        optical = [""] * len(frame)
    if "filters" in frame.columns:
        filters = frame["filters"].tolist()
    else:
        filters = [""] * len(frame)
    err = (
        pd.to_numeric(frame["kron_abmag_err"], errors="coerce")
        if "kron_abmag_err" in frame.columns
        else np.nan
    )
    points = pd.DataFrame(
        {
            "tns_name": frame["tns_name"].to_numpy(),
            "type": (
                frame["type"].map(lambda value: "" if pd.isna(value) else str(value)).to_numpy()
                if "type" in frame.columns
                else ""
            ),
            "visit_id": frame["visit_id"].to_numpy(),
            "dataset": (
                frame["dataset"].map(lambda value: "" if pd.isna(value) else str(value)).to_numpy()
                if "dataset" in frame.columns
                else ""
            ),
            "band": [_measurement_band(opt, filt) for opt, filt in zip(optical, filters)],
            "mjd": frame["mjd"].to_numpy(dtype=float),
            "kron_abmag": frame["kron_abmag"].to_numpy(dtype=float),
            "kron_abmag_err": np.asarray(err, dtype=float),
            "match_sep_arcsec": (
                frame["match_sep_arcsec"].to_numpy(dtype=float)
                if "match_sep_arcsec" in frame.columns
                else np.nan
            ),
        }
    )
    return points.sort_values(["tns_name", "mjd"], kind="mergesort").reset_index(drop=True)


def _plot_light_curve(group, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bands = sorted(
        set(group["band"]),
        key=lambda band: (0, int(band[1:])) if re.fullmatch(r"F\d{3}", band) else (1, band),
    )
    fallback = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    extra = 0
    for band in bands:
        part = group.loc[group["band"] == band].sort_values("mjd")
        color = _FILTER_COLORS.get(band)
        if color is None:
            color = fallback[extra % len(fallback)]
            extra += 1
        err = part["kron_abmag_err"].to_numpy(dtype=float)
        err = np.where(np.isfinite(err), err, 0.0)
        ax.errorbar(
            part["mjd"].to_numpy(dtype=float),
            part["kron_abmag"].to_numpy(dtype=float),
            yerr=err,
            fmt="o",
            linestyle="-",
            ms=4.5,
            lw=0.8,
            capsize=2,
            color=color,
            label=band,
        )
    ax.invert_yaxis()
    span = float(group["mjd"].max() - group["mjd"].min())
    decimals = 2 if span < 3 else 1 if span < 20 else 0
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(FormatStrFormatter(f"%.{decimals}f"))
    ax.tick_params(axis="x", labelrotation=25)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    ax.set_xlabel("MJD")
    ax.set_ylabel("Kron AB mag")
    name = str(group["tns_name"].iloc[0])
    kind = str(group["type"].iloc[0] or "").strip() if "type" in group.columns else ""
    if kind.lower() in {"nan", "none"}:
        kind = ""
    ax.set_title(f"{name} ({kind})" if kind else name)
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def save_light_curves(
    transient_matches,
    candidates,
    outdir,
    max_sep_arcsec=DEFAULT_CUTOUT_MATCH_ARCSEC,
    min_points=2,
) -> pd.DataFrame:
    """Write one Kron AB light curve per object with at least two points.

    See ``light_curve_rows`` for which rows are drawn. Filters share the
    axes. PNGs are ``{outdir}/lightcurves/{tns_name}.png`` and are
    overwritten. Returns the plotted rows. An empty selection writes
    nothing.
    """
    points = light_curve_rows(
        transient_matches,
        candidates,
        max_sep_arcsec=max_sep_arcsec,
        min_points=min_points,
    )
    if len(points) == 0:
        return points
    directory = Path(outdir) / "lightcurves"
    directory.mkdir(parents=True, exist_ok=True)
    for name, group in points.groupby("tns_name", sort=False):
        _plot_light_curve(group, directory / f"{name}.png")
    print(f"light curves: wrote {directory}", flush=True)
    return points


def _fileset_targets(
    candidates, transient_matches, names=None, max_objects=None, max_sep_arcsec=None
) -> pd.DataFrame:
    """In-footprint match rows, optionally one closest match per object.

    Rows with an empty ``fileset`` never open a coadd. ``max_objects`` is
    applied after that filter so outside-footprint rows do not use up the cap.

    ``max_sep_arcsec`` keeps the closest catalog match at or below that
    separation, one row per object, sorted by separation. ``None`` keeps
    every in-footprint row, including non-detections, in candidate order.
    """
    if transient_matches is None or len(transient_matches) == 0:
        return _empty_frame(TRANSIENT_COLUMNS)
    foot = transient_matches.loc[_nonempty_fileset(transient_matches["fileset"])].copy()
    if len(foot) == 0:
        return foot
    foot["visit_id"] = foot["visit_id"].map(visit_id_str)
    foot["tns_name"] = foot["tns_name"].astype(str)
    if names:
        wanted = {str(name) for name in names}
        foot = foot.loc[foot["tns_name"].isin(wanted)]
    if max_sep_arcsec is not None:
        if "matched" in foot.columns:
            matched = _as_bool(foot["matched"])
        else:
            matched = pd.Series(False, index=foot.index)
        if "match_sep_arcsec" in foot.columns:
            sep = pd.to_numeric(foot["match_sep_arcsec"], errors="coerce")
        else:
            sep = pd.Series(np.nan, index=foot.index)
        keep = matched.to_numpy() & sep.notna().to_numpy() & (sep.to_numpy() <= max_sep_arcsec)
        foot = foot.loc[keep].copy()
        if len(foot) == 0:
            return foot
        foot = foot.sort_values("match_sep_arcsec", kind="mergesort")
        foot = foot.drop_duplicates("tns_name", keep="first")
    elif candidates is not None and len(candidates) and len(foot):
        order = pd.DataFrame(
            {
                "tns_name": candidates["tns_name"].astype(str).to_numpy(),
                "visit_id": candidates["visit_id"].map(visit_id_str).to_numpy(),
                "_ord": np.arange(len(candidates)),
            }
        )
        order = order.drop_duplicates(["tns_name", "visit_id"], keep="first")
        foot = foot.merge(order, on=["tns_name", "visit_id"], how="inner")
        foot = foot.sort_values("_ord", kind="mergesort")
    if "cutout_png" in foot.columns:
        png = foot["cutout_png"].fillna("").astype(str)
        done = [bool(path) and path.lower() != "nan" and Path(path).is_file() for path in png]
        foot = foot.loc[~np.asarray(done, dtype=bool)]
    if max_objects is not None:
        foot = foot.head(int(max_objects))
    return foot.reset_index(drop=True)


def _cut_stamp(cutter, record, transient_matches, outdir):
    """One stamp from an already-open coadd. Nearby catalog sources are not marked."""
    cut = cutter.cut(record.ra, record.dec)
    try:
        data = _float_image(cut.data)
        position = _cutout_position(cut, data.shape)
        measurement = measure_aperture(data, position)
        band = filter_name(getattr(record, "filters", "")) or "band"
        png = outdir / "cutouts" / f"{record.tns_name}_{band}_{record.visit_id}_transient.png"
        fits_path = png.with_suffix(".fits")
        _log(f"cutout: {record.tns_name} {record.visit_id} write {png.name}")
        _save_preview(
            png,
            data,
            f"{record.tns_name} {band} source",
            position,
            "source",
        )
        fits_note = _write_cutout_fits(
            fits_path,
            data,
            getattr(cut, "wcs", None),
            getattr(cut, "origin_xy", None),
            position,
            record.tns_name,
            record.ra,
            record.dec,
            band,
            record.visit_id,
        )
        if fits_note:
            _log(f"cutout: {record.tns_name} {fits_note}")
        else:
            _log(f"cutout: wrote {fits_path.name} ({fits_path.stat().st_size} bytes)")
        _apply_limit(
            transient_matches,
            record.tns_name,
            "transient",
            measurement,
            png,
            visit_id=record.visit_id,
        )
        _log(
            f"cutout: {record.tns_name} done "
            f"limit={measurement['limit_value']} note={measurement.get('note') or '-'}"
        )
    finally:
        del cut


def verification_cutouts(
    missions,
    candidates,
    transient_matches,
    outdir,
    names=None,
    max_objects=None,
    size_arcsec=DEFAULT_CUTOUT_ARCSEC,
    save_asdf=False,
    host_matches=None,
    max_sep_arcsec=None,
):
    """One coadd per skycell, one stamp at a time.

    ``max_sep_arcsec`` keeps one stamp per object: the closest catalog
    match at or below that separation. ``None`` cuts every in-footprint
    source, match or not, so a non-detection gets an image-unit 5-sigma
    limit. Catalog fluxes are not replaced. PNG names stay
    ``{tns_name}_{filter}_{visit_id}_transient.png``. The FITS sibling
    is that stamp resampled north-up and east-left, with a TAN WCS.
    Hosts are not cut,
    and nearby catalog sources are not marked. A stamp whose PNG is
    already on disk is skipped, and the match table is rewritten after
    each skycell. The full visit table is what gets rewritten, not the
    per-object subset.
    """
    outdir = Path(outdir)
    if save_asdf:
        _log("cutout: ASDF write is not done on the one-stamp path; PNG and FITS")
    if transient_matches is not None and len(transient_matches):
        if "visit_id" in transient_matches.columns:
            transient_matches["visit_id"] = transient_matches["visit_id"].map(visit_id_str)
        if "tns_name" in transient_matches.columns:
            transient_matches["tns_name"] = transient_matches["tns_name"].astype(str)
        if "matched" in transient_matches.columns:
            transient_matches["matched"] = _as_bool(transient_matches["matched"])
    targets = _fileset_targets(
        candidates,
        transient_matches,
        names=names,
        max_objects=max_objects,
        max_sep_arcsec=max_sep_arcsec,
    )
    if targets is None or len(targets) == 0:
        if max_sep_arcsec is None:
            print("no in-footprint cutout targets")
        else:
            print(f"no cutout targets within {max_sep_arcsec:g} arcsec")
        return transient_matches, host_matches

    size_pix = max(int(round(size_arcsec / NOMINAL_PIXEL_SCALE_ARCSEC)), 8)
    n_fileset = int(targets["fileset"].nunique())
    if max_sep_arcsec is None:
        _log(f"cutout: start n={len(targets)} skycells={n_fileset} size_pix={size_pix} outdir={outdir}")
    else:
        _log(
            f"cutout: start objects={len(targets)} within {max_sep_arcsec:g} arcsec "
            f"skycells={n_fileset} size_pix={size_pix} outdir={outdir}"
        )
    for fileset, group in targets.groupby("fileset", sort=False):
        fileset = str(fileset)
        _log(f"cutout: {fileset} n={len(group)}")
        try:
            one_row = _query_criteria(missions, fileSetName=fileset, select_cols=list(_SELECT_COLS))
            if one_row is None or len(one_row) == 0:
                _log(f"cutout: {fileset} no dataset row")
                continue
            uri = _coadd_uri(missions, one_row)
            _log(f"cutout: {fileset} coadd={_uri_label(uri)}")
            with _CoaddCutter(uri, size_pix) as cutter:
                for record in group.itertuples(index=False):
                    try:
                        _cut_stamp(
                            cutter,
                            record,
                            transient_matches,
                            outdir,
                        )
                    except Exception as exc:
                        import traceback

                        _log(f"cutout: {record.tns_name} {record.visit_id} failed {type(exc).__name__}: {exc}")
                        _log(traceback.format_exc())
            transient_matches.to_csv(outdir / "transient_matches.csv", index=False)
            _log(f"cutout: {fileset} finished")
        except Exception as exc:
            import traceback

            _log(f"cutout: {fileset} failed {type(exc).__name__}: {exc}")
            _log(traceback.format_exc())
    return transient_matches, host_matches


def main():
    """Print the local TNS prefilter summary. Does not query MAST."""
    root = Path(__file__).resolve().parent
    tns = load_tns(root / "tns" / "tns_list_trim.csv")
    visits = load_visits(root / "visit_lists")
    candidates = candidate_sources(
        tns,
        visits,
        max_sep_deg=TNS_MAX_SEP_DEG,
        datasets=None,
        max_sources=None,
        nearest_only=False,
    )
    n_src = int(candidates["tns_name"].nunique()) if len(candidates) else 0
    n_vis = int(candidates["visit_id"].nunique()) if len(candidates) else 0
    print(
        f"{len(candidates)} rows, {n_src} sources, {n_vis} visits "
        f"(prefilter {TNS_MAX_SEP_DEG:g} deg)"
    )
    if len(candidates):
        counts = candidates.groupby("dataset").size()
        for letter, count in counts.items():
            print(f"  {letter}: {int(count)}")
    print(
        "Local footprint cut only. On the Nexus, open crossmatch.ipynb "
        "and set DO_CATALOGS = True to query MAST."
    )


if __name__ == "__main__":
    main()
