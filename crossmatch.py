"""SCAT DR1 positions against Roman commissioning imaging.

The footprint step uses numpy and pandas only. MAST queries, L4 catalog
streaming, and cutouts run on the Roman Research Nexus, where astroquery's
Roman client and astrocut are installed. Those imports happen inside the
functions that need them so this file can be imported locally.

Each MAST query is one visit. Each catalog is streamed and discarded before
the next source is opened. Prompt skycell names look like
``r01087_p_v01001001001001_274p42x3y4_f146``. The 19-digit ``visit_id`` is
program (5 digits) plus subset (14 digits), so the wildcard is
``r{visit_id[:5]}_p_v{visit_id[5:]}_*``.
"""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd


# Coarse prefilter only. A WFI corner can sit farther than this from the
# visit center; s_region is the real footprint test.
DEFAULT_MAX_SEP_DEG = 0.25
DEFAULT_MAX_SOURCES = 5
DEFAULT_DATASETS = ("E",)
DEFAULT_MATCH_RADIUS_ARCSEC = 1.0
DEFAULT_CUTOUT_ARCSEC = 15.0

# Nominal WFI scale. Used to place a 0.4 arcsec aperture on a cutout,
# not to calibrate fluxes. Lite cutouts do not carry a zeropoint.
NOMINAL_PIXEL_SCALE_ARCSEC = 0.11
APERTURE_RADIUS_ARCSEC = 0.4
ANNULUS_ARCSEC = (2.4, 2.8)

# MAST mission cone searches reject radii above this.
MAST_MAX_RADIUS_ARCMIN = 30.0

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


_CANDIDATE_COLUMNS = list(_SCAT_COLUMNS) + [
    "dataset",
    "visit_id",
    "filters",
    "start_utc",
    "sep_deg",
    "wfi_cen_ra",
    "wfi_cen_dec",
]


def candidate_sources(
    scat,
    visits,
    max_sep_deg=DEFAULT_MAX_SEP_DEG,
    datasets=DEFAULT_DATASETS,
    max_sources=DEFAULT_MAX_SOURCES,
    exposure_type=IMAGING_EXPOSURE,
    nearest_only=True,
) -> pd.DataFrame:
    """Imaging visits within ``max_sep_deg`` of each SCAT source.

    ``datasets`` is a letter or a sequence of letters (default ``E``).
    ``None`` keeps every letter. ``nearest_only`` keeps the single closest
    visit; otherwise every imaging visit inside the radius is a row.
    ``max_sources`` trims rows after the separation cut. ``None`` keeps
    every row.

    Separations are computed in chunks. The SCAT table is about 10^3 rows;
    a full TNS list against every visit is much larger, and this should
    not allocate that cross product at once.
    """
    if isinstance(datasets, str):
        datasets = (datasets,)

    imaging = visits.loc[visits["exposure_type"] == exposure_type].copy()
    if datasets is not None:
        imaging = imaging.loc[imaging["dataset"].isin(list(datasets))]
    imaging = imaging.sort_values(["dataset", "visit_id"]).reset_index(drop=True)
    if imaging.empty:
        return _empty_frame(_CANDIDATE_COLUMNS)

    usable = scat.loc[np.isfinite(scat["ra"]) & np.isfinite(scat["dec"])].reset_index(drop=True)
    if usable.empty:
        return _empty_frame(_CANDIDATE_COLUMNS)

    visit_ra = imaging["wfi_cen_ra"].to_numpy(dtype=float)
    visit_dec = imaging["wfi_cen_dec"].to_numpy(dtype=float)
    src_ra = usable["ra"].to_numpy(dtype=float)
    src_dec = usable["dec"].to_numpy(dtype=float)

    def _pair(source, visit, sep):
        row = {column: source[column] if column in source.index else np.nan for column in _SCAT_COLUMNS}
        row.update(
            {
                "dataset": visit["dataset"],
                "visit_id": visit_id_str(visit["visit_id"]),
                "filters": visit["filters"],
                "start_utc": visit["start_utc"],
                "sep_deg": float(sep),
                "wfi_cen_ra": float(visit["wfi_cen_ra"]),
                "wfi_cen_dec": float(visit["wfi_cen_dec"]),
            }
        )
        return row

    rows = []
    for start in range(0, len(usable), 500):
        stop = min(len(usable), start + 500)
        sep = separation_deg(
            src_ra[start:stop, None],
            src_dec[start:stop, None],
            visit_ra[None, :],
            visit_dec[None, :],
        )
        if nearest_only:
            index = np.argmin(sep, axis=1)
            for local, visit_i in enumerate(index):
                if sep[local, visit_i] > max_sep_deg:
                    continue
                rows.append(_pair(usable.iloc[start + local], imaging.iloc[int(visit_i)], sep[local, visit_i]))
            continue
        for local in range(stop - start):
            hit = np.flatnonzero(sep[local] <= max_sep_deg)
            source = usable.iloc[start + local]
            for visit_i in hit:
                rows.append(_pair(source, imaging.iloc[int(visit_i)], sep[local, visit_i]))

    if not rows:
        return _empty_frame(_CANDIDATE_COLUMNS)

    out = pd.DataFrame(rows)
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
        {"fileSetName": pattern, "limit": 500},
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
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(ra) and np.isfinite(dec))


def crossmatch_candidates(missions, candidates, match_radius_arcsec=DEFAULT_MATCH_RADIUS_ARCSEC):
    """Match each candidate, and its SCAT host, to one skycell catalog.

    The most recently opened catalog is reused when the next source needs
    the same file. Two catalogs are never held at once.
    """
    transient_rows = []
    host_rows = []
    cache_name = None
    cache_frame = None

    if candidates is None or len(candidates) == 0:
        return _empty_frame(TRANSIENT_COLUMNS), _empty_frame(HOST_COLUMNS)

    for record in candidates.itertuples(index=False):
        band = filter_name(getattr(record, "filters", ""))
        transient = {
            "tns_name": record.tns_name,
            "sptype": getattr(record, "sptype", ""),
            "subtype": getattr(record, "subtype", ""),
            "ra": record.ra,
            "dec": record.dec,
            "dataset": record.dataset,
            "visit_id": visit_id_str(record.visit_id),
            "filters": record.filters,
            "sep_deg": record.sep_deg,
            "fileset": "",
            "catalog_file": "",
            "optical_element": "",
            **_blank_photometry(),
        }
        host = None
        try:
            datasets, pattern, query_note = query_skycell_datasets(
                missions, record.visit_id, record.ra, record.dec
            )
            fileset, one_row, choose_note = choose_skycell(
                datasets, record.ra, record.dec, record.filters
            )
            if not fileset:
                transient["note"] = query_note or choose_note or f"no skycell dataset for {pattern}"
                print(f"{record.tns_name}: {transient['note']}")
            else:
                note = choose_note or ""
                transient["fileset"] = fileset
                transient["optical_element"] = str(_cell(one_row[0], "optical_element") or "")
                filename = _product_filename(missions, one_row, "_cat", band=band)
                if not filename:
                    transient["note"] = f"no _cat product in {fileset}"
                    print(f"{record.tns_name}: {transient['note']}")
                else:
                    transient["catalog_file"] = filename
                    if filename != cache_name:
                        cache_frame = load_catalog_columns(missions, filename)
                        cache_name = filename
                    matched, sep = nearest_catalog_row(
                        cache_frame, record.ra, record.dec, match_radius_arcsec
                    )
                    _fill_match(transient, matched, sep, band, match_radius_arcsec)
                    if note:
                        transient["note"] = (transient["note"] + "; " + note).strip("; ")
                    print(
                        f"{record.tns_name}: {fileset} transient "
                        f"{'match' if transient['matched'] else 'no match'} "
                        f"({cache_frame.shape[0]} rows)"
                    )
                    if _has_host(record):
                        host = _host_row(record, transient, "")
                        host_match, host_sep = nearest_catalog_row(
                            cache_frame, record.host_ra, record.host_dec, match_radius_arcsec
                        )
                        _fill_match(host, host_match, host_sep, band, match_radius_arcsec)
                        if note:
                            host["note"] = (host["note"] + "; " + note).strip("; ")
                        print(
                            f"    host {record.host_name}: "
                            f"{'match' if host['matched'] else 'no match'}"
                        )
            if host is None and _has_host(record):
                host = _host_row(record, transient, transient["note"])
        except Exception as exc:
            transient["note"] = f"{type(exc).__name__}: {exc}"
            print(f"{record.tns_name}: {transient['note']}")
            if host is None and _has_host(record):
                host = _host_row(record, transient, transient["note"])
        transient_rows.append(transient)
        if host is not None:
            host_rows.append(host)

    del cache_frame
    return pd.DataFrame(transient_rows, columns=list(TRANSIENT_COLUMNS)), pd.DataFrame(
        host_rows, columns=list(HOST_COLUMNS)
    )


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
    """Reload match tables written by :func:`write_tables`."""
    directory = Path(directory)
    kwargs = {"dtype": {"visit_id": str, "tns_name": str, "fileset": str, "catalog_file": str}}
    return (
        pd.read_csv(directory / "transient_matches.csv", **kwargs),
        pd.read_csv(directory / "host_matches.csv", **kwargs),
    )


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

    Sky is the median in a 2.4–2.8 arcsec annulus. The limit is
    ``5 * robust_rms * sqrt(aperture area)`` in image units. Lite ASDF
    cutouts do not include a photometric zeropoint, so AB mag is left blank.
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


def _plain_cutouts(uri, coordinates, size_pix):
    """Cut a coadd after unwrapping ASDF data to a plain ndarray.

    ``ASDFCutout`` builds an astropy ``Table`` and casts the science array
    with a dtype. On the Nexus stack that raises ``Datatype coercion is not
    allowed``. ``__array__()`` with no dtype returns the memmap; ``Cutout2D``
    then copies only the stamp.
    """
    import asdf
    from astropy.nddata import Cutout2D

    try:
        from astrocut import get_center_pixel
    except ImportError:
        get_center_pixel = None

    coords = list(coordinates) if isinstance(coordinates, (list, tuple)) else [coordinates]
    uri_s = str(uri)
    _log(f"cutout: plain open {_uri_label(uri_s)} ncoord={len(coords)}")
    if uri_s.startswith("s3://"):
        import fsspec

        source = fsspec.open(uri_s, mode="rb", anon=True)
    elif uri_s.startswith(("http://", "https://")):
        import fsspec

        source = fsspec.open(uri_s, mode="rb")
    else:
        source = None

    def _cuts(af):
        roman = af.tree.get("roman")
        if roman is None or "data" not in roman:
            raise RuntimeError("ASDF file has no roman.data array")
        _log(
            "cutout: roman.data "
            f"type={type(roman['data']).__name__} "
            f"shape={getattr(roman['data'], 'shape', None)} "
            f"dtype={getattr(roman['data'], 'dtype', None)}"
        )
        image = _bare_ndarray(roman["data"])
        _log(f"cutout: unwrapped image type={type(image).__name__} shape={image.shape} dtype={image.dtype}")
        gwcs = roman.get("meta", {}).get("wcs")
        if gwcs is None:
            raise RuntimeError("ASDF file has no roman.meta.wcs")
        if np.issubdtype(image.dtype, np.floating):
            fill = np.array(np.nan, dtype=image.dtype).item()
        else:
            fill = 0
        cuts = []
        for coord in coords:
            if get_center_pixel is not None:
                position = get_center_pixel(gwcs, float(coord.ra.deg), float(coord.dec.deg))
            else:
                xy = gwcs.invert(float(coord.ra.deg), float(coord.dec.deg), with_bounding_box=False)
                position = (
                    float(xy[0].value if hasattr(xy[0], "value") else xy[0]),
                    float(xy[1].value if hasattr(xy[1], "value") else xy[1]),
                )
            _log(f"cutout: plain position {position}")
            if not np.all(np.isfinite(position)):
                raise RuntimeError("coordinate is outside this coadd")
            cuts.append(
                Cutout2D(
                    image,
                    position=position,
                    size=size_pix,
                    mode="partial",
                    fill_value=fill,
                    copy=True,
                )
            )
        return cuts

    if source is None:
        with asdf.open(uri_s) as af:
            return _PlainCutouts(uri_s, _cuts(af))
    with source as handle:
        with asdf.open(handle) as af:
            return _PlainCutouts(uri_s, _cuts(af))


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


def _plot_circle(ax, x, y, radius, color, lw=2.2, ls="-"):
    """Circle as a line, with a black halo so it shows on the gray image."""
    theta = np.linspace(0.0, 2.0 * np.pi, 256)
    xs = float(x) + float(radius) * np.cos(theta)
    ys = float(y) + float(radius) * np.sin(theta)
    ax.plot(xs, ys, color="k", lw=lw + 2.2, ls=ls, solid_capstyle="round", zorder=5)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=6)


def _save_preview(path, data, title, measured_xy, center_label, other=None, catalog=None):
    """PNG with the measured aperture, sky annulus, and on-stamp markers.

    Circle radii use the same nominal 0.11 arcsec/pixel as
    ``measure_aperture``, so they outline the pixels that were summed.
    Catalog positions and the other SCAT coordinate use the cutout WCS.
    A position that misses the stamp is not drawn.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    image = _float_image(data)
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    finite = image[np.isfinite(image)]
    vmin = vmax = None
    if finite.size:
        vmin, vmax = np.nanpercentile(finite, [5, 99])
    ax.imshow(image, origin="lower", cmap="gray_r", vmin=vmin, vmax=vmax, zorder=0)
    scale = NOMINAL_PIXEL_SCALE_ARCSEC
    radius = APERTURE_RADIUS_ARCSEC / scale
    inner = ANNULUS_ARCSEC[0] / scale
    outer = ANNULUS_ARCSEC[1] / scale
    x, y = float(measured_xy[0]), float(measured_xy[1])
    handles = []
    # Rings first, and as lines rather than patches, so a later marker
    # failure cannot leave an unmarked PNG.
    _plot_circle(ax, x, y, outer, "C1", lw=2.0, ls="--")
    _plot_circle(ax, x, y, inner, "C1", lw=2.0, ls="--")
    _plot_circle(ax, x, y, radius, "C1", lw=2.2, ls="-")
    ax.plot([x - radius, x + radius], [y, y], color="k", lw=3.0, zorder=5)
    ax.plot([x - radius, x + radius], [y, y], color="C1", lw=1.4, zorder=6)
    ax.plot([x, x], [y - radius, y + radius], color="k", lw=3.0, zorder=5)
    ax.plot([x, x], [y - radius, y + radius], color="C1", lw=1.4, zorder=6)
    handles.append(Line2D([0], [0], color="C1", lw=2.2, label=f"{APERTURE_RADIUS_ARCSEC:g}\" aperture"))
    handles.append(
        Line2D(
            [0],
            [0],
            color="C1",
            lw=2.0,
            ls="--",
            label=f"sky {ANNULUS_ARCSEC[0]:g}–{ANNULUS_ARCSEC[1]:g}\"",
        )
    )
    ax.annotate(
        center_label,
        (x, y),
        textcoords="offset points",
        xytext=(6, 6),
        color="w",
        fontsize=8,
        zorder=7,
        bbox={"boxstyle": "round,pad=0.15", "fc": "k", "ec": "C1", "alpha": 0.8},
    )

    try:
        if catalog is not None and len(catalog) > 0:
            cx = catalog["x"].to_numpy(dtype=float)
            cy = catalog["y"].to_numpy(dtype=float)
            close = catalog["sep_arcsec"].to_numpy(dtype=float) <= ANNULUS_ARCSEC[1]
            extended = catalog["extended"].to_numpy().astype(bool)
            far = ~close

            def _marks(mask, style, color, size):
                if not np.any(mask):
                    return
                ax.plot(
                    cx[mask],
                    cy[mask],
                    style,
                    color="k",
                    ms=size + 2,
                    mfc="none",
                    mew=2.4,
                    zorder=5,
                )
                ax.plot(cx[mask], cy[mask], style, color=color, ms=size, mfc="none", mew=1.2, zorder=6)

            _marks(far & ~extended, "+", "c", 7)
            _marks(far & extended, "s", "c", 6)
            _marks(close & ~extended, "+", "m", 8)
            _marks(close & extended, "s", "m", 7)
            handles.append(Line2D([0], [0], marker="+", color="c", lw=0, label="catalog"))
            handles.append(Line2D([0], [0], marker="s", color="c", lw=0, mfc="none", label="extended"))
            if np.any(close):
                handles.append(
                    Line2D([0], [0], marker="+", color="m", lw=0, label=f"within {ANNULUS_ARCSEC[1]:g}\"")
                )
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
    if handles:
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=7, frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    _log(
        f"cutout: wrote {path.name} ({path.stat().st_size} bytes) "
        f"aperture r={radius:.1f}px annulus {inner:.1f}-{outer:.1f}px at ({x:.1f}, {y:.1f})"
    )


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
    """Candidate rows to cut out.

    ``max_objects=None`` keeps every row, including a second visit of the
    same source. An integer keeps that many rows and prefers a row that
    has a SCAT host. ``names`` limits the TNS names before that cap.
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


def verification_cutouts(
    missions,
    candidates,
    transient_matches,
    host_matches,
    outdir,
    names=None,
    max_objects=1,
    size_arcsec=DEFAULT_CUTOUT_ARCSEC,
    save_asdf=False,
):
    """Lite cutouts for each selected candidate row, one coadd at a time.

    PNGs go to ``outdir/cutouts``. The file name includes the filter and
    visit so a second visit does not overwrite the first. Full ASDF is
    written only when ``save_asdf`` is true. Non-detections get an
    image-unit 5-sigma limit and a blank AB mag. Catalog fluxes are not
    replaced.
    """
    outdir = Path(outdir)
    targets = select_cutout_targets(candidates, names=names, max_objects=max_objects)
    if targets is None or len(targets) == 0:
        print("no cutout targets")
        return transient_matches, host_matches

    size_pix = max(int(round(size_arcsec / NOMINAL_PIXEL_SCALE_ARCSEC)), 8)
    labels = [
        f"{name}:{visit}"
        for name, visit in zip(targets["tns_name"].astype(str), targets["visit_id"].astype(str))
    ]
    _log(f"cutout: start n={len(targets)} targets={labels} size_pix={size_pix} outdir={outdir}")
    for record in targets.itertuples(index=False):
        fileset_rows = _match_source_rows(transient_matches, record.tns_name, visit_id=record.visit_id)
        if len(fileset_rows) == 0 or not str(fileset_rows.iloc[0]["fileset"]):
            _log(f"cutout: {record.tns_name} {record.visit_id}: no fileset, skipping")
            continue
        fileset = str(fileset_rows.iloc[0]["fileset"])
        _log(f"cutout: {record.tns_name} fileset={fileset}")
        try:
            # Use the fileset already chosen for the catalog, not a second guess.
            _log(f"cutout: {record.tns_name} query_criteria")
            one_row = _query_criteria(
                missions, fileSetName=fileset, select_cols=list(_SELECT_COLS)
            )
            if one_row is None or len(one_row) == 0:
                _log(f"cutout: {record.tns_name} no dataset row for {fileset}")
                continue
            _log(f"cutout: {record.tns_name} dataset rows={len(one_row)}")
            _log(f"cutout: {record.tns_name} coadd product list")
            uri = _coadd_uri(missions, one_row)
            _log(f"cutout: {record.tns_name} coadd={_uri_label(uri)}")
            from astropy.coordinates import SkyCoord
            import astropy.units as u

            coordinates = [SkyCoord(record.ra, record.dec, unit=u.deg)]
            roles = ["transient"]
            if _has_host(record):
                coordinates.append(SkyCoord(record.host_ra, record.host_dec, unit=u.deg))
                roles.append("host")
            coord_arg = coordinates if len(coordinates) > 1 else coordinates[0]
            made = _open_cutout(uri, coord_arg, size_pix)
            arrays = _cutout_arrays(made)
            # A batch that drops an off-image coordinate would shift the labels.
            # Cut those positions one at a time instead of guessing the order.
            if len(arrays) != len(roles):
                _log(
                    f"cutout: {record.tns_name} got {len(arrays)} of {len(roles)}; "
                    "retrying one coordinate at a time"
                )
                arrays = []
                for coord in coordinates:
                    one = _open_cutout(uri, coord, size_pix)
                    got = _cutout_arrays(one)
                    arrays.append(got[0] if len(got) == 1 else None)
            asdf_note = _write_asdf(made, outdir / "cutouts" / record.tns_name) if save_asdf else ""
            catalog = None
            catalog_file = ""
            if "catalog_file" in fileset_rows.columns:
                catalog_file = str(fileset_rows.iloc[0]["catalog_file"] or "")
            if not catalog_file or catalog_file.lower() == "nan":
                catalog_file = _product_filename(
                    missions, one_row, "_cat", band=filter_name(getattr(record, "filters", ""))
                ) or ""
            if catalog_file:
                try:
                    _log(f"cutout: {record.tns_name} catalog {catalog_file}")
                    catalog = load_catalog_columns(missions, catalog_file)
                    _log(f"cutout: {record.tns_name} catalog rows={len(catalog)}")
                except Exception as exc:
                    catalog = None
                    _log(
                        f"cutout: {record.tns_name} catalog markers skipped: "
                        f"{type(exc).__name__}: {exc}"
                    )
            else:
                _log(f"cutout: {record.tns_name} no catalog file; source markers skipped")
            for role, cut in zip(roles, arrays):
                if cut is None:
                    _log(f"cutout: {record.tns_name} {role} missing")
                    continue
                raw = getattr(cut, "data", None)
                if raw is None:
                    raw = cut
                _log(
                    f"cutout: {record.tns_name} {role} "
                    f"object={type(cut).__name__} data={type(raw).__name__} "
                    f"shape={getattr(raw, 'shape', None)} dtype={getattr(raw, 'dtype', None)}"
                )
                data = _float_image(raw)
                _log(f"cutout: {record.tns_name} {role} float image {data.shape} {data.dtype}")
                position = _cutout_position(cut, data.shape)
                _log(f"cutout: {record.tns_name} {role} aperture at {position}")
                measurement = measure_aperture(data, position)
                band = filter_name(getattr(record, "filters", "")) or "band"
                png = outdir / "cutouts" / f"{record.tns_name}_{band}_{record.visit_id}_{role}.png"
                center_ra = record.host_ra if role == "host" else record.ra
                center_dec = record.host_dec if role == "host" else record.dec
                center_label = "host" if role == "host" else "source"
                shift, wcs_err = _anchor_shift(cut, center_ra, center_dec, position)
                if wcs_err:
                    _log(f"cutout: {record.tns_name} {role} WCS failed: {wcs_err}")
                else:
                    _log(
                        f"cutout: {record.tns_name} {role} WCS type={type(getattr(cut, 'wcs', None)).__name__} "
                        f"shift=({shift[0]:.2f}, {shift[1]:.2f}) px"
                    )
                other = None
                if role == "host":
                    state, marker = _marker_if_inside(
                        cut, data.shape, record.ra, record.dec, "source", shift=shift
                    )
                elif _has_host(record):
                    state, marker = _marker_if_inside(
                        cut, data.shape, record.host_ra, record.host_dec, "host", shift=shift
                    )
                else:
                    state, marker = "none", None
                if state == "on":
                    other = marker
                    _log(f"cutout: {record.tns_name} {role} counterpart on stamp at {marker[:2]}")
                elif state == "off":
                    _log(
                        f"cutout: {record.tns_name} {role} counterpart off-chip "
                        f"at x={marker[0]:.1f} y={marker[1]:.1f}"
                    )
                elif state == "no-wcs":
                    _log(f"cutout: {record.tns_name} {role} no cutout WCS; offsets not drawn")
                overlay = None
                if state != "no-wcs" and catalog is not None:
                    nearby = _catalog_near(
                        catalog, center_ra, center_dec, size_arcsec / 2.0 + 1.0, band=band
                    )
                    overlay = _overlay_catalog(cut, data.shape, nearby, shift=shift)
                    if overlay is None:
                        _log(f"cutout: {record.tns_name} {role} no cutout WCS; catalog not drawn")
                        overlay = None
                    else:
                        n_close = int(np.count_nonzero(overlay["sep_arcsec"].to_numpy() <= ANNULUS_ARCSEC[1]))
                        _log(
                            f"cutout: {record.tns_name} {role} catalog on stamp="
                            f"{len(overlay)} within annulus={n_close}"
                        )
                title = f"{record.tns_name} {band} {role}"
                _log(f"cutout: {record.tns_name} {role} write {png.name}")
                _save_preview(
                    png,
                    data,
                    title,
                    position,
                    center_label,
                    other=other,
                    catalog=overlay,
                )
                if role == "transient":
                    _apply_limit(
                        transient_matches, record.tns_name, role, measurement, png, visit_id=record.visit_id
                    )
                else:
                    _apply_limit(
                        host_matches, record.tns_name, role, measurement, png, visit_id=record.visit_id
                    )
                _log(
                    f"cutout: {record.tns_name} {role} done "
                    f"limit={measurement['limit_value']} note={measurement.get('note') or '-'}"
                )
            if asdf_note:
                _log(asdf_note)
            del catalog
            _log(f"cutout: {record.tns_name} finished")
        except Exception as exc:
            import traceback

            _log(f"cutout: {record.tns_name} failed {type(exc).__name__}: {exc}")
            _log(traceback.format_exc())
    return transient_matches, host_matches


def main():
    """Print the default 5-source candidate list. Does not query MAST."""
    root = Path(__file__).resolve().parent
    scat = load_scat(root / "scat_dr1" / "scat_dr1_v2.0.0_sources.csv")
    visits = load_visits(root / "visit_lists")
    candidates = candidate_sources(scat, visits)
    columns = ["tns_name", "dataset", "visit_id", "sep_deg", "filters", "host_name"]
    print(candidates[columns].to_string(index=False))
    print(
        "Local footprint cut only. On the Nexus, open crossmatch.ipynb "
        "and set DO_CATALOGS = True to query MAST."
    )


if __name__ == "__main__":
    main()
