"""Combined Kron magnitudes for the Pan-STARRS comparison objects.

Names come from ``products/tns/panstarrs/*_roman_panstarrs.png``. Photometry
is the prompt-catalog Kron AB mag already in ``transient_matches.csv``,
the same 0.25 arcsec matches the cutouts use. This script does not query
MAST.

Points in one filter whose visit starts span less than one day are one
measurement. The magnitude is the inverse-variance mean of those Kron
magnitudes. The catalog errors set the weights. 0.1 mag is added in
quadrature after the mean, so it does not change the weights. Absolute
magnitude is that mean minus the distance modulus. The cosmology is flat
Lambda-CDM with H0=70 and Om0=0.3. There is no K-correction and no
extinction term.

Phase is days from the TNS discovery date to the inverse-variance-weighted
visit start. The summary also carries the TNS type and redshift. A missing
redshift leaves the absolute magnitude blank.

A second table, one row per visit, is written beside the summary. Its
magnitude is that visit's Kron value, with the same 0.1 mag added in
quadrature. A visit with no Kron magnitude inside the separation cut keeps
the visit id, filter, and phase, and the magnitude columns are blank.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM

from crossmatch import (
    DEFAULT_CUTOUT_MATCH_ARCSEC,
    light_curve_rows,
    load_tns,
    read_match_tables,
    visit_id_str,
    _measurement_band,
    _mjd_from_utc,
    _visit_starts,
    _within_cutout_match,
)

ROOT = Path(__file__).resolve().parent

# Added after the inverse-variance mean. Catalog errors alone are a few
# millimag and do not describe the visit-to-visit scatter.
SYS_ERR_MAG = 0.1
# A bin stays open while every later point is still within this many days
# of the first point. The combined epoch therefore spans less than a day.
BIN_DAYS = 1.0
H0 = 70.0
OM0 = 0.3

_COLUMNS = (
    "name",
    "type",
    "redshift",
    "filter",
    "phase",
    "app_mag",
    "app_mag_uncert",
    "abs_mag",
)
_VISIT_COLUMNS = ("name", "visit_id", "filter", "phase", "app_mag", "app_mag_uncert", "abs_mag")


def comparison_names(panstarrs_dir) -> list[str]:
    """TNS names that have a comparison PNG.

    ``{name}_roman_panstarrs.png`` is the usual file. A second stamp for
    the same name inserts the filter, and a third inserts the visit id.
    Names in this list have no underscore, so the name is the first field.
    """
    panstarrs_dir = Path(panstarrs_dir)
    names = []
    for path in sorted(panstarrs_dir.glob("*_roman_panstarrs.png")):
        stem = path.name[: -len("_roman_panstarrs.png")]
        name = stem.split("_", 1)[0].strip()
        if name:
            names.append(name)
    return sorted(set(names))


def _tns_by_name(tns_path) -> pd.DataFrame:
    frame = load_tns(tns_path)
    if "tns_name" not in frame.columns or len(frame) == 0:
        return frame
    return frame.drop_duplicates("tns_name", keep="first").set_index("tns_name")


def _bin_indices(mjd) -> list[list[int]]:
    """Groups whose times stay within ``BIN_DAYS`` of the group's first point."""
    mjd = np.asarray(mjd, dtype=float)
    order = np.argsort(mjd, kind="mergesort")
    groups = []
    current = []
    start = None
    for idx in order:
        if start is None or mjd[idx] - start < BIN_DAYS:
            if start is None:
                start = float(mjd[idx])
            current.append(int(idx))
        else:
            groups.append(current)
            current = [int(idx)]
            start = float(mjd[idx])
    if current:
        groups.append(current)
    return groups


def _inverse_variance(mjd, mag, err):
    """Weighted mean magnitude and time. None when no error is usable.

    The returned uncertainty already includes ``SYS_ERR_MAG``.
    """
    mjd = np.asarray(mjd, dtype=float)
    mag = np.asarray(mag, dtype=float)
    err = np.asarray(err, dtype=float)
    good = np.isfinite(mjd) & np.isfinite(mag) & np.isfinite(err) & (err > 0)
    if not np.any(good):
        return None
    weight = 1.0 / err[good] ** 2
    wsum = float(weight.sum())
    mag_w = float(np.sum(weight * mag[good]) / wsum)
    mjd_w = float(np.sum(weight * mjd[good]) / wsum)
    stat = float(np.sqrt(1.0 / wsum))
    uncert = float(np.sqrt(stat ** 2 + SYS_ERR_MAG ** 2))
    return {
        "mjd": mjd_w,
        "app_mag": mag_w,
        "app_mag_uncert": uncert,
        "n": int(good.sum()),
    }


def combine_photometry(points) -> pd.DataFrame:
    """One row per object, filter, and <1 day bin."""
    rows = []
    if points is None or len(points) == 0:
        return pd.DataFrame(columns=["tns_name", "filter", "mjd", "app_mag", "app_mag_uncert", "n"])
    for (name, band), group in points.groupby(["tns_name", "band"], sort=False):
        mjd = group["mjd"].to_numpy(dtype=float)
        mag = group["kron_abmag"].to_numpy(dtype=float)
        err = group["kron_abmag_err"].to_numpy(dtype=float)
        for indexes in _bin_indices(mjd):
            combined = _inverse_variance(mjd[indexes], mag[indexes], err[indexes])
            if combined is None:
                print(f"photometry: {name} {band} bin has no positive errors", flush=True)
                continue
            combined["tns_name"] = str(name)
            combined["filter"] = str(band)
            rows.append(combined)
            if combined["n"] > 1:
                print(
                    f"photometry: {name} {band} combined {combined['n']} points "
                    f"-> {combined['app_mag']:.3f} ± {combined['app_mag_uncert']:.3f}",
                    flush=True,
                )
    if not rows:
        return pd.DataFrame(columns=["tns_name", "filter", "mjd", "app_mag", "app_mag_uncert", "n"])
    return pd.DataFrame(rows)


def _distance_modulus(redshift) -> np.ndarray:
    """Distance modulus in magnitudes. Non-positive redshifts stay NaN."""
    z = np.asarray(redshift, dtype=float)
    mu = np.full(z.shape, np.nan)
    good = np.isfinite(z) & (z > 0)
    if not np.any(good):
        return mu
    cosmo = FlatLambdaCDM(H0=H0, Om0=OM0)
    mu[good] = np.asarray(cosmo.distmod(z[good]).value, dtype=float)
    return mu


def visit_measurements(transient, candidates, max_sep_arcsec) -> pd.DataFrame:
    """One row per visit. Magnitude stays NaN when that visit has no Kron mag.

    The cut is the same one ``light_curve_rows`` uses. The uncertainty
    includes ``SYS_ERR_MAG``, so a single-visit summary row matches this row.
    """
    columns = ["tns_name", "visit_id", "filter", "mjd", "app_mag", "app_mag_uncert"]
    if transient is None or len(transient) == 0:
        return pd.DataFrame(columns=columns)
    frame = transient.copy()
    frame["tns_name"] = frame["tns_name"].astype(str)
    frame["visit_id"] = frame["visit_id"].map(visit_id_str)
    if "match_sep_arcsec" in frame.columns:
        frame["match_sep_arcsec"] = pd.to_numeric(frame["match_sep_arcsec"], errors="coerce")
        frame = frame.sort_values("match_sep_arcsec", kind="mergesort", na_position="last")
    frame = frame.drop_duplicates(["tns_name", "visit_id"], keep="first")
    starts = _visit_starts(candidates)
    frame = frame.merge(starts, on=["tns_name", "visit_id"], how="left")
    frame["mjd"] = _mjd_from_utc(frame["start_utc"]) if "start_utc" in frame.columns else np.nan

    detected = _within_cutout_match(frame, max_sep_arcsec).to_numpy()
    mag = (
        pd.to_numeric(frame["kron_abmag"], errors="coerce").to_numpy(dtype=float)
        if "kron_abmag" in frame.columns
        else np.full(len(frame), np.nan)
    )
    err = (
        pd.to_numeric(frame["kron_abmag_err"], errors="coerce").to_numpy(dtype=float)
        if "kron_abmag_err" in frame.columns
        else np.full(len(frame), np.nan)
    )
    has_mag = detected & np.isfinite(mag)
    usable_err = has_mag & np.isfinite(err) & (err > 0)
    uncert = np.full(len(frame), np.nan)
    uncert[usable_err] = np.sqrt(err[usable_err] ** 2 + SYS_ERR_MAG ** 2)
    app = np.where(has_mag, mag, np.nan)

    if "optical_element" in frame.columns:
        optical = frame["optical_element"].tolist()
    else:
        optical = [""] * len(frame)
    if "filters" in frame.columns:
        filters = frame["filters"].tolist()
    else:
        filters = [""] * len(frame)
    no_time = int(pd.isna(frame["mjd"]).sum())
    if no_time:
        print(f"photometry: {no_time} visits have no start time", flush=True)
    n_blank = int((~has_mag).sum())
    print(f"photometry: {len(frame)} visits, {n_blank} without a Kron magnitude", flush=True)
    return pd.DataFrame(
        {
            "tns_name": frame["tns_name"].to_numpy(),
            "visit_id": frame["visit_id"].to_numpy(),
            "filter": [_measurement_band(opt, filt) for opt, filt in zip(optical, filters)],
            "mjd": frame["mjd"].to_numpy(dtype=float),
            "app_mag": app,
            "app_mag_uncert": uncert,
        }
    )


def absolute_magnitudes(combined, tns, with_visit=False, warn=True) -> pd.DataFrame:
    """Apparent magnitudes plus phase and absolute magnitude.

    ``abs_mag`` is blank when the redshift is missing or not positive, and
    when the apparent magnitude is blank. ``phase`` is blank when the
    discovery date does not parse. ``with_visit`` keeps ``visit_id``.
    The summary, not the visit table, also keeps the TNS type and redshift.
    """
    columns = list(_VISIT_COLUMNS if with_visit else _COLUMNS)
    if len(combined) == 0:
        return pd.DataFrame(columns=columns)
    names = combined["tns_name"].astype(str)
    types = []
    redshift = []
    discovery = []
    for name in names:
        if name not in tns.index:
            types.append("")
            redshift.append(np.nan)
            discovery.append(pd.NaT)
            continue
        row = tns.loc[name]
        kind = row["type"] if "type" in tns.columns else ""
        if pd.isna(kind):
            kind = ""
        kind = str(kind).strip()
        if kind.lower() in {"nan", "none"}:
            kind = ""
        types.append(kind)
        redshift.append(row["redshift"] if "redshift" in tns.columns else np.nan)
        discovery.append(row["discoverydate"] if "discoverydate" in tns.columns else pd.NaT)
    redshift = np.asarray(redshift, dtype=float)
    discovery_mjd = _mjd_from_utc(pd.Series(discovery))
    phase = combined["mjd"].to_numpy(dtype=float) - discovery_mjd.to_numpy(dtype=float)
    mu = _distance_modulus(redshift)
    app = combined["app_mag"].to_numpy(dtype=float)
    table = {
        "name": names.to_numpy(),
        "filter": combined["filter"].to_numpy(),
        "phase": phase,
        "app_mag": app,
        "app_mag_uncert": combined["app_mag_uncert"].to_numpy(dtype=float),
        "abs_mag": app - mu,
    }
    if with_visit:
        table["visit_id"] = combined["visit_id"].map(visit_id_str).to_numpy()
    else:
        table["type"] = np.asarray(types)
        table["redshift"] = redshift
    table = pd.DataFrame(table).loc[:, columns]
    if warn:
        missing_z = ~np.isfinite(redshift) | (redshift <= 0)
        missing_phase = ~np.isfinite(table["phase"].to_numpy(dtype=float))
        for name in sorted(set(table.loc[missing_z, "name"].astype(str))):
            print(f"photometry: {name} has no redshift; absolute mag left blank", flush=True)
        for name in sorted(set(table.loc[missing_phase, "name"].astype(str))):
            print(f"photometry: {name} has no discovery date; phase left blank", flush=True)
    sort_by = ["name", "phase", "visit_id"] if with_visit else ["name", "filter", "phase"]
    return table.sort_values(sort_by, kind="mergesort").reset_index(drop=True)


def _round_mags(table) -> pd.DataFrame:
    for column, digits in (("phase", 3), ("app_mag", 4), ("app_mag_uncert", 4), ("abs_mag", 4)):
        if column in table.columns:
            table[column] = table[column].round(digits)
    return table


def write_photometry(
    panstarrs_dir,
    products,
    tns_path,
    candidates_path,
    out_path,
    visits_path,
    max_sep_arcsec=DEFAULT_CUTOUT_MATCH_ARCSEC,
) -> pd.DataFrame:
    """Write the combined table and the visit table. Returns the summary."""
    names = comparison_names(panstarrs_dir)
    print(f"photometry: {len(names)} comparison objects", flush=True)
    out_path = Path(out_path)
    visits_path = Path(visits_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not names:
        print("photometry: no comparison figures", flush=True)
        empty = pd.DataFrame(columns=list(_COLUMNS))
        empty.to_csv(out_path, index=False)
        pd.DataFrame(columns=list(_VISIT_COLUMNS)).to_csv(visits_path, index=False)
        return empty

    wanted = set(names)
    transient, _host = read_match_tables(products)
    transient = transient.loc[transient["tns_name"].astype(str).isin(wanted)].copy()
    candidates = pd.read_csv(
        candidates_path,
        dtype={"visit_id": str, "tns_name": str},
        usecols=["tns_name", "visit_id", "start_utc"],
    )
    candidates = candidates.loc[candidates["tns_name"].isin(wanted)]
    points = light_curve_rows(
        transient,
        candidates,
        max_sep_arcsec=max_sep_arcsec,
        min_points=1,
    )
    found = set(points["tns_name"].astype(str)) if len(points) else set()
    for name in sorted(wanted - found):
        print(f"photometry: {name} has no Kron magnitude inside the separation cut", flush=True)

    tns = _tns_by_name(tns_path)
    table = _round_mags(absolute_magnitudes(combine_photometry(points), tns))
    visits = _round_mags(
        absolute_magnitudes(
            visit_measurements(transient, candidates, max_sep_arcsec),
            tns,
            with_visit=True,
            warn=False,
        )
    )
    table.to_csv(out_path, index=False, na_rep="")
    visits.to_csv(visits_path, index=False, na_rep="")
    print(f"photometry: wrote {len(table)} rows to {out_path}", flush=True)
    print(f"photometry: wrote {len(visits)} visit rows to {visits_path}", flush=True)
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panstarrs", type=Path, default=ROOT / "products" / "tns" / "panstarrs")
    parser.add_argument("--products", type=Path, default=ROOT / "products" / "tns")
    parser.add_argument("--candidates", type=Path, default=ROOT / "products" / "tns" / "candidates.csv")
    parser.add_argument("--tns", type=Path, default=ROOT / "tns" / "tns_list_trim.csv")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "products" / "tns" / "panstarrs" / "photometry.csv",
    )
    parser.add_argument(
        "--visits",
        type=Path,
        default=ROOT / "products" / "tns" / "panstarrs" / "photometry_visits.csv",
    )
    args = parser.parse_args(argv)
    write_photometry(
        args.panstarrs,
        args.products,
        args.tns,
        args.candidates,
        args.out,
        args.visits,
    )


if __name__ == "__main__":
    main()
