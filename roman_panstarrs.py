"""Side-by-side Pan-STARRS color and Roman WFI stamps.

The cutout cell has already written the FITS. This script reads those
files, keeps the ones with a celestial WCS, and downloads a Pan-STARRS
gri color JPEG with panstamps. The JPEG is the same angular width as
the stamp (``NAXIS * PIXSCAL``). These north-up stamps are about 30
arcsec, not the nominal 60, because the measured plate scale is about
half of 0.11 arcsec/pixel. It does not query MAST and it does not open
a coadd.

A FITS with no WCS is skipped. The JPEG is cached and reused. The
figure is Pan-STARRS on the left and Roman on the right. The figure
title is the type, name, and redshift. Phase in the Roman corner label
is the visit start minus the TNS discovery date.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.visualization import ImageNormalize, LogStretch
from astropy.wcs import WCS

from crossmatch import (
    APERTURE_RADIUS_ARCSEC,
    NOMINAL_PIXEL_SCALE_ARCSEC,
    load_tns,
    load_visits,
    visit_id_str,
)

ROOT = Path(__file__).resolve().parent

# panstamps color JPEGs are resampled to at least 1200 pixels, so a
# 4-pixel arm disappears. The arm is at least this fraction of the frame.
_TICK_LENGTH_FRAC = 0.045
_TICK_LW_HALO = 3.6
_TICK_LW = 2.2
_TICK_COLOR = "#e69f00"

_LOG = logging.getLogger("roman_rally.panstamps")
if not _LOG.handlers:
    _LOG.addHandler(logging.NullHandler())
_LOG.setLevel(logging.WARNING)


def _header_text(header, key) -> str:
    value = header.get(key)
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"", "nan", "none"}:
        return ""
    return text


def _header_float(header, key):
    try:
        number = float(header.get(key))
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number


def _name_from_path(path) -> str:
    """``{tns}_{band}_{visit}_transient.fits`` -> TNS name.

    Names in this list have no underscore. The visit id is the last field.
    """
    stem = Path(path).stem
    if stem.endswith("_transient"):
        stem = stem[: -len("_transient")]
    parts = stem.rsplit("_", 2)
    if len(parts) == 3 and parts[0]:
        return parts[0]
    return stem


def _has_celestial_wcs(header) -> bool:
    ctypes = (
        str(header.get("CTYPE1", "")).upper(),
        str(header.get("CTYPE2", "")).upper(),
    )
    if not any(item.startswith("RA") for item in ctypes):
        return False
    if not any(item.startswith("DEC") for item in ctypes):
        return False
    try:
        wcs = WCS(header)
    except Exception:
        return False
    return bool(wcs.has_celestial)


def _load_stamp(path):
    """Image and header fields, or ``(None, reason)`` when the FITS is unusable."""
    path = Path(path)
    with fits.open(path) as hdul:
        header = hdul[0].header.copy()
        data = hdul[0].data
        if data is None:
            return None, "no image"
        image = np.array(data, dtype=float)
    if image.ndim != 2:
        return None, f"image ndim is {image.ndim}"
    if not _has_celestial_wcs(header):
        return None, "no celestial WCS"
    ra = _header_float(header, "RA_OBJ")
    dec = _header_float(header, "DEC_OBJ")
    if ra is None or dec is None:
        return None, "RA_OBJ/DEC_OBJ is not finite"
    name = _header_text(header, "OBJECT") or _name_from_path(path)
    band = _header_text(header, "FILTER") or "band"
    visit = visit_id_str(_header_text(header, "VISIT"))
    x = _header_float(header, "XSRC")
    y = _header_float(header, "YSRC")
    if x is None or y is None:
        try:
            x, y = WCS(header).all_world2pix(ra, dec, 0)
            x, y = float(x), float(y)
        except Exception:
            x, y = None, None
    scale = _header_float(header, "PIXSCAL")
    if scale is None or scale <= 0:
        scale = NOMINAL_PIXEL_SCALE_ARCSEC
    return {
        "path": path,
        "image": image,
        "name": name,
        "band": band,
        "visit": visit,
        "ra": ra,
        "dec": dec,
        "x": x,
        "y": y,
        "scale": scale,
    }, ""


def select_stamps(cutout_dir, names=None):
    """FITS cutouts with a celestial WCS and a finite TNS coordinate."""
    cutout_dir = Path(cutout_dir)
    if not cutout_dir.is_dir():
        print(f"panstarrs: no cutout directory {cutout_dir}", flush=True)
        return []
    wanted = None
    if names:
        wanted = {str(name) for name in names}
    stamps = []
    for path in sorted(cutout_dir.glob("*.fits")):
        stamp, reason = _load_stamp(path)
        if stamp is None:
            print(f"panstarrs: skip {path.name}: {reason}", flush=True)
            continue
        if wanted is not None and stamp["name"] not in wanted:
            continue
        stamps.append(stamp)
    if wanted is not None:
        found = {stamp["name"] for stamp in stamps}
        for name in sorted(wanted - found):
            print(f"panstarrs: {name} has no WCS fits", flush=True)
    return stamps


def _tns_lookup(tns_path):
    """Discovery time, type, and redshift keyed by TNS name."""
    frame = load_tns(tns_path)
    if "tns_name" not in frame.columns:
        return {}, {}, {}
    frame = frame.drop_duplicates("tns_name", keep="first")
    names = frame["tns_name"].astype(str)
    if "discoverydate" in frame.columns:
        times = pd.to_datetime(frame["discoverydate"], utc=True, errors="coerce")
        discoveries = dict(zip(names, times))
    else:
        discoveries = {}
    if "type" in frame.columns:
        types = {
            name: "" if pd.isna(kind) else str(kind).strip()
            for name, kind in zip(names, frame["type"])
        }
    else:
        types = {}
    if "redshift" in frame.columns:
        redshifts = dict(zip(names, pd.to_numeric(frame["redshift"], errors="coerce")))
    else:
        redshifts = {}
    return discoveries, types, redshifts


def _redshift_text(value):
    """``0.0241`` from a catalog redshift, or None when it is missing."""
    try:
        redshift = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(redshift):
        return None
    return f"{redshift:.4f}".rstrip("0").rstrip(".")


def _sn_label(type_text) -> str:
    """``SN Ia`` from a catalog type. ``SN`` is added when it is not already there."""
    text = str(type_text or "").strip()
    if text.lower() in {"", "nan", "none"}:
        return ""
    if text.upper().startswith("SN"):
        return text
    return f"SN {text}"


def _visit_starts(visit_dir):
    visits = load_visits(visit_dir)
    times = pd.to_datetime(visits["start_utc"], utc=True, errors="coerce")
    starts = {}
    for visit_id, start in zip(visits["visit_id"], times):
        starts[visit_id_str(visit_id)] = start
    return starts


def _phase_text(name, visit, discoveries, starts):
    """``+12.3d``, or ``(None, reason)`` when a time is missing."""
    discovery = discoveries.get(str(name))
    start = starts.get(visit_id_str(visit)) if visit else None
    if discovery is None or pd.isna(discovery):
        return None, "no discovery date"
    if start is None or pd.isna(start):
        return None, "no visit start"
    days = (start - discovery).total_seconds() / 86400.0
    if not np.isfinite(days):
        return None, "phase is not finite"
    return f"{days:+.1f}d", ""


def _stamp_fov_arcsec(stamp) -> float:
    """Angular width of the stamp. ``PIXSCAL`` is arcsec per pixel."""
    ny, nx = stamp["image"].shape[:2]
    return float(max(nx, ny)) * float(stamp["scale"])


def _figure_name(name, band, visit, used) -> str:
    """``{name}_roman_panstarrs.png``. A second stamp for that name adds the filter."""
    base = f"{name}_roman_panstarrs.png"
    if base not in used:
        used.add(base)
        return base
    second = f"{name}_{band}_roman_panstarrs.png"
    if second not in used:
        used.add(second)
        return second
    third = f"{name}_{band}_{visit}_roman_panstarrs.png"
    used.add(third)
    return third


def _download_color(ra, dec, cache_dir, name, fov_arcsec):
    """Cached gri color JPEG. Returns the path, or None when the download fails."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / f"{name}_gri_{int(round(fov_arcsec))}.jpeg"
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    try:
        from panstamps.downloader import downloader
    except ImportError:
        print("panstarrs: panstamps is not installed", flush=True)
        return None
    raw = cache_dir / "raw" / str(name)
    try:
        _fits, _jpeg, color_paths = downloader(
            log=_LOG,
            downloadDirectory=str(raw),
            fits=False,
            jpeg=False,
            arcsecSize=float(fov_arcsec),
            filterSet="gri",
            color=True,
            singleFilters=False,
            ra=str(ra),
            dec=str(dec),
            imageType="stack",
        ).get()
    except Exception as exc:
        print(f"panstarrs: {name} download failed: {type(exc).__name__}: {exc}", flush=True)
        return None
    paths = [Path(item) for item in (color_paths or []) if item]
    paths = [item for item in paths if item.is_file() and item.stat().st_size > 0]
    if not paths:
        print(f"panstarrs: {name} has no Pan-STARRS color image", flush=True)
        return None
    shutil.copyfile(paths[0], dest)
    return dest


def _log_norm(image):
    """Log stretch from the 16th to the 99.5th percentile.

    The lower cut sits near the sky, so the background stays dark. A
    strong log (the default ``a=1000``) lifts that sky back to gray, so
    the stretch is milder. ``clip`` stays off: with it on, NaNs become
    the top of the scale and draw white. Sky-subtracted pixels can be
    negative, so this is not a log of the raw values.
    """
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return None
    vmin, vmax = np.percentile(finite, [16.0, 99.5])
    vmin, vmax = float(vmin), float(vmax)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin >= vmax:
        vmin = float(np.min(finite))
        vmax = float(np.max(finite))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin >= vmax:
        vmax = vmin + 1.0
    return ImageNormalize(vmin=vmin, vmax=vmax, stretch=LogStretch(a=15), clip=False)


def _inside(x, y, shape) -> bool:
    ny, nx = shape[:2]
    return bool(
        np.isfinite(x)
        and np.isfinite(y)
        and -0.5 <= x <= nx - 0.5
        and -0.5 <= y <= ny - 0.5
    )


def _right_bottom_ticks(ax, x, y, scale_arcsec, shape, origin_lower) -> bool:
    """Thick ticks just right of and just below the target.

    The gap is the 0.4 arcsec aperture plus two pixels, so the mark does
    not cover the source. ``origin_lower`` decides which way is down.
    """
    if x is None or y is None or not _inside(x, y, shape):
        return False
    ny, nx = shape[:2]
    scale = float(scale_arcsec)
    if not np.isfinite(scale) or scale <= 0:
        scale = NOMINAL_PIXEL_SCALE_ARCSEC
    gap = APERTURE_RADIUS_ARCSEC / scale + 2.0
    length = max(4.0, _TICK_LENGTH_FRAC * float(min(nx, ny)))
    y_sign = -1.0 if origin_lower else 1.0
    x = float(x)
    y = float(y)
    segments = (
        ([x + gap, x + gap + length], [y, y]),
        ([x, x], [y + y_sign * (gap + length), y + y_sign * gap]),
    )
    for xs, ys in segments:
        ax.plot(xs, ys, color="k", lw=_TICK_LW_HALO, solid_capstyle="butt", zorder=7)
        ax.plot(xs, ys, color=_TICK_COLOR, lw=_TICK_LW, solid_capstyle="butt", zorder=8)
    return True


def _corner_label(ax, text):
    """Yellow label in the upper-left of a panel, with a black stroke.

    The fill is the color name ``yellow``. The stroke is the black border
    that keeps the text readable on either image.
    """
    import matplotlib.patheffects as pe

    ax.text(
        0.02,
        0.98,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        color="yellow",
        fontsize=8.5,
        zorder=10,
        path_effects=[pe.withStroke(linewidth=3, foreground="black")],
    )


def _draw(path, jpeg, roman, figure_title, roman_label, roman_xy, roman_scale, jpeg_scale):
    jpeg_image = plt.imread(jpeg)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.4))
    fig.subplots_adjust(wspace=0.06, top=0.95, bottom=0.01)
    left, right = axes

    left.imshow(jpeg_image, interpolation="nearest")
    left.set_anchor("N")
    _corner_label(left, "Pan-STARRS Pre-discovery gri")
    ny, nx = jpeg_image.shape[:2]
    _right_bottom_ticks(left, (nx - 1) / 2.0, (ny - 1) / 2.0, jpeg_scale, jpeg_image.shape, False)

    norm = _log_norm(roman)
    cmap = plt.get_cmap("gray").copy()
    cmap.set_bad("0.5")
    right.imshow(
        np.ma.masked_invalid(roman),
        origin="lower",
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
    )
    right.set_anchor("N")
    _corner_label(right, roman_label)
    _right_bottom_ticks(right, roman_xy[0], roman_xy[1], roman_scale, roman.shape, True)

    fig.suptitle(figure_title, fontsize=12, y=0.962, va="bottom")
    for ax in axes:
        ax.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def write_comparisons(
    cutouts,
    outdir,
    tns_path,
    visit_dir,
    fov_arcsec=None,
    names=None,
    limit=None,
):
    """Write one comparison PNG per WCS cutout. Returns the paths written.

    ``fov_arcsec`` is the Pan-STARRS width. ``None`` uses each stamp's
    own angular width so the two panels show the same field.
    """
    outdir = Path(outdir)
    stamps = select_stamps(cutouts, names=names)
    print(f"panstarrs: {len(stamps)} fits with a WCS", flush=True)
    if limit is not None:
        stamps = stamps[: int(limit)]
        print(f"panstarrs: limited to {len(stamps)}", flush=True)
    if not stamps:
        print("panstarrs: nothing to write", flush=True)
        return []

    discoveries, types, redshifts = _tns_lookup(tns_path)
    starts = _visit_starts(visit_dir)
    cache = outdir / "cache"
    used = set()
    written = []
    for stamp in stamps:
        name = stamp["name"]
        label = _sn_label(types.get(name, ""))
        head = f"{label} {name}".strip() if label else name
        redshift = _redshift_text(redshifts.get(name))
        if redshift is None:
            print(f"panstarrs: {name} redshift unknown", flush=True)
            figure_title = head
        else:
            figure_title = f"{head} at z={redshift}"
        phase, reason = _phase_text(name, stamp["visit"], discoveries, starts)
        if phase is None:
            print(f"panstarrs: {name} phase unknown ({reason})", flush=True)
            roman_label = f"Roman {stamp['band']}"
        else:
            roman_label = f"Roman {stamp['band']} at {phase} after discovery"
        fov = float(fov_arcsec) if fov_arcsec is not None else _stamp_fov_arcsec(stamp)
        jpeg = _download_color(stamp["ra"], stamp["dec"], cache, name, fov)
        if jpeg is None:
            continue
        jpeg_image = plt.imread(jpeg)
        jpeg_scale = float(fov) / float(jpeg_image.shape[1])
        dest = outdir / _figure_name(name, stamp["band"], stamp["visit"], used)
        _draw(
            dest,
            jpeg,
            stamp["image"],
            figure_title,
            roman_label,
            (stamp["x"], stamp["y"]),
            stamp["scale"],
            jpeg_scale,
        )
        print(
            f"panstarrs: wrote {dest.name} ({fov:.0f} arcsec, {dest.stat().st_size} bytes)",
            flush=True,
        )
        written.append(dest)
    print(f"panstarrs: wrote {len(written)} figures in {outdir}", flush=True)
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cutouts", type=Path, default=ROOT / "products" / "tns" / "cutouts")
    parser.add_argument("--outdir", type=Path, default=ROOT / "products" / "tns" / "panstarrs")
    parser.add_argument("--tns", type=Path, default=ROOT / "tns" / "tns_list_trim.csv")
    parser.add_argument("--visits", type=Path, default=ROOT / "visit_lists")
    parser.add_argument(
        "--fov-arcsec",
        type=float,
        default=None,
        help="Pan-STARRS width in arcsec (default: the Roman stamp's angular width)",
    )
    parser.add_argument("--names", nargs="*", default=None, help="TNS names to keep")
    parser.add_argument("--limit", type=int, default=None, help="stop after this many figures")
    args = parser.parse_args(argv)
    write_comparisons(
        args.cutouts,
        args.outdir,
        args.tns,
        args.visits,
        fov_arcsec=args.fov_arcsec,
        names=args.names,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
