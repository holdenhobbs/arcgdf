"""Checks and conversions that don't need ArcGIS."""
import datetime as dt
import uuid

import numpy as np
import pandas as pd
import shapely

INTS = {"SmallInteger": ("Int16", 2**15), "Integer": ("Int32", 2**31), "BigInteger": ("Int64", 2**53)}
FLOATS = {"Single": "float32", "Double": "float64"}
SHAPES = {0: "Point", 1: "Polyline", 2: "Polyline", 3: "Polygon", 4: "Multipoint", 5: "Polyline", 6: "Polygon"}


def text_length(text):
    """Length as ArcGIS counts it, where an emoji is two characters."""
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def _first_bad(values, bad):
    return repr(values[np.asarray(bad, dtype=bool)].iloc[0])


def fit(series, field):
    """Return the values as the field stores them, or raise ValueError if they don't fit."""
    kind, name = field["type"], field["name"]
    if isinstance(series.dtype, pd.CategoricalDtype):
        series = series.astype(series.cat.categories.dtype if not series.isna().any() else object)
    empty = series.isna()
    if empty.any() and not field.get("nullable", True):
        raise ValueError(f"{name} can't be empty, but {int(empty.sum())} rows have no value.")
    full = series[~empty]

    if kind in INTS or kind in FLOATS:
        if not len(full):
            return pd.Series(pd.NA if kind in INTS else np.nan, index=series.index,
                             dtype=INTS[kind][0] if kind in INTS else FLOATS[kind])
        if not pd.api.types.is_numeric_dtype(full.dtype):
            bad = [not isinstance(v, (int, float, np.number, np.bool_)) for v in full]
            if any(bad):
                raise ValueError(f"{name} holds numbers, but the data has {_first_bad(full, bad)}.")
        if kind in INTS:
            dtype, limit = INTS[kind]
            whole = full.astype("Int64") if pd.api.types.is_integer_dtype(full.dtype) or \
                pd.api.types.is_bool_dtype(full.dtype) else full.astype("float64")
            bad = (whole % 1 != 0) | (whole >= limit) | (whole < -limit)
            if bad.any():
                raise ValueError(f"{name} holds whole numbers below {limit:,}, but the data has {_first_bad(full, bad)}.")
            return whole.astype("Int64").reindex(series.index).astype(dtype)
        numbers = full.astype("float64")
        bad = ~np.isfinite(numbers) | (numbers.abs() > np.finfo(FLOATS[kind]).max)
        if bad.any():
            raise ValueError(f"{name} can't store {_first_bad(full, bad)}.")
        if kind == "Single" and not field.get("loose"):
            bad = (numbers % 1 == 0) & (numbers.astype("float32").astype("float64") != numbers)
            if bad.any():
                raise ValueError(f"{name} can't store {_first_bad(full, bad)} exactly, because it's a float field.")
        return numbers.reindex(series.index).astype(FLOATS[kind])

    if kind in ("Date", "DateOnly"):
        if full.dtype.kind != "M" and not isinstance(full.dtype, pd.DatetimeTZDtype):
            bad = [not isinstance(v, (dt.date, np.datetime64)) for v in full]
            if any(bad):
                raise ValueError(f"{name} holds dates, but the data has {_first_bad(full, bad)}. Use pd.to_datetime() first.")
        try:
            dates = pd.to_datetime(full) if len(full) else pd.Series([], dtype="datetime64[ms]", index=full.index)
            if dates.dt.tz is not None:
                if any(v.utcoffset() for v in dates):
                    raise ValueError
                dates = dates.dt.tz_localize(None)
        except (ValueError, TypeError, AttributeError):
            raise ValueError(f"{name} holds dates without a time zone, but the data has one. "
                             "Use .dt.tz_convert() or .dt.tz_localize(None) first.") from None
        if not field.get("loose"):
            unit = {"DateOnly": "D"}.get(kind, "ms" if field.get("precision") == 1 else "s")
            bad = dates != dates.dt.floor(unit)
            if bad.any():
                raise ValueError(f"{name} holds dates to the {dict(D='day', s='second', ms='millisecond')[unit]}, but the data "
                                 f"has {_first_bad(dates, bad)}. Use .dt.floor({unit!r}) first.")
        return dates.astype("datetime64[ms]").reindex(series.index)

    out = full.astype(object)
    if kind == "String":
        bad = [not isinstance(v, str) for v in out]
        if any(bad):
            raise ValueError(f"{name} holds text, but the data has {_first_bad(out, bad)}.")
        bad = ["\0" in v for v in out]
        if any(bad):
            raise ValueError(f"{name} can't store text with a null character, such as {_first_bad(out, bad)}.")
        bad = [text_length(v) > field["length"] for v in out]
        if any(bad):
            raise ValueError(f"{name} holds up to {field['length']} characters, but the data has {_first_bad(out, bad)}.")
    elif kind in ("Guid", "GlobalID"):
        try:
            out = out.map(lambda v: "{%s}" % str(uuid.UUID(str(v))).upper())
        except ValueError:
            raise ValueError(f"{name} holds GUIDs, but the data has something else.") from None
    elif kind == "TimeOnly":
        bad = [not isinstance(v, dt.time) or (v.microsecond > 0 and not field.get("loose")) for v in out]
        if any(bad):
            raise ValueError(f"{name} holds times to the second, but the data has {_first_bad(out, bad)}.")
    elif kind == "TimestampOffset":
        try:
            out = pd.Series([v.to_pydatetime() if isinstance(v, pd.Timestamp) else v if isinstance(v, dt.datetime)
                             else dt.datetime.fromisoformat(v) for v in out], index=out.index, dtype=object)
            if any(v.tzinfo is None or (v.microsecond and not field.get("loose")) for v in out):
                raise ValueError
        except (ValueError, TypeError):
            raise ValueError(f"{name} holds dates with a time zone, to the second, but the data has something else.") from None
    elif kind == "Blob":
        bad = [not isinstance(v, (bytes, bytearray, memoryview)) for v in out]
        if any(bad):
            raise ValueError(f"{name} holds binary data, but the data has {_first_bad(out, bad)}.")
        out = out.map(bytes)
    return out.reindex(series.index)


def infer(series):
    """Choose a field for a column that has no saved settings."""
    name, full = str(series.name), series.dropna()
    field = {"name": name, "alias": name, "length": 0, "nullable": True}
    kind = pd.api.types.infer_dtype(full, skipna=True)
    if kind == "categorical":
        kind = pd.api.types.infer_dtype(full.astype(object))
    if kind == "empty":
        kind = {"i": "integer", "u": "integer", "f": "floating", "b": "boolean", "M": "datetime64"}.get(
            getattr(series.dtype, "kind", "O"), "string")
    if kind == "boolean":
        field["type"] = "SmallInteger"
    elif kind == "integer":
        field["type"] = "BigInteger" if len(full) and max(abs(int(full.max())), abs(int(full.min()))) >= 2**31 else "Integer"
    elif kind in ("floating", "mixed-integer-float"):
        field["type"] = "Single" if str(series.dtype).lower() == "float32" else "Double"
    elif kind == "string":
        field.update(type="String", length=max([255, *full.map(text_length)]))
    elif kind in ("datetime64", "datetime"):
        if any(v.utcoffset() for v in full):
            field["type"] = "TimestampOffset"
        else:
            field.update(type="Date", precision=int(any(v.microsecond for v in full)))
    elif kind in ("date", "time", "bytes"):
        field["type"] = {"date": "DateOnly", "time": "TimeOnly", "bytes": "Blob"}[kind]
    else:
        raise ValueError(f"Column {name!r} holds {kind} values, which a geodatabase can't store. "
                         "Convert or drop it first.")
    return field


def to_python(series):
    """Turn fitted values into plain Python values for an ArcPy cursor, with None for empty."""
    if series.dtype.kind == "M":
        values = [None if pd.isna(v) else v.to_pydatetime() for v in series]
    else:
        values = [None if m else v for v, m in zip(series.astype(object).tolist(), series.isna())]
    return values


def different(new, old):
    """True where two columns of fitted values differ. Empty equals empty."""
    a, b = new.isna().to_numpy(), old.isna().to_numpy()
    out, both = a != b, ~a & ~b
    pairs = list(zip(new[both].astype(object), old[both].astype(object)))
    if any(getattr(p, "tzinfo", None) for p, _ in pairs):  # the same moment in another time zone is a change too
        out[both] = [p != q or p.utcoffset() != q.utcoffset() for p, q in pairs]
    else:
        out[both] = [p != q for p, q in pairs]
    return out


def label_pairs(codes):
    """[(code, label)] with every label unique, so labels can always be turned back into codes."""
    names = [d for _, d in codes]
    return [(c, d if names.count(d) == 1 else f"{d} ({c})") for c, d in codes]


def to_labels(series, codes, unlisted=None):
    """Descriptions in place of codes. Values that aren't on the list are shown as they are, and noted in unlisted."""
    if not codes:  # this subtype has no list
        return series.astype(object)
    lookup = dict(label_pairs(codes))
    taken, out = set(lookup.values()), []
    for v in series.astype(object):
        if pd.isna(v):
            out.append(None)
            continue
        if v not in lookup:
            lookup[v] = f"{v} (not on the list)" if str(v) in taken else str(v)
        if unlisted is not None and v not in dict(codes) and [v, lookup[v]] not in unlisted:
            unlisted.append([v, lookup[v]])
        out.append(lookup[v])
    return pd.Series(out, index=series.index, dtype=object)


def from_labels(series, codes, name, unlisted=()):
    """Codes in place of descriptions. Codes themselves are accepted too."""
    if not codes:
        return series.astype(object)
    pairs = label_pairs(codes)
    lookup = {}
    for c, label in [*unlisted, *pairs]:
        lookup |= {c: c, str(c): c}
    lookup |= {label: c for c, label in [*unlisted, *pairs]}
    bad = [not pd.isna(v) and v not in lookup for v in series]
    if any(bad):
        raise ValueError(f"{_first_bad(series, bad)} isn't one of the choices for {name}: "
                         + ", ".join(d for _, d in pairs[:12]) + ("..." if len(pairs) > 12 else ""))
    return pd.Series([None if pd.isna(v) else lookup[v] for v in series], index=series.index, dtype=object)


def off_list(series, codes):
    allowed = {c for c, _ in codes}
    return pd.Series([bool(codes) and not pd.isna(v) and v not in allowed for v in series.astype(object)],
                     index=series.index, dtype=object)


def check_shapes(shapes, trusted=()):
    """Refuse shapes that ArcGIS would change or choke on. Trusted ones came from ArcGIS as they are."""
    real = shapes[~(shapely.is_missing(shapes) | shapely.is_empty(shapes))]
    for has, thing in ((shapely.has_z(real), "elevations"), (shapely.has_m(real), "measures")):
        if has.any() and not has.all():
            raise ValueError(f"Some shapes have {thing} and others don't. Use force_2d() or give them all {thing}.")
    known = {id(s) for s in trusted}
    areas = real[np.isin(shapely.get_type_id(real), (3, 6)) & np.array([id(s) not in known for s in real], dtype=bool)]
    reasons = shapely.is_valid_reason(areas[~shapely.is_valid(areas)])
    crossed = [r for r in reasons if r.startswith("Self-intersection")]
    if crossed:  # ArcPy accepts these, then crashes Python when the layer is read
        raise ValueError(f"{len(crossed)} polygons cross themselves, the first at {crossed[0].split('[')[-1].rstrip(']')}. "
                         'Fix them first with make_valid(method="structure", keep_collapsed=False).')


def shape_type(geometry):
    """The one geodatabase shape type that holds every geometry, or None if all are empty."""
    ids = set(shapely.get_type_id(geometry[~(shapely.is_missing(geometry) | shapely.is_empty(geometry))]).tolist())
    if 7 in ids:
        raise ValueError("The data has geometry collections, which a geodatabase can't store. "
                         "Use explode() and keep one shape type.")
    kinds = {SHAPES[i] for i in ids}
    if kinds == {"Point", "Multipoint"}:
        return "Multipoint"
    if len(kinds) > 1:
        raise ValueError(f"A layer holds one shape type, but the data mixes {' and '.join(sorted(kinds))}.")
    return kinds.pop() if kinds else None


def moved(new, old, tolerance):
    """True where two arrays of geometries differ by more than the tolerance, elevations included."""
    a, b = (shapely.is_missing(g) | shapely.is_empty(g) for g in (new, old))
    out = (a != b) | ~(a | b | shapely.equals_exact(new, old, tolerance))
    out |= ~a & ((shapely.has_z(new) != shapely.has_z(old)) | (shapely.has_m(new) != shapely.has_m(old)))
    same = np.flatnonzero(~out & ~a)
    if (shapely.has_z(new[same]) | shapely.has_m(new[same])).any():
        x, row = shapely.get_coordinates(new[same], return_index=True, include_z=True, include_m=True)
        y = shapely.get_coordinates(old[same], include_z=True, include_m=True)
        gap = np.abs(x[:, 2:] - y[:, 2:]) > tolerance
        gap |= np.isnan(x[:, 2:]) != np.isnan(y[:, 2:])
        out[same[np.unique(row[gap.any(axis=1)])]] = True
    return out
