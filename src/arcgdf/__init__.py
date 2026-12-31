"""Move layers between ArcGIS Pro and GeoPandas without losing their fields and settings."""
import datetime as dt
import os
import uuid
import warnings
import weakref
from collections import deque

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import shapely

from . import convert

__version__ = "0.1.0"
__all__ = ["read", "write", "update"]

ADD_TYPES = {"String": "TEXT", "SmallInteger": "SHORT", "Integer": "LONG", "BigInteger": "BIGINTEGER",
             "Single": "FLOAT", "Double": "DOUBLE", "Date": "DATE", "DateOnly": "DATEONLY", "TimeOnly": "TIMEONLY",
             "TimestampOffset": "TIMESTAMPOFFSET", "Guid": "GUID", "GlobalID": "GUID", "Blob": "BLOB"}
CURVE = 0x20000000  # the bit Esri sets in a shape's type when it has curves


class _Read(str):
    """The id of one read, which every copy of the data shares. It carries what update() needs to know:

    original  the data as it was read
    current   the same, with everything update() has saved from any copy since
    earlier   values that were replaced by those saves: {field: (ObjectIDs, values)}
    layer     the layer's rows as arcgdf last saw them

    It sits in the data's attrs as plain text would, and lives as long as any copy of the data does.
    """

    def __new__(cls, original, layer, settings):
        new = super().__new__(cls, uuid.uuid4().hex)
        new.original = new.current = original
        new.layer, new.settings = layer, settings
        new.earlier, new.shapes = {}, None
        _reads[str(new)] = new
        _recent.append(new)
        return new

    def owner_of(self, shape):
        """The ObjectID a shape was read with, or None if it isn't from this read."""
        if self.shapes is None:
            pairs = zip(self.original.geometry, self.original[self.settings["oid"]]) if _is_spatial(self.original) else ()
            self.shapes = {id(s): i for s, i in pairs if s is not None}
        return self.shapes.get(id(shape))

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return str, (str(self),)


_reads = weakref.WeakValueDictionary()
_recent = deque(maxlen=10)  # keeps the latest ones, so shapes can be recognised after a merge drops the attrs


def read(layer, columns=None, where=None, labels=False):
    """Read a layer or table into a GeoDataFrame (or a DataFrame if it has no shapes).

    layer    path, or the name of a layer in the open map. A selection on the layer is respected.
    columns  only read these fields.
    where    only read rows matching this SQL, such as "YEAR > 2000".
    labels   show the descriptions of dropdown lists ("Plastic") instead of their codes ("PVC").
    """
    frame, original, settings = _load(layer, columns, where, labels)
    rows = original if columns is None else _load(layer, where=where)[1]
    frame.attrs["arcgdf"] = dict(settings, read=_Read(original, rows, settings))
    return frame


def _load(layer, columns=None, where=None, labels=False):
    """The data as read() shows it, the same with codes instead of labels, and the settings."""
    import arcpy
    info, settings = _settings(layer)
    if columns is not None:
        columns = [columns] if isinstance(columns, str) else list(columns)
        known = {f["name"].lower(): f for f in settings["fields"]}
        missing = [c for c in columns if c.lower() not in known and c != settings["oid"]]
        if missing:
            raise ValueError(f"{_name(layer)} has no field called {missing[0]!r}.")
        settings["fields"] = [known[c.lower()] for c in dict.fromkeys(columns) if c.lower() in known]
    oid, fields = settings["oid"], settings["fields"]
    # An ordinary field called OBJECTID, common in shapefiles, comes out of ArcPy's fast export as zeros,
    # or crashes Python if it holds text. So it's read on its own.
    odd = [f["name"] for f in fields if f["name"].upper() == "OBJECTID"]
    table = arcpy.da.TableToArrowTable(_ref(layer), [oid] + [f["name"] for f in fields if f["name"] not in odd], where or "")
    data = {oid: table[oid].to_pandas()}
    for field in fields:
        name = field["name"]
        if name in odd:
            found = dict(arcpy.da.SearchCursor(_ref(layer), ["OID@", name], where))
            column = pd.Series([found[i] for i in data[oid]], dtype=object)
        else:
            column = table[name].to_pandas(types_mapper=_nullable)
        data[name] = convert.fit(column, _loose(field))
    frame = original = pd.DataFrame(data)
    if labels:
        chosen, frame = _choices(settings), frame.copy()
        for name in chosen:
            settings["labels"][name] = []
            frame[name] = _translate(original, name, chosen, convert.to_labels, settings)
    if settings["shape"]:
        shapes = _read_shapes(_ref(layer), info, where, frame[oid])
        name = "geometry"
        while name in frame.columns:
            name += "_"
        shapes = gpd.GeoSeries(shapes, index=frame.index, crs=_crs(info.spatialReference))
        frame = gpd.GeoDataFrame(frame.assign(**{name: shapes}), geometry=name)
        original = gpd.GeoDataFrame(original.assign(**{name: shapes}), geometry=name)
    return frame, original.copy(), settings  # a real copy, so editing the data can't change it


def write(data, path, like=None, labels=None):
    """Write a GeoDataFrame or DataFrame to a new feature class or table.

    Field types, text lengths, aliases, defaults, dropdown lists and subtypes come from the layer
    the data was read from. New columns get a suitable field.

    like    take the settings from this layer instead. Use it if a step such as dissolve dropped them.
    labels  True if the data holds descriptions instead of codes. Known already after read(labels=True).
    """
    import arcpy
    path, parent, name, workspace = _target(path)
    if arcpy.Exists(path):
        raise FileExistsError(f"{path} already exists. Choose another name, delete it first, or use update() to edit it.")

    own = data.attrs.get("arcgdf")
    settings = _settings(like)[1] if like is not None else own
    if settings is None:
        for read_before in list(_reads.values()):
            names = {f["name"] for f in read_before.settings["fields"]}
            shared = len(names & set(data.columns))
            if shared >= 3 and shared * 2 >= len(names):
                warnings.warn(f"This data has lost the settings of {read_before.settings['source']}, so its field types "
                              "will be guessed. Add like= with that layer to keep them.", stacklevel=2)
                break
        settings = {"fields": [], "domains": {}, "subtypes": None, "shape": None, "oid": None}
    data = _index_to_columns(data)
    spatial = _is_spatial(data)
    columns = data.drop(columns=data._geometry_column_name) if spatial else data
    oid = (own or settings)["oid"]
    if oid in columns.columns:
        columns = columns.drop(columns=oid)
        if own is None:
            warnings.warn(f"The {oid} column wasn't saved, because the new layer numbers its own rows.", stacklevel=2)
    columns = _to_codes(columns, dict(settings, labels=own["labels"] if own else {}), labels, guard=own is None)

    saved = {f["name"].lower(): f for f in settings["fields"]}
    fields, values, used = [], [], {"objectid", "shape", "shape_length", "shape_area"}
    for column in columns.columns:
        series, field = columns[column], saved.get(str(column).lower())
        if isinstance(series, pd.DataFrame):
            raise ValueError(f"The data has more than one column called {column!r}.")
        if field:
            try:
                fitted = convert.fit(series, field)
            except ValueError as problem:
                field = _wider(series, field, problem)
                fitted = convert.fit(series, field)
        else:
            field = convert.infer(series)
            fitted = convert.fit(series, field)
        valid = arcpy.ValidateFieldName(field["name"], workspace)
        if valid.lower() in used:
            valid = next(v for v in (f"{valid[:60]}_{i}" for i in range(1, 10000)) if v.lower() not in used)
        if valid != field["name"]:
            warnings.warn(f"Column {column!r} was saved as {valid!r}, because of geodatabase naming rules.", stacklevel=2)
        used.add(valid.lower())
        fields.append(dict(field, name=valid, original=field["name"]))
        values.append(convert.to_python(fitted))

    token = None
    if spatial:
        shapes, before = data.geometry.to_numpy(), settings["shape"] or {}
        source = _reads.get(own["read"]) if own else None
        convert.check_shapes(shapes, source.original.geometry if source and _is_spatial(source.original) else ())
        kind = convert.shape_type(shapes)
        has_z, has_m = _has(shapes, "z").any(), _has(shapes, "m").any()
        if kind is None:  # nothing to go by except the original layer
            kind, has_z, has_m = before.get("type", "Polygon"), before.get("z", False), before.get("m", False)
        token, shapes = _shape_values(shapes, has_z, has_m)
        values.insert(0, shapes)
        reference = _reference(data.crs, settings["shape"])

    try:
        if spatial:
            arcpy.management.CreateFeatureclass(parent, name, kind.upper(), has_m="ENABLED" if has_m else "DISABLED",
                                                has_z="ENABLED" if has_z else "DISABLED", spatial_reference=reference)
            made = arcpy.Describe(path).spatialReference
            (across, up), (wanted_across, wanted_up) = _reference_parts(made), _reference_parts(reference)
            if across != wanted_across:
                raise ValueError(f"The new layer would be in {made.name}, because of its feature dataset or a setting in "
                                 "ArcGIS, but the data isn't. Use to_crs() to convert the data first.")
            if has_z and up != wanted_up:
                warnings.warn("The new layer's elevations use a different vertical coordinate system from the original, "
                              "because of its feature dataset. The values weren't converted.", stacklevel=2)
        else:
            arcpy.management.CreateTable(parent, name)
        domain = _add_fields(path, workspace, fields, settings)
        names = ([token] if spatial else []) + [f["name"] for f in fields]
        with arcpy.da.InsertCursor(path, names or ["OID@"], explicit=True) as cursor:
            for row in zip(*values) if values else ():
                cursor.insertRow(row)
        if workspace != "memory":
            _add_rules(path, fields, settings, domain)
        saved_rows = int(arcpy.management.GetCount(path)[0])
        if values and saved_rows != len(data):
            raise RuntimeError(f"Only {saved_rows} of {len(data)} rows were saved.")
    except BaseException:
        if arcpy.Exists(path):
            arcpy.management.Delete(path)
        raise


def update(data, layer, labels=None):
    """Save edits back to the layer the data was read from, and return how many rows changed.

    Only cells you changed since read() are written, so read the layer in the same Python session.
    Rows are matched by their ObjectID. Rows missing from the data are left alone, and none are
    added or deleted. Every value is checked first. Nothing is saved if a value doesn't fit, or if
    a row you edited was changed by someone else in the meantime. If saving fails halfway, the
    layer is put back as it was, unless it's in memory.

    After a merge, keep the layer's own ObjectID column. If the data lost its link to the layer, copy
    it back with merged.attrs = original.attrs. To put an old value back after saving, read the layer
    again first. Shapes that moved less than 10 times the layer's tolerance (usually 1 cm) count as
    rounding from to_crs(), and aren't saved.
    """
    info, settings = _settings(layer)
    path, oid = settings["source"], settings["oid"]
    if not _in_geodatabase(path):
        raise ValueError(f"{path} isn't in a geodatabase. For other formats, use the data's own to_file().")
    data = _index_to_columns(data)
    if oid not in data.columns:
        raise ValueError(f"The data needs its {oid} column, so each row can be matched to the layer.")
    if data[oid].isna().any() or data[oid].duplicated().any():
        raise ValueError(f"Each {oid} must appear once. A join may have repeated some rows.")
    source = _find_read(data, settings)
    if source.settings["id"] != settings["id"]:
        raise ValueError(f"{path} was rebuilt after the data was read, so its ObjectIDs may have changed. Read it again.")

    data = _to_codes(data, dict(settings, labels=source.settings["labels"]), labels)
    whole, known = _load(path)[1], {f["name"]: f for f in settings["fields"]}
    # Fields that weren't read, but are in the data now, count as read from this moment.
    extra = [n for n in data.columns if n in known]
    source.current, source.layer = (_with_columns(f, whole, extra, oid) for f in (source.current, source.layer))

    def matching(frame, problem="is missing"):
        place = pd.Index(frame[oid]).get_indexer(data[oid])
        if (place < 0).any():
            raise ValueError(f"{oid} {data[oid][place < 0].iloc[0]} {problem}.")
        return frame.iloc[place].reset_index(drop=True)

    last, now = matching(source.current, "wasn't in the data that was read"), matching(whole, f"is no longer in {path}")
    seen = matching(source.layer)
    spatial = _is_spatial(data)
    others = [c for c in data.columns if c not in known and c != oid and not (spatial and c == data._geometry_column_name)]
    if others:
        warnings.warn(f"These columns aren't in the layer, so they weren't saved: {', '.join(map(str, others))}.", stacklevel=2)

    def edited(new, name, compare):
        """Where the data was changed. Values from before an earlier save aren't changes, so they're left out."""
        differs = compare(new, last[name])
        rows, old = source.earlier.get(name, ([], None))
        place = pd.Index(data[oid]).get_indexer(rows)
        known = np.flatnonzero(place >= 0)
        known = known[differs[place[known]]]
        if len(known):
            stale = np.unique(place[known[~compare(new.iloc[place[known]], old.iloc[known])]])
            if len(stale):
                differs[stale] = False
                warnings.warn(f"{len(stale)} values of {name} weren't saved, such as in {oid} {ids[stale[0]]}. A newer value was "
                              "saved with update(), and this data still has an older one. To put an old value back, read the "
                              "layer again first.", stacklevel=3)
        return differs

    edits, changed, ids, saved = {}, np.zeros(len(data), bool), now[oid].tolist(), {}
    # Values that were already there may break the rules; new ones may not.
    fitted = {n: convert.fit(data[n], _loose(f)) for n, f in known.items() if n in data.columns}
    choices, after = _choices(settings), now.assign(**fitted)
    for name, column in fitted.items():
        field = known[name]
        differs = edited(column, name, convert.different)
        if not differs.any():
            continue
        if not field["editable"] or field["type"] == "GlobalID":
            raise ValueError(f"{name} can't be edited, but {int(differs.sum())} of its values changed.")
        convert.fit(data[name][differs], field)
        if name in choices:
            bad = differs & _translate(after, name, choices, convert.off_list, settings).to_numpy(bool)
            if bad.any():
                raise ValueError(f"{column[bad].iloc[0]!r} isn't a code on the list for {name}. If the data holds "
                                 "descriptions, add labels=True.")
        saved[name] = (differs, column)
        values = convert.to_python(column)
        for i in np.flatnonzero(differs):
            edits.setdefault(ids[i], {})[name] = values[i]
        changed |= differs

    shape_edits = {}
    if spatial and settings["shape"]:
        if (data.crs is None) != (now.crs is None):
            raise ValueError("The data has no coordinate system. Use set_crs() first." if data.crs is None else
                             "The layer has no coordinate system, but the data does.")
        if data.crs != now.crs:
            raise ValueError(f"The data is in {data.crs.name}, but the layer is in {now.crs.name}. "
                             "Use to_crs() to convert it back first.")

        tolerance = info.spatialReference.XYTolerance or 1e-9

        def moved(new, old, limit=10 * tolerance):  # converting to another coordinate system and back can move shapes a little
            return convert.moved(np.asarray(new, dtype=object), np.asarray(old, dtype=object), limit)
        shapes, name = data.geometry.to_numpy(), last.geometry.name
        differs = edited(pd.Series(shapes, dtype=object), name, moved)
        slight = int((moved(shapes, last[name], tolerance) & ~moved(shapes, last[name])).sum())
        if slight:
            warnings.warn(f"{slight} shapes moved by less than {10 * tolerance:.2g} map units, which is usually rounding from "
                          "to_crs(), so their shapes weren't saved.", stacklevel=2)
        if differs.any():
            convert.check_shapes(shapes[differs])
            kind = convert.shape_type(shapes[differs])
            allowed = {settings["shape"]["type"], None} | ({"Point"} if settings["shape"]["type"] == "Multipoint" else set())
            if kind not in allowed:
                raise ValueError(f"The layer holds {settings['shape']['type'].lower()}s, but the edited shapes "
                                 f"are {kind.lower()}s.")
            real = shapes[differs & ~(shapely.is_missing(shapes) | shapely.is_empty(shapes))]
            for stored, letter, thing in ((info.hasZ, "z", "elevations"), (info.hasM, "m", "measures")):
                if bool(stored) != bool(_has(real, letter).any()) and len(real):
                    raise ValueError(f"The layer stores {thing}, but the edited shapes have none." if stored else
                                     f"The layer can't store {thing}, but the edited shapes have them.")
            saved[name] = (differs, pd.Series(shapes, dtype=object))
            curves = len(_curved(path, info) & set(data[oid][differs]))
            if curves:
                warnings.warn(f"{curves} of the shapes you edited had true curves, which are now short straight lines.",
                              stacklevel=2)
            token, new = _shape_values(shapes[differs], info.hasZ, info.hasM)
            shape_edits = {ids[i]: {token: s} for i, s in zip(np.flatnonzero(differs), new)}
            changed |= differs

    if not changed.any():
        return 0
    for name in seen.columns.intersection(now.columns):
        spatial_column = isinstance(now[name].dtype, gpd.array.GeometryDtype)
        clash = changed & (moved(now[name], seen[name]) if spatial_column else convert.different(now[name], seen[name]))
        if clash.any():
            raise ValueError(f"{oid} {ids[np.flatnonzero(clash)[0]]} was changed in the layer after you read it ({name} is "
                             "different). Read the layer again and make your edits there.")
    _save_all(info, path, oid, edits, shape_edits)

    # Remember what was saved, and how those rows look now. ArcGIS may have filled in some fields itself.
    for name, (rows, values) in saved.items():
        replaced = [np.asarray(data[oid][rows]), last[name][rows].astype(object)]
        if name in source.earlier:
            replaced = [np.concatenate([source.earlier[name][0], replaced[0]]), pd.concat([source.earlier[name][1], replaced[1]])]
        source.earlier[name] = replaced
        source.current = _replace(source.current, oid, name, data[oid][rows], values[rows])
    fresh = _load(path)[1]
    fresh = fresh[fresh[oid].isin(data[oid][changed])]
    for name in source.layer.columns.intersection(fresh.columns):
        source.layer = _replace(source.layer, oid, name, fresh[oid], fresh[name])
    return int(changed.sum())


def _with_columns(frame, layer, names, oid):
    """Add fields that weren't read at first, as the layer had them."""
    new = {n: layer.set_index(oid)[n].reindex(frame[oid]).set_axis(frame.index) for n in names if n not in frame.columns}
    return frame.assign(**new) if new else frame


def _replace(frame, oid, name, ids, values):
    """The frame with new values in one column, for the rows with these ObjectIDs."""
    place = pd.Index(frame[oid]).get_indexer(ids)
    column = frame[name].to_numpy(dtype=object, copy=True)
    column[place] = pd.Series(values).to_numpy(dtype=object)
    if isinstance(frame[name].dtype, gpd.array.GeometryDtype):
        return frame.assign(**{name: gpd.GeoSeries(column, index=frame.index, crs=frame[name].crs)})
    return frame.assign(**{name: pd.Series(column, index=frame.index, dtype=object).astype(frame[name].dtype)})


def _save_all(info, path, oid, edits, shape_edits):
    """Write everything, or nothing."""
    import arcpy
    workspace = _workspace(info.path)
    editor = None if workspace == "memory" else arcpy.da.Editor(
        workspace, multiuser_mode=bool(getattr(info, "isVersioned", False)))
    if editor:
        editor.startEditing(False)
        editor.startOperation()
    try:
        _save(path, oid, edits)
        # Shapes are saved on their own, so curves in rows without shape edits stay curves.
        _save(path, oid, shape_edits)
    except BaseException:
        if editor:
            editor.abortOperation()
            editor.stopEditing(False)
        raise
    if editor:
        editor.stopOperation()
        editor.stopEditing(True)


def _find_read(data, settings):
    """The read that this data came from, once it's certain that every row is where it belongs."""
    path, oid = settings["source"], settings["oid"]
    own, reads, owners = data.attrs.get("arcgdf"), list(_reads.values()), {}
    if _is_spatial(data):  # merges and joins keep the very same shape objects, so each one shows where its row came from
        for shape, row in zip(data.geometry, data[oid]):
            for source in reads if shape is not None else ():
                owner = source.owner_of(shape)
                here = os.path.normcase(source.settings["source"]) == os.path.normcase(path)
                if owner is not None and (here or not own):  # with the settings intact, another layer's shape is a real edit
                    owners[source] = source
                    if owner != row and here:
                        raise ValueError(f"The shape beside {oid} {row} was read from {oid} {owner}. If a merge brought in another "
                                         f"{oid} column, keep the layer's own. To give a row another row's "
                                         "shape on purpose, copy it with shapely.from_wkb(shape.wkb).")
    if own:
        if os.path.normcase(own["source"]) != os.path.normcase(path):
            raise ValueError(f"This data was read from {own['source']}, not from {path}. "
                             "The same row can have a different ObjectID in each.")
        if own["read"] not in _reads:
            raise ValueError("This data was read in another Python session, so there's no way to tell what you changed. "
                             "Read the layer again and make the edits there.")
        owners[own["read"]] = _reads[own["read"]]
    if len(owners) > 1:
        raise ValueError("This data mixes rows or shapes from more than one read. Update each part on its own.")
    if not owners:
        raise ValueError(f"This data lost its link to the layer, probably in a merge. Keep the layer's own {oid} column in the "
                         "merge, then copy the link from the data you read: merged.attrs = original.attrs")
    source = next(iter(owners.values()))
    if os.path.normcase(source.settings["source"]) != os.path.normcase(path):
        raise ValueError(f"This data was read from {source.settings['source']}, not from {path}. "
                         "The same row can have a different ObjectID in each.")
    return source


def _save(path, oid, edits):
    import arcpy
    names = list(dict.fromkeys(n for row in edits.values() for n in row))
    if not names:
        return
    left = set(edits)
    where = f"{oid} IN ({','.join(map(str, edits))})" if len(edits) <= 500 else None
    with arcpy.da.UpdateCursor(path, ["OID@"] + names, where, explicit=True) as cursor:
        for row in cursor:
            if row[0] in left:
                left.remove(row[0])
                new = edits[row[0]]
                cursor.updateRow([row[0]] + [new[n] if n in new else v for n, v in zip(names, row[1:])])
    if left:
        raise RuntimeError(f"{len(left)} rows couldn't be saved.")


def _is_spatial(data):
    return isinstance(data, gpd.GeoDataFrame) and data._geometry_column_name in data.columns


def _index_to_columns(data):
    """Keep a named index, such as the one dissolve() makes, and drop a plain one."""
    named = [n for n in data.index.names if n is not None]
    if set(named) & set(data.columns):
        raise ValueError(f"{named[0]!r} is both the index and a column. Use reset_index(drop=True) first.")
    attrs = data.attrs
    data = data.reset_index(names=[n if n is not None else f"level_{i}" for i, n in enumerate(data.index.names)]) \
        if named else data.reset_index(drop=True)
    data.attrs = attrs
    return data


def _in_geodatabase(path):
    path = path.lower()
    return path.startswith(("memory", "in_memory")) or any(p in path for p in (".gdb", ".sde", ".geodatabase"))


def _name(layer):
    return getattr(layer, "name", None) or str(layer)


def _ref(layer):
    """ArcPy takes strings and layer objects, but not pathlib paths."""
    return os.fspath(layer) if isinstance(layer, os.PathLike) else layer


def _nullable(arrow_type):
    import pyarrow.types as t
    return pd.ArrowDtype(arrow_type) if t.is_integer(arrow_type) or t.is_date(arrow_type) else None


def _loose(field):
    """The same field without its limits, for values that are already in the layer."""
    return dict(field, nullable=True, length=float("inf"), loose=True)


def _described(layer):
    import arcpy
    try:
        return arcpy.Describe(_ref(layer))
    except OSError:
        raise FileNotFoundError(f"Can't find {_name(layer)}.") from None


def _workspace(path):
    """The geodatabase that holds a feature class or feature dataset."""
    import arcpy
    if path.lower().split(os.sep)[0].split("/")[0] in ("memory", "in_memory"):
        return "memory"
    info = arcpy.Describe(path)
    return info.path if info.dataType == "FeatureDataset" else path


def _settings(layer):
    """Describe a layer in plain values that survive being saved with the data."""
    import arcpy
    info = _described(layer)
    if not getattr(info, "hasOID", False):
        raise ValueError(f"{_name(layer)} isn't a layer or table with ObjectIDs.")
    listed = arcpy.ListFields(_ref(layer))
    if any("." in f.name for f in listed):
        raise ValueError(f"{_name(layer)} has a join. Remove the join, or export the layer first.")
    shape = getattr(info, "shapeFieldName", "") or None
    if shape and info.shapeType not in ("Point", "Multipoint", "Polyline", "Polygon"):
        raise ValueError(f"{_name(layer)} holds {info.shapeType} shapes, which GeoPandas can't.")
    measured = {getattr(info, "areaFieldName", ""), getattr(info, "lengthFieldName", "")}
    fields, dropped = [], []
    for f in listed:
        if f.type in ("OID", "Geometry") or f.name in measured:
            continue
        if f.type not in ADD_TYPES:
            dropped.append(f.name)
            continue
        fields.append({"name": f.name, "alias": f.aliasName, "type": f.type, "length": f.length,
                       "precision": f.precision, "scale": f.scale, "nullable": f.isNullable, "editable": f.editable,
                       "domain": f.domain or None, "default": _plain(f.defaultValue)})
    if dropped:
        warnings.warn(f"These fields can't be read: {', '.join(dropped)}.", stacklevel=3)

    source, domains, subtypes = info.catalogPath, {}, None
    if _in_geodatabase(source) and not source.lower().startswith(("memory", "in_memory")):
        kinds = arcpy.da.ListSubtypes(_ref(layer))
        field = next(iter(kinds.values()))["SubtypeField"] if kinds else ""
        if field:
            subtypes = {"field": field, "items": [
                {"code": code, "name": k["Name"], "default": k["Default"],
                 "values": {n: [_plain(v), d.name if d else None] for n, (v, d) in k["FieldValues"].items()}}
                for code, k in kinds.items()]}
        needed = {f["domain"] for f in fields} | {d for s in (subtypes or {"items": []})["items"] for _, d in s["values"].values()}
        if needed - {None}:
            for d in arcpy.da.ListDomains(_workspace(info.path)):
                if d.name in needed:
                    domains[d.name] = {
                        "type": d.type, "description": d.description, "split": d.splitPolicy, "merge": d.mergePolicy,
                        "codes": [[_plain(c), t] for c, t in (d.codedValues or {}).items()] if d.domainType == "CodedValue" else None,
                        "range": [_plain(v) for v in d.range] if d.range else None}
    return info, {
        "source": source, "id": getattr(info, "DSID", None), "oid": info.OIDFieldName, "fields": fields, "domains": domains, "subtypes": subtypes, "labels": {},
        "shape": {"type": info.shapeType, "z": info.hasZ, "m": info.hasM, "reference": info.spatialReference.exportToString()} if shape else None}


def _plain(value):
    return value.isoformat() if isinstance(value, (dt.date, dt.time)) else value


def _choices(settings):
    """{field: {subtype code, or None for any: [[code, description], ...]}} for fields with dropdown lists."""
    names, out = {f["name"]: f["type"] for f in settings["fields"]}, {}
    for f in settings["fields"]:
        domain = settings["domains"].get(f["domain"])
        if domain and domain["codes"] and f["type"] in ("String", "Double", *convert.INTS):
            out[f["name"]] = {None: domain["codes"]}
    kinds = settings["subtypes"]
    if kinds:
        for item in kinds["items"]:
            for name, (_, domain) in item["values"].items():
                codes = (settings["domains"].get(domain) or {}).get("codes")
                if name in names and names[name] in ("String", "Double", *convert.INTS) and codes != out.get(name, {}).get(None):
                    out.setdefault(name, {})[item["code"]] = codes or []
        if kinds["field"] in names:
            out[kinds["field"]] = {None: [[i["code"], i["name"]] for i in kinds["items"]]}
    return out


def _translate(frame, name, choices, how, settings):
    """Swap codes and descriptions in one column, using each row's own subtype where lists differ."""
    lists = choices[name]
    extra = {convert.from_labels: (name, settings["labels"].get(name, ())),
             convert.to_labels: (settings["labels"].get(name),)}.get(how, ())
    if set(lists) == {None}:
        return how(frame[name], lists[None], *extra)
    out = pd.Series(None, index=frame.index, dtype=object)
    field = settings["subtypes"]["field"]
    if field not in frame.columns:
        raise ValueError(f"The choices for {name} depend on {field}, so the data needs that column too.")
    kinds = frame[field]
    for kind in kinds.astype(object).where(kinds.notna(), None).unique():
        rows = kinds.isna() if kind is None else (kinds == kind).fillna(False)
        out[rows] = how(frame.loc[rows, name], lists.get(kind, lists.get(None, [])), *extra)
    return out


def _to_codes(frame, settings, labels, guard=False):
    choices = _choices(settings)
    if guard and labels is None:
        for name in set(choices) & set(frame.columns):
            listed = [pair for codes in choices[name].values() for pair in codes]
            wrong = set(frame[name].dropna()) & {d for _, d in listed} - {c for c, _ in listed}
            if wrong:
                raise ValueError(f"{name} holds {wrong.pop()!r}, which is a description and not a code. Add labels=True to "
                                 "save the codes, or labels=False to save it as it is.")
    chosen = list(choices) if labels else [] if labels is False else list(settings["labels"])
    chosen = [n for n in chosen if n in choices and n in frame.columns]
    if chosen:
        frame = frame.copy()
        field = settings["subtypes"]["field"] if settings["subtypes"] else None
        # The subtype itself first, because the other lists depend on it.
        for name in sorted(chosen, key=lambda n: n != field):
            frame[name] = _translate(frame, name, choices, convert.from_labels, settings)
    return frame


def _read_shapes(layer, info, where, ids):
    """Read shapes in the same order as ids.

    ArcPy's binary export is fast, but it flattens curves, drops elevations and measures, and swaps
    the outline and hole of a polygon that was stored inside out. Its text export gets the last two
    right, so those layers are read as text. Curves are first turned into short straight lines.
    """
    import arcpy
    oid, shape = info.OIDFieldName, info.shapeFieldName
    if not len(ids):
        return np.array([], dtype=object)
    curved = _curved(layer, info, where)
    found = None if info.hasZ or info.hasM else _read_binary(layer, oid, shape, where, curved)
    if found is None:
        pairs = [(i, w) for i, w in arcpy.da.SearchCursor(layer, ["OID@", "SHAPE@WKT"], where) if i not in curved]
        found = pd.Series(shapely.from_wkt([w for _, w in pairs]), index=[i for i, _ in pairs], dtype=object)
    if curved:
        straight = {i: shapely.from_wkt(s.densify("ANGLE", 1e9, 0.02).WKT)
                    for i, s in arcpy.da.SearchCursor(layer, ["OID@", "SHAPE@"], where) if i in curved}
        found = pd.concat([found.drop(list(curved), errors="ignore"), pd.Series(straight, dtype=object)])
    shapes = found.reindex(ids).to_numpy(copy=True)
    single = np.isin(shapely.get_type_id(shapes), (5, 6)) & (shapely.get_num_geometries(shapes) == 1)
    shapes[single] = shapely.get_geometry(shapes[single], 0)  # the text route makes everything multipart
    return shapes


def _curved(layer, info, where=None):
    """The ObjectIDs of shapes with true curves."""
    import arcpy
    if info.shapeType not in ("Polyline", "Polygon"):
        return set()
    oid, shape = info.OIDFieldName, info.shapeFieldName
    table = arcpy.da.TableToArrowTable(layer, [oid, shape], where or "", "ESRISHAPE")
    return {i for i, b in zip(table[oid].to_pylist(), table[shape].to_pylist())
            if b and int.from_bytes(b[:4], "little") & CURVE}


def _read_binary(layer, oid, shape, where, curved):
    """Shapes from the fast export, or None if any came out wrong."""
    import arcpy
    try:
        table = arcpy.da.TableToArrowTable(layer, [oid, shape], where or "", "WKB")
    except RuntimeError:
        return None
    raw = pd.Series(table[shape].to_pylist(), index=table[oid].to_pylist(), dtype=object).drop(list(curved))
    shapes = shapely.from_wkb(raw.to_numpy(), on_invalid="ignore")
    if (shapely.is_missing(shapes) & raw.notna()).any() or (shapely.area(shapely.get_parts(shapes)) < 0).any():
        return None
    return pd.Series(shapes, index=raw.index, dtype=object)


def _has(shapes, letter):
    """Which shapes have elevations ("z") or measures ("m")."""
    return (shapely.has_z if letter == "z" else shapely.has_m)(shapes)


def _shape_values(shapes, has_z, has_m):
    """The cursor field to use, and each shape in the form it takes."""
    shapes = np.where(shapely.is_empty(shapes), None, shapes)
    if has_z or has_m:  # ArcPy can't take these as binary
        return "SHAPE@WKT", shapely.to_wkt(shapes, rounding_precision=-1, trim=True).tolist()
    # ArcPy stores a polygon with holes inside out unless its outline runs counterclockwise.
    return "SHAPE@WKB", shapely.to_wkb(shapely.orient_polygons(shapes)).tolist()


def _crs(reference):
    if not reference or reference.name in ("", "Unknown"):
        return None
    for authority in ("EPSG", "ESRI") if reference.factoryCode else ():
        try:
            return pyproj.CRS.from_authority(authority, reference.factoryCode)
        except pyproj.exceptions.CRSError:
            pass
    return pyproj.CRS.from_wkt(reference.exportToString().split(";")[0])


def _reference_parts(reference):
    """The horizontal and vertical coordinate systems, without their precision settings."""
    if not reference or reference.name in ("", "Unknown"):
        return None, None
    across, _, up = reference.exportToString().split(";")[0].partition(",VERTCS[")
    return across, up or None


def _reference(crs, shape):
    """The ArcGIS coordinate system to write, keeping the original's precision when it hasn't changed."""
    import arcpy
    reference = arcpy.SpatialReference()
    if shape:
        reference.loadFromString(shape["reference"])
        if crs == _crs(reference):
            return reference
        reference = arcpy.SpatialReference()
    if crs is None:
        warnings.warn("The data has no coordinate system, so the new layer has none either.", stacklevel=3)
        return None
    authority = crs.to_authority()
    if authority and authority[0] in ("EPSG", "ESRI"):
        try:
            return arcpy.SpatialReference(int(authority[1]))
        except RuntimeError:
            pass
    reference.loadFromString(crs.to_wkt("WKT1_ESRI"))
    return reference


def _target(path):
    import arcpy
    path = os.fspath(path)
    if path.lower().replace("\\", "/").startswith(("memory/", "in_memory/")):
        name = os.path.basename(path)
        return "memory\\" + name, "memory", name, "memory"
    if not os.path.dirname(path) and arcpy.env.workspace:
        path = os.path.join(arcpy.env.workspace, path)
    path = os.path.abspath(path)
    parent, name = os.path.split(path)
    if not _in_geodatabase(parent):
        raise ValueError(f"{path} isn't in a geodatabase. For other formats, use the data's own to_file().")
    if not arcpy.Exists(parent):
        raise FileNotFoundError(f"Can't find {parent}.")
    workspace = _workspace(parent)
    if arcpy.ValidateTableName(name, workspace) != name:
        raise ValueError(f"{name!r} isn't a valid name in a geodatabase. "
                         f"Try {arcpy.ValidateTableName(name, workspace)!r}.")
    return path, parent, name, workspace


def _wider(series, field, problem):
    """A field with room for values that no longer fit the original one."""
    new = convert.infer(series)
    keep = new["type"] == field["type"] == "String"
    if field["type"] == new["type"] and not keep:
        new = dict(field, nullable=True)
    else:
        new = dict(new, name=field["name"], alias=field["alias"], domain=field.get("domain") if keep else None,
                   default=field.get("default") if keep else None, retyped=not keep)
    warnings.warn(f"{problem} The new layer's field was changed to fit.", stacklevel=3)
    return new


def _add_fields(path, workspace, fields, settings):
    import arcpy
    in_memory = workspace == "memory"
    domains = {}

    def domain(name):
        if not name or in_memory or name not in settings["domains"]:
            return None
        if name not in domains:
            domains[name] = _domain(workspace, name, settings["domains"][name])
        return domains[name]

    for f in fields:
        kind = "DATEHIGHPRECISION" if f["type"] == "Date" and f.get("precision") == 1 else ADD_TYPES[f["type"]]
        arcpy.management.AddField(path, f["name"], kind, field_length=f["length"] if f["type"] == "String" else None,
                                  field_alias=f["alias"], field_domain=domain(f.get("domain")),
                                  field_is_nullable="NULLABLE" if f["nullable"] else "NON_NULLABLE")
    if in_memory and any(f.get("domain") for f in fields):
        warnings.warn("Layers in memory can't have dropdown lists or defaults, so those were left out.", stacklevel=3)
    return domain


def _add_rules(path, fields, settings, domain):
    """Add default values and subtypes."""
    import arcpy
    for f in fields:
        if f.get("default") is not None:
            arcpy.management.AssignDefaultToField(path, f["name"], f["default"])
    kinds, names = settings["subtypes"], {f["original"]: f for f in fields}
    if kinds and names.get(kinds["field"], {}).get("type") in ("SmallInteger", "Integer"):
        arcpy.management.SetSubtypeField(path, names[kinds["field"]]["name"])
        for item in kinds["items"]:
            arcpy.management.AddSubtype(path, item["code"], item["name"])
        for item in kinds["items"]:
            if item["default"]:
                arcpy.management.SetDefaultSubtype(path, item["code"])
            for original, (value, name) in item["values"].items():
                f = names.get(original)
                if not f or f.get("retyped") or original == kinds["field"]:
                    continue
                if domain(name):
                    arcpy.management.AssignDomainToField(path, f["name"], domain(name), item["code"])
                elif f.get("domain"):
                    arcpy.management.RemoveDomainFromField(path, f["name"], item["code"])
                if value is not None:
                    arcpy.management.AssignDefaultToField(path, f["name"], value, item["code"])
                elif f.get("default") is not None:
                    arcpy.management.AssignDefaultToField(path, f["name"], "", item["code"], "CLEAR_VALUE")


def _domain(workspace, name, wanted):
    """Make sure the geodatabase has this dropdown list or range, and return the name it has there."""
    import arcpy
    for attempt in range(1, 1000):
        use = name if attempt == 1 else f"{name}_{attempt}"
        there = next((d for d in arcpy.da.ListDomains(workspace) if d.name.lower() == use.lower()), None)
        if there is None:
            break
        codes = [[_plain(c), t] for c, t in (there.codedValues or {}).items()] if there.domainType == "CodedValue" else None
        limits = [_plain(v) for v in there.range] if there.range else None
        if there.type == wanted["type"] and limits == wanted["range"] and \
                (codes is None) == (wanted["codes"] is None) and \
                sorted(codes or [], key=str) == sorted(wanted["codes"] or [], key=str):
            return there.name
    kind = {"Text": "TEXT", "Short": "SHORT", "Long": "LONG", "Float": "FLOAT", "Double": "DOUBLE", "Date": "DATE",
            "BigInteger": "BIGINTEGER", "DateOnly": "DATEONLY", "TimeOnly": "TIMEONLY"}.get(wanted["type"], wanted["type"].upper())
    policy = {"DefaultValue": "DEFAULT", "Duplicate": "DUPLICATE", "GeometryRatio": "GEOMETRY_RATIO",
              "SumValues": "SUM_VALUES", "AreaWeighted": "AREA_WEIGHTED"}
    arcpy.management.CreateDomain(workspace, use, wanted["description"], kind, "CODED" if wanted["codes"] is not None else "RANGE",
                                  policy.get(wanted["split"], "DEFAULT"), policy.get(wanted["merge"], "DEFAULT"))
    for code, text in wanted["codes"] or []:
        arcpy.management.AddCodedValueToDomain(workspace, use, code, text)
    if wanted["range"]:
        arcpy.management.SetValueForRangeDomain(workspace, use, *wanted["range"])
    return use
