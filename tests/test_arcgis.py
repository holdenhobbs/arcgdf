"""These need ArcGIS Pro. Run them with its Python."""
import datetime as dt
import shutil
import warnings

import numpy as np
import pandas as pd
import pytest
import shapely

arcpy = pytest.importorskip("arcpy")
import arcgdf  # noqa: E402
import geopandas as gpd  # noqa: E402

SR = arcpy.SpatialReference(2277)
SQUARE = shapely.box(0, 0, 50, 50)
GUID = "{E591BEA3-5526-4DCB-8180-D5B7919F25DA}"


@pytest.fixture(scope="session")
def master(tmp_path_factory):
    """A small layer with every setting that usually gets lost."""
    folder = tmp_path_factory.mktemp("m")
    gdb = str(folder / "master.gdb")
    m = arcpy.management
    m.CreateFileGDB(str(folder), "master.gdb")
    m.CreateDomain(gdb, "Mat", "Pipe material", "TEXT", "CODED", "DUPLICATE")
    m.CreateDomain(gdb, "Size", "Size class", "SHORT", "CODED")
    m.CreateDomain(gdb, "Years", "Years", "SHORT", "RANGE")
    for code, text in (("PVC", "Plastic"), ("CI", "Cast iron")):
        m.AddCodedValueToDomain(gdb, "Mat", code, text)
    for code, text in ((1, "Small"), (2, "Large")):
        m.AddCodedValueToDomain(gdb, "Size", code, text)
    m.SetValueForRangeDomain(gdb, "Years", 1900, 2100)
    m.CreateFeatureclass(gdb, "pipes", "POLYGON", spatial_reference=SR)
    path = gdb + "\\pipes"
    for name, kind, alias, length, domain in (
            ("MATERIAL", "TEXT", "Pipe Material", 10, "Mat"), ("YEAR_IN", "SHORT", "Year Installed", None, "Years"),
            ("BREAKS", "LONG", "Break Count", None, None), ("SEEN", "DATE", "Last Inspected", None, None),
            ("RATE", "FLOAT", "Rate", None, None), ("NOTE", "TEXT", "Notes", 500, None), ("BIG", "BIGINTEGER", "Big ID", None, None),
            ("DAY", "DATEONLY", "Day", None, None), ("AT", "TIMEONLY", "At", None, None), ("EXACT", "DATEHIGHPRECISION", "Exact", None, None),
            ("ZONED", "TIMESTAMPOFFSET", "Zoned", None, None), ("REF", "GUID", "Ref", None, None), ("KIND", "LONG", "Kind", None, None),
            ("SIZE", "SHORT", "Size", None, "Size")):
        m.AddField(path, name, kind, field_alias=alias, field_length=length, field_domain=domain)
    m.AssignDefaultToField(path, "MATERIAL", "PVC")
    m.SetSubtypeField(path, "KIND")
    m.AddSubtype(path, 1, "Main")
    m.AddSubtype(path, 2, "Lateral")
    m.SetDefaultSubtype(path, 1)
    m.AssignDefaultToField(path, "BREAKS", 7, 2)
    m.AddGlobalIDs(path)
    half_circle = arcpy.AsShape({"curveRings": [[[0, 0], {"c": [[100, 0], [50, 50]]}, [100, -50], [0, -50], [0, 0]]],
                                 "spatialReference": {"wkid": 2277}}, True)
    names = ["MATERIAL", "YEAR_IN", "BREAKS", "SEEN", "RATE", "NOTE", "BIG", "DAY", "AT", "EXACT", "ZONED", "REF", "KIND", "SIZE"]
    with arcpy.da.InsertCursor(path, ["SHAPE@"] + names) as cursor:
        square = arcpy.FromWKB(bytearray(SQUARE.wkb), SR)
        cursor.insertRow([square, "PVC", 1999, 3, dt.datetime(2020, 5, 1, 13, 30), 0.1, "é ok", 2**52 - 1, dt.date(2020, 5, 1),
                          dt.time(5, 6, 7), dt.datetime(2020, 1, 1, 5, 6, 7, 123000),
                          dt.datetime(2020, 1, 1, 5, tzinfo=dt.timezone(dt.timedelta(hours=-6))), GUID, 1, 1])
        cursor.insertRow([square] + [None] * 12 + [2, 2])
        cursor.insertRow([half_circle, "CI", 2001, 0, None, 2.5, "", 7, None, None, None, None, None, 1, None])
        cursor.insertRow([None, "??", 1950] + [None] * 10 + [2, 1])
    with arcpy.da.UpdateCursor(path, ["MATERIAL", "BREAKS"], "OBJECTID = 2", explicit=True) as cursor:
        for _ in cursor:
            cursor.updateRow([None, None])
    assert next(arcpy.da.SearchCursor(path, ["MATERIAL", "BREAKS"], "OBJECTID = 2")) == (None, None)
    return gdb


@pytest.fixture
def gdb(master, tmp_path):
    shutil.copytree(master, tmp_path / "t.gdb", ignore=shutil.ignore_patterns("*.lock"))
    return str(tmp_path / "t.gdb")


def fields(path):
    return {f.name: (f.type, f.length, f.precision, f.aliasName, f.domain, f.defaultValue, f.isNullable)
            for f in arcpy.ListFields(path) if f.type not in ("OID", "Geometry")}


def rows(path, *names):
    names = names or [f.name for f in arcpy.ListFields(path) if f.type not in ("Geometry", "OID", "GlobalID")]
    return [r for r in arcpy.da.SearchCursor(path, list(names))]


def subtypes(path):
    return {code: (s["Name"], s["Default"], s["SubtypeField"], {n: (v, d and d.name) for n, (v, d) in s["FieldValues"].items() if n != "GlobalID"})
            for code, s in arcpy.da.ListSubtypes(path).items()}


def test_read(gdb):
    data = arcgdf.read(gdb + "\\pipes")
    assert isinstance(data, gpd.GeoDataFrame) and data.crs.to_epsg() == 2277 and len(data) == 4
    assert "Shape_Area" not in data
    assert data.YEAR_IN.tolist()[0] == 1999 and data.YEAR_IN.dtype == "Int16" and data.YEAR_IN.isna()[1]
    assert data.DAY[0] == pd.Timestamp("2020-05-01") and data.AT[0] == dt.time(5, 6, 7)
    assert data.NOTE[2] == "" and pd.isna(data.NOTE[1]) and data.NOTE[0] == "é ok"
    assert data.geometry[3] is None


def test_curves_are_followed(gdb):
    true = [r[0].area for r in arcpy.da.SearchCursor(gdb + "\\pipes", ["SHAPE@"]) if r[0] and r[0].hasCurves]
    assert arcgdf.read(gdb + "\\pipes").area[2] == pytest.approx(true[0], rel=1e-3)


@pytest.mark.parametrize("other", [False, True])
def test_round_trip_keeps_everything(gdb, tmp_path, other):
    where = gdb
    if other:
        arcpy.management.CreateFileGDB(str(tmp_path), "other.gdb")
        where = str(tmp_path / "other.gdb")
    data = arcgdf.read(gdb + "\\pipes")
    arcgdf.write(data, where + "\\copy")
    before, after = fields(gdb + "\\pipes"), fields(where + "\\copy")
    assert before.pop("GlobalID")[0] == "GlobalID" and after.pop("GlobalID")[0] == "Guid"
    assert before == after and list(before) == list(after)
    assert rows(gdb + "\\pipes", "GlobalID") == rows(where + "\\copy", "GlobalID")
    skip = {"Shape_Length", "Shape_Area"}
    names = [n for n in before if n not in skip]
    assert rows(gdb + "\\pipes", *names) == rows(where + "\\copy", *names)
    assert subtypes(gdb + "\\pipes") == subtypes(where + "\\copy")

    def listed(g):
        return {d.name: (d.type, d.domainType, d.codedValues, d.range, d.description, d.splitPolicy) for d in arcpy.da.ListDomains(g)}
    assert listed(gdb) == listed(where)
    a, b = (arcpy.Describe(p).spatialReference for p in (gdb + "\\pipes", where + "\\copy"))
    assert a.exportToString() == b.exportToString()


def test_update_writes_only_what_changed(gdb):
    path = gdb + "\\pipes"
    before = rows(path)
    data = arcgdf.read(path)
    assert arcgdf.update(data, path) == 0
    data.loc[2, "YEAR_IN"] = 1975
    assert arcgdf.update(data, path) == 1
    after = rows(path)
    assert [i for i in range(4) if before[i] != after[i]] == [2] and rows(path, "YEAR_IN")[2] == (1975,)
    assert [r[0].hasCurves for r in arcpy.da.SearchCursor(path, ["SHAPE@"]) if r[0]] == [False, False, True]


def test_update_shapes_nulls_and_part_of_a_layer(gdb):
    path = gdb + "\\pipes"
    data = arcgdf.read(path)
    part = data[data.OBJECTID.isin([1, 2])].copy()
    part.loc[0, "geometry"] = shapely.box(0, 0, 10, 10)
    part.loc[0, "NOTE"] = None
    part.loc[1, "DAY"] = pd.Timestamp("2021-02-03")
    assert arcgdf.update(part, path) == 2
    got = rows(path, "SHAPE@AREA", "NOTE", "DAY")
    assert got[0][0] == pytest.approx(100, abs=0.01) and got[0][1] is None and got[1][2] == dt.date(2021, 2, 3)
    assert len(got) == 4


@pytest.mark.parametrize("column, value, message", [
    ("MATERIAL", "far too long for it", "up to 10"), ("YEAR_IN", 99999, "whole numbers"), ("BREAKS", 1.5, "whole numbers"),
    ("GlobalID", GUID, "can't be edited"), ("OBJECTID", 99, "beside OBJECTID 99"), ("OBJECTID", 2, "once")])
def test_bad_edits_save_nothing(gdb, column, value, message):
    path = gdb + "\\pipes"
    before = rows(path)
    data = arcgdf.read(path)
    data["NOTE"] = "edited"
    data[column] = data[column].astype(object)
    data.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        arcgdf.update(data, path)
    assert rows(path) == before


def test_a_failure_halfway_is_undone(gdb, monkeypatch):
    path = gdb + "\\pipes"
    before = rows(path)
    data = arcgdf.read(path)
    data["NOTE"] = "edited"
    data.loc[0, "geometry"] = shapely.box(0, 0, 9, 9)
    save, calls = arcgdf._save, []

    def fail(*args):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("stop")
        save(*args)
    monkeypatch.setattr(arcgdf, "_save", fail)
    with pytest.raises(RuntimeError, match="stop"):
        arcgdf.update(data, path)
    assert rows(path) == before


def test_update_refuses_another_layer_and_another_coordinate_system(gdb):
    data = arcgdf.read(gdb + "\\pipes")
    arcgdf.write(data[1:], gdb + "\\copy")
    with pytest.raises(ValueError, match="was read from"):
        arcgdf.update(data, gdb + "\\copy")
    with pytest.raises(ValueError, match="to_crs"):
        arcgdf.update(data.to_crs(4326), gdb + "\\pipes")
    assert arcgdf.update(data.to_crs(4326).to_crs(2277), gdb + "\\pipes") == 0


def test_labels(gdb):
    path = gdb + "\\pipes"
    data = arcgdf.read(path, labels=True)
    assert data.MATERIAL.tolist()[0] == "Plastic" and data.MATERIAL.tolist()[3] == "??"
    assert data.KIND.tolist() == ["Main", "Lateral", "Main", "Lateral"]
    assert data.SIZE.tolist()[:2] == ["Small", "Large"]
    data.loc[0, "MATERIAL"] = "Cast iron"
    data.loc[3, "MATERIAL"] = "Plastic"
    data.loc[1, "BREAKS"] = 5
    assert arcgdf.update(data, path) == 3
    data = arcgdf.read(path, labels=True)
    data.loc[1, "BREAKS"] = None  # BREAKS has a default for this subtype, which mustn't come back
    assert arcgdf.update(data, path) == 1 and rows(path, "BREAKS")[1] == (None,)
    assert rows(path, "MATERIAL") == [("CI",), (None,), ("CI",), ("PVC",)]
    data.loc[0, "MATERIAL"] = "Wood"
    with pytest.raises(ValueError, match="Wood"):
        arcgdf.update(data, path)
    data.loc[0, "MATERIAL"] = "Plastic"
    arcgdf.write(data, gdb + "\\copy")
    assert rows(gdb + "\\copy", "MATERIAL", "KIND")[0] == ("PVC", 1) and fields(gdb + "\\copy")["MATERIAL"][4] == "Mat"


def test_labels_that_depend_on_the_subtype(gdb):
    path = gdb + "\\pipes"
    arcpy.management.CreateDomain(gdb, "SizeL", "", "SHORT", "CODED")
    arcpy.management.AddCodedValueToDomain(gdb, "SizeL", 1, "Tiny")
    arcpy.management.AddCodedValueToDomain(gdb, "SizeL", 2, "Wide")
    arcpy.management.AssignDomainToField(path, "SIZE", "SizeL", 2)
    data = arcgdf.read(path, labels=True)
    assert data.SIZE.fillna("-").tolist() == ["Small", "Wide", "-", "Tiny"]
    data.loc[1, "SIZE"] = "Tiny"
    assert arcgdf.update(data, path) == 1 and rows(path, "SIZE")[1] == (1,)
    data.loc[1, "SIZE"] = "Small"
    with pytest.raises(ValueError, match="Small"):
        arcgdf.update(data, path)
    with pytest.raises(ValueError, match="KIND"):
        arcgdf.read(path, columns=["SIZE"], labels=True)


def test_settings_lost_in_a_merge(gdb):
    data = arcgdf.read(gdb + "\\pipes")
    merged = data.merge(pd.DataFrame({"OBJECTID": [1, 2, 3, 4], "score": [1.5, 2, 3, 4]}), on="OBJECTID")
    merged.attrs.clear()
    with pytest.warns(UserWarning, match="lost the settings"):
        arcgdf.write(merged, gdb + "\\guessed")
    arcgdf.write(merged, gdb + "\\kept", like=gdb + "\\pipes")
    kept = fields(gdb + "\\kept")
    assert kept["MATERIAL"] == fields(gdb + "\\pipes")["MATERIAL"] and kept["score"][0] == "Double"


def test_write_widens_a_field_that_is_too_small(gdb):
    data = arcgdf.read(gdb + "\\pipes")
    data["YEAR_IN"] = data["YEAR_IN"].astype("Int64") * 1000
    data.loc[0, "MATERIAL"] = "x" * 300
    with pytest.warns(UserWarning, match="changed to fit"):
        arcgdf.write(data, gdb + "\\copy")
    got = fields(gdb + "\\copy")
    assert got["YEAR_IN"][0] == "Integer" and got["MATERIAL"][1] == 300 and got["MATERIAL"][3] == "Pipe Material"


def test_write_never_replaces_a_layer_and_cleans_up(gdb):
    data = arcgdf.read(gdb + "\\pipes")
    with pytest.raises(FileExistsError):
        arcgdf.write(data, gdb + "\\pipes")
    arcpy.management.CreateFeatureDataset(gdb, "mercator", arcpy.SpatialReference(3857))
    with pytest.raises(ValueError, match="to_crs"):
        arcgdf.write(data, gdb + "\\mercator\\pipes2")
    assert not arcpy.Exists(gdb + "\\mercator\\pipes2")
    arcgdf.write(data.to_crs(3857), gdb + "\\mercator\\pipes2")


def test_update_refuses_a_rebuilt_layer(gdb):
    path = gdb + "\\notes"
    arcgdf.write(pd.DataFrame({"a": ["1", "2", "3", "4"]}), path)
    data = arcgdf.read(path)
    arcpy.management.Delete(path)
    arcgdf.write(data[1:], path)
    data["a"] = "edited"
    with pytest.raises(ValueError, match="rebuilt"):
        arcgdf.update(data[:2], path)
    assert rows(path, "a") == [("2",), ("3",), ("4",)]


def test_labels_survive_a_merge_and_like(gdb):
    path = gdb + "\\pipes"
    before = rows(path)
    data = arcgdf.read(path, labels=True)
    merged = pd.DataFrame({"OBJECTID": [1, 2, 3, 4], "extra": 1}).merge(data, on="OBJECTID")
    assert "arcgdf" not in merged.attrs
    with pytest.raises(ValueError, match="lost its link"):
        arcgdf.update(merged, path)
    merged.attrs = data.attrs
    with pytest.warns(UserWarning, match="extra"):
        assert arcgdf.update(merged, path) == 0
    assert rows(path) == before
    arcgdf.write(data, gdb + "\\a", like=path)
    assert rows(gdb + "\\a", "MATERIAL") == rows(path, "MATERIAL")
    data.attrs.clear()
    with pytest.raises(ValueError, match="description"):
        arcgdf.write(data, gdb + "\\b", like=path)
    data.loc[3, "MATERIAL"] = None
    arcgdf.write(data, gdb + "\\b", like=path, labels=True)
    assert rows(gdb + "\\b", "MATERIAL") == [("PVC",), (None,), ("CI",), (None,)]


def test_update_refuses_descriptions_and_codes_off_the_list(gdb):
    path = gdb + "\\pipes"
    for wrong in ("Plastic", "XX"):
        data = arcgdf.read(path)
        data.loc[0, "MATERIAL"] = wrong
        with pytest.raises(ValueError, match="isn't a code"):
            arcgdf.update(data, path)
    data = arcgdf.read(path)
    data.loc[0, "KIND"] = 9
    with pytest.raises(ValueError, match="isn't a code"):
        arcgdf.update(data, path)


def test_a_stored_value_that_looks_like_a_description(gdb):
    path = gdb + "\\pipes"
    with arcpy.da.UpdateCursor(path, ["MATERIAL"], "OBJECTID = 4") as cursor:
        for _ in cursor:
            cursor.updateRow(["Plastic"])
    data = arcgdf.read(path, labels=True)
    assert data.MATERIAL[3] == "Plastic (not on the list)" and arcgdf.update(data, path) == 0


def test_update_needs_matching_coordinate_systems(gdb):
    path = gdb + "\\pipes"
    data = arcgdf.read(path).to_crs(4326).set_crs(None, allow_override=True)
    with pytest.raises(ValueError, match="no coordinate system"):
        arcgdf.update(data, path)


def edit(path, oid, **values):
    """Change the layer behind the data's back, as a colleague might."""
    with arcpy.da.UpdateCursor(path, list(values), f"OBJECTID = {oid}") as cursor:
        for _ in cursor:
            cursor.updateRow(list(values.values()))


def test_update_saves_only_my_edits(gdb):
    path = gdb + "\\pipes"
    data = arcgdf.read(path)
    edit(path, 1, NOTE="theirs", BREAKS=8)
    data.loc[2, "NOTE"] = "mine"
    assert arcgdf.update(data, path) == 1 and arcgdf.update(data, path) == 0
    data.loc[2, "RATE"] = 5.5
    assert arcgdf.update(data, path) == 1
    assert rows(path, "NOTE", "BREAKS")[0] == ("theirs", 8) and rows(path, "NOTE", "RATE")[2] == ("mine", 5.5)
    data.loc[0, "RATE"] = 9.5  # another cell in the row they changed
    before = rows(path)
    with pytest.raises(ValueError, match="changed in the layer after you read it"):
        arcgdf.update(data, path)
    assert rows(path) == before


def test_shapes_someone_else_moved_are_kept(gdb):
    path = gdb + "\\pipes"
    data = arcgdf.read(path)
    with arcpy.da.UpdateCursor(path, ["SHAPE@WKB"], "OBJECTID = 1") as cursor:
        for _ in cursor:
            cursor.updateRow([shapely.box(0, 0, 10, 10).wkb])
    data.loc[1, "geometry"] = shapely.box(0, 0, 20, 20)
    assert arcgdf.update(data, path) == 1
    assert [round(r[0]) for r in rows(path, "SHAPE@AREA") if r[0]][:2] == [100, 400]
    data.loc[0, "NOTE"] = "x"
    with pytest.raises(ValueError, match="changed in the layer after you read it"):
        arcgdf.update(data, path)


def test_editing_the_data_never_touches_what_was_read(gdb):
    for data in (arcgdf.read(gdb + "\\pipes"), arcgdf.read(gdb + "\\pipes", labels=True)):
        kept = data.attrs["arcgdf"]["read"].original
        before = kept.copy()
        for name in data.columns:
            data.loc[0, name] = data.loc[2, name]
            data[name].array[1] = data[name].array[2]
        assert kept.equals(before)


def test_older_copies_never_undo_a_saved_edit(gdb):
    path = gdb + "\\pipes"
    data = arcgdf.read(path)
    copies = [data.copy(), data.merge(pd.DataFrame({"OBJECTID": [1, 2, 3, 4]}), on="OBJECTID")]
    data.loc[0, "NOTE"] = "first"
    assert arcgdf.update(data[data.OBJECTID < 3], path) == 1  # saved through a slice
    data.loc[0, "geometry"] = shapely.box(0, 0, 5, 5)
    arcgdf.update(data, path)
    copies.append(data.copy())  # made between two saves
    data.loc[0, "NOTE"] = "second"
    data.loc[0, "geometry"] = shapely.box(0, 0, 6, 6)
    arcgdf.update(data, path)
    for i, old in enumerate(copies):
        old.loc[2, "NOTE"] = f"copy {i}"
        with pytest.warns(UserWarning, match="weren't saved, such as in OBJECTID 1"):
            assert arcgdf.update(old, path) == 1
        assert [r[0] for r in rows(path, "NOTE")][::2] == ["second", f"copy {i}"]
        assert rows(path, "SHAPE@AREA")[0][0] == pytest.approx(36, abs=0.01)
    data.loc[0, "NOTE"] = "é ok"  # what it was at first: an undo, or an old copy? It can't tell, so it says so.
    with pytest.warns(UserWarning, match="put an old value back"):
        arcgdf.update(data[:1], path)
    data = arcgdf.read(path)
    data.loc[0, "NOTE"] = "é ok"
    assert arcgdf.update(data, path) == 1 and rows(path, "NOTE")[0] == ("é ok",)


def test_there_and_back_leaves_curves_alone(gdb):
    """In this system the round trip moves points by slightly more than the layer's tolerance."""
    path, sr = gdb + "\\british", arcpy.SpatialReference(27700)
    arcpy.management.CreateFeatureclass(gdb, "british", "POLYGON", spatial_reference=sr)
    arcpy.management.AddField(path, "N", "LONG")
    circle = arcpy.AsShape({"curveRings": [[[530000, 180000], {"a": [[530000, 180000], [530050, 180000], 0, 1]}]],
                            "spatialReference": {"wkid": 27700}}, True)
    with arcpy.da.InsertCursor(path, ["SHAPE@", "N"]) as cursor:
        for i in range(3):
            cursor.insertRow([circle, i])

    def curves():
        return [r[0].hasCurves for r in rows(path, "SHAPE@")]
    assert curves() == [True] * 3
    data = arcgdf.read(path)
    data = data.to_crs(4326).to_crs(data.crs)
    data.loc[0, "N"] = 9
    with pytest.warns(UserWarning, match="rounding"):
        assert arcgdf.update(data, path) == 1
    assert curves() == [True] * 3
    data = arcgdf.read(path)
    data.loc[1, "geometry"] = data.geometry[1].buffer(5)
    with pytest.warns(UserWarning, match="1 of the shapes you edited had true curves"):
        assert arcgdf.update(data, path) == 1
    assert curves() == [True, False, True]


def test_a_new_time_zone_is_an_edit(gdb):
    path = gdb + "\\when"
    arcpy.management.CreateTable(gdb, "when")
    arcpy.management.AddField(path, "T", "TIMESTAMPOFFSET")
    at = dt.datetime(2020, 1, 1, 5, tzinfo=dt.timezone(dt.timedelta(hours=-6)))
    with arcpy.da.InsertCursor(path, ["T"]) as cursor:
        cursor.insertRow([at])
    data = arcgdf.read(path)
    assert arcgdf.update(data, path) == 0
    data["T"] = pd.Series([at.astimezone(dt.timezone.utc)], dtype=object)
    assert arcgdf.update(data, path) == 1 and rows(path, "T")[0][0].utcoffset() == dt.timedelta(0)


def test_tables_that_lost_their_link_are_always_refused(gdb):
    one, two = gdb + "\\one", gdb + "\\two"
    arcgdf.write(pd.DataFrame({"K": [1, 2, 3], "V": list("abc")}), one)
    arcgdf.write(pd.DataFrame({"K": [3, 2, 1], "V": list("cba")}), two)
    data, other = arcgdf.read(one), arcgdf.read(two)
    for mixed in (data[["K"]].merge(other, on="K"), pd.concat([data[:1], other[1:]])):
        mixed["V"] = "x"
        with pytest.raises(ValueError, match="lost its link|was read from"):
            arcgdf.update(mixed, one)
    assert rows(one, "V") == [("a",), ("b",), ("c",)]


def test_rows_must_keep_their_own_objectid(gdb):
    path = gdb + "\\pipes"
    data = arcgdf.read(path)
    before = rows(path)
    table = pd.DataFrame({"YEAR_IN": pd.array([1999, 2001, 1950], "Int16"), "OBJECTID": [3, 1, 2]})
    merged = data.drop(columns="OBJECTID").merge(table, on="YEAR_IN")
    with pytest.raises(ValueError, match="beside OBJECTID"):
        arcgdf.update(merged, path)
    arcgdf.write(data, gdb + "\\other")
    both = pd.concat([data[:2], arcgdf.read(gdb + "\\other")[2:]])
    with pytest.raises(ValueError, match="more than one read"):
        arcgdf.update(both, path)
    assert rows(path) == before


def test_a_layer_that_was_emptied_and_loaded_again(gdb):
    path = gdb + "\\notes"
    arcgdf.write(pd.DataFrame({"name": ["a", "b", "c"], "status": "open"}), path)
    for columns in (None, ["status"]):
        data = arcgdf.read(path, columns=columns)
        old = rows(path, "name", "status")
        arcpy.management.TruncateTable(path)
        with arcpy.da.InsertCursor(path, ["name", "status"]) as cursor:
            for row in old[::-1]:
                cursor.insertRow(row)
        data.loc[0, "status"] = "closed"
        with pytest.raises(ValueError, match="changed in the layer|no longer"):
            arcgdf.update(data, path)
        assert rows(path, "status") == [("open",)] * 3


@pytest.mark.parametrize("columns", [None, ["NOTE"]])
def test_a_field_that_was_not_read_is_protected_too(gdb, columns):
    path = gdb + "\\pipes"
    data = arcgdf.read(path, columns=columns)
    name = "RATE" if columns else "NEW"
    if not columns:
        arcpy.management.AddField(path, "NEW", "DOUBLE")
    data[name] = [1.0, 2.0, 3.0, 4.0]
    assert arcgdf.update(data, path) == 4
    edit(path, 1, **{name: 1000.0})
    data.loc[2, "NOTE"] = "mine"
    assert arcgdf.update(data, path) == 1
    assert rows(path, name)[0] == (1000.0,)


@pytest.mark.parametrize("feature", ["rule", "tracking"])
def test_fields_that_arcgis_fills_in_itself(gdb, feature):
    path = gdb + "\\pipes"
    if feature == "rule":
        arcpy.management.AddAttributeRule(path, "calc", "CALCULATION", "return $feature.YEAR_IN * 10", "EDITABLE",
                                          "INSERT;UPDATE", field="BREAKS")
    else:
        arcpy.management.EnableEditorTracking(path, "", "", "editor", "edited", "ADD_FIELDS")
    data = arcgdf.read(path)
    data.loc[0, "YEAR_IN"] = 1950
    assert arcgdf.update(data, path) == 1
    data.loc[1, "NOTE"] = "later"
    assert arcgdf.update(data, path) == 1
    if feature == "rule":
        assert rows(path, "BREAKS")[0] == (19500,)


def test_after_a_merge_the_right_read_is_used(gdb):
    path = gdb + "\\pipes"
    extra = pd.DataFrame({"OBJECTID": [1, 2, 3, 4], "extra": 1})
    data = arcgdf.read(path)
    edit(path, 1, NOTE="theirs")
    arcgdf.read(path)  # a second look mustn't matter
    merged = data.merge(extra, on="OBJECTID")
    merged.attrs.clear()
    merged.loc[2, "NOTE"] = "mine"
    with pytest.warns(UserWarning, match="extra"):
        assert arcgdf.update(merged, path) == 1
    assert [r[0] for r in rows(path, "NOTE")][::2] == ["theirs", "mine"]

    table = gdb + "\\notes"  # a table has no shapes to recognise it by
    arcgdf.write(pd.DataFrame({"a": ["x", "y"]}), table)
    first = arcgdf.read(table)
    second = arcgdf.read(table)
    merged = first.copy()
    merged.attrs.clear()
    with pytest.raises(ValueError, match="merged.attrs = original.attrs"):
        arcgdf.update(merged, table)
    merged.attrs = first.attrs
    merged["a"] = "z"
    assert arcgdf.update(merged, table) == 2 and second is not None
    del first, second, merged
    arcgdf._recent.clear()  # long forgotten, but the table was still read more than once
    lost = arcgdf.read(table)
    lost.attrs.clear()
    with pytest.raises(ValueError, match="lost its link"):
        arcgdf.update(lost, table)


def test_a_shape_from_another_layer_is_an_ordinary_edit(gdb):
    path = gdb + "\\pipes"
    arcgdf.write(gpd.GeoDataFrame({"a": [1]}, geometry=[shapely.box(0, 0, 7, 7)], crs=2277), gdb + "\\other")
    data = arcgdf.read(path)
    data.loc[0, "geometry"] = arcgdf.read(gdb + "\\other").geometry[0]
    assert arcgdf.update(data, path) == 1 and rows(path, "SHAPE@AREA")[0][0] == pytest.approx(49, abs=0.01)


def test_merge_onto_itself_when_the_original_is_gone(gdb):
    path = gdb + "\\pipes"
    data = arcgdf.read(path)
    data = data.merge(pd.DataFrame({"OBJECTID": [1, 2, 3, 4], "new": ["a", "b", "c", "d"]}), on="OBJECTID")
    data["NOTE"] = data.pop("new")
    assert arcgdf.update(data, path) == 4 and rows(path, "NOTE") == [("a",), ("b",), ("c",), ("d",)]


def test_data_from_another_session(gdb, tmp_path):
    path = gdb + "\\pipes"
    arcgdf.read(path, columns=["NOTE"]).to_parquet(tmp_path / "p.parquet")
    arcgdf._reads.clear()
    with pytest.raises(ValueError, match="another Python session"):
        arcgdf.update(gpd.read_parquet(tmp_path / "p.parquet"), path)


def test_a_field_deleted_after_reading(gdb):
    path = gdb + "\\pipes"
    data = arcgdf.read(path)
    arcpy.management.DeleteField(path, "RATE")
    data.loc[0, "NOTE"] = "x"
    with pytest.warns(UserWarning, match="RATE"):
        assert arcgdf.update(data, path) == 1


def test_labels_where_a_subtype_has_no_list(gdb):
    path = gdb + "\\pipes"
    arcpy.management.RemoveDomainFromField(path, "SIZE", 2)
    data = arcgdf.read(path, labels=True)
    assert data.SIZE.tolist()[:2] == ["Small", 2]
    data.loc[1, "SIZE"] = 50
    assert arcgdf.update(data, path) == 1 and rows(path, "SIZE")[1] == (50,)


def test_feature_dataset_with_a_vertical_system(gdb):
    up = arcpy.SpatialReference(2277, 5703)
    arcpy.management.CreateFeatureDataset(gdb, "high", up)
    data = arcgdf.read(gdb + "\\pipes")
    arcgdf.write(data, gdb + "\\high\\flat")
    point = gpd.GeoDataFrame({"a": [1]}, geometry=[shapely.from_wkt("POINT Z (1 2 3)")], crs=2277)
    with pytest.warns(UserWarning, match="vertical"):
        arcgdf.write(point, gdb + "\\high\\point")


def test_shapes_read_from_arcgis_can_be_written_again(gdb):
    """ArcGIS's rounding can leave tiny crossings, and those layers must still copy."""
    path = gdb + "\\sliver"
    tiny = shapely.from_wkt("POLYGON ((0 0, 100 0, 100 100, 50 -0.001, 0 100, 0 0))")
    assert shapely.is_valid_reason(tiny).startswith("Self-intersection")
    arcpy.management.CreateFeatureclass(gdb, "sliver", "POLYGON", spatial_reference=SR)
    with arcpy.da.InsertCursor(path, ["SHAPE@"]) as cursor:
        cursor.insertRow([arcpy.Polygon(arcpy.Array([arcpy.Point(*c) for c in tiny.exterior.coords]), SR)])
    data = arcgdf.read(path)
    arcgdf.write(data, gdb + "\\copy")
    assert len(rows(gdb + "\\copy", "OID@")) == 1


def test_update_refuses_shapefiles_and_null_characters(gdb, tmp_path):
    arcgdf.read(gdb + "\\pipes", columns=["NOTE"]).to_file(tmp_path / "s.shp")
    data = arcgdf.read(tmp_path / "s.shp")
    with pytest.raises(ValueError, match="to_file"):
        arcgdf.update(data, tmp_path / "s.shp")
    data = arcgdf.read(gdb + "\\pipes")
    data.loc[0, "NOTE"] = "a\0b"
    with pytest.raises(ValueError, match="null character"):
        arcgdf.update(data, gdb + "\\pipes")


def test_no_column_is_dropped_quietly(gdb, tmp_path):
    data = gpd.GeoDataFrame({"OBJECTID": [501, 502], "Shape_Area": [1.5, 2.5], "NAME": ["a", "b"]},
                            geometry=gpd.points_from_xy([1, 2], [3, 4]), crs=2277)
    with pytest.warns(UserWarning, match="naming rules"):
        arcgdf.write(data, gdb + "\\foreign")
    assert rows(gdb + "\\foreign", "OBJECTID_1", "Shape_Area_1") == [(501, 1.5), (502, 2.5)]
    arcgdf.write(data.drop(columns=["OBJECTID", "Shape_Area"]).dissolve("NAME"), gdb + "\\grouped")
    assert rows(gdb + "\\grouped", "NAME") == [("a",), ("b",)]
    data.drop(columns="Shape_Area").to_file(tmp_path / "s.shp")
    with pytest.warns(UserWarning, match="OBJECTID_1"):
        arcgdf.write(arcgdf.read(tmp_path / "s.shp"), gdb + "\\shp", like=gdb + "\\grouped")
    assert rows(gdb + "\\shp", "OBJECTID_1") == [(501,), (502,)]
    arcpy.management.AddField(gdb + "\\grouped", "geometry", "TEXT")
    back = arcgdf.read(gdb + "\\grouped")
    assert back.geometry.name == "geometry_" and "geometry" in back.columns
    arcgdf.write(back, gdb + "\\again")
    assert "geometry" in fields(gdb + "\\again")


@pytest.mark.parametrize("values", [[501, None], [1.5, 2.5], ["x", "é"]])
@pytest.mark.parametrize("kind", ["shp", "dbf", "gdb"])
def test_an_ordinary_field_called_objectid(gdb, tmp_path, values, kind):
    """In shapefiles and .dbf tables, ArcPy's fast export gives zeros for it, or crashes if it holds text."""
    data = gpd.GeoDataFrame({"OBJECTID": values, "a": [1, 2]}, geometry=gpd.points_from_xy([1, 2], [3, 4]), crs=2277)
    data.to_file(tmp_path / "s.shp")
    path = str(tmp_path / ("s." + kind.replace("gdb", "shp")))
    if kind == "gdb":  # exporting a shapefile makes a layer whose real ObjectID has another name
        arcpy.conversion.ExportFeatures(path, gdb + "\\exported")
        path = gdb + "\\exported"
    name = next(f.name for f in arcpy.ListFields(path) if f.name.startswith("OBJECTID") and f.type != "OID")
    want = [v for v, in arcpy.da.SearchCursor(path, [name])]
    got = arcgdf.read(path)[name]
    assert [None if pd.isna(v) else v for v in got] == want and want[0] == values[0]
    part = arcgdf.read(path, where="a = 2")[name]
    assert [None if pd.isna(v) else v for v in part] == want[1:]


def test_emoji_and_exact_times(gdb):
    data = pd.DataFrame({"t": ["\U0001f600" * 200], "d": [pd.Timestamp("2020-01-01 05:06:07.750")],
                         "z": pd.to_datetime(["2020-01-01 23:30"]).tz_localize("America/Chicago")})
    arcgdf.write(data, gdb + "\\notes")
    got = rows(gdb + "\\notes", "t", "d", "z")[0]
    assert got[0] == data.t[0] and got[1] == data.d[0] and got[2] == data.z[0]
    path = gdb + "\\pipes"
    pipes = arcgdf.read(path)
    pipes.loc[0, "MATERIAL"] = "\U0001f600" * 6
    with pytest.raises(ValueError, match="up to 10"):
        arcgdf.update(pipes, path)


def test_subtypes_without_a_list_and_empty_lists(gdb, tmp_path):
    path = gdb + "\\pipes"
    arcpy.management.RemoveDomainFromField(path, "MATERIAL", 2)
    arcpy.management.AssignDefaultToField(path, "MATERIAL", "", 2, "CLEAR_VALUE")
    arcpy.management.CreateDomain(gdb, "Empty", "", "SHORT", "CODED")
    arcpy.management.AddField(path, "E", "SHORT", field_domain="Empty")
    arcpy.management.CreateFileGDB(str(tmp_path), "other.gdb")
    other = str(tmp_path / "other.gdb")
    arcgdf.write(arcgdf.read(path), other + "\\copy")
    assert subtypes(path) == subtypes(other + "\\copy")
    assert subtypes(path)[2][3]["MATERIAL"] == (None, None)
    assert {d.name: d.domainType for d in arcpy.da.ListDomains(other)}["Empty"] == "CodedValue"


def test_an_empty_copy_still_stores_elevations(gdb):
    data = gpd.GeoDataFrame({"a": [1]}, geometry=[shapely.from_wkt("POINT ZM (1 2 3 4)")], crs=2277)
    arcgdf.write(data, gdb + "\\high")
    arcgdf.write(arcgdf.read(gdb + "\\high")[:0], gdb + "\\copy")
    info = arcpy.Describe(gdb + "\\copy")
    assert info.hasZ and info.hasM


def test_shapes_arcgis_cannot_handle_are_refused(gdb):
    path = gdb + "\\pipes"
    data = arcgdf.read(path)
    data.loc[0, "geometry"] = shapely.from_wkt("POLYGON ((0 0, 10 10, 10 0, 0 10, 0 0))")
    with pytest.raises(ValueError, match="make_valid"):
        arcgdf.update(data, path)
    with pytest.raises(ValueError, match="make_valid"):
        arcgdf.write(data, gdb + "\\copy")
    assert not arcpy.Exists(gdb + "\\copy")


def test_settings_survive_parquet(gdb, tmp_path):
    data = arcgdf.read(gdb + "\\pipes", labels=True).drop(columns=["AT", "ZONED"])
    data.to_parquet(tmp_path / "p.parquet")
    arcgdf.write(gpd.read_parquet(tmp_path / "p.parquet"), gdb + "\\copy")
    assert rows(gdb + "\\copy", "MATERIAL", "KIND") == rows(gdb + "\\pipes", "MATERIAL", "KIND")
    assert fields(gdb + "\\copy")["MATERIAL"] == fields(gdb + "\\pipes")["MATERIAL"]


@pytest.mark.parametrize("wkt", [
    "POINT (1 2)", "POINT Z (1 2 3)", "POINT ZM (1 2 3 4)", "MULTIPOINT ((0 0), (5 5))", "MULTIPOINT Z ((0 0 1), (5 5 7))",
    "LINESTRING (0 0, 5 5)", "LINESTRING Z (0 0 1, 5 5 7)", "LINESTRING M (0 0 1, 5 5 7)", "MULTILINESTRING ((0 0, 5 5), (9 9, 8 8))",
    "POLYGON ((0 0, 0 9, 9 9, 9 0, 0 0), (2 2, 4 2, 4 4, 2 4, 2 2))", "POLYGON Z ((0 0 1, 0 9 2, 9 9 3, 9 0 4, 0 0 1))",
    "MULTIPOLYGON Z (((0 0 1, 0 1 1, 1 1 1, 0 0 1)), ((5 5 1, 5 6 1, 6 6 1, 5 5 1)))"])
def test_every_shape_type(gdb, wkt):
    shape = shapely.from_wkt(wkt)
    path = gdb + "\\shapes"
    arcgdf.write(gpd.GeoDataFrame({"a": [1, 2]}, geometry=[shape, None], crs=2277), path)
    back = arcgdf.read(path)
    got = back.geometry[0]
    assert back.geometry[1] is None and got.has_z == shape.has_z and got.has_m == shape.has_m
    assert got.geom_type == shape.geom_type and got.length == pytest.approx(shape.length, abs=0.01)
    assert shapely.hausdorff_distance(got, shape) < 0.01 and got.area == pytest.approx(shape.area, abs=0.01)
    options = {"include_z": True, "include_m": True}
    a, b = (np.sort(shapely.get_coordinates(s, **options)[:, 2:], axis=0) for s in (got, shape))
    assert np.allclose(a, b, atol=0.01, equal_nan=True)
    if shape.has_z:
        back.loc[0, "geometry"] = shapely.transform(got, lambda c: c + [0, 0, 5], include_z=True)
        if not shape.has_m:
            assert arcgdf.update(back, path) == 1
            assert shapely.get_coordinates(arcgdf.read(path).geometry[0], include_z=True)[0, 2] == pytest.approx(shapely.get_coordinates(got, include_z=True)[0, 2] + 5, abs=0.01)
        back.loc[0, "geometry"] = shapely.force_2d(got)
        with pytest.raises(ValueError, match="elevations"):
            arcgdf.update(back, path)


HOLE = "POLYGON ((0 0, 0 9, 9 9, 9 0, 0 0), (2 2, 4 2, 4 4, 2 4, 2 2))"
HOLES = ["MULTIPOLYGON (((0 0, 0 9, 9 9, 9 0, 0 0), (2 2, 7 2, 7 7, 2 7, 2 2)), ((3 3, 3 5, 5 5, 5 3, 3 3)))",
         "MULTIPOLYGON (((0 0, 0 9, 9 9, 9 0, 0 0), (2 2, 4 2, 4 4, 2 4, 2 2)), ((20 0, 29 0, 29 9, 20 9, 20 0), (22 2, 22 4, 24 4, 24 2, 22 2)))"]


@pytest.mark.parametrize("wkt", [HOLE] + HOLES)
@pytest.mark.parametrize("flip", [False, True])
def test_holes(gdb, wkt, flip):
    shape = shapely.from_wkt(wkt)
    path = gdb + "\\holes"
    arcgdf.write(gpd.GeoDataFrame({"a": [1]}, geometry=[shapely.orient_polygons(shape, exterior_cw=flip)], crs=2277), path)
    assert rows(path, "SHAPE@AREA")[0][0] == pytest.approx(shape.area, abs=0.01)
    # Another program may already have stored one inside out, which is what ArcPy does with this.
    with arcpy.da.InsertCursor(path, ["SHAPE@WKB"]) as cursor:
        cursor.insertRow([shapely.to_wkb(shapely.orient_polygons(shape, exterior_cw=True))])
    assert rows(path, "SHAPE@AREA")[1][0] < 0
    for got in arcgdf.read(path).geometry:
        assert got.is_valid and got.area == pytest.approx(shape.area, abs=0.01)


def test_new_data_and_odd_names(gdb):
    data = gpd.GeoDataFrame({"2020 pop": [1, 2], "2020-pop": [3, 4], "ok": pd.to_datetime(["2020-01-01", None]), "Shape": ["a", "b"],
                             "flag": [True, False]}, geometry=gpd.points_from_xy([1, 2], [3, 4]), crs=4326)
    with pytest.warns(UserWarning, match="naming rules"):
        arcgdf.write(data, gdb + "\\new")
    assert len(fields(gdb + "\\new")) == 5 and rows(gdb + "\\new", "flag") == [(1,), (0,)]


def test_tables_memory_and_empty(gdb):
    arcgdf.write(pd.DataFrame({"a": [1, 2], "b": ["x", None]}), gdb + "\\notes")
    back = arcgdf.read(gdb + "\\notes")
    assert not isinstance(back, gpd.GeoDataFrame) and back.b.isna().tolist() == [False, True]
    back.loc[0, "a"] = 9
    assert arcgdf.update(back, gdb + "\\notes") == 1
    data = arcgdf.read(gdb + "\\pipes")
    with pytest.warns(UserWarning, match="memory"):
        arcpy.management.Delete("memory/pipes")
        arcgdf.write(data, "memory/pipes")
    memory = arcgdf.read("memory/pipes")
    assert len(memory) == 4
    memory.loc[0, "NOTE"] = "m"
    assert arcgdf.update(memory, "memory/pipes") == 1
    arcgdf.write(data[:0], gdb + "\\empty")
    assert fields(gdb + "\\empty")["MATERIAL"] == fields(gdb + "\\pipes")["MATERIAL"]
    assert len(arcgdf.read(gdb + "\\empty")) == 0


def test_selection_where_and_columns(gdb):
    arcpy.management.MakeFeatureLayer(gdb + "\\pipes", "picked")
    arcpy.management.SelectLayerByAttribute("picked", "NEW_SELECTION", "OBJECTID IN (1, 3)")
    data = arcgdf.read("picked", columns=["material"])
    assert data.OBJECTID.tolist() == [1, 3] and list(data.columns) == ["OBJECTID", "MATERIAL", "geometry"]
    data["MATERIAL"] = "CI"
    assert arcgdf.update(data, "picked") == 1
    assert len(arcgdf.read("picked")) == 2
    assert arcgdf.read(gdb + "\\pipes", where="YEAR_IN > 2000").OBJECTID.tolist() == [3]
    with pytest.raises(ValueError, match="nope"):
        arcgdf.read(gdb + "\\pipes", columns=["nope"])


def test_domain_with_the_same_name_but_other_choices(gdb, tmp_path):
    arcpy.management.CreateFileGDB(str(tmp_path), "other.gdb")
    other = str(tmp_path / "other.gdb")
    arcpy.management.CreateDomain(other, "Mat", "", "TEXT", "CODED")
    arcpy.management.AddCodedValueToDomain(other, "Mat", "W", "Wood")
    arcgdf.write(arcgdf.read(gdb + "\\pipes"), other + "\\a")
    arcgdf.write(arcgdf.read(gdb + "\\pipes"), other + "\\b")
    assert fields(other + "\\a")["MATERIAL"][4] == fields(other + "\\b")["MATERIAL"][4] == "Mat_2"


def test_feature_dataset_and_paths(gdb, tmp_path):
    arcpy.management.CreateFeatureDataset(gdb, "water", SR)
    data = arcgdf.read(gdb + "\\pipes")
    arcgdf.write(data, tmp_path / "t.gdb" / "water" / "inside")
    back = arcgdf.read(tmp_path / "t.gdb" / "water" / "inside")
    assert fields(gdb + "\\water\\inside")["MATERIAL"][4] == "Mat"
    back.loc[0, "NOTE"] = "x"
    assert arcgdf.update(back, gdb + "\\water\\inside") == 1
    with pytest.raises(ValueError, match="to_file"):
        arcgdf.write(data, tmp_path / "x.shp")
    with pytest.raises(FileNotFoundError):
        arcgdf.read(gdb + "\\nothing")


def test_custom_coordinate_systems(gdb):
    for i, crs in enumerate(("ESRI:102003", "+proj=laea +lat_0=40 +lon_0=-100 +datum=WGS84 +units=m")):
        data = gpd.GeoDataFrame({"a": [1]}, geometry=[SQUARE], crs=crs)
        arcgdf.write(data, gdb + f"\\custom{i}")
        back = arcgdf.read(gdb + f"\\custom{i}")
        assert back.to_crs(4326).geometry[0].equals_exact(data.to_crs(4326).geometry[0], 1e-7)


def test_nothing_warns_on_a_normal_round_trip(gdb):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        arcgdf.write(arcgdf.read(gdb + "\\pipes"), gdb + "\\quiet")
