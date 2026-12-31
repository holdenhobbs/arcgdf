"""These run anywhere. test_arcgis.py needs ArcGIS Pro."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest
import shapely
from arcgdf import convert


def field(kind, **more):
    return {"name": "F", "type": kind, "length": 5, "nullable": True, **more}


@pytest.mark.parametrize("kind, good", [
    ("SmallInteger", [1, None]), ("Integer", [2.0, np.nan]), ("BigInteger", [2**40, None]), ("SmallInteger", [True, False]),
    ("Double", [1.5, None]), ("Single", [1, 2]), ("String", ["abc", None]), ("DateOnly", [dt.date(2020, 1, 2), None]),
    ("Date", [dt.datetime(2020, 1, 2, 3), None]), ("TimeOnly", [dt.time(3), None]), ("Blob", [b"a", None]),
    ("Guid", ["e591bea3-5526-4dcb-8180-d5b7919f25da", None]), ("TimestampOffset", ["2020-01-01T05:00:00-06:00", None]),
    ("String", [None, None]), ("Integer", [None, None]), ("Date", [None, None])])
def test_values_that_fit(kind, good):
    out = convert.to_python(convert.fit(pd.Series(good, dtype=object), field(kind)))
    assert [v is None for v in out] == [pd.isna(v) for v in good]


@pytest.mark.parametrize("kind, bad", [
    ("SmallInteger", 40000), ("SmallInteger", 1.7), ("Integer", 2**31), ("Integer", "5"), ("Double", float("inf")),
    ("Double", "x"), ("Single", 1e300), ("String", "too long"), ("String", 5), ("Date", "not a date"), ("Date", 5),
    ("Date", "2020-01-01"), ("Date", dt.datetime(2020, 1, 1, 5, 6, 7, 5000)), ("Single", 16777217), ("String", "\U0001f600" * 3),
    ("TimeOnly", dt.time(1, 2, 3, 9)), ("DateOnly", dt.datetime(2020, 1, 1, 5)), ("Guid", "x"), ("TimeOnly", "5:00"), ("TimestampOffset", "x"), ("Blob", "x")])
def test_values_that_do_not_fit_are_refused(kind, bad):
    with pytest.raises(ValueError, match="F "):
        convert.fit(pd.Series([bad]), field(kind))


def test_empty_values_in_a_required_field_are_refused():
    with pytest.raises(ValueError, match="can't be empty"):
        convert.fit(pd.Series([1, None]), field("Integer", nullable=False))


def test_time_zones():
    utc = pd.Series(pd.to_datetime(["2020-01-01 05:00"]).tz_localize("UTC"), name="x")
    assert convert.fit(utc, field("Date"))[0] == pd.Timestamp("2020-01-01 05:00") and convert.infer(utc)["type"] == "Date"
    local = utc.dt.tz_convert("America/Chicago")
    assert convert.infer(local)["type"] == "TimestampOffset"
    with pytest.raises(ValueError, match="time zone"):
        convert.fit(local, field("Date"))


@pytest.mark.parametrize("values, kind", [
    ([1, 2], "Integer"), ([2**40], "BigInteger"), ([1.5], "Double"), ([True], "SmallInteger"), (["a"], "String"),
    ([dt.date(2020, 1, 1)], "DateOnly"), (pd.to_datetime(["2020-01-01"]), "Date"), (pd.Categorical(["a"]), "String"),
    ([dt.time(1)], "TimeOnly"), ([None], "String")])
def test_infer(values, kind):
    assert convert.infer(pd.Series(values, name="x"))["type"] == kind


def test_infer_refuses_lists():
    with pytest.raises(ValueError, match="can't store"):
        convert.infer(pd.Series([[1], [2]], name="x"))


def test_labels_go_both_ways():
    codes = [["A", "Same"], ["B", "Same"], ["C", "Other"], ["D", "A"]]
    start, unlisted = pd.Series(["A", "B", "C", "D", None, "Z", "Other"], dtype=object), []
    shown = convert.to_labels(start, codes, unlisted)
    assert shown.tolist() == ["Same (A)", "Same (B)", "Other", "A", None, "Z", "Other (not on the list)"]
    assert convert.from_labels(shown, codes, "F", unlisted).tolist() == start.tolist()
    with pytest.raises(ValueError, match="isn't one of the choices"):
        convert.from_labels(pd.Series(["Nope"]), codes, "F")


def test_different():
    a, b = pd.Series([1, None, 3, None], dtype="Int64"), pd.Series([1, None, 4, 5], dtype="Int64")
    assert convert.different(a, b).tolist() == [False, False, True, True]


def test_shape_types():
    def kind(*wkt):
        return convert.shape_type(np.array(shapely.from_wkt(list(wkt)), dtype=object))
    assert kind("POINT (1 1)", None) == "Point"
    assert kind("POINT (1 1)", "MULTIPOINT ((1 1), (2 2))") == "Multipoint"
    assert kind("POLYGON ((0 0, 1 0, 1 1, 0 0))", "POLYGON EMPTY") == "Polygon"
    assert kind(None) is None
    with pytest.raises(ValueError, match="mixes"):
        kind("POINT (1 1)", "LINESTRING (0 0, 1 1)")


def test_moved_notices_elevations():
    a = np.array(shapely.from_wkt(["POINT Z (1 1 5)", "POINT Z (1 1 5)", "POINT Z (1 1 5)", None]), dtype=object)
    b = np.array(shapely.from_wkt(["POINT Z (1 1 5)", "POINT Z (1 1 9)", "POINT Z (2 1 5)", None]), dtype=object)
    assert convert.moved(a, b, 0.01).tolist() == [False, True, True, False]


def test_shapes_that_mix_elevations_or_cross_themselves_are_refused():
    def check(*wkt):
        convert.check_shapes(np.array(shapely.from_wkt(list(wkt)), dtype=object))
    check("POINT Z (1 1 1)", None, "POINT EMPTY")
    check("POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0), (0 0, 2 1, 1 2, 0 0))")
    with pytest.raises(ValueError, match="elevations"):
        check("POINT Z (1 1 1)", "POINT (1 1)")
    with pytest.raises(ValueError, match="cross themselves"):
        check("POLYGON ((0 0, 10 10, 10 0, 0 10, 0 0))")
