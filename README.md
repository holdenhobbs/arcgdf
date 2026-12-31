# arcgdf

Move layers between ArcGIS Pro and GeoPandas without losing domains, aliases or field types.

```python
import arcgdf

parcels = arcgdf.read(r"C:\data\city.gdb\parcels")      # a normal GeoDataFrame
parcels.loc[parcels.ACRES > 5, "ZONING"] = "R1"

arcgdf.update(parcels, r"C:\data\city.gdb\parcels")     # save your edits to the same layer
arcgdf.write(parcels, r"C:\data\city.gdb\parcels_new")  # or save a new layer
```

## Installation

In ArcGIS Pro's Python Command Prompt:

```
pip install https://github.com/holdenhobbs/arcgdf/archive/refs/heads/main.zip
```

Requires ArcGIS Pro. Tested with version 3.7.

## Usage

```python
# Read only some fields and rows
arcgdf.read(layer, columns=["PARCEL_ID", "ZONING"], where="ACRES > 5")

# Show domain descriptions ("Residential") instead of codes ("R1")
arcgdf.read(layer, labels=True)

# Give a result the field settings of another layer, for example after a dissolve
arcgdf.write(zones, new_layer, like=layer)
```

`update()` writes only the cells you changed. It stops with an error, and saves nothing, if a value doesn't fit its field or someone else changed the same row. `write()` never overwrites an existing layer.

## Why not the built-in tools?

The same layer, read into a dataframe and saved again:

| | arcgdf | Esri's dataframe | GeoPandas |
|---|---|---|---|
| Field aliases | Kept | Lost | Lost |
| Dropdown lists (domains) | Kept | Lost | Lost |
| Text field length of 10 | 10 | 3 | 65,536 |
| Short integer field | Short integer | Long integer | Decimal |
| Date-only field | Date only | **Time only, 00:00** | Date and time |

<sub>ArcGIS Pro 3.7, arcgis 2.4.3 with default options, GeoPandas 1.2.1.</sub>

## Limitations

- `update()` changes your layer and can't be undone, so keep a backup.
- `update()` works on geodatabases, not shapefiles. Enterprise geodatabases are untested.
- Curves become short straight lines when read. `update()` keeps the original curve unless you edit that shape.
- New layers don't copy attachments, relationships, attribute rules or metadata.
- In the Python window inside ArcGIS Pro, run `import sys, site; sys.path.append(site.getusersitepackages())` first.

## License

MIT
