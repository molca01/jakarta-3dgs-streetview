from pipeline.overlays import clip_to_corridor, corridor_bbox, osm_to_geojson, overpass_query

ANCHOR = {"lat": -6.2043, "lon": 106.8225, "alt_m": 0.0}
MANIFEST = {
    "anchor_wgs84": ANCHOR,
    "trajectory_enu": [{"pos": [0.0, -float(i), 0.0]} for i in range(0, 101, 5)],  # 100 m due south
    "clipping_polygon_wgs84": [[106.8224, -6.2042], [106.8226, -6.2042], [106.8226, -6.2053], [106.8224, -6.2053],
                               [106.8224, -6.2042]],
}

OSM = {"elements": [
    {"type": "way", "id": 1, "tags": {"highway": "primary", "lanes": "4", "oneway": "yes", "name": "Jl. Sudirman"},
     "geometry": [{"lat": -6.2040, "lon": 106.8226}, {"lat": -6.2060, "lon": 106.8226}]},
    {"type": "way", "id": 2, "tags": {"highway": "residential"},
     "geometry": [{"lat": -6.2100, "lon": 106.8300}, {"lat": -6.2101, "lon": 106.8301}]},  # ~1 km away
    {"type": "way", "id": 3, "tags": {"highway": "trunk"},
     "geometry": [{"lat": -6.2045, "lon": 106.8223}, {"lat": -6.2050, "lon": 106.8223}]},
    {"type": "node", "id": 10, "lat": -6.2045, "lon": 106.8225, "tags": {"highway": "traffic_signals"}},
    {"type": "node", "id": 11, "lat": -6.2047, "lon": 106.8225, "tags": {"highway": "crossing", "crossing": "zebra"}},
]}


def test_osm_to_geojson_lanes_and_kinds():
    fc = osm_to_geojson(OSM)
    by_id = {f["properties"]["osm_id"]: f["properties"] for f in fc["features"]}
    assert by_id[1]["lanes"] == 4 and by_id[1]["lanes_tagged"] and by_id[1]["oneway"]
    assert by_id[3]["lanes"] == 3 and not by_id[3]["lanes_tagged"]  # trunk default
    assert by_id[2]["lanes"] == 2  # two-way residential default
    assert by_id[10]["kind"] == "signal" and by_id[11]["kind"] == "crossing"
    assert "OpenStreetMap" in fc["attribution"]


def test_clip_drops_far_features():
    fc = clip_to_corridor(osm_to_geojson(OSM), MANIFEST)
    ids = {f["properties"]["osm_id"] for f in fc["features"]}
    assert ids == {1, 3, 10, 11}


def test_bbox_and_query():
    s, w, n, e = corridor_bbox(MANIFEST, margin_m=60)
    assert s < -6.2053 and n > -6.2042 and w < 106.8224 and e > 106.8226
    q = overpass_query((s, w, n, e))
    assert "traffic_signals" in q and q.startswith("[out:json]")


def _sq(x0, y0, d):
    return [{"lon": x0, "lat": y0}, {"lon": x0 + d, "lat": y0}, {"lon": x0 + d, "lat": y0 + d},
            {"lon": x0, "lat": y0 + d}, {"lon": x0, "lat": y0}]


def test_building_heights():
    from pipeline.overlays import building_height
    assert building_height({"building": "yes", "height": "120 m"})[1] == 120.0
    assert building_height({"building": "office", "building:levels": "10"})[1:] == (33.0, True)
    assert building_height({"building": "house"})[1:] == (6.0, False)
    assert building_height({"building:part": "yes", "height": "50", "min_height": "20"})[:2] == (20.0, 50.0)
    assert building_height({"building": "yes", "height": "garbage"})[1] == 8.0


def test_outline_with_parts_is_dropped():
    from pipeline.overlays import osm_buildings_to_geojson
    osm = {"elements": [
        {"type": "way", "id": 1, "tags": {"building": "yes", "height": "10"}, "geometry": _sq(106.8, -6.2, 0.001)},
        {"type": "way", "id": 2, "tags": {"building:part": "yes", "height": "150"}, "geometry": _sq(106.8002, -6.1998, 0.0004)},
        {"type": "way", "id": 3, "tags": {"building": "house"}, "geometry": _sq(106.81, -6.2, 0.0002)},
        {"type": "way", "id": 4, "tags": {"building": "yes"}, "geometry": _sq(106.82, -6.2, 0.0002)[:3]},  # degenerate
    ]}
    fc = osm_buildings_to_geojson(osm)
    ids = sorted(f["properties"]["osm_id"] for f in fc["features"])
    assert ids == [2, 3]
    tower = next(f for f in fc["features"] if f["properties"]["osm_id"] == 2)
    assert tower["properties"]["height_m"] == 150.0 and tower["properties"]["height_tagged"]
