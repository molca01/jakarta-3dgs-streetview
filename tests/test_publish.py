from pipeline.publish import grid_chunk


def test_grid_chunk_matches_dt_traffic_chunks():
    # boxes from DT Traffic's public/data/site.json
    assert grid_chunk(106.8225, -6.2042) == ("c256_115", [106.8, -6.25, 106.85, -6.2])
    assert grid_chunk(106.775, -6.27)[0] == "c255_114"
    assert grid_chunk(106.80, -6.25)[0] == "c256_115"  # a cell owns its west/south edges
