from pipeline.publish import grid_chunk


def test_grid_chunk_matches_dt_traffic_chunks():
    # boxes from DT Traffic's public/data/site.json
    assert grid_chunk(106.8225, -6.2042) == ("c256_115", [106.8, -6.25, 106.85, -6.2])
    assert grid_chunk(106.775, -6.27)[0] == "c255_114"
    assert grid_chunk(106.80, -6.25)[0] == "c256_115"  # a cell owns its west/south edges


def test_occupancy_bit_order_is_x_fastest_lsb_first():
    # the contract DT Traffic reads (twin/occupancy.ts): bit i = x + nx * (y + ny * z), LSB first
    import numpy as np
    from pipeline.occupancy import build_occupancy
    from pipeline.splats import Splats
    pt = np.array([[1.25, 0.25, 0.25]] * 2, np.float32)  # two splats in one voxel, 1 m east of the path's start
    s = Splats(pt, np.full((2, 3), np.log(0.1), np.float32), np.tile([1, 0, 0, 0], (2, 1)).astype(np.float32),
               np.full(2, 5.0, np.float32), np.zeros((2, 3), np.float32), np.zeros((2, 0, 3), np.float32))
    bits, meta = build_occupancy(s, np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), voxel_m=0.5, reach_m=2, below_m=1, top_m=2)
    nx, ny, _ = meta["dims"]
    i, j, k = (np.floor((pt[0] - meta["origin"]) / 0.5)).astype(int)
    n = i + nx * (j + ny * k)
    assert meta["solid"] == 1
    assert bits[n // 8] == 1 << (n % 8)
