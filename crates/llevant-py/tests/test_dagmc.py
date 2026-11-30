"""End-to-end tests for pure-Rust DAGMC (``.h5m``), STL, and OBJ CAD support."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import h5py
import numpy as np
import pytest

import llevant


def _box_mesh(half: float) -> tuple[np.ndarray, np.ndarray]:
    """Return vertices ``(8, 3)`` and outward-oriented triangles ``(12, 3)`` for ``[-half, half]^3``."""
    h = float(half)
    verts = np.array(
        [
            [-h, -h, -h],
            [h, -h, -h],
            [h, h, -h],
            [-h, h, -h],
            [-h, -h, h],
            [h, -h, h],
            [h, h, h],
            [-h, h, h],
        ],
        dtype=np.float64,
    )
    quads = [
        (0, 3, 2, 1),  # -Z
        (4, 5, 6, 7),  # +Z
        (0, 1, 5, 4),  # -Y
        (3, 7, 6, 2),  # +Y
        (0, 4, 7, 3),  # -X
        (1, 2, 6, 5),  # +X
    ]
    tris = []
    for a, b, c, d in quads:
        n = np.cross(verts[b] - verts[a], verts[c] - verts[a])
        center = (verts[a] + verts[b] + verts[c] + verts[d]) * 0.25
        if float(np.dot(n, center)) < 0.0:
            tris.append((a, c, b))
            tris.append((a, d, c))
        else:
            tris.append((a, b, c))
            tris.append((a, c, d))
    return verts, np.array(tris, dtype=np.uint64)


def _pad_bytes(strings: list[str], width: int) -> np.ndarray:
    """Encode strings as zero-padded HDF5 fixed-length ``|S{width}`` array."""
    arr = np.zeros(len(strings), dtype=f"|S{width}")
    for i, s in enumerate(strings):
        arr[i] = s.encode("ascii")[:width]
    return arr


def _write_dagmc_h5m(path: Path, libver: str) -> None:
    """Write a realistic MOAB DAGMC ``.h5m`` file with nested volumes and graveyard."""
    b2_v, b2_t = _box_mesh(2.0)  # Volume 1: [-2, 2]^3 -> 64 cm^3
    b4_v, b4_t = _box_mesh(4.0)  # Volume 2 outer: [-4, 4]^3 -> shell 512 - 64 = 448 cm^3
    b5_v, b5_t = _box_mesh(5.0)  # Graveyard inner: [-5, 5]^3
    b6_v, b6_t = _box_mesh(6.0)  # Graveyard outer: [-6, 6]^3

    coords = np.vstack([b2_v, b4_v, b5_v, b6_v])  # 32 vertices, handles 1..32
    node_start = 1
    tri_conn = np.vstack(
        [
            b2_t + node_start,
            b4_t + node_start + 8,
            b5_t + node_start + 16,
            b6_t + node_start + 24,
        ]
    ).astype(np.uint64)  # 48 triangles
    tri_start = node_start + len(coords)  # 33..80

    # EntitySets (handles 101..110):
    # 0 (101): Surface 1 (B2), forward=Vol1(105), reverse=Vol2(106) [ranged contents]
    # 1 (102): Surface 2 (B4), forward=Vol2(106), reverse=0         [explicit contents]
    # 2 (103): Surface 3 (B5), forward=0,         reverse=Vol3(107) [tests reverse sense]
    # 3 (104): Surface 4 (B6), forward=Vol3(107), reverse=0
    # 4 (105): Volume 1 (steel)
    # 5 (106): Volume 2 (water)
    # 6 (107): Volume 3 (Graveyard)
    # 7 (108): Group mat:steel/rho:-7.85
    # 8 (109): Group mat:water/rho:-1.0
    # 9 (110): Group mat:Graveyard
    set_start = 101
    s1, s2, s3, s4 = 101, 102, 103, 104
    v1, v2, v3 = 105, 106, 107
    g1, g2, g3 = 108, 109, 110

    contents_chunks = [
        [tri_start, 12],  # s1: ranged [start, count] (MHDF_SET_RANGE_BIT=0x08)
        list(range(tri_start + 12, tri_start + 24)),  # s2: explicit
        [tri_start + 24, 12],  # s3: ranged
        [tri_start + 36, 12],  # s4: ranged
        [],  # v1
        [],  # v2
        [],  # v3
        [v1],  # g1
        [v2],  # g2
        [v3],  # g3
    ]
    children_chunks = [
        [],
        [],
        [],
        [],
        [s1],  # v1
        [s1, s2],  # v2
        [s3, s4],  # v3
        [],
        [],
        [],
    ]
    flags_list = [0x08, 0, 0x08, 0x08, 0, 0, 0, 0, 0, 0]

    contents_flat: list[int] = []
    children_flat: list[int] = []
    sets_list = np.zeros((10, 4), dtype=np.int64)
    c_end = -1
    ch_end = -1
    for i in range(10):
        if contents_chunks[i]:
            contents_flat.extend(contents_chunks[i])
            c_end += len(contents_chunks[i])
        if children_chunks[i]:
            children_flat.extend(children_chunks[i])
            ch_end += len(children_chunks[i])
        sets_list[i] = [c_end, ch_end, -1, flags_list[i]]

    ds_kwargs: dict[str, object] = {}
    if libver == "latest":
        ds_kwargs = {"compression": "gzip", "compression_opts": 4, "shuffle": True}

    def create_ds(grp: h5py.Group, name: str, data: np.ndarray) -> h5py.Dataset:
        kwargs = dict(ds_kwargs)
        if kwargs and data.ndim >= 1:
            kwargs["chunks"] = data.shape
        return grp.create_dataset(name, data=data, **kwargs)

    with h5py.File(path, "w", libver=libver) as f:
        tstt = f.create_group("tstt")
        nodes = tstt.create_group("nodes")
        nc = create_ds(nodes, "coordinates", coords)
        nc.attrs["start_id"] = np.int64(node_start)

        elems = tstt.create_group("elements")
        tri3 = elems.create_group("Tri3")
        tc = create_ds(tri3, "connectivity", tri_conn)
        tc.attrs["start_id"] = np.int64(tri_start)

        sets = tstt.create_group("sets")
        sl = create_ds(sets, "list", sets_list)
        sl.attrs["start_id"] = np.int64(set_start)
        create_ds(sets, "contents", np.array(contents_flat, dtype=np.uint64))
        create_ds(sets, "children", np.array(children_flat, dtype=np.uint64))

        tags = tstt.create_group("tags")

        gd = tags.create_group("GEOM_DIMENSION")
        create_ds(gd, "id_list", np.array([s1, s2, s3, s4, v1, v2, v3], dtype=np.uint64))
        create_ds(gd, "values", np.array([2, 2, 2, 2, 3, 3, 3], dtype=np.int32))

        gid = tags.create_group("GLOBAL_ID")
        create_ds(gid, "id_list", np.array([s1, s2, s3, s4, v1, v2, v3], dtype=np.uint64))
        create_ds(gid, "values", np.array([1, 2, 3, 4, 1, 2, 3], dtype=np.int32))

        gs = tags.create_group("GEOM_SENSE_2")
        create_ds(gs, "id_list", np.array([s1, s2, s3, s4], dtype=np.uint64))
        create_ds(
            gs,
            "values",
            np.array([[v1, v2], [v2, 0], [0, v3], [v3, 0]], dtype=np.uint64),
        )

        cat = tags.create_group("CATEGORY")
        create_ds(cat, "id_list", np.array([g1, g2, g3], dtype=np.uint64))
        create_ds(cat, "values", _pad_bytes(["Group", "Group", "Group"], 32))

        nm = tags.create_group("NAME")
        create_ds(nm, "id_list", np.array([g1, g2, g3], dtype=np.uint64))
        create_ds(
            nm,
            "values",
            _pad_bytes(["mat:steel/rho:-7.85", "mat:water/rho:-1.0", "mat:Graveyard"], 32),
        )


def _write_binary_stl(path: Path, half: float) -> None:
    """Write a watertight binary STL cube (testing header starting with ``solid ``)."""
    verts, tris = _box_mesh(half)
    header = b"solid tricky_binary_cube".ljust(80, b"\0")
    buf = bytearray(header)
    buf.extend(struct.pack("<I", len(tris)))
    for i0, i1, i2 in tris:
        v0, v1, v2 = verts[int(i0)], verts[int(i1)], verts[int(i2)]
        n = np.cross(v1 - v0, v2 - v0)
        norm = float(np.linalg.norm(n))
        if norm > 0:
            n = n / norm
        buf.extend(struct.pack("<3f", float(n[0]), float(n[1]), float(n[2])))
        for v in (v0, v1, v2):
            buf.extend(struct.pack("<3f", float(v[0]), float(v[1]), float(v[2])))
        buf.extend(struct.pack("<H", 0))
    path.write_bytes(bytes(buf))


def _write_ascii_stl_two_boxes(path: Path) -> None:
    """Write a multi-solid ASCII STL with separated steel & water cubes."""
    lines: list[str] = []
    for name, shift, half in (
        ("mat:steel/rho:-7.85", np.array([-3.0, 0.0, 0.0]), 1.0),
        ("mat:water/rho:-1.0", np.array([3.0, 0.0, 0.0]), 1.0),
    ):
        verts, tris = _box_mesh(half)
        verts = verts + shift
        lines.append(f"solid {name}")
        for i0, i1, i2 in tris:
            v0, v1, v2 = verts[int(i0)], verts[int(i1)], verts[int(i2)]
            lines.append("  facet normal 0 0 0")
            lines.append("    outer loop")
            for v in (v0, v1, v2):
                lines.append(f"      vertex {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
            lines.append("    endloop")
            lines.append("  endfacet")
        lines.append(f"endsolid {name}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_obj_box(path: Path, half: float) -> None:
    """Write a quad-based OBJ cube under group ``mat:copper``."""
    h = float(half)
    verts = [
        (-h, -h, -h),
        (h, -h, -h),
        (h, h, -h),
        (-h, h, -h),
        (-h, -h, h),
        (h, -h, h),
        (h, h, h),
        (-h, h, h),
    ]
    quads = [
        (1, 4, 3, 2),
        (5, 6, 7, 8),
        (1, 2, 6, 5),
        (4, 8, 7, 3),
        (1, 5, 8, 4),
        (2, 3, 7, 6),
    ]
    lines = ["o shield_box", "g mat:copper"]
    for x, y, z in verts:
        lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
    for q in quads:
        lines.append(f"f {q[0]} {q[1]} {q[2]} {q[3]}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


ANALYTIC_MCNP = """Analytic nested boxes matching DAGMC fixture
1 1 -7.85 -1     imp:n=1
2 2 -1.0   1 -2  imp:n=1
3 0        2 -3  imp:n=1
4 0        3     imp:n=0

1 rpp -2.0 2.0 -2.0 2.0 -2.0 2.0
2 rpp -4.0 4.0 -4.0 4.0 -4.0 4.0
3 rpp -4.4 4.4 -4.4 4.4 -4.4 4.4

m1 26000.80c -0.70 24000.80c -0.18 28000.80c -0.12
m2 1001.80c 2.0 8016.80c 1.0
"""


@pytest.mark.parametrize("libver", ["earliest", "latest"])
def test_dagmc_h5m_end_to_end(tmp_path: Path, libver: str) -> None:
    h5m_path = tmp_path / f"nested_{libver}.h5m"
    _write_dagmc_h5m(h5m_path, libver=libver)

    model = llevant.from_dagmc(h5m_path)
    model_via_load = llevant.load(h5m_path)
    assert len(model.cells) == len(model_via_load.cells)
    assert model.info()["cells"] == len(model.cells)
    assert model.diagnostics == []

    # Locate core, water jacket, void gap, and graveyard
    assert model.locate([0.0, 0.0, 0.0]).cell == 1
    assert model.locate([3.0, 0.0, 0.0]).cell == 2
    assert model.locate([5.5, 0.0, 0.0]).cell == 3  # graveyard
    # Outside core+water but inside outer env box is void cell 4
    void_loc = model.locate([4.2, 0.0, 0.0])
    assert void_loc.cell == 4

    # Trace along +X through water jacket -> steel core -> water jacket -> void -> graveyard
    segs = model.trace([-3.5, 0.0, 0.0], [5.8, 0.0, 0.0])
    crossed_ids = [s.label.cell for s in segs]
    assert 2 in crossed_ids and 1 in crossed_ids

    # Deterministic voxel volume + mass check
    vols = model.volumes(h=0.25)
    by_mat = {g.number: g for g in vols.by("material") if g.number is not None}
    assert 1 in by_mat and 2 in by_mat
    tol1 = max(4.0 * by_mat[1].sigma, 0.25)
    tol2 = max(4.0 * by_mat[2].sigma, 0.5)
    assert math.isclose(by_mat[1].volume, 64.0, abs_tol=tol1)
    assert math.isclose(by_mat[2].volume, 448.0, abs_tol=tol2)
    assert by_mat[1].mass is not None and by_mat[2].mass is not None
    assert math.isclose(by_mat[1].mass, 64.0 * 7.85, abs_tol=tol1 * 7.85)
    assert math.isclose(by_mat[2].mass, 448.0 * 1.0, abs_tol=tol2)

    # Geometry check inside problem box (no gaps / overlaps)
    assert model.check(0.25) == []

    # Cross-section slice & 3D CPU render
    simg = model.slice(z=0.0, width=160, colour="material", outline=True)
    assert simg.width == 160 and simg.height == 160
    rimg = model.render(size=(160, 120), colour="realistic")
    assert rimg.width == 160 and rimg.height == 120

    # Differential comparison against analytic MCNP equivalent
    analytic = llevant.from_text(ANALYTIC_MCNP)
    diff = llevant.diff_models(
        model,
        analytic,
        by="material",
        region=((-3.9, -3.9, -3.9), (3.9, 3.9, 3.9)),
        samples=6000,
    )
    assert diff["agreement_pct"] >= 99.9, f"unexpected diff: {diff}"

    # CLI commands work directly on .h5m
    assert llevant.main(["llevant", "info", str(h5m_path)]) == 0
    assert llevant.main(["llevant", "volume", str(h5m_path), "--mass", "--h", "0.5"]) == 0


def test_stl_and_obj_cad_loading(tmp_path: Path) -> None:
    bin_stl = tmp_path / "cube_solid_header.stl"
    _write_binary_stl(bin_stl, half=1.5)  # volume = 27.0 cm^3
    m_bin = llevant.from_cad(bin_stl)
    assert m_bin.locate([0.0, 0.0, 0.0]).cell == 1
    vols_bin = m_bin.volumes(h=0.25)
    by_cell_bin = {g.number: g for g in vols_bin.by("cell") if g.number is not None}
    assert math.isclose(by_cell_bin[1].volume, 27.0, abs_tol=0.3)

    ascii_stl = tmp_path / "two_boxes.stl"
    _write_ascii_stl_two_boxes(ascii_stl)  # two 2x2x2 cubes (8 cm^3 each)
    m_ascii = llevant.from_cad(ascii_stl)
    assert m_ascii.locate([-3.0, 0.0, 0.0]).cell == 1
    assert m_ascii.locate([3.0, 0.0, 0.0]).cell == 2
    by_cell = {g.number: g for g in m_ascii.volumes(h=0.25).by("cell") if g.number is not None}
    assert math.isclose(by_cell[1].volume, 8.0, abs_tol=0.2)
    assert math.isclose(by_cell[2].volume, 8.0, abs_tol=0.2)

    obj_path = tmp_path / "copper_cube.obj"
    _write_obj_box(obj_path, half=1.0)  # volume = 8.0 cm^3
    m_obj = llevant.from_cad(obj_path)
    assert m_obj.locate([0.0, 0.0, 0.0]).cell == 1
    mats_obj = [g for g in m_obj.volumes(h=0.2).by("material") if g.number is not None and g.number > 0]
    assert len(mats_obj) >= 1
    assert math.isclose(mats_obj[0].volume, 8.0, abs_tol=0.15)
    assert mats_obj[0].mass is not None
    assert math.isclose(mats_obj[0].mass, 8.0 * 8.96, abs_tol=1.5)

    with pytest.raises(ValueError, match="Expected a DAGMC file"):
        llevant.from_dagmc(bin_stl)
