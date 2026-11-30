"""Tests for `llevant.to_openmc`, `Model.to_openmc_xml`, `llevant.diff_models`, and `Model.diff_slice`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import llevant

REPO_ROOT = Path(__file__).resolve().parents[3]
CASK_MCNP = REPO_ROOT / "docs" / "examples" / "cask.i"

PIN_A = """Pin A
1 1 -10.0 -1    imp:n=1
2 2 -1.0   1 -2 imp:n=1
9 0        2    imp:n=0

1 so 1.0
2 so 4.0

m1 92235.80c 1.0
m2 1001.80c 2 8016.80c 1
"""

PIN_B = """Pin B shifted
1 1 -10.0 -1    imp:n=1
2 2 -1.0   1 -2 imp:n=1
9 0        2    imp:n=0

1 s 1.2 0 0 1.0
2 so 4.0

m1 92235.80c 1.0
m2 1001.80c 2 8016.80c 1
"""


def test_to_openmc_roundtrip_and_verify(tmp_path: Path) -> None:
    out_xml = tmp_path / "cask_model.xml"
    xml = llevant.to_openmc(CASK_MCNP, output=out_xml, verify=True)
    assert out_xml.is_file()
    assert "<model>" in xml
    assert "<lattice" in xml

    m_orig = llevant.load(CASK_MCNP)
    xml2, warnings = m_orig.to_openmc_xml()
    assert isinstance(warnings, list)
    assert xml2 == xml

    rep = llevant.diff_models(m_orig, out_xml, samples=5000)
    assert rep["agreement_pct"] == 100.0
    assert rep["differing"] == 0


def test_diff_models_and_visual_plots(tmp_path: Path) -> None:
    ma = llevant.from_text(PIN_A)
    mb = llevant.from_text(PIN_B)

    same = llevant.diff_models(ma, ma, samples=2000, h=0.5)
    assert same["agreement_pct"] == 100.0
    assert same["differing"] == 0
    assert same["diff_bbox"] is None
    assert all(abs(d["delta_vol"]) < 1e-6 for d in same["volume_deltas"])

    plot_dir = tmp_path / "diff_plots"
    diff_rep = llevant.diff_models(
        ma,
        mb,
        samples=6000,
        h=0.5,
        plots=plot_dir,
        px=160,
    )
    assert diff_rep["differing"] > 0
    assert diff_rep["agreement_pct"] < 100.0
    assert diff_rep["diff_bbox"] is not None
    assert diff_rep["transitions"]
    assert (plot_dir / "diff_xy.png").is_file()
    assert (plot_dir / "diff_xz.png").is_file()
    assert (plot_dir / "diff_yz.png").is_file()
    report_json = json.loads((plot_dir / "report.json").read_text(encoding="utf-8"))
    assert report_json["differing"] == diff_rep["differing"]

    img = ma.diff_slice(mb, z=0.0, width=160, by="material")
    assert img.width == 160
    assert img.height == 160
    out_png = tmp_path / "direct_slice.png"
    img.save(out_png)
    assert out_png.is_file()


def test_diff_slice_requires_single_axis() -> None:
    ma = llevant.from_text(PIN_A)
    with pytest.raises(ValueError, match="give one of"):
        ma.diff_slice(ma)
