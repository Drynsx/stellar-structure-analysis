from pathlib import Path

import pytest

from stellar_analyzer.core.data_loader import deduplicate_mesa_jobs, read_mesa_profile_header
from stellar_analyzer.core.evolution_stage import STAGES, classify_evolution_stage
from stellar_analyzer.core.validation import assess_multitrack_manifest

ROOT = Path(__file__).parents[1]


def _header(**overrides):
    base = {"center_h1": 0.70, "center_he4": 0.28, "photosphere_l": 1.0, "power_nuc_burn": 1.0,
            "power_he_burn": 0.0, "center_eta": -5.0}
    return {**base, **overrides}


@pytest.mark.parametrize(
    "header, stage",
    [
        (_header(power_nuc_burn=0.1), "pre-main-sequence"),
        (_header(center_h1=0.40), "main-sequence"),
        (_header(center_h1=0.70, power_nuc_burn=0.95), "main-sequence"),
        (_header(center_h1=0.0, center_he4=0.98, power_nuc_burn=50.0, photosphere_l=50.0), "post-main-sequence"),
        (_header(center_h1=0.0, center_he4=0.5, power_nuc_burn=50.0, power_he_burn=20.0), "core-helium-burning"),
        (_header(center_h1=0.0, center_he4=0.0, power_nuc_burn=900.0, photosphere_l=1000.0), "post-core-helium-burning"),
        (_header(center_h1=0.0, center_he4=0.0, power_nuc_burn=0.001, photosphere_l=1.0, center_eta=40.0), "remnant-cooling"),
    ],
)
def test_classify_evolution_stage_rules(header, stage):
    assert classify_evolution_stage(header, initial_center_h1=0.70) == stage
    assert stage in STAGES


def test_duplicate_mesa_jobs_are_detected_by_identical_inlist(tmp_path):
    for name, text in (("a", "mass=1"), ("b", "mass=1"), ("c", "mass=2")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "inlist").write_text(text)
    (tmp_path / "d").mkdir()  # no inlist: always kept
    kept, dropped = deduplicate_mesa_jobs([tmp_path / n for n in "abcd"])
    assert [job.name for job in kept] == ["a", "c", "d"]
    assert dropped == {"b": "a"}


def test_bundled_duplicate_tracks_are_flagged():
    jobs = sorted((ROOT / "data" / "raw").glob("MESA-Web_Job_*"))
    if len(jobs) < 12:
        pytest.skip("bundled 12-track set not present")
    _, dropped = deduplicate_mesa_jobs(jobs)
    assert dropped == {
        "MESA-Web_Job_07072672334": "MESA-Web_Job_07072672332",
        "MESA-Web_Job_08042673002": "MESA-Web_Job_07232672690",
    }


def test_header_reader_returns_initial_mass():
    profile = ROOT / "data" / "raw" / "MESA-Web_Job_03242664908" / "profile1.data"
    header = read_mesa_profile_header(profile)
    assert header["initial_mass"] == pytest.approx(1.0)
    assert 0.0 < header["center_h1"] <= 1.0


def test_multitrack_coverage_uses_initial_mass_when_present():
    rows = []
    for track, initial, current in (("a", 0.8, 0.8), ("b", 1.0, 1.0), ("c", 2.0, 1.9), ("d", 5.0, 0.9)):
        for age in (1.0, 2.0, 3.0):
            rows.append({"track_id": track, "source": "MESA", "model_version": "t", "mass_msun": current,
                         "initial_mass_msun": initial, "metallicity": 0.02, "age_years": age,
                         "evolution_stage": "x", "sha256": "abc", "usage_rights": "test"})
    assert assess_multitrack_manifest(rows)["covered_target_masses_msun"] == [0.8, 1.0, 2.0, 5.0]
