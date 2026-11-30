import numpy as np
import pytest

from stellar_analyzer.core.data_loader import load_stellar_model

astropy_table = pytest.importorskip("astropy.table")
units = pytest.importorskip("astropy.units")


def _synthetic_table():
    radius = np.linspace(0.0, 7.0e10, 40)
    table = astropy_table.Table()
    table["radius"] = radius * units.cm
    table["rho"] = np.linspace(150.0, 1e-7, 40) * units.g / units.cm**3
    table["pressure"] = np.linspace(2.0e17, 1.0e2, 40) * units.dyn / units.cm**2
    table["temperature"] = np.linspace(1.5e7, 5.0e3, 40) * units.K
    return table


@pytest.mark.parametrize("suffix,fmt", [(".fits", "fits"), (".vot", "votable")])
def test_fits_and_votable_round_trip_preserves_columns_and_units(tmp_path, suffix, fmt):
    table = _synthetic_table()
    path = tmp_path / f"profile{suffix}"
    table.write(path, format=fmt)

    model = load_stellar_model(path)

    assert model.metadata["format"] == fmt
    for name in ("radius", "rho", "pressure", "temperature"):
        np.testing.assert_allclose(model.arrays[name], np.asarray(table[name]), rtol=1e-12)
    # Compare as astropy units so equivalent spellings (dyn/cm2 vs g/(cm s2)) match.
    for name in ("radius", "rho", "pressure", "temperature"):
        assert units.Unit(model.metadata["units"][name]) == table[name].unit
    assert model.metadata["units"]["radius"] == "cm"
    assert model.metadata["units"]["temperature"] == "K"
    assert model.arrays["radius_fraction"][-1] == pytest.approx(1.0)


def test_table_without_profile_columns_is_rejected(tmp_path):
    table = astropy_table.Table({"x": np.arange(5.0), "y": np.arange(5.0)})
    path = tmp_path / "bad.fits"
    table.write(path, format="fits")
    with pytest.raises(ValueError, match="radius, density and pressure"):
        load_stellar_model(path)
