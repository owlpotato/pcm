"""Enthalpy / temperature / state-of-charge conversions (pcm_model.soc)."""
import numpy as np
import pytest

from pcm_model.pcm_characteristics import HTF, get_material
from pcm_model.soc import (enthalpy_from_state_of_charge, mean_state_of_charge, state_of_charge,
                           temperature_from_enthalpy)

M = get_material("Paraffin")


def test_soc_enthalpy_round_trip():
    soc = np.linspace(0, 1, 11)
    assert np.allclose(state_of_charge(enthalpy_from_state_of_charge(soc, M), M), soc)


def test_temperature_regions():
    assert temperature_from_enthalpy(M.h_s - M.c_s * 10, M) == pytest.approx(M.T_m - 10)  # solid
    assert temperature_from_enthalpy(M.h_s + 0.5 * M.L, M) == pytest.approx(M.T_m)        # melting
    assert temperature_from_enthalpy(M.h_l + M.c_l * 10, M) == pytest.approx(M.T_m + 10)  # liquid


def test_soc_is_clipped():
    assert state_of_charge(M.h_s - 1e5, M) == 0.0
    assert state_of_charge(M.h_l + 1e5, M) == 1.0


def test_mean_soc_with_mask():
    h = np.array([M.h_s, M.h_l, M.h_l])
    assert mean_state_of_charge(h, M, mask=np.array([True, False, False])) == 0.0
    assert mean_state_of_charge(h, M) == pytest.approx(2 / 3)


def test_unknown_material():
    with pytest.raises(ValueError, match="Unknown PCM material"):
        get_material("Unobtainium")


def test_htf_rejects_nonpositive_flow():
    with pytest.raises(ValueError):
        HTF(T_in=60.0, m_dot=0.0)
