import numpy as np

from AEC_ST_HHMM.simulation.continuous_scenarios import make_continuous_scenario
from AEC_ST_HHMM.simulation.dimension_scaling_protocol import (
    DIMENSION_FITS,
    SCALING_CONDITIONS,
    frozen_fit_config,
)
from AEC_ST_HHMM.simulation.run_dimension_scaling_supplement import (
    _scenario_checksum,
)


def test_dimension_grid_has_one_shared_correct_reference():
    names = [item["name"] for item in DIMENSION_FITS]
    assert names.count("K3H2") == 1
    assert {(item["fitted_clusters"], item["fitted_states"]) for item in DIMENSION_FITS} == {
        (2, 2),
        (3, 2),
        (4, 2),
        (3, 1),
        (3, 3),
    }


def test_scaling_grid_is_one_factor_at_a_time_and_deduplicates_baseline():
    baseline = (48, 4, 35)
    tuples = [
        (item["subjects"], item["sources"], item["train_length"])
        for item in SCALING_CONDITIONS
    ]
    assert tuples.count(baseline) == 1
    assert len(tuples) == len(set(tuples)) == 7
    for values in tuples:
        assert sum(a != b for a, b in zip(values, baseline)) <= 1


def test_current_m3_config_changes_only_requested_dimensions():
    base = frozen_fit_config(7, 3, 2)
    wrong = frozen_fit_config(7, 4, 3)
    assert base.correspondence_mode == wrong.correspondence_mode == "M3"
    assert base.correspondence_structure == wrong.correspondence_structure == "full"
    assert base.transfer_mode == wrong.transfer_mode == "adaptive"
    base_dict = vars(base).copy()
    wrong_dict = vars(wrong).copy()
    assert base_dict.pop("n_clusters") == 3
    assert base_dict.pop("n_states") == 2
    assert wrong_dict.pop("n_clusters") == 4
    assert wrong_dict.pop("n_states") == 3
    assert base_dict == wrong_dict


def test_scenario_checksum_is_repeatable_and_data_sensitive():
    first = make_continuous_scenario(
        "systematic_heterogeneity",
        n_subjects=6,
        n_sources=2,
        n_clusters=3,
        n_states=2,
        train_lengths=[5, 5],
        test_lengths=[3, 3],
        random_state=19,
    )
    second = make_continuous_scenario(
        "systematic_heterogeneity",
        n_subjects=6,
        n_sources=2,
        n_clusters=3,
        n_states=2,
        train_lengths=[5, 5],
        test_lengths=[3, 3],
        random_state=19,
    )
    third = make_continuous_scenario(
        "systematic_heterogeneity",
        n_subjects=6,
        n_sources=2,
        n_clusters=3,
        n_states=2,
        train_lengths=[5, 5],
        test_lengths=[3, 3],
        random_state=20,
    )
    assert _scenario_checksum(first) == _scenario_checksum(second)
    assert _scenario_checksum(first) != _scenario_checksum(third)
    assert np.array_equal(first.global_labels, second.global_labels)
