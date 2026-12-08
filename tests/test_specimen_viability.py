"""Unit tests for TwinSampler clinical severity export and specimen viability."""

from __future__ import annotations

import pandas as pd
import pytest

from linelist_generation import ascertainment_module as am
from linelist_generation import simulate_linelist as sl


def _sample_events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pid": ["10", "11", "12", "13"],
            "alias_pid": ["10.5", "11.5", "12.5", "13.5"],
            "alias_contact": ["-1", "10.5", "11.5", "12.5"],
            "contact_pid": ["-1", "10", "11", "12"],
            "tick": [7, 8, 12, 20],
            "exposure_tick": [5, 5, 5, 5],
            "date": pd.to_datetime(["2021-07-08", "2021-07-09", "2021-07-13", "2021-07-21"]),
            "exposure_date": pd.to_datetime(["2021-07-06"] * 4),
            "exit_state": ["A2_a", "I2_a", "hM2_g", "I2_o"],
            "hh_income": [60000, 60000, 60000, 60000],
            "rucc_code": [1, 1, 5, 8],
        }
    )


def _base_params() -> dict:
    return {
        "ascertainment_parameters": {
            "base_probabilities": {
                "asymptomatic": {"probability": 0.40},
                "mild": {"probability": 0.70},
                "severe": {"probability": 0.98},
            },
            "modifiers": {
                "age": {
                    "0-17": {"multiplier": 1.0},
                    "18-49": {"multiplier": 1.0},
                    "50-64": {"multiplier": 1.0},
                    "65+": {"multiplier": 1.0},
                },
                "socioeconomic_status": {
                    "low": {"multiplier": 1.0},
                    "medium": {"multiplier": 1.0},
                    "high": {"multiplier": 1.0},
                },
                "geography": {
                    "urban": {"multiplier": 1.0},
                    "suburban": {"multiplier": 1.0},
                    "rural": {"multiplier": 1.0},
                },
                "comorbidity": {
                    "no_or_low_impact": {"multiplier": 1.0},
                    "medium_impact": {"multiplier": 1.0},
                },
            },
        }
    }


def test_default_uniform_viability_is_one_and_preserves_severity():
    df = am.preprocess_for_ascertainment(_sample_events())
    params = _base_params()
    df["ascertainment_prob"] = df.apply(
        lambda r: am.compute_ascertainment_probability(r, params["ascertainment_parameters"]),
        axis=1,
    )
    out = am.simulate_specimen_viability(df, full_params=params, seed=43)
    assert list(out["symptom_severity"]) == ["asymptomatic", "mild", "severe", "mild"]
    assert list(out["viability_prob"]) == [1.0, 1.0, 1.0, 1.0]
    assert list(out["specimen_viable"]) == [1, 1, 1, 1]

    formatted = sl.format_final_linelist(out)
    assert {"symptom_severity", "viability_prob", "specimen_viable"} <= set(formatted.columns)
    assert list(formatted["symptom_severity"]) == ["asymptomatic", "mild", "severe", "mild"]
    assert list(formatted["specimen_viable"]) == [1, 1, 1, 1]


def test_severity_table_and_aliases():
    df = am.preprocess_for_ascertainment(_sample_events())
    params = {
        **_base_params(),
        "specimen_viability": {
            "mode": "severity_table",
            "probabilities": {
                "subclinical": 0.50,
                "outpatient": 1.00,
                "inpatient": 0.45,
            },
        },
    }
    probs = am.compute_specimen_viability_probabilities(df, full_params=params)
    assert list(probs) == pytest.approx([0.50, 1.00, 0.45, 1.00])


def test_delay_kinetics_decays_after_peak_window():
    df = am.preprocess_for_ascertainment(_sample_events())
    # Delays from exposure_tick=5: [2, 3, 7, 15] days
    params = {
        **_base_params(),
        "specimen_viability": {
            "mode": "delay_kinetics",
            "early_prob": 0.50,
            "peak_prob": 0.90,
            "peak_start_days": 1.0,
            "peak_end_days": 5.0,
            "half_life_days": 5.0,
            "floor_prob": 0.10,
        },
    }
    probs = am.compute_specimen_viability_probabilities(df, full_params=params)
    # delay=2 and delay=3 sit on the plateau (0.90)
    assert probs.iloc[0] == pytest.approx(0.90)
    assert probs.iloc[1] == pytest.approx(0.90)
    # delay=7 is 2 days past peak_end_days=5 -> strictly lower than plateau
    assert 0.10 < probs.iloc[2] < 0.90
    # delay=15 is 10 days (2 half-lives) past peak_end_days=5 -> 0.10 + 0.80 * 0.25 = 0.30
    assert probs.iloc[3] == pytest.approx(0.30, abs=1e-9)


def test_custom_state_severity_map_supports_non_epihiper_compartments():
    df = _sample_events().copy()
    df["exit_state"] = ["Sub_a", "Clin_a", "ICU_g", "Clin_o"]
    params = {
        **_base_params(),
        "state_severity_map": {"Sub": "asymptomatic", "Clin": "mild", "ICU": "severe"},
    }
    out = am.preprocess_for_ascertainment(df, full_params=params)
    assert list(out["symptom_severity"]) == ["asymptomatic", "mild", "severe", "mild"]


def test_rng_isolation_ascertained_cases_unchanged_by_viability():
    df = am.preprocess_for_ascertainment(_sample_events())
    params_plain = _base_params()
    df["ascertainment_prob"] = df.apply(
        lambda r: am.compute_ascertainment_probability(r, params_plain["ascertainment_parameters"]),
        axis=1,
    )
    params_viab = {
        **_base_params(),
        "specimen_viability": {
            "mode": "severity_table",
            "probabilities": {"asymptomatic": 0.2, "mild": 0.8, "severe": 0.4},
        },
    }

    ll_plain = sl.simulate(df, params=params_plain["ascertainment_parameters"], seed=99)
    ll_viab = sl.simulate(df, params=params_viab["ascertainment_parameters"], seed=99)
    ll_viab = am.simulate_specimen_viability(ll_viab, full_params=params_viab, seed=99)

    assert list(ll_plain["alias_pid"]) == list(ll_viab["alias_pid"])


def test_format_final_linelist_supports_configurable_virus_and_strain_tag():
    df = am.preprocess_for_ascertainment(_sample_events())
    df["ascertainment_prob"] = 0.75
    df = am.simulate_specimen_viability(df, full_params=_base_params(), seed=7)

    # Default preserves historical COVID / EpiHiper conventions bit-for-bit
    out_default = sl.format_final_linelist(df)
    assert set(out_default["virus"]) == {"ncov"}
    assert out_default["strain"].iloc[0] == "USA/VA-EHip-10.5/2021"

    # Non-COVID / ESCAPE override
    out_esc = sl.format_final_linelist(
        df,
        country="USA",
        region="North America",
        division="Virginia",
        divisionAbbr="VA",
        virus="avian-flu",
        strain_tag="ESC",
    )
    assert set(out_esc["virus"]) == {"avian-flu"}
    assert list(out_esc["strain"]) == [
        "USA/VA-ESC-10.5/2021",
        "USA/VA-ESC-11.5/2021",
        "USA/VA-ESC-12.5/2021",
        "USA/VA-ESC-13.5/2021",
    ]

    # Delimiter characters inside strain_tag are rejected upfront
    with pytest.raises(ValueError, match="strain_tag"):
        sl.format_final_linelist(df, strain_tag="ESC-bad")
    with pytest.raises(ValueError, match="strain_tag"):
        sl.format_final_linelist(df, strain_tag="ESC/bad")
