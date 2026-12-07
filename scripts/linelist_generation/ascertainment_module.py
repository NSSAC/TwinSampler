import numpy as np
import pandas as pd
import yaml
from typing import Dict, Any, Mapping

def load_ascertainment_parameters(param_filepath: str) -> Dict[str, Any]:
    """
    Loads ascertainment model parameters from a specified YAML file.
    (This function remains the same)
    """
    with open(param_filepath, 'r') as file:
        return yaml.safe_load(file)

# EpiHiper state suffix -> the age band the ascertainment parameters are keyed
# on. The authoritative meanings are the `ann:label` fields in the disease
# model (cfg/exp1/disease.json):
#
#   _p  Susceptible preschool (0-4)        -> 0-17
#   _s  Susceptible school-aged (5-17)     -> 0-17
#   _a  Susceptible adult (18-49)          -> 18-49
#   _o  Susceptible older adult (50-64)    -> 50-64
#   _g  Susceptible golden-aged (65+)      -> 65+
#
# This previously read {'p': '0-17', 'a': '18-49', 'o': '50-64', 's': '65+'},
# evidently from an older state diagram where `s` meant senior. The effect was
# that school-aged children took the 65+ multiplier (2.15 instead of 0.60,
# 3.6x too high) while actual over-65s fell through to the 18-49 default
# (1.00 instead of 2.15, 2.15x too low) -- the two extreme age classes
# swapped, in the two largest multipliers the model has.
AGE_CODE_TO_BAND = {
    'p': '0-17',
    's': '0-17',
    'a': '18-49',
    'o': '50-64',
    'g': '65+',
}

# Fallback when the state itself is missing. Only reachable for a row with no
# exit_state, which also has no severity and so is not ascertained.
_AGE_BAND_UNKNOWN = '18-49'


def _map_abm_state_to_model_inputs(
    exit_state: str,
    state_prefix_map: Mapping[str, str] | None = None,
) -> tuple[str | None, str]:
    """Derive symptom severity and age band from an agent's exit_state.

    Optional ``state_prefix_map`` maps state prefixes (matched longest-prefix
    first via ``startswith``) to ``{'asymptomatic', 'mild', 'severe'}``,
    allowing non-COVID / non-EpiHiper disease models to declare custom
    compartment names in ``ascertainment_parameters.yaml``.
    """
    if pd.isna(exit_state):
        return None, _AGE_BAND_UNKNOWN

    parts = str(exit_state).split('_')
    state_prefix = parts[0]
    age_code = parts[1] if len(parts) > 1 else 'a'

    symptom_severity = None
    if state_prefix_map:
        for pref in sorted(state_prefix_map, key=lambda k: len(str(k)), reverse=True):
            if state_prefix.startswith(str(pref)):
                symptom_severity = str(state_prefix_map[pref]).strip().lower()
                break
    else:
        if state_prefix.startswith(('A', 'P')): # Group A and P together
            symptom_severity = 'asymptomatic'
        elif state_prefix.startswith('I'):
            symptom_severity = 'mild'
        elif state_prefix.startswith(('H', 'hM', 'Vent', 'D', 'dM', 'dVent', 'dH')):
            symptom_severity = 'severe'

    if age_code not in AGE_CODE_TO_BAND:
        # Silently defaulting is how `g` came to be treated as 18-49.
        raise ValueError(
            f"exit_state {exit_state!r} has age code {age_code!r}, which is not "
            f"in AGE_CODE_TO_BAND ({', '.join(sorted(AGE_CODE_TO_BAND))}). Add "
            f"it, using the disease model's ann:label for that state.")

    return symptom_severity, AGE_CODE_TO_BAND[age_code]

def preprocess_for_ascertainment(
    df: pd.DataFrame,
    full_params: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """
    NEW: Prepares the merged DataFrame by adding columns required for the ascertainment model.
    This is the data transformation step.
    """
    if 'exit_state' not in df.columns:
        raise ValueError("DataFrame must contain 'exit_state' column for preprocessing.")

    prefix_map = None
    if full_params:
        prefix_map = (
            full_params.get("state_severity_map")
            or (full_params.get("ascertainment_parameters") or {}).get("state_severity_map")
        )

    # 1. Map ABM state to symptom severity and model-compatible age group
    mapped_data = df['exit_state'].apply(
        lambda s: _map_abm_state_to_model_inputs(s, state_prefix_map=prefix_map)
    )
    df[['symptom_severity', 'age_group_model']] = pd.DataFrame(mapped_data.tolist(), index=df.index)

    if 'hh_income' in df.columns:
        def map_income_to_ses(income):
            if pd.isna(income):
                return 'medium' # Default for missing income
            try:
                income = float(income)
                # These thresholds can be tuned, but let's start with something reasonable.
                if income < 50000:
                    return 'low'
                elif income > 125000:
                    return 'high'
                else:
                    return 'medium'
            except (ValueError, TypeError):
                return 'medium' # Default for non-numeric income
        
        df['ses_category'] = df['hh_income'].apply(map_income_to_ses)
        print("INFO: Created 'ses_category' from 'hh_income' column.")
    else:
        # Fallback if hh_income is not even available
        df['ses_category'] = 'medium'
    if 'rucc_code' in df.columns:
        def map_rucc_to_location(rucc):
            if pd.isna(rucc):
                return 'urban' # Default for missing RUCC
            try:
                rucc = float(rucc)
                # Using the old model's 3-tier system
                if rucc <= 3:
                    return 'urban' # Metro counties
                # A more granular option could be to add a 'suburban' category
                elif rucc <= 6:
                     return 'suburban'
                else:
                    return 'rural' # Micropolitan and noncore counties
            except (ValueError, TypeError):
                return 'urban' # Default for non-numeric RUCC

        df['location_type'] = df['rucc_code'].apply(map_rucc_to_location)
        print("INFO: Created 'location_type' from 'rucc_code' column.")
    else:
        # Fallback if rucc_code is not available
        df['location_type'] = 'urban'
    if 'comorbidity_category' not in df.columns:
        if 'has_comorbidities' in df.columns:
            # If the simple boolean exists, map it to the YAML's default categories
            # Assuming 'medium_impact' for presence, and 'no_or_low_impact' for absence.
            # This could be refined if more detail is available.
            df['comorbidity_category'] = df['has_comorbidities'].apply(
                lambda x: 'medium_impact' if x else 'no_or_low_impact'
            )
        else:
            # If no comorbidity info exists at all, default everyone to the baseline.
            df['comorbidity_category'] = 'no_or_low_impact'

    return df.dropna(subset=['symptom_severity'])



def compute_ascertainment_probability(row: pd.Series, params: Dict[str, Any]) -> float:
    """
    NEW: Row-wise probability model. This is the direct replacement for
    testing_prob.compute_testing_probability().
    """
    try:

        # 1. Base Probability (This was already correct)
        severity_key = row['symptom_severity']
        base_prob = params['base_probabilities'][severity_key]['probability']
        
        # 2. Age Multiplier
        age_group_key = row['age_group_model']
        # FIX: Look up the age_group_key directly and get the 'multiplier'
        age_multiplier = params['modifiers']['age'][age_group_key]['multiplier']

        # 3. SES Multiplier
        ses_key = row['ses_category']
        # FIX: Added ['multiplier'] to get the numeric value
        ses_multiplier = params['modifiers']['socioeconomic_status'][ses_key]['multiplier']
        
        # 4. Geography Multiplier
        geo_key = row['location_type']
        # FIX: Added ['multiplier'] to get the numeric value
        geo_multiplier = params['modifiers']['geography'][geo_key]['multiplier']
        
        # 5. Comorbidity Multiplier
        comorbidity_key = row['comorbidity_category'] # Using the new robust column
        # FIX: Use the new key and add ['multiplier']
        comorbidity_multiplier = params['modifiers']['comorbidity'][comorbidity_key]['multiplier']

        # Final calculation
        final_prob = (base_prob * age_multiplier * ses_multiplier *
                      geo_multiplier * comorbidity_multiplier)
                      
        return min(final_prob, 1.0)

    except KeyError as e:
        print(f"Warning: Missing parameter or mapping for key {e}. Defaulting to 0.0 probability for this row.")
        return 0.0


_SEVERITY_ALIASES = {
    "asymptomatic": "asymptomatic",
    "asymp": "asymptomatic",
    "subclinical": "asymptomatic",
    "mild": "mild",
    "outpatient": "mild",
    "severe": "severe",
    "inpatient": "severe",
    "hospitalized": "severe",
}


def _extract_viability_config(full_params: Mapping[str, Any] | None) -> Dict[str, Any]:
    if not full_params:
        return {}
    cfg = full_params.get("specimen_viability")
    if cfg is None and isinstance(full_params.get("ascertainment_parameters"), Mapping):
        cfg = full_params["ascertainment_parameters"].get("specimen_viability")
    return dict(cfg) if isinstance(cfg, Mapping) else {}


def _normalize_severity_table(
    raw_table: Mapping[str, Any] | None,
    default_val: float = 1.0,
) -> Dict[str, float]:
    out = {"asymptomatic": default_val, "mild": default_val, "severe": default_val}
    if not isinstance(raw_table, Mapping):
        return out
    for k, v in raw_table.items():
        canon = _SEVERITY_ALIASES.get(str(k).strip().lower())
        if canon is not None:
            if isinstance(v, Mapping):
                val = float(v.get("probability", v.get("multiplier", default_val)))
            else:
                val = float(v)
            out[canon] = val
    return out


def compute_specimen_viability_probabilities(
    df: pd.DataFrame,
    full_params: Mapping[str, Any] | None = None,
) -> pd.Series:
    """Compute per-row biological/assay sequencing viability probabilities in ``[0, 1]``.

    Configured via an optional ``specimen_viability`` section in
    ``ascertainment_parameters.yaml``:

      - ``mode: uniform`` (default when omitted): constant ``probability`` (default ``1.0``).
      - ``mode: severity_table``: per-severity pass probabilities under ``probabilities``
        (keys ``asymptomatic``, ``mild``/``outpatient``, ``severe``/``inpatient``).
      - ``mode: delay_kinetics``: viral-load shedding trajectory as a function of
        collection delay ``max(0, tick - exposure_tick)`` (linear ramp from
        ``early_prob`` to ``peak_prob`` on ``[0, peak_start_days]``, plateau
        through ``peak_end_days``, then exponential decay toward ``floor_prob``
        with half-life ``half_life_days``), optionally multiplied by
        ``severity_multipliers``.
    """
    if df.empty:
        return pd.Series(dtype=float, index=df.index)

    cfg = _extract_viability_config(full_params)
    mode = str(cfg.get("mode", "uniform") or "uniform").strip().lower()

    if mode in ("uniform", "off", "none", "all"):
        p = 1.0 if mode in ("off", "none", "all") else float(cfg.get("probability", 1.0))
        p = float(np.clip(p, 0.0, 1.0))
        return pd.Series(p, index=df.index, dtype=float)

    sev_col = (
        df["symptom_severity"].astype(str).str.strip().str.lower().map(lambda s: _SEVERITY_ALIASES.get(s, "mild"))
        if "symptom_severity" in df.columns
        else pd.Series("mild", index=df.index)
    )

    if mode in ("severity_table", "tier_table"):
        default_p = float(cfg.get("default_probability", 1.0))
        tbl = _normalize_severity_table(cfg.get("probabilities"), default_val=default_p)
        probs = sev_col.map(lambda s: tbl.get(s, default_p)).astype(float)
        return probs.clip(lower=0.0, upper=1.0)

    if mode == "delay_kinetics":
        tick_col = "tick" if "tick" in df.columns else ("sim_tick" if "sim_tick" in df.columns else None)
        if tick_col is not None and "exposure_tick" in df.columns:
            t_cur = pd.to_numeric(df[tick_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            t_exp = pd.to_numeric(df["exposure_tick"], errors="coerce").fillna(-1.0).to_numpy(dtype=float)
            delay = np.where(t_exp >= 0.0, np.maximum(0.0, t_cur - t_exp), 0.0)
        else:
            delay = np.zeros(len(df), dtype=float)

        days_per_tick = float(cfg.get("days_per_tick", 1.0))
        dt_days = delay * days_per_tick
        early_p = float(cfg.get("early_prob", 0.60))
        peak_p = float(cfg.get("peak_prob", 0.95))
        t_start = max(0.0, float(cfg.get("peak_start_days", 1.0)))
        t_end = max(t_start, float(cfg.get("peak_end_days", 6.0)))
        half_life = max(1e-6, float(cfg.get("half_life_days", 4.0)))
        floor_p = float(cfg.get("floor_prob", 0.05))

        kin = np.full(len(df), peak_p, dtype=float)
        if t_start > 0.0:
            early_mask = dt_days < t_start
            kin[early_mask] = early_p + (peak_p - early_p) * (dt_days[early_mask] / t_start)
        late_mask = dt_days > t_end
        kin[late_mask] = floor_p + (peak_p - floor_p) * np.power(
            2.0, -(dt_days[late_mask] - t_end) / half_life
        )

        mult_tbl = _normalize_severity_table(cfg.get("severity_multipliers"), default_val=1.0)
        mult = sev_col.map(lambda s: mult_tbl.get(s, 1.0)).to_numpy(dtype=float)
        probs = pd.Series(np.clip(kin * mult, 0.0, 1.0), index=df.index, dtype=float)
        return probs

    raise ValueError(
        f"Unknown specimen_viability.mode {mode!r}; expected 'uniform', "
        f"'severity_table', or 'delay_kinetics'."
    )


def simulate_specimen_viability(
    df: pd.DataFrame,
    full_params: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """Attach ``viability_prob`` and binary ``specimen_viable`` (``0``/``1``) to ``df``.

    Uses an independent RNG stream offset from ``seed`` so enabling or modifying
    ``specimen_viability`` never alters which infections were ascertained by
    ``simulate()``.
    """
    out = df.copy()
    if out.empty:
        out["viability_prob"] = pd.Series(dtype=float)
        out["specimen_viable"] = pd.Series(dtype=int)
        return out

    probs = compute_specimen_viability_probabilities(out, full_params=full_params)
    out["viability_prob"] = probs

    p_arr = probs.to_numpy(dtype=float)
    if np.all(p_arr >= 1.0):
        out["specimen_viable"] = np.ones(len(out), dtype=int)
    elif np.all(p_arr <= 0.0):
        out["specimen_viable"] = np.zeros(len(out), dtype=int)
    else:
        viability_seed = (int(seed) + 1_000_003) if seed is not None else None
        rng = np.random.default_rng(viability_seed)
        draws = rng.random(len(out))
        out["specimen_viable"] = (draws < p_arr).astype(int)
    return out