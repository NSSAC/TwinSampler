#!/usr/bin/env python3
"""
simulate_linelist.py
End-to-end script:
- loads people, infection, household, and RUCC files
- merges them into a single frame
- computes test probabilities
- simulates who tests positive
- writes the positive-testing linelist CSV

Usage:
    python simulate_linelist.py \
      --people va_persontrait_epihiper.txt \
      --infection run_03_vadelta_rate_limited_ticks.metadata.fixed_dates.tsv \
      --households va_household.csv \
      [--rucc Ruralurbancontinuumcodes2023.csv]   # default: bundled 2023 table
      --out simulated_test_positive_linelist.csv \
"""

from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
import os
import sys
import json
try:
    from .rucc_utils import load_and_pivot_rucc, bundled_rucc_path
    from .testing_prob import compute_testing_probability
    from .demographics_module import DemographicsLoader
    from .ascertainment_module import (
        load_ascertainment_parameters,
        preprocess_for_ascertainment,
        compute_ascertainment_probability,
        simulate_specimen_viability,
    )
except ImportError:
    from rucc_utils import load_and_pivot_rucc, bundled_rucc_path
    from testing_prob import compute_testing_probability
    from demographics_module import DemographicsLoader
    from ascertainment_module import (
        load_ascertainment_parameters,
        preprocess_for_ascertainment,
        compute_ascertainment_probability,
        simulate_specimen_viability,
    )
#from place_resolver import resolve_place

try:
    # Assuming label_components.py is in the same directory or accessible via PYTHONPATH
    from label_components import create_labels, create_graph_classic
    LABEL_COMPONENTS_AVAILABLE = True
    print("Successfully imported variant labeling functions from label_components.py")
except ImportError as e:
    print(f"Warning: Could not import from label_components.py: {e}")
    print("Variant labeling functionality will be disabled.")
    LABEL_COMPONENTS_AVAILABLE = False

def _fips_part(series, width):
    """One FIPS component as a zero-padded string, NaN-preserving.

    Goes through numeric first because a left merge leaves these as floats
    (51.0), and str(51.0).zfill(2) is "51.0".
    """
    num = pd.to_numeric(series, errors="coerce")
    text = num.astype("Int64").astype(str).str.zfill(width)
    return text.where(num.notna())


def resolve_county(df, fips_to_name):
    """Ensure `county` (a name) and `county_fips` (5 digits) both exist.

    Three facts about the NSSAC synthetic population make this fiddlier than
    a rename, which is what it used to be:

    * The persontrait file already has `county` holding names ("Accomack VA").
    * The household file has no county column at all. It has `admin1`, the
      2-digit state FIPS, and `admin2`, the county's code *within* that state
      -- 51 and 1 for Accomack. The 5-digit code is the two concatenated,
      zero-padded separately. Zero-padding admin2 alone, as the old code did,
      turns county 1 into "00001" and matches nothing.
    * Mapping household.admin2 -> county in DemographicsLoader made both
      frames carry `county`, so merging on hid produced county_x/county_y and
      neither name survived.

    So `county` is taken as given when the persontrait file supplies it, and
    `county_fips` is composed from admin1/admin2, or reverse-mapped from the
    county name when the admin columns are absent.
    """
    have = set(df.columns)

    if "county_fips" not in have:
        if {"admin1", "admin2"} <= have:
            state = _fips_part(df["admin1"], 2)
            county = _fips_part(df["admin2"], 3)
            df["county_fips"] = (state + county).where(state.notna() & county.notna())
            source = "admin1+admin2"
        elif "county" in have:
            # No admin columns: go the other way through the same table.
            name_to_fips = {v: k for k, v in fips_to_name.items()}
            df["county_fips"] = df["county"].map(name_to_fips)
            source = "the county name, reverse-mapped"
        else:
            raise KeyError(
                "cannot determine county_fips: no county_fips column, no "
                "admin1/admin2 pair to compose it from, and no county name to "
                "reverse-map. Columns present: " + ", ".join(map(str, df.columns)))
    else:
        df["county_fips"] = _fips_part(df["county_fips"], 5)
        source = "the input's own county_fips"

    n_fips = int(df["county_fips"].notna().sum())
    if n_fips == 0:
        raise ValueError(
            "every county_fips came out empty. Check admin1/admin2 in the "
            "household file, or the county names in the persontrait file.")

    mapped = df["county_fips"].map(fips_to_name)
    if "county" not in have:
        df["county"] = mapped.fillna("Unknown")
        n_named = int((df["county"] != "Unknown").sum())
        if n_named == 0:
            raise ValueError(
                "no county_fips matched the FIPS table, so every county would "
                f"be 'Unknown'. Got e.g. {df['county_fips'].dropna().head(3).tolist()}")
    else:
        # Both sources present: they must agree, or the hid merge is wrong.
        both = df["county"].notna() & mapped.notna()
        if source.startswith("the county name"):
            # Reverse-mapped from this very column; agreement is tautological.
            pass
        elif both.any():
            disagree = int((df.loc[both, "county"] != mapped[both]).sum())
            if disagree:
                sample = df.loc[both & (df["county"] != mapped), ["county", "county_fips"]].head(3)
                print(f"  WARNING: {disagree:,} of {int(both.sum()):,} rows have a "
                      f"county name that disagrees with {source}:\n"
                      f"{sample.to_string(index=False)}")


    unmapped = int(df["county_fips"].notna().sum() - mapped.notna().sum())
    if unmapped:
        print(f"  WARNING: {unmapped:,} rows have a county_fips absent from the "
              f"FIPS table.")
    return df


def process_epihiper(
    events_df: pd.DataFrame, 
    persontrait_path: str,
    household_path: str,
    rucc_path: str,
    start_date: str,
    start_tick: int,
    prefix_filter: tuple,
    exposed_filter:tuple
) -> pd.DataFrame:
    """
    Takes a epihiper dataframe filters it further for
    ascertainable states, and decorates it with person/household/location data.
    It is designed to PRESERVE all existing columns from the input base_df.
    """
    print("--- Starting EpiHiper Processing (Model B: First Ascertained Event) ---")

    #0.5 Setup contact_pid for all event instead of just E
    exposures_df = events_df.loc[events_df['exit_state'].str.startswith(exposed_filter),['tick', 'pid', 'contact_pid']].copy()
    exposures_df['exposure_tick'] = exposures_df['tick']

    alias_map = {}
    alias_contact_list = []
    
    # Build the precise time-aware transmission links
    for row in exposures_df.itertuples(index=False):
        # Look up the infector's most recent alias
        contact_id = str(getattr(row, "contact_pid", "-1"))
        alias_contact_list.append(alias_map.get(contact_id, "-1"))
        
        # Register the infectee's new alias for this specific event
        my_pid = str(getattr(row, "pid"))
        my_alias = f"{my_pid}.{getattr(row, 'tick')}"
        alias_map[my_pid] = my_alias
        
    #exposures_df['alias_contact'] = alias_contact_list
    #exposures_df['alias_pid'] = exposures_df['pid'].astype(str) + '.' + exposures_df['tick'].astype(str)
    exposures_df['exposure_tick'] = exposures_df['tick']

    # 1. Filter for relevant ascertainable infectious states
    initial_count = len(events_df)
    events_df = events_df[events_df['exit_state'].str.startswith(prefix_filter)].copy()
    print(f"Filtered to {len(events_df)} relevant ascertainable events (from {initial_count}).")
    
    if events_df.empty:
        print("Warning: No relevant ascertainable events found after filtering.")
        return pd.DataFrame()
    
    # We drop the empty contact_pid from the ascertainable events
    if 'contact_pid' in events_df.columns:
        events_df = events_df.drop(columns=['contact_pid'])
    
    events_df = pd.merge_asof(
        events_df,
        exposures_df,
        on='tick',
        by='pid',
        direction='backward', # Look for exposures in the past
        suffixes=('', '_exposure') # Should not be needed if we dropped contact_pid above
    )
    events_df['contact_pid'] = events_df['contact_pid'].fillna("-1").astype(str)


    # 2. Load decoration data
    print(f"Loading persontrait data from {persontrait_path}...")
    #person_df = pd.read_csv(persontrait_path,skiprows=1)
    loader = DemographicsLoader(persontrait_path, use_pyarrow=True, skiprows=1, county_lookup=True)
    person_df = loader.get_dataframe()
    person_df = person_df.reset_index() # Ensure 'pid' is a column for merging
    events_df['pid'] = events_df['pid'].astype(str)
    person_df['pid'] = person_df['pid'].astype(str)
    print(f"Loading household data from {household_path}...")
    hh_loader = DemographicsLoader(household_path, use_pyarrow=True)
    household_df = hh_loader.get_dataframe()
    print(f"Loading and pivoting RUCC data from {rucc_path}...")
    rucc_df = load_and_pivot_rucc(rucc_path)

    # 3. Decorate the event data
    decorated_df = events_df.merge(person_df, on='pid', how='left')
    decorated_df = decorated_df.merge(household_df, on='hid', how='left')
    
    decorated_df = resolve_county(decorated_df, loader.fips_to_name_dict)

    rucc_df["FIPS"] = rucc_df["FIPS"].astype(str).str.zfill(5)
    decorated_df = decorated_df.merge(
        rucc_df[["FIPS", "rucc_code"]],
        left_on="county_fips",
        right_on="FIPS",
        how="left",
    ).drop(columns=['FIPS'], errors='ignore')

    n_rucc = int(decorated_df["rucc_code"].notna().sum())
    print("Successfully decorated data with person, household, and RUCC info.")
    if 0 < n_rucc < len(decorated_df):
        print(f"  WARNING: {len(decorated_df) - n_rucc:,} of "
              f"{len(decorated_df):,} rows matched no RUCC code.")
    if n_rucc == 0:
        raise ValueError(
            "no row matched a RUCC code, so ascertainment_module would fall "
            "back to its default location_type for the whole population. "
            f"county_fips values look like "
            f"{decorated_df['county_fips'].dropna().head(3).tolist()}; the "
            "RUCC table's FIPS look like "
            f"{rucc_df['FIPS'].head(3).tolist()}")

    # 4. Calculate the 'date' column
    base_date = pd.to_datetime(start_date)
    decorated_df['date'] = decorated_df['tick'].apply(
        lambda x: base_date + pd.Timedelta(days=(x - start_tick))
    )

    if 'exposure_tick' in decorated_df.columns:
        decorated_df['exposure_date'] = decorated_df['exposure_tick'].apply(
            lambda x: base_date + pd.Timedelta(days=(x - start_tick)) if pd.notna(x) else pd.NaT
        )
        # Fill NaN exposure ticks with -1 (for index cases with no prior exposure event)
        decorated_df['exposure_tick'] = decorated_df['exposure_tick'].fillna(-1).astype(int)

    print("--- EpiHiper Processing Complete ---")
    return decorated_df

def _normalize_age_group_column(df: pd.DataFrame) -> pd.DataFrame:
    """Replace Unicode dashes with ASCII hyphens and trim whitespace."""
    if "age_group" in df.columns:
        df["age_group"] = (
            df["age_group"]
            .astype(str)
            .str.replace(r"[–—−]", "-", regex=True)
            .str.strip()
        )
    return df


def load_inputs(people_path: str, infection_path: str, households_path: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Load people
    people_df = pd.read_csv(people_path, sep=",", skiprows=1, dtype={'pid': str})
    # standardize id column name used downstream
    people_df = people_df.rename(columns={"pid": "sim_pid"})

    # Load infection; the original code skipped only row 1
    infection_df = pd.read_csv(infection_path, sep="\t", skiprows=[1], dtype={'pid': str, 'contact_pid': str})

    # Bring in county_fips, hid, occupation_socp from people
    cols_to_merge = []
    for c in ("sim_pid", "county_fips", "hid", "occupation_socp"):
        if c in people_df.columns:
            cols_to_merge.append(c)
    if "sim_pid" not in cols_to_merge:
        raise ValueError("people_df must include 'pid' or 'sim_pid' for joining.")

    infection_df = infection_df.merge(people_df[cols_to_merge], on="sim_pid", how="left")

    # Load households
    household_df = pd.read_csv(households_path)

    return people_df, infection_df, household_df


def merge_all(infection_df: pd.DataFrame, household_df: pd.DataFrame, rucc_wide: pd.DataFrame) -> pd.DataFrame:
    # Ensure 5-char FIPS strings
    if "county_fips" in infection_df.columns:
        infection_df["county_fips"] = infection_df["county_fips"].astype(str).str.zfill(5)
    rucc_wide["FIPS"] = rucc_wide["FIPS"].astype(str).str.zfill(5)

    # Merge RUCC code
    merged = infection_df.merge(
        rucc_wide[["FIPS", "rucc_code"]],
        left_on="county_fips",
        right_on="FIPS",
        how="left",
    )

    # Merge households on hid
    if "hid" in merged.columns and "hid" in household_df.columns:
        merged = merged.merge(household_df, on="hid", how="left")

    # Normalize age_group column if present
    merged = _normalize_age_group_column(merged)

    return merged

def format_final_linelist(
    raw_linelist_df: pd.DataFrame,
    country: str = "USA",
    region: str = "North America",
    division: str = "Virginia",
    divisionAbbr: str = "VA",
    virus: str = "ncov",
    strain_tag: str = "EHip",
) -> pd.DataFrame:
    """
    Transforms the raw, simulated linelist into the final, curated report format,
    matching the schema of the prior script's output.

    This involves:
    - Adding static "report" columns (virus, country, etc.).
    - Constructing the unique 'strain' ID for each record.
    - Mapping numeric codes to human-readable strings (e.g., gender, race).
    - Renaming columns for compatibility (e.g., pid -> sim_pid).
    - Selecting and reordering the final set of columns.
    """
    if raw_linelist_df.empty:
        print("Input DataFrame is empty. Returning an empty DataFrame for formatting.")
        return pd.DataFrame()

    print("Formatting raw linelist into final report format...")
    df = raw_linelist_df.copy()

    # --- Step 1: Add Static and Constructed Columns ---

    # Add static context columns
    tag = str(strain_tag or "EHip").strip()
    if not tag or any(ch in tag for ch in ("/", "-", " ", "\t", "\n")):
        raise ValueError(
            f"strain_tag must be a single alphanumeric/underscore token without '/' or '-', got {strain_tag!r}"
        )
    df['virus'] = str(virus or "ncov").strip() or "ncov"
    df['region'] = region
    df['country'] = country
    df['division'] = division
    df['divisionExposure'] = division # Assumed to be the same as division

    # Construct the Nextstrain 'strain' ID. This must match the FASTA headers
    # genetic_painter.py writes, character for character, or Nextstrain drops
    # every sequence. The canonical definition is PhyloGAS's phylogas/ids.py;
    # this copy is deliberate so TwinSampler runs without PhyloGAS installed,
    # and test_strain_id_contract.py pins both to the same fixture table.
    # Requires 'pid', 'exposure_tick' and 'exposure_date'.
    df['year'] = pd.to_datetime(df['date']).dt.year
    df['exposure_year'] = pd.to_datetime(df['exposure_date']).dt.year

    df['strain'] = df.apply(
        lambda row: f"{country}/{divisionAbbr}-{tag}-{int(row['pid'])}.{int(row['exposure_tick'])}/{int(row['exposure_year'])}",
        axis=1
    )
    #drop exposure_year
    df = df.drop(columns=['exposure_year'], errors='ignore')

    #df['strain'] = ""

    # --- Step 2: Transform Data from Codes to Strings ---


    # Map descriptive age groups (this mapping should exist in your persontrait file,
    # but we can recreate a simplified one if needed. Here we assume 'age_group'
    # from the persontrait file is the desired descriptive string.)
    # If 'age_group' is a code like 's', 'a', a mapping would be needed here.
    # The example shows it's already descriptive, so we'll assume it's loaded correctly.

    # --- Step 3: Re-create Columns from Old Logic for Compatibility ---

    # These columns were in the prior output. We'll create them from the new model's output.
    df['asymptomatic'] = (df['symptom_severity'] == 'asymptomatic')
    df['test_prob'] = df['ascertainment_prob']
    df['tested_positive'] = 1 # Every record in the final list was "tested positive"
    if 'viability_prob' not in df.columns:
        df['viability_prob'] = 1.0
    if 'specimen_viable' not in df.columns:
        df['specimen_viable'] = 1

    # --- Step 4: Rename Columns for Final Output ---

    rename_map = {
        'pid': 'sim_pid',
        'tick': 'sim_tick',
        # 'county' column should be loaded from persontrait file
    }
    df.rename(columns=rename_map, inplace=True)

    # --- Step 5: Select and Reorder Final Columns ---
    # This list defines the exact schema of the final output file.
    # Preserves all 45 legacy columns in their exact indices and appends
    # symptom_severity, viability_prob, and specimen_viable at the end so
    # downstream samplers can separate reported caseloads from viable swabs.
    final_column_order = [
        'virus', 'region', 'country', 'division', 'divisionExposure', 'date', 'strain',
        'sim_pid', 'contact_pid','sim_tick', 'sex', 'county', 'latitude', 'longitude', 'latino',
        'race', 'smh_race', 'age_group',
        'variant_label', 'component_id', # <-- NEWLY ADDED COLUMNS
        'county_fips', 'hid', 'occupation_socp',
        'FIPS', 'rucc_code', 'admin1', 'admin2', 'admin3', 'admin4', 'hh_size',
        'vehicles', 'hh_income', 'ses_category', 'household_language', 'family_type_and_employment_status',
        'workers_in_family', 'rlid', 'asymptomatic', 'test_prob', 'tested_positive', 'exit_state',
        'alias_pid', 'alias_contact', 'exposure_tick', 'exposure_date',
        'symptom_severity', 'viability_prob', 'specimen_viable',
    ]

    # Ensure all columns from the final schema exist, adding any missing ones as empty.
    # This guarantees the output format is always consistent.
    for col in final_column_order:
        if col not in df.columns:
            print(f"Warning: Column '{col}' not found in the simulated data. It will be added as an empty column.")
            df[col] = ''

    # Select and reorder the columns to match the final schema exactly.
    final_df = df[final_column_order]

    print("Formatting complete.")
    return final_df


import json
from collections import defaultdict

def generate_mugration_json(events_df: pd.DataFrame, output_path: str):
    """
    Calculates geographic transfer rates (origin -> destination) from ABM exposure events
    and outputs them in a JSON format compatible with Nextstrain/Augur mugration models.
    """
    print(f"--- Generating Nextstrain-compatible Mugration JSON ---")
    
    # 1. Create a fast lookup map for pid -> county
    # Ensure events_df has 'pid' and 'county' columns
    if 'county' not in events_df.columns:
        print("Warning: 'county' column not found in events file. Skipping mugration JSON.")
        return
        
    pid_to_county = events_df.set_index('pid')['county'].to_dict()
    
    # 2. Map counties to the exposure events
    # We use a copy to avoid SettingWithCopyWarning
    df = events_df.copy()
    df['origin_county'] = df['contact_pid'].map(pid_to_county)
    df['dest_county'] = df['pid'].map(pid_to_county)
    
    # 3. Calculate Equilibrium Probabilities (Overall fraction of infections per county)
    # We use ALL exposures (including seed cases with contact_pid == -1) for this
    county_counts = df['dest_county'].value_counts()
    total_infections = county_counts.sum()
    
    # Nextstrain standard: alphabet includes an empty string for missing/unknown data at index 0
    unique_counties = sorted([str(c) for c in df['dest_county'].dropna().unique()])
    alphabet = [""] + unique_counties
    
    eq_probs = [0.0] * len(alphabet)
    if total_infections > 0:
        for i, county in enumerate(alphabet):
            if county != "":
                eq_probs[i] = float(county_counts.get(county, 0) / total_infections)

    # 4. Calculate Transfer Rates
    # Filter for valid, inter-county transmissions only
    inter_county_df = df[
        (df['contact_pid'] != "-1") & 
        (df['origin_county'].notna()) & 
        (df['dest_county'].notna()) & 
        (df['origin_county'] != df['dest_county'])
    ]
    
    # Fast aggregation: Group by origin and destination and count occurrences
    transfer_counts = inter_county_df.groupby(['origin_county', 'dest_county']).size()
    outbound_totals = inter_county_df.groupby('origin_county').size()
    
    # 5. Build the N x N Transition Matrix
    N = len(alphabet)
    transition_matrix = [[0.0 for _ in range(N)] for _ in range(N)]
    
    for i, origin in enumerate(alphabet):
        if origin == "" or outbound_totals.get(origin, 0) == 0:
            continue
            
        for j, dest in enumerate(alphabet):
            if i == j or dest == "":
                continue # Diagonals and unknown states remain 0.0
                
            # If the specific transfer exists, calculate its proportion
            if (origin, dest) in transfer_counts:
                count = transfer_counts[(origin, dest)]
                transition_matrix[i][j] = float(count / outbound_totals[origin])

    # 6. Overall Rate (Proxy: Inter-county jumps per infection)
    overall_rate = float(len(inter_county_df) / total_infections) if total_infections > 0 else 1.0

    # 7. Construct and Write the JSON
    output_data = {
        "generated_by": {
            "program": "simulate_linelist.py",
            "version": "digital_twin_1.0"
        },
        "models": {
            "county": {
                "alphabet": alphabet,
                "equilibrium_probabilities": eq_probs,
                "rate": overall_rate,
                "transition_matrix": transition_matrix
            }
        }
    }
    
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
        
    print(f"Mugration JSON saved successfully to: {output_path}")


def test_alias_graph_equivalence(original_graph, dataframe_to_test):
    """
    Unit test to validate that the propagated alias_contact and alias_pid 
    columns perfectly reconstruct the exact transmission graph.
    """
    print("\n--- Running Unit Test: Graph Equivalence ---")
    
    # 1. Source of Truth: Edges from the original NetworkX graph
    # create_graph_classic creates a DiGraph with edges (contact, pid)
    original_edges = set(original_graph.edges())
    
    # 2. Test Subject: Edges implied by the dataframe columns
    df_edges = set()
    
    # We drop duplicates because a single person (alias_pid) has multiple rows (E, P, I, etc.)
    # but they all represent the same single transmission edge from their infector.
    unique_transmissions = dataframe_to_test[['alias_contact', 'alias_pid']].drop_duplicates()
    
    for _, row in unique_transmissions.iterrows():
        u = str(row['alias_contact'])
        v = str(row['alias_pid'])
        
        # Only add valid transmission edges (ignore seeds / non-infections)
        if u and u != "-1" and u != "nan" and u != v:
            df_edges.add((u, v))
            
    # 3. Compare the sets
    missing_in_df = original_edges - df_edges
    extra_in_df = df_edges - original_edges
    
    is_identical = (len(missing_in_df) == 0 and len(extra_in_df) == 0)
    
    if is_identical:
        print("✅ SUCCESS: The dataframe alias columns perfectly reconstruct the transmission graph!")
        print(f"   Total unique edges verified: {len(original_edges)}")
    else:
        print("❌ FAILURE: Mismatch between original graph and dataframe aliases.")
        print(f"   Edges in Graph: {len(original_edges)}")
        print(f"   Edges in DataFrame: {len(df_edges)}")
        print(f"   Missing from DataFrame: {len(missing_in_df)} edges.")
        print(f"   Extra in DataFrame: {len(extra_in_df)} edges.")
        
        # Print a sample of errors for debugging
        if missing_in_df:
            print(f"   Sample missing: {list(missing_in_df)[:3]}")
        if extra_in_df:
            print(f"   Sample extra: {list(extra_in_df)[:3]}")
            
    print("--------------------------------------------\n")
    return is_identical


def simulate(events_df: pd.DataFrame, params: dict, seed: int | None = None) -> pd.DataFrame:
    """
    NEW: Iterates through chronologically sorted events, performing a Bernoulli trial
    for each until an individual is ascertained for the first time.
    """
    if events_df.empty:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)

    # NOTE: We now assume events_df has already been pre-processed and has the
    # 'symptom_severity' and 'ascertainment_prob' columns.


    # Keyed on the INFECTION, not the person.
    #
    # This set used to hold event['pid'], so once somebody was detected they
    # were excluded from detection for the rest of the run -- including for
    # later, entirely separate infections. In this Delta wave 1,033,000 of
    # 4,090,940 people (25.3%) have more than one infection, up to 6, with
    # episodes 39 to 114 days apart. Each is a distinct alias_pid with its own
    # `strain` and its own painted genome, so a quarter of the population was
    # systematically under-ascertained -- and non-randomly, since being found
    # early is exactly what disqualified you later.
    #
    # alias_pid ("{pid}.{exposure_tick}") is the infection id and is 1:1 with
    # `strain`. Per-infection first-detection is what "Model B: First
    # Ascertained Event" describes.
    #
    # alias_pid is populated by label_components.create_labels, which main()
    # calls before process_epihiper, so it is present here. Checked rather
    # than assumed: format_final_linelist silently adds any missing schema
    # column as an empty string, so a reordering upstream would otherwise
    # collapse every infection onto one key instead of erroring.
    if "alias_pid" not in events_df.columns:
        raise KeyError(
            "simulate() needs 'alias_pid' to key first-detection per "
            "infection; it is normally added by "
            "label_components.create_labels before process_epihiper. "
            f"Columns: {', '.join(map(str, events_df.columns[:14]))}")

    ascertained_infections = set()
    line_list_rows = []

    print(f"Simulating ascertainment for {len(events_df)} potential events...")
    # Iterate through the events in chronological order
    for index, event in events_df.iterrows():
        infection_id = event['alias_pid']

        # If this infection has already been found, skip to the next event
        if infection_id in ascertained_infections:
            continue

        # Perform the Bernoulli trial for this event
        prob = event['ascertainment_prob']
        if rng.random() < prob:
            # Success! Add this event to our line list and track the infection
            line_list_rows.append(event)
            ascertained_infections.add(infection_id)
    
    if not line_list_rows:
        return pd.DataFrame()
        
    # Convert the list of successful rows back into a DataFrame
    return pd.DataFrame(line_list_rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Simulate test-positive linelist from inputs.")
    
    # REMOVE THIS LINE
    # p.add_argument("--infection", required=True, help="Path to run_03_vadelta_rate_limited_ticks.metadata.fixed_dates.tsv.")
    
    # ADD THESE LINES
    p.add_argument("--epihiper", required=True, help="Path to raw epihiper ABM output CSV.")
    p.add_argument("--start_date", default="2021-01-01", help="The calendar date corresponding to the start_tick.")
    p.add_argument("--start_tick", type=int, default=0, help="The simulation tick that corresponds to the start_date.")
    p.add_argument("--stop_tick", type=int, default=None,
                       help="The simulation tick to stop processing at (inclusive). If not provided, processes all ticks.")
    p.add_argument("--schedule_input", type=str, default=None, help="Path to the importation schedule CSV file to enable variant labeling.")
    p.add_argument("--variant_mode", type=str,
                   choices=['variant_temporal', 'variant_bipartite', 'just_components'],
                   default='just_components',
                   help="Variant labelling mode. DEFAULT CHANGED to 'just_components': "
                        "benchmark variant assignment moved to PhyloGAS "
                        "(`phylogas assign-variants`), because those labels are ground "
                        "truth matched against an importation schedule rather than an "
                        "ascertainment artefact. TwinSampler still emits component_id. "
                        "The old modes still work here if you need them standalone.")
    p.add_argument("--people", required=True, dest="persontrait_file", help="Path to va_persontrait_epihiper.txt.")
    p.add_argument("--households", required=True, help="Path to va_household.csv.")
    p.add_argument("--rucc", default=None,
                   help="USDA rural-urban continuum codes CSV (long format). "
                        "Default: the 2023 table bundled with TwinSampler.")
    p.add_argument("--ascertain", required=True, help="Path to ascertainment_parameters.yaml file.")
    p.add_argument("--out", default="simulated_test_positive_linelist.csv", help="Output CSV path.")
    p.add_argument("--output_all_events", action='store_true', help="If set, also saves a compressed, formatted file of ALL potential events (pre-ascertainment).")
    p.add_argument("--seed", type=int, default=None, help="Base random seed for reproducibility.")
    p.add_argument("--n_seeds", type=int, default=1, help="Number of different seeds to generate linelists with.")
    p.add_argument("--prefix_override", type=str, default='["A", "P", "I", "dM", "hM"]', help="A JSON-formatted string of exit_state prefixes to filter")
    p.add_argument("--target_variant", type=str, default=None, 
                   help="Filter all simulation events to a specific variant number (e.g., '2').")
    p.add_argument("--exposed_filter", type=str, default='["E"]', help="A JSON-formatted string of exit_state prefixes to filter")
    # Geography. These were hardcoded defaults on format_final_linelist, while
    # genetic_painter.py takes the same four values from its --location JSON.
    # The two had to agree because both build the Nextstrain `strain` id from
    # them, and nothing enforced it: a non-Virginia run produced line list
    # strains reading USA/VA-... against painter FASTA headers reading
    # USA/WA-..., so no sequence matched its metadata. PhyloGAS passes these
    # through from genetic_painter.location; the defaults preserve the old
    # behaviour for standalone use.
    p.add_argument("--country", default="USA", help="strain id country (default: USA)")
    p.add_argument("--region", default="North America", help="metadata region")
    p.add_argument("--division", default="Virginia", help="metadata division (state)")
    p.add_argument("--division_abbr", "--divisionAbbr", dest="division_abbr",
                   default="VA", help="strain id division abbreviation (default: VA)")
    p.add_argument("--virus", default=None,
                   help="Nextstrain metadata `virus` label (default: ascertainment YAML `virus` or 'ncov')")
    p.add_argument("--strain_tag", "--strain-tag", dest="strain_tag", default=None,
                   help="ABM platform tag inside `<country>/<divAbbr>-<tag>-<pid>.<tick>/<year>` "
                        "(default: ascertainment YAML `strain_tag` or 'EHip')")
    p.add_argument("--test_alias_graph", action='store_true', default=False, help="If set, runs a unit test to validate that the alias_contact and alias_pid columns perfectly reconstruct the transmission graph.")
        
    return p.parse_args()



def _split_csv_suffix(path: str):
    """Split a csv path into (root, pandas compression, full extension).

    `linelist.csv.xz` -> ("linelist", "xz", ".csv.xz")
    `linelist.csv`     -> ("linelist", None, ".csv")

    Keeps a per-seed filename from turning into linelist.csv.xz_seed43 or
    linelist_seed43.csv.xz.xz, which string-replacing ".csv" produced.
    """
    for ext, comp in ((".csv.xz", "xz"), (".csv.gz", "gzip"),
                      (".csv.bz2", "bz2"), (".csv.zst", "zstd"), (".csv", None)):
        if path.endswith(ext):
            return path[: -len(ext)], comp, ext
    return path, None, ""


def main():
    args = parse_args()

    # Preflight the bundled county table. process_epihiper builds the
    # DemographicsLoader only after reading and filtering the whole EpiHiper
    # file, so a missing table used to surface as a traceback six minutes in.
    # Two seconds here instead.
    try:
        from .demographics_module import county_fips_path
    except ImportError:
        from demographics_module import county_fips_path
    try:
        county_fips_path()
        if args.rucc is None:
            args.rucc = bundled_rucc_path()
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(args.rucc):
        print(f"Error: --rucc {args.rucc} does not exist.", file=sys.stderr)
        sys.exit(1)
    print(f"RUCC table: {args.rucc}")

    try:
        prefix_list = json.loads(args.prefix_override)
    except (json.JSONDecodeError, ValueError) as e:
        print(f"Error: Invalid format for --prefix_override: {e}")
        sys.exit(1)

    try:
        exposed_list = json.loads(args.exposed_filter)
    except (json.JSONDecodeError, ValueError) as e:
        print(f"Error: Invalid format for --exposed_filter: {e}")
        sys.exit(1)
    
    # --- Step 1: Load Full Simulation Data ---
    print(f"Loading initial EpiHiper data from {args.epihiper}...")
    try:
        epi_df = pd.read_csv(args.epihiper, dtype={'pid': str, 'contact_pid': str})
    except FileNotFoundError:
        print(f"Error: EpiHiper input file not found at {args.epihiper}")
        sys.exit(1)

    # --- Step 1.5 Apply Variant Filter ---
    if args.target_variant is not None:
        initial_rows = len(epi_df)
        print(f"Filtering full simulation for Variant {args.target_variant} events...")
        # This matches the number right before the underscore (e.g., '2_')
        # So it matches 'E2_s', 'P2_a', 'I2_o', but ignores 'E1_s'
        variant_pattern = f"{args.target_variant}_"
        epi_df = epi_df[epi_df['exit_state'].str.contains(variant_pattern)].copy()
        print(f"Dropped {(initial_rows - len(epi_df)):,} irrelevant variant rows. Kept {len(epi_df):,} events.")

    if epi_df.empty:
        print("No events found for the specified variant. Exiting.")
        sys.exit(0)

    # --- Step 2: Apply Time Filtering FIRST ---
    if args.start_tick is not None or args.stop_tick is not None:
        initial_count = len(epi_df)
        print(f"Applying time filter: start_tick={args.start_tick}, stop_tick={args.stop_tick}.")
        
        if args.start_tick is not None:
             epi_df = epi_df[epi_df['tick'] >= args.start_tick].copy()
        if args.stop_tick is not None:
            epi_df = epi_df[epi_df['tick'] <= args.stop_tick].copy()
            
        print(f"Filtered to {len(epi_df)} events (from {initial_count}) within the time window.")

    if epi_df.empty:
        print("No events found in the specified time window. Exiting.")
        exit(0)

    if not LABEL_COMPONENTS_AVAILABLE:
        print("Error: label_components.py could not be imported. Exiting.")
        sys.exit(1)

# --- Step 3: Apply Component/Variant Labeling and Alias Propagation ---
    # Validate arguments
    if args.variant_mode in ('variant_temporal', 'variant_bipartite'):
        print("\n  NOTE: --variant_mode " + args.variant_mode + " assigns benchmark variant")
        print("        labels here. That step moved to PhyloGAS, which writes the column")
        print("        'variant_benchmark' and keeps ground truth with the rest of the")
        print("        benchmarking:")
        print("          phylogas assign-variants --allevents <allevents.csv.xz> \\")
        print("              --schedule <schedule.csv> --mode bipartite --out <out.csv.xz>")
        print("        Use --variant_mode just_components (now the default) to skip this.\n")

    if args.variant_mode != 'just_components' and not args.schedule_input:
        print("Error: --schedule_input is required unless --variant_mode is 'just_components'.")
        sys.exit(1)

    sched_df = None
    if args.variant_mode != 'just_components':
        print(f"Loading schedule data from: {args.schedule_input}")
        try:
            sched_df = pd.read_csv(args.schedule_input)
        except FileNotFoundError:
            print(f"Error: Schedule file not found at {args.schedule_input}. Exiting.")
            sys.exit(1)

    print(f"Applying component labels and aliases using mode '{args.variant_mode}'...")
    try:
        # Call create_labels unconditionally. It will handle the 'just_components' bypass internally.
        labeled_df = create_labels(epi_df, sched_df, args.variant_mode)
        print("Labeling and alias propagation complete.")
    except Exception as e:
        print(f"An error occurred during labeling/alias propagation: {e}. Exiting.")
        sys.exit(1)
    
    if args.test_alias_graph:
        print("Running unit test to validate alias graph reconstruction...")
        # Assuming create_graph_classic is available and can be called with the original epi_df
        test_graph, _ = create_graph_classic(epi_df)
        test_passed = test_alias_graph_equivalence(test_graph, labeled_df)
        if not test_passed:
            print("Alias graph equivalence test failed. Please investigate the discrepancies.")
            sys.exit(1)
        
    # --- Step 4: Process Events for Ascertainment ---
    # Call the new helper function with the labeled, time-filtered DataFrame
    events_df = process_epihiper(
        events_df=labeled_df,
        persontrait_path=args.persontrait_file,
        household_path=args.households,
        rucc_path=args.rucc,
        start_date=args.start_date,
        start_tick=args.start_tick,
        prefix_filter=tuple(prefix_list),
        exposed_filter=tuple(exposed_list)
    )

    if events_df is None or events_df.empty:
        print("No relevant events found after processing and state filtering. Exiting.")
        exit(0)
    
    # --- Step 5: Proceed with Ascertainment Simulation ---
    # ... (The rest of main() remains exactly the same, as it now receives a correctly
    #      filtered, decorated, and labeled `events_df`)
    
    # Sibling artefacts hang off the stem. Stripping ".csv" by replacement
    # turns linelist.csv.xz into "linelist.xz", giving
    # linelist.xz_mugration.json.
    base_output_path, _, _ = _split_csv_suffix(args.out)
    mugration_out_path = f"{base_output_path}_mugration.json"
    
    generate_mugration_json(events_df, mugration_out_path)

    try:
        full_params = load_ascertainment_parameters(args.ascertain)
        params = full_params['ascertainment_parameters']
    except (FileNotFoundError, KeyError) as e:
        print(f"Error loading or parsing ascertainment parameters from {args.ascertain}: {e}")
        sys.exit(1)

    print("--- Pre-processing all potential events for simulation ---")
    preprocessed_events_df = preprocess_for_ascertainment(events_df, full_params=full_params)
    preprocessed_events_df["ascertainment_prob"] = preprocessed_events_df.apply(
        lambda row: compute_ascertainment_probability(row, params), axis=1
    )

    base_seed = args.seed if args.seed is not None else 0
    pathogen_cfg = full_params.get("pathogen") if isinstance(full_params.get("pathogen"), dict) else {}
    resolved_virus = (
        args.virus
        or full_params.get("virus")
        or pathogen_cfg.get("virus")
        or "ncov"
    )
    resolved_strain_tag = (
        args.strain_tag
        or full_params.get("strain_tag")
        or pathogen_cfg.get("strain_tag")
        or "EHip"
    )

    if args.output_all_events:
        print("--- Processing and saving all potential events (pre-ascertainment simulation) ---")
        allevents_with_viability = simulate_specimen_viability(
            preprocessed_events_df, full_params=full_params, seed=base_seed
        )
        formatted_events_df = format_final_linelist(
            allevents_with_viability,
            country=args.country, region=args.region,
            division=args.division, divisionAbbr=args.division_abbr,
            virus=resolved_virus, strain_tag=resolved_strain_tag,
        )
        # One row per INFECTION, not per clinical state.
        #
        # preprocessed_events_df holds one row per ascertainable state, which
        # is what `simulate` needs: it walks them in tick order running a
        # Bernoulli trial per state until the person is first detected, so P,
        # I and hM are three chances at rising probability. That frame is
        # passed to `simulate` separately and is untouched here.
        #
        # The file, though, is read as an infection record. It was written
        # one-row-per-state, which on a 36-week Delta wave meant 8,902,620
        # rows for 5,295,971 infections -- 1.68x. Every consumer that counts
        # rows therefore overcounted, and not uniformly: a person's P, I and
        # hM fall on different ticks, so one infection landed in up to three
        # different weeks. PhyloGAS's build_weekly_infections and
        # build_weekly_variant_counts (the KL ground-truth denominators) and
        # the all_infections Nextstrain arm all did exactly that.
        #
        # alias_pid is the infection id, 1:1 with `strain`; `sim_pid` is the
        # person and is NOT unique -- 25% of people here have more than one
        # infection, up to 6. So the key is alias_pid.
        #
        # The earliest state is kept, so `date` is the infection's first
        # ascertainable event. `exposure_date` is unaffected either way.
        n_rows = len(formatted_events_df)
        if "alias_pid" in formatted_events_df.columns:
            # format_final_linelist has already renamed tick -> sim_tick, so
            # sort on that. Numeric, because a lexicographic sort puts tick
            # 100 before tick 99 and would keep the wrong row.
            if "sim_tick" in formatted_events_df.columns:
                order = pd.to_numeric(formatted_events_df["sim_tick"],
                                      errors="coerce")
            else:
                order = pd.to_datetime(formatted_events_df.get("date"),
                                       errors="coerce")
            formatted_events_df = (
                formatted_events_df
                .assign(_order=order)
                .sort_values(["alias_pid", "_order"], kind="mergesort")
                .drop_duplicates(subset=["alias_pid"], keep="first")
                .drop(columns=["_order"]))
        else:
            print("  WARNING: no alias_pid column; writing one row per state. "
                  "Consumers that count rows will overcount infections.")
        all_events_path = f"{base_output_path}_allevents.csv.xz"
        formatted_events_df.to_csv(all_events_path, index=False, compression='xz')
        n_out = len(formatted_events_df)
        print(f"Wrote {n_out:,} infection rows to {all_events_path}")
        if n_out != n_rows:
            print(f"  collapsed {n_rows:,} ascertainable-state rows to "
                  f"{n_out:,} infections ({n_rows / n_out:.2f} states each); "
                  f"the ascertainment model still sees all {n_rows:,}")

    seeds = [base_seed + i for i in range(args.n_seeds)]

    for s in seeds:
        print(f"\n--- Running simulation for seed {s} ---")
        raw_linelist_df = simulate(preprocessed_events_df, params=params, seed=s)
        raw_linelist_df = simulate_specimen_viability(
            raw_linelist_df, full_params=full_params, seed=s
        )
        final_linelist_df = format_final_linelist(
            raw_linelist_df,
            country=args.country, region=args.region,
            division=args.division, divisionAbbr=args.division_abbr,
            virus=resolved_virus, strain_tag=resolved_strain_tag,
        )

        # Honour --out as given. This used to append ".xz" to a path ending
        # in ".csv", so `--out linelist.csv` wrote linelist.csv.xz and a
        # caller that declared linelist.csv as its output saw it as missing.
        # Compression now follows the extension the caller asked for.
        out_path = args.out
        if args.n_seeds > 1:
            root, _, ext = _split_csv_suffix(out_path)
            out_path = f"{root}_seed{s}{ext}"
        _, compression, _ = _split_csv_suffix(out_path)

        final_linelist_df.to_csv(out_path, index=False, compression=compression)
        print(f"Wrote {len(final_linelist_df):,} rows to {out_path} for seed {s}")


if __name__ == "__main__":
    main()
