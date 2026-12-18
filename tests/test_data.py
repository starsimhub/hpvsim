"""Tests for hpvsim.data.country.load_country — country-data adapter."""

import numpy as np
import pandas as pd
import pytest
import starsim as ss

import hpvsim


def test_load_country_returns_expected_keys():
    out = hpvsim.data.load_country('nigeria')
    expected = {
        'age_data', 'p_female', 'birth_rate', 'death_rate', 'network_pars',
        'pop_total', 'pop_by_age',  # added for AgeMigration
    }
    assert set(out.keys()) == expected, f'unexpected keys: {set(out.keys())}'


def test_age_data_shape():
    """age_data is a DataFrame with the columns ss.People accepts."""
    out = hpvsim.data.load_country('nigeria')
    df = out['age_data']
    assert isinstance(df, pd.DataFrame)
    assert {'age', 'value'}.issubset(df.columns), f'columns: {df.columns.tolist()}'
    assert len(df) > 0
    assert (df['value'] >= 0).all()


def test_rates_are_starsims():
    """The birth and death rates are the location's name, so ss.Births and ss.Deaths read Starsim's UN rates."""
    out = hpvsim.data.load_country('nigeria')
    assert out['birth_rate'] == out['death_rate'] == 'nigeria'
    ss.Births(birth_rate=out['birth_rate'])
    ss.Deaths(death_rate=out['death_rate'])


def test_pop_by_age_follows_starsim():
    """The population by single year of age, every year, matches Starsim's at the years of its data, and follows cohorts between them."""
    pba = hpvsim.data.load_country('vietnam')['pop_by_age']
    assert set(pba['year']) == set(range(1950, 2101))
    assert set(pba['age']) == set(range(105))
    for year in [1990, 2020]:
        named = ss.population('vietnam', year=year).metadata
        row = pba[pba['year'] == year]
        assert np.isclose(row['female'].sum(), named.female.sum(), rtol=1e-9)
        assert np.isclose((row['male'] + row['female']).sum(), named.total, rtol=1e-9)
    # Between the years of the data, a cohort's size is between its sizes at those years
    by = pba.set_index(['year', 'age'])['female']
    for age in [20, 40]:
        assert min(by[(1990, age - 5)], by[(2000, age + 5)]) <= by[(1995, age)] <= max(by[(1990, age - 5)], by[(2000, age + 5)])


def test_network_pars_shape():
    """network_pars is the flat NetworkPars dict — every knob at the top level."""
    out = hpvsim.data.load_country('nigeria')
    np_pars = out['network_pars']
    expected_top = {
        'm_cross_layer', 'f_cross_layer',
        'debut_f', 'debut_m',
        'm_partners_marital', 'm_partners_casual',
        'f_partners_marital', 'f_partners_casual',
        'acts_marital', 'acts_casual',
        'dur_pship_marital', 'dur_pship_casual',
        'age_act_pars_marital', 'age_act_pars_casual',
        'mixing_marital', 'mixing_casual',
        'layer_probs_marital', 'layer_probs_casual',
    }
    assert set(np_pars.keys()) == expected_top, \
        f'top-level keys: {sorted(np_pars.keys())}'


def test_unknown_location_raises():
    """Unknown location raises ValueError with a suggestion-based message."""
    with pytest.raises(ValueError, match='not recognized'):
        hpvsim.data.load_country('atlantis')

def test_removed_names_say_what_to_use():
    """The functions removed with HPVsim's own data say what to use instead."""
    with pytest.raises(AttributeError, match='ss.Deaths'):
        hpvsim.data.get_death_rates
    with pytest.raises(AttributeError, match='nothing to download'):
        hpvsim.data.download_data
