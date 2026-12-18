"""
A location's demographic data, for ``hpv.Sim(location=...)``: its people by age and
sex, and its birth and death rates, all from Starsim (the UN World Population
Prospects, bundled with ``starsim_data``, so nothing is downloaded). Files of the
user's own in ``datafolder`` are used in their place.

Starsim's data are every 10 years in 5-year age groups (the last is 100 and over).
``hpv.AgeMigration`` pins the people to the population by single year of age, each
year, so the populations are split into single years of age (smoothly) and
interpolated to the years between along birth cohorts: in 2005, the people aged 30
are between those aged 25 in 2000 and those aged 35 in 2010. Interpolating each
age in place instead (the people aged 30 in 2000 and 2010) misses cohorts that are
larger or smaller than those around them, and migration then makes up the
difference each year, which in tests tripled it in Vietnam and cut cancers by 15%.

Births and deaths are given to ``ss.Births`` and ``ss.Deaths`` by the location's
name, so Starsim reads (and interpolates) the rates itself and records where they
came from.
"""
import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss
from scipy.interpolate import PchipInterpolator

from ..parameters import NetworkPars

__all__ = ['load_country']

data_years = np.arange(1950, 2101, 10) # The years of the UN data that Starsim bundles
max_age = 105 # The age at which the last age group of the data (100 and over) is taken to end


def load_country(location, year=None, datafolder=None):
    """
    The demographic data of a location, as ``hpv.Sim`` uses them

    Any country Starsim knows is valid, by name or code (e.g. 'nigeria', 'NG', "cote d'ivoire").

    Args:
        location (str): the country
        year (int): the year of the initial age distribution (default 2024)
        datafolder (str/Path): a folder of the user's own data, used in place of the location's
            for any of these files it holds: ``age_data.csv`` (columns ``AgeGrpStart``, and ``PopTotal``
            in thousands), ``birth_rate.csv`` (``Time``, and ``CBR`` per 1,000), ``death_rate.csv``
            (``Time``, ``Sex``, ``AgeGrpStart``, and ``mx`` per person), and ``pop_total.csv``
            (``year``, ``pop_size``); with a warning for any that is missing

    Returns:
        A dict of:

        - ``age_data``: the people by single year of age, as ``ss.People(age_data=...)`` takes them (columns ``age``, ``value``)
        - ``p_female``: the fraction of people who are female, by age (or 0.5 for the user's own ages)
        - ``birth_rate``: for ``ss.Births``: the location's name, or the user's table (per 1,000)
        - ``death_rate``: for ``ss.Deaths``: the location's name, or the user's table
        - ``network_pars``: the sexual network's parameters (the defaults: these are not by location)
        - ``pop_total``: the population by year (columns ``year``, ``pop_size``), for ``hpv.AgeMigration``
        - ``pop_by_age``: the population by year, single year of age, and sex (columns ``year``, ``age``, ``male``, ``female``), for ``hpv.AgeMigration``
    """
    year = int(sc.ifelse(year, 2024))
    if not data_years[0] <= year <= data_years[-1]:
        errormsg = f'hpv.load_country: year={year} is outside the years of the UN World Population Prospects ({data_years[0]} to {data_years[-1]})'
        raise ValueError(errormsg)
    pop_by_age = pop_by_year(location)

    age_data = _user_file(datafolder, 'age_data.csv')
    if age_data is not None:
        ages = age_data['AgeGrpStart'].to_numpy(dtype=float)
        age_data = pd.DataFrame(dict(age=np.append(ages, ages[-1] + 1), value=np.append(age_data['PopTotal'] * 1e3, 0))) # In thousands; the last age is a single year
        p_female = 0.5
    else:
        start = pop_by_age[pop_by_age['year'] == year]
        counts = (start['male'] + start['female']).to_numpy()
        age_data = pd.DataFrame(dict(age=np.arange(max_age + 1), value=np.append(counts, 0)))
        p_female = pd.Series(np.divide(start['female'].to_numpy(), counts, out=np.full(len(counts), 0.5), where=counts > 0), index=start['age'].to_numpy())

    pop_total = _user_file(datafolder, 'pop_total.csv')
    if pop_total is None:
        totals = pop_by_age.groupby('year')[['male', 'female']].sum().sum(axis=1)
        pop_total = pd.DataFrame(dict(year=totals.index.values, pop_size=totals.values))

    return dict(
        age_data     = age_data,
        p_female     = p_female,
        birth_rate   = sc.ifelse(_user_file(datafolder, 'birth_rate.csv'), location),
        death_rate   = sc.ifelse(_user_deaths(datafolder), location),
        network_pars = dict(NetworkPars()),
        pop_total    = pop_total,
        pop_by_age   = pop_by_age,
    )


def pop_by_year(location):
    """
    The population of a location by year (1950 to 2100), single year of age (0 to 104), and sex:
    columns ``year``, ``age``, ``male``, ``female`` (see the module's docstring for how)
    """
    by_sex = dict(male=[], female=[]) # For each sex, the counts by single year of age (columns) in each year of the data (rows)
    for data_year in data_years:
        try:
            pop = ss.population(location, year=int(data_year)).metadata
        except KeyError as E: # The place is not known: Starsim's message suggests the nearest names
            errormsg = f'hpv.load_country: location "{location}" not recognized: {E}'
            raise ValueError(errormsg) from E
        by_sex['male'].append(single_years(pop.ages, pop.counts - pop.female))
        by_sex['female'].append(single_years(pop.ages, pop.female))

    years = np.arange(data_years[0], data_years[-1] + 1)
    out = pd.DataFrame(dict(year=np.repeat(years, max_age), age=np.tile(np.arange(max_age), len(years))))
    for sex, counts in by_sex.items():
        out[sex] = along_cohorts(np.array(counts), data_years, years).ravel()
    return out


def single_years(edges, counts):
    """ Counts by age group (the lower edge of each; the last ends at ``max_age``) split into single years of age, smoothly: a monotone cubic through the cumulative counts """
    cumulative = PchipInterpolator(np.append(edges, max_age), np.append(0, np.cumsum(counts)))
    return np.diff(cumulative(np.arange(max_age + 1)))


def along_cohorts(counts, data_years, years):
    """
    Counts by single year of age (columns) in each year of the data (rows), interpolated to each of ``years``
    along birth cohorts: the people aged a in year y, k years after the data year before it, are between those
    aged a-k then and those aged a+(gap-k) in the next. Those born since the year before are taken from the next
    alone, and those too old to follow to the next are interpolated in place.
    """
    n_ages = counts.shape[1]
    ages = np.arange(n_ages)
    out = np.empty((len(years), n_ages))
    for i, year in enumerate(years):
        j = min(np.searchsorted(data_years, year, side='right') - 1, len(data_years) - 2) # The data year before (or at) this one
        before, after = counts[j], counts[j+1]
        k, gap = year - data_years[j], data_years[j+1] - data_years[j]
        w = k / gap
        age_before, age_after = ages - k, ages + gap - k # The ages of this year's people in the data years before and after
        follow = age_after < n_ages
        out[i] = (1 - w) * before + w * after # In place, for those too old to follow
        born = follow & (age_before < 0)
        both = follow & (age_before >= 0)
        out[i, born] = after[age_after[born]]
        out[i, both] = (1 - w) * before[age_before[both]] + w * after[age_after[both]]
    return out


def _user_deaths(datafolder):
    """ The user's death rates, by sex (without any rows for both sexes) """
    df = _user_file(datafolder, 'death_rate.csv')
    return None if df is None else df[df['Sex'].isin(['Male', 'Female'])]


def _user_file(datafolder, filename):
    """ The user's table in ``datafolder``, if it has the file; None (with a warning) if not """
    if datafolder is None:
        return None
    path = sc.path(datafolder) / filename
    if not path.exists():
        ss.warn(f'hpv.load_country: {filename} not found in datafolder {path.parent}, so the location\'s own data are used')
        return None
    return pd.read_csv(path)
