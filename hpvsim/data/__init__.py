from .loaders import *
from .country import load_country
from .hiv import load_hiv_data, reshape_art_coverage


# Removed in 3.4.0, when the demographic data became Starsim's: each name, and what to use instead
removed = dict(
    download_data                  = 'nothing: the data are bundled with Starsim, so there is nothing to download',
    quick_download                 = 'nothing: the data are bundled with Starsim, so there is nothing to download',
    check_downloaded               = 'nothing: the data are bundled with Starsim, so there is nothing to download',
    remove_data                    = 'nothing: the data are bundled with Starsim, so there is nothing to download',
    get_age_distribution           = "ss.population('Nigeria', year=2000).metadata (ages, counts, female)",
    get_age_distribution_over_time = "ss.population('Nigeria', year=...).metadata for each year, or hpv.load_country('Nigeria')['pop_by_age']",
    get_total_pop                  = "ss.population('Nigeria', year=...).metadata.total, or hpv.load_country('Nigeria')['pop_total']",
    get_death_rates                = "ss.Deaths(death_rate='Nigeria')",
    get_birth_rates                = "ss.Births(birth_rate='Nigeria')",
    get_country_aliases            = "a location by any name or code Starsim knows, e.g. ss.population('NG')",
    map_entries                    = "ss.population('Nigeria'), ss.Births(birth_rate='Nigeria'), or ss.Deaths(death_rate='Nigeria')",
)


def __getattr__(name):
    if name in removed:
        errormsg = f'hpv.data.{name}() was removed in HPVsim 3.4.0, which uses Starsim\'s demographic data; use {removed[name]}'
        raise AttributeError(errormsg)
    raise AttributeError(f'module "hpvsim.data" has no attribute "{name}"')


def download_data_cli():
    """ The old `hpvsim-download-data` command, kept so that scripts and CI that run it still work """
    print('HPVsim no longer downloads data: it uses the demographic data bundled with Starsim.')
    return
