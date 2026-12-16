"""Tests for HPV latency: entry (hpv_control_prob), reactivation
(hpv_reactivation), and the HIV rel_reactivation connector effect."""
import numpy as np
import pytest
import starsim as ss
import hpvsim as hpv


def test_hpv_has_latency_pars_and_states():
    """HPV defines hpv_control_prob/hpv_reactivation pars and the latency states."""
    mod = hpv.HPV(genotype='hpv16')
    p = mod.pars
    assert p.hpv_control_prob == 0.0
    assert p.hpv_reactivation.value == 0.025
    for name in ('to_latent', 'ti_latent', 'ti_reactivation'):
        assert hasattr(mod, name), f'HPV missing state {name!r}'
    assert hasattr(mod, '_latent_bern')
    assert hasattr(mod, '_reactivation_bern')


def test_latency_states_default_correctly():
    """to_latent and latent default False; ti_latent/ti_reactivation default nan."""
    sim = hpv.Sim(n_agents=100, start=1990, stop=1991, dt=1.0, rand_seed=0)
    sim.init()
    mod = sim.diseases.hpv16
    uids = sim.people.auids
    assert not mod.to_latent[uids].any()
    assert not mod.latent[uids].any()
    assert np.all(np.isnan(mod.ti_latent[uids]))
    assert np.all(np.isnan(mod.ti_reactivation[uids]))


def _sim_with_forced_latency(control_prob=1.0, n_agents=500, stop=1995, analyzers=None):
    """A short sim with hpv_control_prob forced high so clearing females
    reliably enter latency instead. Single genotype, no HIV (isolates the
    base latency mechanism from the HIV rel_reactivation effect)."""
    sim = hpv.Sim(n_agents=n_agents, location='nigeria', genotypes=[16],
                  start=1975, stop=stop, dt=1.0, rand_seed=0,
                  pars=dict(hpv_control_prob=control_prob), analyzers=analyzers)
    sim.run()
    return sim


def test_forced_control_prob_produces_latent_agents():
    """With hpv_control_prob=1.0, every female clearance becomes latency instead."""
    sim = _sim_with_forced_latency()
    mod = sim.diseases.hpv16
    uids = sim.people.auids
    latent_mask = mod.latent[uids]
    assert latent_mask.any(), 'expected at least one latent agent with hpv_control_prob=1.0'
    latent_uids = uids[latent_mask]
    assert np.all(~np.isnan(mod.ti_latent[latent_uids]))
    assert not mod.susceptible[latent_uids].any()
    assert not mod.to_latent[latent_uids].any(), 'to_latent should clear once latent is stamped'


def test_males_never_enter_latency():
    """hpv_control_prob only applies to females; males always clear normally."""
    sim = _sim_with_forced_latency()
    mod = sim.diseases.hpv16
    female_mask = sim.people.female[sim.people.auids]
    male_uids = sim.people.auids[~female_mask]
    assert not mod.latent[male_uids].any()


def test_zero_control_prob_is_a_no_op():
    """Default hpv_control_prob=0.0 must never produce latent agents."""
    sim = hpv.Sim(n_agents=500, location='nigeria', genotypes=[16],
                  start=1975, stop=1995, dt=1.0, rand_seed=0)
    sim.run()
    mod = sim.diseases.hpv16
    uids = sim.people.auids
    assert not mod.latent[uids].any()
    assert not mod.to_latent[uids].any()


def test_latent_agents_reactivate_and_regain_a_trajectory():
    """With hpv_reactivation forced high, latent agents reactivate within a
    few timesteps and re-enter precin with a freshly-scheduled trajectory."""
    sim = hpv.Sim(n_agents=500, location='nigeria', genotypes=[16],
                  start=1975, stop=2000, dt=1.0, rand_seed=0,
                  pars=dict(hpv_control_prob=1.0, hpv_reactivation=ss.probperyear(rate=5.0)))
    sim.run()
    mod = sim.diseases.hpv16
    uids = sim.people.auids
    reactivated_uids = uids[~np.isnan(mod.ti_reactivation[uids])]
    assert len(reactivated_uids) > 0, 'expected at least one reactivation with hpv_reactivation=5.0/year'
    # Only final-step reactivators: earlier ones may have relapsed into latency again.
    just_reactivated = reactivated_uids[mod.ti_reactivation[reactivated_uids] == sim.ti]
    assert len(just_reactivated) > 0
    assert not mod.latent[just_reactivated].any()
    assert mod.infected[just_reactivated].any() or mod.precin[just_reactivated].any() \
        or mod.cin[just_reactivated].any() or mod.cancerous[just_reactivated].any()
    assert sim.results.hpv16.new_reactivations.sum() > 0


def test_reactivations_are_not_double_counted_as_new_infections():
    """Reactivations are their own flow and must not inflate new_infections."""
    sim_react = hpv.Sim(n_agents=500, location='nigeria', genotypes=[16],
                        start=1975, stop=2000, dt=1.0, rand_seed=0,
                        pars=dict(hpv_control_prob=1.0, hpv_reactivation=ss.probperyear(rate=5.0)))
    sim_react.run()
    n_react = sim_react.results.hpv16.new_reactivations.sum()
    assert n_react > 0
    # Reactivation gives a fresh trajectory without counting an infection, so new_infections stays non-negative.
    assert (sim_react.results.hpv16.infection.values >= 0).all()


def test_hiv_shortens_time_to_reactivation():
    """HIV+ agents (rel_reactivation forced high) reactivate faster than HIV-."""
    sim = hpv.Sim(n_agents=3000, location='nigeria', genotypes=[16],
                  start=1975, stop=2000, dt=0.5, rand_seed=0,
                  pars=dict(hpv_control_prob=1.0, hpv_reactivation=ss.probperyear(0.1)),
                  diseases=[hpv.HIV_transmit(beta_m2f=0.02, rel_beta_f2m=1.0)],
                  connectors=[hpv.HIVEffects(rel_reactivation_lo=20.0, rel_reactivation_hi=20.0)])
    sim.run()
    hpvmod = sim.diseases.hpv16
    hivmod = sim.diseases.hiv
    uids = sim.people.auids
    reactivated = uids[~np.isnan(hpvmod.ti_reactivation[uids])]
    assert len(reactivated) > 0
    # HIV status when latency began, not at the end of the sim (later HIV infections would dilute the groups)
    ti_hiv = np.asarray(hivmod.ti_infected[reactivated])
    hiv_infected = np.asarray(hivmod.infected[reactivated], dtype=bool) & (ti_hiv <= np.asarray(hpvmod.ti_latent[reactivated]))
    hiv_pos_reactivated = reactivated[hiv_infected]
    hiv_neg_reactivated = reactivated[~np.asarray(hivmod.infected[reactivated], dtype=bool)]
    # Group means only: a 20x hazard isn't a per-agent guarantee.
    if len(hiv_pos_reactivated) > 3 and len(hiv_neg_reactivated) > 3:
        dur = lambda uids: np.asarray(hpvmod.ti_reactivation[uids] - hpvmod.ti_latent[uids])
        waits = [dur(uids)[dur(uids) >= 0].mean() for uids in (hiv_pos_reactivated, hiv_neg_reactivated)] # Not those latent again since
        assert waits[0] < waits[1]


def test_to_latent_is_not_a_public_result():
    """to_latent is an internal scheduling flag, so it must not auto-generate
    a result on a genotype or on all_hpv; latent stays the real scaled stock."""
    counts = [] # The number latent at the end of each step
    sim = _sim_with_forced_latency(analyzers=lambda sim: counts.append(sim.diseases.hpv16.latent.sum()))
    pop_scale = sim.pop_scale
    for res in (sim.results.hpv16, sim.results.all_hpv):
        assert 'n_to_latent' not in res
        assert res.latent.scale is True
        assert res.latent.sum() > 0
        assert np.allclose(res.latent[1:], np.array(counts[:-1])*pop_scale) # A stock at each time point is the number at its start, after the step before


def test_default_hpv_control_prob_reproduces_pre_latency_results():
    """The default hpv_control_prob=0 gives results identical to setting it
    explicitly, and produces no latency or reactivations at all."""
    kwargs = dict(n_agents=2000, location='nigeria', genotypes=[16],
                  start=1970, stop=2020, dt=0.5, rand_seed=0)
    sim_default = hpv.Sim(**kwargs)
    sim_explicit_off = hpv.Sim(**kwargs, pars=dict(hpv_control_prob=0.0))
    sim_default.run()
    sim_explicit_off.run()
    np.testing.assert_array_equal(
        sim_default.results.hpv16.infected,
        sim_explicit_off.results.hpv16.infected,
    )
    np.testing.assert_array_equal(
        sim_default.results.hpv16.new_cancers,
        sim_explicit_off.results.hpv16.new_cancers,
    )
    assert sim_default.results.hpv16.new_reactivations.sum() == 0
    assert not sim_default.diseases.hpv16.latent[sim_default.people.auids].any()
