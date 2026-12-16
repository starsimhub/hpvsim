"""HPV on sexual networks other than hpv.SexualNetwork (here ss.SexualNet, whose edges put men in p1)."""

import numpy as np
import pytest
import starsim as ss
import hpvsim as hpv


def make_sim(net, **kwargs):
    kw = dict(n_agents=2000, start=1980, stop=1990, dt=0.25, genotypes=['hpv16'], verbose=0, rand_seed=1)
    kw.update(kwargs)
    return hpv.Sim(networks=[net], **kw)


def test_scalar_beta_routed_by_sex():
    """A scalar beta reaches any network between men and women, by the sex of each partner: with no
    female-to-male transmission, women are infected and men are not (whichever partner is p1)."""
    sim = make_sim(ss.SexualNet(), genotype_pars={'hpv16': dict(transf2m=0.0)})
    sim.run()
    hpv16, female = sim.diseases.hpv16, sim.people.female
    new = hpv16.ti_first_infection >= 0 # Infected after seeding
    assert (new & female).sum() > 0
    assert (new & ~female).sum() == 0

    with pytest.raises(ValueError, match='randomnet'): # Not silently zero on a network that isn't sexual
        make_sim(ss.RandomNet(name='randomnet'), stop=1981).run()


def test_fine_agents_never_partner():
    """Multiscale fine agents (cancer stand-ins) take no partners on any network."""
    ends = []
    class FineEdgeEnds(ss.Analyzer):
        def step(self):
            net, fine = self.sim.networks[0], self.sim.people.fine.raw
            ends.append(int(fine[net.edges.p1].sum() + fine[net.edges.p2].sum()))
    sim = make_sim(ss.SexualNet(), stop=2000, ms_agent_ratio=20, analyzers=[FineEdgeEnds()])
    sim.run()
    assert sim.people.fine.sum() > 0
    assert max(ends) == 0


def test_exclusive_seeding_respects_debut():
    """Initial infections are only in agents past their sexual debut on the network."""
    sim = make_sim(ss.SexualNet())
    sim.init()
    net, ppl = sim.networks[0], sim.people
    seeded = sim.diseases.hpv16.infected.uids
    assert len(seeded) > 0
    assert np.all(ppl.age[seeded] > net.debut[seeded])
