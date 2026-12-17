"""HPVsim sexual partnership network.

Multi-layer heterosexual partnership network. A single ``SexualNetwork``
instance holds all partnership layers (e.g. marital ``m`` + casual ``c``)
in one ``edges`` table tagged by ``layer_id``. ``debut`` and ``participant``
are inherited from ``ss.SexualNet`` as single per-agent values shared
across all layers. ``step()`` dissolves all pairs (single ``end_pairs`` on
the combined edges table) and then forms new pairs per layer in sequence,
so no sibling-network coordination is needed.

Age assortativity comes from the per-layer ``mixing_{layer}`` matrices: rows
are the **male** age band, columns 1..N the **female** age band, and column 0
holds each row's male age-band label. See ``_add_pairs_for_layer``, which
takes the female bin's column and indexes it by male bin.
"""

import sys
import numpy as np
import starsim as ss

from .parameters import NETWORK_LAYERS, NetworkPars


def is_mf_network(net):
    """Whether a network has partnerships between men and women (its ``sides`` are male and female), as
    ``hpv.SexualNetwork``, ``ss.SexualNet`` and STIsim's sexual networks do, whichever partner is ``p1``"""
    sides = getattr(net, 'sides', None) or {}
    return sorted(sides.values()) == ['female', 'male'] and not getattr(net, 'one_way', False)


def init_network_states(net):
    """Draw a network's per-agent states (e.g. debut) if the network is not initialized yet.

    Diseases are initialized before networks, so code that needs these states while seeding (or growing
    multiscale agents at seeding) calls this first. STIsim's networks provide ``init_post()`` for this (it runs
    once); other networks draw them in ``set_network_states()``, only for agents who have none.
    """
    if getattr(net, 'initialized', True):
        return
    sti = sys.modules.get('stisim') # Optional dependency: loaded if the network is one of its own
    if sti is not None and isinstance(net, sti.BaseNetwork):
        net.init_post()
    elif hasattr(net, 'set_network_states'):
        net.set_network_states()
    return


# Runtime layer keys → NetworkPars suffix.
_LAYER_SUFFIX = {'m': 'marital', 'c': 'casual'}


def _age_scale_acts(acts, age_act_pars, age_f, age_m, debut_f, debut_m):
    """Age-scaled acts: piecewise-linear modulation by couple's average age.

    Below peak: ramp from ``debut_ratio`` at debut to 1.0 at peak.
    Above peak (below retirement): ramp from 1.0 to ``retirement_ratio``.
    Above retirement: 0 (default-initialized).
    """
    avg_age = (age_f + age_m) / 2.0
    avg_debut = (debut_f + debut_m) / 2.0

    dr = age_act_pars['debut_ratio']
    peak = age_act_pars['peak']
    rr = age_act_pars['retirement_ratio']
    retire = age_act_pars['retirement']

    below = avg_age <= peak
    above = (avg_age > peak) & (avg_age < retire)

    scaled = np.zeros(len(acts))
    if below.any():
        scaled[below] = acts[below] * (
            dr + (1 - dr) / (peak - avg_debut[below]) * (avg_age[below] - avg_debut[below])
        )
    if above.any():
        scaled[above] = acts[above] * (
            rr + (1 - rr) / (peak - retire) * (avg_age[above] - retire)
        )
    return scaled


class SexualNetwork(ss.SexualNet):
    """Multi-layer (marital ``m``, casual ``c``) heterosexual partnership network.

    Pars live flat on ``self.pars`` — see ``hpv.NetworkPars`` for the full
    default set. Naming: per-layer pars use ``_marital`` / ``_casual``
    suffix; per-sex pars use ``_f`` / ``_m``. All Dist-typed pars are
    ``ss.Dist`` instances (no v2 dict form). ``init_pre`` groups them
    into ``self._layer_pars`` / ``self._debut`` for runtime access.
    """

    def active(self, people):
        """Network participation requires a non-fine (level0) agent.

        Fine multiscale agents (people.fine) are high-resolution cancer
        stand-ins excluded from transmission; only non-fine (level0)
        agents participate.

        The ``fine`` state is registered by ``hpv.Sim`` only when it builds its
        own People (``people is None``). A network attached to a bare
        ``ss.People`` (e.g. in network unit tests) has no ``fine`` state, so
        guard the access and treat every agent as non-fine — matching the
        ``'fine' in people.states`` guards used throughout demographics.py.
        """
        act = super().active(people)
        if 'fine' in people.states:
            act = act & ~people.fine
        return act

    def __init__(self, pars=None, **kwargs):
        super().__init__()
        self.define_pars(**NetworkPars())
        self.update_pars(pars=pars, **kwargs)

        self.layers = NETWORK_LAYERS  # ('m', 'c')
        self._layer_idx = {lkey: i for i, lkey in enumerate(self.layers)}
        # Independent Poisson draws per layer, so partners_target is per-layer.
        target_states = [
            ss.FloatArr(f'partners_target_{lkey}', default=np.nan,
                        label=f'Desired partner count ({lkey})')
            for lkey in self.layers
        ]
        self.define_states(*target_states)
        # start_ti lets diagnostics reconstruct age-at-formation and duration.
        self.meta.layer_id = int
        self.meta.start_ti = float
        # One dist set per layer so the layers' RNG streams stay independent.
        self._dists = {
            lkey: dict(
                bin_order=ss.choice(name=f'{lkey}_bin_order', replace=False),
                f_select=ss.choice(name=f'{lkey}_f_select', replace=False),
                cross_f=ss.bernoulli(p=0.5, name=f'{lkey}_cross_f'),
                cross_m=ss.bernoulli(p=0.5, name=f'{lkey}_cross_m'),
                participate=ss.bernoulli(p=0.5, name=f'{lkey}_participate'),
                choose_m=ss.random(name=f'{lkey}_choose_m'),
            )
            for lkey in self.layers
        }
        # Shaped-pars cache built at init_pre; read instead of the flat pars.
        self._layer_pars = None
        self._debut = None

    def init_pre(self, sim):
        super().init_pre(sim)
        self._shape_pars()

    def _shape_pars(self):
        """Build ``self._layer_pars`` / ``self._debut`` from flat ``self.pars``.

        Groups per-layer entries into the
        ``partners/mixing/layer_probs/cross_layer/duration/acts/age_act_pars``
        dict the pair-formation code expects. Annual probabilities
        (``cross_layer``, ``layer_probs``) are wrapped in ``ss.prob`` (with
        an ``ss.years(1)`` unit so ``.to_prob(dt)`` gives a dt-correct
        per-step probability). All Dist-typed pars are passed through as
        ``ss.Dist`` instances.
        """
        p = self.pars
        annual = ss.years(1)
        cross_layer_by_sex = {
            'm': ss.prob(p.m_cross_layer, annual),
            'f': ss.prob(p.f_cross_layer, annual),
        }
        self._debut = {'f': p.debut_f, 'm': p.debut_m}
        self._layer_pars = {}
        for layer in self.layers:
            sfx = _LAYER_SUFFIX[layer]
            lp = getattr(p, f'layer_probs_{sfx}')
            self._layer_pars[layer] = dict(
                partners={
                    'm': getattr(p, f'm_partners_{sfx}'),
                    'f': getattr(p, f'f_partners_{sfx}'),
                },
                mixing=getattr(p, f'mixing_{sfx}'),
                layer_probs=dict(
                    bins=lp[0, :],
                    f=ss.prob(lp[1, :], annual),
                    m=ss.prob(lp[2, :], annual),
                ),
                cross_layer=cross_layer_by_sex,
                duration=getattr(p, f'dur_pship_{sfx}'),
                acts=getattr(p, f'acts_{sfx}'),
                age_act_pars=getattr(p, f'age_act_pars_{sfx}'),
            )

    # ------------------------------------------------------------------ #
    # Public per-layer accessors (used by tests / diagnostics)             #
    # ------------------------------------------------------------------ #

    def edges_for_layer(self, lkey):
        """Boolean mask into ``self.edges`` selecting edges in layer ``lkey``."""
        if lkey not in self._layer_idx:
            raise KeyError(f'Unknown layer {lkey!r}; known: {list(self.layers)}')
        return np.asarray(self.edges.layer_id) == self._layer_idx[lkey]

    def n_pairs_in_layer(self, lkey):
        """Active pair count in layer ``lkey``."""
        return int(self.edges_for_layer(lkey).sum())

    # ------------------------------------------------------------------ #
    # Lifecycle hooks                                                      #
    # ------------------------------------------------------------------ #

    def init_post(self):
        super().init_post()
        self.set_network_states()
        # Pre-form one batch so ti=0 transmission isn't against an empty graph.
        for lkey in self.layers:
            self._add_pairs_for_layer(lkey)

    def set_network_states(self):
        """Sample ``debut``, ``participant``, and per-layer ``partners_target``
        for any alive agent without initialized state (``participant=False``).

        Runs once at init for the starting population and once per step to
        handle newly-added agents (births, AgeMigration immigrants).
        """
        if not self.layers:
            return
        unset = (~self.participant).uids
        if not len(unset):
            return
        people = self.sim.people
        is_female = people.female[unset]
        f_uids = unset[is_female]
        m_uids = unset[~is_female]

        # +1 shift: a participant always wants >=1 partner, so lam governs only
        # the tail of additional concurrent partners.
        for lkey in self.layers:
            lpars = self._layer_pars[lkey]
            partners = lpars.get('partners') if lpars else None
            if partners is None:
                continue
            arr = getattr(self, f'partners_target_{lkey}')
            arr[f_uids] = partners['f'].rvs(f_uids) + 1
            arr[m_uids] = partners['m'].rvs(m_uids) + 1

        # Single shared debut sample per agent (across layers).
        self.debut[f_uids] = self._debut['f'].rvs(f_uids)
        self.debut[m_uids] = self._debut['m'].rvs(m_uids)

        self.participant[unset] = True

    def step(self):
        """Dissolve all pairs (single ``end_pairs`` on the combined edges
        table), then form new pairs per layer in sequence.
        """
        self.end_pairs()
        self.set_network_states()
        for lkey in self.layers:
            self._add_pairs_for_layer(lkey)

    # ------------------------------------------------------------------ #
    # Per-layer helpers                                                    #
    # ------------------------------------------------------------------ #

    def _own_n_partners_in_layer(self, lkey):
        """``(uids, counts)`` for agents with at least one edge in layer ``lkey``."""
        mask = self.edges_for_layer(lkey)
        if not mask.any():
            return ss.uids(), np.array([], dtype=int)
        p1 = np.asarray(self.edges.p1)[mask]
        p2 = np.asarray(self.edges.p2)[mask]
        counts = np.bincount(np.concatenate([p1, p2]))
        partnered = ss.uids(np.flatnonzero(counts))
        return partnered, counts[partnered]

    def _other_layer_partner_uids(self, lkey):
        """ss.uids of agents partnered in any layer OTHER than ``lkey``.

        Called after ``end_pairs`` so cross-layer eligibility doesn't see
        dissolved pairs.
        """
        mask = ~self.edges_for_layer(lkey)
        if not mask.any():
            return ss.uids()
        p1 = np.asarray(self.edges.p1)[mask]
        p2 = np.asarray(self.edges.p2)[mask]
        return ss.uids(np.flatnonzero(np.bincount(np.concatenate([p1, p2]))))

    def _participation_filter(self, inds, age, layer_probs, bins, dist):
        """Apply age-bin Bernoulli participation filter using ``dist`` (a
        per-layer CRN-safe ``ss.bernoulli``).
        """
        if not len(inds):
            return np.array([], dtype=int)
        dist.set(p=np.asarray(layer_probs, dtype=float)[np.digitize(age[inds], bins=bins) - 1])
        return dist.filter(inds)

    def _add_pairs_for_layer(self, lkey):
        """Form new partnerships in layer ``lkey`` for one timestep.

        Females are placed in ``p1``, males in ``p2``.

        Mixing orientation: the bin loop below runs over *female* age bins, so
        ``mixing[:, ab + 1]`` selects the column for female bin ``ab`` (column
        0 holds row labels) and then indexes it by *male* age bin. Rows are
        therefore the male age band and columns 1..N the female age band --
        inherited from HPVsim v2's ``population.py`` and the orientation every
        existing calibration and country parameter set was fitted against.
        """
        lpars = self._layer_pars[lkey]
        # Layers with no pars (test fixtures) form nothing.
        if not lpars or lpars.get('partners') is None or lpars.get('layer_probs') is None:
            return

        people = self.sim.people
        target = getattr(self, f'partners_target_{lkey}')
        dists = self._dists[lkey]
        dt = self.t.dt
        dt_yr = self.t.dt_year

        # Eligibility: alive, past debut, participant, wants partners, not saturated.
        eligible = (self.active(people) & (target > 0)).asnew()
        own_uids, own_counts = self._own_n_partners_in_layer(lkey)
        if len(own_uids):
            saturated = own_uids[own_counts >= target[own_uids]]
            eligible[saturated] = False

        # Agents partnered in another layer stay eligible only if they pass the
        # cross_layer Bernoulli. cross_layer is annual; .to_prob(dt) rescales it.
        other_uids = self._other_layer_partner_uids(lkey)
        if len(other_uids):
            other_is_female = people.female[other_uids]
            other_f = other_uids[other_is_female]
            other_m = other_uids[~other_is_female]
            f_cross_p = lpars['cross_layer']['f'].to_prob(dt)
            m_cross_p = lpars['cross_layer']['m'].to_prob(dt)
            dists['cross_f'].set(p=f_cross_p)
            dists['cross_m'].set(p=m_cross_p)
            f_winners = dists['cross_f'].filter(other_f)
            m_winners = dists['cross_m'].filter(other_m)
            cross_winners = ss.uids(np.concatenate([f_winners, m_winners]))
            still_eligible = eligible[cross_winners]
            eligible[other_uids] = False
            eligible[cross_winners] = still_eligible

        # Split eligible by sex.
        elig_uids = eligible.uids
        elig_is_female = people.female[elig_uids]
        f_eligible_uids = elig_uids[elig_is_female]
        m_eligible_uids = elig_uids[~elig_is_female]

        # Bin participants by age.
        bins = lpars['layer_probs']['bins']
        f_part_p = lpars['layer_probs']['f'].to_prob(dt)
        m_part_p = lpars['layer_probs']['m'].to_prob(dt)
        age = people.age
        m_participants = ss.uids(self._participation_filter(
            m_eligible_uids, age, m_part_p, bins, dists['participate'],
        ))
        if len(m_participants) == 0:
            return  # no males to pair in this layer this step

        age_bins_m = np.digitize(age[m_participants], bins=bins) - 1
        f_cl = ss.uids(self._participation_filter(
            f_eligible_uids, age, f_part_p, bins, dists['participate'],
        ))

        # Tracks males already paired during this step's bin loop.
        paired_m = ss.BoolArr(people=people)
        f_arr = np.array([], dtype=int)
        m_arr = np.array([], dtype=int)

        if len(f_cl) > 0:
            age_bins_f = np.digitize(age[f_cl], bins=bins) - 1
            bin_range_f, males_needed = np.unique(age_bins_f, return_counts=True)
            n_bins = len(bin_range_f)
            if n_bins > 1:
                dists['bin_order'].set(a=np.arange(n_bins))
                bin_order = dists['bin_order'].rvs(n_bins)
            else:
                bin_order = np.arange(n_bins)

            for ab, nm in zip(bin_range_f[bin_order], males_needed[bin_order]):
                male_dist = lpars['mixing'][:, ab + 1]
                available_m = (~paired_m[m_participants]).astype(float)
                this_weighting = available_m * male_dist[age_bins_m]
                if this_weighting.sum() <= 0:
                    continue
                males_nonzero = this_weighting.nonzero()[0]
                this_weighting_nonzero = this_weighting[males_nonzero]
                f_inds = f_cl[age_bins_f == ab]
                if nm > len(this_weighting_nonzero):
                    # Not enough males: drop a CRN-safe random subset of females.
                    dists['f_select'].set(a=f_inds)
                    f_selected = dists['f_select'].rvs(len(this_weighting_nonzero))
                    nm = f_selected.size
                else:
                    f_selected = f_inds
                # Weighted sampling without replacement: the nm largest of log(u)/w, in random order.
                m_candidates = m_participants[males_nonzero]
                keys = np.log(dists['choose_m'].rvs(m_candidates)) / this_weighting_nonzero
                top = np.argpartition(keys, -nm)[-nm:]
                m_selected = m_candidates[top[np.argsort(keys[top])]]
                paired_m[ss.uids(m_selected)] = True
                m_arr = np.concatenate((m_arr, m_selected))
                f_arr = np.concatenate((f_arr, f_selected))

        n_new = len(f_arr)
        if n_new == 0:
            return
        f_uids = ss.uids(f_arr.astype(int))
        m_uids = ss.uids(m_arr.astype(int))
        # Duration is sampled in years; end_pairs decrements edges.dur by 1 per
        # step, so convert here (dist-level scaling would inflate variance).
        dur_years = lpars['duration'].rvs(f_uids)
        dur = dur_years / dt_yr
        # Acts are per-year until the *dt_yr below. age_act_pars is optional.
        raw_acts = lpars['acts'].rvs(f_uids)
        age_pars = lpars.get('age_act_pars')
        if age_pars is not None:
            age_f = people.age[f_uids]
            age_m = people.age[m_uids]
            debut_f = self.debut[f_uids]
            debut_m = self.debut[m_uids]
            raw_acts = _age_scale_acts(
                raw_acts, age_pars, age_f, age_m, debut_f, debut_m
            )
        acts = raw_acts * dt_yr
        weight = np.ones(n_new)
        start_ti = np.full(n_new, float(self.t.ti))
        layer_id = np.full(n_new, self._layer_idx[lkey], dtype=int)
        self.append(
            p1=f_uids,
            p2=m_uids,
            weight=weight,
            dur=dur,
            acts=acts,
            start_ti=start_ti,
            layer_id=layer_id,
        )
        return n_new