"""Per-genotype HPV disease module.

Scope note: HPVsim only models cervical cancer outcomes. HPV is also
associated with anal, oropharyngeal, penile, vaginal, and vulvar cancers
(the first three of which can occur in males); those are out of scope here.

Models the natural-history pipeline as a Starsim Infection:

    susceptible -> precin -> (clear | CIN -> (clear | cancerous -> death))

Females are eligible for the full progression; males clear from precin without
entering CIN/cancer. Clearance grants partial same-genotype immunity: per-agent
beta samples accumulate as a running max into ``nab_imm`` (humoral) and
``cell_imm`` (cell-mediated). Vaccine-conferred immunity is stored separately
in ``vax_imm`` and does NOT flow through the cross-immunity matrix — the
CSV's per-genotype ``rel_imm`` is the complete vaccine cross-protection
profile. The ``CrossImmunity`` connector reads ``nab_imm`` / ``cell_imm``
each step, matrix-multiplies to derive cross-genotype ``rel_sus`` / ``sev_imm``,
then combines with ``vax_imm`` via independent-protection paths.

Multi-genotype runs instantiate one HPV per genotype, all sharing the People
and going through the same Connector path; a 1-genotype run uses a 1×1
identity matrix on the Connector.
"""

import numpy as np
import sciris as sc
import starsim as ss

from . import misc
from .network import SexualNetwork, init_network_states, is_mf_network
from .parameters import genotype_aliases, get_genotype_pars
from .seeding import _make_init_prev_fn
from .utils import compute_severity


_KNOWN_GENOTYPES = ('hpv16', 'hpv18', 'hi5', 'ohr')

# Per-agent Arrs that must not be cloned (identity, not biology).
_NO_CLONE_STATES = {'uid', 'slot'}

# Lifecycle states reset after cloning, mapped to fresh-agent defaults.
_RESET_ON_CLONE = {'ti_dead': np.nan, 'ti_removed': np.nan, 'alive': True}


def _clone_agents(sim, src_uids, new_uids):
    """Copy every per-agent Arr from src_uids to new_uids.

    starsim registers every module's per-agent states into ``people.states``
    under combined names, so the first loop over ``ppl.states`` already clones
    ALL per-agent state (People, network, demographics, disease, connector) —
    except the identity keys in ``_NO_CLONE_STATES``. The second loop over
    disease + connector ``state_list`` is therefore a redundant belt-and-
    suspenders re-copy (idempotent — same source values written twice); it is
    kept so the clone stays correct even if a starsim version stops flattening
    module states into ``people.states``. Cloning network/demographics state is
    harmless: fine agents are excluded from those subsystems, so those values
    are inert.

    Lifecycle states in ``_RESET_ON_CLONE`` (``ti_dead``/``ti_removed``/``alive``)
    are then reset to fresh-agent defaults so a clone never inherits its source's
    death/removal schedule. This is centralized here (rather than in the caller)
    so every caller of ``_clone_agents`` is correct without a separate reset step.

    src_uids and new_uids must align element-wise and be equal length.
    """
    ppl = sim.people
    for key, arr in ppl.states.items():
        if key in _NO_CLONE_STATES:
            continue
        arr[new_uids] = arr[src_uids]
    for mod in list(sim.diseases.values()) + list(sim.connectors.values()):
        for st in mod.state_list:
            st[new_uids] = st[src_uids]
    for name, val in _RESET_ON_CLONE.items():
        if name in ppl.states:
            ppl.states[name][new_uids] = val
    return


def _exclude_from_networks(sim, uids):
    """Keep agents (multiscale fine agents) out of every network's partnerships, whatever the network.

    ``hpv.SexualNetwork`` excludes them itself (see ``SexualNetwork.active()``). Other networks with a ``debut``
    state (``ss.SexualNet``, STIsim's networks) only partner agents past it, so a debut that is never reached
    excludes them; their states are drawn first if needed, so drawing them later does not overwrite it. A
    network without a ``debut`` state is not affected.
    """
    for net in sim.networks.values():
        if isinstance(net, SexualNetwork) or not isinstance(getattr(net, 'debut', None), ss.Arr):
            continue
        init_network_states(net)
        net.debut[uids] = np.inf
    return


def _clip_beta(f2m, m2f, genotype='?'):
    """Clip HPV per-act transmission probabilities to [0, 1].

    Guards against ``gpars.beta * rel_beta * transm2f`` exceeding 1: the
    network's per-act calc ``1 - (1 - p) ** acts`` silently produces NaN
    for p > 1, so the sim would run to completion with garbage
    prevalence rather than erroring. Warn on clip so unusual parameter
    combinations that hit this cap are visible. With defaults
    (``transm2f=2.0``, ``beta=0.25``) no clip triggers; it fires when
    users pin transm2f higher, set ``rel_beta > 1``, or pass a very
    high per-genotype beta.
    """
    if f2m > 1.0 or m2f > 1.0:
        import warnings
        warnings.warn(
            f'HPV[{genotype}] beta clipped to [0, 1]: '
            f'raw f2m={f2m:.4f}, m2f={m2f:.4f} '
            f'-> clipped f2m={min(f2m, 1.0):.4f}, m2f={min(m2f, 1.0):.4f}. '
            f'(transm2f amplifies m2f; verify transm2f, rel_beta, and '
            f'top-level beta scalar are consistent with per-act probs ≤ 1.)',
            RuntimeWarning, stacklevel=2,
        )
    return [min(1.0, f2m), min(1.0, m2f)]


def _age_risk_ramp(ages, age_risk):
    """Age-dependent multiplier on dur_cin.

    Returns 1 below ``age_risk['age']``, ``age_risk['risk']`` at/above
    ``age_risk['age_end']``, and a linear interpolation in between. The
    ramp replaces the previous hard step at ``age_risk['age']``, which
    produced a visible artifact in the model's age-at-cancer distribution
    (two modes on either side of the step).
    """
    start = age_risk['age']
    end = age_risk['age_end']
    risk = age_risk['risk']
    frac = np.clip((np.asarray(ages) - start) / (end - start), 0.0, 1.0)
    return 1.0 + (risk - 1.0) * frac


def _normalize_genotype(key):
    """Resolve aliases (16 -> 'hpv16', 'hi5' -> 'hi5') to canonical keys."""
    s = str(key).lower().strip()
    for canonical, aliases in genotype_aliases.items():
        if s == canonical or s in aliases:
            return canonical
    raise ValueError(
        f'Unknown genotype {key!r}; valid: {list(genotype_aliases)}'
    )


class HPV(ss.AgentDisease):
    """Per-genotype HPV disease module.

    The ``genotype`` attribute identifies which strain this instance models.
    The CrossImmunity connector reads each registered HPV's nab_imm/cell_imm
    (clearance-conferred) each step, matrix-multiplies to derive per-target
    rel_sus/sev_imm, then combines with vax_imm (vaccine-conferred, per-target
    direct) via independent-protection paths. Vaccine immunity does NOT flow
    through the cross-immunity matrix.
    """

    def __init__(self, genotype='hpv16', pars=None, **kwargs):
        if genotype not in _KNOWN_GENOTYPES:
            raise ValueError(
                f'genotype must be one of {list(_KNOWN_GENOTYPES)}; got {genotype!r}.'
            )
        self.genotype = genotype
        if 'name' not in kwargs:
            kwargs['name'] = genotype
        super().__init__()
        # Natural-history defaults come from GenotypePars.
        gpars = get_genotype_pars(genotype)
        self.define_pars(
            init_prev=ss.bernoulli(p=_make_init_prev_fn(genotype)),
            # Scalar beta; route_betas() expands it. A dict bypasses expansion.
            beta=gpars.beta,
            dur_precin=gpars.dur_precin,
            dur_cin=gpars.dur_cin,
            dur_cancer=gpars.dur_cancer,
            dur_inf_male=gpars.dur_inf_male,
            cin_fn=gpars.cin_fn,
            cancer_fn=gpars.cancer_fn,
            imm_init=gpars.imm_init,
            cell_imm_init=gpars.cell_imm_init,
            age_risk=gpars.age_risk,
            # Per-genotype beta scaler, transmission asymmetry, serology prob.
            rel_beta=gpars.rel_beta,
            transf2m=gpars.transf2m,
            transm2f=gpars.transm2f,
            sero_prob=gpars.sero_prob,
            # Agents each cancer-capable agent represents; >1 grows fine agents
            # at scale 1/ms_agent_ratio, 1 is a bit-identical no-op.
            ms_agent_ratio=1,
            # Probability a clearing female enters latency instead of clearing.
            hpv_control_prob=0.0,
            # Reactivation hazard for latents; only active when hpv_control_prob>0.
            hpv_reactivation=ss.probperyear(0.025),
            dur_undetected=ss.lognormal(mean=ss.years(1), std=ss.years(1)),
        )
        self.update_pars(pars=pars, **kwargs)
        self.pars.ms_agent_ratio = int(self.pars.ms_agent_ratio)

        # A duration without ss.years() is read in timesteps, not years.
        self._validate_duration_units()
        # ss.AgentDisease already provides susceptible/infected/rel_sus/rel_trans/ti_infected.
        self.define_states(
            ss.FloatArr('ti_clearance', label='Time of natural clearance'),
            # Set on first infection only; ti_infected is overwritten on reinfection.
            ss.FloatArr('ti_first_infection', label='Time of first infection'),
            ss.BoolState('precin', label='Precancerous infection'),
            ss.BoolState('cin', label='Cervical intraepithelial neoplasia'),
            ss.BoolState('cancerous', label='Invasive cancer'),
            # Subset of cancerous: cancer onset has fired but detection has not.
            # Flipped True at cin -> cancerous, False when ti >= ti_cancer_detection.
            ss.BoolState('undetected_cancerous', label='Undetected invasive cancer'),
            ss.BoolState('latent', label='Latent infection'),
            # Set in set_prognoses, cleared by step_state once ti_latent is stamped.
            # BoolArr, not BoolState: an internal scheduling flag, so it must not
            # auto-generate a public n_to_latent result (which would also be
            # summed into all_hpv, where it is meaningless).
            ss.BoolArr('to_latent', label='Pending transition into latency'),
            ss.FloatArr('ti_latent', label='Time latency began'),
            ss.FloatArr('ti_reactivation', label='Time of reactivation from latency'),
            ss.FloatArr('ti_cin', label='Time of CIN onset'),
            ss.FloatArr('ti_cancerous', label='Time of invasive cancer onset'),
            ss.FloatArr('ti_cancer_detection', label='Time of cancer detection'),
            ss.FloatArr('ti_dead_cancer', label='Time of cancer-caused death'),
            # Running max over clearances; shortens future dur_precin by (1 - sev_imm).
            ss.FloatArr('sev_imm', label='Severity immunity', default=0.0),
            # Per-source: immunity conferred by clearing this genotype, which
            # CrossImmunity matrix-multiplies into per-target rel_sus/sev_imm.
            ss.FloatArr('nab_imm', label='Humoral immunity (clearance-conferred, source genotype)', default=0.0),
            ss.FloatArr('cell_imm', label='Cell-mediated immunity (source genotype)', default=0.0),
            # Per-target: protection against this genotype, applied directly in
            # CrossImmunity.step() and never through the cross-immunity matrix.
            ss.FloatArr('vax_imm', label='Vaccine-conferred immunity (against this/target genotype)', default=0.0),
            ss.FloatArr('txvx_sev_imm', label='Therapeutic-conferred severity immunity (against this/target genotype)', default=0.0),
        )
        # p is overwritten via .set(p=...) at each use site.
        self._cin_bern = ss.bernoulli(p=0.5)
        self._cancer_bern = ss.bernoulli(p=0.5)
        self._sero_bern = ss.bernoulli(p=0.5)
        # One rounding dist per ti_<event> so the round-up draws stay independent.
        self._round_clear_precin_bern = ss.bernoulli(p=0.5)
        self._round_cin_bern = ss.bernoulli(p=0.5)
        self._round_clear_cin_bern = ss.bernoulli(p=0.5)
        self._round_cancer_bern = ss.bernoulli(p=0.5)
        self._round_detection_bern = ss.bernoulli(p=0.5)
        self._round_dead_bern = ss.bernoulli(p=0.5)
        # Latency entry roll and reactivation hazard get their own streams.
        self._latent_bern = ss.bernoulli(p=0.5)
        self._reactivation_bern = ss.bernoulli(p=0.5)
        # Separate RNG streams so growing fine agents doesn't perturb real agents' draws.
        # Copies of the live dur_precin/dur_cin, made in init_pre() and kept in
        # sync at each use, see _sync_extra_durs().
        self._extra_dur_precin = None
        self._extra_dur_cin = None
        self._extra_cin_unif = ss.random()
        self._extra_cancer_unif = ss.random()
        return

    def init_pre(self, sim):
        # Same type and pars as the live dists (whatever they are by now), own RNG streams
        self._extra_dur_precin = sc.dcp(self.pars.dur_precin)
        self._extra_dur_cin = sc.dcp(self.pars.dur_cin)
        super().init_pre(sim)
        return

    def _sync_extra_durs(self):
        """Copy the live dur_precin/dur_cin pars onto the extra-trajectory dists."""
        for extra, live in ((self._extra_dur_precin, self.pars.dur_precin),
                            (self._extra_dur_cin, self.pars.dur_cin)):
            if type(extra) is not type(live):
                errormsg = f'{self.name}: the type of dur_precin/dur_cin cannot change after initialization ({type(extra).__name__} to {type(live).__name__}); use .set() to change its parameters'
                raise TypeError(errormsg)
            extra.set(**live.pars)
        return

    def _validate_duration_units(self):
        """Raise if a duration par lost its time units.

        Duration distributions must carry ``ss.years`` (an ``ss.Duration``): starsim
        converts duration TimePars to timesteps by dividing by ``dt``, so a
        unit-less value (e.g. ``ss.lognormal(mean=3, std=9)``) is treated as
        timesteps and, at ``dt<1``, makes the infectious period ~``1/dt`` too
        short — the epidemic silently collapses. Only the public module duration
        pars are checked (the private ``_extra_dur_*`` dists are copies of them).
        """
        for key in ('dur_precin', 'dur_cin', 'dur_cancer', 'dur_undetected',
                    'dur_inf_male'):
            dist = self.pars.get(key, None)
            if dist is None or isinstance(dist, ss.Duration):
                continue  # a bare ss.Duration constant is fine
            if isinstance(dist, ss.Dist):
                vals = list(getattr(dist, 'pars', {}).values())
                has_dur = any(isinstance(v, ss.Duration) for v in vals)
                has_plain = any(isinstance(v, (int, float)) and not isinstance(v, bool)
                                for v in vals)
                bad = has_plain and not has_dur
            else:
                # A plain scalar (not a Dist, not an ss.Duration) is unit-less too.
                bad = isinstance(dist, (int, float)) and not isinstance(dist, bool)
            if bad:
                raise ValueError(
                    f"HPV genotype {self.genotype!r}: duration parameter {key!r} "
                    f"was given without time units. A unit-less duration is read "
                    f"in timesteps, not years, so at dt<1 the infectious period is "
                    f"~1/dt too short and the epidemic silently collapses. Wrap the "
                    f"magnitude in ss.years(...), e.g. "
                    f"ss.lognormal(mean=ss.years(3), std=ss.years(9))."
                )
        return

    def init_post(self):
        # rel_sev must be sampled before super() seeds init_prev, which reads it.
        cross = self._cross_immunity_connector()
        if cross is not None:
            cross.ensure_rel_sev(self.sim.people.alive.uids)
        super().init_post()
        return

    def _cross_immunity_connector(self):
        """Locate the CrossImmunity connector on the sim, if any.

        Returns None if no CrossImmunity is registered (single-genotype
        sims without cross-immunity get a 1x1 identity connector by
        default, but defensive against future configurations that disable
        it). When None, rel_sev stays at its default 1.0.
        """
        # Avoid circular import at module load.
        from .cross_genotype import CrossImmunity
        for c in self.sim.connectors.values():
            if isinstance(c, CrossImmunity):
                return c
        return None

    def route_betas(self):
        """Expand a scalar pars.beta via rel_beta/transf2m/transm2f. An explicit dict pars.beta is passed
        through unchanged.

        The scalar is routed to every network between men and women (see ``is_mf_network``) by the sex of
        each partner, so it does not matter which partner is ``p1``. Mother-to-child networks get 0. Any other
        network (e.g. ``ss.RandomNet``, or one between men) raises: give beta as a dict by network instead.

        A bare (unattached) module has no self.sim to validate networks against, so skip super() and
        expand/pass-through directly."""
        beta = self.pars.beta
        if self.sim is None:
            if sc.isnumber(beta):
                base = beta * self.pars.rel_beta
                return {'sexualnetwork': _clip_beta(
                    base * self.pars.transf2m, base * self.pars.transm2f, self.genotype,
                )}
            return dict(beta)
        if not sc.isnumber(beta):
            return super().route_betas()
        base = beta * self.pars.rel_beta
        f2m, m2f = _clip_beta(base * self.pars.transf2m, base * self.pars.transm2f, self.genotype)
        betas = {}
        for name, net in self.sim.networks.items():
            if isinstance(net, SexualNetwork):
                betas[name] = [f2m, m2f] # Women are p1
            elif is_mf_network(net):
                betas[name] = ss.peract(m2f=m2f, f2m=f2m) # Resolved by the sex of each partner
            elif getattr(net, 'one_way', False):
                betas[name] = 0.0
            else:
                errormsg = (f'HPV[{self.genotype}] has a scalar beta, which is routed only to networks between men and women, '
                            f'but network "{name}" ({type(net).__name__}) is not one; give beta as a dict by network, '
                            f'e.g. beta={{"{name}": 0.0, ...}}')
                raise ValueError(errormsg)
        return self.engine.code_betas(betas)

    def _hiv_effects(self):
        """HIV's effects on HPV (``hpv.HIVEffects``) in the sim, if any (None when no HIV)."""
        return misc.hiv_effects(self.sim)

    def init_results(self):
        """Per-step Results emitted from ``step_state``.

        ``new_cancers`` / ``new_undetected_cancers`` / ``new_cancer_deaths``
        are realized-event counters (undetected -> detected, cin -> cancerous,
        and cancerous -> dead respectively). ``cum_*`` are populated as
        cumulative sums in ``finalize_results``. ``sum_age_at_*`` are per-step
        accumulators; mean age = ``sum / count``. Starsim counts each state
        (e.g. ``cin``), weighted by each agent's ``scale`` (multiscale agents).
        """
        super().init_results()
        self.define_results(
            ss.Result('new_cancers', dtype=float, scale=True,
                      label='New detected cancers'),
            ss.Result('new_undetected_cancers', dtype=float, scale=True,
                      label='New cancer onsets (pre-detection)'),
            ss.Result('new_cancer_deaths', dtype=float, scale=True,
                      label='New cancer deaths'),
            ss.Result('cum_cancers', dtype=float, scale=True,
                      label='Cumulative cancers'),
            ss.Result('cum_cancer_deaths', dtype=float, scale=True,
                      label='Cumulative cancer deaths'),
            ss.Result('sum_age_at_cancer', dtype=float, scale=True, kind='flow',
                      label='Sum of ages at cancer onset'),
            ss.Result('sum_age_at_cancer_death', dtype=float, scale=True, kind='flow',
                      label='Sum of ages at cancer death'),
            ss.Result('new_reactivations', dtype=float, scale=True,
                      label='New reactivations from latency'),
        )
        return

    def finalize_results(self):
        super().finalize_results()
        res = self.results
        res.cum_cancers[:] = np.cumsum(res.new_cancers)
        res.cum_cancer_deaths[:] = np.cumsum(res.new_cancer_deaths)
        return

    @staticmethod
    def _randround(values, uids, dist):
        """CRN-safe stochastic round to the nearest integer.

        Equivalent to ``sc.randround(values)`` semantically (floor + a
        Bernoulli draw on the fractional part), but routes the random draw
        through a per-decision ``ss.bernoulli`` so each agent gets a
        deterministic, per-uid draw under CRN. ``dist`` must be a dedicated
        Bernoulli created in ``__init__`` and used only at this call site.
        ``values`` and ``uids`` must align element-wise.

        Defensively clamps ``values`` to >= 0 before computing the fractional
        Bernoulli probability — a negative ``frac`` would crash the Bernoulli.
        """
        if len(uids) == 0:
            return np.zeros(0, dtype=int)
        values = np.maximum(values, 0.0)
        floor = np.floor(values)
        frac = values - floor
        dist.set(p=frac)
        bumps = dist.rvs(uids)
        return (floor + bumps).astype(int)

    def _roll_latency(self, female_uids):
        """Roll hpv_control_prob for female agents about to clear.

        Called from both clearance-scheduling branches in set_prognoses (precin-
        only clearance, and post-CIN clearance) so the roll applies to any
        clearance event, matching v2.2.6 semantics. Agents who hit are flagged
        to_latent=True; step_state redirects their scheduled clearance into
        latency instead of susceptibility. No-op when hpv_control_prob==0 (the
        default), keeping the feature a true no-op unless calibrated on.
        """
        if len(female_uids) == 0 or self.pars.hpv_control_prob == 0:
            return
        p = np.full(len(female_uids), self.pars.hpv_control_prob)
        self._latent_bern.set(p=p)
        latent_uids = self._latent_bern.filter(female_uids)
        if len(latent_uids):
            self.to_latent[latent_uids] = True

    def set_prognoses(self, uids, sources=None):
        """Sample full natural-history trajectory for newly-infected agents.

          - dur_precin sampled for everyone; males then clear after
            dur_inf_male without entering CIN/cancer.
          - For females, P(CIN) = compute_severity(dur_precin, cin_fn).
            Non-CIN agents clear after dur_precin.
          - For CIN agents, P(cancer) = compute_severity(dur_cin, cancer_fn).
            Non-cancer agents clear after dur_precin + dur_cin.
          - Cancer agents get ti_cancerous and ti_dead_cancer scheduled; the
            CIN -> cancerous transition and request_death fire from step_state.

        Initial seeding (``init_post -> infect``) flows through here too, so
        init_prev-seeded agents get ti_first_infection set (at ti=-1, the step before the first).
        """
        super().set_prognoses(uids, sources) # Infected, no longer susceptible, and ti_infected

        first_uids = uids[self.ti_first_infection.isnan[uids]]
        self.ti_first_infection[first_uids] = self.ti
        self.precin[uids] = True

        # Clear stale schedules from a prior infection. ti_reactivation is a
        # per-latency-cycle event timestamp; clearing it on re-infection keeps
        # the (ti_reactivation - ti_latent) duration bound to the current cycle
        # rather than carrying a stale value from a prior cycle.
        self.ti_clearance[uids] = np.nan
        self.ti_cin[uids] = np.nan
        self.ti_cancerous[uids] = np.nan
        self.ti_cancer_detection[uids] = np.nan
        self.ti_dead_cancer[uids] = np.nan
        self.ti_reactivation[uids] = np.nan
        self.undetected_cancerous[uids] = False
        self.to_latent[uids] = False
        self.latent[uids] = False

        rel_sev_uids = self._current_rel_sev(uids, ensure_cross=True)
        sev_imm_uids = self.sev_imm[uids]
        self._draw_full_trajectory(uids, rel_sev_uids, sev_imm_uids, ti=self.ti+1, grow_fine=True) # Infected at the end of this step, so the course starts at the next (as ss.AgentDisease schedules)

    def _current_rel_sev(self, uids, *, ensure_cross):
        """Combined severity multiplier (cross-genotype * HIV) for uids at the
        current step. ``ensure_cross=True`` samples CrossImmunity.rel_sev on
        first touch; refresh paths pass False because the agent is already
        infected and has a cross-genotype rel_sev drawn."""
        cross = self._cross_immunity_connector()
        if cross is not None:
            if ensure_cross:
                cross.ensure_rel_sev(uids)
            rel_sev_uids = cross.rel_sev[uids]
        else:
            rel_sev_uids = np.ones(len(uids), dtype=float)
        # HIV co-infection scales progression severity (gated no-op when no HIV).
        hivc = self._hiv_effects()
        if hivc is not None:
            rel_sev_uids = rel_sev_uids * hivc.hiv_rel_sev[uids]
        return rel_sev_uids

    def _draw_full_trajectory(self, uids, rel_sev_uids, sev_imm_uids, *, ti, grow_fine):
        """Draw dur_precin, p(CIN), dur_cin, p(cancer) and stamp the ti_*
        timestamps for ``uids``. Precondition: callers have cleared
        ti_clearance/ti_cin/ti_cancerous/ti_cancer_detection/ti_dead_cancer
        and reset undetected_cancerous/to_latent for ``uids``.

        ``grow_fine`` toggles multiscale fine-agent amplification at CIN
        onset. ``refresh_prognoses`` passes False: the base agent already
        exists in the population, and growing new fine clones on every
        refresh would double-count the trajectory under multiscale. ``ti`` is
        the step the course starts from.
        """
        p = self.pars
        female_all = self.sim.people.female[uids]

        # 1. Precin durations: females get sample * (1 - sev_imm), males get
        #    dur_inf_male with no immunity reduction. rel_sev applies separately.
        dur_precin = p.dur_precin.rvs(uids) * (1.0 - sev_imm_uids)
        if (~female_all).any():
            male_uids = uids[~female_all]
            dur_inf_male = p.dur_inf_male.rvs(male_uids)
            dur_precin[~female_all] = dur_inf_male

        # 2. P(CIN) per female. Dists return timesteps; cin_fn expects years.
        dt_yr = self.t.dt_year
        p_cin = compute_severity(dur_precin * dt_yr,
                                   rel_sev=rel_sev_uids, pars=p.cin_fn)
        self._cin_bern.set(p=p_cin)
        cin_draw = self._cin_bern.rvs(uids)
        cin_mask = cin_draw & female_all
        cin_uids = uids[cin_mask]
        nocin_uids = uids[~cin_mask]

        # 3. Branch A: clearance from precin. Females get the CRN-safe stochastic
        #    round (_randround), males np.ceil (which biases them a dt late).
        nocin_dur = dur_precin[~cin_mask]
        nocin_female = female_all[~cin_mask]
        rounded_dur = np.empty(len(nocin_dur), dtype=int)
        if nocin_female.any():
            rounded_dur[nocin_female] = self._randround(
                nocin_dur[nocin_female],
                nocin_uids[nocin_female],
                self._round_clear_precin_bern,
            )
        if (~nocin_female).any():
            rounded_dur[~nocin_female] = np.ceil(
                nocin_dur[~nocin_female]
            ).astype(int)
        self.ti_clearance[nocin_uids] = ti + rounded_dur
        self._roll_latency(nocin_uids[nocin_female])

        if len(cin_uids) == 0:
            return

        # 4. Branch B: progression to CIN.
        self.ti_cin[cin_uids] = ti + self._randround(
            dur_precin[cin_mask], cin_uids, self._round_cin_bern,
        )
        dur_cin = p.dur_cin.rvs(cin_uids)
        # age_risk multiplier on dur_cin: smooth ramp from 1 at age_risk['age']
        # to age_risk['risk'] at age_risk['age_end']. Below age, multiplier=1;
        # above age_end, multiplier=risk. A hard step at 30 would carve the
        # cancer-age distribution into two visible modes at ~25 and ~30.
        ages_at_cin = self.sim.people.age[cin_uids]
        age_mod = _age_risk_ramp(ages_at_cin, p.age_risk)
        dur_cin = dur_cin * age_mod

        # 5. P(cancer) given dur_cin. sev_imm is not applied here, only rel_sev.
        rel_sev_cin = rel_sev_uids[cin_mask]
        p_cancer = compute_severity(dur_cin * dt_yr,
                                      rel_sev=rel_sev_cin, pars=p.cancer_fn)
        self._cancer_bern.set(p=p_cancer)
        cancer_draw = self._cancer_bern.rvs(cin_uids)
        cancer_uids = cin_uids[cancer_draw]
        nocancer_uids = cin_uids[~cancer_draw]

        # 5a. Clear after CIN (no cancer).
        self.ti_clearance[nocancer_uids] = (
            self.ti_cin[nocancer_uids] + self._randround(
                dur_cin[~cancer_draw], nocancer_uids, self._round_clear_cin_bern,
            )
        )
        self._roll_latency(nocancer_uids)  # already all-female (CIN branch is female-only)

        # 5b. Progression to cancer. Guard is local: step 6 must still run over
        #     all cin_uids even when no base agent drew cancer.
        if len(cancer_uids):
            self.ti_cancerous[cancer_uids] = (
                self.ti_cin[cancer_uids] + self._randround(
                    dur_cin[cancer_draw], cancer_uids, self._round_cancer_bern,
                )
            )
            # Detection lag from onset. At the default ss.constant(ss.years(0))
            # this rounds to 0 steps, so detection fires the same step as onset.
            dur_undetected = p.dur_undetected.rvs(cancer_uids)
            self.ti_cancer_detection[cancer_uids] = (
                self.ti_cancerous[cancer_uids] + self._randround(
                    dur_undetected, cancer_uids, self._round_detection_bern,
                )
            )
            dur_cancer = p.dur_cancer.rvs(cancer_uids)
            self.ti_dead_cancer[cancer_uids] = (
                self.ti_cancerous[cancer_uids] + self._randround(
                    dur_cancer, cancer_uids, self._round_dead_bern,
                )
            )

        if grow_fine:
            # Multiscale: grow real fine cancer agents.
            self._grow_fine_agents(cin_uids, cancer_uids, dur_cin, age_mod,
                                   rel_sev_cin, sev_imm_uids[cin_mask], dt_yr)

    def _draw_cin_outcome(self, uids, rel_sev_uids, cin_start_ti):
        """Re-draw dur_cin and p(cancer) for agents already in or scheduled
        for CIN. ``cin_start_ti`` is a per-agent anchor timestep: pass the
        existing ti_cin for precin agents whose CIN entry is still ahead;
        pass the current ti for agents already in CIN, treating remaining
        time as a fresh dur_cin clock from now. Multiscale fine agents are
        not grown here -- they already exist from the original infection.
        """
        if len(uids) == 0:
            return
        p = self.pars
        dt_yr = self.t.dt_year

        self.ti_clearance[uids] = np.nan
        self.ti_cancerous[uids] = np.nan
        self.ti_cancer_detection[uids] = np.nan
        self.ti_dead_cancer[uids] = np.nan
        self.undetected_cancerous[uids] = False
        self.to_latent[uids] = False

        dur_cin = p.dur_cin.rvs(uids)
        ages = self.sim.people.age[uids]
        age_mod = _age_risk_ramp(ages, p.age_risk)
        dur_cin = dur_cin * age_mod

        p_cancer = compute_severity(dur_cin * dt_yr,
                                      rel_sev=rel_sev_uids, pars=p.cancer_fn)
        self._cancer_bern.set(p=p_cancer)
        cancer_draw = self._cancer_bern.rvs(uids)
        cancer_uids = uids[cancer_draw]
        nocancer_uids = uids[~cancer_draw]
        anchor = np.asarray(cin_start_ti, dtype=np.int64)

        if len(nocancer_uids):
            rounded = self._randround(
                dur_cin[~cancer_draw], nocancer_uids, self._round_clear_cin_bern,
            )
            self.ti_clearance[nocancer_uids] = anchor[~cancer_draw] + rounded
            self._roll_latency(nocancer_uids)

        if len(cancer_uids):
            rounded = self._randround(
                dur_cin[cancer_draw], cancer_uids, self._round_cancer_bern,
            )
            self.ti_cancerous[cancer_uids] = anchor[cancer_draw] + rounded
            dur_undetected = p.dur_undetected.rvs(cancer_uids)
            self.ti_cancer_detection[cancer_uids] = (
                self.ti_cancerous[cancer_uids] + self._randround(
                    dur_undetected, cancer_uids, self._round_detection_bern,
                )
            )
            dur_cancer = p.dur_cancer.rvs(cancer_uids)
            self.ti_dead_cancer[cancer_uids] = (
                self.ti_cancerous[cancer_uids] + self._randround(
                    dur_cancer, cancer_uids, self._round_dead_bern,
                )
            )

    def refresh_prognoses(self, uids):
        """Re-draw the still-future portion of HPV trajectory for agents
        whose severity multiplier has changed since infection -- typically
        HIV seroconversion or CD4 crossing the lo/hi/upper strata. Preserves
        past events; skips agents whose cancer onset is already scheduled.

        Dispatches to three cases by current stage:
          - precin, no CIN scheduled: full re-draw from the current step.
          - precin, CIN scheduled in the future: re-draw dur_cin + p(cancer),
            keeping ti_cin where it is.
          - already in CIN: re-draw dur_cin + p(cancer) with a fresh clock
            from the current step (remaining time as a new dur_cin draw).
        Multiscale fine agents are not amplified on refresh.
        """
        if len(uids) == 0:
            return

        female = self.sim.people.female[uids]
        eligible = (
            female
            & self.infected[uids]
            & ~self.cancerous[uids]
            & self.ti_cancerous.isnan[uids]
        )
        uids = uids[eligible]
        if len(uids) == 0:
            return

        rel_sev_uids = self._current_rel_sev(uids, ensure_cross=False)
        sev_imm_uids = self.sev_imm[uids]
        ti = self.ti + 1 # The rest of the course starts at the next step, as a new infection's does (see set_prognoses())

        in_cin = self.cin[uids]
        cin_scheduled = (~self.ti_cin.isnan[uids]) & (~in_cin)
        precin_fresh = (~cin_scheduled) & (~in_cin)

        if precin_fresh.any():
            a = uids[precin_fresh]
            self.ti_clearance[a] = np.nan
            self.ti_cin[a] = np.nan
            self.ti_cancerous[a] = np.nan
            self.ti_cancer_detection[a] = np.nan
            self.ti_dead_cancer[a] = np.nan
            self.undetected_cancerous[a] = False
            self.to_latent[a] = False
            self._draw_full_trajectory(
                a, rel_sev_uids[precin_fresh], sev_imm_uids[precin_fresh],
                ti=ti, grow_fine=False,
            )

        if cin_scheduled.any():
            b = uids[cin_scheduled]
            self._draw_cin_outcome(b, rel_sev_uids[cin_scheduled],
                                    np.asarray(self.ti_cin[b]))

        if in_cin.any():
            c = uids[in_cin]
            self._draw_cin_outcome(c, rel_sev_uids[in_cin],
                                    np.full(len(c), ti))

    def _grow_fine_agents(self, cin_uids, cancer_uids, dur_cin, age_mod,
                          rel_sev_cin, sev_imm_cin, dt_yr):
        """Grow ratio-1 extra real fine cancer agents per CIN agent.

        The transforming base agents are shrunk to scale 1/ratio; for every CIN
        reacher, ratio-1 extra trajectories are drawn (age_risk-modified
        dur_cin; CIN-conditional rejection-sampled dur_precin), cancer is drawn
        for each extra, and one real fine agent is grown per extra-cancer
        success (full cross-genotype clone of the source, then this genotype's
        cancer-bound trajectory written). No-op at ms_agent_ratio<=1.

        Units: the extra-trajectory dists (``_extra_dur_precin``/``_extra_dur_cin``)
        are copies of the live dists, so like them ``.rvs`` returns STEPS; they
        are multiplied by ``dt_yr`` to give YEARS for ``compute_severity``.
        Scheduling via ``_randround`` needs STEPS, so durations are divided by
        ``dt_yr`` again. ``p.dur_cancer.rvs`` returns STEPS already, so it is
        passed to ``_randround`` unscaled (matches the base path in set_prognoses).

        RNG: the extra draws come from dedicated dists made in init_pre() —
        SEPARATE streams from the live natural-history dists, so growing fine
        agents never perturbs the real agents' draws (keeps ratio==1 bit-identical
        and incidence flat across ratios). Drawn by size (non-CRN).
        """
        ratio = int(self.pars.ms_agent_ratio)
        n = len(cin_uids)
        if ratio <= 1 or n == 0:
            return
        self._sync_extra_durs() # Pars may have changed since the last call
        p = self.pars
        ppl = self.sim.people
        ti = self.ti + 1 # The course starts at the next step, as in set_prognoses()
        cancer_scale = 1.0 / ratio

        # Shrink base agents that drew their own cancer.
        if len(cancer_uids):
            ppl.scale[cancer_uids] = cancer_scale

        m = ratio - 1
        size = (n, m)
        amod = age_mod[:, None]
        rel = rel_sev_cin[:, None] * np.ones(size)
        sevimm = sev_imm_cin[:, None] * np.ones(size)

        # age_risk-modified extra dur_cin (years).
        extra_dur_cin = self._extra_dur_cin.rvs(size) * dt_yr * amod
        # CIN-conditional (length-biased) extra dur_precin (years): rejection-sample.
        extra_dur_precin = self._extra_dur_precin.rvs(size) * dt_yr * (1.0 - sevimm)
        pending = np.ones(size, dtype=bool)
        for _ in range(64):
            if not pending.any():
                break
            cinp = compute_severity(extra_dur_precin, rel_sev=rel, pars=p.cin_fn)
            passed = (self._extra_cin_unif.rvs(size) < cinp) & pending
            pending &= ~passed
            if pending.any():
                redraw = self._extra_dur_precin.rvs(int(pending.sum())) \
                    * dt_yr * (1.0 - sevimm[pending])
                extra_dur_precin[pending] = redraw

        # CIN -> cancer for every extra (all are CIN now).
        pcanc = compute_severity(extra_dur_cin, rel_sev=rel, pars=p.cancer_fn)
        extra_cancer = self._extra_cancer_unif.rvs(size) < pcanc
        # Existing fine agents never spawn more fine agents (level0 guard).
        not_fine = ~ppl.fine[cin_uids]
        extra_cancer &= not_fine[:, None]
        counts = extra_cancer.sum(axis=1)
        n_new = int(counts.sum())
        if n_new == 0:
            return

        # Broadcast source uids per success and grow.
        src_uids = ss.uids(np.repeat(np.asarray(cin_uids), counts))
        new_dur_precin = extra_dur_precin[extra_cancer]   # years
        new_dur_cin = extra_dur_cin[extra_cancer]         # years
        new_uids = ppl.grow(n_new)

        # Full cross-genotype clone; _clone_agents also resets lifecycle states.
        _clone_agents(self.sim, src_uids, new_uids)

        # Fine-agent identity.
        ppl.fine[new_uids] = True
        ppl.scale[new_uids] = cancer_scale
        _exclude_from_networks(self.sim, new_uids)

        # This genotype's fresh cancer-bound trajectory (overwrites cloned).
        self.susceptible[new_uids] = False
        self.infected[new_uids] = True
        self.precin[new_uids] = True
        self.cin[new_uids] = False
        self.cancerous[new_uids] = False
        self.undetected_cancerous[new_uids] = False
        self.ti_infected[new_uids] = self.ti
        self.ti_first_infection[new_uids] = self.ti
        self.ti_clearance[new_uids] = np.nan
        # Durations are in years; convert to steps via /dt_yr before rounding.
        ti_cin = ti + self._randround(new_dur_precin / dt_yr, new_uids,
                                      self._round_cin_bern)
        self.ti_cin[new_uids] = ti_cin
        ti_canc = ti_cin + self._randround(new_dur_cin / dt_yr, new_uids,
                                           self._round_cancer_bern)
        self.ti_cancerous[new_uids] = ti_canc
        dur_undetected = p.dur_undetected.rvs(new_uids)  # steps (module dist)
        self.ti_cancer_detection[new_uids] = ti_canc + self._randround(
            dur_undetected, new_uids, self._round_detection_bern)
        dur_cancer = p.dur_cancer.rvs(new_uids)  # steps (module dist)
        self.ti_dead_cancer[new_uids] = ti_canc + self._randround(
            dur_cancer, new_uids, self._round_dead_bern)
        return

    def _cancel_other_genotype_progression_for(self, uids):
        """Cancel pending cancer progression in all other genotypes for these uids.

        When this module fires cin->cancerous for uids, all OTHER HPV
        modules in the sim must have their pending cancer progression
        cancelled and their state cleared for these agents. Without this,
        agents with multi-genotype CIN can be counted as multiple cancer
        cases (one per genotype) — biologically incorrect.
        """
        if len(uids) == 0:
            return
        for module in self.sim.diseases.values():
            if not isinstance(module, HPV) or module is self:
                continue
            module.ti_cancerous[uids] = np.nan
            module.ti_cancer_detection[uids] = np.nan
            module.ti_dead_cancer[uids] = np.nan
            module.undetected_cancerous[uids] = False
            # Clear both precin and cin so nothing re-promotes on a cancerous body.
            module.precin[uids] = False
            module.cin[uids] = False
            module.ti_cin[uids] = np.nan
            # These infections won't clear naturally; the agent is dying of cancer.
            module.ti_clearance[uids] = np.nan
            module.susceptible[uids] = False
            module.infected[uids] = False

    def step_state(self):
        """Advance agents through the natural-history compartment chain.

        Order matters: clearance fires first so a just-cleared agent isn't
        re-flipped by a forward transition at the same timestep.

          1. Clearance from precin or CIN (partial-immunity path)
          2. precin -> CIN
          3. CIN -> cancerous (stops transmitting; flagged undetected)
          4. undetected_cancerous -> detected (registers new_cancers)
          5. Cancer death (via people.request_death)

        Steps 3 and 4 fire the same tick at the default ``dur_undetected=0``.
        """
        self.rel_sus[:] = 1.0  # reset so CrossImmunity/HIV multiply, not overwrite
        ti = self.ti

        # --- 1. Clearance (from precin OR CIN) — partial-immunity path ---
        # infected is mutually exclusive with cancerous, so it implies precin|cin.
        cleared = (self.infected & (self.ti_clearance <= ti)).uids
        if len(cleared):
            self.infected[cleared] = False
            self.precin[cleared] = False
            self.cin[cleared] = False

            # Agents redirected into latency leave precin/cin/infected but do not
            # become susceptible and gain no clearance-conferred immunity.
            to_latent_uids = cleared[self.to_latent[cleared]]
            to_susceptible_uids = cleared[~self.to_latent[cleared]]

            self.susceptible[to_susceptible_uids] = True

            if len(to_latent_uids):
                self.latent[to_latent_uids] = True
                self.ti_latent[to_latent_uids] = ti
                self.to_latent[to_latent_uids] = False
                # Entering a fresh latency cycle wipes any ti_reactivation
                # carried over from the previous cycle, keeping the
                # (ti_reactivation - ti_latent) difference non-negative when
                # consumed downstream.
                self.ti_reactivation[to_latent_uids] = np.nan

            # Females only. sero_prob gates the first clearance; repeats always
            # take the running max.
            female = self.sim.people.female
            f_cleared = to_susceptible_uids[female[to_susceptible_uids]]
            if len(f_cleared):
                has_prior_imm = self.nab_imm[f_cleared] > 0
                first_mask  = ~has_prior_imm
                first_uids  = f_cleared[first_mask]
                repeat_uids = f_cleared[has_prior_imm]

                p = self.pars
                nab_all  = p.imm_init.rvs(f_cleared)
                cell_all = p.cell_imm_init.rvs(f_cleared)

                # HIV co-infection reduces conferred immunity (gated no-op).
                # hiv_rel_imm is one dt stale: step_state runs before the connector.
                hivc = self._hiv_effects()
                if hivc is not None:
                    imm_factor = hivc.hiv_rel_imm[f_cleared]
                    nab_all = nab_all * imm_factor
                    cell_all = cell_all * imm_factor

                if len(first_uids):
                    self._sero_bern.set(p=float(p.sero_prob))
                    seroconvert = self._sero_bern.rvs(first_uids)
                    # nab_imm is gated on seroconversion; cell_imm is not, so all
                    # first-clearance females get severity protection.
                    self.nab_imm[first_uids]  = seroconvert * nab_all[first_mask]
                    self.cell_imm[first_uids] = np.maximum(self.cell_imm[first_uids], cell_all[first_mask])

                # Running max: an HIV-reduced increment can fail to boost immunity
                # but never erases what a prior clearance conferred.
                if len(repeat_uids):
                    self.nab_imm[repeat_uids] = np.maximum(
                        self.nab_imm[repeat_uids], nab_all[has_prior_imm])
                    self.cell_imm[repeat_uids] = np.maximum(
                        self.cell_imm[repeat_uids], cell_all[has_prior_imm])

        # --- 1b. Reactivation from latent (per-timestep hazard) ---
        # ti_latent < ti, not <=: no same-step clear-into-latent-then-reactivate.
        latent_uids = (self.latent & (self.ti_latent < ti)).uids
        if len(latent_uids):
            sev_imm_uids = self.sev_imm[latent_uids]
            hivc = self._hiv_effects()
            if hivc is not None:
                rel_reactivation_uids = hivc.hiv_rel_reactivation[latent_uids]
            else:
                rel_reactivation_uids = np.ones(len(latent_uids))
            # Relative factors scale the rate via scale=, never the probability:
            # the rate -> probability conversion happens once, in .to_prob().
            combined_rel = (1.0 - sev_imm_uids) * rel_reactivation_uids
            p_react = self.pars.hpv_reactivation.to_prob(self.t.dt, scale=combined_rel)
            self._reactivation_bern.set(p=p_react)
            reactivated = self._reactivation_bern.filter(latent_uids)
            if len(reactivated):
                self.latent[reactivated] = False
                # Fresh trajectory; immunity carries over. Not a new infection
                # (latent agents are not susceptible), so not counted in infection.
                self.set_prognoses(reactivated)
                self.ti_reactivation[reactivated] = ti # After set_prognoses(), which clears it
                self.results.new_reactivations[ti] = self.sim.people.scale_flows(reactivated)

        # --- 2. precin -> CIN ---
        to_cin = (self.precin & ~self.cin & (self.ti_cin <= ti)).uids
        if len(to_cin):
            self.precin[to_cin] = False
            self.cin[to_cin] = True

        # --- 3. CIN -> cancerous (no longer infectious, no longer re-infectable) ---
        # Cancer body flips at onset; detection is a separate transition in step 4,
        # so a screening-lag scenario (dur_undetected>0) can defer new_cancers
        # without changing biology (transmission, death schedule, cross-genotype
        # cancellation, or the age-at-cancer aggregator).
        to_cancerous = (self.cin & ~self.cancerous & (self.ti_cancerous <= ti)).uids
        if len(to_cancerous):
            self.cin[to_cancerous] = False
            self.cancerous[to_cancerous] = True
            self.undetected_cancerous[to_cancerous] = True
            self.infected[to_cancerous] = False
            self.susceptible[to_cancerous] = False
            self.rel_trans[to_cancerous] = 0.0
            self.ti_clearance[to_cancerous] = np.nan  # cancer supersedes clearance
            ppl = self.sim.people
            ages_at_cancer = ppl.age[to_cancerous]
            w = ppl.scale[to_cancerous]
            self.results.new_undetected_cancers[ti] = ppl.scale_flows(to_cancerous)
            self.results.sum_age_at_cancer[ti] = float((ages_at_cancer * w).sum())
            self._cancel_other_genotype_progression_for(to_cancerous)

        # --- 4. Detected: undetected_cancerous -> detected ---
        # Same-step at default dur_undetected=0 (constant), so new_cancers matches
        # new_undetected_cancers per ti; a delay shifts new_cancers into the future.
        to_detected = (self.undetected_cancerous
                        & (self.ti_cancer_detection <= ti)).uids
        if len(to_detected):
            self.undetected_cancerous[to_detected] = False
            self.results.new_cancers[ti] = self.sim.people.scale_flows(to_detected)

        # --- 5. Cancer death (routed through starsim's people death pipeline) ---
        to_dead = (self.cancerous & (self.ti_dead_cancer <= ti)).uids
        if len(to_dead):
            # +dt_yr: step_state runs before ages advance, so this is age at step end.
            dt_yr = self.t.dt_year
            ppl = self.sim.people
            ages_at_death = ppl.age[to_dead] + dt_yr
            w = ppl.scale[to_dead]
            self.results.new_cancer_deaths[ti] = ppl.scale_flows(to_dead)
            self.results.sum_age_at_cancer_death[ti] = float((ages_at_death * w).sum())
            self.sim.people.request_death(to_dead)

    def on_death(self, uids):
        """ Set states to False for the newly-dead. 
        IMPORTANT: if you add any new states, remember to add them here!
        """
        super().on_death(uids)
        self.precin[uids] = False
        self.cin[uids] = False
        self.cancerous[uids] = False
        self.undetected_cancerous[uids] = False
        self.infected[uids] = False
        self.susceptible[uids] = False
        self.latent[uids] = False
        self.to_latent[uids] = False

    def clear_infection(self, uids):
        """Clear the precin, CIN, and cancer of this genotype, on treatment (e.g. ``hpv.tx``, or ``ss.Treatment``):
        the infection clears at the module's next step, to susceptible (not latency)"""
        self.cin[uids] = False
        self.precin[uids] = False
        self.cancerous[uids] = False
        self.undetected_cancerous[uids] = False
        self.ti_cin[uids] = np.nan
        self.ti_cancerous[uids] = np.nan
        self.ti_cancer_detection[uids] = np.nan
        self.ti_clearance[uids] = self.ti + 1
        self.to_latent[uids] = False
        return
