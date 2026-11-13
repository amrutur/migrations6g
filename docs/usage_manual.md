# upfsim usage manual

This manual covers how to run the simulator, every configuration parameter, the policy and controller keys,
the result format, and how to add an advisory controller. For the model itself see `docs/joint_formulation.md`
and paper2's System Model; for the architecture see `sim/README.md`.

## 1. Running

```bash
python -m upfsim show CONFIG.yaml [--set PATH=VALUE ...] [--seeds ...]     # resolved config, job count, digest
python -m upfsim run CONFIG.yaml [--workers N] [--out PATH] [--set ...] [--seeds ...] [--dry-run]
python -m upfsim batch A.yaml B.yaml ... [--workers N]                      # one worker pool for several configs
python -m upfsim batch --list FILE [--index N] [--workers N]                # FILE: one config path per line
```

- A job is one simulation: one combination of the swept values and one seed. `batch` starts the slowest jobs
  first (MPC-D, MPC-J, TWO-TIER) and writes each config's JSON as soon as its jobs finish, followed by a summary.
- `--set` overrides any parameter by its dotted path; the value is parsed as YAML (`--set world.site_slots="[8,16,16,16]"`).
- Set `OMP_NUM_THREADS=1` (and the OpenBLAS/MKL equivalents) for batches: each worker is single-threaded.
  About 0.75 GB of memory per worker.
- A failed job does not stop a sweep: its row carries `error` and `tb` (traceback); the command exits with 1.
- Cluster: `qsub -v LIST=FILE -J 1-N hpc/pbs/upfsim_batch.pbs` runs config N of FILE on array element N.

## 2. Configuration files

Every model parameter lives in one file, `sim/configs/defaults.yaml`, with its default and meaning: the world
and session classes, demand, UpfOI weights, rush, lifecycle procedure, information structure, planners and
controllers (paper2's Table VIII is generated from it, section 4.1). A config overrides only what differs. Keys
not present in the defaults are rejected, so a typo is an error, not a silently ignored value. `base:` names a file (or a list of files), relative to the config, merged first:

```yaml
# an example in the style of configs/paper2/v6/
base: base.yaml
name: capped_site_example
output: cluster/outputs/paper2/capped_site_example.json
world: {site_slots: [8, 16, 16, 16]}
measure: {qos_threshold: 60}
sweep:
  policy: [jsq-rate300, twotier@1e-2, greedyz@1e-2]
  controller: [mpc-dist]
  information.usage_report_delay_s: [0, 300, 900]     # any parameter can be swept by its dotted path
```

The jobs are the product of all `sweep` lists, times `seeds`. `{name}` in `output` is replaced by `name`;
without `output`, results go to `sim/runs/{name}.json`.

### 2.1 Parameters

| Path | Default | Meaning |
|---|---|---|
| `name` | experiment | experiment name (row field `config`) |
| `label` | null | readable regime name used in parameter tables |
| `output` | null | result JSON path |
| `seeds` | [1, 2, 3] | random seeds; policies are compared paired by seed |
| `sweep.policy` | [jsq] | placement keys (section 3) |
| `sweep.controller` | [reactive] | count-controller keys (section 3) |
| `sweep.target` | [40, 44, 48, 52] | count target (UpfOI); 48 is the equal-instance-hours reference |
| `sweep.spinup_s` | [120] | UPF spin-up (s) |
| `time.warmup_h` | 30 | unmeasured warm-up (includes one day of forecaster training) |
| `time.measure_h` | 48 | measured span |
| `time.dt_s`, `time.epoch_s` | 10, 60 | simulation step; control epoch |
| `world.slots_per_site` | 16 | UPF slots per site (pool size) |
| `world.site_slots` | null | usable slots per site, e.g. [8, 16, 16, 16] (capped edge site) |
| `world.cap_factor` | null | per-site UPF capacity multiplier, e.g. [1, 2, 1, 1] (mixed-capacity fleet) |
| `world.util`, `world.cap_basis` | 0.55, 4 | capacity: `cap_basis` UPFs per site carry the mean load at `util` |
| `world.sess_per_upf` | 50000 | sessions per UPF at mean load |
| `world.beta` | 0.1 | share of the daily log-swing in the session count (rest in per-session rate) |
| `world.peak_trough` | 6.0 | daily peak-to-trough ratio |
| `world.dwell` | [0.2, 1800, 86400] | short-lifetime share of arrivals, short mean (s), long mean (s) |
| `world.sigma_h`, `world.heaviness_probs` | 1.0; [0.5, 0.4, 0.09, 0.01] | heaviness: log-normal sigma; type shares (bins) |
| `world.noise` | tau_slow_s 45525, sd_slow 0.1162, tau_fast_s 60, sd_fast 0.0065, rho_loc 0.9 | log-activity noise (OU); null = none |
| `world.site_types` | business, 3 x residential | daily-profile template per site |
| `world.site_weights` | [1.4, 1.0, 0.9, 0.7] | relative demand per site; its length is the number of sites |
| `world.classes` | six classes | per class: name, share, mean rate, on_frac, corr_s, eligibility (region, neigh, edge, pinned), critical |
| `upfoi.w_s`, `upfoi.w_t` | 0.4, 0.6 | UpfOI weights |
| `rush.site_factor` | [0, 2.0] | site and multiplier of the unannounced rush |
| `rush.window_h` | [38, 40] | rush start and end (h from the start of the run) |
| `rush.ramp_min` | 0 | linear rise/fall around the window (min); 0 = step |
| `lifecycle.preset` | default | default; standards (no fill-assist; drain 60 min by attrition, then forced re-establishment); standards_fill (standards + fill by re-establishment) |
| `lifecycle.mu` | 1000 | migration rate limit per source UPF (sessions/s) |
| `lifecycle.mu_global` | null | region-wide migration limit (sessions/s) |
| `lifecycle.drain_min` | 0 | drain by attrition before evacuating (min) |
| `lifecycle.fill_assist` | true | fill a new UPF to the site's mean load by migration |
| `lifecycle.evac_release` | false | forced re-establishment (network release with reconnect; a session break) instead of migration at evacuation |
| `lifecycle.fill_release` | false | fill by re-establishment: fill-assist's donor sessions are re-established instead of migrated; counted as `fill_rel` breaks |
| `lifecycle.fill_pick` | random | which donor sessions fill a new UPF: random (blind) or heavy (reported sessions of the heaviest reported types first, up to the same estimated load, then random) |
| `lifecycle.evac_scope` | site_first | site_first, site_only or any |
| `lifecycle.fill_tol`, `lifecycle.headroom_target`, `lifecycle.release_s` | 0.5, 48, 0 | fill-assist tolerance (UpfOI); evacuation headroom reference; powered time after a UPF empties |
| `information.mode` | report | report (only reported quantities) or oracle (exact, instant heaviness) |
| `information.usage_report_delay_s` | 300 | delay before a session is classified, and before any usage-derived aggregate reaches a decision maker [ASSUMED] |
| `information.obs_err` | 0.0 | log-normal sd of the error on reported per-UPF loads and on every usage-derived aggregate |
| `information.smf` | 1 | number of SMFs, each with its own view |
| `information.report_period_s` | 0 | PFCP load-report period of the SMF views; 0 = every step |
| `planners.view_tau_s` | 300 | time constant of the smoothed (-S) and rate-smoothed (-R) SMF views |
| `planners.risk_z` | 2.33 | risk quantile (TWO-TIER, JSQ-RISK, greedyz) |
| `planners.twotier` | v_load 1, lam_churn 0.2, delta 0.5, eps 0.05, lookahead_h [0, 1, 2] | TWO-TIER parameters |
| `planners.greedy.tol`, `planners.jwq` | 2.0; horizon_epochs 1, tie 0.001 | greedy migration stop gap; JWQ |
| `controllers.model` | fit | MPC demand model: fit (online) or cal (calendar oracle, a labelled reference) |
| `controllers.start_per_site` | 4 | UPFs serving per site at the start |
| `controllers.forecaster` | harmonics 3, ar_order 12, window_days 2, min_train_days 1 | fitted forecaster of the MPCs |
| `controllers.hpa`, `controllers.margin` | tolerance 0.1, window 5; q 0.9, window 60 | HPA rule; empirical safety margin |
| `controllers.mpc_even`, `mpc_dist`, `mpc_joint` | see defaults.yaml | horizons, weights (w_over, lam_inst, lam_switch, lam_mig), coarse tail |
| `measure.qos_threshold` | 85 | UpfOI above which critical sessions count as violated |

A preset sets the lifecycle values the config does not set explicitly (`show` prints the effective values).

### 2.2 Information modes

- `oracle`: the SMF view adds each placed session's true heaviness-type load; fill-assist and evacuation
  use the plant's current load; planners see the exact count of each heaviness type on each UPF.
- `report` (v6): three timings.
  - Session counts per (class, UPF): exact and current (the SMF holds each N4 association).
  - Per-UPF load (PFCP load control information): every `report_period_s`, with `obs_err`.
  - Usage reports, delayed by `usage_report_delay_s` (d_u): a session is *classified* (its heaviness type known)
    once it is d_u old; until then it is unreported. Every usage-derived aggregate (per-type rates and variances,
    per-class rates for the SMF view, locality demand for the forecaster, class-by-site load terms for MPC-J)
    reaches decision makers d_u after it was measured.
  Planners see reported sessions by type and unreported ones at the prior mix. A routine move of a given type is
  served from reported sessions only; the rest is drawn blind from the class's unreported sessions. Sessions keep
  their status when moved; a re-established or re-drawn session is unreported again. Fill-assist and evacuation use
  reported per-UPF load times the exact session count.

`simulate4()` called directly defaults to `obs_mode="oracle", d_u=0` (the regression tests use it); the YAML
defaults are the publication regime (`report`, 300 s). Results for the paper come from the YAML path.

## 3. Policy and controller keys

Placement keys combine an SMF configuration with an advisory planner. Names follow paper2's Table II.

| Key | Paper name | SMF | Planner |
|---|---|---|---|
| `static` | STATIC | capacity-weighted random, no load | none |
| `jsq` | JSQ | least-loaded, raw view | none |
| `jsq-ewma300` | JSQ-S | least-loaded, 300 s EWMA view | none |
| `jsq-rate300` | JSQ-R | least-loaded, rate-smoothed view | none |
| `jsq-sess` | — | least sessions per capacity | none |
| `p2c`, `p2c-ewma300`, `p2c-rate300` | P2C, P2C-S, P2C-R | power of two choices | none |
| `jsq-risk`, `jsq-risk-rate300` | JSQ-RISK(-R) | least-loaded + bias | bias z sd_j (z = 2.33) |
| `jsq-cap`, `jsq-cap-rate300` | — | largest absolute spare capacity | none |
| `jsq-cap-risk`, `jsq-cap-risk-rate300` | — | largest absolute spare capacity + bias | bias z sd_j |
| `jwq` | JWQ | standard rule | epigraph-LP shares |
| `jwq-wr` | JWQ, weighted random | random by the shares | epigraph-LP shares |
| `twotier` | TWO-TIER | standard rule | risk-aware LP shares |
| `twotier-fit` | TWO-TIER/fit | standard rule | same, with fitted look-ahead |
| `twotier@b` | TWO-TIER+M | standard rule | LP shares + LP migration, budget b per epoch |
| `twotier-site@b`, `twotier-x<lam>@b` | TWO-TIER+M[site], priced | standard rule | cross-site moves forbidden / priced |
| `greedy-raw@b`, `greedy@b`, `greedyr@b` | JSQ+GM, JSQ-S+GM, JSQ-R+GM | least-loaded (view as named) | greedy migration |
| `greedy-site@b`, `greedyr-site@b` | ...[site] | as above | receivers at the source's site |
| `greedyz@b`, `greedyz-site@b`, `greedyz-raw@b` | risk-aware GM | least-loaded (rate / raw) | greedy migration on mean + 2.33 sd |

Count keys: `reactive` (REACT), `hpa` (HPA), `mpc-even` (MPC-E), `mpc-dist` (MPC-D), `mpc-dist@<lam>`
(migration weight), `reactive+m` / `hpa+m` / `mpc-dist+m` (empirical safety margin), `ratchet` (RATCHET),
`reactive-slow@<epochs>` (SLOW), `joint-mpc` (MPC-J: counts and site shares; the policy key is ignored and the
SMF uses the 300 s EWMA view).

## 4. Results

One JSON list per config; one row per job. Main fields:

| Field | Meaning |
|---|---|
| `p99`, `peak` | 99th percentile and maximum of the worst UPF's UpfOI over the measured span |
| `inst_h` | powered instance-hours (booting, serving, draining); the energy proxy |
| `cap_h` | capacity-weighted instance-hours (a 2x UPF counts 2; equals `inst_h` in a uniform fleet) |
| `over60`, `above60`, `over100` | share of time the worst UPF is above 60; share of (UPF, step) pairs above 60 / 100 |
| `qos_viol` | share of critical-session time on a UPF above `measure.qos_threshold` |
| `mig_per_sess_day`, `mig_x_per_sess_day` | moves per session-day by kind (routine, fill, evac, forced); cross-site subset |
| `n_scale_in`, `n_refused`, `drain_s_mean` | completed and refused scale-ins; mean drain time |
| `blocked` | share of session requests with no eligible serving UPF |
| `policy_key`, `ctrl_key`, `target`, `spinup`, `seed` | the job (also in `job`) |
| `config`, `config_digest`, `upfsim`, `git` | provenance: config name, hash of the resolved config, version, revision |
| `error`, `tb` | present only if the job failed |

### 4.1 Parameter table

`python -m upfsim.analysis.params_table BASE.yaml --vary A.yaml B.yaml ... [--format typst|md]` prints paper2's
Table VIII from the resolved configs: values from BASE, and for each parameter the configs (by `label`) that set
it differently. Paste the Typst output into the paper's table, so the table always matches what ran.

Analysis: `upfsim.analysis.frontier` (paired comparison at equal instance-hours; `XKEY = "cap_h"` for
capacity-weighted), `upfsim.analysis.mixed_fleet` (energy at equal p99 for a big-UPF power ratio r),
`upfsim.analysis.bound` (offline fluid and integer bounds). Results are read from `$UPFSIM_DATA`, by default
the repository's `docs/figures/data`.

## 5. Adding an advisory controller

A placement planner subclasses `upfsim.placement.Planner`:

```python
from upfsim.placement import Planner, Placement
from upfsim.smf import Advisory, SMFConfig

class MyPlanner(Planner):
    name = "mine"
    def plan(self, obs, n):          # obs: upfsim.obs.Obs; n: (C, M) type counts as the planner believes them
        shares = ...                 # (V, M), each class's row sums to 1 over its eligible UPFs
        return Advisory(shares=shares)            # optional: bias=(M,), migrate=(C, M) count changes

def MyPolicy():
    return Placement(SMFConfig(), MyPlanner(), "mine")
```

Register it in `upfsim.registry.PLACE` to use it from configs. The planner sees only `obs` (and `self.w`, the
world's static description); it never selects UPFs, and it never sees the plant. Fields left `None` keep the
previous advice. Migration requests are applied within the per-source and global rate limits, clipped to the
sessions that exist.

A count controller implements `initial(world)` (initially serving UPFs) and `decide(t, lm, carrying, world)`
(desired serving count per site); `self.lifecycle` holds the UPF states and measurements. A controller that also
advises placement (MPC-J) adds `reset(world, rng, K)` and `advisory()`, called after each `decide`.

## 6. Tests and reproducibility

- `python -m pytest -n 16 sim/tests`: controllers, offline bound, demand plant, SMF rule, report-mode information
  (incl. that planners see exact per-class counts but a delayed type mix), configs and the runner.
- `sim/tests/test_controllers.py::test_default_path_matches_pre_scope_reference` pins exact results of four
  reference runs (oracle mode), so an unintended change to the engine shows up as a test failure.
- `python -m upfsim.analysis.v6` regenerates the paper's results report from the saved rows byte for byte
  (see REPRODUCE.md).
