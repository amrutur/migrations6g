# upfsim usage manual

How to run the simulator, describe traffic and topology, set its parameters, choose policies and controllers,
read the results, and add your own planner or controller. The model is described in `docs/workload_model.md` and in the paper's System Model; the code's structure in `sim/README.md`.

## 1. Commands

```bash
python -m upfsim show CONFIG.yaml [--set PATH=VALUE ...] [--seeds ...]     # resolved config, job count, digest
python -m upfsim run CONFIG.yaml [--workers N] [--out PATH] [--set ...] [--seeds ...] [--dry-run]
python -m upfsim batch A.yaml B.yaml ... [--workers N]                      # one worker pool for several configs
python -m upfsim batch --list FILE [--index N] [--workers N]                # FILE: one config path per line
python -m upfsim trace CONFIG.yaml --seed N --out traffic.npz              # save a run's traffic (section 7)
python -m upfsim import-sessions CONFIG.yaml records.csv --seed N --out traffic.npz
python -m upfsim import-graphml network.graphml --out topology.yaml [--slots 16]
python -m upfsim interfaces                                                 # the interface registry, as a table
```

- A job is one simulation: one combination of the swept values and one seed. `batch` starts the slowest jobs
  first (MPC-D, MPC-J, TWO-TIER) and writes each config's JSON as soon as its jobs finish, then a summary.
- `--set` overrides any parameter by its dotted path; the value is parsed as YAML:
  `--set topology.sites.0.slots=8`, `--set traffic.profile.beta=0.2`, `--set topology=topology/capped_edge.yaml`.
- Set `OMP_NUM_THREADS=1` (and the OpenBLAS / MKL equivalents) for batches: each worker is single-threaded.
  About 0.75 GB of memory per worker.
- A failed job does not stop a sweep: its row carries `error` and `tb` (the traceback); the command exits with 1.
- On a PBS cluster: `qsub -v LIST=FILE -J 1-N hpc/pbs/upfsim_batch.pbs` runs config N of FILE on element N.

## 2. Configuration files

An experiment is a YAML file that states only what differs from the defaults. Three kinds of file:

| File | Holds |
|---|---|
| `configs/defaults.yaml` | the simulator's parameters: time, UpfOI weights, lifecycle, information, planners, controllers, measures; and which traffic and topology files are the defaults |
| `configs/traffic/*.yaml` | a traffic model (section 3) |
| `configs/topology/*.yaml` | a topology (section 4) |

```yaml
name: capped_place
output: runs/{name}.json
topology: topology/capped_edge.yaml     # a path replaces the default topology; a mapping patches it
traffic:
  profile: {beta: 0.2}                  # patch one value of the default traffic
seeds: [1, 2, 3, 4, 5]
sweep:
  policy: [jsq, jsq-rate300, twotier@1e-3]
  controller: [reactive, mpc-dist]
  target: [44, 48, 52]
  topology.sites.0.slots: [6, 8, 10]    # any value can be swept by its dotted path
measure: {qos_threshold: 60}
```

- **Merging.** `base:` names one file or a list, relative to the config, merged first. Mappings merge; lists and
  values are replaced. A list entry is changed by index: `sites: {0: {slots: 8}}` in a file, or the path
  `topology.sites.0.slots`.
- **Paths.** `traffic:` and `topology:` paths are looked up next to the config, then in the packaged configs.
- **Checks.** Keys that do not exist in the defaults are rejected, so a typo is an error. Traffic and topology
  sections are checked when the scenario is built.
- **Jobs.** The product of all `sweep` lists, times `seeds`. `{name}` in `output` is replaced by `name`; without
  `output`, results go to `sim/runs/{name}.json`.
- **Provenance.** Each row stores the configuration's name and a digest of the resolved configuration.

## 3. The traffic file

Who arrives, and how active they are; it knows nothing of sites or UPFs. Model: `docs/workload_model.md`.

| Key | Meaning |
|---|---|
| `total_sessions` | mean active sessions in the region, split by locality weight and session-type share |
| `localities` | per locality: `name`, `type` (business or residential daily template), `weight`, `peak_shift_h` |
| `session_types` | per type: `name`, `share`, `mean` rate, ON/OFF burst `on_frac` and `corr_s`, `max_latency_ms` (null: any connected site) or `pinned` (home site only), `critical` (counted in the QoS measure), `pkt_bytes` |
| `profile` | `peak_trough` (daily peak-to-trough ratio), `beta` (share of the daily swing carried by the session count) |
| `lifetime` | two exponential branches: `short_share`, `short_mean_s`, `long_mean_s` |
| `heaviness` | per-session volume multiplier: lognormal `sigma`, cut into types with shares `probs`; `redraw_h` |
| `noise` | activity noise: slow and fast OU (`tau_slow_s`, `sd_slow`, `tau_fast_s`, `sd_fast`), `rho_loc`; null for none |
| `cpu_spread` | ratio of the most to the least CPU-intensive session type (1: one intensity) |
| `events` | rushes: `locality`, `factor`, `window_h`, `ramp_min` (unannounced: no planner knows them) |
| `trace` | a traffic trace (.npz, section 7) to replay instead of drawing the traffic; null to draw it |

A **session bundle** is a locality's sessions of one session type: the unit a planner sees and advises. A
**hidden class** is a bundle and a heaviness type: what the simulator counts per UPF.

## 4. The topology file

| Key | Meaning |
|---|---|
| `sites` | per site: `name`, `slots` (UPF slots), `serves` (the localities whose home site it is; a site may serve several or none, e.g. a hub) |
| `links` | physical links `[a, b]` or `[a, b, {latency_ms: x}]`, used only to derive `access` |
| `access` | the data-plane latency from each locality to each site that can serve it: `derive: links` (attach latency `attach_ms` + shortest path at `link_ms` per link) or an explicit `table: {l0: {s0: 1, s1: 6}, ...}` (a pair not listed is not connected) |
| `migration` | cost of moving a session's anchor: `within_site`, `cross_site`, and `pairs: {s0: {s1: 2.5}}` for single ordered pairs |
| `capacity` | per-UPF capacity sized so `cap_basis` UPFs per site carry the region's mean load at `util`; `factor` per site (a mixed fleet) |
| `family`, `params` | instead of `sites` and `links`: a generated topology (`clique`, `chain`, `ring`, `ring_of_rings`); `sites` entries then override single sites by index |

**Eligibility.** A session may be anchored at the sites connected to its locality whose access latency is within
its session type's `max_latency_ms` (a pinned type: its home site only). The paper's region is the chain
s0–s1–s2–s3 with 1 ms attachment and 5 ms per link: internet, IoT and short sessions anywhere, voice (8 ms) at its
own site and the next, XR (2 ms) and enterprise (pinned) at their own site.

**Real networks.** `upfsim import-graphml` writes a topology file from GraphML (the Internet Topology Zoo's format,
also NetworkX and igraph): one site per node; link latency from a `latency_ms` attribute, else from the
great-circle distance between the nodes' coordinates (light in fibre). Edit the file to set slots, the localities
each site serves, and capacities.

## 5. Simulator parameters (`defaults.yaml`)

| Path | Default | Meaning |
|---|---|---|
| `seeds` | [1, 2, 3] | random seeds; runs with the same seed see the same traffic, under any policy or topology |
| `sweep.policy`, `sweep.controller` | [jsq], [reactive] | placement and count-controller keys (section 6) |
| `sweep.target` | [40, 44, 48, 52] | count target (UpfOI); sweeping it traces load against instance-hours |
| `sweep.spinup_s` | [120] | UPF spin-up (s) |
| `time.warmup_h`, `time.measure_h` | 30, 48 | unmeasured warm-up (includes a day of forecaster training); measured span |
| `time.dt_s`, `time.epoch_s` | 10, 60 | simulation step; control epoch (only 60 s is supported) |
| `upfoi.w_s`, `upfoi.w_t` | 0.4, 0.6 | UpfOI = 100 (w_s sessions / session capacity + w_t throughput / throughput capacity) |
| `lifecycle.preset` | default | default; standards (no fill-assist; drain 60 min by attrition, then forced re-establishment); standards_fill (standards + fill by re-establishment) |
| `lifecycle.mu`, `mu_global`, `mu_recv` | 1000, null, null | migration rate limits (sessions/s): per source UPF, region-wide, per receiving UPF |
| `lifecycle.drain_min` | 0 | drain by attrition before evacuating (min) |
| `lifecycle.fill_assist`, `fill_rule`, `fill_pick`, `fill_tol` | true, load, random, 0.5 | fill a new UPF to its site's mean load (or mean count) from the peers above it; donor sessions drawn at random (or reported heaviest / lightest first) |
| `lifecycle.evac_release`, `fill_release` | false, false | forced re-establishment (a session break) instead of migration, at evacuation / at fill |
| `lifecycle.evac_scope` | site_first | evacuation receivers: site_first, site_only or any |
| `lifecycle.headroom_target`, `release_s` | 48, 0 | evacuation spreads by headroom below this UpfOI; powered time charged after a UPF empties |
| `information.mode` | report | report (decision makers see only reported quantities, section 5.1) or oracle (exact, instant) |
| `information.usage_report_delay_s` | 300 | before a session's heaviness type, and any usage-derived aggregate, reaches a decision maker [ASSUMED] |
| `information.obs_err` | 0 | log-normal sd of the error on reported loads and usage aggregates |
| `information.smf`, `report_period_s` | 1, 0 | SMFs, each with its own view; PFCP load-report period (0: every step) |
| `planners.view_tau_s`, `risk_z` | 300, 2.33 | smoothed SMF views' time constant; risk quantile (TWO-TIER, JSQ-RISK, greedyz) |
| `planners.twotier` | see the file | TWO-TIER weights; `sparse: true` builds its LP only over entries that can be nonzero (same optimum, about 5x faster) |
| `planners.greedy`, `planners.jwq` | see the file | greedy migration's stop gap and cross-site budget; JWQ |
| `controllers.model` | fit | MPC demand model: fit (online) or cal (the known calendar: a labelled reference) |
| `controllers.start_per_site`, `scripted_plan` | 4, null | UPFs serving per site at the start; plan file for `scripted` (section 8) |
| `controllers.forecaster`, `hpa`, `margin`, `mpc_even`, `mpc_dist`, `mpc_joint` | see the file | forecaster and controller weights |
| `measure.qos_threshold` | 85 | UpfOI above which critical sessions count as violated |

A lifecycle preset sets the values a config does not set itself (`show` prints the effective values).

### 5.1 Information modes

- **report** (default): session counts per class and UPF are exact and current (the SMF holds each N4
  association). Per-UPF load reaches the SMFs every `report_period_s`, with `obs_err`. Usage reports are delayed by
  `usage_report_delay_s` (d_u): a session's heaviness type is known once it is d_u old, and every usage-derived
  aggregate (per-type rates, per-bundle rates, locality demand for the forecaster, bundle-by-site load for MPC-J)
  reaches decision makers d_u after it was measured. A move of a given heaviness type takes reported sessions
  only; the rest are drawn blind. Fill-assist and evacuation use reported per-session load times the exact count.
- **oracle**: decision makers see each session's heaviness type at once and the plant's current load. A reference
  for what information is worth.

Calling `upfsim.engine.simulate` directly defaults to `obs_mode="oracle", d_u=0`; configs default to report mode.

## 6. Policy and controller keys

Placement keys combine an SMF configuration with a placement planner.

| Key | Name | SMF | Planner |
|---|---|---|---|
| `static` | STATIC | capacity-weighted random, no load | none |
| `jsq`, `jsq-ewma300`, `jsq-rate300` | JSQ, JSQ-S, JSQ-R | least loaded: raw, smoothed, rate-smoothed view | none |
| `jsq-sess` | | least sessions per capacity | none |
| `p2c`, `p2c-ewma300`, `p2c-rate300` | P2C, P2C-S, P2C-R | power of two choices | none |
| `jsq-risk`, `jsq-risk-rate300` | JSQ-RISK | least loaded + bias | bias z sd_j |
| `jsq-cap`, `jsq-cap-rate300`, `jsq-cap-risk(-rate300)` | JSQ-CAP | largest absolute spare capacity (+ bias) | none / bias |
| `jwq`, `jwq-wr` | JWQ | standard rule / weighted random by the weights | min-max LP weights |
| `twotier`, `twotier-fit` | TWO-TIER | standard rule | risk-aware LP weights (fitted look-ahead) |
| `twotier@b` | TWO-TIER+M | standard rule | LP weights + LP moves, budget b (share of sessions per epoch) |
| `twotier-site@b`, `twotier-x<price>@b` | | standard rule | cross-site moves forbidden / priced |
| `twotier-h<H>@b`, `twotier-fit<H>@b` | | standard rule | look-ahead to H hours: known calendar / fitted forecaster |
| any `twotier...` key with `-wr` before `@` | | weighted random by the weights | as the key |
| `greedy-raw@b`, `greedy@b`, `greedyr@b` | JSQ+GM, JSQ-S+GM, JSQ-R+GM | least loaded (view as named) | greedy migration |
| `greedy-site@b`, `greedyr-site@b`, `greedyz@b`, `greedyz-site@b`, `greedyz-raw@b` | | as above | within the source's site / risk-aware (mean + 2.33 sd) |
| `scripted` | | standard rule | a plan's site weights (section 8) |

Count keys: `reactive` (REACT), `hpa` (HPA), `mpc-even` (MPC-E), `mpc-dist` (MPC-D), `mpc-dist@<lam>` (migration
weight), `reactive+m`, `hpa+m`, `mpc-dist+m` (empirical safety margin), `ratchet` (RATCHET),
`reactive-slow@<epochs>` (SLOW), `joint-mpc` (MPC-J: counts and site weights; the policy key is ignored and the SMF
uses the 300 s smoothed view), `scripted` (a plan's counts).

## 7. Traffic traces

`upfsim trace CONFIG --seed N --out f.npz` saves a run's traffic: the initial population, the arrivals and the
activity of every step, and the traffic and time sections it was made from. Name it in the traffic section
(`trace: f.npz`) and the run replays it; a run whose traffic or time section differs refuses it. A replayed run is
bit-identical to the run that drew the traffic. The burst noise is not stored (it would be large): a run draws it
from its own seed, one stream per UPF slot.

`upfsim import-sessions CONFIG records.csv --seed N --out f.npz` builds a trace from per-session records with the
columns `arrival_s`, `locality`, `session_type`, `duration_s`, `volume` (any unit). A session's lifetime branch
follows its duration (short below the geometric mean of the two branch means); its heaviness type its volume per
second, ranked within its session type and cut at the traffic file's shares. Sessions active at t = 0 are the
initial population. The activity time series comes from the traffic model of the seed. The simulator ends sessions
by its two-branch law, so a record's exact duration is not reproduced, only its branch.

## 8. Results

One JSON list per config, one row per job.

| Field | Meaning |
|---|---|
| `p99`, `peak` | 99th percentile and maximum of the worst UPF's UpfOI over the measured span |
| `inst_h` | powered instance-hours (booting, serving, draining) |
| `cap_h` | capacity-weighted instance-hours (a 2x UPF counts 2; equals `inst_h` in a uniform fleet) |
| `over60`, `above60`, `over100`, `exposure` | time the worst UPF is above 60; (UPF, step) pairs above 60 / 100; time above 50 ... 100 |
| `qos_viol` | share of critical-session time on a UPF above `measure.qos_threshold` |
| `mig_total`, `mig_per_sess_day` | moves by path (routine, fill, evac, forced), in total and per session-day |
| `mig_x_total`, `mig_x_per_sess_day` | the cross-site subset |
| `mig_cost` | cost of all moves, from the topology's migration table (with the default table: the cross-site moves) |
| `routine_requested`, `routine_blind` | routine moves asked for (before rate limits); those drawn blind |
| `n_scale_out`, `n_scale_in`, `n_refused`, `drain_s_mean` | scale-outs; completed and refused scale-ins; mean drain time |
| `blocked` | share of session requests with no eligible serving UPF |
| `solver` | optimizer solves and fallbacks |
| `policy_key`, `ctrl_key`, `target`, `spinup`, `seed`, `job` | the job; `job` also holds every swept path's value |
| `config`, `config_digest`, `upfsim`, `git` | provenance |
| `error`, `tb` | present only if the job failed |

Comparisons at equal cost: `upfsim.analysis.frontier` interpolates each policy's metrics in instance-hours at the
reference's instance-hours, per seed, and reports paired differences. `upfsim.analysis.oracle` solves the
full-information fluid lower bound of a configuration (`docs/design/oracle_formulation.md`).

## 9. Adding a planner or a count controller

Decision makers return data objects (`upfsim.decisions`); the network executes them.

```python
import numpy as np
from upfsim.decisions import CountDecision, Decision, Move, PlacementAdvice
from upfsim.placement import Placement, Planner
from upfsim.smf import SMFConfig

class MyPlanner(Planner):
    name = "mine"
    def plan(self, obs, n):              # obs: upfsim.obs.Obs (measured); n: (C, M) counts as the planner believes them
        w = self.w                       # the Scenario: topology and traffic spec, never the realised traffic
        sw = ...                         # (V, S): each bundle's split of new sessions over its eligible sites
        moves = [Move(bundle=0, src_site=0, dst_site=1, count=500)]   # the executor picks UPFs and sessions
        return Decision(placement=PlacementAdvice(site_weights=sw, moves=moves))

class MyCount:
    name = "mine"
    def initial(self, w):                # (M,) bool: UPFs serving at the start
        return np.array([i % 16 < 4 for i in range(w.M)])
    def decide(self, obs, w):            # obs: upfsim.obs.CountObs (measured)
        return Decision(counts=CountDecision({s: 6 for s in range(w.topo.n_sites)}))

policy = Placement(SMFConfig(), MyPlanner(), "mine")
```

- **Placement advice.** `site_weights` (V, S) or `upf_weights` (V, M) split each bundle's new sessions, valid
  until the next advice; the SMF executes them by its rule. `load_bias` (M,) offsets the SMF's load score. A
  field left None keeps the previous advice.
- **Moves.** A `Move` asks for `count` sessions of a bundle to move from one site to another (or within a site).
  Pin `src_upf`, `dst_upf` or `heaviness` to choose; otherwise the executor picks sources by load above the site
  mean, receivers by headroom, and sessions at random from the bundle. Destinations outside the bundle's
  eligibility are rejected; rate limits apply; what is not executed is dropped and reported back in the next
  epoch's `obs.moves_report`.
- **Counts.** `CountDecision.serving` maps a site to the serving UPFs wanted; the lifecycle boots or closes UPFs
  (a closing UPF drains, then is evacuated).
- **One controller, both roles.** An object with `plan(obs, n)` and `decide(obs, w)` may be passed as the
  placement planner and as the count controller; it is reset once and consulted at both points of an epoch.
- **Registering.** Add a key in `upfsim.registry` to use the policy from configs, or replay any decisions with a
  scripted plan: `Plan` (`upfsim.scripted`) holds per-epoch counts and site weights; `Recording(controller)`
  records a controller's decisions as a plan; `controller: scripted` / `policy: scripted` with
  `controllers.scripted_plan: plan.npz` replay one.

## 10. Tests and reproducibility

- `python -m pytest -n 16 sim/tests`: controllers, planners, the SMF rule, information modes, traffic and
  topology files, streams and traces, decisions, scripted plans, the oracle.
- `sim/tests/golden`: 18 short runs covering every policy family, both information modes, the lifecycle presets
  and four topologies. Their result rows are stored; `tests/test_golden.py` requires them unchanged.
  `python sim/tests/golden/run.py --check` compares; `--write` re-records them when results change on purpose.
- `sim/tests/golden/bench.py` times three runs on one core against a stored reference.
- The paper's configurations and analysis are in `docs/analysis/` (configs converted to the current keys; the
  results of 6.0 equal those of 5.x statistically, not bit for bit).
