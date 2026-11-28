# Oracle formulation: a full-information lower bound

Implemented in `sim/src/upfsim/analysis/oracle.py`.

## 1. Purpose

Every policy in the paper decides with partial, delayed information. The oracle is a planner that knows the
whole run in advance. It answers one question per set-up:

> At the same instance-hours, how far is the best online policy from the best that any policy could do?

If the gap to the greedy rules (JSQ placement with REACT, HPA or MPC-D counts) is small, no global optimizer can
help in that set-up, however it is formulated. If the gap is large, it says how much forecasting and planning
could recover, and where.

The oracle is a continuous (fluid) linear program, so that it solves in minutes. It is a lower bound, not a
deployable policy.

## 2. Set-up for the first run

The capped edge site of the paper (`docs/analysis/configs/paper2/v6/tier2/capped_place_v6s10.yaml`):

- four sites; site 0 (business) has 8 UPF slots, sites 1–3 (residential) have 16 each;
- demand weights 1.4, 1.0, 0.9, 0.7; the unannounced rush doubles site 0's demand in hours 38–40;
- 30 h warm-up, 48 h measured; seeds 1–10.

Results for the other policies already exist for these seeds: `cluster/outputs/paper2/v6/capped_place_v6s10.json`
(JSQ, JSQ-R, JSQ-S, P2C-S, JSQ-RISK, JWQ, TWO-TIER, each with REACT and MPC-D, targets 40–52) and the migration
runs in `v6_1/capped_mig_*`. HPA was run only on the uncapped set-up (`count_v6s10.json`); the oracle can be run
there too at little cost.

## 3. What "full information" means in this simulator

The simulator does not track individual sessions. It keeps counts `n[c, j, b]`: sessions of hidden class `c` on
UPF `j` in lifetime branch `b`. Each step, sessions end by binomial thinning with survival `exp(-Δ / H_b)`.
So there is no per-session duration to know: knowing the branch is all the duration information that exists.

The oracle therefore knows, for the whole run:

| Quantity | Online policies | Oracle |
|---|---|---|
| Class of an arriving session | visible class `i` only | hidden class `c = (i, u)`: class and heaviness type |
| Lifetime branch `b` (short 30 min / long 24 h) | hidden | known at arrival |
| Heaviness type `u` | revealed by usage reports after 5 min | known at arrival |
| Arrivals per class and epoch | forecast | the realised path, including the rush |
| Per-session activity per locality (daily cycle and noise) | forecast | the realised path |
| Load reports | 5 min old, smoothed | exact and current |

Two things stay random even for the oracle, and the continuous model replaces them by their means:

- **which sessions end** in a step (binomial thinning): the model uses the expected survival `κ_b = exp(-Δ / H_b)`;
- **on/off bursts** of individual sessions: the model uses each class's mean rate. See §7.

## 4. Notation

As in the paper (Sec. IV, App. A–B) where a symbol exists.

| Symbol | Meaning |
|---|---|
| `s`, `m_s^max` | site and its UPF slots (8, 16, 16, 16) |
| `c = (i, u)`, `b` | hidden class (visible class `i`, heaviness type `u`), lifetime branch |
| `ℓ(c)` | origin locality of class `c`; a session keeps its origin's activity profile wherever it is hosted |
| `E_c` | sites eligible for class `c`: all sites (region), own and adjacent (neigh), own only (edge, pinned) |
| `k`, `Δ` | step and its length: 60 s, the simulator's control epoch (subject to the timing check in §9) |
| `Λ_cb(k)` | **data:** realised arrivals of class `c`, branch `b` in step `k` |
| `r_c(k)` | **data:** mean throughput of one class-`c` session in step `k` (class mean × heaviness × realised activity of `ℓ(c)`) |
| `κ_b` | one-step survival, `exp(-Δ / H_b)` |
| `N_cbs(k)` | **state:** class-`c`, branch-`b` sessions hosted at site `s` |
| `p_cbs(k)` | **decision:** arrivals of `(c, b)` anchored at site `s` |
| `y_cbs(k)`, `g_cbs(k)` | **decision:** sessions moved out of and into site `s` (cross-site moves) |
| `m_s(k)` | **decision:** UPFs serving at site `s` (continuous) |
| `τ` | load level: the worst UPF's UpfOI may not exceed it |
| `π` | price of one cross-site move, in UPF-time (§5) |
| `ε` | home-first tie-break: a negligible price on a session hosted away from its origin |
| `μ` | migration rate limit per source UPF (1000 sessions/s) |

## 5. The linear program

**Dynamics.** For every class, branch and eligible site:

```
N_cbs(k+1) = κ_b · ( N_cbs(k) − y_cbs(k) + g_cbs(k) ) + p_cbs(k)
Σ_{s ∈ E_c} p_cbs(k) = Λ_cb(k)                  every arrival is anchored somewhere eligible
Σ_s y_cbs(k) = Σ_s g_cbs(k)                     moves conserve sessions, per class and branch
0 ≤ y_cbs(k) ≤ N_cbs(k)
N_cbs(0) = the simulator's initial state
```

Classes that may only use their own site (edge, pinned) have no decision. Their load enters as a constant.

**Load.** Inside a site the model keeps load balanced over the serving UPFs (§6.1). With `S_s` and `T_s` the
sessions and throughput hosted at site `s`, the site's load in UpfOI × UPFs is

```
Q_s(k) = 100 · ( w_s · S_s(k) / s^max + w_t · T_s(k) / t^max )
S_s(k) = Σ_cb N_cbs(k)            T_s(k) = Σ_cb r_c(k) · N_cbs(k)
```

and every serving UPF carries `Q_s(k) / m_s(k)`. The worst UPF is below `τ` when

```
Q_s(k) ≤ τ · m_s(k)       for every site s and every step k of the measured window
Q_s(k) ≤ 100 · m_s(k)     during the warm-up
1 ≤ m_s(k) ≤ m_s^max
```

For a fixed `τ` this is linear in the decisions.

**Migration: priced, and rate-limited as for the other policies.** A cross-site move changes the session's
anchor and address, which disrupts it. The simulator counts these moves and caps them, but no measure prices
the disruption. The oracle prices it explicitly, at the exchange rate the paper's own controller uses: MPC-D
weighs a powered UPF-epoch at `λ_inst = 0.25` and 1000 migrated sessions at `λ_mig = 0.2`, so

```
π = (λ_mig / 1000) / λ_inst  UPF-epochs per move      (1000 moves = 0.8 UPF-minutes)
Σ_cb y_cbs(k) ≤ μ · Δ · m_s(k)                        rate limit of the site's source UPFs
```

In the continuous model only cross-site moves ever occur; §6.1 explains why. The first placement of a session
is free at any eligible site, as in the paper: a class's eligibility set is its latency budget.

**Instance-hours.** Powered UPF-time over the measured window, with booting time charged as in the simulator
(`L` = spin-up, 120 s):

```
H = Σ_{k measured} Σ_s [ Δ · m_s(k) + L · ( m_s(k) − m_s(k−1) )⁺ ]
```

**Problem O(τ, π).** Subject to everything above,

```
minimise   H  +  π · Δ_e · Σ_k Σ_cbs y_cbs(k)  +  ε · Σ_k Σ_cb Σ_{s ≠ ℓ(c)} N_cbs(k)        (Δ_e = 60 s)
```

The load level `τ` is a constraint, not a priced term: the comparison is made at a given level and equal
instance-hours, so `τ` is swept and no price of overload is needed. Solving for a few values of `τ` traces the
oracle's own curve of instance-hours against the worst UPF's load; the comparison reads that curve at a
reference policy's instance-hours (§8).

The `ε` term makes the oracle host a session away from its origin only when that helps, and makes the plan
unique. The share of sessions hosted away is reported.

Three variants bracket the value of migration (a budget and a price are the same lever, by LP duality):

| Variant | Moves | Compares with |
|---|---|---|
| **O-0** | none (`y = 0`) | policies without routine migration: JSQ, JSQ-R, with REACT or MPC-D |
| **O-π** | priced at `π` | JSQ-R+GM, TWO-TIER+M |
| **O-free** | free (`π = 0`) | nothing; shows the most that migration could add |

The counts are not a separate decision problem: at the optimum `m_s(k) = max(1, Q_s(k) / τ)` wherever the slots
allow. The coupling comes from the capped site. When `Q_0(k) > 8τ`, the oracle must have steered or moved load
away from site 0 beforehand.

## 6. Properties of the formulation

### 6.1 The UPF index is not needed, and intra-site moves vanish

Take any solution with per-UPF variables and fractional on/off states. The UPFs of a site are identical, so
permuting them gives another solution with the same cost. The problem is convex, so the average over all
permutations is also a solution, no worse, and in it every UPF of the site is the same. The per-UPF program
and the site-level program therefore have the same optimum.

Consequence: in a continuous model, intra-site moves are never needed. A site's capacity shrinks and grows
smoothly, and balance holds by construction. The intra-site moves in the simulator (fill-assist when a UPF
starts, evacuation when one closes) exist because a UPF is either on or off. They are an integrality cost.
The LP does not exempt them; it has no use for them. They reappear, counted by the simulator's own lifecycle
procedure, when the plan is replayed (§7).

### 6.2 What the oracle can do that online policies cannot

- **Steer arrivals ahead of time.** A region-class session lasts a day. Most sessions present at site 0 during
  the rush arrived in the day before it. The oracle can anchor them elsewhere as they arrive, with no moves at
  all. This is available even at `ρ = 0`.
- **Choose which sessions to move.** It moves long-lived, heavy sessions, the most relief per move.
- **Order UPFs exactly when needed.** No forecast error, no spin-up surprise.

### 6.3 A floor nobody can beat

Edge and pinned classes cannot leave their site. At site 0 they alone set a floor on the worst UPF's load during
the rush: `τ ≥ max_k Q_0^pinned(k) / 8`. The oracle reports this floor. If online policies are near it, the
remaining overload is structural.

### 6.4 p99 against peak

The paper's measure is the p99 over time of the worst UPF's UpfOI. The LP constrains every measured step, which
is the peak. Minimising a quantile exactly needs a binary "exempt this step" variable per step.

So the oracle bounds the **peak**: no policy can hold the peak at `τ` with fewer instance-hours than `O(τ)` (in
the fluid model). It does not bound p99 strictly. A run's peak is at least its p99, and a policy may run leaner,
overload for up to 1 % of the steps, and show a p99 below the oracle's level at the same instance-hours. The
saving available that way is small. Exempting 1 % of the 48 h window frees at most 29 min, during which at most
all 56 UPFs could be switched off:

```
H_peak(τ) − 0.01 · 48 h · 56  ≤  H_p99(τ)  ≤  H_peak(τ)          (27 UPF-hours, about 1.3 % of 2000)
```

Comparisons therefore report both: the peak, which the oracle bounds, and p99, which is the stabler statistic
(a run's peak is one sample out of about 17,000 steps and varies widely between seeds).

### 6.5 Continuous counts are optimistic

Real counts are integers of about 4–8 per site. A continuous `m_s` can sit exactly at `Q_s / τ`; an integer
count must round up. This alone makes the LP's instance-hours several percent lower than any real policy can
reach. §7 measures it.

## 7. From the bound to a comparable number

The LP gives a bound in a model with fractional UPFs and each site's load spread evenly. Three levels separate
what is unreachable from what is left on the table:

| Level | What it is | Role |
|---|---|---|
| **O-LP** | the program of §5 | lower bound on instance-hours at peak level `τ` |
| **O-INT** | integer serving counts for O-LP's placement (`integer_schedule`) | a feasible plan in the fluid model |
| **O-SIM** | the O-INT plan replayed in `upfsim` (`to_plan`, then the scripted controller and planner) | achievable; directly comparable: same metric code, same seeds |

Reading the gaps:

- O-LP to O-INT: the cost of integer UPFs and of the spin-up.
- O-INT to O-SIM: what the simulator adds to the plan (bursts, 10 s sampling, the lifecycle's transients).
- O-SIM to an online policy: what better information and planning could recover.

The optimum of the real (integer) problem lies between O-LP and O-SIM.

### 7.1 Integer counts (O-INT)

Rounding the LP's counts up each epoch makes them flap, and each change costs a boot or a drain. `integer_schedule`
instead plans the counts per site by dynamic programming over the count levels `1..slots`:

- `n(k) ≥ ceil(Q_s(k) / τ)` in every epoch, warm-up included (the LP leaves warm-up counts free, so its own
  counts there are arbitrary);
- a move up from any lower level costs the spin-up per booted UPF;
- a move down is at most one UPF per epoch (as the lifecycle allows) and costs the evacuation of its sessions at
  the move price `π`;
- each serving UPF costs one UPF-epoch.

The placement is the LP's; it is not re-solved for the integer counts. The schedule is optimal for that
placement, not proven optimal overall.

### 7.2 The plan and its replay (O-SIM)

`to_plan` writes a plan (`upfsim.scripted.Plan`): the counts, each requested a spin-up ahead, and the split of
new sessions over the sites. The replay matches the plan only if four things hold. Each was found by measuring
where the replay departed from the plan:

1. **Splits per hidden class and lifetime branch** (`Plan.class_shares`, applied by `Placer.place_by_class`). The
   oracle places by fluid type. A split averaged over a visible bundle sends the right number of arrivals away
   but not the long-lived ones, so the standing population at the home site ends up larger than planned.
2. **Evacuation stays in the site** (`lifecycle.evac_scope: site_only`). With the default (`site_first`) a
   closing UPF's sessions go to other sites when its own has no headroom, and a plan that runs every site at `τ`
   leaves none. The plan has no cross-site moves.
3. **Evacuation is spread by headroom below the plan's level** (`lifecycle.headroom_target: τ`). The default
   reference is 48; with every UPF already near or above it the headroom is nearly zero and the sessions land on
   one or two UPFs.
4. **Arrivals level the loads inside a site** (`place_by_class` fills the least loaded UPFs to a common level).
   The plan assumes a site's load is balanced.

The first and fourth use information no SMF has (the hidden class and branch of an arrival): they are legitimate
for a full-information reference, not for a policy. The second and third are lifecycle settings, also applied to
the online policies it is compared with (§8).

### 7.3 Bursts

The burst noise of a UPF slot is drawn from the seed (`traffic.burst[site, slot]`), so the oracle can read it,
but the burst load it causes is `√n · s₀ · ξ` for the `n` sessions of a class on the UPF: not linear in the
placement, so not a row of the LP. `predict` computes each UPF's load for a plan with the plant's own formula
and the seed's noise, at the simulator's 10 s steps. For the capped site the bursts and the finer steps add 1–2
points to the plan's level. `burst_margin` turns that into an allowance per site and epoch that `build` can
take off `τ`; it is not used in the results, because the correction is small and at `τ` near the floor it makes
the capped site infeasible.

## 8. Comparison protocol

As in the paper: at equal instance-hours, paired over the 10 seeds.

1. For each seed, take the reference's instance-hours at target 48, `H_ref` (REACT with JSQ; also MPC-D).
2. Solve `O(τ, π)` for a few values of `τ` (bisection) and find `τ*`, the level at which the oracle's
   instance-hours equal `H_ref`.
3. Report, per seed and as a paired mean with a 95 % interval: the policy's p99 minus `τ*` (plus the burst
   estimate until O-SIM exists), and the oracle's cross-site moves per session-day.
4. The three variants of §5: O-0, O-π and O-free.

## 9. Data, size and solver

**Data.** `extract` reads the run's own traffic source (the synthetic source of the seed, or the configuration's
trace): the initial population, the arrivals per hidden class and lifetime branch, and the activity of every
locality, at the simulator's steps, summed to 60 s epochs.

**Size.** Hidden classes and branches that agree on origin, eligible sites, mean rate and lifetime are merged
into fluid types (exact: they are interchangeable in every constraint), and each type's stock at its origin is
substituted out. For the capped site at 60 s epochs over 78 h (4,680 epochs): 1.16 million variables and 1.65
million rows without moves.

**Solver.** cuOpt's barrier on the GPU (`_solve`); one solve takes one to five minutes. Three measures make it
reliable:

- the objective is scaled to a largest coefficient of 1 (with costs of 0.017 and less the barrier stopped with
  numerical errors at tight tolerances, or returned a loose point);
- the presolve is varied. With cuOpt's default presolve the barrier can come within about 1% of the optimum, then
  lose dual feasibility and stop with a numerical error (seeds 2 and 6 at every level). Without a presolve the
  same models solve, in about three times the iterations; the Papilo presolve (`presolve = 1`) also solves them.
  The settings are tried in that order: default, none, Papilo;
- every answer is checked for constraint violation (`MAX_VIOL`) and duality gap (`MAX_GAP`); a failed check
  tries the next setting, and if all fail the status says so. There is no fallback to another solver.

A level `τ` below the floor has no plan; cuOpt reports that as a numerical error, so the study script solves the
floor first and skips such levels. HiGHS (`solver="ipm"`) remains for the small cases of the tests; at full size
it takes about two hours per solve.

**Cost of one seed.** Floor and four levels: 6 minutes of solves where the default presolve works and about 25
minutes where it does not, then the simulations (about 5 minutes for 16 on 14 workers).
