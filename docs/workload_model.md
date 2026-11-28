# Workload model

What `upfsim` simulates as demand, and where each parameter comes from. Every parameter is in
`sim/configs/traffic/paper2.yaml` and `sim/configs/defaults.yaml`; the paper's values are in its Table VIII. Labels in the last column:

- **measured (source)**: the value is reported by the cited study;
- **fitted**: we fitted it to a public dataset;
- **choice**: a modelling choice, motivated by the cited observations where given, and varied in the paper's
  sensitivity runs where noted.

## Structure

- **Sites, UPFs, classes.** Four sites with up to 16 UPF slots each. Session classes (internet, IoT,
  short-lived, voice, XR, enterprise) are replicated per site, with eligibility region, neighbour or local
  (nine eligibility groups).
- **Sessions.** Each class's sessions arrive as a Poisson process whose rate follows the daily cycle. A session
  stays on its anchor UPF until it ends or is moved. Its lifetime is drawn from a two-branch hyperexponential:
  a long, always-on branch and a short branch; the branch is hidden from every decision maker.
- **Heaviness.** Each session has a lifelong multiplier of its class's per-session throughput (lognormal, mean
  1), discretized into four types by quantile. Planners learn a session's type only from usage reports,
  which arrive with a delay (5 min by default).
- **Daily cycle.** A class's demand swings by a peak-to-trough ratio R over the day; a share β of the
  log-swing is in the number of sessions and the rest in the per-session rate. So most of the daily swing
  happens to sessions already anchored, which is why a new UPF relieves its peers only if sessions are moved
  into it.
- **Noise and bursts.** Per-session activity has a slow component (Ornstein-Uhlenbeck in log space, correlated
  across localities) and fast on/off bursts; a UPF's load fluctuates around its mean.
- **Rush.** Site 0 has an unannounced 2× rush for two hours on the second day (a step, or a 15 or 30 min ramp).
- **Load.** A UPF's UpfOI combines its session count and its throughput, each relative to capacity:
  UpfOI = 100 (0.4 sessions/capacity + 0.6 throughput/capacity).

Weighting the arrival shares by mean lifetime gives the live population: with the defaults, 99.5 % of live
sessions are long ones; even with 98 % short arrivals, half are.

## Parameters

| Parameter | Value | Basis | Label |
|---|---|---|---|
| Daily peak-to-trough ratio R | 6 | network and gateway daily swings of about 6–7× (Bulut & Szymanski, ICC Workshops 2015; Peng et al. 2011) | choice, motivated |
| Share of the log-swing in session count β | 0.1 (varied 0–0.35) | gateway session counts vary by about ±8 % while throughput swings 6–7× (Bulut & Szymanski); active-user counts vary less than traffic (Garcia et al. 2015, active TCP users, a different population from PDU sessions) | choice, motivated |
| Long-branch arrival share and mean lifetime | 0.8, 24 h exponential (varied) | phones are registered about 98 % of the time (Meng et al. 2022), so PDU sessions persist; no public PDU-session lifetime data identify the mean | choice |
| Short-branch arrival share and mean lifetime | 0.2, 30 min exponential (lifetime regimes: short share 0.98, 1.0) | a measured median GTP-tunnel duration of about 30 min in an IPX roaming sample (Lutu et al. 2021); an exponential with a 30 min mean has a 21 min median | choice, motivated |
| Heaviness σ | 1 (lognormal; 4 types; the heaviest 10 % of sessions carry 39 % of throughput) | per-user volumes are highly unequal, e.g. over 30 % of bytes from the top 1 % of users in older data (Jin et al. 2012); σ = 1 is our session-level choice | choice, motivated |
| Activity noise, slow | τ 12.6 h, s.d. 0.116 (log) | fitted to the Telecom Italia Big Data Challenge Milan dataset (days 1–14) | fitted |
| Activity noise, fast; locality correlation | 60 s bursts; 0.9 | — | choice |
| Usage-report delay | 5 min (varied 0–15 min) | PFCP usage-reporting cadence is operator-configured | choice |
| UPF spin-up | 2 min (varied 1–15 min) | cloud-native UPF scale-out measurements (cited in the paper) | measured (source), rounded |
| Migration rate limit per source UPF | 1000 sessions/s (varied 10–1000) | — | choice |
| UpfOI weights | 0.4 sessions, 0.6 throughput | — | choice |

Only ratios of rate to capacity enter UpfOI, so absolute per-session rates are set together with the UPF
capacities (about 50,000 sessions per UPF at mean load; four UPFs per site carry the mean load at 55 %).

## What is not modelled

Signalling load and reconnect delay of forced re-establishment, per-move state size and make-before-break
occupancy, buffered or lost traffic during a move, UE mobility and handover, and day-to-day persistence of a
user's heaviness. The paper's conclusions are conditional on these simplifications.
