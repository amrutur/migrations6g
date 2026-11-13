"""Interface registry: every point where a simulated decision maker acts on, or learns from, the network.

Each entry is tagged with its standards status, so the open-source release shows exactly which operations the
simulator takes from existing specifications and which ones it assumes and proposes for standardization:

    STANDARD                  normative text exists (TS / GS clause cited); the simulator models its use. Where the
                              standard leaves the algorithm or rate to the implementation, `note` says so.
    STANDARD-PARTIAL          some of it is normative, some is missing; `gap` says which part is missing.
    DRAFT-STANDARD-PROPOSAL   not specified anywhere we could verify; the simulator assumes it, and the post-paper
                              phase drafts it (docs/Phase_3_Standardization_Plan.md, items I1-I4).

The code carries a marker comment "[IF:<id>]" at each place an interface is exercised; tests/test_interfaces.py
checks that markers and registry agree. Clause numbers come from docs/paper2/standards_audit.md (documents opened
2026-11-11: TS 23.501 V19.9.0 / V20.3.0, TS 23.502 V19.9.0, TS 29.244 V19.6.0, TS 29.510 V19.8.0, TS 23.288
V19.8.0, TS 23.527 V19.5.0, NFV-SOL 002 / 003 V5.4.1). An entry marked "to verify" cites no clause yet.

    python -m upfsim interfaces          # print the registry as a Markdown table
"""
from __future__ import annotations

from dataclasses import dataclass, field

STANDARD, PARTIAL, PROPOSAL = "STANDARD", "STANDARD-PARTIAL", "DRAFT-STANDARD-PROPOSAL"


@dataclass(frozen=True)
class Interface:
    id: str
    name: str
    status: str
    owner: str                      # who executes it in a 3GPP / NFV deployment
    clauses: tuple = ()             # normative or study references (empty for a pure proposal)
    sim: str = ""                   # where the simulator models it
    params: tuple = ()              # config keys that set the quantities a specification would fix
    note: str = ""
    gap: str = ""                   # what is missing (PARTIAL, PROPOSAL)
    proposal: str = ""              # Phase 3 item it feeds (I1-I4)
    extra: dict = field(default_factory=dict)


REGISTRY = {i.id: i for i in [
    # ---------------------------------------------------------------- standard
    Interface("S1", "UPF selection for a new PDU session", STANDARD, "SMF",
              ("TS 23.501 §6.3.3.1", "TS 23.501 §6.3.3.3"),
              "smf.SMF.choose", ("information.smf", "policy keys (SMF selection rule)"),
              note="inputs are normative (dynamic load, relative static capacity, NWDAF analytics); the selection "
                   "algorithm is deployment-specific (§6.3.3.1)"),
    Interface("S2", "Selection weights and priorities from an outside planner", STANDARD, "NRF profile / OAM -> SMF",
              ("TS 29.510 NFProfile capacity, priority, load", "TS 23.501 §6.3.3.3"),
              "smf.SMF.apply (Advisory.shares, site_shares, bias)", ("policy keys (advisory planners)",),
              note="the lever is standard; updating it every epoch (minutes) is beyond its usual use, and the SMF's "
                   "rule for tracking weights per arrival (deficit) is our assumption",
              proposal="I4"),
    Interface("S3", "Per-UPF load report to the SMF", STANDARD, "UPF -> SMF (N4)",
              ("TS 29.244 §6.2.3",),
              "engine: SMF views block (PFCP load snapshot + own placements)",
              ("information.report_period_s", "information.smf", "information.obs_err"),
              note="Load Control Information is optional and piggybacked at an implementation-specific rate; "
                   "modelled as a report every tau s"),
    Interface("S4", "Per-session usage reports (throughput, hence heaviness)", STANDARD, "UPF -> SMF (N4)",
              ("TS 29.244 usage reporting (URR); clause to verify",),
              "engine.believed, engine.est_load, usage-report block", ("information.usage_report_delay_s",
                                                                       "information.mode"),
              note="report-mode information: sessions younger than d_u count at the class mean"),
    Interface("S5", "Per-UPF load to analytics and planners", STANDARD, "SMF -> NWDAF -> consumer",
              ("TS 23.288 §6.5", "TS 23.502 §5.2.26 (UPF event exposure, per-session data)"),
              "engine: Obs handed to planners and count controllers (epoch means)", ("time.epoch_s",),
              note="NF load analytics carry UPF load reported via the SMF; whether minute granularity is "
                   "available is to verify (Phase 3 W-G)", proposal="I4"),
    Interface("S6", "UPF count scaling (scale-out / scale-in)", STANDARD, "management plane (NFV / Kubernetes)",
              ("NFV-SOL 003 §5.5.2.5 ScaleVnfRequest", "TS 23.501 §6.3.3.2"),
              "engine: count controller block (BOOT / DRAIN transitions); count.*", ("spinup_s", "controllers.*")),
    Interface("S7", "Drain: close a UPF to new sessions", STANDARD, "UPF / NRF -> SMF",
              ("TS 29.244 §6.2.7.3 Graceful Release Period", "TS 29.510 NFStatus UNDISCOVERABLE + shutdownTime",
               "TS 23.502 §4.26.4"),
              "engine: DRAIN state (not eligible for arrivals), drain by attrition", ("lifecycle.drain_min",),
              note="TS 29.510 lets consumers 'smoothly move the resources (e.g. PDU sessions)' but does not say how"),
    Interface("S8", "Forced re-establishment (network release with reconnect)", STANDARD, "SMF",
              ("TS 23.501 §5.6.9.3 NOTE 2", "TS 23.502 §4.3.5.1 (SSC mode 2)", "TS 29.244 §6.2.8"),
              "engine: evacuation by re-establishment, forced re-establishment when stuck, fmove with fill_release",
              ("lifecycle.evac_release", "lifecycle.fill_release", "lifecycle.preset"),
              note="one session break (new address) per re-established session, unlike attrition (sessions ending on their "
                   "own) and unlike a transparent move; the standards-only lifecycles use it"),
    Interface("S9", "Cross-site anchor change", STANDARD, "SMF",
              ("TS 23.501 §5.6.9.2.2-3 (SSC mode 2 / 3)", "TS 23.502 §4.3.5.1-4.3.5.3"),
              "engine.move when source and receiver sites differ (counted in mig_x)",
              ("lifecycle.evac_scope", "planners.*.cross_budget", "planners.twotier.lam_cross"),
              note="execution is standard and changes the UE's address; an outside trigger for it is I1"),
    # ---------------------------------------------------------------- partly standard
    Interface("I3b", "Evacuate a retiring UPF on scale-in", PARTIAL, "management plane + SMF",
              ("TS 29.510 NFStatus UNDISCOVERABLE + shutdownTime", "TS 29.244 §6.2.7.3",
               "NFV-SOL 002 §10.6 (take VNF / VNFCs out of service)"),
              "engine: EVAC state, waterfill", ("lifecycle.mu", "lifecycle.evac_scope", "lifecycle.drain_min"),
              gap="the shutdown signal and graceful release exist; what the SMF does with the sessions (migrate at "
                  "rate mu to named receivers, then re-establish the rest at the deadline) is unspecified",
              proposal="I3"),
    # ---------------------------------------------------------------- proposals
    Interface("I1", "Relocation request: move N sessions (or an amount of load) off a UPF", PROPOSAL,
              "consumer (management plane, NWDAF, planner) -> SMF (new Nsmf operation)",
              ("near misses: TS 23.501 §5.6.7 (AF influence), TS 23.502 §4.26.5.3, TS 29.510 shutdownTime",),
              "Advisory.migrate -> engine.reconcile (routine migrations: +GM, TWO-TIER+M)",
              ("policy@rho (budget)", "lifecycle.mu", "lifecycle.mu_global", "lifecycle.mu_recv",
               "planners.*.cross_budget"),
              gap="Nsmf services (TS 23.502 §5.2.8.1) have no operation to relocate sessions on request",
              proposal="I1"),
    Interface("I2", "Transparent intra-site transfer (anchor moves, UE address kept)", PROPOSAL, "SMF + UPFs (N4)",
              ("precedent: TS 23.502 §4.3.5.8 (Ethernet PSA relocation)", "TS 23.501 §5.21.0 (execution instances)"),
              "engine.move when source and receiver share a site (assumption A2: free apart from the rate limit)",
              ("lifecycle.mu",),
              gap="no procedure moves an IP session's anchor between UPF instances keeping the address",
              proposal="I2"),
    Interface("I3a", "Fill a new UPF on scale-out", PROPOSAL, "management plane -> SMF",
              ("hook: NFV-SOL 002 §10 LCM coordination (no standardized fill action)",),
              "engine: fill-assist block, fmove", ("lifecycle.fill_assist", "lifecycle.fill_rule",
                                                   "lifecycle.fill_tol", "lifecycle.mu"),
              gap="nothing tells the SMF to move load onto a new UPF; NRF registration affects new sessions only",
              proposal="I3"),
    Interface("I3c", "Scale-in feasibility and refusal", PROPOSAL, "SMF -> management plane",
              (), "engine: scale-in victim test (n_refused)", ("lifecycle.headroom_target",),
              gap="no feedback from the SMF that a UPF cannot be evacuated without overloading its peers",
              proposal="I3"),
]}


def markdown():
    rows = ["| Id | Interface | Status | Owner | Clauses | Simulator | Parameters |", "|---|---|---|---|---|---|---|"]
    for i in sorted(REGISTRY.values(), key=lambda i: (i.id[0] != "S", len(i.id), i.id)):
        rows.append(f"| {i.id} | {i.name} | {i.status} | {i.owner} | {'; '.join(i.clauses) or '—'} | {i.sim} | "
                    f"{', '.join(i.params) or '—'} |")
    return "\n".join(rows)


def main(argv=None):
    print(markdown())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
