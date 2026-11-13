# Session migration in 3GPP and ETSI NFV: what exists and what is missing

A capability matrix for the lifecycle procedure studied in the paper (fill a new UPF with established sessions
on scale-out; drain and evacuate a retiring UPF on scale-in; move sessions on request), against the 3GPP and
ETSI NFV specifications, with the clauses read. Intended as a starting point for standards contributions.

Every clause number and quotation was read from the document listed in section 1 (text extracted from the
3GPP .docx or ETSI .pdf). Statements about documents not opened are avoided.

**Scope.** The paper says three capabilities are
absent "from the specifications we audited", meaning 3GPP SA2/CT4 and ETSI NFV as listed above. SA5
management specifications (TS 28.xxx: provisioning, performance assurance, closed-loop automation) were not
audited, so a management-plane trigger for fill or evacuation there is neither claimed absent nor present.
The requirement is also stated conditionally: it applies where UPF instances are separately selectable
anchor NFs; one logical UPF that redistributes sessions among its own execution instances (TS 23.501
§5.21.0) achieves the same within one vendor without new interfaces.

## 2. Capability matrix

Status: N = normative (TS), S = study conclusion only (TR), V = vendor/implementation-specific, M = missing.
"Home" is where the proposed extension would be specified.

| Operation | SSC mode | IP continuity | Existing clause(s) | Status | Proposed extension; home body |
|---|---|---|---|---|---|
| New-session placement weights (arrival weights p_ij) | all | n/a (new session) | TS 23.501 §6.3.3.3 (dynamic load, relative static capacity, NWDAF analytics, operator policy; Rel-20 adds Energy-Related NF profile attributes); TS 29.510 NFProfile `capacity` (relative weight), `priority`, `load`; TS 29.244 §6.2.3 Load Control Information; TS 23.288 §6.5 | N (inputs); V (algorithm, §6.3.3.1) | None needed. A planner sets weights through NRF `capacity`/`priority` or SMF local configuration. Optionally, a dynamic per-UPF weight set by an authorized consumer. 3GPP (CT4, TS 29.510) |
| Count scaling (boot/close UPFs) | n/a | n/a | NFV-SOL 003 §5.5.2.5 ScaleVnfRequest (SCALE_OUT/SCALE_IN); TS 23.501 §6.3.3.2 (OAM updates the SMF when "a UPF is instantiated or removed"); Kubernetes HPA | N (NFV), de facto (K8s) | None for the decision itself. ETSI NFV / Kubernetes |
| Intra-site move keeping IP (fill, evacuation, routine balance inside a site) | SSC 1 (also 2, 3) | kept | Between UPF NF instances, for IP sessions: none. Inside one NF instance: TS 23.501 §5.21.0 ("several execution instances in each location"), out of scope. Precedent: Ethernet PSA relocation, TS 23.502 §4.3.5.8, with load balancing as a trigger in TS 23.501 §5.6.10.2. Restoration on the same UPF: TS 23.527 §4.3.2 | M (between instances), V (within an instance) | A PSA relocation procedure for IP PDU sessions that keeps the UE address (N4 state transfer, N3/N9 tunnel switch with end markers, N6 route update for the address) or an address-pool handover between UPFs. 3GPP SA2 (TS 23.501/23.502), CT4 (TS 29.244) |
| Cross-site move / anchor change | SSC 2 (break), SSC 3 (make-before-break) | lost (new address); SSC 3 keeps the old one for a while | TS 23.501 §5.6.9.2.2–5.6.9.2.3; TS 23.502 §4.3.5.1–4.3.5.3; network-triggered release with reactivation, TS 23.501 §5.6.9.3 NOTE 2; local PSA/UL CL changes keep the address but not the anchor, TS 23.502 §4.3.5.4–4.3.5.7; TS 23.548 §6.3 | N | None for execution. The request interface (next row) should carry a scope (intra/cross-site) and a disruption budget. 3GPP |
| Load-driven relocation request by an outside planner | any (the SMF picks the procedure by SSC mode) | depends on the procedure | None. Nsmf services (TS 23.502 §5.2.8.1, V19.9.0/V20.3.0) have no such operation. Adjacent: AF influence on traffic routing (TS 23.501 §5.6.7.1, per UE/group/any UE, towards DNAIs); OAM-triggered SM-context transfer between SMF sets (TS 23.502 §4.26.5.3); load as a trigger inside the SMF (TS 23.501 §5.6.9.2.2, §5.6.10.2; TR 23.700-63 §6.8.2, example only) | M | A new Nsmf operation (e.g. a "RelocationRequest"): source UPF, target UPF or set, number of sessions or load amount, rate limit, scope, disruption budget; the SMF chooses which sessions and which procedure. Consumers: OAM/management function, NWDAF, planner. 3GPP SA2 + CT4 |
| Fill on scale-out (move load onto a new UPF) | SSC 1 needs the transparent move; SSC 2/3 can fill by release | kept only with the transparent move | None. NRF registration of a new UPF (TS 29.510) only affects new sessions. Release-based fill is possible with standard procedures (TS 23.502 §4.3.5.1; TS 23.501 §5.6.9.3 NOTE 2) | M (signal and semantics); N (release-based, with session breaks) | A fill request on the relocation interface ("bring UPF j' to the site's mean load at rate μ"), triggered by the management plane at the end of scale-out, for example as an NFV LCM coordination action at stage END. 3GPP (operation); ETSI NFV SOL 002 (coordination action) |
| Drain + evacuate on scale-in | SSC 1 needs the transparent move; any mode by release | kept only with the transparent move | Drain: TS 29.244 §6.2.7.3 Graceful Release Period (CP "should stop creating new PFCP sessions"); TS 29.510 NFStatus "UNDISCOVERABLE" + `shutdownTime`, §5.2.2.6.2 NOTE 2 ("may ... smoothly move the resources (e.g. PDU sessions)"); TS 23.502 §4.26.4. Release: TS 29.244 §6.2.8 (sessions deleted). NFV: SOL 003 §5.5.2.8 GRACEFUL terminate with timeout; SOL 002 §10.6.2–10.6.3 take-vnf(c)s-out-of-service (graceful Terminate/Operate, not named for Scale). K8s: PreStop, termination grace (30 s default), PDB. Rel-20 study: Energy State "SAVING ENERGY" not selectable (TR 23.700-67 §8.3; not yet in TS 23.501 V20.3.0) | N (drain and release); S (energy-state steering); M (evacuation by migration) | Define what the SMF does on UNDISCOVERABLE/shutdownTime or Graceful Release: evacuate at rate μ to named targets, then release the remainder at the deadline. Add a standardized LCM coordination action for SCALE (e.g. "evacuate VNFC instances") at stage START. 3GPP SA2/CT4 (SMF behaviour); ETSI NFV SOL 002/IFA 011 (coordination action); Kubernetes operator via PreStop plus a PDB-like budget on moves |

## 3. What a UPF "instance" is

> We call a UPF *instance* one 3GPP UPF network-function instance: an N4 (PFCP) endpoint with its own Node ID
> that the SMF selects and that acts as PDU Session Anchor (PSA) for the sessions placed on it, with dedicated
> capacity that the management plane powers on and off as a unit (one VNF or VNFC in NFV terms, or one
> pod group in Kubernetes). 3GPP allows one NF instance to be built from "several execution instances in each
> location" (TS 23.501 §5.21.0). Moves among those execution units are internal to the instance and invisible
> to the standard; our migrations are between instances, and so change the session's PSA.

Consequence: "transparent intra-site transfer" can be realized either (a) between UPF
NF instances, which needs a new 3GPP procedure, or (b) inside one large logical UPF per site whose execution
units scale independently, which needs no 3GPP change but makes scaling, fill and evacuation an internal
vendor function invisible to MANO and the SMF. The paper's argument for standardization is about (a), and
about the coordination needed for (b) to be interoperable.

## 4. Where the missing interfaces belong

- **The move itself belongs in 3GPP.** Only the SMF knows which sessions sit on which UPF, their SSC mode,
  which anchor owns the UE address, and their charging and QoS state. Only the SMF can run the procedures that
  move them (TS 23.502 §4.3.5, PFCP in TS 29.244). The relocation request is therefore a new SMF service
  operation (SA2 stage 2 in TS 23.501/23.502, CT4 stage 3). An address-keeping transfer between UPF instances
  touches N4, N3/N9 tunnels and UE address-pool ownership, so it is also SA2/CT4 work. 3GPP has standardized the
  control-plane analogue already: AMF planned removal (TS 23.501 §5.21.2.2), NF context transfer before an NF
  "can gracefully close" (TS 23.502 §4.26), and bulk moves of PFCP-session control within an SMF set
  (TS 23.527 §4.7). User-plane sessions have no equivalent.
- **The trigger belongs in the management plane (ETSI NFV, or Kubernetes operators).** The decision to scale,
  and so when to fill or evacuate, is a lifecycle decision (NFV-SOL 003 Scale VNF). ETSI NFV already has the
  hook: the VNF LCM Coordination interface lets the VNFM ask the VNF or EM to act before (START) or after (END)
  an operation, including SCALE (NFV-SOL 002 §10, §10.5.4.3; IFA 011 §7.1.16). Its standardized actions cover
  only taking a VNF or VNFCs out of service for graceful Terminate/Operate (SOL 002 §10.6.2–10.6.3).
  Kubernetes gives per-pod PreStop and a grace period (30 s by default) and PDBs that bound pod disruptions,
  but no notion of session moves. A UPF operator would call the 3GPP interface from these hooks.
- **The glue is two small additions.** (1) Standardized NFV coordination actions for SCALE, "fill" at END
  and "evacuate" at START, carrying a rate and a deadline. (2) Defined SMF behaviour on the existing NRF
  shutdown signal (UNDISCOVERABLE with shutdownTime, TS 29.510) and the PFCP Graceful Release Period: evacuate
  by migration where possible, release the rest at the deadline. Defining the management-side counterpart
  (an SA5 management service) is plausible, but no SA5 document was opened, so no clause is claimed.

## 1. Sources

3GPP documents come from `https://www.3gpp.org/ftp/Specs/archive/<series>/<spec>/<file>.zip`. The date is the
one printed on the cover page.

| Document | Version, release, date | URL | Used for |
|---|---|---|---|
| 3GPP TS 23.501, System architecture for the 5GS, Stage 2 | V19.9.0, Rel-19, 2026-09 | .../23_series/23.501/23501-j90.zip | §5.6.4, §5.6.9, §5.6.10.2, §5.21, §5.51, §6.3.3 |
| 3GPP TS 23.501 | V20.3.0, Rel-20, 2026-09 | .../23_series/23.501/23501-k30.zip | §5.51.7, §5.51.8, §6.3.3.3 (energy) |
| 3GPP TS 23.502, Procedures for the 5GS, Stage 2 | V19.9.0, Rel-19, 2026-09 | .../23_series/23.502/23502-j90.zip | §4.3.5.x, §4.15.4.5.6, §4.26, §5.2.8.1, §5.2.26 |
| 3GPP TS 23.502 | V20.3.0, Rel-20, 2026-09 | .../23_series/23.502/23502-k30.zip | §5.2.8.1 (SMF services, Rel-20) |
| 3GPP TS 29.244, PFCP (Interface between CP and UP nodes), Stage 3 | V19.6.0, Rel-19, 2026-06 | .../29_series/29.244/29244-j60.zip | §5.18, §5.22, §6.2.3, §6.2.4, §6.2.7, §6.2.8 |
| 3GPP TS 29.510, NRF services, Stage 3 | V19.8.0, Rel-19, 2026-09 | .../29_series/29.510/29510-j80.zip | NFProfile capacity/load/priority, NFStatus, shutdownTime |
| 3GPP TS 29.510 | V20.1.0, Rel-20, 2026-09 | .../29_series/29.510/29510-k10.zip | energyPriority |
| 3GPP TS 23.288, NWDAF, Stage 2 | V19.8.0, Rel-19, 2026-09 | .../23_series/23.288/23288-j80.zip | §6.5 NF load analytics, Table 6.5.2-2 |
| 3GPP TS 29.564, UPF services, Stage 3 | V19.7.0, Rel-19, 2026-06 | .../29_series/29.564/29564-j70.zip | Nupf_EventExposure exists (title and OpenAPI file only) |
| 3GPP TS 23.527, Restoration procedures | V19.5.0, Rel-19, 2025-12 | .../23_series/23.527/23527-j50.zip | §4.3.2, §4.3.3, §4.7 |
| 3GPP TS 23.548, 5GS enhancements for edge computing | V19.5.0, Rel-19, 2025-12 | .../23_series/23.548/23548-j50.zip | §6.3.1 edge relocation |
| 3GPP TR 23.700-63, Study on UPF enhancement for Exposure and SBA; Phase 2 | V19.0.0, Rel-19, 2024-06 | .../23_series/23.700-63/23700-63-j00.zip | §5.2.1, §6.8.2 (Sol. #8), §8.2 |
| 3GPP TR 23.700-66, Study on Energy Efficiency and Energy Saving | V19.0.0, Rel-19, 2024-09 | .../23_series/23.700-66/23700-66-j00.zip | §5.3.1 (KI#3), §8.3 |
| 3GPP TR 23.700-67, Study on Energy Efficiency and Energy Saving; Phase 2 | V20.0.0, Rel-20, 2025-12 | .../23_series/23.700-67/23700-67-k00.zip | §5.3 (KI#3), §8.3 |
| ETSI GS NFV-SOL 003 (Or-Vnfm RESTful APIs) | V5.4.1, 2026-04 | https://www.etsi.org/deliver/etsi_gs/NFV-SOL/001_099/003/05.04.01_60/ | §5.5.2.5 ScaleVnfRequest, §5.5.2.8 TerminateVnfRequest |
| ETSI GS NFV-SOL 002 (Ve-Vnfm RESTful APIs) | V5.4.1, 2026-03 | https://www.etsi.org/deliver/etsi_gs/NFV-SOL/001_099/002/05.04.01_60/ | §10 VNF LCM Coordination interface, §10.5.4.3, §10.6 |
| ETSI GS NFV-IFA 011 (VNF descriptor and packaging) | V5.4.1, 2026-02 | https://www.etsi.org/deliver/etsi_gs/NFV-IFA/001_099/011/05.04.01_60/ | §7.1.16 LCM coordination information elements |
| ETSI GS NFV-MAN 001 | V1.1.1, 2014-12 | https://www.etsi.org/deliver/etsi_gs/NFV-MAN/001_099/001/01.01.01_60/ | Annex B.4 VNF instance scaling flows |
| ETSI GS NFV-IFA 007 | V5.3.1, 2025-08 | https://www.etsi.org/deliver/etsi_gs/NFV-IFA/001_099/007/05.03.01_60/ | downloaded; not needed (SOL 003 is the stage-3 form) |
| Kubernetes docs, Pod Lifecycle | last modified 2026-10-28 | https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/ | graceful termination, 30 s default |
| Kubernetes docs, Container Lifecycle Hooks | last modified 2026-02-19 | https://kubernetes.io/docs/concepts/containers/container-lifecycle-hooks/ | PreStop |
| Kubernetes docs, Disruptions | last modified 2026-10-31 | https://kubernetes.io/docs/concepts/workloads/pods/disruptions/ | PodDisruptionBudget |
| Kubernetes docs, Horizontal Pod Autoscaling | last modified 2026-08-03 | https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/ | tolerance 0.1, scale-down window 300 s |
| Karpenter docs, Disruption | accessed 2026-11-11 | https://karpenter.sh/docs/concepts/disruption/ | taint and drain |
| Kubernetes Cluster Autoscaler FAQ | accessed 2026-11-11 | https://github.com/kubernetes/autoscaler/blob/master/cluster-autoscaler/FAQ.md | PDB blocks node removal |
| Cisco Ultra Cloud Core 5G SMF Configuration Guide, "Load-based Selection of UPF" | Release 2020.02, page updated 2020-07-10 | https://www.cisco.com/c/en/us/td/docs/wireless/ucc/smf/b_SMF/b_SMF_chapter_0100110.html | vendor practice (quotes from a web extract; the page blocks direct download) |
| Colocrese, Mohan, Iosifidis, Kuipers, "Elastic UPF Selection for NextG Cellular Networks" | PDF from the authors' site | https://www.nitindermohan.com/documents/2026/pubs/sec26-elastic-upf.pdf | operator practice |

Not opened: ETSI MEC White Paper 28, any SA5 (TS 28.xxx) management specification, and vendor documents on
UPF state replication or pooled addresses.

