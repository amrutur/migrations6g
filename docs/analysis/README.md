# Analysis of the paper's runs

The paper's configurations and the code that turns their results into the paper's numbers. The simulator package
keeps the general tools: `upfsim.analysis.frontier` (paired comparisons at equal instance-hours),
`upfsim.analysis.tuning` and `upfsim.analysis.oracle`.

```
configs/paper2/v6, v6_1   the paper's sweeps (tier lists for a cluster; extra/: single-machine scripts)
configs/paper2/v6_2       the capped edge site with slot-aware placement (run on release 2.0.0)
paper2/v6.py              every number in the paper, from the saved results
paper2/params_table.py    the paper's parameter table, from the resolved configurations
paper2/mixed_fleet.py     mixed fleet: energy at equal p99
paper2/bound.py           an offline bound on instance-hours (superseded by upfsim.analysis.oracle)
tools/convert_old_configs.py   the conversion of the 1.0.0 configuration keys, used by make_configs.py
```

Run from the repository root:

```bash
python docs/analysis/paper2/v6.py > paper/results_report.md
python -m upfsim run docs/analysis/configs/paper2/v6/tier2/capped_place_v6s10.yaml --workers 30
python -m pytest docs/analysis/paper2
```

The configurations are those of release 1.0.0 converted to the traffic and topology keys; they resolve to the
same scenarios. The conversion renamed these sweep axes, as they appear in a result row's `job`:

| 1.0.0 | 2.0.0 |
|---|---|
| `world.dwell` (only its first element, the short share, is swept) | `traffic.lifetime.short_share` |
| `world.cpu_spread` | `traffic.cpu_spread` |
| `world.beta` | `traffic.profile.beta` |
| `world.heaviness_redraw_h` | `traffic.heaviness.redraw_h` |
| `rush.ramp_min` | `traffic.events.0.ramp_min` |

`paper2/v6.py` reads the 1.0.0 names, because it analyses the saved results. To analyse a rerun made with this
release, rename its `axes=` arguments as above.
