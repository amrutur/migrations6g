"""Constants shared by the simulator: UpfOI weights, UPF lifecycle states, region and class definitions."""
import numpy as np

W_S, W_T = 0.4, 0.6              # UpfOI = 100 (W_S N/s_cap + W_T T/t_cap)
OFF, BOOT, SERVE, DRAIN, EVAC = 0, 1, 2, 3, 4   # UPF lifecycle states

# Region and session classes (from the v3 regime study, studies/upfsel_world.py)
SITES, UPF_PER_SITE = 4, 4
SITE_W = np.array([1.4, 1.0, 0.9, 0.7])
#           name        share  mean m  on-frac q  corr [s]  hold [h]  eligibility  critical
TYPES = [("internet",   0.50,  1.0,    0.15,      15.0,     24.0,     "region",    False),
         ("iot",        0.15,  0.05,   0.05,      30.0,     24.0,     "region",    False),
         ("short",      0.15,  1.0,    0.50,      10.0,     1 / 6,    "region",    False),
         ("voice",      0.05,  0.1,    0.40,      2.0,      24.0,     "neigh",     True),
         ("xr",         0.10,  6.0,    0.90,      1.0,      2.0,      "edge",      True),
         ("enterprise", 0.05,  2.0,    0.10,      60.0,     24.0,     "pinned",    False)]
SESS_PER_UPF = 50_000          # sessions per UPF instance (vendor lab: 100 K-400 K per server)
HEAVY_FRAC, HEAVY_SHARE = 0.01, 0.30
