"""Instance-count controllers (one per site): REACT, HPA, the MPCs (MPC-E = MPCCount, MPC-D = MPCDist), margins,
and the standards-only variants SLOW / RATCHET (SlowIn).

Interface (CountController): initial(w) -> (M,) bool mask of the UPFs serving at the start; decide(obs, w) ->
upfsim.decisions.Decision (its counts part: serving UPFs wanted per site), with obs a upfsim.obs.CountObs
(measurements only) and w the Scenario (topology and traffic spec: what an operator knows). A controller may also
return placement advice in the same Decision (MPC-J)."""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from .constants import BOOT, SERVE
from .decisions import CountDecision, Decision
from .forecast import CalendarModel, site_localities, site_ratios
from .mpc_core import ScalingConfig, plan_mpc
from .world import _site_max

START = 4                        # UPFs serving per site at the start


class CountController:
    """Base of the count controllers: serving(obs, w) -> {site: count}; decide wraps it as a Decision."""

    def decide(self, obs, w):
        return Decision(counts=CountDecision(self.serving(obs, w)))


def n_sites(w):
    return int(w.upf_site.max()) + 1


def site_slots(w, s):
    """UPF slots at site s (the pool size; usable slots may be fewer, see Scenario.site_slots)."""
    return int((w.upf_site == s).sum())


class Fixed(CountController):
    name = "fixed"

    def __init__(self, per_site=START):
        self.k = per_site

    def initial(self, w):
        on = np.zeros(w.M, bool)
        for s in range(n_sites(w)):
            on[np.where(w.upf_site == s)[0][: self.k]] = True
        return on

    def serving(self, obs, w):
        return {}


class Reactive(Fixed):
    def __init__(self, target=70.0, start=START):
        super().__init__(start); self.target = target; self.name = f"reactive({target:g})"

    def _need(self, lm, serving, w, site, scale=1.0):
        js = np.where((w.upf_site == site) & serving)[0]
        tot = float(lm[js].sum()) * scale
        return max(1, min(site_slots(w, site), math.ceil(tot / self.target)))

    def serving(self, obs, w):
        return {s: self._need(obs.load, obs.carrying, w, s) for s in range(n_sites(w))}


class HPA(Reactive):
    def __init__(self, target=70.0, tol=0.1, window=5, start=START):
        super().__init__(target, start); self.tol, self.window = tol, window; self.name = f"hpa({target:g})"
        self.hist = {}

    def serving(self, obs, w):
        lm, serving = obs.load, obs.carrying
        out = {}
        for s in range(n_sites(w)):
            js = np.where((w.upf_site == s) & serving)[0]
            m = len(js); util = float(lm[js].mean()) if m else 0.0
            ratio = util / self.target
            d = m if abs(ratio - 1) <= self.tol else max(1, min(site_slots(w, s), math.ceil(m * ratio)))
            self.hist[s] = (self.hist.get(s, []) + [d])[-self.window:]
            out[s] = d if d >= m else max(self.hist[s])
        return out


class Predictive(Reactive):
    def __init__(self, target=70.0, lead=180.0):
        super().__init__(target); self.lead = lead; self.name = f"predictive({target:g})"

    def serving(self, obs, w):
        t, lm, serving = obs.t, obs.load, obs.carrying
        out = {}
        f0 = w.modulation(t); f1 = w.modulation(t + self.lead)
        for s in range(n_sites(w)):
            cs = np.isin(w.locality, site_localities(w)[s])
            # per-site load growth from the known calendar shape and scheduled events (load ~ presence x intensity)
            g = float(((f1[0] * f1[1])[cs]).mean() / max(((f0[0] * f0[1])[cs]).mean(), 1e-9))
            out[s] = max(self._need(lm, serving, w, s, scale=max(g, 1.0)), self._need(lm, serving, w, s))
        return out


def tail_steps(H, tail_h=6.0, block_min=15.0, epoch=60.0, samples=3):
    """Step schedule shared by both MPC controllers: fine steps h = 1..H (1 epoch each), then coarse blocks of
    block_min out to tail_h hours from now (move-blocking). Returns [(dur_epochs, [sample offsets in epochs])];
    a block's overload is scored at its worst sample."""
    steps = [(1.0, [float(h)]) for h in range(1, H + 1)]
    end, blk = tail_h * 3600.0 / epoch, block_min * 60.0 / epoch
    t0 = float(H)
    while t0 < end - 1e-9:
        t1 = min(t0 + blk, end)
        steps.append((t1 - t0, list(np.linspace(t0 + (t1 - t0) / samples, t1, samples))))
        t0 = t1
    return steps


class MPCCount(CountController):
    """Receding-horizon instance count per site (the paper's Eq. 3 planner, `plan_mpc`), on session-level
    observations. Site demand K = sum of measured UpfOI over serving UPFs (so balanced UpfOI = K / m); the
    horizon trajectory scales K by the known calendar profile (count x activity factor), the same information
    the greedy Predictive controller uses -- no oracle on noise or rushes. Instances still booting are taken
    from the simulator's lifecycle state, so requests are not doubled."""

    def __init__(self, target=48.0, H=8, spinup=120.0, epoch=60.0, w_over=10.0, lam_inst=0.25, lam_switch=1.0,
                 slots=8, start=4, m_min=1, tail_h=6.0, model=None, block_min=15.0):
        self.target, self.H, self.epoch, self.tail_h, self.block_min = target, H, epoch, tail_h, block_min
        self.L = max(1, int(np.ceil(spinup / epoch)))
        self.w_over, self.lam_inst, self.lam_switch = w_over, lam_inst, lam_switch
        self.slots, self.start, self.m_min = slots, start, m_min
        self.model = model                                   # None -> CalendarModel (oracle reference)
        self.name = f"mpc({target:g})"

    def initial(self, w):
        return np.array([i % self.slots < self.start for i in range(w.M)])

    def serving(self, obs, w):
        t, lm, serving = obs.t, obs.load, obs.carrying
        st, t_ready = obs.state, obs.t_ready
        H = max(self.H, self.L + 2)
        if self.model is None:
            self.model = CalendarModel(w, self.epoch)
        self.model.observe(obs.usage)
        out = {}
        for s in range(int(w.upf_site.max()) + 1):
            smax = _site_max(w, s, self.slots)
            cfg = ScalingConfig(s_cap=1.0, t_cap=1.0, m0=self.m_min, m_max=smax, threshold=60.0,
                                target=self.target, latency=self.L)
            js = np.where((w.upf_site == s) & serving)[0]               # carrying sessions (incl. draining)
            m_avail = int(((w.upf_site == s) & (st == SERVE)).sum())
            Ks0 = float(obs.load_session[js].sum()); Kt0 = max(float(lm[js].sum()) - Ks0, 0.0)
            K0 = Ks0 + Kt0
            steps = tail_steps(H, self.tail_h, block_min=self.block_min, epoch=self.epoch) if self.tail_h else \
                [(1.0, [float(h)]) for h in range(1, H + 1)]
            xs_all = [x for _, xs in steps for x in xs]
            cr, car = site_ratios(self.model, w, t, s, xs_all, obs.usage)
            Kx = Ks0 * cr + Kt0 * car; K = [K0]; i = 0
            for _, xs in steps:
                K.append(float(Kx[i: i + len(xs)].max())); i += len(xs)
            K = np.array(K)
            dur = np.array([1.0] + [d for d, _ in steps])
            boot = np.where((w.upf_site == s) & (st == BOOT))[0]
            land = [int(np.ceil((t_ready[j] - t) / self.epoch)) for j in boot]
            base = np.full(len(K), float(m_avail))
            for i, (_, xs) in enumerate(steps, 1):
                base[i] = m_avail + sum(1 for x in land if x <= xs[-1])
            req, drop = plan_mpc(K, base, m_avail, self.L, cfg, lam_inst=self.lam_inst,
                                 lam_switch=self.lam_switch, w_over=self.w_over, drop_rounding="ceil", dur=dur)
            out[s] = int(np.clip(m_avail + len(boot) + req - drop, self.m_min, smax))
        return out


class Margin:
    """Empirical margin: upper quantile of (realised worst UPF over the next epoch - the controller's own
    predicted worst UPF for that epoch), over a rolling window, per site, clipped at 0."""

    def __init__(self, q=0.9, window=60):
        self.q, self.window, self.hist, self.pred = q, window, {}, {}

    def update(self, s, realised):
        if s in self.pred:
            self.hist.setdefault(s, []).append(realised - self.pred[s])
            self.hist[s] = self.hist[s][-self.window:]

    def value(self, s):
        h = self.hist.get(s, [])
        return max(0.0, float(np.quantile(h, self.q))) if len(h) >= 5 else 0.0


class WithMargin(CountController):
    """Wrap a balanced-load controller (Reactive / HPA from upfsel_count): its predicted worst UPF is the
    balanced load K / m; its target is lowered by the empirical margin of that prediction."""

    def __init__(self, ctrl, q=0.9, window=60):
        self.c, self.m = ctrl, Margin(q, window)
        self.name = ctrl.name + f"+m{int(q * 100)}"
        self.base_target = ctrl.target

    def initial(self, w):
        return self.c.initial(w)

    def serving(self, obs, w):
        lm, serving = obs.load, obs.carrying
        sites = range(int(w.upf_site.max()) + 1)
        for s in sites:
            js = np.where((w.upf_site == s) & serving)[0]
            if len(js):
                self.m.update(s, float(obs.load_max[js].max()))
        # lowering the target by the margin == inflating the site's measured load by target / (target - margin)
        lm2 = lm.copy()
        for s in sites:
            mg = min(self.m.value(s), 0.5 * self.base_target)
            lm2[w.upf_site == s] *= self.base_target / (self.base_target - mg)
        out = self.c.serving(dataclasses.replace(obs, load=lm2), w)
        for s in sites:
            js = np.where((w.upf_site == s) & serving)[0]
            d = max(out[s], 1)
            self.m.pred[s] = float(lm[js].sum()) / d if len(js) else 0.0
        return out


class MPCDist(CountController):
    """Receding-horizon instance count per site on the CURRENT per-UPF load distribution.

    Prediction for count a at horizon h (epochs), per UPF j:
      existing sessions   session term x survival S(h); throughput term x S(h) x calendar activity ratio --
                          so the current (uneven) distribution is kept and grows in proportion;
      new sessions        the predicted site total minus the projected existing load, spread evenly over a;
      scale-in (a < m)    the fewest-session UPFs are removed; their projected load is spread over the rest in
                          proportion to headroom to the target (the simulator's water-filling evacuation);
      scale-out (a > m)   new UPFs start empty; with fill-assist, load moves from above-mean UPFs into them.
    Cost per step: w_over (worst + margin - target)_+ + lam_inst a; per transition lam_sw |da| + lam_mig x
    (sessions migrated, in thousands). Solved exactly over integer trajectories by a trellis DP; requests cannot
    land before the spin-up (states above committed capacity removed for h < L). Known-calendar forecast only."""

    def __init__(self, target=48.0, H=60, spinup=120.0, epoch=60.0, w_over=10.0, lam_inst=0.25, lam_switch=1.0,
                 lam_mig=0.05, slots=8, start=4, m_min=1, margin_q=0.9, window=60, tail_h=6.0, model=None,
                 vectorized=True, block_min=15.0):
        self.vectorized = vectorized                         # False = the original per-sample loop (reference)
        self.target, self.H, self.epoch, self.tail_h, self.block_min = target, H, epoch, tail_h, block_min
        self.model = model                                   # None -> CalendarModel (oracle reference)
        self.L = max(1, int(np.ceil(spinup / epoch)))
        self.w_over, self.lam_inst, self.lam_switch, self.lam_mig = w_over, lam_inst, lam_switch, lam_mig
        self.slots, self.start, self.m_min = slots, start, m_min
        self.margin = Margin(margin_q, window) if margin_q else None
        self.name = f"mpc-dist({target:g})" + (f"+m{int(margin_q * 100)}" if margin_q else "")

    def initial(self, w):
        return np.array([i % self.slots < self.start for i in range(w.M)])

    @staticmethod
    def _after_count(load, sess, a, fill, target):
        """Per-UPF existing load after moving from len(load) instances to a (scale-in water-fill or fill-assist);
        returns (loads of the a instances, sessions migrated)."""
        m = len(load)
        if a == m:
            return load.copy(), 0.0
        if a < m:
            order = np.argsort(sess)                       # fewest sessions removed first
            gone, keep = order[: m - a], order[m - a:]
            L = load[keep].copy(); moved_load = load[gone].sum()
            head = np.maximum(target - L, 0.0)
            wts = head / head.sum() if head.sum() > 0 else np.full(len(L), 1.0 / len(L))
            return L + moved_load * wts, float(sess[gone].sum())
        new = np.zeros(a - m)
        if not fill:
            return np.concatenate([load, new]), 0.0
        G = load.sum() / a
        e = np.maximum(load - G, 0.0)
        need = (a - m) * G
        take = need * e / e.sum() if e.sum() > 0 else np.zeros(m)
        frac = np.where(load > 0, take / np.maximum(load, 1e-12), 0.0)
        moved_sess = float((sess * frac).sum())
        return np.concatenate([load - take, np.full(a - m, need / (a - m))]), moved_sess

    @staticmethod
    def _after_count_batch(E, sess, a, fill, target):
        """`_after_count` for many load vectors at once: E is (n, m), one row per horizon sample. Returns the
        (n, a) loads of the a instances and the (n,) sessions migrated. Same arithmetic, row by row."""
        n, m = E.shape
        if a == m:
            return E.copy(), np.zeros(n)
        if a < m:
            order = np.argsort(sess)
            gone, keep = order[: m - a], order[m - a:]
            L = E[:, keep]; moved_load = E[:, gone].sum(1)
            head = np.maximum(target - L, 0.0); hs = head.sum(1)
            wts = np.where(hs[:, None] > 0, head / np.where(hs > 0, hs, 1.0)[:, None], 1.0 / len(keep))
            return L + moved_load[:, None] * wts, np.full(n, float(sess[gone].sum()))
        if not fill:
            return np.concatenate([E, np.zeros((n, a - m))], 1), np.zeros(n)
        G = E.sum(1) / a
        e = np.maximum(E - G[:, None], 0.0); es = e.sum(1)
        need = (a - m) * G
        take = np.where(es[:, None] > 0, need[:, None] * e / np.where(es > 0, es, 1.0)[:, None], 0.0)
        frac = np.where(E > 0, take / np.maximum(E, 1e-12), 0.0)
        moved = (sess[None, :] * frac).sum(1)
        return np.concatenate([E - take, np.repeat((need / (a - m))[:, None], a - m, 1)], 1), moved

    def _worst_loop(self, sched, ratio, sig, th, sess, extra, m_now, grid, S_of, fill, target):
        """Reference (original) evaluation: worst UPF per (step, count) and step-1 migrations, one call per
        (sample, count). Kept for the equivalence test; `vectorized=False` selects it."""
        wst_all = np.zeros((len(sched), len(grid))); mig_of = {}
        for i, (d_i, xs) in enumerate(sched):
            for x in xs:
                cr, car = ratio[x]; ar = car / max(cr, 1e-9)
                S = S_of[x]
                exist = sig * S + th * S * ar
                K = (sig.sum() * cr + th.sum() * car) + extra * car
                new_total = K - exist.sum()
                for gi, a in enumerate(grid):
                    Lx, mv = self._after_count(exist + extra / max(m_now, 1), sess, int(a), fill, target)
                    if i == 1:
                        mig_of[int(a)] = mv
                    wst_all[i, gi] = max(wst_all[i, gi], float(np.max(np.maximum(Lx + new_total / a, 0.0))))
        return wst_all, mig_of

    def _worst_vec(self, sched, ratio, sig, th, sess, extra, m_now, grid, S_of, fill, target):
        """Batched evaluation: all horizon samples of all steps at once, one batch per candidate count."""
        xs_flat = [x for _, xs in sched for x in xs]
        step_of = np.repeat(np.arange(len(sched)), [len(xs) for _, xs in sched])
        cr = np.array([ratio[x][0] for x in xs_flat]); car = np.array([ratio[x][1] for x in xs_flat])
        ar = car / np.maximum(cr, 1e-9)
        S = np.array([S_of[x] for x in xs_flat])
        exist = sig[None, :] * S[:, None] + th[None, :] * S[:, None] * ar[:, None]      # (n, m), same order
        K = (sig.sum() * cr + th.sum() * car) + extra * car
        new_total = K - exist.sum(1)
        E = exist + extra / max(m_now, 1)
        first = np.where(step_of == 1)[0]
        wst_all = np.zeros((len(sched), len(grid))); mig_of = {}
        for gi, a in enumerate(grid):
            Lx, mv = self._after_count_batch(E, sess, int(a), fill, target)
            ws = np.maximum(np.max(Lx + new_total[:, None] / a, axis=1), 0.0)
            np.maximum.at(wst_all[:, gi], step_of, ws)
            if len(first):
                mig_of[int(a)] = float(mv[first[-1]])
        return wst_all, mig_of

    def serving(self, obs, w):
        t, lm, serving = obs.t, obs.load, obs.carrying
        st, t_ready = obs.state, obs.t_ready
        ls, lmax, nU, life = obs.load_session, obs.load_max, obs.sessions, obs.life
        dw = w.spec.dwell
        occ_w = dw.q * dw.H / (dw.q @ dw.H)                 # stationary branch mix of live sessions
        H = max(self.H, self.L + 2)
        if self.model is None:
            self.model = CalendarModel(w, self.epoch)
        self.model.observe(obs.usage)
        out = {}
        for s in range(int(w.upf_site.max()) + 1):
            js = np.where((w.upf_site == s) & serving)[0]          # carrying sessions
            serve = np.where((w.upf_site == s) & (st == SERVE))[0]
            m_now = len(serve)
            if self.margin is not None and len(js):
                self.margin.update(s, float(lmax[js].max()))
            mg = self.margin.value(s) if self.margin is not None else 0.0
            if m_now == 0:
                out[s] = self.start; continue
            sig = ls[serve]; th = np.maximum(lm[serve] - ls[serve], 0.0); sess = nU[serve].astype(float)
            # carried load of UPFs being drained is part of the site's existing load: give it to the servers
            extra = float(lm[js].sum() - lm[serve].sum())
            boot = np.where((w.upf_site == s) & (st == BOOT))[0]
            land = [int(np.ceil((t_ready[j] - t) / self.epoch)) for j in boot]
            grid = np.arange(self.m_min, _site_max(w, s, self.slots) + 1)
            steps = tail_steps(H, self.tail_h, block_min=self.block_min, epoch=self.epoch) if self.tail_h else \
                [(1.0, [float(h)]) for h in range(1, H + 1)]
            sched = [(1.0, [0.0])] + steps                          # step 0 = now
            n_st = len(sched)
            xs_all = [x for _, xs in sched for x in xs]
            CR, CAR = site_ratios(self.model, w, t, s, xs_all, obs.usage); ratio = dict(zip(xs_all, zip(CR, CAR)))
            node = np.zeros((n_st, len(grid))); allowed = np.ones((n_st, len(grid)), bool)
            worst1 = {}; nbar = float(sess.sum()) / max(m_now, 1)
            S_of = {x: float(occ_w @ np.exp(-x * self.epoch / dw.H)) for x in xs_all}
            # block overload = worst sample of the block, per candidate count
            worst = self._worst_vec if self.vectorized else self._worst_loop
            wst_all, mig_of = worst(sched, ratio, sig, th, sess, extra, m_now, grid, S_of, life.fill_assist,
                                    life.target)
            INF = 1e18
            cost = np.full(len(grid), INF)
            cost[int(np.argmin(np.abs(grid - m_now)))] = 0.0
            back = []
            if self.vectorized:
                # same arithmetic as the loop below, one step (all counts) at a time; argmin ties -> lowest index
                d = np.array([d_i for d_i, _ in sched])
                for i, (_, xs) in enumerate(sched):
                    if i < self.L:
                        allowed[i] = grid <= m_now + sum(1 for x in land if x <= xs[-1])
                node = d[:, None] * (self.w_over * np.maximum(wst_all + mg - self.target, 0.0)
                                     + self.lam_inst * grid[None, :])
                if n_st > 1:
                    worst1 = {int(a): wst_all[1, gi] for gi, a in enumerate(grid)}
                D = np.abs(grid[:, None] - grid[None, :])              # [previous count, next count]
                sw = self.lam_switch * D
                mig1 = np.array([self.lam_mig * mig_of.get(int(a), 0.0) / 1000.0 for a in grid])
                migk = self.lam_mig * nbar * D / 1000.0
                cols = np.arange(len(grid))
                for i in range(1, n_st):
                    tr = cost[:, None] + sw
                    tr = tr + (mig1[None, :] if i == 1 else migk)
                    arg = np.argmin(tr, axis=0)
                    newc = np.where(allowed[i], tr[arg, cols] + node[i], INF)
                    arg = np.where(allowed[i], arg, 0)
                    back.append(arg); cost = newc
            for i, (d_i, xs) in enumerate(sched if not self.vectorized else []):
                committed = m_now + sum(1 for x in land if x <= xs[-1])
                wst = wst_all[i]
                for gi, a in enumerate(grid):
                    if i < self.L and a > committed:
                        allowed[i, gi] = False
                    if i == 1:
                        worst1[int(a)] = wst[gi]
                    node[i, gi] = d_i * (self.w_over * max(wst[gi] + mg - self.target, 0.0) + self.lam_inst * a)
            # trellis DP over integer counts (reference loop); step 0 is the current serving count
            for i in range(1, n_st if not self.vectorized else 1):
                newc = np.full(len(grid), INF); arg = np.zeros(len(grid), int)
                for gi, a in enumerate(grid):
                    if not allowed[i, gi]:
                        continue
                    tr = cost + self.lam_switch * np.abs(grid - a)
                    # migrations on EVERY transition (else the plan defers each drop to a 'free' later step):
                    # exact for the first step, mean sessions per UPF x |change| afterwards
                    if i == 1:
                        tr = tr + self.lam_mig * mig_of.get(int(a), 0.0) / 1000.0
                    else:
                        tr = tr + self.lam_mig * nbar * np.abs(grid - a) / 1000.0
                    k = int(np.argmin(tr)); newc[gi] = tr[k] + node[i, gi]; arg[gi] = k
                back.append(arg); cost = newc
            path = [int(np.argmin(cost))]
            for i in range(n_st - 1, 1, -1):
                path.append(int(back[i - 1][path[-1]]))
            path = [int(grid[g]) for g in reversed(path)]          # planned counts at h = 1..H
            a1, aL = path[0], path[min(self.L, H) - 1]
            committed_L = m_now + sum(1 for x in land if x <= self.L)
            if aL > committed_L:
                desired = aL                                       # order now so it lands at h = L
            elif a1 < m_now:
                desired = a1                                       # scale in now (procedure: 1 victim/epoch)
            else:
                desired = m_now + len(boot)
            out[s] = int(np.clip(desired, self.m_min, grid[-1]))
            if self.margin is not None:
                self.margin.pred[s] = worst1.get(int(np.clip(a1, grid[0], grid[-1])), 0.0)
        return out


class SlowIn(CountController):
    """Reactive scale-out at once; scale-in only to the largest reactive need of the last `window` epochs.
    window=None: never scale in (ratchet). Standards-only baselines: without migration a scale-in packs sticky
    sessions onto fewer UPFs before the next activity rise, so a careful operator scales in slowly or not at all."""

    def __init__(self, T, window=None, start=START):
        self.r, self.window, self.hist = Reactive(T, start=start), window, {}
        self.target = T
        self.name = f"reactive-slow{window}({T:g})" if window else f"ratchet({T:g})"

    def initial(self, w):
        return self.r.initial(w)

    def serving(self, obs, w):
        need = self.r.serving(obs, w)
        st = obs.state; out = {}
        for s, d in need.items():
            if self.window is None:
                cur = int(((w.upf_site == s) & ((st == SERVE) | (st == BOOT))).sum())
                out[s] = max(d, cur)
            else:
                h = self.hist.setdefault(s, []); h.append(d); del h[:-self.window]
                out[s] = max(h)
        return out
