"""NEUROCELL -- the neurons of He et al. 2024 as blocks of the cell brain.

Asked by the user: "lets make the model more advanced by using the brain model we have and this models neurons
https://pubmed.ncbi.nlm.nih.gov/39152312/. so i want best of both worlds ..."

THE PAPER  He L, Xu Y, He W, Lin Y, Tian Y, Wu Y, Wang W, Zhang Z, Han J, Tian Y, Xu B, Li G. Network model with internal complexity bridges artificial
intelligence and neuroscience. Nat Comput Sci 4:584-599 (2024), doi 10.1038/s43588-024-00674-9. Its statement: a small
network of Hodgkin-Huxley (HH) neurons, each with an inner state, does what a larger network of simple leaky
integrate-and-fire (LIF) neurons does (one HH for about four LIF). The article is behind a paywall; what is used here was
read from the authors' public code (github.com/helx-20/complexity, MIT licence, commit 3c4dfdc), files
multi-task/models/HH_fc.py, LIF_fc.py and fourLIF_fc.py. Nothing of that code is run; the units below are re-written
from it and keep its numbers.

THE UNITS (one layer of H units between the brain's inputs and its answer)
  hh    the paper's network neuron as in its image-task networks (multi-task/models/HH_fc.py): voltage v and three
        gates n, m, h, all starting at 0;
            v <- v + (I - 120 h m^3 (v - 115) - 36 n^4 (v + 12) - 0.3 (v - 10.6)) x dt          dt = 0.01
            gate <- gate + (a (1 - gate) - b gate) x dt        a, b: fixed random numbers below 0.01, never trained
            output 1 while v > 0.2; no reset.  Training sees a slope of 1 where |v - 0.2| < 0.3 (surrogate gradient).
  hh2   the same neuron as in the paper's control-task networks (drl_InvertedPendulum/models/model_hh.py): a, b below
        0.1, every neuron its own dt (a fixed random number below 0.2), output 1 while v > 2 (slope window 0.4), input
        weights started the usual way (Xavier). Here the gates do move within the steps a network runs.
  lif   the paper's simple neuron: mem <- 0.2 x mem x (1 - spike) + I; spike when mem > 0.3 (slope window 0.5).
  ann   an ordinary artificial unit, tanh(I): no time, no spikes (a reference, not from the paper's comparison).
The input I of a unit is a weighted sum of the inputs (the trained weights). An input is held for K steps (the paper
holds an image for 15); the layer's answer for that input is the share of steps each unit was on, and a last weighted
sum reads the answer out, as in the paper's networks. For a time course every measured time point is held for K steps
and the units keep their state from one time point to the next -- the only place where an inner state can matter.
THE HYBRID BLOCK = the brain's plain weighted sum + a layer of neurons that learns what the plain sum misses (the
neurons are trained on top of the plain answer, which stays as it is). `run_block` adds the two.

WHAT THE CODE SHOWS ABOUT THE PAPER'S NEURON (stated here because it decides what "internal complexity" can do)
In the image-task version (hh; gates start at 0 and move by less than 0.0001 per step) the two channel terms stay
below one millionth of the leak term over the tens of steps a network runs: `gate_report` prints the largest value
reached. What is left of that neuron is: it adds up its input and does not forget or reset (an integrator with a
threshold), where the simple neuron forgets 80% per step and resets after a spike. In the control-task version (hh2)
the gates open slowly with time, the same way whatever the voltage is (their rates are constants): each neuron gets
its own slowly growing pull towards 'on' and its own rate of forgetting. A full HH neuron with
voltage-dependent gates (the paper's simulation files) needs thousands of steps per spike and is not what the paper's
learning networks use; it is not used here either.

FLUID UNTIL IT HAS LEARNT, LOCKED FOR THE TEST (asked by the user: "Also make weights fluid unit it learns and lock for
test"). In the first hybrid some numbers could never move: the plain weights under the neurons, and the neuron's own
inner numbers (the paper's code sets them `learnable = False`). In a FLUID block every number may move while it learns:
  the plain weights (they start at the fitted plain answer and are then trained together with the neurons),
  the neurons' input and output weights,
  the neuron's inner numbers -- hh / hh2: the six gate rates and the time step dt of every neuron (kept within
  0..1 and 0.0001..0.5); lif: every neuron's own leak (0..1) and threshold (0.01..5).
The conductances and resting voltages of the HH equations stay as the paper has them. Training goes on until the
block has stopped learning: the data are passed in small batches (1,024 items), validation is checked after every pass,
and training stops when 15 passes in a row brought no better validation loss (safety cap 300 passes). The frozen
comparison blocks of that cycle are trained on the same schedule, so the only difference is which numbers may move.
Then the block is LOCKED: `block_sha` names its numbers; a test runs the locked numbers with numpy only
(`run_block`) and refuses a block whose numbers no longer match its name. No training code runs in a test.

`forward_np` runs a stored block with numpy only (the brain does not need torch to use what was learnt).
"""

from __future__ import annotations
import numpy as np

HH_C = dict(V_Na=115.0, V_K=-12.0, V_L=10.6, g_Na=120.0, g_K=36.0, g_L=0.3, dt=0.01, thresh=0.2, lens=0.3, rate_scale=0.01, w_scale=0.01)
HH2_C = dict(HH_C, thresh=2.0, lens=0.4, rate_scale=0.1, dt=0.2)                     # control-task version: dt is the upper end of each neuron's own random dt
HHS = {"hh": HH_C, "hh2": HH2_C}
LIF_C = dict(decay=0.2, thresh=0.3, lens=0.5)
K_STATIC, K_TIME = 15, 5                                # steps an input is held: one input (the paper's 15), each time point of a course
LRS = (0.003, 0.01, 0.03)
EPOCHS, EVERY, PATIENCE, VAL = 300, 10, 60, 0.15
BATCH, PASSES, PATIENCE_PASSES = 1024, 300, 15           # 'until it has learnt': small batches, stop after 15 passes without a better validation loss
BOUNDS = dict(rates=(0.0, 1.0), dts=(1e-4, 0.5), decay=(0.0, 1.0), thresh=(0.01, 5.0))   # where a neuron's inner numbers may go while fluid
V_CLIP = 1e3                                            # the paper's v_min, v_max


def _torch():
    import torch
    return torch


def _spike_fn():
    torch = _torch()

    class Spike(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, lens):
            ctx.save_for_backward(x); ctx.lens = lens; return x.gt(0).float()

        @staticmethod
        def backward(ctx, g):
            (x,) = ctx.saved_tensors; return g * (x.abs() < ctx.lens).float(), None
    return Spike.apply


def make_net(kind, F, H, O, K, seed, fluid=None):
    """fluid: None (the neuron's inner numbers are fixed, the plain answer is outside the net) or dict(coef, intercept, lag) = the plain
    weights the block starts from; then they, and the neuron's inner numbers, are trainable too."""
    torch = _torch(); nn = torch.nn; spike = _spike_fn(); gen = torch.Generator().manual_seed(seed); torch.manual_seed(seed)

    class Net(nn.Module):
        def __init__(self):
            super().__init__(); self.kind, self.K, self.H, self.fluid = kind, K, H, fluid is not None; self.fc = nn.Linear(F, H); self.out = nn.Linear(H, O)
            keep = (lambda n, t: setattr(self, n, nn.Parameter(t))) if self.fluid else self.register_buffer
            if kind == "hh":
                self.fc.weight.data *= HH_C["w_scale"]; keep("rates", HH_C["rate_scale"] * torch.rand(6, H, generator=gen)); keep("dts", torch.full((H,), HH_C["dt"]))
            if kind == "hh2":
                nn.init.xavier_uniform_(self.fc.weight, gain=1); nn.init.constant_(self.fc.bias, 0)
                keep("dts", HH2_C["dt"] * torch.rand(H, generator=gen)); keep("rates", HH2_C["rate_scale"] * torch.rand(6, H, generator=gen))
            if kind == "lif" and self.fluid:
                self.decay = nn.Parameter(torch.full((H,), LIF_C["decay"])); self.thresh = nn.Parameter(torch.full((H,), LIF_C["thresh"]))
            if self.fluid:
                self.lag = bool(fluid["lag"]); self.multi = bool(fluid.get("multi"))
                if self.multi:                              # many answers: the neurons start nearly silent, so the block starts at its plain weights
                    self.out.weight.data *= 0.01; self.out.bias.data.zero_()
                self.multi = self.multi; self.skip_w = nn.Parameter(torch.tensor(np.asarray(fluid["coef"]), dtype=torch.float32)); self.skip_b = nn.Parameter(torch.tensor(np.asarray(fluid["intercept"]), dtype=torch.float32))
                self.clamp()

        def clamp(self):
            with torch.no_grad():
                for n, (lo, hi) in BOUNDS.items():
                    if hasattr(self, n):
                        getattr(self, n).clamp_(lo, hi)

        def skip(self, x):
            """the plain weighted sum inside a fluid block: x (N, T, F) -> (N, T, 1)."""
            if self.lag:
                prev = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], 1); cm = torch.cumsum(x, 1) / torch.arange(1, x.shape[1] + 1, dtype=x.dtype)[None, :, None]
                return (torch.einsum("ntf,tf->nt", torch.cat([x, prev, cm], 2), self.skip_w) + self.skip_b)[:, :, None]
            if self.multi:                                  # several answers at once (e.g. the 50 response patterns of the whole cell): coef (inputs x answers)
                return x @ self.skip_w + self.skip_b
            return (x @ self.skip_w[0] + self.skip_b[0])[:, :, None]

        def layer(self, x, peak=None):
            """x (N, T, F) -> share of the K steps each unit was on, per time point (N, T, H)."""
            N, T, _ = x.shape; cur = self.fc(x); out = []
            if self.kind == "ann":
                return torch.tanh(cur)
            if self.kind == "lif":
                mem = torch.zeros(N, self.H); s = torch.zeros(N, self.H); dec, thr = (self.decay, self.thresh) if self.fluid else (LIF_C["decay"], LIF_C["thresh"])
                for t in range(T):
                    acc = 0
                    for _ in range(self.K):
                        mem = mem * dec * (1 - s) + cur[:, t]; s = spike(mem - thr, LIF_C["lens"]); acc = acc + s
                    out.append(acc / self.K)
                return torch.stack(out, 1)
            c = HHS[self.kind]; dt = self.dts; a_n, b_n, a_m, b_m, a_h, b_h = self.rates; v = torch.zeros(N, self.H); n = torch.zeros(N, self.H); m = torch.zeros(N, self.H); h = torch.zeros(N, self.H)
            for t in range(T):
                acc = 0
                for _ in range(self.K):
                    i_na = c["g_Na"] * h * m ** 3 * (v - c["V_Na"]); i_k = c["g_K"] * n ** 4 * (v - c["V_K"]); i_l = c["g_L"] * (v - c["V_L"])
                    if peak is not None:
                        peak["channels"] = max(peak.get("channels", 0.0), float((i_na.abs() + i_k.abs()).max())); peak["leak"] = max(peak.get("leak", 0.0), float(i_l.abs().max())); peak["gate"] = max(peak.get("gate", 0.0), float(torch.stack([n, m, h]).max()))
                    v, n, m, h = (v + (cur[:, t] - i_na - i_k - i_l) * dt, n + (a_n * (1 - n) - b_n * n) * dt, m + (a_m * (1 - m) - b_m * m) * dt, h + (a_h * (1 - h) - b_h * h) * dt)
                    if self.fluid:
                        v = v.clamp(-V_CLIP, V_CLIP)
                    acc = acc + spike(v - c["thresh"], c["lens"])
                out.append(acc / self.K)
            return torch.stack(out, 1)

        def forward(self, x):
            return self.out(self.layer(x)) + self.skip(x) if self.fluid else self.out(self.layer(x))
    return Net()


def train(kind, H, X, Y, task, seed, lr, K, base=None, fluid=None, until_learnt=False, penalty=0.0):
    """X (N, T, F) standardised, Y (N, T, O); task 'bin' (0/1, logistic loss) or 'reg' (squared error).
    Not fluid: `base` (N, T, O) is an answer that is already there (the plain weights'); the net learns what must be added to it.
    Fluid: `fluid` = the plain weights to start from; they move with everything else.
    penalty: the same restraint for every weight while it is fluid -- penalty x (sum of squares of the plain weights, the neurons' input
    and output weights) is added to the training loss (for the 50-pattern block: the ridge strength of the plain start / (rows x answers),
    so the plain start is where the restraint alone would put it). Validation is always scored without it.
    until_learnt: small batches, validation after every pass, stop when 15 passes in a row brought nothing (else: one step per pass
    over all rows, at most 300 passes -- the schedule of the first cycles). Returns the net at its best validation loss (a random 15% of the rows, never chromosomes of the test side) and that
    loss; a layer that never beats the plain answer alone on validation is switched off (it adds nothing; a fluid block goes back to
    the plain weights it started from). (A first version started every layer with all-zero output weights; for `hh`, whose units
    all behave alike before training, that is a dead start -- no gradient reaches its input weights -- and was a bug.)"""
    torch = _torch(); rs = np.random.default_rng(1000 + seed); n = len(X); p = rs.permutation(n); nv = max(50, int(VAL * n)); va, tr = p[:nv], p[nv:]; base = np.zeros_like(Y) if base is None or fluid is not None else base
    ten = lambda a, i: torch.tensor(a[i], dtype=torch.float32); Xt, Yt, Bt, Xv, Yv, Bv = ten(X, tr), ten(Y, tr), ten(base, tr), ten(X, va), ten(Y, va), ten(base, va)
    net = make_net(kind, X.shape[2], H, Y.shape[2], K, seed, fluid); opt = torch.optim.Adam(net.parameters(), lr=lr); lossf = torch.nn.BCEWithLogitsLoss() if task == "bin" else torch.nn.MSELoss()
    with torch.no_grad():
        floor = float(lossf(net.skip(Xv) if net.fluid else Bv, Yv))      # validation loss of the plain answer alone
    start = {k: t.clone() for k, t in net.state_dict().items()}; best, state, since = float("inf"), None, 0; gen = torch.Generator().manual_seed(seed); nt = len(tr)
    epochs, every, patience, batch = (PASSES, 1, PATIENCE_PASSES, BATCH) if until_learnt else (EPOCHS, EVERY, PATIENCE, nt)
    for ep in range(epochs):
        net.train(); order = torch.randperm(nt, generator=gen) if batch < nt else None; bad = False
        for i in range(0, nt, batch):
            j = slice(None) if order is None else order[i:i + batch]; opt.zero_grad(); loss = lossf(net(Xt[j]) + Bt[j], Yt[j])
            if penalty:
                loss = loss + penalty * ((net.fc.weight ** 2).sum() + (net.out.weight ** 2).sum() + ((net.skip_w ** 2).sum() if net.fluid else 0.0))
            if not torch.isfinite(loss):
                bad = True; break
            loss.backward()
            if net.fluid:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step(); net.clamp()
        if bad:
            break
        if ep % every == every - 1:
            net.eval()
            with torch.no_grad():
                v = float(lossf(net(Xv) + Bv, Yv))
            if v < best - 1e-5:
                best, since = v, 0; state = {k: t.clone() for k, t in net.state_dict().items()}
            else:
                since += every
                if since >= patience:
                    break
    if state is not None:
        net.load_state_dict(state)
    if not best < floor - 1e-5:                                          # the layer never beat the plain answer alone on validation: it adds nothing
        net.load_state_dict(start)
        with torch.no_grad():
            net.out.weight.zero_(); net.out.bias.zero_()
        best = floor
    net.eval(); net.passes = ep + 1; return net, best


def predict(net, X, chunk=40000):
    torch = _torch(); out = []
    with torch.no_grad():
        for i in range(0, len(X), chunk):
            out.append(net(torch.tensor(X[i:i + chunk], dtype=torch.float32)).numpy())
    return np.concatenate(out) if out else np.zeros((0, X.shape[1], 1))


def export(net):
    """the numbers of one trained net as plain lists (what the brain stores)."""
    sd = {k: v.numpy().astype(float) for k, v in net.state_dict().items()}
    m = dict(kind=net.kind, K=net.K, H=net.H, fc_w=sd["fc.weight"].tolist(), fc_b=sd["fc.bias"].tolist(), out_w=sd["out.weight"].tolist(), out_b=sd["out.bias"].tolist(), **({"rates": sd["rates"].tolist(), "dts": sd["dts"].tolist()} if net.kind in HHS else {}))
    if net.fluid:
        m.update(fluid=True, skip=dict(lag=net.lag, multi=net.multi, coef=sd["skip_w"].tolist(), intercept=sd["skip_b"].tolist()), **({"decay": sd["decay"].tolist(), "thresh": sd["thresh"].tolist()} if net.kind == "lif" else {}))
    return m


def forward_np(m, X):
    """numpy twin of Net.forward for one stored member m (see `export`): X (N, T, F) standardised -> (N, T, O). Single precision and the
    same order of operations as the torch net, so that a unit sitting on its threshold falls on the same side."""
    f = np.float32; X = np.asarray(X, f); N, T, _ = X.shape; W, b = np.asarray(m["fc_w"], f), np.asarray(m["fc_b"], f); cur = X @ W.T + b; H = len(b); K = m["K"]; out = np.zeros((N, T, H), f)
    if m["kind"] == "ann":
        out = np.tanh(cur)
    elif m["kind"] == "lif":
        mem = np.zeros((N, H), f); s = np.zeros((N, H), f); dec, thr = (np.asarray(m["decay"], f), np.asarray(m["thresh"], f)) if m.get("fluid") else (f(LIF_C["decay"]), f(LIF_C["thresh"]))
        for t in range(T):
            for _ in range(K):
                mem = mem * dec * (1 - s) + cur[:, t]; s = (mem - thr > 0).astype(f); out[:, t] += s
        out /= K
    else:
        c = {k: f(v) for k, v in HHS[m["kind"]].items()}; dt = np.asarray(m["dts"], f); a_n, b_n, a_m, b_m, a_h, b_h = np.asarray(m["rates"], f); v = np.zeros((N, H), f); n = np.zeros((N, H), f); g = np.zeros((N, H), f); h = np.zeros((N, H), f)
        for t in range(T):
            for _ in range(K):
                i_na = c["g_Na"] * h * g ** 3 * (v - c["V_Na"]); i_k = c["g_K"] * n ** 4 * (v - c["V_K"]); i_l = c["g_L"] * (v - c["V_L"])
                v, n, g, h = (v + (cur[:, t] - i_na - i_k - i_l) * dt, n + (a_n * (1 - n) - b_n * n) * dt, g + (a_m * (1 - g) - b_m * g) * dt, h + (a_h * (1 - h) - b_h * h) * dt)
                if m.get("fluid"):
                    v = np.clip(v, -f(V_CLIP), f(V_CLIP))
                out[:, t] += (v - c["thresh"] > 0)
        out /= K
    return (out @ np.asarray(m["out_w"], f).T + np.asarray(m["out_b"], f)).astype(float)


def lag(Z):
    """the plain model's hand-made memory for a time course: inputs now, at the previous time point, and their running mean."""
    prev = np.concatenate([np.zeros_like(Z[:, :1]), Z[:, :-1]], 1); cm = np.cumsum(Z, 1) / np.arange(1, Z.shape[1] + 1, dtype=Z.dtype)[None, :, None]; return np.concatenate([Z, prev, cm], 2)


def plain_np(p, Z):
    """a plain weighted sum: Z (N, T, F) standardised -> (N, T, 1)."""
    C, b = np.asarray(p["coef"], float), np.asarray(p["intercept"], float)
    if p.get("multi"):
        return Z.astype(float) @ C + b
    return ((np.einsum("ntf,tf->nt", lag(Z.astype(float)), C) + b) if p["lag"] else (Z.astype(float) @ C[0] + b[0]))[:, :, None]


def run_block(block, X, chunk=50000):
    """a stored block, numpy only: raw inputs (N, T, F) -> answer (N, T, 1).
    plain-only block: the plain weighted sum. Hybrid block: the plain sum + what the neurons add (mean of the nets). Fluid hybrid block:
    every net carries its own plain weights (they moved while it learnt); the answer is the mean of the nets."""
    X = np.asarray(X, np.float32)
    if len(X) > chunk:
        return np.concatenate([run_block(block, X[i:i + chunk]) for i in range(0, len(X), chunk)])
    Z = (X - np.asarray(block["x_mean"], np.float32)) / np.asarray(block["x_sd"], np.float32)
    if "members" not in block:
        return plain_np(block["plain"], Z)
    if block.get("fluid"):
        return np.mean([plain_np(m["skip"], Z) + forward_np(m, Z) for m in block["members"]], 0) * block["y_sd"] + block["y_mean"]
    return plain_np(block["plain"], Z) + np.mean([forward_np(m, Z) for m in block["members"]], 0) * block["y_sd"]


def flat_block(block):
    """every number of a block, in a fixed order, with a name each."""
    names, vals = [], []

    def add(tag, a):
        a = np.atleast_1d(np.asarray(a, float)).ravel(); names.extend(f"{tag}.{j}" for j in range(len(a))); vals.extend(a.tolist())
    if "plain" in block:
        add("plain.coef", block["plain"]["coef"]); add("plain.intercept", block["plain"]["intercept"])
    for i, m in enumerate(block.get("members", [])):
        for k in ("fc_w", "fc_b", "out_w", "out_b", "rates", "dts", "decay", "thresh"):
            if k in m:
                add(f"net{i}.{k}", m[k])
        if "skip" in m:
            add(f"net{i}.skip.coef", m["skip"]["coef"]); add(f"net{i}.skip.intercept", m["skip"]["intercept"])
    for k in ("x_mean", "x_sd", "y_mean", "y_sd", "fill"):
        if k in block:
            add(k, block[k])
    return names, vals


def block_sha(block):
    """the name of a locked block: sha256 over all its numbers."""
    import hashlib
    return hashlib.sha256(np.asarray(flat_block(block)[1], np.float64).tobytes()).hexdigest()[:16]


def gate_report(F=4, H=16, T=7):
    """how far the paper's gates get in the steps a network runs (random inputs, untrained weights of working size)."""
    torch = _torch(); out = {}
    for kind in HHS:
        for name, K, t in (("one input, 15 steps", K_STATIC, 1), (f"time course, {T} x {K_TIME} steps", K_TIME, T)):
            net = make_net(kind, F, H, 1, K, 0); pk = {}
            if kind == "hh":
                net.fc.weight.data *= 300
            with torch.no_grad():
                net.layer(torch.randn(2000, t, F), pk)
            out[f"{kind}: {name}"] = dict(largest_gate=pk["gate"], largest_channel_current=pk["channels"], largest_leak_current=pk["leak"])
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(gate_report(), indent=1))
