"""Global Euclidean projection over the 253 measured FSDP matrix slices."""
import json
import math
import torch
import torch.distributed as dist
from safetensors import safe_open
from a100.site import ROOT
from a100.dasc.shards import Matrices, KEYS, name
from a100.adapter import Adapter

BASE = ROOT.parents[1] / "models/Qwen3-4B-Base"
RADIUS = 3.47
TOL = 1e-5
CHUNK = 2**21


def anchor(parts):
    files = json.loads((BASE / "model.safetensors.index.json").read_text())["weight_map"]
    refs = {}
    for key in KEYS:
        _, shape, start, size, _ = parts[key]
        if not size:
            continue
        label = name(*key)
        with safe_open(BASE / files[label], framework="pt") as f:
            t = f.get_tensor(label)
            assert tuple(t.shape) == shape and t.dtype == torch.bfloat16
            refs[key] = t.view(-1).narrow(0, start, size).clone()
    return refs


def chunks(xs):
    for key, x in xs.items():
        for a in range(0, x.numel(), CHUNK):
            sl = slice(a, a + CHUNK)
            yield key, sl, x[sl]


def total(values):
    dist.all_reduce(values)
    if not torch.isfinite(values).all():
        raise ArithmeticError("nonfinite radius statistics")
    return values.tolist()


def square(x):
    return torch.dot(x, x)


def energies(xs, ref):
    device = next(iter(xs.values())).device
    e = torch.zeros(3, dtype=torch.double, device=device)
    for key, sl, x in chunks(xs):
        layer = key[0]
        d = x.double().sub_(ref[key][sl].to(device))
        e[0 if layer < 0 else 1 if layer < 33 else 2] += square(d)
    h, early, late = total(e)
    return dict(all253=h+early+late, EH=h, backbone=early+late, last3=late)


@torch.no_grad()
def project(xs, ref, old, radius=RADIUS):
    if not 0 < radius < math.inf:
        raise ValueError("invalid radius")
    before = math.sqrt(energies(xs, ref)['all253'])
    scale = radius / before if before > radius else 1.
    acc = torch.zeros(4, dtype=torch.double, device=next(iter(xs.values())).device)
    for key, sl, x in chunks(xs):
        prev = old[key][sl]
        proposed = x.double()
        acc[0] += square(proposed - prev)
        if scale < 1:
            base = ref[key][sl].to(x.device, dtype=torch.double)
            x.copy_((proposed - base).mul_(scale).add_(base))
            acc[1] += square(x.double() - proposed)
            acc[2] += square(x.double() - prev)
            acc[3] += square(x.double() - base)
    candidate, correction, actual, measured = total(acc)
    after = math.sqrt(measured) if scale < 1 else before
    if abs(after - min(radius, before)) > TOL:
        raise ArithmeticError(f"radius after FP32 write {after} vs {min(radius,before)}")
    return dict(radius_before=before, radius_after=after, alpha=scale,
                projected=scale < 1, proposed_energy=candidate, correction_energy=correction,
                actual_energy=actual if scale < 1 else candidate)


class RadiusAdapter(Adapter):
    def __init__(self, model, optimizer, rule, root):
        super().__init__(model, optimizer, rule, root)
        assert not rule.enabled and rule.kind == 'cumulative_diagnostic'
        self.parts = Matrices(model, optimizer).parts
        self.base = None
        self.snapshots = {}
        self.history = {}

    def views(self):
        result = {}
        for key, (flat, _, _, size, off) in self.parts.items():
            if not size:
                continue
            assert flat.data_ptr() == flat._local_shard.data_ptr() and flat.dtype == torch.float32
            result[key] = flat.detach().view(-1).narrow(0, off, size)
        return result

    @torch.no_grad()
    def before(self):
        super().before()
        xs = self.views()
        if self.base is None:
            assert self.outer == 151 and self.updates == 0
            self.base = anchor(self.parts)
            initial = energies(xs, self.base)
            if abs(initial['all253'] - 7.82855773) > 1e-4:
                raise ValueError(f"unexpected S150 distance {initial}")
            self.log('base_start', initial)
            self.snapshots[150] = {k:x.cpu().clone() for k,x in xs.items()}
        self.old = {k:(self.pending if k[0] < 0 else x.clone()) for k,x in xs.items()}

    @torch.no_grad()
    def after(self):
        if self.counter() != self.updates+1:
            raise RuntimeError("missing AdamW step")
        info = project(self.views(), self.base, self.old)
        del self.old
        # The inherited E/H observer sees only the final FP32 weights.
        row = super().after()
        assert not row['filter_triggered']
        self.log('radius', dict(step=self.outer, update=self.updates, **info))
        return row

    @torch.no_grad()
    def finish_actor(self):
        super().finish_actor()
        t = self.outer
        assert self.updates == 16*(t-150)
        xs = self.views()
        # Each saved endpoint stays on CPU. Reuse squared distances for signed dots.
        distances = {t-s:energies(xs, ref) for s,ref in self.snapshots.items()
                     if t%5 == 0 or s == t-1}
        for width, e in distances.items():
            if width not in (1,5,10,15,20,50):
                continue
            prev = self.history.get((t-width,width))
            cosine = {}
            if prev and 2*width in distances:
                for group, v in e.items():
                    den = 2*math.sqrt(v*prev[group])
                    cosine[group] = (distances[2*width][group]-v-prev[group])/den if den else None
            self.history[t,width] = e
            self.log('windows',dict(start=t-width,end=t,width=width,energy=e,cos_previous=cosine))
        for s in list(self.snapshots):
            if s%5 and s <= t-getattr(self,"retain_steps",0):
                del self.snapshots[s]
        self.snapshots[t] = {k:x.cpu() for k,x in xs.items()}
        self.log('base_energy', dict(step=t,**energies(xs,self.base)))
