"""A10 soft projection on the preceding nine accepted PPO displacements."""
import math
import torch
from a100.adapter import Adapter
from .project import RadiusAdapter, chunks, square, total, energies

K = 10
THRESHOLD = 1.95
STRENGTH = 0.5


def moments(xs, previous, anchor):
    acc = torch.zeros(3, device=next(iter(xs.values())).device, dtype=torch.float64)
    for key, sl, x in chunks(xs):
        prev = previous[key][sl].to(x.device, dtype=torch.float64)
        h = prev - anchor[key][sl].to(x.device)
        u = x.double() - prev
        acc[0] += square(h)
        acc[1] += square(u)
        acc[2] += torch.dot(h, u)
    return total(acc)


@torch.no_grad()
def constrain(xs, previous, anchor, history_energy):
    """One global coefficient over disjoint unpadded slices. No radius constraint."""
    h2, u2, dot = moments(xs, previous, anchor)
    def amplification(e, cross):
        denom = history_energy + e
        return (h2 + e + 2*cross)/denom if denom else 0.
    before = amplification(u2, dot)
    if not 0 <= before <= K + 1e-6:
        raise ValueError('invalid A10 or inconsistent history')
    beta = STRENGTH * dot/h2 if before > THRESHOLD and h2 > 0 and dot > 0 else 0.
    actual, after_dot, correction = u2, dot, 0.
    if beta:
        err = torch.zeros(2, device=next(iter(xs.values())).device, dtype=torch.float64)
        for key, sl, x in chunks(xs):
            h = previous[key][sl].to(x.device, dtype=torch.float64) - anchor[key][sl].to(x.device)
            proposal = x.double()
            intended = proposal - beta*h
            x.copy_(intended)
            err[0] += square(x.double() - proposal)
            err[1] += square(x.double() - intended)
        correction, rounding = total(err)
        _, actual, after_dot = moments(xs, previous, anchor)
        if abs(after_dot - (1-STRENGTH)*dot) > math.sqrt(rounding*h2)+1e-10:
            raise ArithmeticError('unexpected directional correction')
    return dict(ready=True, projected=bool(beta), beta=beta, history_energy=history_energy,
                history_net=h2, dot_before=dot, dot_after=after_dot,
                proposed_energy=u2, actual_energy=actual, correction_energy=correction,
                cos_before=dot/math.sqrt(h2*u2) if h2*u2 else None,
                A_before=before, A_after=amplification(actual,after_dot))


class DirectionAdapter(RadiusAdapter):
    retain_steps = K

    @torch.no_grad()
    def after(self):
        if self.counter()!=self.updates+1:
            raise RuntimeError('missing AdamW step')
        t = self.outer
        xs = self.views()
        inner = self.counter() - 16*(t-151)
        assert 1 <= inner <= 16
        adam_energy = energies(xs, self.old)['all253']
        del self.old
        if inner == 16:
            previous = self.snapshots[t-1]
            if t >= 150+K:
                hist = math.fsum(self.history[s,1]['all253'] for s in range(t-K+1,t))
                info = constrain(xs,previous,self.snapshots[t-K],hist)
            else:
                e = energies(xs,previous)['all253']
                info = dict(ready=False,projected=False,proposed_energy=e,actual_energy=e,
                            A_before=None,A_after=None,correction_energy=0.,beta=0.,cos_before=None)
            self.log('direction',dict(step=t,update=self.counter(),**info))
        row = Adapter.after(self)
        assert not row['filter_triggered']
        self.log('adam_energy',dict(step=t,update=self.updates,pre_projection_energy=adam_energy))
        return row
