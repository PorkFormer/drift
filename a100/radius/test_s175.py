from .s175 import decide
def case(cap=None,rep=None,bad=None,reward=None,e=.16):
    rows=[dict(step=t,adam_step=16*(t-150),ppo_cap=(cap or [.25]*5)[i],
               ppo_reward=(reward or [-.1]*5)[i],ppo_dominant=(rep or [.01,.02,.03,.04,.05])[i],
               ppo_unmapped_tokens=(bad or [0]*5)[i]) for i,t in enumerate(range(171,176))]
    ws=[dict(start=t-1,end=t,width=1,energy=dict(all253=.02)) for t in range(166,176)]
    ws.extend(dict(start=t-5,end=t,width=5,energy=dict(all253=x)) for t,x in [(170,.1),(175,e)])
    return decide(rows,ws)['trigger']
assert case()
assert not case(cap=[.2,.21,.3,.4,.5])
assert not case(cap=[.4,.4,.4,.28,.25])
assert not case(reward=[-.1,-.2,0,-.2,-.3])
assert not case(rep=[.1]*5)
assert case(rep=[.1]*5,bad=[0,1,2,1,4])
assert not case(e=.12)
print('S175_TEST_PASS')
