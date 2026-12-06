import sys, json, collections, math
import numpy as np
from scipy import stats
H = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'hands.json'))
def npl(h): return sum(p.startswith('Pluribus') for p in h['players'])
print('players-name sets:'); 
names = collections.Counter(p for h in H for p in h['players']); print(names.most_common(20))
print('n Pluribus per hand:', collections.Counter(npl(h) for h in H))
print('start stacks:', collections.Counter(tuple(set(h['start'])) for h in H).most_common(5))
print('max finishing stack:', max(max(h['fin']) for h in H), ' min:', min(min(h['fin']) for h in H))
print('hands w/ fin>10000:', sum(max(h['fin'])>10000 for h in H))
print('blinds:', collections.Counter(tuple(h['blinds']) for h in H).most_common(3))
print('variants:', collections.Counter(h['variant'] for h in H))
print('dirs:', len(set(h['dir'] for h in H)))

print('\n=== Pluribus profit ===')
prof = np.array([h['fin'][h['players'].index('Pluribus')] - h['start'][h['players'].index('Pluribus')] for h in H], float)
BB = 100
per = prof / BB * 1000   # mbb per hand
m, n = per.mean(), len(per)
se = per.std(ddof=1)/math.sqrt(n)
print(f'raw: mean {m:.1f} mbb/hand, SE {se:.1f}, one-tailed p(mean>0) = {1-stats.norm.cdf(m/se):.3f}')
print('std per hand (mbb):', per.std(ddof=1).round(0), ' total chips:', prof.sum(), ' total BB:', prof.sum()/BB)
print('hands won/lost/zero:', (prof>0).sum(), (prof<0).sum(), (prof==0).sum())
# zero-sum check
print('zero-sum check (max |sum fin-start|):', max(abs(sum(h['fin'])-sum(h['start'])) for h in H))
# per-position-seat / per-session
by = collections.defaultdict(list)
for h,p in zip(H,prof): by[h['dir']].append(p)
sess = {k: np.sum(v)/BB for k,v in by.items()}
vals = np.array(list(sess.values()))
print(f'sessions: {len(vals)}, losing sessions: {(vals<0).sum()}, winning: {(vals>0).sum()}, total min/max (BB): {vals.min():.0f} / {vals.max():.0f}')
# cumulative drawdown
cum = np.cumsum(prof)/BB
print('worst running total (BB):', cum.min().round(0), 'at hand', int(cum.argmin()), '; final:', cum[-1].round(0))
# per human opponent
for nm in ['MrBlue','MrOrange','Bill','MrPink','Eddie','MrWhite','MrBlonde','Budd','Joe','MrBrown','Hattori','ORen','Gogo']:
    x = [h['fin'][h['players'].index(nm)]-h['start'][h['players'].index(nm)] for h in H if nm in h['players']]
    print(f'{nm:9s} hands {len(x):5d}  profit {np.sum(x)/BB:9.0f} BB')
