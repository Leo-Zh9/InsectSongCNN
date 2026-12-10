"""Operating characteristics of the two-stage dev read (G2) and of the member join rule (G1). Simulation from the
measured sds (dev single-pair sd 1.16; val three-pair sd 1.93; nested-average sd 0.7-1 on val)."""
import numpy as np
rng = np.random.default_rng(0); N = 400000; s = 1.16
def g2(delta, rho, gate=1.0, val_delta=0.0, val_sd3=1.93, val_floor=-1.0):
    c = rng.normal(0, s*np.sqrt(rho), N); e = rng.normal(0, s*np.sqrt(1-rho), (N, 3)); X = delta + c[:, None] + e
    go = X[:, 0] >= gate; m = X.mean(1); sd3 = s*np.sqrt((1+2*rho)/3)
    dev_ok = go & (m > 1.96*sd3) & (X > 0).all(1)
    val_ok = rng.normal(val_delta, val_sd3, N) >= val_floor
    nogate = (m > 1.96*sd3) & (X > 0).all(1)
    return go.mean(), dev_ok.mean(), (dev_ok & val_ok).mean(), nogate.mean(), 1 + 2*go.mean()
print('G2: true dev effect | rho | P(pass seed-0 gate) | P(dev bar met) | P(adopted, val-neutral arm) | P(dev bar, no gate) | runs spent')
for rho in (0.0, 0.2):
    for d in (0, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0):
        a = g2(d, rho); print(f'  {d:4.2f} | {rho:.1f} | {a[0]:.2f} | {a[1]:.3f} | {a[2]:.3f} | {a[3]:.3f} | {a[4]:.2f}')
print('val guard alone (d >= -1.0, three-pair sd 1.93): P(pass) for a true val effect of', {v: round(float((rng.normal(v, 1.93, N) >= -1.0).mean()), 2) for v in (-3, -2, -1, 0, 1)})
print('val guard at d > 0 instead:', {v: round(float((rng.normal(v, 1.93, N) > 0).mean()), 2) for v in (-3, -2, -1, 0, 1)})
# family: two or three arms with no effect
a0 = g2(0, 0.2)[2]; print('P(at least one adoption | no arm works): two arms %.3f, three arms %.3f' % (1-(1-a0)**2, 1-(1-a0)**3))
# the stop rule "two arms stopped at stage 1 end G2": chance the third arm is never run
for d in (0, 0.75, 1.0):
    p = 1 - g2(d, 0.2)[0]; print(f'true effect {d}: P(an arm stops at seed 0) {p:.2f}; P(first two both stop, third arm never runs) {p*p:.2f}')
# G1 join rule: member joins if nested average not lower on val AND on dev; stop at first failure; cap 4
print('\nG1 join rule (not lower in point value on val and on dev; first failure ends; cap 4 members)')
for step, lab in ((0.0, 'no true gain'), (0.25, 'true +0.25 a member'), (0.5, 'true +0.5 a member')):
    for sv, sdv in ((0.7, 0.5), (1.0, 0.7)):
        j = (rng.normal(step, sv, (N, 4)) >= 0) & (rng.normal(step*0.5, sdv, (N, 4)) >= 0)
        k = np.where(~j, np.arange(4), 4).min(1)       # members joined before the first failure
        # selection: reported gain of the joined ensemble vs truth is not simulated; count only
        print(f'  {lab}, nested sd val {sv} dev {sdv}: P(a member joins) {j[:, 0].mean():.2f}; members joined, mean {k.mean():.2f} of 4; P(none) {np.mean(k == 0):.2f}; P(all four) {np.mean(k == 4):.2f}; runs trained, mean {np.minimum(k+1, 4).mean():.2f}')
