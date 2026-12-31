# Held-out recordings -> JSON for bench/speech-real.ts, and the scores of its output.
#   python3 sentences.py write out.json (FULL=1: every held-out sentence, not the 31)      python3 sentences.py score out.json name=lines.jsonl ...
import sys, json, re, os, numpy as np
from data import load, split
D = load(); _, new_speaker, known = split(D)
if sys.argv[1] == 'write':
    S = new_speaker + known if os.environ.get('FULL') else new_speaker[::2] + known[::6]
    out = []
    for d in S:
        ph = [p for p in d['ph'] if p[0] != 'SIL']
        out.append(dict(text=' '.join(d['words']), speaker=d['S'], scale=49.3 / d['W'], phones=[[p[0], round(p[1], 3), round(p[2], 3), p[3]] for p in ph], t=np.round(d['t'], 4).tolist(), ch=np.round(d['ch'], 2).tolist()))
    json.dump(out, open(sys.argv[2], 'w')); print(len(out), 'sentences', len({o['speaker'] for o in out}), 'speakers')
else:
    # SPK=new | known: only the speakers kept out of the fit, or only the others
    S = json.load(open(sys.argv[2])); SPK = os.environ.get('SPK'); OUT = {d['S'] for d in new_speaker}
    print('%-26s %s' % ('', 'upper lower width upZ lowZ chin gap | mean'))
    for a in sys.argv[3:]:
        n, f = a.split('='); R = []; C = []; clo = []; A = []
        for l in open(f):
            q = json.loads(l); s = S[q['k']]
            if SPK and (s['speaker'] in OUT) != (SPK == 'new'): continue
            y = np.array(s['ch']) * s['scale']; t = np.array(s['t']); o = np.array(q['out']); to = q['t0'] + np.arange(len(o)) / 60
            k = (t > s['phones'][0][1] - .15) & (t < s['phones'][-1][2] + .15); y = y[k]; o1 = np.stack([np.interp(t[k], to, o[:, c]) for c in range(6)], 1)
            y = np.c_[y, y[:, 0] + y[:, 1]]; o1 = np.c_[o1, o1[:, 0] + o1[:, 1]]
            R.append(((o1 - y) ** 2).mean(0)); C.append([np.corrcoef(o1[:, c], y[:, c])[0, 1] for c in range(7)]); A.append(o1[:, 6].std() / y[:, 6].std())
            for p in s['phones']:
                if p[0] in ('P', 'B', 'M'): m = (to > p[1] - .02) & (to < p[2] + .02); clo.append((o[m, 0] + o[m, 1]).min() if m.any() else np.nan)
        r = np.sqrt(np.mean(R, 0)); c = np.mean(C, 0)
        print('%-26s RMSE mm %s | %.2f   n=%d' % (n, r.round(2), r.mean(), len(R))); print('%-26s corr    %s | %.3f   opening size vs real %.2fx, P/B/M lips within 1.5 mm of rest gap: %.0f%%' % ('', c.round(2), c.mean(), np.median(A), 100 * np.mean(np.array(clo) < 1.5)))
