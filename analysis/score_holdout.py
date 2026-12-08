"""Score any set of MMAD holdout eval dirs under the official protocol.

Usage: score_holdout.py "<label>=<glob>" ["<label>=<glob>" ...]
"""
import json, glob, re, sys, math
from collections import defaultdict
from typing import Dict, Optional

import os
_s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evaluation', 'run_mmad_holdout_zero_shot.py')).read()
_ns = {'re': re, 'Optional': Optional, 'Dict': Dict}
exec(compile(_s[_s.index('def normalize_answer'):_s.index('def ensure_lvr_config_defaults')], 'p', 'exec'), _ns)
fx = _ns['normalize_answer']
SP = re.compile(r"<\|(?:im_end|im_start|endoftext|lvr_start|lvr_end|lvr|lvr_latent_end)\|>")
SEVEN = ["Anomaly Detection", "Defect Classification", "Defect Localization",
         "Defect Description", "Defect Analysis", "Object Classification", "Object Analysis"]
DS = ["DS-MVTec", "MVTec-LOCO", "VisA", "GoodsAD"]
NORMAL_FLAG = "good"   # 官方 summary.py 預設


def score(pat):
    R = []
    for p in sorted(glob.glob(pat)):
        j = json.load(open(p))
        R.extend(j['results'] if isinstance(j, dict) and 'results' in j else j)
    if not R:
        return None
    cell = defaultdict(lambda: [0, 0])
    # 官方 helper/summary.py:98 -- Anomaly Detection 用平衡準確率
    #   (normal_acc + anomaly_acc)/2,normal 由影像路徑含 'good' 判定。
    det = defaultdict(lambda: {'normal': [0, 0], 'abnormal': [0, 0]})
    trunc = loops = 0
    for r in R:
        qt = r.get('question_type'); d = r.get('dataset_name') or r.get('dataset')
        raw = r.get('raw_response') or r.get('raw_output') or ''
        if '<answer>' not in raw: trunc += 1
        if raw.count('<|lvr_latent_end|>') > 64: loops += 1
        if qt in ("Object Structure", "Object Details"): qt = 'Object Analysis'
        if qt not in SEVEN or d not in DS: continue
        ok = fx(SP.sub('', raw).strip(), r.get('options') or {}) == (r.get('correct_answer') or '').strip()
        c = cell[(d, qt)]; c[0] += ok; c[1] += 1
        if qt == 'Anomaly Detection':
            img = r.get('image_path') or r.get('image') or ''
            if isinstance(img, list): img = img[-1] if img else ''
            k = 'normal' if NORMAL_FLAG in img else 'abnormal'
            det[d][k][0] += ok; det[d][k][1] += 1
    ps = {}
    for q in SEVEN:
        if q == 'Anomaly Detection':
            v = []
            for d in DS:
                n, a = det[d]['normal'], det[d]['abnormal']
                if not (n[1] or a[1]): continue
                na = n[0] / n[1] if n[1] else 0.0
                aa = a[0] / a[1] if a[1] else 0.0
                v.append((na + aa) / 2)
        else:
            v = [cell[(d, q)][0] / cell[(d, q)][1] for d in DS if cell[(d, q)][1]]
        ps[q] = 100 * sum(v) / len(v) if v else float('nan')
    return ps, sum(ps.values()) / 7, len(R), trunc, loops


def main(args):
    rows = []
    for a in args:
        lab, pat = a.rsplit('=', 1)   # labels contain '=' (e.g. "LVR λ=0.1"); globs do not
        r = score(pat)
        rows.append((lab, r))
    print(f"{'模型':30}" + "".join(f"{q.split()[0][:3] + q.split()[-1][:4]:>9}" for q in SEVEN)
          + f"{'Avg':>9}{'n':>8}{'截斷':>7}{'死迴圈':>8}")
    for lab, r in rows:
        if r is None:
            print(f"{lab:30}  (無資料)"); continue
        ps, av, n, tr, lp = r
        print(f"{lab:30}" + "".join(f"{ps[q]:9.2f}" for q in SEVEN) + f"{av:9.2f}{n:8d}{tr:7d}{lp:8d}")
    return rows


if __name__ == '__main__':
    main(sys.argv[1:])
