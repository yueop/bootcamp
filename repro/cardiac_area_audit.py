"""Post-hoc area audit. Uses GT area only and keeps raw scores."""
from .cardiac_external import RUNS, summary, write
import csv


def audit(out):
    with (out/'frames.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['source']=='native']
    stats=[]
    for cutoff in (100,1000):
        valid=[r for r in rows if min(int(r['LV_gt']),int(r['LA_gt']))>=cutoff]
        for r in valid:
            for k in ('LV','LA','pair'):
                r[k]=float(r[k])
        for name,sub in [('both',valid),('G',[r for r in valid if r['site']=='G']),
                         ('R',[r for r in valid if r['site']=='R']),
                         ('intact',[r for r in valid if r['video_truncated']=='False'])]:
            stats.extend(summary(sub,f'{name}_{cutoff}',k) for k in ('LV','LA','pair'))
    write(out/'area_audit.csv',stats)


if __name__=='__main__':
    audit(RUNS/'external_e6/cardiac')
