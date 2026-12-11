"""Usage: python code/10_q3_regional_gaps.py q3_domestic.csv output_directory"""
import argparse
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load(path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive, archive.open("q3_domestic.csv") as stream:
            return pd.read_csv(stream)
    return pd.read_csv(path)


def summarize(g):
    return dict(postings=len(g), boards=g.board.nunique(), median_pct=g.gap_pct.median(),
                q25_pct=g.gap_pct.quantile(.25), q75_pct=g.gap_pct.quantile(.75),
                median_dollars=g.gap_usd.median(), zero_gaps=(g.gap_pct==0).sum(),
                at_least_10_pct=(g.gap_pct>=10-1e-9).sum(),at_least_20_pct=(g.gap_pct>=20-1e-9).sum())


def analyze(path, out):
    out.mkdir(parents=True,exist_ok=True)
    d=load(path)
    assert d[['job_id','region','level','low','high']].notna().all().all()
    assert ((d.currency=='USD') & (d.period=='year') & (d.pay_type=='base') & (d.scope=='us_region')).all()
    assert ((d.low>0) & (d.high>=d.low)).all()
    d['midpoint']=(d.low+d.high)/2
    assert np.allclose(d.midpoint,d.mid)
    d['board']=d.job_id.str.rsplit(':',n=1).str[0]
    d['level_key']=d['level'].str.lower().str.split().str.join(' ')
    d['region_key']=d.region.str.lower().str.split().str.join(' ')
    keys=['job_id','level_key']
    assert not d.duplicated(keys+['region_key']).any()
    groups=d.groupby(keys)
    assert groups.size().min()>=2
    top=groups.midpoint.transform('max')
    assert np.allclose(100*(top-d.midpoint)/top,d.gap_pct,atol=.001)
    lev=groups.agg(board=('board','first'),role_group=('role_group','first'),source=('source','first'),
                   regions=('region','size'),top_mid=('midpoint','max'),bottom_mid=('midpoint','min')).reset_index()
    lev['gap_usd']=lev.top_mid-lev.bottom_mid
    lev['gap_pct']=100*lev.gap_usd/lev.top_mid
    jobs=lev.groupby('job_id').agg(board=('board','first'),role_group=('role_group','first'),
        source=('source','first'),levels=('level_key','size'),gap_usd=('gap_usd','mean'),gap_pct=('gap_pct','mean')).reset_index()
    jobs.to_csv(out/'posting_gaps.csv',index=False)
    lev.to_csv(out/'level_gaps.csv',index=False)
    series={'All postings':jobs,**dict(list(jobs.groupby('role_group'))),**dict(list(jobs.groupby('source')))}
    flagged=d.loc[d.high/d.low>10,'job_id'].unique()
    series['Exclude postings with any upper/lower ratio above 10']=jobs[~jobs.job_id.isin(flagged)]
    pd.DataFrame({k:summarize(g) for k,g in series.items()}).T.rename_axis('group').to_csv(out/'gap_summary.csv')
    # Keep only unambiguous, standalone geographic labels for named pair comparisons.
    aliases={'New York City':['new york city','new york, ny','nyc'],
             'Denver':['denver','denver, co'],'Charlotte':['charlotte','charlotte, nc'],
             'San Francisco':['san francisco','san francisco, ca'],
             'California':['california'],'Colorado':['colorado'],'Virginia':['virginia'],
             'Bellevue':['bellevue','bellevue, wa'],'Pittsburgh':['pittsburgh','pittsburgh, pa']}
    lookup={v:k for k,values in aliases.items() for v in values}
    named=d.assign(place=d.region_key.map(lookup)).dropna(subset='place')
    records=[]
    for (jid,lvl),sub in named.groupby(keys):
        if sub.place.duplicated().any(): continue
        for a,b in combinations(sub.sort_values('place').itertuples(),2):
            records.append(dict(job_id=jid,board=a.board,first=a.place,second=b.place,
                                diff_usd=a.midpoint-b.midpoint,diff_pct=100*(a.midpoint/b.midpoint-1)))
    pairs=pd.DataFrame(records).groupby(['first','second','job_id','board'],as_index=False)[['diff_usd','diff_pct']].mean()
    result=pairs.groupby(['first','second']).agg(postings=('job_id','size'),boards=('board','nunique'),
                   median_first_minus_second_usd=('diff_usd','median'),median_pct_relative_to_second=('diff_pct','median')).reset_index()
    result.query('postings >= 5').sort_values('postings',ascending=False).to_csv(out/'named_pairs.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained')
    ax.hist(jobs.gap_pct,bins=np.arange(0,52,2),color='#226865',edgecolor='white')
    med=jobs.gap_pct.median()
    ax.axvline(med,color='#8e4229',linestyle='--',label=f'Median: {med:.1f}%')
    ax.set(title='How far does the lowest regional midpoint fall below the highest?',
           xlabel='Within-posting midpoint gap (% of highest regional midpoint)',ylabel='Number of postings')
    ax.legend(frameon=False)
    fig.savefig(out/'regional_gap_distribution.pdf')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    analyze(args.input,args.output)
