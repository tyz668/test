from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parent/'outputs'/'formal'
rows=[]
for p in root.glob('*/*/seed*/metrics.csv'):
    model,method,seed=p.relative_to(root).parts[:3]; d=pd.read_csv(p)
    for family,g in d.groupby('metric_family'):
        for scope,h in [('global',g[g.battery_id=='GLOBAL']),('battery_equal',g[g.battery_id!='GLOBAL'])]:
            rows.append({'model':model,'method':method,'seed':seed,'family':family,'scope':scope,**h[['rmse','mae','r2']].mean().to_dict()})
if not rows: raise SystemExit('No formal results')
d=pd.DataFrame(rows); d.to_csv(root/'seed_metrics.csv',index=False)
d.groupby(['model','method','family','scope'])[['rmse','mae','r2']].agg(['mean','std','count']).to_csv(root/'summary.csv'); print(root/'summary.csv')
