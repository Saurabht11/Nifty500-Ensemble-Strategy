#!/usr/bin/env python3
"""Factor analysis: find which factors predict 6-month returns cross-sectionally."""
import pandas as pd, numpy as np, os, warnings, sys
warnings.filterwarnings('ignore')

fin = pd.read_csv('Nifty500_data_financial.csv')
records = []
for _, row in fin.iterrows():
    sym = row['NSE Code']
    pf = f'stock_data/{sym}_data.csv'
    if not os.path.exists(pf): continue
    pdf = pd.read_csv(pf, parse_dates=['Date']).sort_values('Date').reset_index(drop=True)
    if len(pdf) < 252: continue
    li = len(pdf) - 1
    p_now = pdf.loc[li, 'Close']
    d = {'symbol': sym}
    # Returns
    if li >= 126: d['ret_6m'] = (p_now - pdf.loc[li-126,'Close'])/pdf.loc[li-126,'Close']*100
    if li >= 252: d['ret_1y'] = (p_now - pdf.loc[li-252,'Close'])/pdf.loc[li-252,'Close']*100
    # Fundamentals
    def g(col): return pd.to_numeric(row.get(col), errors='coerce')
    cfo=g('Cash from Operating Activity Annual'); ta=g('Total Assets Annual')
    rev=g('Operating Revenue Annual'); np_=g('Net Profit Annual')
    cfi=g('Cash from Investing Activity Annual'); mcap=g('Market Capitalization')
    d['cfo_roa'] = cfo/ta if pd.notna(ta) and ta>0 and pd.notna(cfo) else np.nan
    d['accruals'] = (np_-cfo)/ta if pd.notna(ta) and ta>0 and pd.notna(np_) and pd.notna(cfo) else np.nan
    fcf = (cfo+cfi) if pd.notna(cfo) and pd.notna(cfi) else np.nan
    d['fcf_yield'] = fcf/mcap if pd.notna(fcf) and pd.notna(mcap) and mcap>0 else np.nan
    d['opm'] = g('Operating Profit Margin Qtr %')
    opm4 = g('Operating Profit Margin Qtr 4Qtr ago %')
    d['opm_chg'] = d['opm']-opm4 if pd.notna(d['opm']) and pd.notna(opm4) else np.nan
    d['roe'] = g('ROE Annual %')
    d['roe_chg'] = d['roe']-g('ROE Annual 1Yr Ago %') if pd.notna(d['roe']) and pd.notna(g('ROE Annual 1Yr Ago %')) else np.nan
    d['roa'] = g('RoA Annual %')
    d['roa_chg'] = d['roa']-g('RoA Annual 1Yr Ago %') if pd.notna(d['roa']) and pd.notna(g('RoA Annual 1Yr Ago %')) else np.nan
    d['de'] = g('Long Term Debt To Equity Annual')
    de1 = g('Long Term Debt To Equity Annual 1Yr Ago')
    d['de_chg'] = d['de']-de1 if pd.notna(d['de']) and pd.notna(de1) else np.nan
    d['rev_g'] = g('Revenue Growth Annual YoY %')
    d['rev_g_q'] = g('Revenue Growth Qtr YoY %')
    d['np_g'] = g('Net Profit Annual YoY Growth %')
    d['eps_surp'] = g('Forecaster Estimates Quarter EPS Surprise %')
    d['fii_chg'] = g('FII holding change QoQ %')
    d['inst_chg'] = g('Institutional holding change QoQ %')
    d['prom_chg'] = g('Promoter holding change QoQ %')
    d['prom_pledge'] = g('Promoter holding pledge percentage % Qtr')
    d['int_cov'] = g('Interest Coverage Ratio Annual')
    d['pe'] = g('PE TTM Price to Earnings')
    d['pb'] = g('Price to Book Value Adjusted')
    d['current_ratio'] = g('Current Ratio Annual')
    d['asset_turn'] = g('Asset Turnover Annual %')
    d['fwd_eps_g'] = g('Forecaster Estimates 1Y forward EPS Growth Annual %')
    d['cash_quality'] = 1 if pd.notna(cfo) and pd.notna(np_) and cfo > np_ else 0
    d['div_yield'] = g('Dividend Rate Annual %')
    d['npm'] = g('Net Profit Margin Qtr %')
    d['wc_turn'] = g('Working Capital Turnover Annual')
    # Technicals
    close=pdf['Close'].values; vol=pdf['Volume'].values
    if li>=21: d['mom_1m']=(close[li]-close[li-21])/close[li-21]*100
    if li>=63: d['mom_3m']=(close[li]-close[li-63])/close[li-63]*100
    if li>=126: d['mom_6m']=(close[li]-close[li-126])/close[li-126]*100
    if li>=50: d['vs_ma50']=(close[li]-close[li-49:li+1].mean())/close[li-49:li+1].mean()*100
    if li>=200: d['vs_ma200']=(close[li]-close[li-199:li+1].mean())/close[li-199:li+1].mean()*100
    if li>=252: d['dist_52w_hi']=(close[li]-pdf['High'].values[li-252:li+1].max())/pdf['High'].values[li-252:li+1].max()*100
    if li>=60:
        v20=vol[li-19:li+1].mean(); v60=vol[li-59:li+1].mean()
        d['vol_ratio']=v20/v60 if v60>0 else np.nan
    if li>=15:
        deltas=np.diff(close[li-14:li+1])
        gains=np.where(deltas>0,deltas,0).mean()
        losses=np.where(deltas<0,-deltas,0).mean()
        rs=gains/losses if losses>0 else 100
        d['rsi_14']=100-100/(1+rs)
    if li>=21:
        d['vol_20d']=np.diff(np.log(close[li-20:li+1])).std()*np.sqrt(252)*100
    records.append(d)

df = pd.DataFrame(records)
out = open('alpha_research_output.txt','w')
def p(s): print(s); out.write(s+'\n')

p(f"Universe: {len(df)} symbols")
p(f"6m return: mean={df['ret_6m'].mean():.2f}%, med={df['ret_6m'].median():.2f}%")

factors = ['cfo_roa','accruals','fcf_yield','opm','opm_chg','npm',
           'roe','roe_chg','roa','roa_chg','de','de_chg','rev_g','rev_g_q',
           'np_g','eps_surp','fii_chg','inst_chg','prom_chg','prom_pledge',
           'int_cov','pe','pb','current_ratio','asset_turn','fwd_eps_g',
           'cash_quality','div_yield','wc_turn',
           'mom_1m','mom_3m','mom_6m','vs_ma50','vs_ma200','dist_52w_hi',
           'vol_ratio','rsi_14','vol_20d']

p(f"\n=== RANK CORR with ret_6m (sorted by |corr|) ===")
corrs = []
for f in factors:
    valid = df[[f,'ret_6m']].dropna()
    if len(valid)<30: continue
    rc = valid[f].rank().corr(valid['ret_6m'].rank())
    corrs.append((f, rc, len(valid)))
corrs.sort(key=lambda x: abs(x[1]), reverse=True)
for f, rc, n in corrs:
    star = "***" if abs(rc)>0.15 else "**" if abs(rc)>0.10 else "*" if abs(rc)>0.05 else ""
    p(f"  {f:20s}: {rc:+.4f}  n={n}  {star}")

p(f"\n=== QUINTILE SPREADS (6m return) ===")
for f in factors:
    valid = df[[f,'ret_6m']].dropna()
    if len(valid)<50: continue
    try:
        valid = valid.copy()
        valid['q'] = pd.qcut(valid[f], 5, labels=False, duplicates='drop')
        qm = valid.groupby('q')['ret_6m'].mean()
        if len(qm)>=4:
            spread = qm.iloc[-1]-qm.iloc[0]
            p(f"  {f:20s}: Q1={qm.iloc[0]:+6.2f}%  Q5={qm.iloc[-1]:+6.2f}%  spread={spread:+6.2f}%")
    except: pass

out.close()
