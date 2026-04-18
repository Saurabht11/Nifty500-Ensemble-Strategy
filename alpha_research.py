#!/usr/bin/env python3
"""Alpha research: find which fundamental+technical factors predict forward returns."""
import pandas as pd, numpy as np, glob, os, warnings, sys
warnings.filterwarnings('ignore')
from datetime import datetime, timedelta

STOCK_DIR = 'stock_data'
FIN_FILE = 'Nifty500_data_financial.csv'

def excel_to_date(val):
    try:
        return datetime(1899,12,30) + timedelta(days=int(float(val)))
    except:
        return None

def build_factors(fin):
    records = []
    for _, row in fin.iterrows():
        sym = row['NSE Code']
        rd = excel_to_date(row.get('Result Announced Date'))
        if rd is None: continue
        d = {'symbol': sym, 'result_date': rd}
        cfo = pd.to_numeric(row.get('Cash from Operating Activity Annual'), errors='coerce')
        ta = pd.to_numeric(row.get('Total Assets Annual'), errors='coerce')
        rev = pd.to_numeric(row.get('Operating Revenue Annual'), errors='coerce')
        np_ = pd.to_numeric(row.get('Net Profit Annual'), errors='coerce')
        cfi = pd.to_numeric(row.get('Cash from Investing Activity Annual'), errors='coerce')
        mcap = pd.to_numeric(row.get('Market Capitalization'), errors='coerce')
        shf = pd.to_numeric(row.get('Total ShareHolders Funds Annual'), errors='coerce')
        
        d['cfo_roa'] = cfo/ta if pd.notna(ta) and ta>0 and pd.notna(cfo) else np.nan
        d['accruals'] = (np_-cfo)/ta if pd.notna(ta) and ta>0 and pd.notna(np_) and pd.notna(cfo) else np.nan
        fcf = (cfo+cfi) if pd.notna(cfo) and pd.notna(cfi) else np.nan
        d['fcf_yield'] = fcf/mcap if pd.notna(fcf) and pd.notna(mcap) and mcap>0 else np.nan
        d['fcf_ta'] = fcf/ta if pd.notna(fcf) and pd.notna(ta) and ta>0 else np.nan
        d['opm'] = pd.to_numeric(row.get('Operating Profit Margin Qtr %'), errors='coerce')
        opm4 = pd.to_numeric(row.get('Operating Profit Margin Qtr 4Qtr ago %'), errors='coerce')
        d['opm_change'] = d['opm'] - opm4 if pd.notna(d['opm']) and pd.notna(opm4) else np.nan
        d['npm'] = pd.to_numeric(row.get('Net Profit Margin Qtr %'), errors='coerce')
        d['roe'] = pd.to_numeric(row.get('ROE Annual %'), errors='coerce')
        roe1 = pd.to_numeric(row.get('ROE Annual 1Yr Ago %'), errors='coerce')
        d['roe_chg'] = d['roe'] - roe1 if pd.notna(d['roe']) and pd.notna(roe1) else np.nan
        d['roa'] = pd.to_numeric(row.get('RoA Annual %'), errors='coerce')
        roa1 = pd.to_numeric(row.get('RoA Annual 1Yr Ago %'), errors='coerce')
        d['roa_chg'] = d['roa'] - roa1 if pd.notna(d['roa']) and pd.notna(roa1) else np.nan
        d['de'] = pd.to_numeric(row.get('Long Term Debt To Equity Annual'), errors='coerce')
        de1 = pd.to_numeric(row.get('Long Term Debt To Equity Annual 1Yr Ago'), errors='coerce')
        d['de_chg'] = d['de'] - de1 if pd.notna(d['de']) and pd.notna(de1) else np.nan
        d['rev_g'] = pd.to_numeric(row.get('Revenue Growth Annual YoY %'), errors='coerce')
        d['rev_g_qtr'] = pd.to_numeric(row.get('Revenue Growth Qtr YoY %'), errors='coerce')
        d['np_g'] = pd.to_numeric(row.get('Net Profit Annual YoY Growth %'), errors='coerce')
        d['eps_surp'] = pd.to_numeric(row.get('Forecaster Estimates Quarter EPS Surprise %'), errors='coerce')
        d['rev_surp'] = pd.to_numeric(row.get('Forecaster Estimates Quarter Revenue Surprise %'), errors='coerce')
        d['fii_chg'] = pd.to_numeric(row.get('FII holding change QoQ %'), errors='coerce')
        d['inst_chg'] = pd.to_numeric(row.get('Institutional holding change QoQ %'), errors='coerce')
        d['promoter_chg'] = pd.to_numeric(row.get('Promoter holding change QoQ %'), errors='coerce')
        d['promoter_pledge'] = pd.to_numeric(row.get('Promoter holding pledge percentage % Qtr'), errors='coerce')
        d['wc_turn'] = pd.to_numeric(row.get('Working Capital Turnover Annual'), errors='coerce')
        d['int_cov'] = pd.to_numeric(row.get('Interest Coverage Ratio Annual'), errors='coerce')
        d['pe'] = pd.to_numeric(row.get('PE TTM Price to Earnings'), errors='coerce')
        d['pb'] = pd.to_numeric(row.get('Price to Book Value Adjusted'), errors='coerce')
        d['peg'] = pd.to_numeric(row.get('PEG TTM PE to Growth'), errors='coerce')
        d['current_ratio'] = pd.to_numeric(row.get('Current Ratio Annual'), errors='coerce')
        d['asset_turn'] = pd.to_numeric(row.get('Asset Turnover Annual %'), errors='coerce')
        d['fwd_eps_g'] = pd.to_numeric(row.get('Forecaster Estimates 1Y forward EPS Growth Annual %'), errors='coerce')
        d['fwd_rev_g'] = pd.to_numeric(row.get('Forecaster Estimates 1Y forward Annual Revenue Growth %'), errors='coerce')
        d['div_yield'] = pd.to_numeric(row.get('Dividend Rate Annual %'), errors='coerce')
        
        # CFO quality: is CFO > Net Profit (cash earnings > accrual earnings)
        d['cash_quality'] = 1 if pd.notna(cfo) and pd.notna(np_) and cfo > np_ else 0
        
        records.append(d)
    return pd.DataFrame(records)

def add_technical_factors(factors_df):
    """Add price/volume technical factors computed at result_date."""
    tech_records = []
    for _, frow in factors_df.iterrows():
        sym = frow['symbol']
        pf = f'{STOCK_DIR}/{sym}_data.csv'
        if not os.path.exists(pf): continue
        pdf = pd.read_csv(pf, parse_dates=['Date']).sort_values('Date').reset_index(drop=True)
        rd = frow['result_date']
        mask = pdf['Date'] <= pd.Timestamp(rd)
        if mask.sum() < 200: continue
        
        idx = mask[::-1].idxmax()  # last row <= result_date
        d = {'symbol': sym}
        
        close = pdf['Close'].values
        volume = pdf['Volume'].values
        
        # Price momentum
        if idx >= 21:
            d['mom_1m'] = (close[idx] - close[idx-21]) / close[idx-21] * 100
        if idx >= 63:
            d['mom_3m'] = (close[idx] - close[idx-63]) / close[idx-63] * 100
        if idx >= 126:
            d['mom_6m'] = (close[idx] - close[idx-126]) / close[idx-126] * 100
        if idx >= 252:
            d['mom_12m'] = (close[idx] - close[idx-252]) / close[idx-252] * 100
        
        # RSI 14
        if idx >= 15:
            deltas = np.diff(close[idx-14:idx+1])
            gains = np.where(deltas > 0, deltas, 0).mean()
            losses = np.where(deltas < 0, -deltas, 0).mean()
            rs = gains / losses if losses > 0 else 100
            d['rsi_14'] = 100 - 100/(1+rs)
        
        # MA position
        if idx >= 50:
            ma50 = close[idx-49:idx+1].mean()
            d['price_vs_ma50'] = (close[idx] - ma50) / ma50 * 100
        if idx >= 200:
            ma200 = close[idx-199:idx+1].mean()
            d['price_vs_ma200'] = (close[idx] - ma200) / ma200 * 100
        
        # Volume trend (avg volume last 20d vs 60d)
        if idx >= 60:
            v20 = volume[idx-19:idx+1].mean()
            v60 = volume[idx-59:idx+1].mean()
            d['vol_ratio'] = v20 / v60 if v60 > 0 else np.nan
        
        # Volatility (20-day std of returns)
        if idx >= 21:
            rets = np.diff(np.log(close[idx-20:idx+1]))
            d['volatility_20d'] = rets.std() * np.sqrt(252) * 100
        
        # 52-week high distance
        if idx >= 252:
            high_52w = pdf['High'].values[idx-252:idx+1].max()
            d['dist_52w_high'] = (close[idx] - high_52w) / high_52w * 100
        
        tech_records.append(d)
    return pd.DataFrame(tech_records)

def compute_forward_returns(factors_df, horizons=[31, 45, 63, 90]):
    fwd = []
    for _, frow in factors_df.iterrows():
        sym = frow['symbol']
        pf = f'{STOCK_DIR}/{sym}_data.csv'
        if not os.path.exists(pf): continue
        pdf = pd.read_csv(pf, parse_dates=['Date']).sort_values('Date').reset_index(drop=True)
        rd = frow['result_date']
        mask = pdf['Date'] >= pd.Timestamp(rd)
        if mask.sum() < max(horizons)+5: continue
        idx = mask.idxmax()
        p0 = pdf.loc[idx, 'Close']
        d = {'symbol': sym}
        for h in horizons:
            if idx+h < len(pdf):
                d[f'fwd_{h}d'] = (pdf.loc[idx+h, 'Close']-p0)/p0*100
        fwd.append(d)
    return pd.DataFrame(fwd)

def main():
    print("Loading financial data...")
    fin = pd.read_csv(FIN_FILE)
    
    print("Building fundamental factors...")
    factors_df = build_factors(fin)
    print(f"  {len(factors_df)} symbols with fundamentals")
    
    print("Adding technical factors...")
    tech_df = add_technical_factors(factors_df)
    print(f"  {len(tech_df)} symbols with technicals")
    
    merged = factors_df.merge(tech_df, on='symbol', how='inner')
    
    print("Computing forward returns...")
    fwd_df = compute_forward_returns(merged)
    if fwd_df.empty:
        print("  ERROR: No forward returns computed. Check data.")
        return
    merged = merged.merge(fwd_df, on='symbol', how='inner')
    print(f"  {len(merged)} symbols with forward returns")
    
    # Factor list
    fund_factors = ['cfo_roa','accruals','fcf_yield','fcf_ta','opm','opm_change','npm',
                    'roe','roe_chg','roa','roa_chg','de','de_chg','rev_g','rev_g_qtr',
                    'np_g','eps_surp','rev_surp','fii_chg','inst_chg','promoter_chg',
                    'promoter_pledge','wc_turn','int_cov','pe','pb','peg','current_ratio',
                    'asset_turn','fwd_eps_g','fwd_rev_g','div_yield','cash_quality']
    tech_factors = ['mom_1m','mom_3m','mom_6m','mom_12m','rsi_14','price_vs_ma50',
                    'price_vs_ma200','vol_ratio','volatility_20d','dist_52w_high']
    all_factors = fund_factors + tech_factors
    
    for horizon in ['fwd_31d','fwd_45d','fwd_63d']:
        if horizon not in merged.columns: continue
        print(f"\n{'='*60}")
        print(f"=== Rank Correlations with {horizon} ===")
        print(f"{'='*60}")
        corrs = []
        for f in all_factors:
            valid = merged[[f,horizon]].dropna()
            if len(valid) < 30: continue
            rc = valid[f].rank().corr(valid[horizon].rank())
            corrs.append((f, rc, len(valid)))
        corrs.sort(key=lambda x: abs(x[1]), reverse=True)
        for f, rc, n in corrs:
            tag = "***" if abs(rc) > 0.10 else "**" if abs(rc) > 0.07 else "*" if abs(rc) > 0.05 else ""
            print(f"  {f:22s}: rank_corr={rc:+.4f}  n={n:3d}  {tag}")
    
    # Quintile analysis for top factors
    print(f"\n{'='*60}")
    print("=== Quintile Analysis (31d forward returns) ===")
    print(f"{'='*60}")
    if 'fwd_31d' in merged.columns:
        for f in all_factors:
            valid = merged[[f,'fwd_31d']].dropna()
            if len(valid) < 50: continue
            try:
                valid = valid.copy()
                valid['q'] = pd.qcut(valid[f], 5, labels=False, duplicates='drop')
                qm = valid.groupby('q')['fwd_31d'].agg(['mean','count'])
                if len(qm) >= 4:
                    spread = qm['mean'].iloc[-1] - qm['mean'].iloc[0]
                    mono = 'MONOTONIC' if all(qm['mean'].iloc[i] <= qm['mean'].iloc[i+1] for i in range(len(qm)-1)) or all(qm['mean'].iloc[i] >= qm['mean'].iloc[i+1] for i in range(len(qm)-1)) else ''
                    print(f"  {f:22s}: Q1={qm['mean'].iloc[0]:+.2f}%  Q5={qm['mean'].iloc[-1]:+.2f}%  spread={spread:+.2f}%  {mono}")
            except:
                pass
    
    # Composite score test
    print(f"\n{'='*60}")
    print("=== Composite Score Test ===")
    print(f"{'='*60}")
    # Normalize factors to percentile ranks, combine
    score_cols = []
    df = merged.copy()
    for f in all_factors:
        if df[f].notna().sum() < 100: continue
        # Higher is better for most, but invert these:
        invert = f in ['accruals','de','de_chg','pe','pb','peg','promoter_pledge','volatility_20d']
        pctile = df[f].rank(pct=True)
        if invert:
            pctile = 1 - pctile
        df[f'rank_{f}'] = pctile
        score_cols.append(f'rank_{f}')
    
    df['composite'] = df[score_cols].mean(axis=1)
    if 'fwd_31d' in df.columns:
        valid = df[['composite','fwd_31d']].dropna()
        rc = valid['composite'].rank().corr(valid['fwd_31d'].rank())
        print(f"  Equal-weight composite rank_corr with 31d fwd: {rc:+.4f}")
        valid = valid.copy()
        valid['q'] = pd.qcut(valid['composite'], 5, labels=False, duplicates='drop')
        qm = valid.groupby('q')['fwd_31d'].agg(['mean','count'])
        for qi in range(len(qm)):
            print(f"    Q{qi+1}: mean_ret={qm['mean'].iloc[qi]:+.2f}%  count={qm['count'].iloc[qi]}")
    
    merged.to_csv('ensemble_results/alpha_research_data.csv', index=False)
    print("\nData saved to ensemble_results/alpha_research_data.csv")

if __name__ == '__main__':
    main()
