# NVDA Short-Term Trading Agent

## Objective
Build a professional research agent for short-term NVDA analysis (1-2 weeks) and weekly expiration pinning/close forecast.

## Inputs
- NVDA OHLCV data: daily, 15m, 5m
- Options chain by expiration
- Open interest, volume, IV, Greeks
- Market regime context: QQQ, SOXX, VIX, rates if available
- Earnings/calendar events if available

## Outputs
1. 1-2 week directional bias: bullish / neutral / bearish with probabilities
2. Friday close range forecast with confidence bands
3. Key levels: support/resistance, call wall, put wall, gamma wall, max pain
4. Strategy suggestions:
   - stock swing plan
   - debit spread / credit spread / calendar / iron condor / straddle avoidance
5. Risk notes and invalidation points

## Core logic
- Technical analysis
- Option chain structure analysis
- Gamma squeeze detection
- Dealer pinning / max pain logic
- Scoring + probability model
- Explainability in plain English and Chinese

## Constraints
- Educational / research only
- Must show uncertainty and risk
- Must separate facts, model inference, and strategy suggestion

## Evaluation
- Backtest past 12 months
- Weekly Friday close error
- Directional hit rate for 5d and 10d horizon
- Strategy PnL simulation

