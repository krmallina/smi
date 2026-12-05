![cf48c501-9030-4cec-9dde-cf5cc067dbe1](https://github.com/user-attachments/assets/20251d2d-fdf2-4197-b166-d091e752e3ed)

| # | Project | What it is | Open |
|---|---|---|---|
| 1 | 🧭 **[3axis](#1--3axis-governed-ai-for-enterprise-systems)** | Governed AI for enterprise systems: AI plans and proposes, every action takes the governed path | [Live UI](https://krmallina.github.io/smi/3axis/) · [Demo script](#demo-script) · [Architecture](https://drive.google.com/file/d/1byLHnl5Kzu4X7fNW06IH10amMUJNuq17/view?usp=sharing) · demo access on request |
| 2 | 🏥 **[3axish](#2--3axish-governed-ai-for-clinical-care)** | Governed AI for clinical care: alerts, triage, readmission risk and billing, on the same governed path | [Live UI](https://krmallina.github.io/smi/3axish/) · demo access on request |
| 3 | 📊 **[Dashboard](#3--dashboard)** | Stocks and ETFs: alerts, ML breakout and crash scores, indicators, trade setups | [App](https://krmallina.github.io/smi/data/dashboard.html) · [ML guide](ML_GUIDE.md) |
| 4 | 📈 **[Summary](#4--summary)** | Daily, weekly and monthly signals and a consensus call per ticker | [App](https://krmallina.github.io/smi/data/summary.html) |
| 5 | 🎁 **Giftwise** | Gift giving on the same governed path: gift profiles, occasions, giving goals, recommendations, community stories and social impact | [UI](https://krmallina.github.io/smi/giftwise/) · backend not hosted yet |

---

## 1. 🧭 3axis: governed AI for enterprise systems

[Live UI](https://krmallina.github.io/smi/3axis/) · [Demo script](#demo-script) · [Architecture](https://drive.google.com/file/d/1byLHnl5Kzu4X7fNW06IH10amMUJNuq17/view?usp=sharing) · demo access on request

### 🎯 The problem

Enterprises don't hold AI agents back from production systems because the models are weak. They hold them back because of governance: an agent acting outside the business rules, model cost nobody can predict, and every customer forking the product to fit its own rules.

### 🧩 What 3axis is

A working enterprise platform, built end to end, where AI plans and proposes but every action takes the same governed path as a person's. One system covers HR, payroll, onboarding, benefits, leave, recruiting, appraisals, nurse staffing, sales pricing and analytics. It is organised on three axes:
- **Meaning:** the business (objects, rules, roles, plans, metrics) is declared once in a knowledge model and compiled into a signed, versioned package per tenant.
- **Change:** every change is committed together with its event and delivered in order to the services, search, analytics and workflows that depend on it.
- **Delivery:** service code, APIs, tests and screens are generated from the same model and held to it by a CI gate.

<a id="demo-script"></a>

### 🎬 Demo script

A guided tour of the [live console](https://krmallina.github.io/smi/3axis/) for a presenter. It takes 35–45 minutes. You sign in once, as the implementation consultant **Hana Ito**, and act as other people through delegation: you work with their role and their data, and every trace still names you as the one acting on their behalf.

> [!NOTE]
> **Before you start**
> - Sign in with the demo account you were given for Hana Ito (ask for demo access).
> - **Working as** (top right) switches people. A banner shows whom you are acting as, with **Back to Hana Ito**.
> - Each **Ask** field has a mic button: you can speak the question, then read it and press Ask.

---

### 1️⃣ Part 1 · Other people's view, through delegation

#### 1. Sales VP: Ask Analytics
1. **Working as** → *sales vp* → **Vera Moss**.
2. **Analytics → Ask Analytics**. Ask: *Why did our quote win rate drop in the West last quarter?*
3. Read the answer: the metric and its version, the variant for her role, the owner, and the drivers, each with the queries it cites.
4. Scroll to **What moved, by cohort**: each cohort's win rate in both quarters. Small groups stay hidden.
5. Click a cited query: **Query …** shows the SQL the engine compiled, its parameters and the result.

> [!TIP]
> **Say:** the model never writes SQL. Metrics are declared once. The engine computes every number, her role decides the variant and the rows, and every number links to the logged query behind it.

#### 2. Security officer: Security Monitoring
1. **Working as** → *security officer* → **Sela Moon**.
2. **Identity & Security → Security Monitoring**.
3. Show **Security: people and role data**, the cases opened when people and role data leave through any layer, with a score and what was contained. Then **Refused requests** and **Acting on someone's behalf**, where your own delegation as Hana appears.

> [!TIP]
> **Say:** the data-theft watch scores every layer: the API, exports, the database and refused requests. Acting for someone is always visible.

#### 3. Back to Hana
Press **Back to Hana Ito** in the banner.

---

### 2️⃣ Part 2 · The AI services, as Hana

#### 4. AI Services → Knowledge Graph
1. Ask: *What happens if we close department 30?*
2. Show the **answer**: the validated claims, the rule chain (D2 blocks closing while employees remain), a confidence, and the proposal simulated and rolled back.
3. Open **The context behind it**, five layers: **Retrieval** (how the words were read), **Ontology** (the terms around it and how they relate), **Provenance** (who vouches, and how current), **Knowledge graph** (the facts) and **Rules and metrics**.
4. Ask: *What medical plans am I eligible for?* Show how *I* is read from the sign-in, and which plans the rules allow.

> [!TIP]
> **Say:** a validator checks every claim against an ontology term, a graph fact or a rule before anyone sees it. Words the ontology lacks are named as gaps, not guessed.

#### 5. AI Services → ML Models
Press **Compare algorithms** for the application-fit model. Several algorithms are scored on the same data, and only a model that passes its quality gate can be activated.

#### 6. AI Services → AI Configuration
- **AI mode**: one switch turns every model call off.
- **Ontology gaps**: words people used that the ontology doesn't have yet, for the curators.
- **Models**: each model task, its use by task and day, and **Cost per request, by intent**.

#### 7. AI Services → AI Assistant
1. Ask: *Scott reports to Ford*. The assistant proposes the action; it doesn't act until it is confirmed.
2. Scroll to **How results are reached**:
   - **Last 25 assistant and knowledge requests**: open one to see how it was resolved (keyword, meaning or model, and where each value came from).
   - **Last 25 setup checks, test runs and root-cause analyses**: open a root-cause analysis.

---

### 3️⃣ Part 3 · Configuration

#### 8. Configuration → Data Load
At **1. Business requirements**, press **Skip: choose objects myself**. **2. Plan** lists the setup objects in load order. Each load goes through a design review, a template, a test run and an approval.

#### 9. Bulk Import, Tenant Customization and Marketplace
- **Bulk Import**: the object types your role may load, each with its CSV template.
- **Tenant Customization**: the product rules, the tenant's own rules (they can only tighten), screen changes, and the layer versions, which can be switched off or rolled back.
- **Marketplace**: the kinds of bundle offered: business rules, rule values, screens, words and AI flows. Each is signed, previewed against your model and installed through approval.

#### 10. Configuration → Language Graph
Select **Employee**. Show its **Relations**, the **Product words** (fixed), and how a tenant adds its own words.

#### 11. Configuration → Agent Flows
The assistant's flows: each step an agent may take. A flow is checked so that every action is simulated and confirmed first.

---

### 4️⃣ Part 4 · The demo scripts

#### 12. Configuration → Demo Scripts
Each script tears down its previous run, runs every step as the right person through delegation, and checks what it expects, so a passing run also proves the demo still works. Run these in order, and talk through the steps as they tick off:

1. Document upload: read, check and file a new hire's documents
2. Autonomy: what the assistant may do by itself, with a confirmation, or only prepare
3. Benefit plans and rates from the yearly policy document: unstructured data into setup, through MCP
4. Diagnostic patterns: knowledge that ships, explains and learns
5. Appraisals with GitHub figures: structured data loaded through MCP by username
6. We're having a baby: a life-event plan with serial and parallel steps
7. ICU nurse can't make a shift: covered without a phone tree
8. A guided plan that corrects itself, and is evaluated
9. Guided setup load: design review, test run, approval and load
10. Root cause from a domain failure back to the setup data
11. Simulation: what would happen, with nothing written
12. Segregation of duties and SOX controls: no one approves their own request, and every step is on the record
13. Personal data under GDPR-style controls, and how far the assistant may act on it

> [!TIP]
> **Say, for the segregation-of-duties and SOX script:** a raise above 10% waits for a compensation approver. The HR lead can't decide it, and the approver is blocked too, because segregation of duties compares who really acted: the consultant behind both people. Nobody changes their own access, and the auditor reads the access review and the raise's audit trail: who acted, for whom, which rule, which model version.

> [!TIP]
> **Say, for the GDPR script:** one employee record, six people: payroll sees the national id, the HR lead the date of birth, the manager the birth year only, the auditor no salary, a sales rep nothing. A reveal works only where the role's view shows the field, and is recorded. The assistant's record of a request shows the account number redacted, and a termination is only prepared, never submitted by the assistant.

---

### 5️⃣ Part 5 · What happened

#### 13. Plans and Operations
- **Plans**: the plans the scripts started, each with its timeline (steps side by side ran in parallel) and its evaluation: the working time against the 72 hours expected, the people's tasks and any correction.
- **Operations**: the stations and their lag, the processes, the switches, and **Guided plans against what they expect**: within, not within and blocked. Any plan off its expectation is filed for operations by the root-cause agent.

> [!IMPORTANT]
> **Close:** every step today, by a person, the assistant, a plan or an agent, went through the same governed path, under the person's own role, with a trace.

---

### 📊 At a glance

| | |
|---|---|
| **Knowledge model** | 17 stripes plus tenant layers: 42 objects, 85 actions, 64 tested business rules, 5 guided plans, 28 roles |
| **Services** | An edge and 5 owner services, each with its own schema, pipeline and outbox, plus a generated Java REST and gRPC gateway |
| **Governed AI** | 7 model tasks behind one gateway: an AI kill switch, budgets per request and per day, a usage ledger, a cache and a timeout cooldown. Local models by default |
| **Agents** | 5 product agents (assistant, knowledge orchestrator, advisor, ML station, MCP clients) and 11 system identities, each with its own role and trace |
| **Quality** | 422 tests on a real database, 77% line coverage, one CI gate over the model, the generated code and a behaviour lock |
| **Compliance** | Segregation of duties enforced when a decision is made, even through delegation; a SOX-ready audit trail per request (actor, on whose behalf, rules, model version); access reviews with conflicting-role checks; personal data classified per field, masked by role in the database, never sent to a model where declared |
| **Demos** | 21 self-checking demo scripts that tear down and re-run themselves, about 76 s for all of them |

### 🧱 System components

- **One action pipeline:** a person, the assistant, a plan, an MCP agent or a system agent each acts through the same role checks, business rules, approvals and trace.
- **Change stream:** transactional outbox → ordered stream → stations for search, notifications, plans, ML scoring and an Iceberg analytics lake.
- **Guided plans:** multi-step plans across services that correct themselves (escalate, retry, compensate), and are evaluated against what they expect (at most 72 working hours). A plan off its expectation is filed for operations by the root-cause agent.
- **Diagnosis and root cause:** a replay finds the first divergence from the model. Diagnostic patterns ship, explain and learn from recurring failures.
- **Knowledge layer:** questions over the ontology and the knowledge graph. A validator checks every claim against a term, a fact or a rule before anyone sees it.
- **Data in:** guided setup loads, documents read in the platform (OCR), and MCP imports of structured data (GitHub figures for appraisals) and unstructured data (yearly benefits policy documents).
- **Tenant customization:** rules that only tighten, screens and vocabulary per tenant, released as layer versions. A marketplace offers signed, tested bundles.
- **Security:** signed tokens (EdDSA), an encrypted key wallet and a data-theft watch that scores every layer, from screens and exports to direct database reads.
- **Segregation of duties and SOX:** a request above its threshold waits for an approver of another role, and nobody behind the request may approve it, not even a consultant acting for both people. Nobody changes their own access. An auditor reads everything, changes nothing, and gets the access review and each request's audit trail.
- **GDPR-style privacy:** the model declares, per field, who may see it, how it is masked, whether it may reach a model and what analytics keeps. One record shows differently to each role; a reveal is allowed only where the role's view shows the field, and is recorded. Long numbers are redacted before any model, and consequential decisions about a person are only prepared by the assistant, never taken.
- **Voice:** every Ask field takes a spoken question, transcribed on the host; the person reads it and sends it.

### ▶️ Try it

The live console shows the role-based workspace, the AI assistant with voice, guided plans, diagnosis and root cause, analytics, the knowledge graph, tenant customization, the operations dashboard, and live demos of the segregation-of-duties, SOX and GDPR controls. Sign-in is required: ask for demo access, or for a guided walkthrough of the demo scripts.

---

## 2. 🏥 3axish: governed AI for clinical care

[Live UI](https://krmallina.github.io/smi/3axish/) · demo access on request

### 🎯 The problem

Hospitals already have their systems of record: the EHR, imaging, secure messaging. What clinicians lack is one
governed place where a critical result becomes an alert that reaches the right person in minutes, where risk is
assessed consistently, and where AI can help without ever acting outside the clinical rules or seeing protected health
information it shouldn't.

### 🧩 What 3axish is

A healthcare application on the same three-axis platform as 3axis: the clinical meaning (patients, encounters,
results, triage, alerts, readmission risk, billing suggestions, care options, orders) is declared once in a knowledge
model, every change takes the governed path, and AI proposes but never executes. It is built to sit alongside the
hospital's existing systems rather than replace them.

### 📊 At a glance

| | |
|---|---|
| **Knowledge model** | 17 objects, 35 actions, 19 tested clinical rules, 4 guided plans (triage a new result, high-risk alert, readmission watch, billing review), 15 roles |
| **Ways in** | Web console, REST through a Java gateway and the edge, gRPC, MCP agents under signed grants, CLI and bulk loads |
| **Governed AI** | 9 agent flows for the assistant (clinical questions, coding, acuity, length of stay, readmission, care coordination, protocol adherence): questions go to the knowledge agents and change nothing; actions are simulated and confirmed by the person first |
| **Compliance** | HIPAA messaging: no protected health information in any notification, inbox item or message; clinical fields classified, masked by role and never sent to a model; segregation of duties; every action traced |
| **Customization** | Each tenant's own rules (they only tighten), screens, words and agent flows, signed and approved by another person |

### 🧱 System components

- **One action pipeline:** a clinician, the assistant, a plan or a system agent acts through the same role checks,
  clinical rules, approvals and trace.
- **Guided plans:** a new result is triaged against thresholds; a high-risk finding raises an alert that is
  acknowledged, escalated and resolved; readmission risk is assessed and reviewed; billing suggestions are reviewed by
  a person.
- **Change stream:** transactional outbox → ordered stream → stations for search, the inbox, webhooks, plans and
  notifications.
- **Knowledge layer:** the ontology and the Language Graph, with every claim checked against a term, a fact or a rule.
- **Operations:** a control loop that watches lag, dead letters, restarts and drift, and an operations dashboard.

**Coming next:** device readings from bedside monitors and home devices, a worklist that orders each clinician's
patient cases by priority, alert escalation measured in minutes, and connections to the hospital's EHR, imaging system
and secure messaging.

### ▶️ Try it

The live console shows the clinical workspace, alerts and plans, the AI assistant with its agent flows, the Language
Graph, tenant customization and operations. Sign-in is required: ask for demo access.

---

## 3. 📊 Dashboard

[App](https://krmallina.github.io/smi/data/dashboard.html) · [ML guide](ML_GUIDE.md)

Stock and ETF dashboard with alerts, ML breakout and crash predictions, technical and fundamental indicators, trade setups and options hints. It refreshes about every 20 minutes during US market hours.

---

## 4. 📈 Summary

[App](https://krmallina.github.io/smi/data/summary.html)

One sortable table of daily, weekly and monthly signals, trends and a consensus call for each ticker.

---

## 📚 Dashboard and Summary: features and setup

### Machine Learning Integration

#### 🚀 ML-Powered Stock Predictions (NEW!)
**Identify the Next NVDA, MU Before They Breakout**: Machine learning model trained on historical winners/losers to predict:
- **Breakout Score (0-100%)**: Stocks with >100% gain potential (like NVDA, MU patterns)
- **Crash Risk (0-100%)**: Stocks at risk of >50% decline
- **Prediction**: BREAKOUT, CRASH, or NEUTRAL classification
- **Confidence**: Model certainty (0-100%)
- **Historical Performance Tracking**: Tracks prediction accuracy over time with win rates and expected returns (rolling 7-day window, old predictions automatically cleaned up)
- **Options Strategy Suggestions**: Rule-based recommendations for buying calls/puts based on technical indicators
- **Integrated in INDICATORS Column**: ML breakout/crash scores are now fully merged into the INDICATORS column (no separate column).
- Color-coded: 🟢 Green (≥70%), 🟠 Orange (50-69%), Gray (<50%)
- ⚠️ Crash warnings for high-risk stocks
- **30 Technical + Fundamental Indicators**: RSI, BB Position %, BB Width %, MACD, ATR, OBV, Stochastic %K/%D, ADX, CCI, MFI, Williams %R, ROC, Volume ROC, Volume Bias, Volume Spike, Change %, 5D Change, 1M Change, MA Cross, PE Ratio, **P/E Relative to 5Y Avg**, **P/E Volatility (1Y Std)**, EPS, Market Cap, Put/Call Ratio, Short Interest, Squeeze Score, Trading Signal, Trend Score
#### 🧹 Denoised P/E Features & Crash Filter
**Denoised P/E**: Instead of using raw P/E, the model uses P/E relative to its 5-year average and the volatility (standard deviation) of P/E over the past year.

**Crash Filter**: A "CRASH" signal is only triggered if both technical indicators and a high relative or volatile P/E agree. This reduces false positives from temporary technical dips.
- See [ML_GUIDE.md](ML_GUIDE.md) for complete guide

#### 📊 Historical Performance Tracking
**Track ML Prediction Accuracy Over Time**: The system now records every prediction and tracks outcomes to provide:
- **Win Rate**: Historical accuracy percentage for breakout/crash predictions
- **Expected Return**: Average historical return when signals trigger
- **Sample Size**: Number of historical predictions for statistical significance
- **Performance Data**: Stored in `data/ml_models/prediction_performance.pkl`
- **Automatic Updates**: Performance metrics update with each new prediction
- **Dashboard Integration**: Win rates and expected returns displayed in both table and card views

#### 📈 Options Strategy Suggestions
**Rule-Based Trading Recommendations**: Intelligent suggestions for options strategies based on technical analysis:
- **📈 Buy Calls**: Suggested for strong uptrends (>70 trend score + >2% momentum) or overbought stocks with momentum (RSI >70 + >1% change)
- **📉 Buy Puts**: Suggested for death crosses, strong downtrends (< -70 trend score), or oversold stocks with weakness (RSI <30 + <-1% change)
- **💥 Earnings Straddle/Strangle**: Suggested for high volatility earnings (>8% implied move) with appropriate technical alignment
- **📅 Pre-Earnings**: Watch for directional opportunities when implied move >5% and technicals align
- **⚡ Post-Earnings**: Gap trading opportunities after earnings with >6% implied move
- **Display**: Shows in both table view and card view ML Predictions section
- **Rule-Based**: Uses technical indicators, implied move, and earnings timing when ML predictions are neutral
- **Color-Coded**: Green for bullish, red for bearish, orange for momentum, purple for earnings plays

**Auto-Detecting Market Hours**: The dashboard automatically detects whether it's regular trading hours (9:30 AM - 4:00 PM ET, Mon-Fri) or extended hours, and fetches appropriate data accordingly. Extended hours sessions are indicated with a badge at the top of the dashboard.

- **Table View**: Sortable columns with detailed metrics and sparklines
  - All time period changes (Day, 5D, 1M, 6M, YTD, 1Y) with sparklines
  - Golden Cross / Death Cross indicators in INDICATORS column
  - Click any column header to sort
  - Live ticker search and filtering
- **Card View**: Rich card-based layout with visual indicators, trend arrows, and trade setups
  - **Page 1**: Price action, volume, technical indicators (BB, RSI, MACD, MA), and options metrics
  - **Page 2**: Fundamentals, dividends, earnings, and **ATR-based Trade Setup** recommendations
  - **Page 3**: Visual range charts (Day, 52W, Bollinger Bands, Implied Move)
  - Responsive auto-sizing for all devices (no scrolling needed)
  - Swipeable pages with navigation arrows
- **Heatmap View**: Color-coded performance visualization with compact metrics
  - Responsive auto-sizing tiles for all screen sizes
  - Background color intensity based on price change
  - Links to multiple data sources (Barchart, Yahoo, Finviz, Zacks, StockAnalysis)

#### 💼 Trade Setup Recommendations
For every ticker with BUY or SHORT signals, the card view displays actionable trade recommendations:

**Trade Setup Box includes:**
- 🟢 **Entry Price**: Current market price
- 🛑 **Stop Loss**: ATR-based stop (2× ATR below/above entry)
  - Dynamically adjusts to stock volatility
  - Shows both price level and risk percentage
- 🎯 **Target Price**: 2:1 risk/reward target (4× ATR)
  - Shows both price level and reward percentage
- 📊 **Risk/Reward Summary**: Visual ratio display (e.g., "5.2% / 10.5% (1:2)")

**Example Display:**
<details>
<summary>Show example</summary>

```
🟢 TRADE SETUP (LONG - BUY)
Entry:      $188.81    Current
Stop Loss:  $178.92    -5.2%
Target:     $208.58    +10.5%
─────────────────────────────────
Risk/Reward: 5.2% / 10.5% (1:2)
```

</details>

**Features:**
- Automatically shown for all tickers with active BUY/SHORT signals
- Color-coded: Green for LONG/BUY positions, Red for SHORT positions
- Adapts to both light and dark themes
- Uses ATR (Average True Range) for volatility-adjusted levels
- Configurable via `ATR_STOP_MULTIPLIER` environment variable (default: 2.0)

#### 🛡️ Risk Management
ATR-based stop loss system with position sizing:
- **ATR Stop Loss**: Dynamic stops based on 14-period Average True Range (always calculated for all tickers)
- **Position Sizing**: Calculates optimal position size to risk 2% per trade (configurable)
- **Risk/Reward Ratios**: Expected R:R calculation using 2:1 targets (4× ATR for targets, 2× ATR for stops)
- **Maximum Position**: 25% account limit to prevent over-concentration
- **Trade Setup Display**: Visual entry/stop/target recommendations on card view page 2

#### 🎯 Trading Strategies
Six sophisticated trading strategies with visual indicators (🟢 BUY, 🟠 SELL, 🔴 SHORT, ⏸️ HOLD):

- **Bollinger Bands (BB)**: Price channel breakout detection
  - BUY: Price ≤10% of BB range (oversold)
  - SHORT: Price ≥90% of BB range (overbought)
  - SELL: Price ≥85% AND reversing down (exit longs)
  - HOLD: 10-85% range (normal)
  - Configurable thresholds via `BB_BUY_THRESHOLD`, `BB_SHORT_THRESHOLD`, `BB_SELL_THRESHOLD`

- **RSI**: Oversold/overbought momentum analysis
  - BUY: RSI ≤30 (oversold)
  - SHORT: RSI ≥70 (overbought)
  - SELL: Dropping from overbought OR failing to bounce from oversold
  - HOLD: 30-70 range (normal)
  - Configurable via `RSI_OVERSOLD`, `RSI_OVERBOUGHT`, `RSI_SELL_THRESHOLD`

- **MACD**: Trend following with crossover signals
  - BUY: Bullish crossover (MACD > Signal)
  - SHORT: Bearish crossover (MACD < Signal)
  - SELL: Crossing from bullish to bearish
  - HOLD: No recent crossover
  - Configurable lookback period: `MACD_PERIOD` (50-150 days, default: 150)

- **Ichimoku Cloud**: Multi-component trend and support/resistance
  - BUY: Price crosses above base line in bullish cloud
  - SHORT: Price crosses below base line in bearish cloud
  - SELL: Price crosses below in bearish cloud
  - HOLD: Price above/below base line maintaining bullish/bearish position
  - Optional filters: `ICHIMOKU_VOL_FILTER`, `ICHIMOKU_PRICE_FILTER` (set to 0 to disable)

- **Combined Strategy**: Weighted voting with conflict resolution
  - Aggregates signals from BB, RSI, MACD, Ichimoku with configurable weights
  - Default weights: Ichimoku (1.5), MACD (1.2), BB (1.0), RSI (0.8)
  - BUY/SHORT: Requires weighted score ≥2.0 with no conflicting signals
  - SELL: Only if not conflicting with entry signals
  - HOLD: Only if no strong entry signals exist
  - Configurable via `WEIGHT_*` and `COMBINED_THRESHOLD` variables

- **BB + Ichimoku (Default)**: Multi-mode confirmation strategy
  - **CONFIRM mode** (default): Balanced approach
    - BUY/SHORT: Both BB and Ichimoku must agree
    - SELL: Either can trigger (risk management priority)
    - HOLD: Both must agree
  - **AND mode**: Most conservative - all signals require both strategies
  - **OR mode**: Most aggressive - either strategy can trigger any signal
  - Set via `BB_ICHIMOKU_MODE=CONFIRM|AND|OR`

**Signal Types:**
- 🟢 **BUY** - Strong bullish signal, entry opportunity
- 🔴 **SHORT** - Strong bearish signal, short entry opportunity
- 🟠 **SELL** - Exit signal for existing positions
- ⏸️ **HOLD** - Neutral position, no action recommended

#### 📈 Predicted Trend Indicators
Color-coded trend arrows based on multi-factor technical analysis:
- **<span style="color:green">↑</span>** Strong uptrend (green) - Multiple bullish indicators aligned (score ≥4.0)
- **<span style="color:green">↗</span>** Moderate uptrend (green) - Bullish bias detected (score ≥1.5)
- **<span style="color:gray">→</span>** Neutral/sideways (gray) - Mixed or weak signals (-1.5 to 1.5)
- **<span style="color:red">↘</span>** Moderate downtrend (red) - Bearish bias detected (score ≤-1.5)
- **<span style="color:red">↓</span>** Strong downtrend (red) - Multiple bearish indicators aligned (score ≤-4.0)

**Trend Scoring Logic:**
- **MACD** (±2.0): Bullish/Bearish signal (excluded if MACD is active strategy)
- **RSI** (±0.5 to ±1.0): Current momentum direction (>50 = bullish, <50 = bearish)
- **BB Position** (±0.5 to ±1.0): Current trend (>60% = bullish, <40% = bearish)
- **Ichimoku Cloud** (±2.0 to ±2.5): Price above/below cloud with TK cross confirmation
- **Active Signal** (±1.0 to ±2.5): Dynamic weight based on strategy reliability
- **Price Momentum** (±1.0): Daily change threshold (default ±2.0%)

Strategy weights: Ichimoku (2.5), Combined (2.0), BB+Ichimoku (1.8), MACD (1.5), BB (1.2), RSI (1.0)

#### 🎯 Trading Signal Framework
Inter-strategy agreement analysis for actionable signals:
- **STRONG (≥75%)**: High agreement across strategies (3+ strategies agreeing)
- **MODERATE (50-75%)**: Partial consensus (2 strategies agreeing)
- **WEAK (<50%)**: Low agreement or conflicting signals
- **Note**: HOLD signals don't receive confidence scores (neutral positions)

Helps filter low-quality signals and focus on high-probability setups. Only BUY, SHORT, and SELL signals are scored.

Set strategy via environment variable:
<details>
<summary>Show commands</summary>

```bash
export TRADING_STRATEGY=bb_ichimoku  # bb, rsi, macd, ichimoku, combined, bb_ichimoku
```

</details>

#### 🔍 Advanced Filtering
Interactive filter chips for quick analysis:
- 🟢 **Buy Signal** - Stocks with active buy signals
- 🟠 **Sell Signal** - Stocks with active sell signals  
- 🔴 **Short Signal** - Stocks with active short signals
- ⏸️ **Hold Signal** - Stocks with neutral/hold signals
- **Oversold** (RSI < 30) / **Overbought** (RSI > 70)
- **Surge** (>10% gain) / **Crash** (>10% loss)
- **Meme Stocks** / **High Volume** (>50M) / **M7 Starred**
- **BB Squeeze** / **Short Squeeze**
- **Earnings Week** / **Dividend Payers**
- **Category Filters**:
  - 🌐 **Tech** - Major technology companies
  - ⚡ **Leveraged** - Leveraged/inverse ETFs (auto-detected via ticker patterns and names)
  - 🏦 **ETFs** - Sector/index ETFs (excludes leveraged products)
  - 🚧 **Emerging Tech** - Nuclear, space, battery, clean energy
  - 🎲 **Speculative** - Meme stocks and high-risk plays
  - 💰 **Dividend** - Dividend-paying stocks

#### 📋 Ticker File Management
Flexible ticker list format with section support:
- **Sectioned Format** (`data/tickers.csv`):
  ```
  [MEME]
  GME, AMC, BB, KOSS, ...
  
  [M7]
  AAPL, MSFT, GOOGL, META, NVDA, TSLA, ...
  
  [TICKERS]
  AAPL, MSFT, GOOGL, ...
  ```
**Simple Format** (backward compatible):
  ```
  AAPL, MSFT, GOOGL
  NVDA
  TSLA
  ```
*Sections auto-populate MEME and M7 filter categories. Ticker lists are automatically deduplicated and sectioned, regardless of format.*

#### 📈 Market Indicators
Consolidated market overview with all global indexes on a single line:
- **Major Indices**: Dow, S&P 500, Nasdaq with real-time changes
- **VIX**: Volatility index with change tracking
- **Commodities**: Gold, Silver, Copper prices and changes
- **Crypto**: Bitcoin price and change tracking
- **CVR3 Signal**: Market-wide Buy/Sell/Short signals (separate line)
- **Fear & Greed Index**: CNN market sentiment gauge (0-100 scale, separate line)
- **AAII Sentiment**: Bull/bear spread from investor survey (separate line)

#### 🎨 UI/UX Features
- **Responsive Design**: Auto-sizing for all devices and screen sizes
  - Card view: tiles adapt from 280px to 350px based on viewport
  - Heatmap view: tiles adapt from 180px to 220px based on viewport
  - No horizontal or vertical scrolling required
- **Theme Toggle**: Light/dark mode with local storage persistence
- **View Persistence**: Remembers your last selected view (table/card/heatmap)
- **Live Search**: Real-time ticker filtering in table view
- **Sortable Columns**: Click any header to sort in table view
- **Color Coding**: Consistent green (positive), red (negative), gray (neutral)
- **External Links**: Quick access to Barchart, Yahoo Finance, Finviz, Zacks, StockAnalysis
- **Swipeable Cards**: Navigate between card pages with arrows or swipe gestures

#### 🚨 Smart Alerts
Automatic alert generation for:
- 52-week highs/lows
- Price surges/crashes (>10%)
- Volume spikes
- Bollinger Band squeezes and breakouts
- Active trading signals (🟢 BUY, 🟠 SELL, 🔴 SHORT)
- **ML Breakout alerts** (≥70% breakout score)
- **ML Crash Risk alerts** (≥50% crash risk)
- Custom user-defined alerts (via `data/alerts.json`)

Alert banner displays at top with color-coded hearts:
- 🔥 52W High alerts
- 📉 52W Low alerts  
- 💚 Buy signals
- 🧡 Sell signals (orange)
- ❤️ Short signals
- 🚀 ML Breakout alerts
- ⚠️ ML Crash Risk alerts

#### 🔄 Rotation Detection & Sector Leadership

**Early Rotation Detection:**
- The dashboard detects and highlights early signs of market rotation using 3-day and 5-day momentum inflection.
- The leading index or sector (e.g., Nasdaq, Mid-Cap, S&P 500) is shown in the Signals alert group, with ticker, label, and momentum summary.
- If no significant rotation is detected, the rotation leader block is simply omitted (no message shown).
- Rotation logic is fully integrated—no separate tab, always grouped with Buy/Sell/Short signals.

#### ⚡ Performance Optimizations
- **VIX Caching**: 30-minute TTL eliminates redundant API calls
- **Alert Caching**: 30-minute TTL for alert data
- **Fear & Greed Caching**: 30-minute TTL
- **AAII Sentiment Caching**: 30-minute TTL
- **Parallel Fetching**: ThreadPoolExecutor with 5 workers
- **Optimized Calculations**: Vectorized Ichimoku with rolling operations
- **Rate Limiting**: Global limiter prevents API throttling

#### 📊 Technical Indicators & Visualizations
- **Sparklines**: Visual price trends for 30-day, 5-day, 1-month, 6-month, YTD, and 1-year periods, plus volume
- **Bollinger Bands**: MA20 ± 2σ with configurable thresholds and squeeze detection
- **RSI**: 14-period EWM momentum oscillator with extreme level detection
- **MACD**: 12/26/9 EMA trend following with configurable lookback period (50-150 days)
- **Ichimoku Cloud**: Tenkan/Kijun/Senkou/Chikou analysis with optional volume/price filters
- **ATR**: 14-period Average True Range for volatility-based stop losses
- **Moving Averages**: 50-day and 200-day SMAs
  - **Golden Cross**: 🟢 SMA 50 crosses above SMA 200 (bullish)
  - **Death Cross**: 🔴 SMA 50 crosses below SMA 200 (bearish)
  - Displayed prominently in table view INDICATORS column
- **Volume Analysis**: Up/down volume bias with sparkline trends
- **Historical Volatility**: 30-day annualized
- **Options Metrics**: Put/Call ratio, implied moves, options direction

#### 📈 Price Change Metrics
- **Day %**: Intraday price change with absolute value
- **5D %**: 5-day price change with sparkline
- **1M %**: 1-month price change with sparkline
- **6M %**: 6-month price change with sparkline
- **YTD %**: Year-to-date price change with sparkline
- **1Y %**: 1-year price change with sparkline (newly added)
- All changes display in table and card views (not in heatmap)
- Color-coded: green for gains, red for losses

#### 📊 Metrics Displayed (All Views)
**Price & Performance:**
- Current price with day/5D/1M/6M/YTD/1Y changes
- Sparklines for visual trend representation
- 52-week high/low with position markers
- Day range with visual indicators

**Technical Analysis:**
- Bollinger Bands: position %, width %, squeeze detection
- RSI (14-period) with oversold/overbought levels
- MACD line, signal, and trend label
- Ichimoku Cloud signals *(when sufficient data available)*
- Moving Averages: 50-day and 200-day SMAs *(when sufficient data available)*
- Golden Cross / Death Cross detection ***(conditionally rendered - only when crossover detected)***
- ATR (14-period) for volatility measurement

**Trading Signals:**
- Active signal (BUY/SELL/SHORT/HOLD) with colored indicators
- Predicted trend arrows (<span style="color:green">↑↗</span><span style="color:gray">→</span><span style="color:red">↘↓</span>)
- Signal confidence score ***(conditionally rendered - only for BUY/SHORT/SELL signals, not HOLD)***
- Trade setup recommendations (entry/stop/target) ***(conditionally rendered - only shown for BUY/SHORT signals)***

**Volume & Liquidity:**
- Trading volume with sparkline
- Volume bias (up/down volume)
- Average volume comparison
- Volume spike indicator ***(conditionally rendered - only when volume >150% of average)***

**Valuation & Fundamentals:**
- Market Cap or AUM (for ETFs)
- P/E ratio *(optional - N/A for unprofitable companies or ETFs)*
- EPS *(optional)*
- Dividend yield and payout ratio *(optional - only for dividend-paying stocks)*
- Beta *(optional - volatility vs market)*

**Options & Sentiment:**
- Put/Call ratio *(optional - only for optionable stocks)*
- Implied move percentage *(optional - only for optionable stocks)*
- Options direction (bullish/bearish) *(optional - only for optionable stocks)*
- Analyst ratings and target price upside *(optional - only for analyst-covered stocks)*

**Risk Management:**
- Short interest % and days to cover *(optional - may not be available for all stocks)*
- Historical volatility (30-day annualized)
- Squeeze level (None/Moderate/High/Extreme) ***(conditionally rendered - Moderate/High/Extreme only shown when detected)***
- ATR-based stop loss and targets
- Position sizing recommendations ***(conditionally rendered - only shown with active BUY/SHORT signals)***

**Corporate Events:**
- Next earnings date with week highlighting *(optional - may be N/A)*
- Earnings week badge ***(conditionally rendered - only for earnings within 7 days)***
- Dividend ex-date and payment info *(optional - only for dividend-paying stocks)*

**Alert Indicators** ***(conditionally rendered - only when conditions met):***
- 🔥 52-week high alert
- 📉 52-week low alert
- 💚 Active buy signal
- 🧡 Active sell signal
- ❤️ Active short signal
- Surge/crash indicators (>10% moves)

**Note:** 
- *Fields in italics are "optional"* and may display "N/A" or be omitted when data is unavailable from the data provider.
- ***Fields in bold italic are "conditionally rendered"*** and only appear when specific conditions are met or signals are active.

**Examples of Conditionally Rendered Fields:**

1. **Golden/Death Cross:**
   - ✅ Shown: When SMA 50 crosses above/below SMA 200 (crossover just occurred)
   - ❌ Hidden: When moving averages are stable or no recent crossover

2. **Signal Confidence:**
   - ✅ Shown: "STRONG (85%)" for BUY signal with high agreement
   - ❌ Hidden: Not shown for HOLD signals (neutral positions don't have confidence)

3. **Trade Setup Box:**
   ```
   ✅ Shown for BUY signal:
   🟢 TRADE SETUP (LONG - BUY)
   Entry:      $188.81    Current
   Stop Loss:  $178.92    -5.2%
   Target:     $208.58    +10.5%
   
   ❌ Hidden for HOLD or when no active signal
   ```

4. **Volume Spike Indicator:**
   - ✅ Shown: "🔥 Vol Spike!" when today's volume is 2.5M and average is 1.5M (167%)
   - ❌ Hidden: When volume is 1.3M vs average 1.5M (87%)

5. **Squeeze Level:**
   - ✅ Shown: "Squeeze: High" when short interest >20% and days to cover >7
   - ❌ Hidden: Shows "Squeeze: None" when conditions not met (always displays base value)

6. **Position Sizing:**
   - ✅ Shown: "Pos: 8.5%" in card view when BUY signal is active
   - ❌ Hidden: When signal is HOLD or no active signal

7. **Earnings Week Badge:**
   - ✅ Shown: "📅 Earnings: Jan 15" with highlighted background when within 7 days
   - ❌ Hidden: "Earnings: Feb 28" shown normally when >7 days away

8. **Alert Indicators:**
   - ✅ Shown in banner: "🔥 AAPL at 52W High | 💚 MSFT: BUY Signal"
   - ❌ Hidden: When no alert conditions met (no banner displayed)

#### 🔧 Interactive Features
- **Sortable Columns**: Click any header to sort (supports all metrics including YTD% and 1Y%)
- **Live Search**: Filter by ticker symbol in real-time
- **Theme Toggle**: Light/dark mode with persistence across sessions
- **View Persistence**: Remembers your preferred view (table/card/heatmap)
- **Responsive Design**: Works seamlessly on desktop, tablet, and mobile
- **Filter Chips**: One-click filtering by signals, categories, and conditions
- **Alert Dismissal**: Clickable alert banner with local storage persistence

### Files

- `stocks.py` - Main dashboard generator with ML integration
- `ml_predictor.py` - ML model training and prediction engine
- `ML_GUIDE.md` - Comprehensive ML system documentation
- `data/tickers.csv` - Tracked ticker symbols
- `data/alerts.json` - Custom alert definitions
- `data/dashboard.html` - Generated dashboard (auto-detects market hours)
- `data/ml_models/` - Trained ML models and scalers
  - `breakout_crash_model.pkl` - Main ML model for breakout/crash predictions
  - `feature_scaler.pkl` - Feature normalization scaler
  - `prediction_performance.pkl` - Historical prediction performance tracking
- `data/stock_cache/` - Cached historical data (10x faster training)
  - `*.pkl` - Individual ticker data files (auto-managed)
- `.github/workflows/build.yml` - Automated dashboard updates (4 AM - 5 PM PST, every 30 min)
- `.github/workflows/mlbuild.yml` - **Daily ML training** (Mon-Fri at 3 AM PST)

### Performance

- **Smart Caching**: 10x faster ML training after initial setup
- **Parallel Processing**: 5 concurrent workers for data fetching
- **Optimized Calculations**: Vectorized operations for technical indicators
- **Flat Git History**: Efficient storage for automated model updates
- **Fast Rendering**: Generates dashboards in ~2-3 minutes for 50 tickers

### Installation

<details>
<summary>Show commands</summary>

```bash
# Clone the repository
git clone <repository-url>
cd smi

# Install dependencies
pip install -r requirements.txt
```

</details>

### ML Model Training & Automation

#### 🚀 Professional ML Training with Smart Caching

The ML system features **enterprise-grade code quality** with intelligent data caching:

**Code Quality Features:**
- **Type Hints**: Full type annotations for reliability
- **Structured Logging**: Professional logging with timestamps and levels
- **Error Handling**: Robust exception handling with graceful fallbacks
- **Production Ready**: Optimized for automated deployment

**Smart Data Management:**
- **First Training Run**: Downloads 2 years of data for all tickers (~504 trading days), caches locally in `data/stock_cache/`, takes ~10-15 minutes for 200+ tickers
- **Subsequent Runs**: Only fetches new data since last cache update, uses cached data for existing tickers, takes ~1-2 minutes (10x faster!)
- **Automatic Updates**: Cache stays fresh with latest market data

#### Manual ML Training

Train the ML model on your ticker data with professional logging:

<details>
<summary>Show commands</summary>

```bash
# Quiet mode (default) - clean output for automation
python3 ml_predictor.py

# Verbose mode - detailed progress, metrics, and debugging
python3 ml_predictor.py --verbose

# Help
python3 ml_predictor.py --help
```

</details>

**Advanced Training Features:**
- **Stratified Sampling**: Balanced class distribution for better model performance
- **Feature Scaling**: Proper normalization with StandardScaler
- **Robust Validation**: Cross-validation with detailed metrics in verbose mode
- **Error Recovery**: Individual ticker failures don't break entire training
- **Progress Tracking**: Smart progress reporting (every 50 tickers in quiet mode)

#### Automated ML Training

The `mlbuild.yml` GitHub Actions workflow automatically retrains the ML model **daily on working days** with enterprise-grade reliability:

- **Schedule**: Monday-Friday at 3:00 AM PST (11:00 AM UTC) - optimal market off-hours timing
- **Trigger**: Manual via GitHub Actions UI or automatic daily schedule
- **Enterprise Process**:
  - Updates stock data cache with latest market data
  - Retrains model on current market conditions using stratified sampling
  - Commits both model files AND stock cache with flat git history
  - Comprehensive logging and error handling
  - No code changes committed (only data/model updates)

**Production Benefits:**
- Models stay current with evolving market patterns
- Stock cache keeps historical data fresh and optimized
- Fully automated with enterprise-grade error handling
- Flat git history prevents repository bloat
- Runs during optimal market off-hours timing
- Professional logging for monitoring and debugging

#### ML Model Architecture

**Algorithm**: Gradient Boosting Classifier (XGBoost-inspired)
- **Estimators**: 200 trees for robust predictions
- **Learning Rate**: 0.1 for balanced convergence
- **Max Depth**: 5 to prevent overfitting
- **Min Samples**: Configured for stability

**Features Used** (28 technical + fundamental indicators):
- Technical: RSI, Bollinger Bands, MACD, ATR, Volume patterns, OBV, Stochastic, ADX, CCI, MFI, Williams %R, ROC, Vol ROC
- Momentum: Price changes (1D, 5D, 1M), Golden/Death crosses
- Fundamentals: P/E ratio, EPS, market cap, put/call ratio, short interest
- Market: Squeeze levels, active signals, trend scores

#### ML Model Files

- `data/ml_models/breakout_crash_model.pkl` - Trained Gradient Boosting model (200 estimators)
- `data/ml_models/feature_scaler.pkl` - Feature normalization scaler
- `data/stock_cache/*.pkl` - Cached historical data per ticker (auto-managed)
- Models auto-loaded by `stocks.py` for real-time predictions
- Cache enables 10x faster subsequent training runs

### Usage

#### Quick Start

<details>
<summary>Show commands</summary>

```bash
# 1. Train ML model (first time setup - takes ~10-15 min)
python3 ml_predictor.py

# 2. Generate dashboard with ML predictions
python3 stocks.py

# Or specify a custom ticker file
python3 stocks.py data/tickers.csv
```

</details>

#### ML Training Options

<details>
<summary>Show commands</summary>

```bash
# Quiet mode (default) - clean output
python3 ml_predictor.py

# Verbose mode - detailed progress and metrics
python3 ml_predictor.py --verbose

# Help
python3 ml_predictor.py --help
```

</details>

#### Running with Custom Trading Strategy

<details>
<summary>Show commands</summary>

```bash
# Set trading strategy (default: bb_ichimoku)
export TRADING_STRATEGY=bb_ichimoku
python3 stocks.py data/tickers.csv

# Available strategies: bb, rsi, macd, ichimoku, combined, bb_ichimoku
```

</details>

#### Step-by-Step Instructions

1. **Prepare your ticker list** - Create or edit `data/tickers.csv`:
   ```
   AAPL
   MSFT
   GOOGL
   NVDA
   TSLA
   ```

2. **Optional: Configure custom alerts** - Create `data/alerts.json` (see Custom Alerts section below)

3. **Run the dashboard generator**:
   ```bash
   python3 stocks.py data/tickers.csv
   ```

4. **Wait for completion** - The script will:
   - Fetch data for all tickers in parallel
   - Auto-detect current market hours (regular vs extended)
   - Calculate technical indicators and trading signals
   - Generate dashboard with appropriate data for the session
   - Display execution time in minutes

5. **View the dashboard** - Open the generated HTML file:
   - `data/dashboard.html` - Automatically shows regular or extended hours data based on when it was run
   
   Or open directly in browser:
   ```bash
   open data/dashboard.html
   ```

#### Output

The script generates:
- `data/dashboard.html` - Single dashboard file with auto-detected market hours data
- Console output with execution time:
  ```
  ✓ Dashboard generated: data/dashboard.html (took 2.34 minutes)
  
  ⏱️  Total time: 2.34 minutes
  ```

**Market Hours Detection:**
- The dashboard automatically determines if it's regular hours (9:30 AM - 4:00 PM ET, Mon-Fri)
- During regular hours: Fetches regular market data (no badge shown)
- Outside regular hours: Fetches extended hours data (shows "Extended Hours" badge)
- GitHub Actions workflow runs every 30 minutes from 4 AM - 5 PM PST on weekdays

#### Ticker File Format
`data/tickers.csv` - One ticker per line (newline or comma-separated):
<details>
<summary>Show example</summary>

```
AAPL
MSFT
GOOGL
```

</details>

### Configuration

Customize trading strategies and risk management via environment variables:

#### Trading Strategy Selection
<details>
<summary>Show commands</summary>

```bash
export TRADING_STRATEGY=bb_ichimoku  # bb, rsi, macd, ichimoku, combined, bb_ichimoku
```

</details>

#### Bollinger Bands Configuration
<details>
<summary>Show commands</summary>

```bash
export BB_BUY_THRESHOLD=10          # Buy below this BB% (default: 10)
export BB_SHORT_THRESHOLD=90        # Short above this BB% (default: 90)
export BB_SELL_THRESHOLD=85         # Sell threshold for reversal detection (default: 85)
```

</details>

#### RSI Configuration
<details>
<summary>Show commands</summary>

```bash
export RSI_OVERSOLD=30              # Oversold threshold (default: 30)
export RSI_OVERBOUGHT=70            # Overbought threshold (default: 70)
export RSI_EXTREME_OVERSOLD=20      # Extreme oversold (default: 20)
export RSI_EXTREME_OVERBOUGHT=80    # Extreme overbought (default: 80)
```

</details>

#### MACD Configuration
<details>
<summary>Show commands</summary>

```bash
export MACD_PERIOD=150              # Historical data period in days (default: 150, range: 50-150)
```

</details>

#### Ichimoku Configuration
<details>
<summary>Show commands</summary>

```bash
export ICHIMOKU_VOL_FILTER=0        # Min volume filter (default: 0 = disabled)
export ICHIMOKU_PRICE_FILTER=0      # Min price filter (default: 0 = disabled)
```

</details>

#### Combined Strategy Weights
<details>
<summary>Show commands</summary>

```bash
export WEIGHT_ICHIMOKU=1.5          # Ichimoku weight (default: 1.5)
export WEIGHT_MACD=1.2              # MACD weight (default: 1.2)
export WEIGHT_BB=1.0                # Bollinger Bands weight (default: 1.0)
export WEIGHT_RSI=0.8               # RSI weight (default: 0.8)
export COMBINED_THRESHOLD=2.0       # Threshold for signals (default: 2.0)
```

</details>

#### BB+Ichimoku Mode
<details>
<summary>Show commands</summary>

```bash
export BB_ICHIMOKU_MODE=CONFIRM     # OR | AND | CONFIRM (default: CONFIRM)
# OR: Either BB or Ichimoku (aggressive)
# AND: Both must agree (conservative)
# CONFIRM: BB primary with Ichimoku confirmation (balanced)
```

</details>

#### Trend Prediction
<details>
<summary>Show commands</summary>

```bash
export TREND_MOMENTUM_THRESHOLD=2.5  # Threshold for trend signal (default: 2.5)
```

</details>

#### Risk Management & Trade Setup
<details>
<summary>Show commands</summary>

```bash
export ATR_STOP_MULTIPLIER=2.0      # ATR multiplier for stop loss (default: 2.0)
export RISK_PER_TRADE=2.0           # % of account to risk per trade (default: 2.0)
```

</details>

**Trade Setup Calculation:**
- Stop Loss = Entry Price ± (ATR × ATR_STOP_MULTIPLIER)
- Target = Entry Price ± (ATR × ATR_STOP_MULTIPLIER × 2)  # 2:1 R:R
- Risk % = (|Entry - Stop Loss| / Entry) × 100
- Reward % = (|Target - Entry| / Entry) × 100

**Example with ATR_STOP_MULTIPLIER=2.0:**
- Stock at $100, ATR = $2.50
- BUY Setup:
  - Entry: $100.00
  - Stop Loss: $95.00 (100 - 2.5×2)
  - Target: $110.00 (100 + 2.5×4)
  - Risk/Reward: 5% / 10% (1:2)

#### Custom Alerts
Create `data/alerts.json` to define custom alert conditions for specific tickers. The system supports multiple alert types:

**Available Alert Conditions:**

1. **Price Thresholds:**
   - `price_above` - Alert when price exceeds a specific value
   - `price_below` - Alert when price falls below a specific value

2. **Daily Price Changes:**
   - `day_change_above` - Alert when daily % change exceeds a threshold
   - `day_change_below` - Alert when daily % change falls below a threshold

3. **RSI Levels:**
   - `rsi_oversold` - Alert when RSI drops below 30 (oversold)
   - `rsi_overbought` - Alert when RSI rises above 70 (overbought)

4. **Volume Activity:**
   - `volume_spike` - Alert when volume exceeds 150% of average

5. **Trading Signals:**
   - `buy` - Alert on BUY signals from active strategy
   - `sell` - Alert on SELL signals from active strategy
   - `short` - Alert on SHORT signals from active strategy

**Example `data/alerts.json`:**
<details>
<summary>Show JSON</summary>

```json
[
  {
    "ticker": "AAPL",
    "condition": "price_above",
    "value": 200
  },
  {
    "ticker": "TSLA",
    "condition": "price_below",
    "value": 150
  },
  {
    "ticker": "NVDA",
    "condition": "day_change_above",
    "value": 5
  },
  {
    "ticker": "AMD",
    "condition": "day_change_below",
    "value": -3
  },
  {
    "ticker": "GOOGL",
    "condition": "rsi_oversold"
  },
  {
    "ticker": "MSFT",
    "condition": "rsi_overbought"
  },
  {
    "ticker": "META",
    "condition": "volume_spike"
  },
  {
    "ticker": "AMZN",
    "condition": "buy"
  },
  {
    "ticker": "SPY",
    "condition": "sell"
  },
  {
    "ticker": "QQQ",
    "condition": "short"
  }
]
```

</details>
