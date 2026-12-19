| # | Project | What it is | Open |
|---|---|---|---|
| 1 | 🧭 **[3axis](#1--3axis-governed-ai-for-enterprise-systems)** | Governed AI for enterprise systems: AI plans and proposes, every action takes the governed path | [Live UI](https://krmallina.github.io/smi/3axis/) · [Demo script](#demo-script) · [Architecture](https://drive.google.com/file/d/1byLHnl5Kzu4X7fNW06IH10amMUJNuq17/view?usp=sharing) · demo access on request |
| 2 | 🏥 **[3axish](#2--3axish-governed-ai-for-clinical-care)** | Governed AI for clinical care: alerts, triage, readmission risk and billing, on the same governed path | [Live UI](https://krmallina.github.io/smi/3axish/) · demo access on request |
| 3 | 📊 **[Dashboard](FINANCE.md#1--dashboard)** | Stocks and ETFs: alerts, ML breakout and crash scores, indicators, trade setups | [App](https://krmallina.github.io/smi/data/dashboard.html) · [ML guide](ML_GUIDE.md) |
| 4 | 📈 **[Summary](FINANCE.md#2--summary)** | Daily, weekly and monthly signals and a consensus call per ticker | [App](https://krmallina.github.io/smi/data/summary.html) |
| 5 | 🎁 **Giftwise** | Gift giving on the same governed path: gift profiles, occasions, giving goals, recommendations, community stories and social impact | [UI](https://krmallina.github.io/smi/giftwise/) · backend not hosted yet |

---

## 🏗️ How 3axis systems are built and delivered

A 3axis system starts from what the business already has written down: policies, procedures, forms, the rules people actually follow. That knowledge is declared once, as a model of objects, actions, roles, rules with their tests, approvals and multi-step plans. From the model the platform generates the application: services, REST and GraphQL APIs, screens, a knowledge graph, analytics, tests and a signed, versioned package per tenant. Delivery is software-as-a-service by design: one engine, one database per application, tenants who can tighten rules, words and screens without ever forking the product, zero-downtime patching on a maintenance track, and the same bundle for a laptop, a container host or a managed Kubernetes cluster. For health care the same path carries the clinical weight: every field is classified (personal, sensitive, protected health information), no protected health information leaves through a notification or message, reads are least-privilege per role, and the engine refuses at the model check what a reviewer would otherwise have to catch later. Compliance and governance are not a layer on top: segregation of duties is enforced when a decision is made, nobody approves their own request, every rule has an owner and golden tests, and every request leaves one trace with a root-cause view of where it first diverged from the model.

AI is everywhere in a 3axis system and nowhere in charge. The chat is the dynamic interface: a person's intent becomes a deterministic flow (a search, a table, a form, a plan, a review) rendered from the model and run over the same governed APIs, previewed before anything is written. Models score, rank, explain, draft and answer questions over the records, but execution is always tested code on the one pipeline. Five things this gives that today's enterprise systems do not have:

1. **Declared autonomy.** What an assistant may do by itself, with a confirmation, or only prepare is declared per action and tightened per tenant; it is never a prompt's choice.
2. **One pipeline for people, agents and integrations.** The same rules, approvals, scopes and trace apply whoever the caller is, so an agent can never take a path a person could not.
3. **Rules that are owned and tested.** Every business rule has an owner, parameters with bounds and golden tests; a change is refused until the tests prove it.
4. **A knowledge graph with a validator.** Questions about the records are answered by planner, retrieval and reasoning agents whose every claim is checked against the data before it is shown.
5. **Simulation before commitment.** What-if runs and plan dry runs use the real rules and write nothing, so the effect of a change is known before it is made.

This is also how a 3axis system avoids the three failure modes now spreading through enterprise AI. **Agent sprawl**: there is no fleet of agents with their own permissions; every agent is a role in the model with a declared grant, visible on one Plans and Operations page. **Bespoke AI flow fragmentation**: there are no hand-built flows per team; flows are rendered from the model, so a new action or rule appears in the chat, the screens and the APIs at once. **Token economics**: every model call goes through one gateway with declared tasks, checks, budgets, a ledger, a cache and a cooldown, and the cheapest tier that passes the check answers first, so the model bill is a budget the business sets, not a surprise it discovers.


### 🧬 The architecture at a glance

Four parts, one system. The **factory** turns what the business wrote down into the **brain**, a declared Knowledge
Model compiled into a signed package. The **nervous system** runs it: one pipeline for every caller, an event stream,
stations and a control loop that watches and heals. The **intelligence** sits on top: the chat as the interface, agents
whose every claim is validated, models that score and explain, a gateway that budgets every call. The same parts
**configure, manage and grow** the system: tenants tighten, a managing app runs the production line, patches land
without downtime, and new apps and modules come off the same factory.

<img src="docs/architecture.svg" alt="3axis architecture: the factory, the brain, the nervous system, the intelligence, and configure-manage-grow" width="100%">

Reading it: everything flows from the brain into the nervous system, and nothing enters the data except
through the one pipeline - not a person, not an agent, not an integration, not the factory. The intelligence only
proposes; the pipeline runs tested code. Configuration tightens the package; growth goes back through the factory.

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

## 3. 📊 Dashboard and 📈 Summary: stocks and ETFs

Two finance apps live beside the 3axis projects: **Dashboard** ([app](https://krmallina.github.io/smi/data/dashboard.html)) - stocks and ETFs with alerts, ML breakout and crash scores, indicators and trade setups - and **Summary** ([app](https://krmallina.github.io/smi/data/summary.html)) - daily, weekly and monthly signals with a consensus call per ticker. Their features, installation, model training and configuration are in **[FINANCE.md](FINANCE.md)**; the machine learning in the [ML guide](ML_GUIDE.md).
