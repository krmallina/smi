# 3axis demo walkthrough

A guided tour of the [live console](https://krmallina.github.io/smi/3axis/) for a presenter. It takes 30–40
minutes. You sign in once, as the implementation consultant **Hana Ito**, and act as other people through
delegation: you work with their role and their data, and every trace still names you as the one acting on their
behalf.

**Before you start**
- Sign in with the demo account you were given for Hana Ito (ask for demo access).
- **Working as** (top right) switches people. A banner shows whom you are acting as, with **Back to Hana Ito**.
- Each **Ask** field has a mic button: you can speak the question, then read it and press Ask.

---

## Part 1: other people's view, through delegation

### 1. Sales VP: Ask Analytics
1. **Working as** → *sales vp* → **Vera Moss**.
2. **Analytics → Ask Analytics**. Ask: *Why did our quote win rate drop in the West last quarter?*
3. Read the answer: the metric and its version, the variant for her role, the owner, and the drivers, each
   with the queries it cites.
4. Scroll to **What moved, by cohort**: each cohort's win rate in both quarters. Small groups stay hidden.
5. Click a cited query: **Query …** shows the SQL the engine compiled, its parameters and the result.

> **Say:** the model never writes SQL. Metrics are declared once. The engine computes every number, her role decides
> the variant and the rows, and every number links to the logged query behind it.

### 2. Security officer: Security Monitoring
1. **Working as** → *security officer* → **Sela Moon**.
2. **Identity & Security → Security Monitoring**.
3. Show **Security: people and role data**, the cases opened when people and role data leave through any layer, with
   a score and what was contained. Then **Refused requests** and **Acting on someone's behalf**, where your own
   delegation as Hana appears.

> **Say:** the data-theft watch scores every layer: the API, exports, the database and refused requests. Acting
> for someone is always visible.

### 3. Back to Hana
Press **Back to Hana Ito** in the banner.

---

## Part 2: the AI services, as Hana

### 4. AI Services → Knowledge Graph
1. Ask: *What happens if we close department 30?*
2. Show the **answer**: the validated claims, the rule chain (D2 blocks closing while employees remain), a
   confidence, and the proposal simulated and rolled back.
3. Open **The context behind it**, five layers: **Retrieval** (how the words were read), **Ontology** (the terms
   around it and how they relate), **Provenance** (who vouches, and how current), **Knowledge graph** (the facts) and
   **Rules and metrics**.
4. Ask: *What medical plans am I eligible for?* Show how *I* is read from the sign-in, and which plans the rules
   allow.

> **Say:** a validator checks every claim against an ontology term, a graph fact or a rule before anyone sees it.
> Words the ontology lacks are named as gaps, not guessed.

### 5. AI Services → ML Models
Press **Compare algorithms** for the application-fit model. Several algorithms are scored on the same data, and
only a model that passes its quality gate can be activated.

### 6. AI Services → AI Configuration
- **AI mode**: one switch turns every model call off.
- **Ontology gaps**: words people used that the ontology doesn't have yet, for the curators.
- **Models**: each model task, its use by task and day, and **Cost per request, by intent**.

### 7. AI Services → AI Assistant
1. Ask: *Scott reports to Ford*. The assistant proposes the action; it doesn't act until it is confirmed.
2. Scroll to **How results are reached**:
   - **Last 25 assistant and knowledge requests**: open one to see how it was resolved (keyword, meaning or
     model, and where each value came from).
   - **Last 25 setup checks, test runs and root-cause analyses**: open a root-cause analysis.

---

## Part 3: configuration

### 8. Configuration → Data Load
At **1. Business requirements**, press **Skip: choose objects myself**. **2. Plan** lists the setup objects in load
order. Each load goes through a design review, a template, a test run and an approval.

### 9. Bulk Import, Tenant Customization and Marketplace
- **Bulk Import**: the object types your role may load, each with its CSV template.
- **Tenant Customization**: the product rules, the tenant's own rules (they can only tighten), screen changes, and
  the layer versions, which can be switched off or rolled back.
- **Marketplace**: the kinds of bundle offered: business rules, rule values, screens, words and AI flows. Each is
  signed, previewed against your model and installed through approval.

### 10. Configuration → Language Graph
Select **Employee**. Show its **Relations**, the **Product words** (fixed), and how a tenant adds its own words.

### 11. Configuration → Agent Flows
The assistant's flows: each step an agent may take. A flow is checked so that every action is simulated and
confirmed first.

---

## Part 4: the demo scripts

### 12. Configuration → Demo Scripts
Each script tears down its previous run, runs every step as the right person through delegation, and checks what
it expects, so a passing run also proves the demo still works. Run these in order, and talk through the steps as
they tick off:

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

---

## Part 5: what happened

### 13. Plans and Operations
- **Plans**: the plans the scripts started, each with its timeline (steps side by side ran in parallel) and its
  evaluation: the working time against the 72 hours expected, the people's tasks and any correction.
- **Operations**: the stations and their lag, the processes, the switches, and **Guided plans against what they
  expect**: within, not within and blocked. Any plan off its expectation is filed for operations by the
  root-cause agent.

> **Close:** every step today, by a person, the assistant, a plan or an agent, went through the same governed path,
> under the person's own role, with a trace.
