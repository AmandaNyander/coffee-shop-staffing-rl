# Coffee Shop Queue Optimization med Reinforcement Learning

Slutprojekt i kursen *Introduction to Reinforcement Learning* (Dr. Teddy Lazebnik).

En RL-agent styr bemanningen i ett simulerat kafé. Var tionde minut väljer agenten hur många baristor (1–6) som ska jobba. Målet är att minimera den förväntade dagliga kostnaden: lön, kundernas väntetid, tappade kunder och kunder som står kvar vid stängning. Vi jämför Q-learning och SARSA mot fyra baselines.

## Problemformulering (MDP)

### Tid och episod
- En episod är en arbetsdag, 07:00–19:00.
- Simuleringen går minut för minut. Agenten fattar beslut var 10:e minut, vilket ger 72 beslut per episod.
- Starttillstånd: tom kö kl. 07:00. Episoden slutar efter block 72.

### Tillstånd
$s = (t, q)$
- $t \in \{0, \dots, 71\}$: tidsblock om 10 minuter
- $q \in \{0, \dots, 20\}$: antal kunder i systemet (väntande + de som betjänas)
- 72 × 21 = **1 512 tillstånd**

### Handlingar
$a \in \{1, \dots, 6\}$: antal baristor under nästa block. Beslutet gäller direkt och under hela blocket.
1 512 × 6 = **9 072 Q-värden**.

### Dynamik (varje minut)
1. **Ankomster:** Poisson($\lambda(h)$), ett $\lambda$ per timme. Kunder som kommer när $q = 20$ vänder i dörren.
2. **Service:** Binomial($\min(c, q)$, $p = 0.5$) kunder blir klara. Servicetiden är geometrisk med medel 2 minuter.

Kunderna anländer först, sedan arbetar baristorna.

### Belöning (per block)

$$r_t = -\Big(W_{personal} \cdot c + W_{kö} \sum_{m=1}^{10} q_m + W_{tappad} \cdot n_{tappad} + W_{slut} \cdot q_{slut}\Big)$$

- $\sum q_m$: kundminuter i systemet under blocket
- $n_{tappad}$: kunder som vände i dörren under blocket
- $q_{slut}$: kunder kvar vid stängning (används bara i sista blocket)

### Mål
Maximera förväntad total belöning per dag, det vill säga minimera förväntad daglig kostnad.

### Antaganden
Markov-egenskapen håller givet: Poisson-ankomster, geometrisk service, omedelbar effekt av beslut och ingen byteskostnad.

## Parametrar

| Parameter | Symbol | Värde | Enhet |
|---|---|---|---|
| Simuleringssteg | – | 1 | minut |
| Beslutsintervall | – | 10 | minuter |
| Öppettid | – | 12 (07–19) | timmar |
| Beslut per episod | – | 72 | beslut |
| Servicesannolikhet | $p$ | 0.5 | per minut |
| Bemanning | $c$ | 1–6 | baristor |
| Kökapacitet | $Q_{max}$ | 20 | kunder |
| Startkö | $q_0$ | 0 | kunder |
| Vikt: personal | $W_{personal}$ | 40 | kr per barista och block |
| Vikt: väntetid | $W_{kö}$ | 2 | kr per kundminut |
| Vikt: tappad kund | $W_{tappad}$ | 40 | kr per kund |
| Vikt: slutstraff | $W_{slut}$ | 40 | kr per kund |
| Diskonteringsfaktor | $\gamma$ | 1 | – |
| Startvärde i Q-tabellen | – | 0 | – |

### Ankomstprofil $\lambda$ (kunder/minut)

| Tid | $\lambda$ |
|---|---|
| 07–08 | 1.5 |
| 08–09 | 2.0 |
| 09–10 | 0.3 |
| 10–11 | 0.3 |
| 11–12 | 1.5 |
| 12–13 | 2.5 |
| 13–14 | 0.8 |
| 14–15 | 0.3 |
| 15–16 | 0.3 |
| 16–17 | 0.8 |
| 17–18 | 1.5 |
| 18–19 | 2.0 |

Toppar vid morgon, lunch och afterwork. Totalt cirka 828 kunder per dag.

## Algoritmer

- **Q-learning** (off-policy) och **SARSA** (on-policy), båda tabulära.
- ε-greedy med decay per episod.
- I sista blocket är target = $r_t$ (inget framtidsvärde).

### Träningsparametrar

| Parameter | Värde |
|---|---|
| α | _TODO_ |
| ε start / min / decay | _TODO_ |
| Antal episoder | preliminärt 20 000–50 000 |
| Seeds | _TODO_ |

## Baselines

1. Alltid 1 barista
2. Alltid 6 baristor
3. Tröskelregel: öppnar en kassa för var 5:e kund. _TODO: exakt formel_
4. Fast schema per timme. _TODO: hur schemat väljs_

## Utvärdering

Mätetal:
- Total daglig kostnad (lön + väntetid + tappade kunder + slutstraff)
- Genomsnittlig väntetid
- Maximal kölängd
- Kumulativ belöning per episod
- Hur ofta kön når taket (20)

Grafer:
- Inlärningskurva för Q-learning och SARSA
- Policy-karta: tid × kölängd → antal baristor
- En dag i detalj: kölängd och bemanning, agent jämfört med fast schema

## Installation

Krav: Python 3, NumPy, Gymnasium, Matplotlib.

_TODO: installationssteg_

## Körning

_TODO: hur man tränar agenterna, kör baselines och skapar graferna_

## Projektstruktur

_TODO_

## Resultat

_TODO: fylls i när experimenten är klara_