# Metoda in začetni rezultati

Filip Škrget · Prvi mejnik

## Metoda

### Simulacijsko okolje

Za primerjavo obrambnih agentov smo uporabili simulacijsko okolje CybORG 2.1 s scenarijem Scenario2 iz tekmovanja CAGE Challenge 2. V vsakem koraku branilec prejme opazovanje za 13 računalnikov in izbere enega od 145 ukrepov. Opazovanje sestavlja 52 binarnih vrednosti. Za vsak računalnik dve vrednosti opisujeta zaznano dejavnost, drugi dve pa ocenjeno stopnjo ogroženosti. Branilec tako odloča na podlagi zaznav, ki so lahko nepopolne.

Obravnavali smo dva načina delovanja napadalca. B_lineAgent sledi neposredni poti do cilja, RedMeanderAgent pa postopoma raziskuje omrežje. S tem smo preverili, kako se ista obrambna pravila obnesejo pri različnih zaporedjih dogodkov.

Za povezavo s knjižnico Stable-Baselines3 smo izdelali ovojnico Gymnasium. Ta loči konec simulacije od prekinitve zaradi omejitve števila korakov. Uspeh napadalčevega ukrepa beležimo ločeno od opazovanja, ki ga prejme branilec. Skladnost vmesnika smo za oba napadalca preverili s funkcijo `check_env`.

### Primerjalna agenta

Naključni agent pri vsakem koraku z enako verjetnostjo izbere enega od razpoložljivih ukrepov. Njegov rezultat je izhodišče za oceno koristi odločanja na podlagi opazovanj.

Agent s pravili najprej pregleda ocene ogroženosti v vrstnem redu računalnikov v opazovanju. Pri prvem zaznanem uporabniškem dostopu odstrani sumljive procese. Če pri prvem ogroženem računalniku zazna privilegiran dostop ali neznano stopnjo ogroženosti, računalnik obnovi. Če noben računalnik ni označen kot ogrožen, analizira prvi računalnik z zaznano dejavnostjo. Če tudi dejavnosti ni, spremlja omrežje.

### Potek vrednotenja in merila

Za vsako kombinacijo branilca in napadalca smo izvedli tri epizode s semeni 1000, 1001 in 1002. Vsaka epizoda je trajala 100 korakov. Skupaj smo zabeležili 1200 odločitev v 12 epizodah.

Obrambo smo šteli za uspešno, če napadalec v vsej epizodi ni niti enkrat uspešno izvedel ukrepa `Impact` na strežniku `Op_Server0`. Uspešnost smo izrazili kot delež uspešno obranjenih epizod. Za vsako epizodo smo sešteli nagrade vseh korakov. Za vsako kombinacijo agentov smo nato izračunali aritmetično sredino in populacijski standardni odklon teh vsot. Višja skupna nagrada pomeni boljši izid.

Pred meritvijo vsake kombinacije smo opravili deset ogrevalnih klicev na ločenem začetnem opazovanju. S časovnikom `perf_counter_ns` smo merili čas od klica metode `predict` do vrnitve ukrepa. Čas izvajanja simulacije smo izključili. Za vsako kombinacijo poročamo mediano in 95. percentil (P95) trajanja 300 odločitev.

## Začetni rezultati

**Tabela 1. Uspešnost obrambe, skupna nagrada na epizodo in čas odločanja osnovnih agentov.** Časi so iz milisekund pretvorjeni v mikrosekunde. Nagrada je podana kot povprečje ± standardni odklon.

| Napadalec | Branilec | Uspešne obrambe | Nagrada | Mediana (µs) | P95 (µs) |
|---|---|---:|---:|---:|---:|
| B_lineAgent | Naključni | 0/3 (0 %) | −1108,30 ± 47,16 | 7,3 | 10,1 |
| B_lineAgent | S pravili | 3/3 (100 %) | −47,40 ± 0,99 | 7,4 | 19,4 |
| RedMeanderAgent | Naključni | 0/3 (0 %) | −891,07 ± 36,04 | 7,3 | 9,1 |
| RedMeanderAgent | S pravili | 1/3 (33,3 %) | −90,20 ± 14,25 | 7,1 | 19,5 |

Agent s pravili je pred napadalcem B_lineAgent strežnik obranil v vseh treh epizodah. Pred napadalcem RedMeanderAgent ga je obranil enkrat. Pri slednjem je kljub dvema neuspešnima obrambama dosegel za 800,87 točke višjo povprečno nagrado kot naključni agent. Merili se dopolnjujeta. Delež uspešnih obramb pove, ali je napadalec dosegel cilj, vsota nagrad pa upošteva tudi potek epizode.

Mediani časa odločanja sta se pri obeh napadalcih razlikovali za največ 0,2 µs. Večja razlika se je pokazala pri počasnejših odločitvah. Pri agentu s pravili je P95 znašal približno 19,5 µs, pri naključnem agentu pa med 9,1 in 10,1 µs.

Pri treh epizodah že en drugačen izid spremeni uspešnost za 33,3 odstotne točke. Rezultati zato služijo kot izhodišče za primerjavo. Za presojo vpliva velikosti modela na kakovost obrambe in zakasnitev potrebujemo še meritve naučenih modelov DQN in PPO.

---

### Gradivo za skupni članek

- [Izvorne meritve za tabelo 1](../results/mejnik1-osnovna-agenta.csv)
- [Skripta za vrednotenje](../src/evaluate.py) in [navodila za ponovitev](../README.md#zagon-prvega-mejnika)
- [CybORG, uporabljena različica](https://github.com/cage-challenge/CybORG/tree/f3899dad8f9f0bd69112d0108b23ee21c29ce506) in [CAGE Challenge 2](https://github.com/cage-challenge/cage-challenge-2)
