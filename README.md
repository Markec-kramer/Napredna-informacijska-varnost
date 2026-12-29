# Agent okrepitvenega učenja za odziv na kibernetske napade v realnem času

Projekt pri predmetu Napredna informacijska varnost.
**Skupina:** Marko Kramer (vodja), Gašper Hriberšek, Filip Škrget

> **Stanje:** Prvi mejnik je v razvoju. Okolje in oba osnovna agenta so preizkušeni. Poskusna modela PPO sta naučena. Za skupno primerjavo še čakamo na naučeni model DQN-S.

[Filipov del članka](paper/filip-skrget.md) · [Gašperjev del članka](paper/gasper-hribersek.md) · [Meritve PPO](results/mejnik1-ppo.csv) · [Meritve za tabelo 1](results/mejnik1-osnovna-agenta.csv)

## Zagon prvega mejnika

V korenski mapi projekta uporabi Python 3.11 in Git. V PowerShellu izvedi naslednje ukaze.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -U pip
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m src.evaluate --episodes 3 --seed 1000
```

Če imaš nameščen uv, lahko prva dva ukaza nadomestiš z `uv venv --python 3.11 --seed`. CybORG je nameščen v razvojnem načinu, da so datoteke scenarijev dostopne. Ohrani njegov imenik v virtualnem okolju.

Za učenje DQN in PPO uporabi samo privzeti scenarij z napadalcem B_lineAgent.

```python
from src.env import make_env

env = make_env(max_steps=100)
obs, info = env.reset(seed=1)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

Ko sta na voljo oba shranjena modela, za skupno primerjavo izvedi ukaz

```powershell
.\.venv\Scripts\python -m src.evaluate --episodes 3 --seed 1000 --dqn models/dqn-s.zip --ppo models/ppo-s.zip
```

Vrednotenje privzeto vključuje oba napadalca. Vsak zagon prepiše `results/evaluation.csv`. Z možnostjo `--output` izberi drugo datoteko. Vsaka vrstica vsebuje meritve enega branilca proti enemu napadalcu. Semena in dolžina epizode so poskusne nastavitve.

### Učenje in meritve PPO

```powershell
# Kratek preizkus brez CybORG
.\.venv\Scripts\python -m src.train_ppo --config configs/ppo-s.yaml --env CartPole-v1 --steps 20000

# Poskusna modela
.\.venv\Scripts\python -m src.train_ppo --config configs/ppo-s.yaml --seed 0 --output models/ppo-s.zip
.\.venv\Scripts\python -m src.train_ppo --config configs/ppo-l.yaml --seed 0 --output models/ppo-l.zip

# Meritve, vključno s številom parametrov
.\.venv\Scripts\python -m src.measure_ppo models/ppo-s.zip models/ppo-l.zip --episodes 3 --output results/mejnik1-ppo.csv

# Iskanje hiperparametrov za PPO-S in PPO-L hkrati, na validacijskih semenih
.\.venv\Scripts\python -m src.tune_overnight
```

Brez `--output` se model shrani kot `models/<ime>-seed<seme>.zip`. Ob modelu nastaneta še datoteki `.json` z nastavitvami in `.csv` s potekom učenja. Nastavitve so v mapi `configs/`. Semena za učenje (od 10000), validacijo (od 500) in test (od 1000) se ne prekrivajo.

Skripta `src.evaluate` model iz možnosti `--ppo` vedno označi kot PPO-S. Za PPO-L zato uporabi `src.measure_ppo`.

Prekinjeno iskanje nadaljuješ z istim ukazom, končani poskusi se ohranijo. Rezultati in dnevnika so v `results/ppo-s-tuning.*` in `results/ppo-l-tuning.*`.

**Predlog skupnih nastavitev za DQN in PPO** (do potrditve skupine)

| Nastavitev | Vrednost |
|---|---|
| Koraki učenja na model | 300 000 |
| Dolžina epizode | 100 |
| Vzporedna okolja | 4 |
| Skriti plasti | S: 2 × 64, L: 2 × 256, ReLU |
| Faktor diskontiranja | 0,99 |
| Skaliranje nagrade med učenjem | da |
| Poskusi iskanja na model | 10, učno seme 0 |
| Stopnja učenja, možnosti pri iskanju | 0,0001, 0,0003, 0,001 |
| Velikost paketa, možnosti pri iskanju | 64, 128, 256 |
| Validacija | 50 epizod, semena od 500, samo B_lineAgent |
| Učna semena končnih modelov | 0, 1, 2 |

### Metoda in merila za vmesno oddajo

V simulaciji Scenario2 branilec prejme štiri bite na računalnik. Prva dva opisujeta dejavnost, druga dva stopnjo ogroženosti. Naključni agent enakomerno izbira med ukrepi. Agent s pravili pri uporabniškem dostopu odstrani sumljive procese, pri neznanem ali privilegiranem dostopu obnovi računalnik in ob sumljivi dejavnosti sproži analizo. Sicer spremlja omrežje.

Obramba uspe, če v celotni epizodi ni uspešnega ukrepa Impact na Op_Server0. Podatek o ukrepu napadalca uporablja samo vrednotenje. Za vsako dvojico poročamo delež uspešnih obramb, povprečje in populacijski standardni odklon vsot nagrad. Po desetih ogrevalnih klicih merimo samo čas klica predict za posamezno opazovanje. Mediano in 95. percentil podamo v milisekundah. Modela SB3 izvajamo na CPU z eno nitjo PyTorch.



## 1. Kaj delamo

V simuliranem računalniškem omrežju učimo obrambnega agenta, ki med napadom samodejno izbira ukrepe, na primer odstrani zlonamerni proces ali obnovi računalnik. Zanima nas:

> **Koliko kakovosti obrambe izgubimo, če agenta prilagodimo hitrejšemu odločanju?**

Primerjamo dva algoritma (DQN in PPO) in dve velikosti modela, torej štiri konfiguracije:

| | Manjši model | Večji model |
|---|---|---|
| **DQN** | DQN-S | DQN-L |
| **PPO** | PPO-S | PPO-L |

Začetni predlog velikosti sta dve skriti plasti po 64 nevronov (S) in dve po 256 (L). Dokončno ju potrdimo po poskusnem učenju.

## 2. Algoritmi

| Agent | Vloga | Kako se odloča |
|---|---|---|
| **DQN** | glavni | Oceni pričakovano korist vsakega ukrepa in izbere najboljšega (vrednostna metoda). |
| **PPO** | glavni | Neposredno se uči politike, torej verjetnosti ukrepov (metoda akter-kritik). |
| **Naključni agent** | osnovna primerjava | Ukrep izbere naključno. |
| **Agent s pravili** | osnovna primerjava | Spremlja omrežje in ukrepa na sumljivih računalnikih. |
| Double DQN, A2C | neobvezno | Dodamo ju samo, če po glavnih poskusih ostane čas. |

## 3. Tehnologije in orodja

| Orodje | Namen |
|---|---|
| Python | programski jezik |
| CybORG (CAGE Challenge 2, `Scenario2`) | simulacija omrežja, napadalca in obrambnih ukrepov |
| Gymnasium | enoten vmesnik med okoljem in agenti |
| Stable-Baselines3 | implementaciji DQN in PPO |
| PyTorch | nevronske mreže |
| pandas, Matplotlib | obdelava meritev in grafi |
| Git, GitHub | skupno delo in različice |
| Zotero | zbirka virov in izpis po IEEE |

**Zakaj CAGE Challenge 2:** ima enega branilca, pripravljen scenarij in dva različna napadalca, kar ustreza naši primerjavi. Novejši CAGE Challenge 4 je večagentni in bi projekt po nepotrebnem zapletel.

**Združljivost.** CybORG uporablja starejši vmesnik `gym`, Stable-Baselines3 pa `gymnasium`. Ovojnica v `src/env` pretvori oba klica.

- `reset()` → `(obs, info)`
- `step()` → `(obs, reward, terminated, truncated, info)`

Preizkušene različice so v `requirements.txt`. Ob zagonu se lahko izpiše opozorilo o zastareli knjižnici `gym`, ki jo uporablja CybORG.

## 4. Zasnova eksperimenta

**Učenje:** vse štiri konfiguracije dobijo enako število korakov. Vsako naučimo z vsaj tremi naključnimi semeni, ker se rezultati RL med zagoni precej razlikujejo.

**Nastavljanje hiperparametrov:** DQN in PPO dobita enako število poskusov. Izbiramo na ločenih validacijskih semenih, nikoli na testnih.

**Testiranje:** vsi agenti dobijo iste scenarije, ki jih med učenjem niso videli.

| Napadalec v CybORG | Učenje | Test | Kaj preverimo |
|---|:---:|:---:|---|
| `B_lineAgent` (gre naravnost proti cilju) | da | da, nova semena | obrambo pred znanim napadalcem |
| `RedMeanderAgent` (postopno preiskuje omrežje) | ne | da | obrambo pred neznanim napadalcem |

**Merila:**

| Merilo | Kako ga merimo |
|---|---|
| Uspešnost obrambe | delež epizod, v katerih napadalcu ne uspe ukrep `Impact` na strežniku `Op_Server0` |
| Skupna nagrada | vsota nagrad na epizodo, povprečje in standardni odklon |
| Zakasnitev odločanja | čas od prejema opazovanja do izbire ukrepa: mediana in 95. percentil |
| Računska zahtevnost | število parametrov in poraba pomnilnika |

**Pravila za merjenje časa:** ista naprava za vse modele, CPU, po eno opazovanje naenkrat, enako število niti, nekaj ogrevalnih klicev pred meritvijo. Časa simulacije ne štejemo. Pri PPO ločeno navedemo vse parametre in tiste, ki se uporabijo pri odločanju (brez kritika).

## 5. Kdo kaj naredi

| Član | Praktični del | Članek (predlog) |
|---|---|---|
| **Filip Škrget** | Okolje CybORG, scenariji napadov, ovojnica Gymnasium, naključni agent in agent s pravili, orodje za merjenje časa in porabe virov, skupna primerjava | Metoda: okolje in merila; Rezultati |
| **Marko Kramer** | DQN-S in DQN-L, hiperparametri, meritve teh agentov, koordinacija in oddaja | Povzetek, Uvod, Metoda: DQN, Zaključek |
| **Gašper Hriberšek** | PPO-S in PPO-L, hiperparametri, meritve teh agentov | Sorodna dela, Metoda: PPO, Diskusija |

Praktični del je povzet po prvi oddaji. Delitev članka je predlog, ker je tam nismo določili.

## 6. Vrstni red dela

**Prvi začne Filip**, ker brez delujočega okolja agentov ne moremo učiti. Marko in Gašper nato delata **hkrati**, saj DQN in PPO nista odvisna drug od drugega.

```mermaid
flowchart LR
    A["1. Filip<br/>okolje in ovojnica"] --> B["2. Filip<br/>osnovna agenta in meritve"]
    A --> C["2. Marko<br/>DQN"]
    A --> D["2. Gašper<br/>PPO"]
    B --> E["3. Filip<br/>skupna primerjava"]
    C --> E
    D --> E
    E --> F["4. Vsi<br/>članek in pregled"]
    F --> G["5. Marko<br/>oddaja"]
```

Da Marko in Gašper med 1. korakom ne čakata, pripravita skripti za učenje na preprostem okolju `CartPole-v1`, urejata ogrodje članka in zbirko virov. Pozneje zamenjata samo okolje.

### Del A: prvi mejnik (vmesna oddaja)

Cilj je delujoča postavitev, ne končni rezultati.

| Korak | Kdo | Naloga | Končano, ko |
|:---:|---|---|---|
| 1 | **Filip** | Namesti CybORG, izdela ovojnico in `requirements.txt` | okolje prestane `check_env` iz Stable-Baselines3 in ga zaženeta tudi Marko in Gašper |
| 1 | Marko, Gašper | Hkrati: skripti za učenje na `CartPole-v1`, ogrodje članka, uvoz virov v Zotero | skripti delujeta, vsa poglavja imajo naslov in kratek opis |
| 2 | **Marko** | Poveže DQN z okoljem in izvede kratko poskusno učenje DQN-S | model se shrani in znova naloži |
| 2 | **Gašper** | Hkrati z Markom: enako za PPO-S | model se shrani in znova naloži |
| 2 | **Filip** | Hkrati: osnovna agenta in prva različica skripte za vrednotenje | skripta izpiše nagrado, uspešnost in zakasnitev |
| 3 | **Filip** | Z isto skripto ovrednoti vse štiri: naključnega, s pravili, DQN-S, PPO-S | nastane ena skupna datoteka CSV |
| 4 | Vsi | Dopolnijo svoja poglavja in navodila za zagon | drug član po navodilih zažene projekt od začetka |
| 5 | **Marko** | Pregleda, pripravi PDF in ZIP ter odda | obe datoteki sta oddani |

**Kontrolni seznam za oddajo**

- [ ] `Kramer_Marko_<Tema>_Mejnik1.pdf`: ogrodje po predlogi (Word ali LaTeX)
  - [ ] Povzetek, Uvod, Sorodna dela, Metoda, Rezultati, Diskusija, Zaključek, Viri
  - [ ] vključeni povzetek, sorodna dela in metoda iz prve oddaje
  - [ ] vsaj 15 virov po IEEE (trenutno jih imamo 19)
- [ ] `Kramer_Marko_<Tema>_Mejnik1.zip`: koda, konfiguracija in kratka navodila za zagon
- [ ] zbirka virov v Zoteru

### Del B: končna oddaja

| Korak | Kdo | Naloga |
|:---:|---|---|
| 1 | Vsi | Po poskusnem učenju potrdijo število korakov, velikosti modelov in testna semena; potem jih ne spreminjajo več |
| 2 | **Marko** in **Gašper** hkrati | Nastavita hiperparametre ter naučita S in L modela z vsemi semeni |
| 2 | **Filip** hkrati | Dokonča orodje za meritve in skripto za grafe |
| 3 | **Filip** | Na eni napravi izmeri vse modele, Marko in Gašper preverita rezultate svojih agentov |
| 4 | **Filip** | Pripravi skupne tabele in graf kakovosti obrambe glede na zakasnitev |
| 5 | Vsi | Napišejo rezultate, diskusijo in zaključek ter pregledajo članek |
| 6 | **Marko** | Končni pregled in oddaja |

## 7. Predvidena struktura repozitorija

```text
├── README.md
├── requirements.txt
├── configs/            # nastavitve za DQN-S, DQN-L, PPO-S, PPO-L
├── src/
│   ├── env/            # Filip: CybORG in ovojnica Gymnasium
│   ├── agents/         # Filip: naključni agent in agent s pravili
│   ├── train_dqn.py    # Marko
│   ├── train_ppo.py    # Gašper
│   ├── tune_ppo.py     # Gašper: iskanje hiperparametrov
│   ├── tune_overnight.py # Gašper: iskanje za PPO-S in PPO-L hkrati
│   ├── measure_ppo.py  # Gašper: meritve modelov PPO
│   ├── evaluate.py     # Filip: skupno vrednotenje vseh agentov
│   └── plots.py        # Filip: tabele in grafi
├── models/             # naučeni modeli
├── results/            # meritve CSV in grafi
└── paper/              # članek in viri (.bib)
```

**Skupni dogovor:** vsi agenti imajo metodo `predict(obs)`, ki vrne ukrep. Tako jih `evaluate.py` obravnava enako in nihče ne piše svoje različice meritev. Vsi delamo na veji `main`: pred začetkom dela naredimo `git pull`, objavimo pa samo kodo, ki deluje.

## 8. Povezave

- [CAGE Challenge 2 in CybORG](https://github.com/cage-challenge/cage-challenge-2)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- [Gymnasium](https://gymnasium.farama.org/)
