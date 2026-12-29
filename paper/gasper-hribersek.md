# Sorodna dela, metoda PPO in diskusija

Gašper Hriberšek · Prvi mejnik

## Sorodna dela

### Okrepitveno učenje v kibernetski obrambi

Nguyen in Reddi [1] v preglednem članku obravnavata uporabo globokega okrepitvenega učenja v kibernetski varnosti, od zaščite kibernetsko-fizičnih sistemov do zaznavanja vdorov. Za učenje obrambnih agentov so potrebna okolja, v katerih je mogoče napade varno ponavljati. Standen idr. [2] so zato razvili CybORG, ki združuje simulacijo in emulacijo omrežja. Agente učimo v hitrejši simulaciji, emulacija pa omogoča preverjanje v bolj realističnih razmerah.

Na okolju CybORG temeljijo tekmovanja CAGE. Kiely idr. [3] so primerjali rešitve, oddane na CAGE Challenge 2, torej v scenariju, ki ga uporabljamo tudi mi. Med oddanimi algoritmi je bil PPO najpogostejši. Najbolje so se v večini preizkusov odrezali hierarhični agenti, pri katerih izbirni agent prepozna napadalca in odločanje prepusti ustrezno naučeni politiki. Agent na osnovi DDDQN je praviloma dosegel nižje nagrade kot agenti s PPO. Med agenti z eno samo politiko PPO so bile razlike velike, zato izbira algoritma sama še ne zagotavlja dobrega rezultata.

Foley idr. [4] so na tekmovanju CAGE zmagali s hierarhičnim agentom, ki uporablja PPO z dodano radovednostjo. Ugotovili so, da se agent, naučen samo proti napadalcu B_lineAgent, v povprečju obnese slabše od agenta, naučenega proti RedMeanderAgent. To je pomembno tudi za našo zasnovo, saj učimo samo proti B_lineAgent, RedMeanderAgent pa prihranimo za preizkus posploševanja. Bates idr. [5] so pokazali, da je učenje obrambnih agentov občutljivo na velikost kazni in na razmerja med njimi. Nagrad okolja zato ne spreminjamo, med učenjem PPO jih le skaliramo.

### Velikost modela in zanesljivost primerjave

Rusu idr. [6] so z destilacijo politike znanje naučenega agenta DQN prenesli v precej manjšo mrežo in ohranili primerljivo uspešnost v igrah Atari. Velika mreža torej ni vedno potrebna za dobro odločanje. Andrychowicz idr. [7] so v obsežni študiji metod akter-kritik ugotovili, da je ustrezna širina mreže politike odvisna od zahtevnosti naloge, ločeni mreži za politiko in vrednost pa sta se večinoma obnesli bolje od skupne.

Henderson idr. [8] opozarjajo, da se rezultati globokega okrepitvenega učenja med naključnimi semeni močno razlikujejo in da na izid vplivajo tudi podrobnosti izvedbe. Zato za končno primerjavo načrtujemo več semen in enak obseg nastavljanja za oba algoritma.

Navedena dela obrambne agente ocenjujejo predvsem po nagradi. V našem delu skupaj merimo kakovost obrambe in čas odločanja ter preverjamo, koliko nanju vpliva velikost modela pri algoritmih DQN in PPO.

## Metoda: PPO

### Algoritem

PPO [9] se neposredno uči politike $\pi_\theta(a \mid s)$, torej verjetnosti ukrepov pri danem opazovanju. Akter izbira ukrepe, kritik pa ocenjuje vrednost stanja $V(s)$. Iz razlike med doseženo in pričakovano vrednostjo dobimo prednost $\hat{A}_t$, ki pove, ali je bil ukrep boljši od pričakovanega. Prednost izračunamo z metodo GAE [10].

Razmerje med novo in staro politiko je $r_t(\theta) = \pi_\theta(a_t \mid s_t) / \pi_{\theta_\text{old}}(a_t \mid s_t)$. PPO med posodobitvijo povečuje

$$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t\left[\min\left(r_t(\theta)\hat{A}_t,\ \operatorname{clip}(r_t(\theta),\, 1-\epsilon,\, 1+\epsilon)\,\hat{A}_t\right)\right].$$

Omejitev z $\epsilon$ odstrani spodbudo za prevelik odmik od prejšnje politike. Zato lahko iste podatke uporabimo v več prehodih. Skupna funkcija izgube vsebuje še napako kritika in entropijo politike, ki spodbuja raziskovanje.

### Zgradba modelov

Uporabili smo izvedbo PPO iz knjižnice Stable-Baselines3 [11]. Akter in kritik imata ločeni mreži z dvema skritima plastema in aktivacijo ReLU. Vhod je 52 binarnih vrednosti opazovanja. Akter ima 145 izhodov, po enega za vsak ukrep, kritik pa enega.

**Tabela 1. Število parametrov modelov PPO.** Pri odločanju se uporabi samo akter. Velikost uteži velja za 32-bitni zapis.

| Model | Skriti plasti | Vsi parametri | Parametri pri odločanju | Uteži pri odločanju (KiB) |
|---|---|---:|---:|---:|
| PPO-S | 2 × 64 | 24 594 | 16 977 | 66,3 |
| PPO-L | 2 × 256 | 196 242 | 116 625 | 455,6 |

### Učenje

Agenta učimo samo proti napadalcu B_lineAgent v epizodah po 100 korakov. Izkušnje zbiramo v štirih vzporednih okoljih. Vsako teče v svojem procesu, ker CybORG uporablja globalni generator naključnih števil. Nagrade med učenjem delimo s tekočo oceno standardnega odklona vračil. Pri vrednotenju poročamo izvirne nagrade. Med učenjem ukrepe vzorčimo iz politike, pri vrednotenju pa izberemo najverjetnejšega.

**Tabela 2. Začetni hiperparametri, enaki za PPO-S in PPO-L.**

| Hiperparameter | Vrednost |
|---|---:|
| Število korakov učenja | 300 000 |
| Stopnja učenja | 0,0003 |
| Koraki na okolje pred posodobitvijo | 512 |
| Velikost paketa | 128 |
| Število prehodov čez podatke | 10 |
| Faktor diskontiranja $\gamma$ | 0,99 |
| GAE $\lambda$ | 0,95 |
| Omejitev $\epsilon$ | 0,2 |
| Utež entropije | 0,01 |

Vrednosti še niso prilagojene. Za končno primerjavo je pripravljeno naključno iskanje, ki kandidate razvrsti po povprečni nagradi na validacijskih semenih od 500 naprej. Uporablja samo napadalca B_lineAgent, zato niti testna semena niti neznani napadalec ne vplivajo na izbiro.

## Diskusija

Ugotovitve so začetne. Vsak model smo naučili le z enim semenom in brez prilagajanja hiperparametrov, rezultatov DQN pa še nimamo.

**Tabela 3. Kakovost obrambe v 30 epizodah na validacijskih semenih od 500 do 529.** Nagrada je podana kot povprečje ± standardni odklon.

| Napadalec | Branilec | Uspešne obrambe | Nagrada |
|---|---|---:|---:|
| B_lineAgent | S pravili | 100 % | −48,09 ± 1,40 |
| B_lineAgent | PPO-S | 100 % | −27,71 ± 19,93 |
| B_lineAgent | PPO-L | 100 % | −25,83 ± 18,96 |
| RedMeanderAgent | S pravili | 23,3 % | −92,82 ± 17,64 |
| RedMeanderAgent | PPO-S | 83,3 % | −177,57 ± 268,07 |
| RedMeanderAgent | PPO-L | 93,3 % | −88,06 ± 21,60 |

**Tabela 4. Čas odločanja v treh epizodah na testnih semenih od 1000 do 1002.** Meritve so nastale na eni napravi z eno nitjo PyTorch.

| Napadalec | Model | Mediana (ms) | P95 (ms) |
|---|---|---:|---:|
| B_lineAgent | PPO-S | 0,373 | 0,570 |
| B_lineAgent | PPO-L | 0,443 | 0,606 |
| RedMeanderAgent | PPO-S | 0,383 | 0,530 |
| RedMeanderAgent | PPO-L | 0,538 | 0,687 |

### Znani in neznani napadalec

Proti napadalcu iz učenja sta oba modela PPO strežnik obranila v vseh epizodah in dosegla višjo povprečno nagrado kot agent s pravili. Razlika med PPO-S in PPO-L je majhna v primerjavi z razpršenostjo nagrad, zato prednosti večjega modela tu ne moremo potrditi.

Proti neznanemu napadalcu sta modela strežnik obranila precej pogosteje kot agent s pravili, nagrada pa se je pri obeh poslabšala. PPO-S je imel nižjo povprečno nagrado od agenta s pravili, čeprav je bil pri obrambi strežnika uspešnejši. Velik standardni odklon kaže, da so nekatere epizode potekale zelo slabo. Naučena politika torej ni enako zanesljiva, ko se vedenje napadalca spremeni. To se ujema z ugotovitvijo Foleyja idr. [4], da učenje proti enemu napadalcu omejuje posploševanje.

### Velikost modela in čas odločanja

PPO-L pri odločanju uporablja približno 6,9-krat več parametrov kot PPO-S, mediana časa odločanja pa je bila višja le za 19 % proti B_lineAgent in za 41 % proti RedMeanderAgent. Možna razlaga je, da pri tako majhnih mrežah velik del časa porabijo priprava opazovanja in klici knjižnic, ne pa računanje v mreži. Tega nismo ločeno izmerili. Tudi čas istega modela se je med napadalcema razlikoval, zato bo treba meritve ponoviti.

Mediana in P95 sta bila pri obeh modelih pod eno milisekundo. Od agenta s pravili sta počasnejša, vendar bi bila razlika med PPO-S in PPO-L pomembna predvsem na šibkejši napravi ali pri zelo pogostem odločanju.

### Omejitve in nadaljnje delo

Tri epizode ne zadoščajo za razvrstitev modelov. Na testnih semenih od 1000 do 1002 je bil proti RedMeanderAgent boljši PPO-S (−55,73 proti −96,03), v 30 epizodah na drugih semenih pa PPO-L. Za končno vrednotenje zato predlagamo precej več epizod.

Eno učno seme ne loči vpliva velikosti modela od naključnih razlik med zagoni [8]. Pri PPO-L se je povprečna nagrada med učenjem po približno 175 000 korakih nekoliko poslabšala, z okoli −31 na −39. Pred končnimi poskusi je zato treba preveriti stopnjo učenja in število korakov. Sledijo prilagajanje hiperparametrov, učenje z vsaj tremi semeni in primerjava z DQN pri enakem številu korakov. Rezultati veljajo za simulacijo z enim scenarijem, zato jih ne moremo neposredno prenesti na resnično omrežje.

## Viri

[1] T. T. Nguyen in V. J. Reddi, »Deep Reinforcement Learning for Cyber Security,« *IEEE Transactions on Neural Networks and Learning Systems*, let. 34, št. 8, str. 3779–3795, 2023, doi: 10.1109/TNNLS.2021.3121870.

[2] M. Standen, M. Lucas, D. Bowman, T. J. Richer, J. Kim in D. Marriott, »CybORG: A Gym for the Development of Autonomous Cyber Agents,« 2021, arXiv:2108.09118.

[3] M. Kiely, D. Bowman, M. Standen in C. Moir, »On Autonomous Agents in a Cyber Defence Environment,« 2023, arXiv:2309.07388.

[4] M. Foley, C. Hicks, K. Highnam in V. Mavroudis, »Autonomous Network Defence using Reinforcement Learning,« v *Proc. ACM Asia Conf. Computer and Communications Security*, 2022, str. 1252–1254, doi: 10.1145/3488932.3527286.

[5] E. Bates, V. Mavroudis in C. Hicks, »Reward Shaping for Happier Autonomous Cyber Security Agents,« v *Proc. 16th ACM Workshop on Artificial Intelligence and Security*, 2023, str. 221–232, doi: 10.1145/3605764.3623916.

[6] A. A. Rusu idr., »Policy Distillation,« v *Int. Conf. Learning Representations*, 2016, arXiv:1511.06295.

[7] M. Andrychowicz idr., »What Matters for On-Policy Deep Actor-Critic Methods? A Large-Scale Study,« v *Int. Conf. Learning Representations*, 2021, arXiv:2006.05990.

[8] P. Henderson, R. Islam, P. Bachman, J. Pineau, D. Precup in D. Meger, »Deep Reinforcement Learning That Matters,« v *Proc. AAAI Conf. Artificial Intelligence*, let. 32, št. 1, 2018, doi: 10.1609/aaai.v32i1.11694.

[9] J. Schulman, F. Wolski, P. Dhariwal, A. Radford in O. Klimov, »Proximal Policy Optimization Algorithms,« 2017, arXiv:1707.06347.

[10] J. Schulman, P. Moritz, S. Levine, M. Jordan in P. Abbeel, »High-Dimensional Continuous Control Using Generalized Advantage Estimation,« 2015, arXiv:1506.02438.

[11] A. Raffin, A. Hill, A. Gleave, A. Kanervisto, M. Ernestus in N. Dormann, »Stable-Baselines3: Reliable Reinforcement Learning Implementations,« *Journal of Machine Learning Research*, let. 22, št. 268, str. 1–8, 2021.

---

### Gradivo za skupni članek

- [Meritve na testnih semenih](../results/mejnik1-ppo.csv) in [na validacijskih semenih](../results/mejnik1-validacija.csv)
- [Učenje](../src/train_ppo.py), [iskanje hiperparametrov](../src/tune_ppo.py) in [meritve](../src/measure_ppo.py)
- [Viri v zapisu BibTeX](gasper-hribersek.bib) za uvoz v Zotero
