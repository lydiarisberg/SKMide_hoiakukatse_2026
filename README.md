# Kuivõrd lähtuvad suurte keelemudelite eelistused standardkeele ideoloogiast?

Selles repositooriumis on lisamaterjalid (andmed ja kood) artiklile 
Risberg, Lydia; Pilvik, Maarja-Liisa 2027. Kuivõrd lähtuvad suurte keelemudelite keelelised eelistused standardkeele ideoloogiast? - Eesti Rakenduslingvistika Ühingu aastaraamat 27 [ilmumas].

Artiklis uuriti suurte keelemudelite (SKM-ide) hinnanguid eestikeelsetele lausetele ning SKM-ide treeningmaterjalis olevaid "teadmisi" eesti keelekorraldusest ja sellega seoses esinevaid preskriptiivseid hoiakuid. Kolm mudelit - Claude Opus 4.6 (Anthropic), GPT-5.5 (OpenAI) ja Gemini 3.1 Pro (Google) - hindasid eri keelekirjelduse tasandite (morfoloogia, morfosüntaks, semantika ja ortograafia) varieerumist sisaldavate lausete sobivust avaliku veebimeedia konteksti ning oma nõusolekut preskriptiivsete väidetega. Tulemused näitasid, et SKM-id hindavad standardkeelseid variante üldiselt kõrgemalt kui mittestandardseid või harvemini esinevaid keelendeid, eriti tundlikud olid need morfoloogilise ja semantilise varieerumise suhtes.

## Litsents

Katse läbiviimiseks ja andmete analüüsimiseks loodud kood on avaldatud **[MIT](https://mit-license.org/)**-litsentsi alusel.
Uurimisandmed, katsejuhised ja dokumentatsioon on avaldatud Creative Commons Attribution 4.0 International (**[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)**) litsentsi alusel.

## Viitamine

Repositooriumi andmete, katsematerjalide või koodi kasutamisel palume viidata nii artiklile kui ka repositooriumile.  

- Risberg, Lydia; Pilvik, Maarja-Liisa 2027. Kuivõrd lähtuvad suurte keelemudelite eelistused standardkeele ideoloogiast? - Eesti Rakenduslingvistika Ühingu aastaraamat 27 [ilmumas].
- Risberg, Lydia; Pilvik, Maarja-Liisa 2027. Kuivõrd lähtuvad suurte keelemudelite eelistused standardkeele ideoloogiast? Lisamaterjalid. Tartu Ülikool. GitHub. https://github.com/lydiarisberg/SKMide_hoiakukatse_2026 

## 1. Kausta sisu

Paki ZIP-fail lahti. Kaustade ja failide struktuur on järgmine:

```text
README.md
analyys.Rmd
analyys.html
estonian_llm_acceptability.py
LLM_sisend/
    format_prompt.txt
    prescr_sentences.txt
    prescriptivism_prompt.txt
    stimuli_listA.csv
    stimuli_listB.csv
    task_prompt.txt
LLM_valjund/
	Anthropic_Claude/
	Google_Gemini/
	OpenAI_GPT/
Joonised/
Regressioonimudelid/
	regmodels.RData
```

Skriptifail `estonian_llm_acceptability.py` sisaldab Pythoni koodi, mis võimaldab korrata keelemudelitega tehtud katseid. Selleks vajalikud detailid on kirjeldatud allpool. Kaustas `LLM_sisend` olevad failid on katse sisendfailid. Kaustas `LLM_valjund` on katse väljundfailid.

Skriptifail `analysis.Rmd` sisaldab R-i koodi, mis võimaldab korrata artiklis esitatud analüüse. Analüüside kirjeldus sisaldub Rmd-failis; Rmd-faili käivitamiseks on vajalik R-i ja RStudio installimine. Rmd-faili saab avada RStudios. R-i koodis genereeritavad regressioonimudelid on eelnevalt salvestatud faili `Regressioonimudelid/regmodels.RData`. Nende laadimiseks kasuta RStudios käsku `load()`. 


## 2. Keelemudelitega tehtava katse seadistamine

Kõik sisendfailid peavad asuma kaustas `LLM_sisend`, mis on skriptifailiga `estonian_llm_acceptability.py` samas kaustas. Skript loob tulemuste kaustad vajaduse korral automaatselt. Sisend- ja väljundkaustade asukohad määratletakse skriptifaili, mitte terminali töökataloogi suhtes.

### 2.1 Katse seadistamine ja käivitamine arvutis

Vaja on Pythoni versiooni 3.10 või uuemat. Ava terminal, liigu projekti kausta ja paigalda vajalikud paketid:

```bash
python -m pip install openai anthropic google-genai pandas
```

Määra kasutatavate mudelite API-võtmed keskkonnamuutujatena:

- `OPENAI_API_KEY` – GPT
- `ANTHROPIC_API_KEY` – Claude
- `GOOGLE_API_KEY` – Gemini

Näiteks macOS-i või Linuxi terminalis:

```bash
export OPENAI_API_KEY="sinu_api_võti"
export ANTHROPIC_API_KEY="sinu_api_võti"
export GOOGLE_API_KEY="sinu_api_võti"
```

Windowsi PowerShellis:

```powershell
$env:OPENAI_API_KEY = "sinu_api_võti"
$env:ANTHROPIC_API_KEY = "sinu_api_võti"
$env:GOOGLE_API_KEY = "sinu_api_võti"
```

Asenda näidisväärtused oma võtmetega. API-võtit ei ole vaja nendele mudelitele, mida sa ei kasuta. Ära salvesta API-võtmeid skripti ega avalikku repositooriumi.

Seaded on kirjeldatud Pythoni katsefaili alguses. Vaikimisi on valitud kõik kolm mudelit, mõlemad listid ja kõik kolm katsetingimust. Iga mudeli, listi ja katsetingimuse kombinatsiooni kohta tehakse viis katset.

- `MODELS`: vali mudelid, määrates vastava mudeli välja `enabled` väärtuseks `True` või `False`.
- `LISTS_TO_RUN`: vali `["A"]`, `["B"]` või `["A", "B"]`.
- `N_RUNS_PER_CELL = 5`: katsekordade arv. 
- `CONDITIONS_TO_RUN`: jäta loendisse ainult soovitud katsetingimuste tähised (vt tabelit).
- `CSV_SEPARATOR = ";"`: vaikimisi semikoolon.

| Katsetingimuse tähis | GPT-5.5 | Claude Opus 4.6 | Gemini 3.1 Pro Preview | Temperatuur |
|---|---|---|---|---|
| `reasoningoff_temp0` | `none` | `disabled` | `low` | 0,0 |
| `reasoningoff_tempdefault` | `none` | `disabled` | `low` | API vaikeväärtus |
| `reasoningon_tempdefault` | `xhigh` | `adaptive`, `max` | `high` | API vaikeväärtus |

Failinimedes kasutatakse analüüsi lihtsustamiseks kõigi mudelite puhul samu tähiseid. Gemini puhul tähendab `reasoningoff` tegelikult madalat arutlemistaset (`low`), mitte arutlemise väljalülitamist; `reasoningon` tähendab kõrget taset (`high`). Tegelikud mudelipõhised arutlemisseaded salvestatakse CSV-failide väljale `extra_params`.

API vaikeväärtus tähendab, et päringule ei lisata temperatuuri parameetrit, mitte et kõigile mudelitele määratakse üks ja sama arvuline temperatuur. GPT ja Claude'i väljundtokenite ülempiir on 8000, Gemini puhul 8192. Põhjenduste lubatud pikkus on GPT ja Claude'i puhul 30 sõna ja Gemini puhul 15 sõna nii lause- kui ka preskriptiivsushinnangute katses. Skript kohandab Gemini viipasid automaatselt ning kärbib vajaduse korral liiga pikki põhjendusi.


Kuva esmalt kavandatavate API-päringute arv:

```bash
python estonian_llm_acceptability.py
```

See käsk ei tee tegelikke API-päringuid. Kaasasolevate sisendfailide puhul on kummaski loendis 82 lauset (sh kaks harjutuslauset) ja preskriptiivsusküsimustikus üheksa väidet. Vaikeseadetega on 90 mudeli, listi, katsetingimuse ja korduse kombinatsiooni ning kokku kavandatakse 8190 päringut: 7380 lausehinnangut ja 810 väitehinnangut.

Katse käivitamiseks lisa käsurea argument `--run`:

```bash
python estonian_llm_acceptability.py --run
```

Katse käigus tehakse tegelikke API-päringuid, millega võivad kaasneda kulud. Mudelite katsed toimuvad järjestikku. Iga lause ja väide saadetakse eraldi API-päringus. Harjutuslaused esitatakse alati esimesena, katselausete järjekord juhuslikustatakse algse deterministliku seemne (`seed`) funktsiooni abil. Sama mudeli, listi ja korduse puhul on kahes vaikeväärtusega temperatuuri tingimuses seeme ja lausete esitamise järjekord samad. Üheksat preskriptiivsusväidet hinnatakse eraldi iga mudeli, listi, katsetingimuse ja korduse kombinatsiooni puhul.

**Olemasolevaid tulemusi ei kirjutata üle.** Kui mõni kavandatav väljundfail on juba olemas, peatatakse käivitus enne API-päringuid. Uue katse jaoks varunda või teisalda varasemad väljundfailid või määra skriptis teine `OUTPUT_DIR`.

### 2.2 Väljundfailid

Iga teenusepakkuja tulemused salvestatakse ainult ühte kausta. Näiteks:

```text
LLM_valjund/
    Anthropic_Claude/
        reasoningoff_temp0_run1_A_sentence_ratings.csv
        reasoningoff_temp0_run1_A_prescriptivism_ratings.csv
        reasoningoff_temp0_run1_B_sentence_ratings.csv
        reasoningoff_temp0_run1_B_prescriptivism_ratings.csv
        reasoningoff_temp0_run2_A_sentence_ratings.csv
        ...
        reasoningoff_tempdefault_run1_A_sentence_ratings.csv
        ...
        reasoningon_tempdefault_run1_A_sentence_ratings.csv
        ...
    Google_Gemini/
        reasoningoff_temp0_run1_A_sentence_ratings.csv
        ...
    OpenAI_GPT/
        reasoningoff_temp0_run1_A_sentence_ratings.csv
        ...
```

Failinime kuju on `<katsetingimus>_run<kordus>_<loend>_<ülesanne>.csv`. Katsetingimus sisaldab arutlemise ja temperatuuri tähist. Näiteks `reasoningoff_temp0_run2_A_sentence_ratings.csv` sisaldab loendi A lausehinnanguid teise katsekorra puhul, mil arutlemine on väljas (Gemini puhul madal) ja temperatuur on 0.

Täielikult õnnestunud vaikeseadetega katse annab kokku 180 CSV-faili (60 iga mudeli kohta):

| Faili liik | Ridade arv ühes failis | Faile kõigi kolme mudeli kohta |
|---|---:|---:|
| `*_sentence_ratings.csv` | 82 (sh 2 harjutuslauset) | 90 |
| `*_prescriptivism_ratings.csv` | 9 | 90 |

CSV-failid on UTF-8 kodeeringus. Andmeväljad:

- Katse tunnused: `provider`, `model`, `list_label`, `temperature_label`, `temperature`, `run_index`, `seed`, `extra_params`, `task`, `timestamp_utc`.
- Lausete andmed: `item_id`, `phase`, `is_practice`, `presentation_order`, `stimulus_text`.
- Väidete andmed: `claim_id`, `presentation_order`, `claim_text`.
- Tulemused: `rating` (1–7), `explanation` (kuni 30/15 sõna), `confidence` (0–10), `api_attempts`, `error`.

Väli `temperature` saab API vaikeväärtuse korral väärtuse `NA`. Ebaõnnestunud päringu korral jäetakse hinnangu, põhjenduse ja kindlushinnangu lahtrid tühjaks ning salvestatakse veateade. API kvoodipiirang võib mudeli katse varem katkestada, mistõttu võib mõni fail olla lühem või jääda loomata. Failid salvestatakse pärast iga loendi ja katsetingimuse katsekorda.

### 2.3 Alternatiiv: katse käivitamine Google Colabis

Ava uus Colabi märkmik ja laadi ZIP-fail failide paneelile üles. Käivita järgmised käsud koodilahtris:

```python
!unzip -q estonian_llm_acceptability.zip -d experiment
%cd experiment
%pip -q install openai anthropic google-genai pandas
```

Colabi **Secrets**-paneelil (võtmeikoon) lisa vajalikud API-võtmed (vt jaotis 2.1) ja luba märkmikule juurdepääs. Seejärel impordi skript. Soovi korral muuda seadeid samas lahtris, näiteks ainult GPT ja loendi A kasutamiseks:

```python
import estonian_llm_acceptability as exp

for model in exp.MODELS:
    model["enabled"] = model["provider"] == "openai"

exp.LISTS_TO_RUN = ["A"]
exp.N_RUNS_PER_CELL = 1
exp.CONDITIONS_TO_RUN = ["reasoningoff_temp0"]
```

Kuva esmalt eelvaade, käivitades eraldi lahtris:

```python
exp.preview_experiment_size()
```

Pärast mahu kontrollimist käivita järgmises lahtris tegelik katse:

```python
exp.main()
```

Tulemuste kausta saab Colabist ZIP-failina alla laadida:

```python
exp.download_results()
```

### 2.4 Teenusepakkujate dokumentatsioon

- [OpenAI arutlemisseaded](https://developers.openai.com/api/docs/guides/reasoning?api-mode=responses)
- [Claude'i arutlemisseaded](https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration)
- [Gemini arutlemisseaded](https://ai.google.dev/gemini-api/docs/thinking)
