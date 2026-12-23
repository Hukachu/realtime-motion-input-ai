# Iteracije modela

Za svaku fazu koristite novi izlazni direktorij. Pripremite [manifeste](../motion/README.md) i [sintetičke primjere](../synthetic/README.md) samo za faze koje pokrećete. Svaka faza trenira mreže od početka.

## 1. Početni TCN na javnim snimcima

Za [QEVD](https://www.qualcomm.com/developer/software/qevd-dataset) koristite pripremljene isječke s oznakama učesnika. Svi isječci iste osobe ostaju u istoj podjeli.

```powershell
python -m iterations.baseline qevd local/qevd.json local/public
```

## 2. TCN i GRU na vlastitim snimcima

Obje mreže koriste iste osobe i prozore. Za trčanje se koriste relativna obilježja nogu. Trening traje najviše 50 epoha i zaustavlja se nakon osam epoha bez poboljšanja validacijskog gubitka. Svaka mreža dobija svoj `best.pt` i `history.json`.

```powershell
python -m iterations.baseline guided local/guided.json local/guided
python -m motion.evaluate local/public/tcn/best.pt local/guided.json local/public-val.json --split val
python -m motion.evaluate local/guided/tcn/best.pt local/guided.json local/tcn-val.json --split val
python -m motion.evaluate local/guided/gru/best.pt local/guided.json local/gru-val.json --split val
```

## 3. Ustajanje iz čučnja i skok

Uz pregledane oznake dodajte primjere u kojima kukovi rastu dok stopala ostaju na tlu. Usporedite prvu i petu epohu za obje arhitekture i oba sjemena (42 i 43). Za raniji ansambl trenirajte tri TCN mreže na istim vrstama pokreta bez preslikavanja i bočnog pomaka.

```powershell
$recovery = "synthetic/data/recovery/manifest.json"
python -m iterations.recovery local/reviewed.json $recovery local/comparison
python -m motion.prepare local/reviewed.json $recovery local/earlier --recovery
python -m iterations.ensemble recovery local/earlier local/recovery
```

## 4. Augmentacija i kalibracija

Statička kalibracija koristi početnu mjeru trupa. Dinamička prati i širinu ramena i kukova. Medijan tri omjera ograničava se na 0,75–1,30. Nova procjena dobija težinu 0,05, a prethodna 0,95.

```powershell
python -m motion.prepare local/reviewed.json synthetic/data/mixed/manifest.json local/cache
python -m iterations.ensemble static local/cache local/static
python -m iterations.ensemble dynamic local/cache local/dynamic
python -m motion.ensemble local/dynamic/ensemble.pt local/model.json
```

Uz vjerovatnoću 0,4 model koristi preslikani ili horizontalno pomjereni prozor ako ima odgovarajuću oznaku. Svakoj grupi od 64 stvarna prozora dodaje se 16 sintetičkih. Ansambl koristi dvije epohe, AdamW sa stopom učenja 0,001, dropout 0,1 i sjemena 42, 43 i 44. Izlazi tri mreže usrednjavaju se prije softmaxa.

## Evaluacija

Za usporedbu ansambala koristite isti manifest i iste validacijske osobe. Zamijenite `static` sa `dynamic` za ponavljanje unakrsne validacije s dinamičkom kalibracijom.

```powershell
python -m motion.evaluate local/static/ensemble.pt local/reviewed.json local/static-val.json --split val
python -m iterations.ensemble static local/cache local/folds --cross-validate
python -m motion.evaluate stress local/cache/static local/folds local/paired
```

Svaki preklop izdvaja jednu od pet osoba iz treninga. Izvještaj `metrics.json` daje matrice zabune, F1 po klasama, propuštene i lažne događaje te odstupanje početka pokreta. Događaji iste klase uparuju se jedan prema jedan po najvećem preklapanju.

U `paired.json` provjerite pokrivenost i promjenu ocjene Q na istim vremenskim prozorima pri promjeni udaljenosti, bočnom pomaku, zaklanjanju i gubitku kadrova. Q kombinuje makro F1 kretanja (20%) i dodatnih pokreta (30%) s F1 za događaje skoka (30%) i čučnja (20%). Svaka osoba ima jednaku težinu.
