# Obrada pokreta

Za izdvajanje poza preuzmite [MediaPipe Pose Landmarker Lite](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task) u `local/`. Iz korijena projekta pokrenite sljedeću komandu za svaki video.

```powershell
python -m motion.extract local/video.webm local/pose_landmarker_lite.task local/pose.npz
```

Provjerite vremenske oznake u metapodacima. Za svaki uzorak na 30 Hz koristi se posljednji dostupan kadar. Prozor od 16 uzoraka mora početi nakon kalibracije, imati najmanje 13 ispravnih uzoraka i ispravan posljednji uzorak.

## Snimci i oznake

Smjestite manifest u `local/manifest.json`. JSON objekat ima polja `sample_hz` (30),
`learn_lateral` (false) i `records` (lista snimaka). Putanje su relativne prema manifestu.

| Polje snimka | Vrijednost |
| --- | --- |
| `id` | Jedinstvena oznaka od slova A–Z, a–z, cifara, crtice ili donje crte |
| `subject` | Stalan pseudonim osobe kroz sve snimke |
| `source_group` | Zajednička oznaka izvornog snimka i svih njegovih izvedenica |
| `source`, `rights_note` | Izvor i uslovi korištenja |
| `split` | `train`, `val` ili `test` |
| `pose_path` | NPZ iz komande `motion.extract` |
| `annotations_path` | JSON lista pregledanih intervala |
| `calibration_end` | Kraj početnog mirovanja u sekundama od početka snimka |

Svaki interval ima `start` i `end` u sekundama. Početak pripada intervalu, kraj je
isključen. Poredajte intervale bez preklapanja. Polje `locomotion` prima `idle` ili
`run`, a `maneuver` prima `none`, `jump` ili `crouch`. Za nepoznatu oznaku upišite
`null`. Vrijednost `none` znači da je potvrđeno odsustvo dodatnog pokreta.

Za svaki skup koristite jedan cjelovit manifest. Za početni trening trebaju podjele za učenje i validaciju. Za ansamble se koristi pet trening osoba s po jednim snimkom. Ista osoba ili izvorna grupa mora ostati u istoj podjeli. Sačuvajte izvorne oznake i pregledane oznake u odvojenim manifestima s istim identifikatorima.

`features.py` priprema obilježja položaja i pokreta. `augment.py` preslikava i pomjera poze prije izdvajanja obilježja. `dynamic.py` prilagođava skalu bez gledanja budućih kadrova. Za redoslijed treninga i evaluacije pogledajte [iteracije](../iterations/README.md).
