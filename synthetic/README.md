# Sintetički pokreti u Blenderu

`recovery` prikazuje ustajanje iz čučnja i skokove tokom 22 sekunde. Od početka ustajanja oznaka dodatne radnje je `none` dok osoba ne skoči. `mixed` traje 32 sekunde i sadrži mirovanje, trčanje, skok i čučnjeve. Oba programa koriste po dva trening lika.

Iz korijena repozitorija pokrenite Blender 4.3 u novom pozadinskom procesu. Za drugu sekvencu promijenite vrijednost varijable u `mixed`.

```powershell
$sequence = "recovery"
python -m synthetic.prepare $sequence
blender --background --factory-startup --python-exit-code 1 --python synthetic/render.py -- $sequence --style 0
blender --background --factory-startup --python-exit-code 1 --python synthetic/render.py -- $sequence --style 1
python -m synthetic.extract local/pose_landmarker_lite.task $sequence
```

Dodajte `--samples` za šest probnih kadrova po liku ili `--resume` za nastavak renderovanja. Za izdvajanje poza potrebni su svi kadrovi.

`kinematics.py` računa položaje tijela. Renderovane kadrove spajamo u video da MediaPipe procjenjuje zglobove istim postupkom kao kod snimaka kamerom. Manifest nastaje u `synthetic/data/<sekvenca>/manifest.json`. Sintetičke snimke koristite samo u treningu.
