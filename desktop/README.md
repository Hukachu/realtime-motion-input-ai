# Analiza pokreta za Windows

Za izgradnju koristite Windows x64, .NET 8 SDK ili noviji i Microsoft Edge WebView2 Runtime. Pri prvoj izgradnji NuGet preuzima zavisnosti. Komande pokrenite iz korijena repozitorija.

## Izgradnja iz lokalne arhive

```powershell
.\desktop\build.ps1 -Archive .\local\Analiza-pokreta-desktop.zip
.\desktop\dist\MotionLab.exe
```

Skripta izdvaja samo potrebne resurse u `local/`. Za naredne izgradnje koristite `.\desktop\build.ps1` bez arhive. Opcija `-Assets` prima putanju do drugog direktorija s resursima.

## Vlastiti model

Za novi komplet resursa smjestite sljedeće datoteke u isti direktorij.

- `model.json` iz [dinamičkog ansambla](../iterations/README.md)
- [Pose Landmarker Lite](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task) pod imenom `pose_landmarker_lite.task`
- `vision_bundle.mjs` i obje verzije `vision_wasm_internal` i `vision_wasm_nosimd_internal` sa sufiksima `.js` i `.wasm` iz paketa `@mediapipe/tasks-vision` 0.10.14

Skripta ugrađuje resurse u izvršnu datoteku i provjerava lokalne putanje bez pokretanja kamere. Za testiranje predikcija i kontrolera koristite Node.js 22 i `node desktop/test.mjs local/model.json`.

Kamera radi lokalno u WebView2. Ponovite kalibraciju nakon promjene korisnika ili položaja kamere. Pri distribuciji zadržite [licencu i obavijesti](LICENSE.txt).
