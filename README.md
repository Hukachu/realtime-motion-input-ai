# Prepoznavanje pokreta kamerom

Kamera prati položaj tijela, a neuronska mreža istovremeno prepoznaje trčanje u mjestu, skok i čučanj. Položaj kukova određuje traku. Windows aplikacija prikazuje skelet, vjerovatnoće pokreta i komande koje je kontroler potvrdio.

## Pokretanje na Windowsu

Ako već imate `MotionLab.exe`, pokrenite ga na Windowsu x64 s instaliranim WebView2 Runtimeom. Uključite kameru, odmaknite se dok se vidi cijelo tijelo i mirujte dvije sekunde nakon odbrojavanja.

Za izgradnju iz izvornog koda pratite [upute za Windows](desktop/README.md). Izvršna datoteka, težine mreža i snimci čuvaju se odvojeno.

## Treniranje vlastitog modela

Koristite Python 3.11 ili 3.12 i izvršavajte komande iz korijena projekta.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[pose,dev]"
python -m pytest -q
```

Testovi stvaraju privremene podatke. Ako je dostupan Node.js 22, provjeravaju i da li Windows kontroler može koristiti izvezeni model.

| Zadatak | Upute |
| --- | --- |
| Snimiti vođene vježbe | [Snimač](guided-recorder/README.md) |
| Izdvojiti poze i pripremiti oznake | [Obrada podataka](motion/README.md) |
| Generisati dodatne primjere u Blenderu | [Sintetički pokreti](synthetic/README.md) |
| Trenirati i uporediti modele | [Iteracije modela](iterations/README.md) |
| Povezati model s kamerom i kontrolerom | [Windows sučelje](desktop/ui/README.md) |

Za vlastite podatke koristite `local/`. Zadržite podjelu po osobama i izvorima. Testni dio otvorite tek nakon zaključavanja modela i postavki.
