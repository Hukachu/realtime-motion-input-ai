# Vođeno snimanje

Pokrenite iz korijena projekta i otvorite [snimač](http://127.0.0.1:8080).

```powershell
python -m http.server 8080 --bind 127.0.0.1 --directory guided-recorder
```

Odaberite trajanje, uključite pregled kamere i provjerite da se vide glava i stopala. Nakon pristanka pokrenite snimanje. Snimanje je bez zvuka i može se zaustaviti u svakom trenutku.

Prije zatvaranja stranice preuzmite video i vremena uputa. Provjerite kada je osoba stvarno izvela svaki pokret i pripremite [intervale aktivnosti](../motion/README.md).
