# Kamera i kontroler

`index.html`, `lab.css` i `lab.mjs` prikazuju kameru, skelet i izlaze mreže. Aplikacija učitava resurse kroz lokalni server iz `Program.cs`.

1. `motion.mjs` čita kadrove kamere i izdvaja položaje zglobova pomoću MediaPipea.
2. `predictor.mjs` kalibriše tijelo, prilagođava skalu i obrađuje posljednjih 16 uzoraka. Prekid praćenja prazni vremenski prozor.
3. `controller.mjs` prati sredinu kukova i potvrđuje uzastopne predikcije. Windows postavke traže dva kadra za skok, tri za trčanje i sedam za čučanj. Bočni korak privremeno blokira skok.

Za provjeru kašnjenja uporedite prikaz trenutne predikcije i potvrđene komande. Vrijeme izvršavanja mreže pokriva samo dio ukupnog odziva.
