# Anotacije pokreta

Svaki JSON fajl odgovara jednom snimku. Prvih pet fajlova s prefiksom `train_` pripada treningu, a tri s prefiksom `val_` validaciji. Brojevi označavaju snimke, a ne osobe.

Polja `start` i `end` označavaju vrijeme u sekundama od početka snimka. Početak pripada intervalu, a kraj je isključen. Polje `locomotion` opisuje mirovanje ili trčanje, `maneuver` dodatnu radnju, a `lane` traku. Vrijednost `null` označava nepoznatu oznaku, dok `none` označava odsustvo dodatne radnje.

Snimci i veza s izvornim imenima fajlova ostaju privatni.
