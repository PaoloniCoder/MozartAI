# Set di test M5-1

Tre spartiti, cinque condizioni ciascuno (15 foto): `luce-buona`, `poca-luce`,
`ombra`, `storta`, `lontano`.

- `kass-theme`: "Kass's Theme", un rigo, Do maggiore, 3/4.
- `valzer`: Valzer dalla "Jazz Suite n.1" (violino 1), due righi, Fa maggiore, 3/4.
- `computer-song`: "Computer Song" (secondo), un rigo in chiave di violino,
  Do maggiore, 4/4. Sono trascritte solo le prime due battute e solo la nota
  superiore degli accordi, perché il formato semantic di PrIMuS è monofonico.

Le foto originali sono su Drive in `MozartAI/test_foto_originali/`.
Le immagini in `foto/` sono ritagli dei righi trascritti, ridimensionati a
2000 pixel di larghezza; le condizioni diverse dalla luce buona sono derivate
digitalmente dalla stessa foto (oscuramento, gradiente d'ombra, rotazione di
7 gradi, riduzione a metà dimensione con margine), non scatti indipendenti.

## Baseline (modello M1, `checkpoints_v2/best.pt`)

SER totale 0.815 (SER intestazione 1.033, SER note 0.807), nessun rigo
perfetto, un rigo non trovato (`computer-song_lontano.jpg`).
Dettaglio per foto in `m5_baseline.csv` su Drive (`MozartAI/m5_baseline.csv`)
e nel notebook `notebooks/m5_test_set.ipynb`.

Per M5-2 usare `valuta_set` con il nuovo modello sullo stesso `test_set`:
solo così il confronto è onesto.

## Limiti

- Solo 3 spartiti e 15 foto derivate da 3 scatti: numeri indicativi, non statistica.
- Le condizioni sono simulate digitalmente, non fotografate davvero.
- Trascrizioni fatte a mano: possono contenere errori (il controllo delle
  battute di `controlla_set` ne intercetta una parte e non segnala problemi).
- `computer-song` è ridotto alla nota superiore degli accordi.
