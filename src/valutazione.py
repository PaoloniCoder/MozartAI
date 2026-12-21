"""Valutazione del modello su foto vere: set di test con risposte scritte a mano e calcolo del SER.

Il set di test è una cartella con:
    foto/            le foto (jpg o png)
    foto.csv         una riga per foto:   file,spartito,condizione
    risposte.txt     una riga per rigo:   spartito | numero del rigo | simboli separati da spazi

Uso:
    problemi = controlla_set('test_set', 'vocab.json')       # prima: cerca errori di battitura
    righe = valuta_set('test_set', (rete, id2tok))           # poi: misura il modello
    stampa_riassunto(righe)
"""
import csv
import json
import os
from collections import defaultdict

INTESTAZIONE = ('clef', 'keySignature', 'timeSignature')       # chiave, armatura, tempo


# ---------------------------------------------------------------- SER
def distanza_edit(a, b):
    """Numero minimo di inserimenti, cancellazioni e sostituzioni per trasformare a in b."""
    prec = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        corr = [i]
        for j, y in enumerate(b, 1):
            corr.append(min(prec[j] + 1, corr[j - 1] + 1, prec[j - 1] + (x != y)))
        prec = corr
    return prec[-1]


def ser(riferimento, predetto):
    """(errori, lunghezza del riferimento). SER = errori / lunghezza. Con più righi si sommano prima i numeri."""
    return distanza_edit(riferimento, predetto), len(riferimento)


def _famiglia(simbolo):
    return simbolo.split('-')[0]


# ---------------------------------------------------------------- lettura del set
def carica_risposte(percorso):
    """risposte.txt -> {spartito: {numero rigo (da 1): [simboli]}}"""
    risposte = {}
    with open(percorso, encoding='utf-8-sig') as f:
        for numero, riga in enumerate(f, 1):
            riga = riga.strip()
            if not riga or riga.startswith('#'):
                continue
            parti = [p.strip() for p in riga.split('|')]
            if len(parti) != 3 or not parti[1].isdigit():
                raise ValueError(f"risposte.txt, riga {numero}: il formato è  spartito | numero del rigo | simboli")
            risposte.setdefault(parti[0], {})[int(parti[1])] = parti[2].split()
    return risposte


def carica_test_set(cartella):
    """Unisce foto.csv e risposte.txt: lista di dizionari file, spartito, condizione, righi {numero: simboli}."""
    risposte = carica_risposte(os.path.join(cartella, 'risposte.txt'))
    percorso_csv = os.path.join(cartella, 'foto.csv')
    with open(percorso_csv, encoding='utf-8-sig', newline='') as f:
        prima = f.readline()
        f.seek(0)
        lettore = csv.DictReader(f, delimiter=';' if ';' in prima else ',')      # Excel italiano usa il punto e virgola
        voci = []
        for r in lettore:
            r = {k.strip(): (v or '').strip() for k, v in r.items() if k}
            nome = r.get('file', '')
            if not nome:
                continue
            percorso = nome if os.path.isabs(nome) else os.path.join(cartella, 'foto', nome)
            voci.append(dict(file=percorso, nome=nome, spartito=r.get('spartito', ''),
                             condizione=r.get('condizione', ''), righi=risposte.get(r.get('spartito', ''), {})))
    return voci


# ---------------------------------------------------------------- controlli sulle risposte scritte a mano
def controlla_battute(simboli):
    """Somma le durate di ogni battuta: se non torna con il tempo in chiave, c'è quasi sicuramente un errore di battitura."""
    from midi_convert import analizza_token, durata_in_battiti
    problemi, battiti_misura, corrente, extra, numero = [], 4.0, 0.0, 0.0, 1
    for t in simboli:
        info = analizza_token(t)
        tipo = info['tipo']
        if tipo == 'timeSignature':
            battiti_misura = info['num'] * 4.0 / info['den']
        elif tipo in ('note', 'rest'):
            corrente += durata_in_battiti(info['durata'], info['punti'])
        elif tipo == 'multirest':                      # N misure di pausa scritte come un solo simbolo
            corrente += info['misure'] * battiti_misura
            extra += (info['misure'] - 1) * battiti_misura
        elif tipo == 'barline':
            attesi = battiti_misura + extra
            if corrente > 1e-9 and abs(corrente - attesi) > 1e-6:
                problemi.append(f"battuta {numero}: {corrente:g} battiti invece di {attesi:g}")
            numero += 1
            corrente, extra = 0.0, 0.0
    attesi = battiti_misura + extra
    if corrente > 1e-9 and abs(corrente - attesi) > 1e-6:
        problemi.append(f"battuta {numero} (l'ultima): {corrente:g} battiti invece di {attesi:g}")
    return problemi


def controlla_set(cartella, vocab=None, stampa=True):
    """Cerca errori nel set: file mancanti, simboli che non esistono nel vocabolario, battute che non tornano."""
    problemi = []
    try:
        test = carica_test_set(cartella)
    except Exception as e:
        return [f"Non riesco a leggere il set: {e}"]
    if isinstance(vocab, str):
        vocab = set(json.load(open(vocab, encoding='utf-8')))
    elif vocab is not None:
        vocab = set(vocab)
    visti = set()
    for v in test:
        if not os.path.exists(v['file']):
            problemi.append(f"Foto mancante: {v['nome']}")
        if not v['righi']:
            problemi.append(f"{v['nome']}: nessuna risposta per lo spartito '{v['spartito']}' in risposte.txt")
        if v['spartito'] in visti:
            continue
        visti.add(v['spartito'])
        for numero, simboli in sorted(v['righi'].items()):
            if vocab is not None:
                ignoti = sorted({t for t in simboli if t not in vocab})
                if ignoti:
                    problemi.append(f"{v['spartito']} rigo {numero}: simboli che non esistono in PrIMuS: {ignoti}")
            for p in controlla_battute(simboli):
                problemi.append(f"{v['spartito']} rigo {numero}: {p} (se è un levare iniziale va bene)")
    if stampa:
        print(f"{len(test)} foto, {len(visti)} spartiti controllati.")
        print("\n".join("- " + p for p in problemi) if problemi else "Nessun problema trovato.")
    return problemi


# ---------------------------------------------------------------- valutazione
def valuta_set(cartella, modello, device='cpu', opzioni_righi=None, trasforma_rigo=None):
    """Esegue preprocessing e modello su ogni foto e confronta con le risposte. Restituisce una riga per rigo trascritto.

    opzioni_righi: parametri extra per foto_a_righi (es. dict(margine=3.0, binarizza_args=dict(blur=7))).
    trasforma_rigo: funzione applicata a ogni rigo ritagliato prima del modello (es. una leggera sfocatura).
    modello: (rete, id2tok), per esempio da model.carica_modello. Il rigo n della risposta si confronta con
    l'n-esimo rigo (dall'alto) trovato nella foto; se la foto ne ha meno, quel rigo conta come tutto sbagliato.
    """
    from model import riconosci_righi
    from preprocessing import foto_a_righi
    rete, id2tok = modello
    righe = []
    for voce in carica_test_set(cartella):
        errore_foto = ''
        try:
            righi = foto_a_righi(voce['file'], **(opzioni_righi or {}))
            da_leggere = [trasforma_rigo(r) for r in righi] if trasforma_rigo else righi
            predetti = riconosci_righi(da_leggere, rete, id2tok, device) if righi else []
        except Exception as e:
            righi, predetti, errore_foto = [], [], str(e)
        for numero, rif in sorted(voce['righi'].items()):
            trovato = numero - 1 < len(predetti)
            pred = predetti[numero - 1] if trovato else []
            err, n = ser(rif, pred)
            rif_int = [t for t in rif if _famiglia(t) in INTESTAZIONE]
            pre_int = [t for t in pred if _famiglia(t) in INTESTAZIONE]
            rif_mus = [t for t in rif if _famiglia(t) not in INTESTAZIONE]
            pre_mus = [t for t in pred if _famiglia(t) not in INTESTAZIONE]
            err_int, n_int = ser(rif_int, pre_int)
            err_mus, n_mus = ser(rif_mus, pre_mus)
            righe.append(dict(file=voce['nome'], spartito=voce['spartito'], condizione=voce['condizione'],
                              rigo=numero, trovato=trovato, righi_nella_foto=len(righi),
                              n_rif=n, errori=err, n_int=n_int, err_int=err_int, n_mus=n_mus, err_mus=err_mus,
                              perfetto=(err == 0), predetto=' '.join(pred), errore=errore_foto))
    return righe


def riassumi(righe, per=None):
    """SER aggregato. per=None: totale; per='condizione' o 'spartito': un risultato per gruppo.

    Il SER è (somma degli errori) / (somma dei simboli giusti), non la media dei SER dei singoli righi.
    """
    gruppi = defaultdict(list)
    for r in righe:
        gruppi[r[per] if per else 'TOTALE'].append(r)
    out = []
    for nome, g in gruppi.items():
        n, n_i, n_m = (sum(r[k] for r in g) for k in ('n_rif', 'n_int', 'n_mus'))
        out.append(dict(gruppo=nome, righi=len(g),
                        ser=sum(r['errori'] for r in g) / max(n, 1),
                        ser_intestazione=sum(r['err_int'] for r in g) / max(n_i, 1),
                        ser_note=sum(r['err_mus'] for r in g) / max(n_m, 1),
                        righi_perfetti=sum(r['perfetto'] for r in g),
                        righi_non_trovati=sum(not r['trovato'] for r in g)))
    return sorted(out, key=lambda x: str(x['gruppo']))


def stampa_riassunto(righe):
    for titolo, per in (("TOTALE", None), ("PER CONDIZIONE", 'condizione'), ("PER SPARTITO", 'spartito')):
        print(f"\n{titolo}")
        print(f"{'gruppo':20s} {'righi':>5s} {'SER':>7s} {'SER intest.':>12s} {'SER note':>9s} {'perfetti':>9s} {'non trovati':>12s}")
        for r in riassumi(righe, per):
            print(f"{str(r['gruppo']):20s} {r['righi']:5d} {r['ser']:7.3f} {r['ser_intestazione']:12.3f} "
                  f"{r['ser_note']:9.3f} {r['righi_perfetti']:9d} {r['righi_non_trovati']:12d}")


def confronta_configurazioni(cartella, modello, configurazioni, device='cpu'):
    """Prova più impostazioni sullo stesso set. configurazioni: {nome: dict(opzioni_righi=..., trasforma_rigo=...)}.

    Restituisce una lista di dizionari (nome, ser, ser_intestazione, ser_note, righi_perfetti, non_trovati),
    ordinata dal SER migliore al peggiore.
    """
    risultati = []
    for nome, opz in configurazioni.items():
        righe = valuta_set(cartella, modello, device, **opz)
        t = riassumi(righe)[0]
        risultati.append(dict(nome=nome, ser=t['ser'], ser_intestazione=t['ser_intestazione'], ser_note=t['ser_note'],
                              righi_perfetti=t['righi_perfetti'], non_trovati=t['righi_non_trovati']))
    return sorted(risultati, key=lambda r: r['ser'])
