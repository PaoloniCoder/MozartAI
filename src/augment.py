"""Data augmentation: fa somigliare le immagini pulite di PrIMuS alle foto reali.

L'idea: in PrIMuS i righi sono nitidi, con sfondo bianco e bordi sfumati. Dalle foto, invece, la pipeline (M2)
produce righi in bianco e nero puro, con righe a volte sottili o spezzate. Il modello va quindi addestrato a vedere
anche immagini così: qui si rovina l'immagine come farebbe una foto e poi si applica la stessa binarizzazione
della pipeline (soglia adattiva + eliminazione dei frammenti piccoli).

    img2 = aumenta(img, rng)        # img: uint8 in scala di grigi, sfondo chiaro; restituisce uint8
"""
import cv2
import numpy as np


def _dispari(n, minimo=3):
    n = int(round(n))
    n += (n % 2 == 0)
    return max(minimo, n)


def _campo_luce(h, w, rng, forza):
    """Mappa di illuminazione 0.2-1: sfumatura lineare e, a volte, una macchia d'ombra (mano, telefono)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = rng.uniform(0, 2 * np.pi)
    grad = (np.cos(a) * (xx - w / 2) + np.sin(a) * (yy - h / 2)) / max(h, w)
    luce = 1.0 - forza * (0.5 + grad)
    if rng.random() < 0.5:
        cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
        sx, sy = rng.uniform(0.08, 0.3) * w, rng.uniform(0.3, 0.9) * h
        luce -= forza * rng.uniform(0.3, 0.9) * np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    return np.clip(luce, 0.2, 1.0)


def aumenta(img, rng=None, p_binaria=0.7, intensita=1.0):
    """Immagine di un rigo (uint8 grigio, sfondo chiaro) -> versione "da foto" (uint8).

    p_binaria: probabilità di applicare anche la binarizzazione della pipeline (il resto resta in grigi).
    intensita: 0-1.5, moltiplica la forza dei disturbi.
    """
    rng = rng if rng is not None else np.random.default_rng()
    img = img.astype(np.float32)
    h, w = img.shape
    s = h / 8.0                                    # distanza tra le righe: in PrIMuS il rigo è alto circa 8 s

    # 1) spessore dei segni (font e stampanti diverse): erode = inchiostro più spesso, dilate = più sottile
    r = rng.random()
    if r < 0.25 * intensita:
        img = cv2.erode(img, np.ones((3, 3), np.uint8))
    elif r < 0.40 * intensita:
        img = cv2.dilate(img, np.ones((2, 2), np.uint8))

    # 2) geometria: piccola rotazione, prospettiva e variazione delle proporzioni
    ang = float(np.clip(rng.normal(0, 1.3 * intensita), -4, 4))
    th = np.deg2rad(ang)
    c = np.float32([w / 2, h / 2])
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], np.float32)
    dst = (src - c) @ R.T + c
    dst += rng.uniform(-0.012, 0.012, dst.shape).astype(np.float32) * np.float32([w, h]) * intensita
    dst[:, 0] = (dst[:, 0] - w / 2) * rng.uniform(0.93, 1.07) + w / 2
    img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst.astype(np.float32)), (w, h),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    # 3) risoluzione bassa (foto da lontano): rimpicciolisco e riporto alla dimensione di prima
    if rng.random() < 0.5 * intensita:
        f = rng.uniform(0.45, 0.9)
        img = cv2.resize(cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (w, h),
                         interpolation=cv2.INTER_LINEAR)

    # 4) livelli di carta e inchiostro (poca luce = carta più scura) e luce non uniforme
    carta = rng.uniform(255 - 105 * intensita, 255)
    inchiostro = rng.uniform(0, 70 * intensita)
    img = inchiostro + (carta - inchiostro) * img / 255.0
    if rng.random() < 0.7 * intensita:
        img *= _campo_luce(h, w, rng, rng.uniform(0.15, 0.7))

    # 5) sfocatura
    if rng.random() < 0.6 * intensita:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 2.0) * (s / 20.0))

    # 6) rumore e compressione JPEG
    img += rng.normal(0, rng.uniform(0, 8) * intensita, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.5 * intensita:
        ok, enc = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 90))])
        if ok:
            img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)

    # 7) stessa binarizzazione della pipeline (soglia adattiva e frammenti piccoli tolti)
    if rng.random() < p_binaria:
        k = _dispari(0.25 * s)
        g = cv2.GaussianBlur(img, (k, k), 0)
        block = _dispari(rng.uniform(2.0, 2.9) * s, 15)
        b = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block,
                                  int(rng.uniform(14, 26)))
        inch = (b == 0).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(inch, connectivity=8)
        scala = (s / 22.0) ** 2
        area, lw, lh = st[:, cv2.CC_STAT_AREA], st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]
        quasi_quadrato = (lw >= 5 * s / 22) & (lw <= 18 * s / 22) & (lh >= 5 * s / 22) & (lh <= 18 * s / 22)
        tieni = (area >= 150 * scala) | ((area >= 20 * scala) & quasi_quadrato)
        tieni[0] = False
        img = np.where(tieni[lab], 0, 255).astype(np.uint8)
    return img
