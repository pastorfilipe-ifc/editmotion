"""Trilha própria para o fundo dos cortes de pregação: um pad de adoração gerado aqui mesmo, sem baixar nada.

Acordes longos e macios (cordas suaves, grave redondo e um brilho leve no alto), com reverberação e um vale na faixa
da voz, para não disputar com a fala. O tema escolhe o clima e a velocidade dos acordes; a fala escolhe o tom, então o
mesmo vídeo sempre recebe a mesma trilha. O nível, o abaixar durante a fala e os fades ficam em motion.mix.
Só numpy. Prévia: python trilha.py --tema consolo --dur 30 --out x.wav"""
import argparse
import hashlib
import math
import wave

import numpy as np

SR = 48000
GSR = 12000                                             # a trilha nasce em 12 kHz (nada nela passa de 4 kHz) e sobe para 48 kHz no fim
NAMES = ["Dó", "Dó#", "Ré", "Mi bemol", "Mi", "Fá", "Fá#", "Sol", "Lá bemol", "Lá", "Si bemol", "Si"]
KEYS = (0, 2, 3, 4, 5, 7, 8, 9, 10)                     # tons confortáveis para um pad macio
DEG = {1: 0, 2: 2, 3: 4, 4: 5, 5: 7, 6: 9}
ROMAN = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI"}
QUAL = {"M": (0, 4, 7), "m": (0, 3, 7), "sus": (0, 5, 7)}
PROGS = {
    "luz": ((1, "M"), (5, "M"), (6, "m"), (4, "M")),
    "paz": ((1, "M"), (4, "M"), (6, "m"), (5, "M")),
    "subida": ((4, "M"), (1, "M"), (5, "M"), (6, "m")),
    "colo": ((1, "M"), (6, "m"), (4, "M"), (5, "sus")),
    "vigilia": ((6, "m"), (4, "M"), (1, "M"), (5, "M")),
    "batalha": ((6, "m"), (5, "M"), (4, "M"), (5, "sus")),
}
# tema: progressões que combinam, segundos por acorde, quanto brilho no alto
CLIMA = {
    "consolo": (("colo", "paz"), 6.8, .8), "reconciliacao": (("paz", "luz"), 6.4, .9),
    "fe": (("subida", "luz"), 6.0, 1.0), "historia": (("vigilia", "subida"), 6.0, .8),
    "ensino": (("luz", "paz"), 6.0, .85), "humor": (("luz", "subida"), 5.2, .9),
    "guerra": (("batalha", "vigilia"), 4.8, .55), "alerta": (("vigilia", "batalha"), 5.2, .6),
}
XF = 1.2                                                # meia troca de acorde, em segundos


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def place(pc, lo):
    """A nota de classe pc na oitava que começa em lo (MIDI)."""
    return lo + (pc - lo) % 12


def chords(key, prog):
    """Notas MIDI de cada acorde: grave, corpo (fechado perto do Dó central, que encadeia sozinho) e brilho."""
    out = []
    for deg, q in PROGS[prog]:
        root = (key + DEG[deg]) % 12
        pcs = [(root + i) % 12 for i in QUAL[q]]
        body = sorted(place(p, 55) for p in pcs) + [place(root, 67)]
        top = [place(root, 79), place(pcs[2], 79), place((root + 2) % 12, 79)]
        out.append({"bass": place(root, 38), "body": body, "top": top})
    return out


def env(n, rise, fall):
    """Envelope de potência constante: sobe em rise amostras, desce nas últimas fall."""
    e = np.ones(n, np.float32)
    if rise:
        e[:rise] = np.sin(np.linspace(0, math.pi / 2, rise, dtype=np.float32))
    if fall:
        e[n - fall:] *= np.cos(np.linspace(0, math.pi / 2, fall, dtype=np.float32))
    return e


def voice_note(f, t, rng, bright):
    """Uma nota de corda macia: 5 vozes levemente desafinadas, abertas no estéreo, com o alto que respira devagar."""
    L, R = np.zeros(len(t), np.float32), np.zeros(len(t), np.float32)
    breath = (.72 + .28 * np.sin(np.float32(2 * math.pi * rng.uniform(.04, .09)) * t + np.float32(rng.uniform(0, 6.3)))).astype(np.float32)
    for cents, gl, gr in ((-11, .95, .25), (-5, .8, .45), (0, .6, .6), (5, .45, .8), (10, .25, .95)):     # 5 vozes: o batimento vira coro, sem ondular
        fv = f * 2 ** (cents / 1200)
        s = np.zeros(len(t), np.float32)
        hi = np.zeros(len(t), np.float32)
        for k in range(1, 6):
            if fv * k > 3600:
                break
            a = np.float32(k ** -1.6 * (1 if k < 3 else bright))
            w = np.sin(np.float32(2 * math.pi * fv * k) * t + np.float32(rng.uniform(0, 2 * math.pi))) * a
            if k >= 3:
                hi += w
            else:
                s += w
        s += hi * breath
        L += gl * s
        R += gr * s
    return L, R


def eq_fir(taps=1025):
    """Fase linear: tira o grave que embola (abaixo de 70 Hz), abre um vale de 5 dB na presença da voz e corta o alto."""
    f = np.fft.rfftfreq(taps - 1, 1 / GSR)
    f[0] = 1.0
    g = 1 / np.sqrt(1 + (70 / f) ** 4) / np.sqrt(1 + (f / 4500) ** 8)
    g *= 10 ** (-5 * np.exp(-(np.log2(f / 2400) / 1.0) ** 2) / 20)
    h = np.fft.irfft(g, taps - 1)
    h = np.roll(h, (taps - 1) // 2)
    h = np.append(h, h[0]) * np.hanning(taps)
    return h


def room(rng, n):
    """Resposta de uma sala grande e macia: ruído que some mais rápido no agudo, normalizado em energia."""
    t = np.arange(n) / GSR
    f = np.fft.rfftfreq(n, 1 / GSR)
    out = np.zeros(n)
    for lo, hi, t60 in ((0, 600, 3.4), (600, 2500, 2.6), (2500, GSR, 1.4)):
        spec = np.fft.rfft(rng.standard_normal(n)) * ((f >= lo) & (f < hi))
        out += np.fft.irfft(spec, n) * 10 ** (-3 * t / t60)
    pre = int(.018 * GSR)
    out = np.concatenate([np.zeros(pre), out[:n - pre]])
    return out / np.sqrt((out ** 2).sum())


def convolve(x, h, block=1 << 17):
    """Convolução por blocos (overlap-add), sem pedir memória grande."""
    m = len(h)
    nfft = 1 << int(math.ceil(math.log2(block + m - 1)))
    H = np.fft.rfft(h, nfft)
    y = np.zeros(len(x) + m - 1)
    for s in range(0, len(x), block):
        seg = x[s:s + block]
        out = np.fft.irfft(np.fft.rfft(seg, nfft) * H, nfft)[:len(seg) + m - 1]
        y[s:s + len(out)] += out
    return y


def up4(x):
    """De 12 para 48 kHz sem inventar agudo: o espectro ganha zeros acima de 6 kHz."""
    n = len(x)
    X = np.fft.rfft(x)
    Y = np.zeros(2 * n + 1, complex)
    Y[:len(X)] = X * 4
    if n % 2 == 0:
        Y[len(X) - 1] *= .5
    return np.fft.irfft(Y, 4 * n)


def choose(tema, semente):
    h = int(hashlib.sha256(str(semente).encode()).hexdigest(), 16)
    progs, secs, bright = CLIMA.get(tema or "", CLIMA["consolo"])
    return KEYS[h % len(KEYS)], progs[(h // 11) % len(progs)], secs, bright, h


def describe(tema, semente):
    key, prog, secs, _, _ = choose(tema, semente)
    graus = "-".join(ROMAN[d].lower() if q == "m" else ROMAN[d] + ("sus" if q == "sus" else "") for d, q in PROGS[prog])
    return f"pad de adoração em {NAMES[key]} maior ({graus}), {secs:.1f} s por acorde, clima {tema or 'consolo'}"


def make(dur, tema=None, semente="trilha"):
    """dur segundos de trilha estéreo float32 (n, 2) a 48 kHz, pico 0,5. Determinística: mesmo tema e semente, mesmo som."""
    key, prog, T, bright, h = choose(tema, semente)
    rng = np.random.default_rng(h % (1 << 32))
    seq = chords(key, prog)
    xf, margin = int(XF * GSR), int(.5 * GSR)           # a margem absorve as pontas da subida para 48 kHz
    n = int(math.ceil(dur * GSR)) + 2 * margin
    total = xf - margin + n + xf
    L, R = np.zeros(total, np.float32), np.zeros(total, np.float32)
    i = 0
    while i * T * GSR < total:
        c = seq[i % len(seq)]
        a = max(0, int(i * T * GSR) - xf)
        b = min(total, int((i + 1) * T * GSR) + xf)
        m_ = b - a
        t = np.arange(m_, dtype=np.float32) / np.float32(GSR)
        e = env(m_, 0 if i == 0 else min(2 * xf, m_ // 2), min(2 * xf, m_ // 2))
        e *= (1 + .12 * np.sin(np.linspace(0, math.pi, m_, dtype=np.float32)))     # cada acorde cresce um pouco no meio
        for j, m in enumerate(c["body"]):
            l, r = voice_note(hz(m), t, rng, bright)
            g = .42 if j < 3 else .2                    # a fundamental dobrada em cima entra mais baixa, só para encorpar
            L[a:b] += l * e * g
            R[a:b] += r * e * g
        f = hz(c["bass"])
        w = np.float32(2 * math.pi * f) * t
        bass = (np.sin(w) + .15 * np.sin(2 * w + 1)) * e * .42
        L[a:b] += bass
        R[a:b] += bass
        for j, m in enumerate(c["top"]):
            trem = .55 + .45 * np.sin(np.float32(2 * math.pi * rng.uniform(.15, .3)) * t + np.float32(rng.uniform(0, 6.3)))
            s = np.sin(np.float32(2 * math.pi * hz(m)) * t + np.float32(rng.uniform(0, 6.3))) * trem * e * np.float32(.09 * bright)
            L[a:b] += s * (.8 if j != 1 else .4)
            R[a:b] += s * (.4 if j != 1 else .8)
        i += 1
    eq = eq_fir()
    lag, out = (len(eq) - 1) // 2, []
    for ch, x in enumerate((L, R)):
        ir = room(np.random.default_rng((h + ch * 7919) % (1 << 32)), int(3.2 * GSR))
        k = convolve(np.concatenate([[.55], np.zeros(len(ir) - 1)]) + .8 * ir, eq)
        y = convolve(x.astype(np.float64), k)[lag + xf - margin:][:n]
        out.append(up4(y)[4 * margin:4 * margin + int(dur * SR)])
    y = np.stack(out, axis=1)
    top = np.abs(y).max()
    return (y / top * .5 if top else y).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tema", default="consolo")
    ap.add_argument("--dur", type=float, default=30)
    ap.add_argument("--semente", default="prévia")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    y = make(a.dur, a.tema, a.semente)
    with wave.open(a.out, "wb") as f:
        f.setnchannels(2), f.setsampwidth(2), f.setframerate(SR)
        f.writeframes((y * 32767).astype(np.int16).tobytes())
    print(describe(a.tema, a.semente))


if __name__ == "__main__":
    main()
