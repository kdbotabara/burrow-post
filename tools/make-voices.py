"""Makes the voice clips for every line in index.html, puts them inside the page, and writes VOICE-LINES.md.

  python tools/make-voices.py MODELS          new or changed lines only
  python tools/make-voices.py MODELS --all    every line again
  python tools/make-voices.py --list          only VOICE-LINES.md

MODELS is a folder holding two free models from github.com/k2-fsa/sherpa-onnx/releases, unpacked:
kokoro-multi-lang-v1_0 (the voices, Apache 2.0) and sherpa-onnx-whisper-base.en (checks each clip can be understood).
Needs ffmpeg, node, and: pip install sherpa-onnx numpy
"""
import base64, hashlib, json, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE, LOG, STATE = ROOT / 'index.html', ROOT / 'VOICE-LINES.md', ROOT / 'tools' / 'voices.json'

# voice: number in the Kokoro model. pitch: 1.2 is a fifth of the way up to double. pace: 1 is normal talking speed.
CAST = {
    'bunny': dict(voice=3, name='Heart', pitch=1.2, pace=0.92, about='Small, bright and quick. Runs the meadow\'s first post office and is very proud of it. '
                  'Excited by everything, sometimes a little out of breath. Talks to the player as a partner who is truly needed, never as a teacher.'),
    'mole': dict(voice=25, name='Fable', pitch=1.04, pace=0.86, about='Soft, round and unhurried. Shy, polite and easily touched, because he is not used to getting mail. '
                 'Thinks before he speaks, then means every word.'),
    'frog': dict(voice=18, name='Puck', pitch=1.12, pace=0.95, about='Big, bouncy and a little dramatic. Treats every day as opening night. '
                 'Under the show he is kind, and he is truly fond of Mole. Funny, but never mean or loud.'),
}

SOUNDS = {'i': 'The short i in "igloo"', 'l': 'The l in "leaf", held: lll', 't': 'The t in "top", short, with no "uh" after it', 'n': 'The n in "nest", held: nnn', 'm': 'The m in "moon", held: mmm'}

def read_lines(page):
    code = re.search(r'const LINES = (\{.*?\n\});', page, re.S).group(1)
    return json.loads(subprocess.run(['node', '-e', f'console.log(JSON.stringify({code}))'], capture_output=True, text=True, check=True).stdout)

def write_log(lines):
    out = ['# Voice lines', '',
           'Every line spoken in Burrow Post, for recording real voices later. Made by `tools/make-voices.py` from the list in `index.html`, so change it there, not here.', '',
           'The clips in the game now are computer-made stand-ins. To replace one, record it in a quiet room, one file per line, named after its ID (such as `ask-mole-1.wav`). '
           'Recordings of real people stay out of this public repository.', '']
    for who, c in CAST.items():
        mine = {k: v for k, v in lines.items() if v.get('who') == who}
        out += [f'## {who.capitalize()}', '', c['about'], '', f'*Stand-in voice: Kokoro "{c["name"]}", {len(mine)} lines.*', '',
                '| ID | Line | When it is heard | How to say it |', '|---|---|---|---|']
        out += [f'| `{k}` | **{v["text"]}** | {v["when"]} | {v["how"]} |' for k, v in mine.items()] + ['']
    out += ['## Still needed from a person', '', 'Computer voices often say letter sounds badly, so the game leaves them out until they are recorded.', '',
            '| ID | Sound | When it is heard |', '|---|---|---|', *[f'| `sound-{k}` | {v} | Between `reveal` and `letter-{k}` |' for k, v in SOUNDS.items()], '']
    LOG.write_text('\n'.join(out))

def words(t): return re.sub(r"[^a-z ]", '', t.lower().replace("it's", 'it is').replace("i'm", 'i am').replace('-', ' ')).split()

def make(lines, models):
    import difflib, numpy as np, sherpa_onnx as so
    k, w = f'{models}/kokoro-multi-lang-v1_0/', f'{models}/sherpa-onnx-whisper-base.en/base.en-'
    tts = so.OfflineTts(so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(num_threads=4, kokoro=so.OfflineTtsKokoroModelConfig(
        model=k + 'model.onnx', voices=k + 'voices.bin', tokens=k + 'tokens.txt', data_dir=k + 'espeak-ng-data', lexicon=k + 'lexicon-us-en.txt'))))
    asr = so.OfflineRecognizer.from_whisper(encoder=w + 'encoder.int8.onnx', decoder=w + 'decoder.int8.onnx', tokens=w + 'tokens.txt', num_threads=4)

    def ffmpeg(x, *how):
        return subprocess.run(['ffmpeg', '-v', 'error', '-f', 'f32le', '-ar', '24000', '-ac', '1', '-i', '-', *how, '-'], input=x.astype('f4').tobytes(), capture_output=True, check=True).stdout
    def take(text, c, pace):                    # each sentence on its own, with a breath between
        parts = []
        for s in re.findall(r'[^.!?]+[.!?]+', text):
            x = np.array(tts.generate(s.strip(), sid=c['voice'], speed=pace / c['pitch']).samples, 'f4')
            loud = np.flatnonzero(np.abs(x) > 0.012)
            x = x[max(0, loud[0] - 480):loud[-1] + 1900]
            x[:360] *= np.linspace(0, 1, 360); x[-600:] *= np.linspace(1, 0, 600)   # no clicks
            parts += [x, np.zeros(int(24000 * 0.13 * c['pitch']))]
        x = np.concatenate(parts[:-1])
        return np.frombuffer(ffmpeg(x, '-af', f'asetrate={round(24000 * c["pitch"])},aresample=24000', '-f', 'f32le'), 'f4')
    def heard(x):
        s = asr.create_stream(); s.accept_waveform(24000, np.concatenate([np.zeros(7000), x, np.zeros(7000)]).astype('f4')); asr.decode_stream(s)
        return s.result.text.strip()
    def lively(x):                              # how much the pitch moves, in semitones
        f = []
        for i in range(0, len(x) - 1200, 480):
            y = x[i:i + 1200] - x[i:i + 1200].mean()
            if (y ** 2).mean() < 4e-4: continue
            c = np.correlate(y, y, 'full')[1199:]; j = 48 + int(np.argmax(c[48:300]))
            if c[j] > c[0] / 2: f.append(24000 / j)
        return float((12 * np.log2(np.array(f) / np.median(f))).std()) if f else 0
    for id, l in lines.items():
        c, best = CAST[l['who']], None
        for pace in (1, 0.94, 0.88, 0.82):
            x = take(l['text'], c, c['pace'] * pace); h = heard(x)
            match = difflib.SequenceMatcher(None, words(l['text']), words(h)).ratio()
            score = (round(match, 2), lively(x))
            if not best or score > best[0]: best = (score, x, h)
        (match, life), x, h = best
        x = x * min(0.5 / np.sqrt((x ** 2).mean()) * 0.25, 0.85 / np.abs(x).max())
        ogg = ffmpeg(x, '-c:a', 'libopus', '-b:a', '32k', '-f', 'ogg')
        yield id, dict(hash=key(l), heard=h, match=match, seconds=round(len(x) / 24000, 2)), base64.b64encode(ogg).decode()
        print(f'{"ok   " if match == 1 else "CHECK"} {id:17} {len(x) / 24000:.1f}s lively {life:.1f} | {l["text"]} | heard: {h}', flush=True)

def key(l): c = CAST[l['who']]; return hashlib.sha1(json.dumps([l['text'], c['voice'], c['pitch'], c['pace']]).encode()).hexdigest()[:12]

def main():
    page = PAGE.read_text(); lines = read_lines(page); write_log(lines)
    if '--list' in sys.argv: return
    spoken = {k: v for k, v in lines.items() if 'who' in v}
    block = re.compile(r'<script>const VOICES = (\{.*?\});</script>', re.S)
    clips, state = json.loads(block.search(page).group(1)), json.loads(STATE.read_text()) if STATE.exists() else {}
    todo = {k: v for k, v in spoken.items() if '--all' in sys.argv or k not in clips or state.get(k, {}).get('hash') != key(v)}
    for id, info, data in make(todo, sys.argv[1]) if todo else []: clips[id], state[id] = data, info
    clips, state = {k: clips[k] for k in spoken}, {k: state[k] for k in spoken}
    page = PAGE.read_text()                     # read again: it may have been edited while the clips were made
    PAGE.write_text(block.sub(lambda _: '<script>const VOICES = ' + json.dumps(clips, indent=0) + ';</script>', page))
    STATE.write_text(json.dumps(state, indent=1) + '\n')
    print(f'{len(todo)} made, {len(clips)} clips, page is {PAGE.stat().st_size // 1024} KB')

main()
