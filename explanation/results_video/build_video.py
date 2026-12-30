"""Builds the narrated TrustMed results video (explanation/trustmed_results_video.mp4).

Slides come from slides.html (rendered with Edge), demo stills from the recorded chat frames, the voice from the
Windows English voice (System.Speech), and each sentence is also shown as a caption.
Usage: python build_video.py <chat frames dir>"""
import os
import subprocess
import sys
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
FRAMES = Path(sys.argv[1])
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
W, H, BAND = 1280, 720, 92
WORK.mkdir(exist_ok=True)

# (picture, sentences). A picture is "s<n>" for a slide or a chat frame file name.
SCENES = [
    ("s1", ["Can you trust a medical AI?",
            "This is TrustMed, our graduation project.",
            "It answers questions about forty official UK medicine leaflets, it runs fully offline on one laptop, "
            "and it checks every sentence against the leaflet before you see it."]),
    ("s2", ["Here is how it works.",
            "The question is matched against one thousand and sixty leaflet passages, and the top five go to "
            "Llama 3.2, which writes a draft.",
            "The draft is split into single claims, and an NLI model checks each claim against the passages.",
            "Only supported claims are shown, each with its section and page."]),
    ("0183.png", ["In the app, you simply chat. A greeting gets a quick reply.",
                  "A dose question is checked first, and the answer appears with its source."]),
    ("0184.png", ["Open the details, and you see the exact passage and the scores behind every sentence."]),
    ("0374.png", ["A question in Arabic is not answered yet, because the checker reads English only, "
                  "so nothing unchecked slips through."]),
    ("0470.png", ["If a question mentions a warning sign, like chest pain, an emergency notice comes first."]),
    ("0617.png", ["And when one part cannot be checked, TrustMed does not guess.",
                  "It shows the leaflet's own words in yellow, so you can read the source yourself."]),
    ("0618.png", ["One click opens the exact page of the leaflet, with the passage highlighted."]),
    ("s3", ["Now the results, all measured on test data that was used only once.",
            "The search put the right passage in the top five for eighty-four percent of the questions.",
            "And an answer takes about fifty seconds on a normal laptop."]),
    ("s4", ["On Benchmark A, one hundred and eight test claims labelled by three students, the guardrail judged "
            "seventy-seven percent correctly.",
            "Every claim it called contradicted really was contradicted.",
            "But it found only sixty-two percent of the contradictions, and eighteen and a half percent of the "
            "failing claims got through."]),
    ("s5", ["On the system's own answers, both wrong answers were stopped, and sixty-nine percent of the good "
            "answers were shown in full.",
            "Checking claim by claim caught seventy-seven percent of hidden errors, against forty-five percent when "
            "the whole answer is scored at once."]),
    ("s6", ["We also checked every source by hand.",
            "All twenty-four pointed to the right leaflet, twenty-two to the right section, and eighteen passages "
            "really stated the claim."]),
    ("s7", ["Finally, a stress test.",
            "We made the same model answer from memory, with no leaflet, so it would make its own mistakes.",
            "Forty-five percent of its wrong sentences got through.",
            "This is a worst case, not the real system, but it shows that natural errors are much harder to catch."]),
    ("s8", ["So the checker is the weakest part.",
            "The next steps are a medical NLI model, Arabic leaflets, and a study with pharmacists and patients."]),
    ("s9", ["TrustMed. Every sentence checked, nothing hidden.", "Thank you."]),
]


def picture(name):
    out = WORK / f"pic_{name.replace('.png', '')}.png"
    if out.exists():
        return Image.open(out).convert("RGB")
    if name.startswith("s"):
        url = (HERE / "slides.html").as_uri() + "?s=" + name[1:]
        subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={W},{H}",
                        f"--screenshot={out}", url], check=True, capture_output=True)
        return Image.open(out).convert("RGB")
    shot = Image.open(FRAMES / name).convert("RGB")
    k = H / shot.height
    shot = shot.resize((round(shot.width * k), H))
    img = Image.new("RGB", (W, H), (246, 247, 249))
    img.paste(shot, ((W - shot.width) // 2, 0))
    img.save(out)
    return img


def speak(items):
    """All sentences in one PowerShell call (one wav per sentence)."""
    lines = ["Add-Type -AssemblyName System.Speech",
             "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer",
             "$s.SelectVoice('Microsoft Zira Desktop')", "$s.Rate = 0"]
    for path, text in items:
        t = text.replace("'", "''").replace("AI", "A.I.").replace("UK", "U.K.").replace("NLI", "N.L.I.")
        lines += [f"$s.SetOutputToWaveFile('{path}')", f"$s.Speak('{t}')"]
    lines.append("$s.Dispose()")
    ps = WORK / "speak.ps1"
    ps.write_text("\n".join(lines), encoding="utf-8-sig")
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps)], check=True)


font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 27)


def captioned(img, text):
    frame = Image.new("RGB", (W, H + BAND), (27, 31, 42))
    frame.paste(img, (0, 0))
    d = ImageDraw.Draw(frame)
    words, lines, cur = text.split(), [], ""
    for w_ in words:
        test = (cur + " " + w_).strip()
        if d.textlength(test, font=font) > W - 120:
            lines.append(cur); cur = w_
        else:
            cur = test
    lines.append(cur)
    y = H + (BAND - 34 * len(lines)) // 2
    for ln in lines:
        d.text(((W - d.textlength(ln, font=font)) / 2, y), ln, font=font, fill="white")
        y += 34
    return frame


# 1. voice
todo, n = [], 0
for _, sentences in SCENES:
    for text in sentences:
        todo.append((str(WORK / f"v{n:02d}.wav"), text)); n += 1
speak(todo)

# 2. pictures with captions, durations, and one audio track
concat, audio_frames, params, k = [], [], None, 0
for si, (pic, sentences) in enumerate(SCENES):
    img = picture(pic)
    for j, text in enumerate(sentences):
        with wave.open(str(WORK / f"v{k:02d}.wav")) as wv:
            params = params or wv.getparams()
            data = wv.readframes(wv.getnframes())
            secs = wv.getnframes() / wv.getframerate()
        pause = 0.9 if j == len(sentences) - 1 else 0.35
        silence = b"\x00" * (int(params.framerate * pause) * params.sampwidth * params.nchannels)
        audio_frames.append(data + silence)
        f = WORK / f"c{k:02d}.png"
        captioned(img, text).save(f)
        concat.append(f"file '{f.as_posix()}'\nduration {secs + pause:.3f}")
        k += 1
concat.append(f"file '{(WORK / f'c{k - 1:02d}.png').as_posix()}'")
(WORK / "list.txt").write_text("\n".join(concat), encoding="utf-8")
with wave.open(str(WORK / "voice.wav"), "wb") as out:
    out.setparams(params)
    for chunk in audio_frames:
        out.writeframes(chunk)

# 3. video
target = HERE.parent / "trustmed_results_video.mp4"
subprocess.run([FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", str(WORK / "list.txt"), "-i", str(WORK / "voice.wav"),
                "-vf", "fps=25,format=yuv420p", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                "-c:a", "aac", "-b:a", "160k", "-shortest", str(target)], check=True, capture_output=True)
total = sum(len(c) for c in audio_frames) / (params.framerate * params.sampwidth * params.nchannels)
print("wrote", target, f"{total:.0f} s")
