import os
from pathlib import Path
root = Path(r"c:\Users\BALU\OneDrive\Desktop\nlp_project\IndicAccentDB")
rows = []
print("Folder,Count,ExampleFiles")
for folder in sorted(root.iterdir()):
    if not folder.is_dir():
        continue
    wavs = sorted([p for p in folder.iterdir() if p.suffix.lower()=='.wav'])
    examples = ";".join([str(p.name) for p in wavs[:5]])
    print(f"{folder.name},{len(wavs)},{examples}")
