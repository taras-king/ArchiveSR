
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

from src.preprocessing import load_image


source = Path("data/sample/ftu/sample-data")
target = Path("data/test")

target.mkdir(parents=True, exist_ok=True)

metadata = pd.read_csv(source / "metadata.csv")

sources = []

for _, row in metadata.iterrows():
    if len(sources) == 30:
        break

    genre = str(row["Genre"]).lower()

    if not any(word in genre for word in [
        "photograph", "negative", "daguerreotype"
    ]):
        continue

    image_id = str(row["Id"]).rstrip("/").split("/")[-1]
    image_path = source / "data" / f"{image_id}_1.jpg"

    if not image_path.exists():
        continue

    image = load_image(image_path)

    if min(image.size) < 512:
        continue

    image = ImageOps.fit(
        image,
        (512, 512),
        method=Image.Resampling.LANCZOS
    )

    filename = f"{len(sources) + 1:02d}.png"

    image.save(target / filename)

    sources.append({
        "File": filename,
        "Original_file": image_path.name,
        "Title": row["Title"],
        "Date": row["Date"],
        "Genre": row["Genre"],
        "Url": row["Url"],
        "Rights": row["Rights"]
    })

    print(f"Prepared: {filename} - {row['Title']}")

pd.DataFrame(sources).to_csv(
    "data/sources.csv",
    index=False,
    encoding="utf-8-sig"
)

print(f"Total prepared: {len(sources)}")
