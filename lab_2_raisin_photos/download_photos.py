import argparse
import re
import shutil
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

PHOTO_DIR = Path(__file__).resolve().parent / "photos"
ARCHIVE_URL = "https://www.kaggle.com/api/v1/datasets/download/warcoder/dry-fruits-image"
FOLDERS = {"BLACK": "Black", "GRADE1": "Grade 1", "PREMIUM": "Premium"}
IMAGE_NAME = re.compile(r"RAISIN_(BLACK|GRADE1|PREMIUM)_(\d+)\.jpg", re.IGNORECASE)
EXPECTED = {
    PHOTO_DIR / folder / f"RAISIN_{label}_{number}.jpg"
    for label, folder in FOLDERS.items()
    for number in range(1, 961)
}


def extract_photos(archive_file):
    with ZipFile(archive_file) as archive:
        samples = {}
        for member in archive.infolist():
            match = IMAGE_NAME.fullmatch(PurePosixPath(member.filename).name)
            if match:
                label, number = match[1].upper(), int(match[2])
                target = PHOTO_DIR / FOLDERS[label] / f"RAISIN_{label}_{number}.jpg"
                if target in samples:
                    raise ValueError(f"Дублікат імені в архіві: {target.name}.")
                samples[target] = member
        if samples.keys() != EXPECTED:
            raise ValueError("Очікується архів Dry Fruit Image Dataset із 960 JPG кожної категорії родзинок.")

        PHOTO_DIR.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=PHOTO_DIR, prefix=".extract-") as staging_dir:
            staged = Path(staging_dir) / "photo.jpg"
            for target, member in samples.items():
                target.parent.mkdir(exist_ok=True)
                staged.write_bytes(archive.read(member))
                staged.replace(target)


def main():
    parser = argparse.ArgumentParser(description="Підготовка фотографій для лабораторної №2.")
    parser.add_argument("--archive", type=Path, help="Шлях до вже завантаженого ZIP.")
    args = parser.parse_args()
    if args.archive is None and all(path.is_file() for path in EXPECTED):
        print(f"У папці {PHOTO_DIR} вже є {len(EXPECTED)} фото.")
        return
    try:
        if args.archive:
            extract_photos(args.archive)
        else:
            print("Завантаження ZIP із Dry Fruit Image Dataset (приблизно 344 МБ)…", flush=True)
            request = Request(ARCHIVE_URL, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"})
            with NamedTemporaryFile(suffix=".zip") as downloaded:
                with urlopen(request, timeout=60) as response:
                    shutil.copyfileobj(response, downloaded, length=1024 * 1024)
                downloaded.flush()
                extract_photos(downloaded)
    except (BadZipFile, OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Збережено {len(EXPECTED)} фото в {PHOTO_DIR}.")


if __name__ == "__main__":
    main()
