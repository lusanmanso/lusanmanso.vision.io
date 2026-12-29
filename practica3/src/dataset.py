"""Pipeline de descarga, limpieza, preprocesamiento y carga del dataset Veekun Pokédex.

Visión por Computador (curso 2026-2027) — Práctica 3: Trabajo de investigación.
Implementa la preparación reproducible de sprites multigeración (Gen III–V) e
ilustraciones oficiales Ken Sugimori a partir de los archivos oficiales de
Veekun Pokédex (`veekun.com/static/pokedex/downloads/` y `github.com/veekun/pokedex`).

Decisiones técnicas clave verificadas en el proyecto:
- Pipeline RGBA seguro: recorte del canal alfa (`rgba.getchannel("A").getbbox()`)
  ANTES de componer sobre fondo blanco `(255, 255, 255, 255)`, seguido de relleno
  cuadrado simétrico (+9% por lado) y redimensionamiento a `64x64` con `Image.LANCZOS`.
- Deduplicación exacta por huella SHA-256 de píxeles dentro de cada `pokemon_id`
  priorizando `black-white` (Gen V) para preservar íntegro el subconjunto Gen V.
- Unión relacional de etiquetas de tipo por `pokemon_id` (respetando formas con
  distinto tipo, ej. Rotom-Wash o Castform-Sunny) y color corporal por `species_id`.
- Partición train/val (~85% / 15%) estrictamente agrupada por `species_id` y
  estratificada por color corporal (`SEED=42`), garantizando CERO fuga de especies.
- Carga segura en entornos WSL con 7.8 GiB de RAM: lectura secuencial por lotes
  (`num_workers=0`) hacia memoria GPU (`TensorDataset`).
"""

from __future__ import annotations

import hashlib
import io
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset
from torchvision import transforms

try:
    from .config import IMG_SIZE, PATHS, SEED
except ImportError:
    from config import IMG_SIZE, PATHS, SEED

# ---------------------------------------------------------------------------
# Fuentes oficiales de Veekun Pokédex
# ---------------------------------------------------------------------------
VEEKUN_ARCHIVE_URLS: dict[str, str] = {
    "generation-3.tar.gz": "https://veekun.com/static/pokedex/downloads/generation-3.tar.gz",
    "generation-4.tar.gz": "https://veekun.com/static/pokedex/downloads/generation-4.tar.gz",
    "generation-5.tar.gz": "https://veekun.com/static/pokedex/downloads/generation-5.tar.gz",
    "pokemon-sugimori.tar.gz": "https://veekun.com/static/pokedex/downloads/pokemon-sugimori.tar.gz",
}

VEEKUN_CSV_BASE_URL: str = (
    "https://raw.githubusercontent.com/veekun/pokedex/master/pokedex/data/csv"
)
VEEKUN_CSV_FILES: tuple[str, ...] = (
    "pokemon.csv",
    "pokemon_types.csv",
    "types.csv",
    "pokemon_species.csv",
    "pokemon_colors.csv",
)

# Orden de prioridad al recorrer carpetas frontales estáticas (sin back/shiny/frame2/animated).
# Procesar black-white primero garantiza que todos los sprites de Gen V queden intactos
# al deduplicar sprites idénticos reutilizados entre versiones.
MULTIGEN_SOURCES: list[tuple[str, str, str, str]] = [
    ("generation-5.tar.gz", "pokemon/main-sprites/black-white", "black-white", "gen5"),
    ("generation-4.tar.gz", "pokemon/main-sprites/heartgold-soulsilver", "heartgold-soulsilver", "gen4"),
    ("generation-4.tar.gz", "pokemon/main-sprites/platinum", "platinum", "gen4"),
    ("generation-4.tar.gz", "pokemon/main-sprites/diamond-pearl", "diamond-pearl", "gen4"),
    ("generation-3.tar.gz", "pokemon/main-sprites/emerald", "emerald", "gen3"),
    ("generation-3.tar.gz", "pokemon/main-sprites/firered-leafgreen", "firered-leafgreen", "gen3"),
    ("generation-3.tar.gz", "pokemon/main-sprites/ruby-sapphire", "ruby-sapphire", "gen3"),
]

SUGIMORI_SOURCE: tuple[str, str, str, str] = (
    "pokemon-sugimori.tar.gz",
    "pokemon/sugimori",
    "sugimori",
    "sugimori",
)

# Clases canónicas para condicionamiento one-hot (estilo cGAN visto en clase)
# Top-10 tipos primarios con >=25 especies en Gen I–V (ordenadas alfabéticamente)
TOP10_PRIMARY_TYPES: list[str] = [
    "bug",
    "electric",
    "fire",
    "grass",
    "ground",
    "normal",
    "poison",
    "psychic",
    "rock",
    "water",
]

# 10 colores corporales oficiales de pokemon_colors.csv (orden alfabético)
BODY_COLORS: list[str] = [
    "black",
    "blue",
    "brown",
    "gray",
    "green",
    "pink",
    "purple",
    "red",
    "white",
    "yellow",
]

# Formas cosméticas preferidas cuando un archivo (ej. Sugimori) no incluye <species_id>.png
CANONICAL_COSMETIC_SUFFIXES: dict[int, str] = {
    201: "f",          # Unown
    412: "plant",      # Burmy
    421: "overcast",   # Cherrim
    422: "west",       # Shellos
    423: "west",       # Gastrodon
    493: "normal",     # Arceus
    585: "spring",     # Deerling
    586: "spring",     # Sawsbuck
    666: "meadow",     # Vivillon
    669: "red",        # Flabébé
    670: "red",        # Floette
    671: "red",        # Florges
    676: "natural",    # Furfrou
}

# Nombres no válidos o marcadores internos presentes en los tarballs de Veekun
EXCLUDED_STEMS: set[str] = {"0", "egg", "egg-manaphy", "substitute"}


def _download_file(url: str, dst: Path, timeout: int = 180) -> Path:
    """Descarga un archivo de Veekun si no existe localmente."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dst, "wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    return dst


def preprocess_rgba_image(
    img_bytes: bytes,
    img_size: int = IMG_SIZE,
    margin_ratio: float = 0.09,
) -> tuple[Image.Image, dict[str, int | float | str]]:
    """Preprocesa un sprite o ilustración PNG con canal alfa a 64x64 RGB sobre blanco.

    Orden crítico verificado:
    1. Convertir a RGBA (resuelve PNGs indexados en modo paleta 'P').
    2. Calcular bounding box sobre el canal alfa (`getchannel("A").getbbox()`) y recortar
       ANTES de componer sobre fondo blanco.
    3. Componer con `Image.alpha_composite` sobre blanco puro `(255, 255, 255, 255)` y
       pasar a RGB.
    4. Rellenar simétricamente a lienzo cuadrado añadiendo margen blanco (~9% por lado).
    5. Redimensionar a `(img_size, img_size)` con `Image.LANCZOS`.
    """
    with Image.open(io.BytesIO(img_bytes)) as raw_img:
        orig_w, orig_h = raw_img.size
        orig_mode = raw_img.mode
        rgba = raw_img.convert("RGBA")

    # Recorte del canal alfa ANTES de componer sobre fondo blanco
    alpha_bbox = rgba.getchannel("A").getbbox()
    if alpha_bbox is not None:
        rgba = rgba.crop(alpha_bbox)
        crop_w, crop_h = rgba.size
    else:
        crop_w, crop_h = orig_w, orig_h

    fill_ratio = (crop_w * crop_h) / max(1, orig_w * orig_h)

    # Composición sobre fondo blanco puro (preserva contornos negros de sprites)
    white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    rgb = Image.alpha_composite(white_bg, rgba).convert("RGB")

    # Relleno simétrico a cuadrado con margen blanco (~9% por lado)
    w, h = rgb.size
    side = max(w, h)
    margin = max(2, int(round(side * margin_ratio)))
    canvas_side = side + 2 * margin
    canvas = Image.new("RGB", (canvas_side, canvas_side), (255, 255, 255))
    offset_x = (canvas_side - w) // 2
    offset_y = (canvas_side - h) // 2
    canvas.paste(rgb, (offset_x, offset_y))

    out_img = canvas.resize((img_size, img_size), Image.LANCZOS)
    meta = {
        "orig_width": int(orig_w),
        "orig_height": int(orig_h),
        "orig_mode": str(orig_mode),
        "crop_width": int(crop_w),
        "crop_height": int(crop_h),
        "bbox_fill_ratio": round(float(fill_ratio), 4),
    }
    return out_img, meta


def _load_veekun_metadata(csv_dir: Path) -> tuple[pd.DataFrame, dict[int, str], dict[str, int]]:
    """Carga y une las tablas CSV oficiales de Veekun Pokédex por pokemon_id y species_id."""
    pokemon = pd.read_csv(csv_dir / "pokemon.csv")
    ptypes = pd.read_csv(csv_dir / "pokemon_types.csv")
    types = pd.read_csv(csv_dir / "types.csv")
    species = pd.read_csv(csv_dir / "pokemon_species.csv")
    colors = pd.read_csv(csv_dir / "pokemon_colors.csv")

    type_map = types.rename(columns={"id": "type_id", "identifier": "type_name"})[["type_id", "type_name"]]

    # Unión por pokemon_id (clave para formas con tipos específicos como Rotom-Wash)
    primary = (
        ptypes[ptypes["slot"] == 1]
        .merge(type_map, on="type_id", how="left")
        .rename(columns={"type_name": "primary_type"})[["pokemon_id", "primary_type"]]
    )
    secondary = (
        ptypes[ptypes["slot"] == 2]
        .merge(type_map, on="type_id", how="left")
        .rename(columns={"type_name": "secondary_type"})[["pokemon_id", "secondary_type"]]
    )

    # Unión de color corporal y metadatos de especie por species_id
    sp_info = (
        species[["id", "identifier", "generation_id", "color_id", "is_legendary", "is_mythical"]]
        .merge(
            colors.rename(columns={"id": "color_id", "identifier": "color"}),
            on="color_id",
            how="left",
        )
        .rename(columns={"id": "species_id", "identifier": "species_slug"})
    )

    meta = (
        pokemon[["id", "identifier", "species_id", "is_default"]]
        .rename(columns={"id": "pokemon_id", "identifier": "pokemon_slug"})
        .merge(primary, on="pokemon_id", how="left")
        .merge(secondary, on="pokemon_id", how="left")
        .merge(sp_info, on="species_id", how="left")
    )

    sp_id_to_slug = dict(zip(species["id"].astype(int), species["identifier"].astype(str)))
    slug_to_pid = dict(zip(pokemon["identifier"].astype(str), pokemon["id"].astype(int)))
    return meta, sp_id_to_slug, slug_to_pid


def _resolve_stem_to_pokemon_id(
    stem: str,
    existing_int_stems: set[int],
    sp_id_to_slug: dict[int, str],
    slug_to_pid: dict[str, int],
    valid_pids: set[int],
) -> int | None:
    """Resuelve el nombre de archivo de un sprite/artwork de Veekun a su `pokemon_id` oficial.

    Excluye marcadores no-Pokémon (`0`, `egg`, `substitute`, `*-beta`) y variantes
    puramente cosméticas repetitivas (28 letras de Unown, 18 placas de Arceus,
    20 patrones de Vivillon, estaciones de Deerling) salvo cuando representan la única
    entrada disponible de la especie en esa carpeta.
    """
    if stem in EXCLUDED_STEMS or stem.endswith("-beta") or "beta" in stem.split("-"):
        return None

    # Caso 1: nombre entero puro (ej. "25" -> Pikachu, pokemon_id=25)
    if stem.isdigit():
        pid = int(stem)
        return pid if pid in valid_pids else None

    # Caso 2: forma con guion "<species_id>-<suffix>" (ej. "479-wash", "386-attack")
    parts = stem.split("-", 1)
    if not parts[0].isdigit():
        return None

    species_id = int(parts[0])
    suffix = parts[1]
    sp_slug = sp_id_to_slug.get(species_id)
    if sp_slug is None:
        return None

    # Si existe una fila oficial distinta en pokemon.csv (formas con stats/tipos propios)
    candidate_slug = f"{sp_slug}-{suffix}"
    if candidate_slug in slug_to_pid:
        return slug_to_pid[candidate_slug]

    # Si la carpeta no trae <species_id>.png, aceptar únicamente la variante canónica
    if species_id not in existing_int_stems:
        preferred = CANONICAL_COSMETIC_SUFFIXES.get(species_id)
        if preferred is not None and suffix == preferred:
            return species_id if species_id in valid_pids else None

    # Descartar variantes cosméticas redundantes (Unown a-z, Arceus recolors, Vivillon...)
    return None


def _extract_source_members(
    archive_path: Path,
    target_dir: str,
    source_game: str,
    gen_pack: str,
    pool_name: str,
    proc_dir: Path,
    meta_lookup: dict[int, dict[str, object]],
    sp_id_to_slug: dict[int, str],
    slug_to_pid: dict[str, int],
    valid_pids: set[int],
    seen_hashes: dict[tuple[str, int], set[str]],
    img_size: int = IMG_SIZE,
) -> tuple[list[dict[str, object]], int]:
    """Extrae, limpia, deduplica y guarda los PNGs en una única pasada secuencial O(N)."""
    rows: list[dict[str, object]] = []
    n_dedup_skipped = 0

    out_subdir = proc_dir / pool_name / source_game
    out_subdir.mkdir(parents=True, exist_ok=True)

    # Pasada única secuencial sobre el stream gzip (evita seeks O(N^2) en archivos grandes)
    seen_int_stems: set[int] = set()
    deferred_cosmetics: list[tuple[int, str, Image.Image, dict[str, int | float | str]]] = []
    staged_entries: list[tuple[int, str, Image.Image, dict[str, int | float | str]]] = []

    with tarfile.open(archive_path, "r|gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            posix = Path(member.name)
            if posix.parent.as_posix() != target_dir or posix.suffix.lower() != ".png":
                continue

            stem = posix.stem
            if stem in EXCLUDED_STEMS or stem.endswith("-beta") or "beta" in stem.split("-"):
                continue

            fh = tf.extractfile(member)
            if fh is None:
                continue

            # Caso 1: nombre entero puro (ej. "25.png")
            if stem.isdigit():
                pid = int(stem)
                if pid not in valid_pids or pid not in meta_lookup:
                    continue
                seen_int_stems.add(pid)
                proc_img, img_meta = preprocess_rgba_image(fh.read(), img_size=img_size)
                staged_entries.append((pid, stem, proc_img, img_meta))
                continue

            # Caso 2: forma con guion "<species_id>-<suffix>"
            parts = stem.split("-", 1)
            if not parts[0].isdigit():
                continue
            species_id = int(parts[0])
            suffix = parts[1]
            sp_slug = sp_id_to_slug.get(species_id)
            if sp_slug is None:
                continue

            candidate_slug = f"{sp_slug}-{suffix}"
            if candidate_slug in slug_to_pid:
                pid = slug_to_pid[candidate_slug]
                if pid in valid_pids and pid in meta_lookup:
                    proc_img, img_meta = preprocess_rgba_image(fh.read(), img_size=img_size)
                    staged_entries.append((pid, stem, proc_img, img_meta))
                continue

            # Caso 3: posible representante cosmético canónico si la carpeta carece de <species_id>.png
            preferred = CANONICAL_COSMETIC_SUFFIXES.get(species_id)
            if preferred is not None and suffix == preferred and species_id in meta_lookup:
                proc_img, img_meta = preprocess_rgba_image(fh.read(), img_size=img_size)
                deferred_cosmetics.append((species_id, stem, proc_img, img_meta))

    # Añadir representantes cosméticos únicamente para especies sin <species_id>.png
    for species_id, stem, proc_img, img_meta in deferred_cosmetics:
        if species_id not in seen_int_stems:
            staged_entries.append((species_id, stem, proc_img, img_meta))

    # Orden determinista por (pokemon_id, stem) antes de deduplicar y guardar
    staged_entries.sort(key=lambda item: (item[0], item[1]))

    for pokemon_id, stem, proc_img, img_meta in staged_entries:
        pixel_hash = hashlib.sha256(proc_img.tobytes()).hexdigest()

        # Deduplicar sprites idénticos dentro del mismo (pool_name, pokemon_id)
        dedup_key = (pool_name, pokemon_id)
        bucket = seen_hashes.setdefault(dedup_key, set())
        if pixel_hash in bucket:
            n_dedup_skipped += 1
            continue
        bucket.add(pixel_hash)

        out_filename = f"{pokemon_id:05d}_{stem}.png"
        out_path = out_subdir / out_filename
        proc_img.save(out_path, format="PNG")

        info = meta_lookup[pokemon_id]
        rel_path = out_path.relative_to(proc_dir.parent).as_posix()

        rows.append(
            {
                "pokemon_id": int(pokemon_id),
                "species_id": int(info["species_id"]),
                "pokemon_slug": str(info["pokemon_slug"]),
                "species_slug": str(info["species_slug"]),
                "is_default": int(info["is_default"]),
                "generation_id": int(info["generation_id"]),
                "primary_type": str(info["primary_type"]),
                "secondary_type": (
                    "" if pd.isna(info["secondary_type"]) else str(info["secondary_type"])
                ),
                "color": str(info["color"]),
                "is_legendary": int(info["is_legendary"]),
                "is_mythical": int(info["is_mythical"]),
                "pool": pool_name,
                "source_game": source_game,
                "gen_pack": gen_pack,
                "source_stem": stem,
                "pixel_hash": pixel_hash[:16],
                "orig_width": img_meta["orig_width"],
                "orig_height": img_meta["orig_height"],
                "orig_mode": img_meta["orig_mode"],
                "bbox_fill_ratio": img_meta["bbox_fill_ratio"],
                "processed_path": rel_path,
            }
        )

    return rows, n_dedup_skipped


def download_and_prepare_veekun(
    raw_dir: Path,
    proc_dir: Path,
    manifest_path: Path,
    img_size: int = IMG_SIZE,
    val_ratio: float = 0.15,
    seed: int = SEED,
) -> pd.DataFrame:
    """Descarga los tarballs/CSVs oficiales de Veekun, preprocesa a 64x64 y crea manifest.csv.

    Parámetros
    ----------
    raw_dir : Path
        Directorio donde almacenar los archivos descargados (`archives/` y `csv/`).
    proc_dir : Path
        Directorio de salida para los PNGs limpios de 64x64 RGB sobre blanco.
    manifest_path : Path
        Ruta de salida del manifiesto unificado (`practica3/data/manifest.csv`).

    Devuelve
    --------
    pd.DataFrame
        Tabla completa del manifiesto con rutas, etiquetas y partición `train`/`val`.
    """
    raw_dir = Path(raw_dir)
    proc_dir = Path(proc_dir)
    manifest_path = Path(manifest_path)

    archives_dir = raw_dir / "archives"
    csv_dir = raw_dir / "csv"
    archives_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Descargar archivos faltantes (si ya están en caché local, se reutilizan)
    for archive_name, url in VEEKUN_ARCHIVE_URLS.items():
        _download_file(url, archives_dir / archive_name)
    for csv_name in VEEKUN_CSV_FILES:
        _download_file(f"{VEEKUN_CSV_BASE_URL}/{csv_name}", csv_dir / csv_name)

    # 2. Cargar metadatos oficiales de Veekun
    meta_df, sp_id_to_slug, slug_to_pid = _load_veekun_metadata(csv_dir)
    valid_pids = set(meta_df["pokemon_id"].astype(int).tolist())
    meta_lookup = meta_df.set_index("pokemon_id").to_dict(orient="index")

    # 3. Extraer, limpiar y deduplicar sprites multigeración (Gen III–V) y Sugimori
    all_rows: list[dict[str, object]] = []
    seen_hashes: dict[tuple[str, int], set[str]] = {}
    total_dedup = 0

    for archive_name, target_dir, source_game, gen_pack in MULTIGEN_SOURCES:
        rows, n_dup = _extract_source_members(
            archive_path=archives_dir / archive_name,
            target_dir=target_dir,
            source_game=source_game,
            gen_pack=gen_pack,
            pool_name="multigen",
            proc_dir=proc_dir,
            meta_lookup=meta_lookup,
            sp_id_to_slug=sp_id_to_slug,
            slug_to_pid=slug_to_pid,
            valid_pids=valid_pids,
            seen_hashes=seen_hashes,
            img_size=img_size,
        )
        all_rows.extend(rows)
        total_dedup += n_dup

    s_archive, s_dir, s_game, s_pack = SUGIMORI_SOURCE
    sugimori_rows, n_dup_s = _extract_source_members(
        archive_path=archives_dir / s_archive,
        target_dir=s_dir,
        source_game=s_game,
        gen_pack=s_pack,
        pool_name="sugimori",
        proc_dir=proc_dir,
        meta_lookup=meta_lookup,
        sp_id_to_slug=sp_id_to_slug,
        slug_to_pid=slug_to_pid,
        valid_pids=valid_pids,
        seen_hashes=seen_hashes,
        img_size=img_size,
    )
    all_rows.extend(sugimori_rows)
    total_dedup += n_dup_s

    df = pd.DataFrame(all_rows)

    # 4. Partición estrictamente agrupada por species_id (~85% train / 15% val)
    # Estratificamos especies únicas por color corporal para asegurar equilibrio
    # en color y en los Top-10 tipos primarios, con CERO especies compartidas.
    species_table = (
        df[["species_id", "color"]]
        .drop_duplicates(subset=["species_id"])
        .sort_values("species_id")
        .reset_index(drop=True)
    )
    train_sp, val_sp = train_test_split(
        species_table["species_id"].values,
        test_size=val_ratio,
        random_state=seed,
        stratify=species_table["color"].values,
    )
    train_sp_set = set(int(x) for x in train_sp)
    val_sp_set = set(int(x) for x in val_sp)

    # Verificación explícita de no solapamiento de especies
    if not train_sp_set.isdisjoint(val_sp_set):
        raise RuntimeError("Fuga de especies detectada entre train y val.")

    df["split"] = df["species_id"].map(lambda sid: "train" if int(sid) in train_sp_set else "val")
    df["in_top10_type"] = df["primary_type"].isin(TOP10_PRIMARY_TYPES)

    # Orden determinista del manifiesto
    df = df.sort_values(["pool", "species_id", "pokemon_id", "source_game"]).reset_index(drop=True)
    df.to_csv(manifest_path, index=False)

    # Resumen informativo en consola
    mg = df[df["pool"] == "multigen"]
    gv = df[df["source_game"] == "black-white"]
    sg = df[df["pool"] == "sugimori"]
    print(f"[Veekun] Manifiesto guardado en: {manifest_path}")
    print(
        f"[Veekun] Multigen (Gen III-V deduplicado): {len(mg)} imágenes "
        f"({mg['species_id'].nunique()} especies) | Duplicados eliminados: {total_dedup}"
    )
    print(f"[Veekun] Gen V (black-white): {len(gv)} imágenes ({gv['species_id'].nunique()} especies)")
    print(f"[Veekun] Sugimori (64x64): {len(sg)} imágenes ({sg['species_id'].nunique()} especies)")
    print(
        f"[Veekun] Split por species_id: train={len(train_sp_set)} especies, "
        f"val={len(val_sp_set)} especies (solapamiento=0)"
    )

    # Registro explícito de anomalías de tipos primarios en Gen I-V
    gen15_species_types = (
        mg[mg["is_default"] == 1][["species_id", "primary_type"]]
        .drop_duplicates("species_id")["primary_type"]
        .value_counts()
    )
    n_flying = int(gen15_species_types.get("flying", 0))
    n_fairy = int(gen15_species_types.get("fairy", 0))
    print(
        f"[Veekun] Anomalías de tipo primario en Gen I-V: "
        f"flying={n_flying} especie (Tornadus #641), fairy={n_fairy} especies (retro-tipados). "
        f"Top-10 tipos (>=25 especies): {TOP10_PRIMARY_TYPES}"
    )

    return df


def load_veekun_tensors(
    manifest_path: Path | str,
    pool: str = "multigen",
    cond_mode: str | None = None,
    split: str = "train",
    device: torch.device | None = None,
    batch_chunk: int = 256,
) -> tuple[TensorDataset, list[str]]:
    """Carga imágenes preprocesadas 64x64 en [-1, 1] como TensorDataset seguro para WSL.

    Parámetros
    ----------
    manifest_path : Path | str
        Ruta al archivo `manifest.csv`.
    pool : str
        Subconjunto visual: `"multigen"` (Gen III–V), `"genv"` (solo Black & White)
        o `"sugimori"` (ilustraciones oficiales Ken Sugimori).
    cond_mode : str | None
        Modo de condicionamiento one-hot:
        - `None`: generación incondicional (`class_names = []`).
        - `"color"`: 10 colores corporales oficiales (`BODY_COLORS`).
        - `"type"`: Top-10 tipos primarios con >=25 especies (`TOP10_PRIMARY_TYPES`).
    split : str
        Partición deseada: `"train"`, `"val"` o `"all"`.
    device : torch.device | None
        Dispositivo destino (CPU o CUDA). Si es CUDA, precarga por lotes de `batch_chunk`
        en el hilo principal (`num_workers=0`) evitando picos de RAM en WSL.

    Devuelve
    --------
    tuple[TensorDataset, list[str]]
        `(TensorDataset(images, labels), class_names)` donde `images` tiene forma
        `(N, 3, 64, 64)` en `[-1.0, 1.0]` (`float32`) y `labels` tiene forma `(N,)`
        (`long`, índices `0..C-1` o ceros si `cond_mode is None`).
    """
    manifest_path = Path(manifest_path)
    df = pd.read_csv(manifest_path)

    # Filtrar por pool visual (nunca mezclar pixel art y Sugimori)
    if pool == "multigen":
        sub = df[df["pool"] == "multigen"].copy()
    elif pool == "genv":
        sub = df[(df["pool"] == "multigen") & (df["source_game"] == "black-white")].copy()
    elif pool == "sugimori":
        sub = df[df["pool"] == "sugimori"].copy()
    else:
        raise ValueError(f"Pool desconocido '{pool}'. Usa 'multigen', 'genv' o 'sugimori'.")

    # Filtrar por partición agrupada por species_id
    if split in ("train", "val"):
        sub = sub[sub["split"] == split].copy()
    elif split != "all":
        raise ValueError(f"Split desconocido '{split}'. Usa 'train', 'val' o 'all'.")

    # Filtrar y codificar etiquetas según cond_mode
    if cond_mode is None:
        class_names: list[str] = []
        label_values = np.zeros(len(sub), dtype=np.int64)
    elif cond_mode == "color":
        class_names = list(BODY_COLORS)
        sub = sub[sub["color"].isin(class_names)].copy()
        cls_to_idx = {name: i for i, name in enumerate(class_names)}
        label_values = sub["color"].map(cls_to_idx).to_numpy(dtype=np.int64)
    elif cond_mode == "type":
        class_names = list(TOP10_PRIMARY_TYPES)
        sub = sub[sub["primary_type"].isin(class_names)].copy()
        cls_to_idx = {name: i for i, name in enumerate(class_names)}
        label_values = sub["primary_type"].map(cls_to_idx).to_numpy(dtype=np.int64)
    else:
        raise ValueError(f"cond_mode desconocido '{cond_mode}'. Usa None, 'color' o 'type'.")

    sub = sub.reset_index(drop=True)
    if len(sub) == 0:
        raise RuntimeError(
            f"No hay imágenes para pool='{pool}', cond_mode='{cond_mode}', split='{split}'."
        )

    target_device = device if device is not None else torch.device("cpu")
    data_root = manifest_path.parent

    # Conversión [0, 255] -> [0, 1] -> [-1, 1] (rango estándar DDPM)
    to_tensor_norm = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    # Carga secuencial en chunks de 256 (num_workers=0) para proteger RAM de WSL (7.8 GiB)
    chunks: list[torch.Tensor] = []
    paths = sub["processed_path"].tolist()
    for start in range(0, len(paths), batch_chunk):
        batch_imgs: list[torch.Tensor] = []
        for rel in paths[start : start + batch_chunk]:
            img_path = data_root / rel
            with Image.open(img_path) as im:
                batch_imgs.append(to_tensor_norm(im.convert("RGB")))
        chunk_tensor = torch.stack(batch_imgs, dim=0).to(target_device)
        chunks.append(chunk_tensor)

    images_tensor = torch.cat(chunks, dim=0)
    labels_tensor = torch.tensor(label_values, dtype=torch.long, device=target_device)

    return TensorDataset(images_tensor, labels_tensor), class_names


def get_train_augment() -> nn.Module:
    """Devuelve módulo de Data Augmentation seguro para sprites/artwork en [-1, 1].

    Opera directamente sobre lotes de tensores `(B, 3, H, W)` en GPU o CPU sin
    dependencias externas (compatible con Python 3.15).
    - `RandomHorizontalFlip(p=0.5)`: duplica efectivamente los datos sin alterar semántica.
    - `RandomAffine`: pequeñas rotaciones (±5°), traslaciones (±4%) y escalas (0.94–1.04)
      rellenando bordes con blanco `fill=1.0` (equivalente a 255 tras normalizar a [-1, 1]).
    - Sin `ColorJitter` ni desplazamientos de tono para preservar la coherencia entre
      color corporal / tipo elemental y apariencia visual.
    """
    return nn.Sequential(
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(
            degrees=5.0,
            translate=(0.04, 0.04),
            scale=(0.94, 1.04),
            fill=1.0,
        ),
    )


if __name__ == "__main__":
    download_and_prepare_veekun(
        raw_dir=PATHS["raw"],
        proc_dir=PATHS["processed"],
        manifest_path=PATHS["manifest"],
    )
