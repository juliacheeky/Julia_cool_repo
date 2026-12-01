import argparse
import json
from itertools import islice
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_INPUT_FILES = [
    Path(r"D:\Julia Parnell\images\fish_test_60sec_px.txt")
]

FLATFIELD_FILE = Path(r"D:\Julia Parnell\images\fish_test_60sec_flatfield_px.txt")
CHUNK_SIZE = 1_000_000
X_PIXEL_COUNT = 1024
Y_PIXEL_COUNT = 256


def get_input_metadata(input_files):
    return [
        {
            "path": str(input_file.resolve()),
            "size": input_file.stat().st_size,
            "modified_ns": input_file.stat().st_mtime_ns,
        }
        for input_file in input_files
    ]


def iter_coordinate_chunks(input_file, chunk_size):
    with input_file.open("r", encoding="utf-8") as source:
        while lines := list(islice(source, chunk_size)):
            data_lines = [
                line
                for line in lines
                if line.strip() and not line.lstrip().startswith("#")
            ]
            if not data_lines:
                continue

            try:
                coordinates = np.loadtxt(
                    data_lines,
                    comments="#",
                    usecols=(0, 1),
                    ndmin=2,
                )
                malformed_lines = 0
            except ValueError:
                valid_coordinates = []
                malformed_lines = 0
                for line in data_lines:
                    try:
                        coordinate = np.loadtxt(
                            [line],
                            comments="#",
                            usecols=(0, 1),
                            ndmin=2,
                        )
                    except ValueError:
                        malformed_lines += 1
                        continue
                    valid_coordinates.append(coordinate[0])

                coordinates = np.asarray(valid_coordinates, dtype=float).reshape(
                    -1, 2
                )

            yield coordinates, malformed_lines


def count_coordinate_files(input_files):
    hit_count = np.zeros((Y_PIXEL_COUNT, X_PIXEL_COUNT), dtype=np.int64)
    total_hits = 0
    skipped_lines = 0

    for input_file in input_files:
        print(f"Reading coordinates from {input_file}", flush=True)
        file_hits = 0
        file_skipped_lines = 0
        for coordinates, malformed_lines in iter_coordinate_chunks(
            input_file, CHUNK_SIZE
        ):
            file_skipped_lines += malformed_lines

            finite = np.all(np.isfinite(coordinates), axis=1)
            integer = np.all(coordinates == np.floor(coordinates), axis=1)
            in_bounds = (
                (coordinates[:, 0] >= 0)
                & (coordinates[:, 0] < X_PIXEL_COUNT)
                & (coordinates[:, 1] >= 0)
                & (coordinates[:, 1] < Y_PIXEL_COUNT)
            )
            valid = finite & integer & in_bounds
            file_skipped_lines += len(coordinates) - int(np.count_nonzero(valid))

            valid_coordinates = coordinates[valid].astype(np.intp)
            x_coordinates = valid_coordinates[:, 0]
            y_coordinates = valid_coordinates[:, 1]
            np.add.at(hit_count, (y_coordinates, x_coordinates), 1)
            file_hits += len(valid_coordinates)

        print(
            f"Loaded {file_hits:,} hits; skipped "
            f"{file_skipped_lines:,} faulty lines.",
            flush=True,
        )
        total_hits += file_hits
        skipped_lines += file_skipped_lines

    return hit_count, total_hits, skipped_lines


def main():
    parser = argparse.ArgumentParser(
        description="Plot a hitmap using x and y coordinates in columns 0 and 1."
    )
    parser.add_argument(
        "input_files",
        nargs="*",
        type=Path,
        default=DEFAULT_INPUT_FILES,
        help="input text files (defaults to the configured measurement file)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="output image path (defaults beside the first input file)",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        help="path for cached hitmap counts (defaults beside the first input file)",
    )
    flatfield_group = parser.add_mutually_exclusive_group()
    flatfield_group.add_argument(
        "--flatfield",
        type=Path,
        default=FLATFIELD_FILE,
        help="flat-field coordinate file (defaults to the configured file)",
    )
    flatfield_group.add_argument(
        "--no-flatfield",
        action="store_true",
        help="plot the projection without flat-field subtraction",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="display the hitmap without saving an image",
    )
    args = parser.parse_args()

    cache_file = args.cache or args.input_files[0].with_name(
        f"{args.input_files[0].stem}_hitmap_cache.npz"
    )
    input_metadata = get_input_metadata(args.input_files)

    if cache_file.exists():
        with np.load(cache_file, allow_pickle=False) as cache:
            cached_metadata = json.loads(str(cache["input_metadata"].item()))
            if cached_metadata == input_metadata:
                cached_hit_count = cache["hit_count"]
                if (
                    cached_hit_count.shape == (Y_PIXEL_COUNT, X_PIXEL_COUNT)
                    and "skipped_lines" in cache.files
                    and cache["skipped_lines"].shape == ()
                ):
                    hit_count = cached_hit_count
                    skipped_lines = int(cache["skipped_lines"].item())
                    print(f"Loaded cached hitmap counts from {cache_file}", flush=True)
                else:
                    hit_count = None
                    print(
                        f"Cache has an incompatible shape; rereading input files "
                        f"for {cache_file}",
                        flush=True,
                    )
            else:
                hit_count = None
                print(
                    f"Cache is out of date; rereading input files for {cache_file}",
                    flush=True,
                )
    else:
        hit_count = None

    if hit_count is None:
        hit_count, total_hits, skipped_lines = count_coordinate_files(
            args.input_files
        )

        if total_hits == 0:
            print(f"Skipped {skipped_lines:,} faulty coordinate lines.", flush=True)
            raise ValueError("No pixel coordinates found in the input files.")

        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with cache_file.open("wb") as cache:
            np.savez_compressed(
                cache,
                hit_count=hit_count,
                input_metadata=json.dumps(input_metadata),
                skipped_lines=skipped_lines,
            )
        print(f"Saved hitmap counts to {cache_file}", flush=True)
    else:
        total_hits = int(np.sum(hit_count))

    if total_hits == 0:
        raise ValueError("No pixel coordinates found in the input files.")

    flatfield_file = None if args.no_flatfield else args.flatfield
    flatfield_hits = None
    flatfield_total_hits = 0
    flatfield_skipped_lines = 0
    if flatfield_file is not None:
        flatfield_hits, flatfield_total_hits, flatfield_skipped_lines = (
            count_coordinate_files([flatfield_file])
        )
        if flatfield_total_hits == 0:
            print(
                f"Skipped {flatfield_skipped_lines:,} faulty coordinate lines "
                f"in the flat-field file.",
                flush=True,
            )
            raise ValueError(
                "No valid pixel coordinates found in the flat-field file."
            )

    print(
        f"Skipped {skipped_lines:,} faulty coordinate lines in projection input "
        f"files.",
        flush=True,
    )
    if flatfield_file is not None:
        print(
            f"Skipped {flatfield_skipped_lines:,} faulty coordinate lines in the "
            f"flat-field file.",
            flush=True,
        )

    if flatfield_hits is None:
        plotted_hit_count = hit_count
        cmap = "magma"
        colorbar_label = "Number of hits"
        color_limit = float(np.percentile(hit_count, 99.9))
        title = f"Hitmap ({total_hits:,} hits)"
    else:
        plotted_hit_count = hit_count - flatfield_hits
        cmap = "coolwarm"
        colorbar_label = "Projection - flat-field hits"
        color_limit = float(np.percentile(np.abs(plotted_hit_count), 99.9))
        if color_limit == 0:
            color_limit = 1
        title = "Flat-field-subtracted hitmap"

    fig, ax = plt.subplots()
    padding = 8
    ax.set_facecolor("white")
    image = ax.imshow(
        plotted_hit_count,
        origin="lower",
        interpolation="nearest",
        cmap=cmap,
        extent=(-0.5, X_PIXEL_COUNT - 0.5, -0.5, Y_PIXEL_COUNT - 0.5),
    )
    image.set_clim(
        vmin=-color_limit if flatfield_hits is not None else 0,
        vmax=color_limit,
    )
    ax.set_xlim(-0.5 - padding, X_PIXEL_COUNT - 0.5 + padding)
    ax.set_ylim(-0.5 - padding, Y_PIXEL_COUNT - 0.5 + padding)
    fig.colorbar(
        image, ax=ax, orientation="horizontal", label=colorbar_label, pad=0.15
    )
    ladder_width = X_PIXEL_COUNT // 4
    ax.set_xticks(
        [ladder_width * index + (ladder_width - 1) / 2 for index in range(4)],
        [
            "B4",
            "G5",
            "F5",
            "E5",
        ],
    )
    ax.set_xlabel("Ladder arrangement")
    ax.set_ylabel("Y coordinate (pixel)")
    ax.set_title(title)
    fig.tight_layout()

    if not args.no_save:
        default_output_suffix = (
            "_flatfield_subtracted_hitmap.png"
            if flatfield_file is not None
            else "_hitmap.png"
        )
        output_file = args.output or args.input_files[0].with_name(
            f"{args.input_files[0].stem}{default_output_suffix}"
        )
        fig.savefig(output_file, dpi=200)
        print(f"Saved hitmap to {output_file}")
    plt.show()


if __name__ == "__main__":
    main()
