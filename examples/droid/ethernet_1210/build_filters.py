"""Create nested human-label and random subsets without changing shared data."""

from experiment import FILTERS
from experiment import MANIFEST
from experiment import build_selection
from experiment import filter_path
from experiment import write_once


def main():
    manifest = build_selection()
    for subset, selection in manifest["filters"].items():
        if subset != "full":
            write_once(filter_path(subset), selection["episode_indices"])
        print(
            f"{subset}: {selection['episodes']} episodes, {selection['frames']} frames, {selection['label_counts']}",
            flush=True,
        )
    write_once(MANIFEST, manifest)
    print(f"Saved source/label hashes and selections to {FILTERS}", flush=True)


if __name__ == "__main__":
    main()
