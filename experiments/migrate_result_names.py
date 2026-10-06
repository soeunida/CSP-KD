"""Rename pre-hash supervision-ablation results onto the config-hashed scheme.

WHY. The output name used to be

    {dataset}__{teachers}__{student}__t{teacher_train_size}__s{seed}.json

which encodes 5 of the runner's 15 arguments. Everything else -- `--tau` above
all, but also `--arms`, `--epochs`, `--lr`, `--bs`, `--teacher-cap` -- collapsed
onto the same filename, and the runner's "skip if the output exists" guard then
treated a *different* configuration as already done and exited rc=0. Measured on
this tree: 14 `--tau` jobs were queued, 164/167 stored results carry the default
tau=2.0, and the 3 surviving non-default runs sit under names that read as the
default. That is worse than the missing sweep, because a collator keyed on the
filename would mix them into one cell.

WHAT THIS DOES. For every result file, recompute the name from the config the
file itself records and rename it. Files whose stored config is the default land
on the default hash, so they keep counting as done and are not recomputed; the
3 non-default files get their own names and stop masquerading.

Records that predate a field are handled by falling back to the runner's own
argparse defaults -- which is exactly what produced them.

Re-runnable: jobs still in flight when this is first run will write old-style
names as they finish, so run it again afterwards.

    python experiments/migrate_result_names.py --dry-run     # inspect first
    python experiments/migrate_result_names.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _load_runner():
    spec = importlib.util.spec_from_file_location(
        "run_supervision_ablation", HERE / "run_supervision_ablation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _defaults() -> dict:
    """The runner's own argparse defaults, from the runner's own parser.

    Reconstructing them by re-parsing the source silently produced None for
    fields the records omit (teacher_train_size came out `tNone`), so the runner
    now exposes `build_parser()` and this reads it directly -- one source of
    truth, no drift when an argument is added.
    """
    mod = _load_runner()
    return vars(mod.build_parser().parse_args(["--dataset", "_"]))


def name_for(rec: dict, mod, defaults: dict) -> str | None:
    """The hashed stem this record should live under, or None if unusable."""
    teachers = rec.get("teachers")
    if not teachers or not rec.get("dataset") or not rec.get("student"):
        return None
    if isinstance(teachers, list):
        teachers_csv = ",".join(teachers)
    else:
        teachers_csv = str(teachers)

    def pick(key, fallback=None):
        if key in rec and rec[key] is not None:
            return rec[key]
        return defaults.get(key, fallback)

    arms = rec.get("arms")
    if isinstance(arms, list):
        arms = ",".join(arms)
    ns = argparse.Namespace(
        dataset=rec["dataset"], teachers=teachers_csv, student=rec["student"],
        arms=arms if arms is not None else defaults.get("arms"),
        seed=pick("seed"), tau=pick("tau"), alpha=pick("alpha"),
        epochs=pick("epochs"), teacher_epochs=pick("teacher_epochs"),
        lr=pick("lr"), bs=pick("bs"), max_len=pick("max_len"),
        teacher_train_size=pick("teacher_train_size"),
        teacher_cap=pick("teacher_cap"),
    )
    ids = [t.strip() for t in teachers_csv.split(",") if t.strip()]
    base = (f"{ns.dataset}__{'-'.join(t.split('/')[-1] for t in ids)}"
            f"__{ns.student.split('/')[-1]}__t{ns.teacher_train_size}__s{ns.seed}")
    return f"{base}__{mod.config_tag(ns)}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/parallel/e2_supervision")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    mod = _load_runner()
    defaults = _defaults()
    d = ROOT / args.dir
    if not d.is_dir():
        print(f"no such directory: {d}")
        return 1

    todo, already, unusable = [], 0, []
    by_target = {}
    for f in sorted(d.glob("*.json")):
        try:
            rec = json.loads(f.read_text())
        except Exception as e:
            unusable.append((f.name, f"unreadable: {type(e).__name__}"))
            continue
        stem = name_for(rec, mod, defaults)
        if stem is None:
            unusable.append((f.name, "record lacks dataset/teachers/student"))
            continue
        if f.stem == stem:
            already += 1
            continue
        by_target.setdefault(stem, []).append((f, rec))

    # Several source files can map to ONE target: the old naming scheme changed
    # mid-project (a `t{teacher_train_size}` segment was added), so the same
    # configuration exists under two historical names. Renaming them one by one
    # would have the second silently overwrite the first -- which is what the
    # first version of this script did, losing 33 files, 2 of which held
    # genuinely different numbers. Keep the newest, park the rest.
    collisions = []
    for stem, group in sorted(by_target.items()):
        target = d / f"{stem}.json"
        if target.exists():
            collisions.append((stem, [g[0].name for g in group], "target already exists"))
            continue
        group.sort(key=lambda g: g[0].stat().st_mtime, reverse=True)
        keep, rest = group[0], group[1:]
        todo.append((keep[0], target, keep[1].get("tau")))
        if rest:
            same = all(json.dumps(r[1].get("teacher_accuracy"), sort_keys=True, default=str)
                       == json.dumps(keep[1].get("teacher_accuracy"), sort_keys=True, default=str)
                       for r in rest)
            collisions.append((stem, [g[0].name for g in group],
                               "identical, superseded" if same
                               else "DIFFERENT VALUES, superseded"))
            for r in rest:
                todo.append((r[0], d / "superseded" / r[0].name, r[1].get("tau")))

    print(f"scanned {len(list(d.glob('*.json')))} files in {args.dir}")
    print(f"  already on the new scheme : {already}")
    print(f"  to rename                 : {len(todo)}")
    print(f"  collisions (left alone)   : {len(collisions)}")
    print(f"  unusable (left alone)     : {len(unusable)}")

    nondefault = [t for t in todo if t[2] not in (None, defaults.get("tau"))]
    if nondefault:
        print(f"\n  of those, {len(nondefault)} carry a NON-DEFAULT tau and were "
              f"previously indistinguishable from the default:")
        for f, target, tau in nondefault:
            print(f"    tau={tau}  {f.name}\n           -> {target.name}")
    for stem, names, why in collisions:
        flag = "!!" if "DIFFERENT" in why else "  "
        print(f"  {flag} {why}: {len(names)} files -> {stem[:60]}...")
        for n in names:
            print(f"       {n}")
    for a, why in unusable[:5]:
        print(f"  UNUSABLE  {a}: {why}")

    if args.dry_run:
        print("\n(dry run, nothing moved)")
        return 0

    moved = 0
    for f, target, _ in todo:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(f), str(target))
        sidecar = f.with_suffix(".log")
        if sidecar.exists():
            shutil.move(str(sidecar), str(target.with_suffix(".log")))
        moved += 1
    print(f"\nrenamed {moved} files (logs moved alongside)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
