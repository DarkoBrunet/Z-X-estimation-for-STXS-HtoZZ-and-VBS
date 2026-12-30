import analyzeZX as campaign
if __name__ == "__main__":
    campaign.run_selected_years()

import argparse
import glob
import json
import math
import os
import re

import ROOT

from analyzeZX import (
    VBS as _VBS_MODE,
    analyzeZX,
    configure_range_reads,
    analyzeZXChunkBatch,
    merge_analyzeZX_partials,
    _hist_data_mc_label,
    _is_data_nickname,
    read_genEventSumw_from_file,
    _write_analyzeZX_partial,
)

STAGE_VARIABLES = campaign.STAGE1_VARIABLES
MERGED_ENTRIES_PER_JOB = campaign.CONFIG["entries_per_job"]
MERGED_INPUT_DIR = campaign.INPUT_DIR


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

ANALYSIS_EOS_DIR, FINAL_HIST_DIR, FINAL_ESTIMATE_DIR = campaign.stage_directories(_VBS_MODE)
PARTIAL_HIST_DIR = os.path.join(FINAL_HIST_DIR, "partials_stage1" if _VBS_MODE else "partials")
# Standard schedds cannot read/write submit files, batch lists, or
# out/err/log files directly on /eos, so those stay on AFS. Only the
# histogram outputs written by the python job itself (via xrootd/TFile
# root://eosuser.cern.ch// URLs) live on EOS.
CONDOR_DIR = os.path.join(SCRIPT_DIR, campaign.condor_dir(_VBS_MODE), "stage1")


def stage_variables(requested):
    """Use the configured list unless a single variable is explicitly requested."""
    if requested in (None, "", "all"):
        return list(campaign.CONFIGURED_STAGE1)
    if requested not in STAGE_VARIABLES:
        raise ValueError(
            "Unknown variable %s (allowed: %s or all)"
            % (requested, ", ".join(STAGE_VARIABLES))
        )
    return [requested]


def _samples_for_var(var_name):
    # HZZ and ggZZ only enter the HtoZZ 4P plots.
    samples = ("Data", "DY50", "TT", "WZ", "ZZ")
    if var_name == "ptl3" and not _VBS_MODE:
        return samples + ("HZZ", "ggZZ")
    return samples


def _manifest_path(var_name):
    return campaign.year_path(PARTIAL_HIST_DIR, "stage1_batches_%s.json" % var_name)


def merged_entry_batches(samples, var_name):
    """Plan ranges with a common denominator per physical sample and era."""
    patterns = campaign.merged_patterns()
    layout = campaign.CAMPAIGN["layout"]
    batches = []
    for nickname in samples:
        is_data = _is_data_nickname(nickname)
        for pattern in patterns[nickname]:
            paths = sorted(glob.glob(os.path.join(MERGED_INPUT_DIR, pattern)))
            if not paths:
                raise RuntimeError("Missing required input: " + pattern)
            totals = {}
            files = []
            for path in paths:
                # A wildcard (e.g. *H125) can match several physical samples.
                component = campaign._chunk_dirname(path)
                chunk = re.fullmatch(r"(.+)_Chunk[0-9]+", component)
                if bool(chunk) != (layout == "chunks"):
                    raise RuntimeError("Input layout mismatch: " + path)
                if chunk:
                    component = chunk.group(1)
                f = ROOT.TFile.Open(path, "READ")
                if not f or f.IsZombie():
                    raise RuntimeError("Cannot open " + path)
                try:
                    tree = f.Get("Events")
                    if not tree:
                        raise RuntimeError("Missing Events tree: " + path)
                    files.append((path, component, int(tree.GetEntries())))
                    if not is_data:
                        totals[component] = totals.get(component, 0.) + read_genEventSumw_from_file(f)
                finally:
                    f.Close()
            for path, component, entries in files:
                sumw = totals.get(component)
                if not is_data and (not math.isfinite(sumw) or sumw <= 0):
                    raise RuntimeError("Invalid sample genEventSumw for " + path)
                for start in range(0, entries, MERGED_ENTRIES_PER_JOB):
                    stop = min(start + MERGED_ENTRIES_PER_JOB, entries)
                    suffix = "MuMVA_%s_%06d_%d_%d" % (layout, len(batches), start, stop)
                    batches.append({"batch_index": len(batches), "nickname": nickname,
                                    "varName": var_name, "suffix": suffix, "chunks": [path],
                                    "entry_range": [start, stop], "file_genEventSumw": sumw})
    return batches


def batch_manifest(samples, var_name, chunks_per_job):
    manifest = {
        "year": campaign.YEAR,
        "campaign": campaign.CAMPAIGN,
        "vbs": _VBS_MODE,
        "lumi_pb": campaign.LUMI_PB,
        "production": campaign.PRODUCTION,
        "varName": var_name,
        "chunks_per_job": chunks_per_job,
        "campaign_genEventSumw": {},  # older workers expect this key
        "batches": merged_entry_batches(samples, var_name),
    }
    if _VBS_MODE and var_name == "ptl3":
        manifest["observables"] = list(campaign.VBS_OBSERVABLES)
    return manifest


def save_manifest(path, manifest):
    with open(path, "w") as handle:
        json.dump(manifest, handle, indent=2)
    print("Wrote %d batches to %s" % (len(manifest["batches"]), path))
    return manifest


def write_stage1_manifest(var_name, chunks_per_job=2):
    os.makedirs(PARTIAL_HIST_DIR, exist_ok=True)
    manifest = batch_manifest(_samples_for_var(var_name), var_name, chunks_per_job)
    manifest.update(partial_hist_dir=PARTIAL_HIST_DIR, final_hist_dir=FINAL_HIST_DIR)
    for batch in manifest["batches"]:
        label = _hist_data_mc_label(_is_data_nickname(batch["nickname"]))
        suffix = f"{var_name}_{batch['nickname']}_{batch['suffix']}.root"
        batch["hist_main"] = campaign.year_path(f"Hist_{label}_{suffix}")
        batch["hist_id"] = campaign.year_path(f"Hist_ID_{suffix}")
    return save_manifest(_manifest_path(var_name), manifest)


def load_stage1_manifest(var_name):
    path = _manifest_path(var_name)
    with open(path) as handle:
        return campaign.check_manifest(json.load(handle), _VBS_MODE)


def run_condor_batch(batch_index, var_name):
    manifest = load_stage1_manifest(var_name)
    if batch_index < 0 or batch_index >= len(manifest["batches"]):
        raise RuntimeError(
            "batch_index %d out of range (0..%d)"
            % (batch_index, len(manifest["batches"]) - 1)
        )
    batch = manifest["batches"][batch_index]
    if "entry_range" in batch:
        f = ROOT.TFile.Open(batch["chunks"][0], "READ")
        if not f or f.IsZombie():
            raise RuntimeError("Cannot open merged input " + batch["chunks"][0])
        try:
            tree = f.Get("Events")
            if not tree:
                raise RuntimeError("Missing Events tree")
            configure_range_reads(tree, batch["entry_range"], _is_data_nickname(batch["nickname"]),
                                  _VBS_MODE, var_name)
            hists = analyzeZX(tree, batch["nickname"], var_name, write_output=False,
                              mc_genEventSumw=batch["file_genEventSumw"],
                              entry_range=tuple(batch["entry_range"]))
            _write_analyzeZX_partial(hists, batch["nickname"], var_name,
                                     _is_data_nickname(batch["nickname"]), PARTIAL_HIST_DIR, batch["suffix"])
        finally:
            f.Close()
        return
    mc_genEventSumw = None
    if not _is_data_nickname(batch["nickname"]):
        mc_genEventSumw = manifest.get("campaign_genEventSumw", {}).get(
            batch["nickname"]
        )
        if mc_genEventSumw is None:
            raise RuntimeError(
                "Manifest missing campaign_genEventSumw for %s — re-run "
                "--write-condor-submit --var %s"
                % (batch["nickname"], var_name)
            )
    print(
        "Condor batch %d/%d: sample %s, suffix %s, %d chunks"
        % (
            batch_index,
            len(manifest["batches"]) - 1,
            batch["nickname"],
            batch["suffix"],
            len(batch["chunks"]),
        )
    )
    main_path, id_path = analyzeZXChunkBatch(
        batch["chunks"],
        batch["nickname"],
        var_name,
        PARTIAL_HIST_DIR,
        batch["suffix"],
        mc_genEventSumw=mc_genEventSumw,
    )
    print("Wrote partial outputs:\n  %s\n  %s" % (main_path, id_path))


def merge_stage1_partials(var_name):
    os.makedirs(FINAL_HIST_DIR, exist_ok=True)
    manifest = load_stage1_manifest(var_name)
    for nickname in _samples_for_var(var_name):
        is_data = _is_data_nickname(nickname)
        expected = [
            os.path.join(PARTIAL_HIST_DIR, batch["hist_main"])
            for batch in manifest["batches"]
            if batch["nickname"] == nickname
        ]
        if not expected:
            raise RuntimeError(
                "Manifest %s has no batches for sample %s"
                % (_manifest_path(var_name), nickname)
            )
        glob_pattern = campaign.year_path(
            PARTIAL_HIST_DIR,
            "Hist_%s_%s_%s_*.root" % (_hist_data_mc_label(is_data), var_name, nickname),
        )
        leftover_n = len(glob.glob(glob_pattern)) - len(expected)
        partial_paths = merge_analyzeZX_partials(
            PARTIAL_HIST_DIR,
            nickname,
            var_name,
            is_data,
            final_dir=FINAL_HIST_DIR,
            partial_paths=expected,
        )
        extra = ""
        if leftover_n > 0:
            extra = " (ignored %d leftover files not in the current manifest)" % leftover_n
        print(
            f"Merged %d partial files for %s -> {campaign.YEAR}_Hist_*_%s_%s.root in %s%s"
            % (
                len(partial_paths),
                nickname,
                var_name,
                nickname,
                FINAL_HIST_DIR,
                extra,
            )
        )


def write_batch_submission(stage, var_name, manifest, condor_dir):
    os.makedirs(condor_dir, exist_ok=True)

    batch_list_path = campaign.year_path(condor_dir, f"stage{stage}_batch_list_{var_name}.txt")
    with open(batch_list_path, "w") as handle:
        for batch in manifest["batches"]:
            handle.write("%d\n" % batch["batch_index"])

    sub_path = campaign.year_path(condor_dir, f"stage{stage}_batches_{var_name}.sub")
    with open(sub_path, "w") as handle:
        handle.write(
            """universe        = vanilla
executable      = %(executable)s
arguments       = %(var)s $(batch_index)
# Do not write one .out/.err per job on AFS (errno 27 / schedd load).
output          = /dev/null
error           = /dev/null
log             = %(condor_dir)s/%(year)s_stage%(stage)s_batches_%(var)s.$(ClusterId).log
should_transfer_files = NO
getenv          = True
environment     = "ZX_JOB_YEAR=%(year)s ZX_JOB_MODE=%(mode)s"
request_cpus    = 2
request_memory  = 6000
request_disk    = 4000000
+JobFlavour     = "tomorrow"
max_idle        = 400
queue batch_index from %(batch_list)s
"""
            % {
                "var": var_name,
                "stage": stage,
                "executable": os.path.join(SCRIPT_DIR, f"run_stage{stage}_batch.sh"),
                "year": campaign.YEAR,
                "mode": "VBS" if _VBS_MODE else "HtoZZ",
                "condor_dir": condor_dir,
                "batch_list": batch_list_path,
            }
        )

    print("Condor submit file: %s" % sub_path)
    print("Batch list (%d jobs): %s" % (len(manifest["batches"]), batch_list_path))
    print("Submit with: condor_submit %s" % sub_path)
    return sub_path, batch_list_path


def write_condor_submit_files(var_name, chunks_per_job=2):
    manifest = write_stage1_manifest(var_name, chunks_per_job)
    return write_batch_submission(1, var_name, manifest, CONDOR_DIR)


def parse_stage_args(stage):
    parser = argparse.ArgumentParser(description=f"Stage {stage} Z+X production")
    parser.add_argument(
        "--var",
        default="all" if stage == 1 else "ptl3",
        help=("One of %s, or all configured variables" % ", ".join(STAGE_VARIABLES)
              if stage == 1 else "Stage 2 uses ptl3 fake rates"),
    )
    parser.add_argument(
        "--chunks-per-job",
        type=int,
        default=2,
        metavar="N",
        help="Legacy metadata only. Configure entries_per_job in configure_campaigns.yaml.",
    )
    parser.add_argument(
        "--condor-batch",
        type=int,
        metavar="N",
        help=f"Process Condor batch N from stage{stage}_batches_<var>.json",
    )
    parser.add_argument(
        "--merge-partials",
        action="store_true",
        help="Merge partial histograms into final outputs",
    )
    parser.add_argument(
        "--write-condor-submit",
        action="store_true",
        help=f"Write manifest + condor/stage{stage}_batches_<var>.sub",
    )
    args = parser.parse_args()
    if args.chunks_per_job < 1:
        parser.error("--chunks-per-job must be positive")
    return args


if __name__ == "__main__":
    args = parse_stage_args(1)
    active_vars = stage_variables(args.var)
    print("Stage 1 variables: %s" % ", ".join(active_vars))

    if args.write_condor_submit:
        for active_var in active_vars:
            print("\n=== Stage 1 Condor submit: %s ===" % active_var)
            write_condor_submit_files(active_var, args.chunks_per_job)
    elif args.condor_batch is not None:
        if len(active_vars) != 1:
            raise RuntimeError("--condor-batch needs a single --var, not all")
        run_condor_batch(args.condor_batch, active_vars[0])
    elif args.merge_partials:
        for active_var in active_vars:
            print("\n=== Merge stage-1 partials: %s ===" % active_var)
            merge_stage1_partials(active_var)
    else:
        raise RuntimeError("Use --write-condor-submit for the configured inputs.")
