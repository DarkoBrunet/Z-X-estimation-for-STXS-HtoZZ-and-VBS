import analyzeZX as campaign
if __name__ == "__main__":
    campaign.run_selected_years()

import json
import os

import ROOT

from analyzeZX import configure_range_reads, stage1_fr_path
from estimateZX import (
    VBS,
    _estimate_output_name,
    _load_fake_rate_histograms,
    estimateZX_for_tags,
    estimateZXChunkBatch,
    merge_estimateZX_partials,
    _write_estimateZX_partial,
)
from main_FR_CR import (
    FINAL_ESTIMATE_DIR,
    FINAL_HIST_DIR as STAGE1_HIST_DIR,
    batch_manifest,
    parse_stage_args,
    save_manifest,
    write_batch_submission,
)

FR_TAG_CHOICES = campaign.VBS_FR_TAGS if VBS else ("nominal", "ge1j", "ge2j")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARTIAL_ESTIMATE_DIR = os.path.join(FINAL_ESTIMATE_DIR, "partials_stage2" if VBS else "partials")
# Submit file, batch list, and out/err/log files must live on AFS since
# standard schedds cannot read/write them directly on /eos (see main_FR_CR.py).
CONDOR_DIR = os.path.join(SCRIPT_DIR, campaign.condor_dir(VBS), "stage2")
STAGE2_SAMPLES = ("Data", "ZZ")


def _manifest_path(var_name):
    return campaign.year_path(PARTIAL_ESTIMATE_DIR, "stage2_batches_%s.json" % var_name)


def _fake_rate_path(fr_tag):
    return stage1_fr_path(STAGE1_HIST_DIR, "Data", "ptl3", "WZremoved", fr_tag)


def write_stage2_manifest(var_name, chunks_per_job=2):
    os.makedirs(PARTIAL_ESTIMATE_DIR, exist_ok=True)
    manifest = batch_manifest(STAGE2_SAMPLES, var_name, chunks_per_job)
    manifest.update(
        fr_tags=list(FR_TAG_CHOICES),
        fake_rate_files={tag: os.path.basename(_fake_rate_path(tag)) for tag in FR_TAG_CHOICES},
        partial_dir=PARTIAL_ESTIMATE_DIR,
        final_dir=FINAL_ESTIMATE_DIR,
    )
    for batch in manifest["batches"]:
        batch["partial_files"] = {
            tag: "%s_%s.root" % (_estimate_output_name(batch["nickname"], var_name, tag), batch["suffix"])
            for tag in FR_TAG_CHOICES
        }
    return save_manifest(_manifest_path(var_name), manifest)


def load_stage2_manifest(var_name):
    with open(_manifest_path(var_name)) as handle:
        return campaign.check_manifest(json.load(handle), VBS)


def run_condor_batch(batch_index, var_name):
    manifest = load_stage2_manifest(var_name)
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
            configure_range_reads(tree, batch["entry_range"], "Data" in batch["nickname"], VBS)
            rates = {tag: _load_fake_rate_histograms(_fake_rate_path(tag)) for tag in FR_TAG_CHOICES}
            results = estimateZX_for_tags(tree, batch["nickname"], rates, batch["file_genEventSumw"],
                                          var_name, tuple(batch["entry_range"]))
            for tag, hists in results.items():
                _write_estimateZX_partial(hists, batch["nickname"], var_name,
                                          PARTIAL_ESTIMATE_DIR, batch["suffix"], fr_tag=tag)
        finally:
            f.Close()
        return
    mc_genEventSumw = None
    if batch["nickname"] != "Data":
        mc_genEventSumw = manifest.get("campaign_genEventSumw", {}).get(
            batch["nickname"]
        )
        if mc_genEventSumw is None:
            raise RuntimeError(
                "Manifest missing campaign_genEventSumw for %s — re-run "
                "--write-condor-submit for stage 2"
                % batch["nickname"]
            )

    for fr_tag in FR_TAG_CHOICES:
        fake_rate_path = _fake_rate_path(fr_tag)
        if not os.path.isfile(fake_rate_path):
            raise RuntimeError(
                "Missing %s — run stage-1 ptl3 merge + WZremoval_from_FR_comp.py first"
                % fake_rate_path
            )
        print(
            "Condor batch %d/%d: sample %s, fr_tag %s, suffix %s, %d chunks"
            % (
                batch_index,
                len(manifest["batches"]) - 1,
                batch["nickname"],
                fr_tag,
                batch["suffix"],
                len(batch["chunks"]),
            )
        )
        out_path = estimateZXChunkBatch(
            fake_rate_path,
            batch["chunks"],
            batch["nickname"],
            PARTIAL_ESTIMATE_DIR,
            batch["suffix"],
            mc_genEventSumw=mc_genEventSumw,
            varName=var_name,
            fr_tag=fr_tag,
        )
        print("Wrote partial output: %s" % out_path)


def merge_stage2_partials(var_name):
    os.makedirs(FINAL_ESTIMATE_DIR, exist_ok=True)
    manifest = load_stage2_manifest(var_name)
    for fr_tag in FR_TAG_CHOICES:
        fake_rate_path = _fake_rate_path(fr_tag)
        if not os.path.isfile(fake_rate_path):
            raise RuntimeError("Missing %s" % fake_rate_path)
        for nickname in STAGE2_SAMPLES:
            expected = [
                os.path.join(PARTIAL_ESTIMATE_DIR, batch["partial_files"][fr_tag])
                for batch in manifest["batches"]
                if batch["nickname"] == nickname
            ]
            if not expected:
                raise RuntimeError(
                    "Manifest %s has no batches for sample %s"
                    % (_manifest_path(var_name), nickname)
                )
            partial_paths = merge_estimateZX_partials(
                PARTIAL_ESTIMATE_DIR,
                nickname,
                fake_rate_path,
                final_dir=FINAL_ESTIMATE_DIR,
                varName=var_name,
                fr_tag=fr_tag,
                partial_paths=expected,
            )
            print(
                "Merged %d partial files for %s -> %s in %s"
                % (
                    len(partial_paths),
                    nickname,
                    _estimate_output_name(nickname, var_name, fr_tag),
                    FINAL_ESTIMATE_DIR,
                )
            )


def write_condor_submit_files(var_name, chunks_per_job=2):
    manifest = write_stage2_manifest(var_name, chunks_per_job)
    write_batch_submission(2, var_name, manifest, CONDOR_DIR)
    print("Each job writes partials for all FR variants: %s" % ", ".join(FR_TAG_CHOICES))


if __name__ == "__main__":
    args = parse_stage_args(2)
    if args.write_condor_submit:
        print(f"\n=== Stage 2 Condor submit: {args.var} ===")
        write_condor_submit_files(args.var, args.chunks_per_job)
    elif args.condor_batch is not None:
        run_condor_batch(args.condor_batch, args.var)
    elif args.merge_partials:
        print(f"\n=== Merge stage-2 partials: {args.var} ===")
        merge_stage2_partials(args.var)
    else:
        raise RuntimeError("Use --write-condor-submit for the configured inputs.")
