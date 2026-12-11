"""Compare a short merged stage-1 range with a reference checkout, on a worker."""
import argparse
import importlib.util
import time
from pathlib import Path

import ROOT

import analyzeZX
from main_FR_CR import load_stage1_manifest


def measure(module, batch, variable, bounds, optimized):
    source = ROOT.TFile.Open(batch["chunks"][0], "READ")
    if not source or source.IsZombie():
        raise RuntimeError("Cannot open " + batch["chunks"][0])
    try:
        tree = source.Get("Events")
        start = time.monotonic()
        before = source.GetBytesRead()
        if optimized:
            analyzeZX.configure_range_reads(tree, bounds, module._is_data_nickname(batch["nickname"]),
                                            module.VBS, variable)
        hists = module.analyzeZX(tree, batch["nickname"], variable, write_output=False,
                                 mc_genEventSumw=batch["file_genEventSumw"], entry_range=bounds)
        print("%s: %.2f seconds, %.2f MiB read" %
              ("Optimized" if optimized else "Reference", time.monotonic() - start,
               (source.GetBytesRead() - before) / 2**20), flush=True)
        return hists
    finally:
        source.Close()


def compare(reference, result):
    if reference.keys() != result.keys():
        raise ValueError("Histogram keys differ")
    for key in reference:
        old, new = reference[key], result[key]
        if not isinstance(old, list):
            old, new = [old], [new]
        if len(old) != len(new):
            raise ValueError("Histogram list length differs for " + key)
        for left, right in zip(old, new):
            if (left.GetName(), left.GetEntries(), left.GetNcells()) != (
                    right.GetName(), right.GetEntries(), right.GetNcells()):
                raise ValueError("Histogram metadata differs for " + key)
            for i in range(left.GetNcells()):
                if (left.GetBinContent(i), left.GetBinError(i)) != (
                        right.GetBinContent(i), right.GetBinError(i)):
                    raise ValueError("%s (%s) differs in bin %d" % (key, left.GetName(), i))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Previous analyzeZX.py")
    parser.add_argument("--var", default="ptl3", choices=("ptl3", "ptl3wide", "mZ1", "mEt", "mEtZWindow"))
    parser.add_argument("--sample", default="ZZ")
    parser.add_argument("--entries", type=int, default=10000)
    args = parser.parse_args()
    if args.entries <= 0:
        parser.error("--entries must be positive")
    ROOT.gROOT.SetBatch(True)
    ROOT.TH1.AddDirectory(False)
    spec = importlib.util.spec_from_file_location("reference_analyzeZX", args.reference)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    if reference.VBS != analyzeZX.VBS:
        raise ValueError("Reference and optimized workers use different analysis modes")
    batches = load_stage1_manifest(args.var)["batches"]
    batch = next(b for b in batches if b["nickname"] == args.sample and "entry_range" in b)
    start, stop = batch["entry_range"]
    bounds = (start, min(start + args.entries, stop))
    print(batch["chunks"][0], args.var, bounds, flush=True)
    baseline = measure(reference, batch, args.var, bounds, False)
    result = measure(analyzeZX, batch, args.var, bounds, True)
    compare(baseline, result)
    print("PASS: histogram entries, bin contents and errors agree, including flow bins.")


if __name__ == "__main__":
    main()
