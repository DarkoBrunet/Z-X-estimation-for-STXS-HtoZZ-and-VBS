import analyzeZX as campaign
if __name__ == "__main__":
    campaign.run_selected_years()

import ROOT
import os
import sys

from analyzeZX import VBS
from estimateZX import build_sr_histograms

HTOZZ_EOS_DIR = campaign.HTOZZ_DIR
VBS_EOS_DIR = campaign.VBS_DIR
ANALYSIS_EOS_DIR = VBS_EOS_DIR if VBS else HTOZZ_EOS_DIR
# VBS estimates sit in ROOT_FILES/; H->ZZ uses stage2/.
STAGE2_DIR = (
    os.path.join(ANALYSIS_EOS_DIR, "ROOT_FILES")
    if VBS
    else os.path.join(ANALYSIS_EOS_DIR, "stage2")
)
# Final Z+X bin-by-bin combination (SR_tot = SR_3P1F - SR_2P2F). Not a
# separate numbered stage; its inputs/outputs live under stage 2.
FINAL_NUMBERS_DIR = os.path.join(STAGE2_DIR, "final_numbers")
os.makedirs(FINAL_NUMBERS_DIR, exist_ok=True)


class _Tee(object):
    """Mirror terminal output to a text file."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, message):
        for stream in self.streams:
            stream.write(message)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


_original_stdout = sys.stdout
_output_txt_path = campaign.year_path(FINAL_NUMBERS_DIR, "estimate_final_numbers.txt")
_output_txt = open(_output_txt_path, "w")
sys.stdout = _Tee(_original_stdout, _output_txt)

def _resolve_estimate_file(basename):
    basename = campaign.year_path(basename)
    for filename in (basename, basename + ".root"):
        path = os.path.join(STAGE2_DIR, filename)
        if os.path.isfile(path):
            return path
    raise RuntimeError("Missing estimate file: %s" % basename)


_output_root_path = campaign.year_path(FINAL_NUMBERS_DIR, "estimate_final_numbers.root")
_output_root = campaign.create_root(_output_root_path)
for tag in campaign.VBS_FR_TAGS if VBS else ("nominal",):
    tag_suffix = "" if tag == "nominal" else "_" + tag
    _estimate_path = _resolve_estimate_file("estimateZXData" + tag_suffix)
    _zz_path = _resolve_estimate_file("estimateZXZZ" + tag_suffix)

    _fileData = ROOT.TFile(_estimate_path, "READ")
    _fileZZ = ROOT.TFile(_zz_path, "READ")
    for category in campaign.VBS_CATEGORIES if VBS else (None,):
        hist_prefix = campaign.category_prefix(category)
        if VBS:
            print("--------- %s, %s FR ---------" % (category, tag))
        h2, h3, totals, errors = build_sr_histograms(_fileData, _fileZZ, category)
        suffixes = ("", "_4e", "_4mu", "_2e2mu", "_2mu2e")

        for label, source in (("Data", _fileData), ("ZZ", _fileZZ)):
            print("------------3P1F %s-----------------" % label)
            for suffix in suffixes:
                hist = source.Get(hist_prefix + "h1D_m4l_SR_3P1F" + suffix)
                prefix = "h1D_m4l" if label == "Data" else "ZZ"
                print("%s_SR_3P1F%s = %s" % (prefix, suffix, hist.Integral()))

        print("--------Final Z+X estimates----------")
        _output_root.cd()
        for name, group in (("2P2F", h2), ("3P1F", h3), ("tot", totals)):
            for suffix in suffixes:
                hist = group[suffix]
                print("h1D_m4l_SR_%s%s = %s" % (name, suffix, hist.Integral()))
                key = "3P1F_ZZsub" if name == "3P1F" else name
                hist.Write(hist_prefix + "h1D_m4l_SR_" + key + suffix + tag_suffix)
            print("--------------------------------")

        for suffix in suffixes:
            cr, fr, stat = errors[suffix]
            print("SR_tot%s = %.4f +/- %.4f (CR incl. ZZ: %.4f, FR: %s)" %
                  (suffix, totals[suffix].Integral(), stat, cr,
                   "%.4f" % fr if fr is not None else "unavailable"))

        # Recompute the hybrid estimate in each observable's own bins.
        if VBS:
            for observable in campaign.VBS_OBSERVABLES:
                h2, h3, totals, _ = build_sr_histograms(_fileData, _fileZZ, category, observable)
                for key, group in (("2P2F", h2), ("3P1F_ZZsub", h3), ("tot", totals)):
                    for suffix, hist in group.items():
                        hist.Write(campaign.zx_key(category, observable, key, suffix[1:] or "all", tag))

    _fileData.Close()
    _fileZZ.Close()
_output_root.Close()

print("Wrote %s" % _output_txt_path)
print("Wrote %s" % _output_root_path)

sys.stdout = _original_stdout
_output_txt.close()