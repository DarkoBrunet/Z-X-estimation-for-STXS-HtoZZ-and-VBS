import analyzeZX as campaign
if __name__ == "__main__":
    campaign.run_selected_years()

import os

import ROOT

from analyzeZX import VBS, stage1_fr_path, divide_fake_rate

_, STAGE1_DIR, _ = campaign.stage_directories(VBS)


def _write_wz_removed(data_path, wz_path, out_path, required=False):
    if not os.path.isfile(data_path) or not os.path.isfile(wz_path):
        if required:
            raise RuntimeError("Missing input(s): %s, %s" % (data_path, wz_path))
        print("Skipping WZ removal, missing %s or %s" % (data_path, wz_path))
        return

    data_file = ROOT.TFile(data_path, "READ")
    wz_file = ROOT.TFile(wz_path, "READ")

    rates = []
    for name in campaign.FR_HIST_NAMES.values():
        numerator = campaign.clone_required(data_file, name + "_n")
        denominator = campaign.clone_required(data_file, name + "_d")
        numerator.Add(campaign.clone_required(wz_file, name + "_n"), -1)
        denominator.Add(campaign.clone_required(wz_file, name + "_d"), -1)
        divide_fake_rate(numerator, denominator)
        numerator.SetName(name)
        rates.append(numerator)

    out_file = campaign.create_root(out_path)
    ROOT.TNamed("FR_stat_method", "nested_v1").Write()
    for rate in rates:
        rate.Write()

    data_file.Close()
    wz_file.Close()
    out_file.Close()
    print("Wrote %s" % out_path)


print("WZ removal stage-1 directory: %s (VBS=%s)" % (STAGE1_DIR, VBS))

_write_wz_removed(
    campaign.year_path(STAGE1_DIR, "Hist_Data_ptl3_Data.root"),
    campaign.year_path(STAGE1_DIR, "Hist_MC_ptl3_WZ.root"),
    campaign.year_path(STAGE1_DIR, "Hist_Data_ptl3_WZremoved.root"),
    required=True,
)

for tag in ("eq0j", "eq1j", "ge1j", "ge2j"):
    _write_wz_removed(
        stage1_fr_path(STAGE1_DIR, "Data", "ptl3", "Data", tag),
        stage1_fr_path(STAGE1_DIR, "MC", "ptl3", "WZ", tag),
        stage1_fr_path(STAGE1_DIR, "Data", "ptl3", "WZremoved", tag, for_output=True),
    )
