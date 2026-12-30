import ROOT
import glob
import math
import os
import re
import numpy as np
import yaml
from MC_composition import PartOriginFromFlav


def _load_campaigns():
    path = os.path.join(os.path.dirname(__file__), "configure_campaigns.yaml")
    with open(path) as handle:
        config = yaml.safe_load(handle)
    years = config["years"]
    if (not isinstance(years, list) or not years or len(set(years)) != len(years)
            or any(type(year) is not int or year not in config["campaigns"] for year in years)):
        raise ValueError("Select distinct years from 2022, 2023 and 2024")
    if any(config[key] not in ("HtoZZ", "VBS") for key in ("mode", "composition_mode") if key in config):
        raise ValueError("mode must be HtoZZ or VBS")
    if type(config["entries_per_job"]) is not int or config["entries_per_job"] < 1:
        raise ValueError("entries_per_job must be a positive integer")
    for year in years:
        settings = config["campaigns"][year]
        lumi = settings["lumi_pb"]
        # All data periods are read together, so omitting an MC era would bias normalization.
        expected = {2022: {"2022", "2022EE"}, 2023: {"2023preBPix", "2023postBPix"},
                    2024: {"2024"}}
        if set(lumi) != expected[year] or any(
                type(pb) not in (int, float) or not math.isfinite(pb) or pb <= 0
                for pb in lumi.values()):
            raise ValueError(f"Invalid era or luminosity for {year}")
        if settings["layout"] not in ("merged", "chunks") or not os.path.isabs(settings["input"]):
            raise ValueError(f"Invalid layout or input path for {year}")
        dy = settings["dy"]
        if (not isinstance(dy, list) or not dy or len(set(dy)) != len(dy)
                or (dy != ["DYJetsToLL"] and not set(dy) <= {"DYJetsTo2E", "DYJetsTo2Mu", "DYJetsTo2Tau"})):
            raise ValueError(f"Choose inclusive DY or distinct split DY samples for {year}")
    return config


CONFIG = _load_campaigns()
YEARS = CONFIG["years"]
YEAR = int(os.environ.get("ZX_JOB_YEAR", YEARS[0]))
if YEAR not in YEARS:
    raise RuntimeError("Requested year is disabled in configure_campaigns.yaml")
CAMPAIGN = CONFIG["campaigns"][YEAR]
INPUT_DIR = CAMPAIGN["input"].rstrip("/")
LUMI_PB = CAMPAIGN["lumi_pb"]
PRODUCTION = os.path.basename(INPUT_DIR)
LUMI_LABEL = f"{YEAR}, {sum(LUMI_PB.values()) / 1000.0:g} fb^{{-1}} (13.6 TeV)"
EOS = "/eos/user/b/brunetd"
VBS_DIR = os.path.join(EOS, "ZpXVBS%d_results" % YEAR)
HTOZZ_DIR = os.path.join(EOS, "ZplusXpython_HtoZZ%d" % YEAR)


def stage_directories(vbs):
    """Return the archive and both stage directories for the requested mode."""
    if vbs:
        root_files = os.path.join(VBS_DIR, "ROOT_FILES")
        return VBS_DIR, root_files, root_files
    return HTOZZ_DIR, os.path.join(HTOZZ_DIR, "stage1"), os.path.join(HTOZZ_DIR, "stage2")


def year_path(*parts):
    """Prefix the basename only, leaving EOS directories and ROOT keys unchanged."""
    directory, name = os.path.split(os.path.join(*parts))
    return os.path.join(directory, f"{YEAR}_{name}")


def resolve_estimate_file(directory, basename):
    basename = year_path(basename)
    for filename in (basename, basename + ".root"):
        path = os.path.join(directory, filename)
        if os.path.isfile(path):
            return path
    raise RuntimeError("Missing estimate file: %s" % basename)


def create_root(path):
    # The file title records provenance without adding non-histogram keys.
    return ROOT.TFile.Open(path, "RECREATE", f"{YEAR} {PRODUCTION}")


def save_plot(canvas, path):
    path = year_path(path)
    if path.endswith(".root"):
        with ROOT.TDirectory.TContext(), create_root(path) as output:
            output.WriteTObject(canvas, canvas.GetName())
    else:
        canvas.SaveAs(path)


def run_selected_years():
    """Run this command once per year before opening any output files."""
    if len(YEARS) == 1 or "ZX_JOB_YEAR" in os.environ:
        return
    import subprocess
    import sys
    for year in YEARS:
        subprocess.run([sys.executable] + sys.argv, check=True,
                       env=dict(os.environ, ZX_JOB_YEAR=str(year)))
    raise SystemExit(0)


def condor_dir(vbs):
    mode = "VBS" if vbs else "HtoZZ"
    if os.environ.get("ZX_JOB_MODE", mode) != mode:
        raise RuntimeError("Analysis mode changed since Condor submission")
    return "condor_htozz" if YEAR == 2024 else f"condor_{YEAR}_{mode}"


def check_manifest(manifest, vbs):
    if (manifest.get("year") != YEAR or manifest.get("vbs") != vbs
            or manifest.get("production") != PRODUCTION or manifest.get("lumi_pb") != LUMI_PB):
        raise RuntimeError("Wrong year, production, mode or luminosity in batch manifest")
    if "campaign" in manifest and manifest["campaign"] != CAMPAIGN:
        raise RuntimeError("Input configuration changed since submission")
    if vbs and manifest.get("varName") == "ptl3":
        # Older manifests always booked the full set.
        if manifest.get("observables", list(_ALL_VBS_OBSERVABLES)) != list(VBS_OBSERVABLES):
            raise RuntimeError("VBS observables differ from the submitted batch manifest")
    return manifest


def mc_lumi(path):
    # overallEventWeight includes the cross section. All ranges and chunks of
    # a physical MC sample share its generator-weight sum within one era.
    if len(LUMI_PB) == 1:
        return next(iter(LUMI_PB.values()))
    for era, lumi in LUMI_PB.items():
        if "/" + era + "/" in path:
            return lumi
    raise ValueError(f"Unknown {YEAR} MC era in " + path)


def merged_patterns():
    samples = {
        "DY50": CAMPAIGN["dy"],
        "TT": ["TTto2L2Nu"], "WZ": ["WZto3LNu"], "ZZ": ["ZZTo4l"],
        "HZZ": ["*H125"], "ggZZ": ["ggTo*_Contin_MCFM701"],
    }
    suffix = "_Chunk[0-9]*/ZZ4lAnalysis.root" if CAMPAIGN["layout"] == "chunks" else "/ZZ4lAnalysis.root"
    patterns = {key: [era + "/" + name + suffix for era in LUMI_PB for name in names]
                for key, names in samples.items()}
    patterns["Data"] = [f"Data{YEAR}/*" + suffix]
    return patterns


ELECTRON_ETA_BOUNDARY = 1.479


# VBS mode
# ----------------------------------------------------------------------------
# Only the four-lepton CRs and SR use vbs_categories. Z+1L keeps its own jet cuts.
# When VBS is True the m4l histograms are also re-booked to the VBS range.
VBS = CONFIG["mode"] == "VBS"
COMPOSITION_VBS = CONFIG.get("composition_mode", CONFIG["mode"]) == "VBS"

# VBS selection cut values (ZZjj inclusive, following the VBS analysis note).
VBS_MZ_LOW = 60.0
VBS_MZ_HIGH = 120.0
VBS_M4L_MIN = 180.0
VBS_JET_PT_MIN = 30.0
VBS_JET_ETA_MAX = 4.7
VBS_MJJ_MIN = 120.0
VBS_NJET_MIN = 2
# Z+1L only: tight jet ID + tight lepton veto.
VBS_JET_ID = 6

VBS_FR_JET_THRESHOLDS = [
    ("ge1j", 1),
    ("ge2j", 2),
]
# mZ1 diagnostics use the same cleaned jets, in either analysis mode.
# Inclusive stays in the existing untagged histograms.
MZ1_JET_CATEGORIES = [
    ("eq0j", 0, 0),
    ("eq1j", 1, 1),
    ("ge1j", 1, None),
    ("eq2j", 2, 2),
    ("ge2j", 2, None),
]


PTL3_JET_CATEGORIES = [
    ("eq0j", 0, 0),
    ("eq1j", 1, 1),
    ("ge1j", 1, None),
    ("ge2j", 2, None),
]


def stage1_fr_path(directory, kind, variable, sample, tag=None, *, for_output=False):
    """Read tagged FR files from either naming convention in the selected archive."""
    prefix = year_path("Hist_%s_%s" % (kind, variable))
    if tag in (None, "nominal"):
        return os.path.join(directory, "%s_%s.root" % (prefix, sample))
    suffix = "%s_%s.root" % (tag, sample)
    path = os.path.join(directory, "%s_%s" % (prefix, suffix))
    if not for_output and not os.path.isfile(path):
        legacy = os.path.join(directory, "%s_VBSFR_%s" % (prefix, suffix))
        if os.path.isfile(legacy):
            return legacy
    return path


def _fr_jet_categories(varName):
    if varName in ("mZ1", "mEt", "mEtZWindow"):
        return MZ1_JET_CATEGORIES
    if varName in ("ptl3", "ptl3wide"):
        return PTL3_JET_CATEGORIES
    return [(tag, min_jets, None) for tag, min_jets in VBS_FR_JET_THRESHOLDS]

FR_HIST_NAMES = {
    "h1D_FRel_EB": "Data_FRel_EB",
    "h1D_FRel_EE": "Data_FRel_EE",
    "h1D_FRmu_EB": "Data_FRmu_EB",
    "h1D_FRmu_EE": "Data_FRmu_EE",
}
_FR_RAW_KEYS = list(FR_HIST_NAMES) + [key + "_d" for key in FR_HIST_NAMES]


def _delta_r(eta1, phi1, eta2, phi2):
    deta = eta1 - eta2
    # |delta phi| folded into [0, pi] via acos(cos(.)) to avoid 2pi wrapping
    dphi = math.acos(max(-1.0, min(1.0, math.cos(phi1 - phi2))))
    return math.sqrt(deta * deta + dphi * dphi)


def _chunk_dirname(chunk_path):
    path = chunk_path
    if path.startswith("root://"):
        path = re.sub(r"^root://[^/]+/*", "/", path)
    return os.path.basename(os.path.dirname(path))


def _cleaned_jet_indices(event):
    """Indices passing the inclusive CJLST mask and our jet cuts."""
    for ij in range(event.nJet):
        if event.Jet_pt[ij] <= VBS_JET_PT_MIN or abs(event.Jet_eta[ij]) >= VBS_JET_ETA_MAX:
            continue
        if VBS_JET_ID is not None and event.Jet_jetId[ij] != VBS_JET_ID:
            continue
        if event.Jet_ZZMask[ij] == 0:
            yield ij


def _vbs_jet_pt_min(abs_eta):
    if 2.5 < abs_eta < 3.0 or (YEAR in (2022, 2023) and abs_eta >= 3.0):
        return 50.0
    return VBS_JET_PT_MIN


# The selections overlap. Preserve the existing unprefixed baseline ROOT keys.
# Minimum dijet mass [GeV] and absolute eta separation, baseline first.
VBS_CATEGORY_CUTS = {
    "VBSincl": (VBS_MJJ_MIN, 0.0),
    "VBSloose": (400.0, 2.4),
    "VBStight": (1000.0, 2.4),
}
VBS_CATEGORIES = tuple(VBS_CATEGORY_CUTS)
VBS_LEPTON_PT_MIN = (20., 10., 10., 5.)
VBS_LEPTON_ETA_MAX = 2.5
VBS_FR_TAGS = ("nominal", "ge1j", "ge2j")
VBS_DEFAULT_FR = "ge2j"
VBS_CHANNELS = ("4e", "4mu", "2e2mu", "2mu2e")
VBS_PLOT_CHANNELS = ("all",)  # Add individual channels here or use --channels.
VBS_PLOT_FORMATS = ("pdf", "png")


def category_prefix(category):
    return category + "_" if category and category != VBS_CATEGORIES[0] else ""


def transfer_dir(base, tag, category):
    # Preserve the historical inclusive transfer paths.
    return os.path.join(base, tag, category) if category_prefix(category) else os.path.join(base, tag)


def zx_key(category, observable, component, channel, tag):
    suffix = "" if channel == "all" else "_" + channel
    fr = "" if tag == "nominal" else "_" + tag
    return f"{category_prefix(category)}h1D_{observable}_SR_{component}{suffix}{fr}"


# Additional four-lepton observables, in the binning of nano2hists.py.
# Keep the original m4l spectrum alongside the narrower ZZ_mass histogram.
# 261127_MuMVA lacks the JJVBF_BKG and JJQCD_BKG MCFM probabilities
# needed for MELA_EWK_log, MELA_QCD_log and ratio_EW_EWpQCD. The stored
# KD and JHUGen signal probabilities cannot substitute for those inputs.
# Defer nExtraLep (reference counts ZZ candidates via .size(), no agreed CR
# equivalent) and dR_lep5_Jet{1,2} (the candidate has only four leptons).
VBS_LEPTON_ROLES = ("Z1l1", "Z1l2", "Z2l1", "Z2l2")
_VBS_RANKS = ("leading", "sublead", "third", "forth")
_ALL_VBS_OBSERVABLES = {
    "ZZ_mass": (60, 0, 600), "ZZ_KD": (50, 0, 1),
    "Z1_mass": (60, 60, 120), "Z2_mass": (60, 60, 120),
    "FSLFO": (4, 0, 4), "nLeptons": (10, -1, 9),
    "Lepton_pt": (60, 0, 300), "Lepton_eta": (120, -6, 6),
    "nJets": (10, -0.5, 9.5), "nJetGood": (10, -0.5, 9.5),
    "mj1j2": (60, 0, 1200), "absdetajj": (80, 0, 8),
    "j1j2eta_product": (100, -10, 10),
    "ZZ_Muon_minmvaLowPt": (40, -1, 1),
    **{"ZZ_" + rank + "Lepton_pt": (60, 0, 300) for rank in _VBS_RANKS},
    **{"absZZ_Lepton%d_eta" % i: (60, 0, 6) for i in range(4)},
    **{role + "_pt": (60, 0, 600) for role in VBS_LEPTON_ROLES},
    **{role + "_eta": (50, -2.5, 2.5) for role in VBS_LEPTON_ROLES},
    **{role + "_phinorm": (50, -1, 1) for role in VBS_LEPTON_ROLES},
    **{"ZZ_" + rank + "Mu_pt": (60, 0, 300) for rank in _VBS_RANKS[:2]},
    **{"ZZ_" + rank + "Mu_eta": (48, -2.4, 2.4) for rank in _VBS_RANKS[:2]},
    **{"j%d_pt" % j: (60, 0, 600) for j in (1, 2)},
    **{"j%d_eta" % j: (120, -6, 6) for j in (1, 2)},
    **{"absetaj%d" % j: (60, 0, 6) for j in (1, 2)},
    **{"dR_lep%d_Jet%d" % (i, j): (50, 0, 5) for i in range(1, 5) for j in (1, 2)},
}


STAGE1_VARIABLES = ("ptl3", "mZ1", "mEt", "mEtZWindow", "ptl3wide")


def _configured_observables():

    path = os.path.join(os.path.dirname(__file__), "configure_observables.yaml")
    with open(path) as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict) or set(config) != {"stage1", "vbs_four_lepton"}:
        raise ValueError(f"{path}: expected stage1 and vbs_four_lepton")
    stage1 = _select_names(config["stage1"], STAGE1_VARIABLES, "stage1")
    names = _select_names(config["vbs_four_lepton"], ("m4l", *_ALL_VBS_OBSERVABLES),
                          "vbs_four_lepton")
    return stage1, {name: bins for name, bins in _ALL_VBS_OBSERVABLES.items() if name in names}


def _select_names(names, available, section):
    path = "configure_observables.yaml " + section
    if names == "all":
        return available
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise ValueError(f"{path}: use all or a nonempty list of observable names")
    unknown = set(names) - set(available)
    if unknown:
        raise ValueError(f"{path}: unknown observables {sorted(unknown)}")
    if len(names) != len(set(names)):
        raise ValueError(f"{path}: duplicate observable names")
    return tuple(names)


CONFIGURED_STAGE1, VBS_OBSERVABLES = _configured_observables()
_NEED_JET_DR = any(name.startswith("dR_lep") for name in VBS_OBSERVABLES)


def same_axis(first, second):
    # The four-lepton spectra all use uniform binning.
    def axis(hist):
        x = hist.GetXaxis()
        return hist.GetNbinsX(), x.GetXmin(), x.GetXmax(), tuple(x.GetXbins())
    return axis(first) == axis(second)


def vbs_axis(hist, obs):
    labels = {
        "ZZ_mass": "m_{4l} [GeV]", "m4l": "m_{4l} [GeV]", "ZZ_KD": "KD",
        "Z1_mass": "m_{Z1} [GeV]", "Z2_mass": "m_{Z2} [GeV]",
        "mj1j2": "m_{jj} [GeV]", "absdetajj": "|#Delta#eta_{jj}|",
        "j1j2eta_product": "#eta_{j1} #eta_{j2}", "FSLFO": "Final state",
        "nJets": "Cleaned jets (p_{T} > 30 GeV)", "nJetGood": "Selected jets",
        "nLeptons": "Reconstructed leptons", "ZZ_Muon_minmvaLowPt": "Minimum muon LowPtMVA",
    }
    axis = hist.GetXaxis()
    if obs == "FSLFO":
        for i, ch in enumerate(VBS_CHANNELS, 1):
            axis.SetBinLabel(i, ch.replace("mu", "#mu"))
    title = labels.get(obs, obs.replace("ZZ_", "").replace("_", " "))
    if obs.endswith("_pt"):
        title = title[:-3] + " p_{T} [GeV]"
    elif obs.endswith("_phinorm"):
        title = title[:-8] + " #phi/#pi"
    elif obs.startswith("dR_"):
        title = "#DeltaR " + title[3:]
    elif obs.startswith("absetaj"):
        title = "|#eta_{j%s}|" % obs[-1]
    elif obs.startswith("absZZ_"):
        title = "|#eta|, candidate lepton %d" % (int(obs.split("_")[1][-1]) + 1)
    elif obs.endswith("_eta"):
        title = title[:-4] + " #eta"
    axis.SetTitle(title)
    hist.GetYaxis().SetTitle("Leptons / bin" if obs in ("Lepton_pt", "Lepton_eta") else "Events / bin")


def _vbs_jet_categories(event, values=None, leptons=()):
    # Keep the first two surviving jets in NanoAOD order, as in nano2hists.
    # Apply the eta acceptance to this pair before considering any other jets.
    jets = []
    n_good = 0
    for i in range(event.nJet):
        if event.Jet_ZZMask[i] != 0:
            continue
        eta = event.Jet_eta[i]
        if event.Jet_pt[i] <= _vbs_jet_pt_min(abs(eta)):
            continue
        n_good += 1
        if n_good > VBS_NJET_MIN:
            continue
        if abs(eta) >= VBS_JET_ETA_MAX:
            return ()
        jets.append(ROOT.Math.PtEtaPhiMVector(
            event.Jet_pt[i], eta, event.Jet_phi[i], event.Jet_mass[i]))
        if values is None and len(jets) == VBS_NJET_MIN:
            break
    if len(jets) < VBS_NJET_MIN:
        return ()
    j1, j2 = jets
    mjj = (j1 + j2).M()
    if j1.Eta() * j2.Eta() >= 0:
        return ()
    if values is not None:
        # PyROOT can expose a byte counter as a character. Fill the numeric
        # jet bin, otherwise TH1.Fill interprets the character as a bin label.
        n_cleaned = event.nCleanedJetsPt30
        if isinstance(n_cleaned, (str, bytes)):
            n_cleaned = ord(n_cleaned)
        values.update(nJets=int(n_cleaned), nJetGood=n_good, mj1j2=mjj,
                      absdetajj=abs(j1.Eta() - j2.Eta()), j1j2eta_product=j1.Eta() * j2.Eta())
        for j, jet in enumerate(jets, 1):
            values["j%d_pt" % j] = jet.Pt()
            values["j%d_eta" % j] = jet.Eta()
            values["absetaj%d" % j] = abs(jet.Eta())
            if not _NEED_JET_DR:
                continue
            for i, (_, eta, phi) in enumerate(leptons, 1):
                # Match nano2hists' unwrapped phi subtraction for these plots only.
                values["dR_lep%d_Jet%d" % (i, j)] = math.hypot(eta - jet.Eta(), phi - jet.Phi())
    gap = abs(j1.Eta() - j2.Eta())
    return tuple(cat for cat, (mass_min, gap_min) in VBS_CATEGORY_CUTS.items()
                 if mjj > mass_min and gap > gap_min)


def _vbs_lepton(event, idx):
    # Dress once for cuts and plots. The FR lookup uses the original lepton.
    pt, eta = event.Lepton_pt[idx], event.Lepton_eta[idx]
    fsr = (event.Electron_fsrPhotonIdx[idx] if idx < event.nElectron
           else event.Muon_fsrPhotonIdx[idx - event.nElectron])
    if fsr < 0:
        return pt, eta, event.Lepton_phi[idx]
    lep = ROOT.Math.RhoEtaPhiVector(pt, eta, event.Lepton_phi[idx])
    lep += ROOT.Math.RhoEtaPhiVector(event.FsrPhoton_pt[fsr], event.FsrPhoton_eta[fsr],
                                      event.FsrPhoton_phi[fsr])
    return lep.Rho(), lep.Eta(), lep.Phi()


def vbs_categories(event, lep_indices, m4l, mz1, mz2, values=None):
    """Return all passing VBS selections for 2P2F, 3P1F and 4P candidates."""
    # CJLST candidate masses already include associated FSR photons.
    if not (m4l > VBS_M4L_MIN and VBS_MZ_LOW < mz1 < VBS_MZ_HIGH
            and VBS_MZ_LOW < mz2 < VBS_MZ_HIGH):
        return ()
    leptons = [_vbs_lepton(event, idx) for idx in lep_indices]
    if any(abs(lep[1]) >= VBS_LEPTON_ETA_MAX for lep in leptons):
        return ()
    # Rank only pT values, preserving Z pairing and the failing-lepton indices.
    pts = sorted((lep[0] for lep in leptons), reverse=True)
    if not all(pt > cut for pt, cut in zip(pts, VBS_LEPTON_PT_MIN)):
        return ()
    categories = _vbs_jet_categories(event, values if VBS_OBSERVABLES else None, leptons)
    if not categories or values is None or not VBS_OBSERVABLES:
        return categories

    values.update(ZZ_mass=m4l, Z1_mass=mz1, Z2_mass=mz2, nLeptons=event.nLepton)
    ids = [event.Lepton_pdgId[idx] for idx in lep_indices]
    values["FSLFO"] = VBS_CHANNELS.index(four_lepton_channel(ids))
    for i, (pt, eta, phi) in enumerate(leptons):
        role = VBS_LEPTON_ROLES[i]
        values[role + "_pt"] = pt
        values[role + "_eta"] = eta
        values[role + "_phinorm"] = phi / math.pi
        values["absZZ_Lepton%d_eta" % i] = abs(eta)
        values["ZZ_" + _VBS_RANKS[i] + "Lepton_pt"] = pts[i]

    # The reference uses the first two muons in candidate order.
    muons = [i for i, pid in enumerate(ids) if abs(pid) == 13]
    for i, rank in enumerate(_VBS_RANKS[:2]):
        pt, eta = leptons[muons[i]][:2] if i < len(muons) else (-1., -100.)
        values["ZZ_" + rank + "Mu_pt"] = pt
        values["ZZ_" + rank + "Mu_eta"] = eta
    if "ZZ_Muon_minmvaLowPt" in VBS_OBSERVABLES:
        values["ZZ_Muon_minmvaLowPt"] = min(
            (event.Muon_mvaLowPt[lep_indices[i] - event.nElectron] for i in muons), default=1.)
    if "Lepton_pt" not in VBS_OBSERVABLES and "Lepton_eta" not in VBS_OBSERVABLES:
        return categories
    # These two distributions count all reconstructed leptons, including extras.
    all_leps = leptons + [_vbs_lepton(event, i) for i in range(event.nLepton) if i not in lep_indices]
    values["Lepton_pt"] = tuple(lep[0] for lep in all_leps)
    values["Lepton_eta"] = tuple(lep[1] for lep in all_leps)
    return categories


def observable_entries(values):
    for name, value in values.items():
        if name != "m4l" and name not in VBS_OBSERVABLES:
            continue
        for entry in value if isinstance(value, tuple) else (value,):
            yield name, entry


def _n_failed_leptons(event, lep_Hindex):
    """Count leptons failing the tight 4l ID used in CR composition."""
    n_failed = 0
    for k in range(4):
        lep_tight = event.Lepton_ZZFullSel[lep_Hindex[k]]
        idL = event.Lepton_pdgId[lep_Hindex[k]]
        if not (lep_tight and abs(idL) in (11, 13)):
            n_failed += 1
    return n_failed


def four_lepton_channel(idL):
    total = abs(idL[0]) + abs(idL[1]) + abs(idL[2]) + abs(idL[3])
    if total == 44:
        return "4e"
    if total == 52:
        return "4mu"
    if total == 48:
        z2 = abs(idL[2]) + abs(idL[3])
        if z2 == 26:
            return "2e2mu"
        if z2 == 22:
            return "2mu2e"
    return None


def _fill_four_leptons(hists, categories, region, ids, is_data, event, indices, mass, weight, failed, values):
    channel = four_lepton_channel(ids)
    for category in categories:
        prefix = category_prefix(category)
        origins = [hists[prefix + key] for key in _CR_ORIGIN_KEYS]
        for suffix in (("", "_" + channel) if channel else ("",)):
            for name, value in observable_entries(values):
                hists[prefix + "h1D_" + name + "_" + region + suffix].Fill(value, weight)
            section = getattr(CRregion, "_" + region + suffix)
            if failed:
                _fill_cr_origins(origins, section, is_data, event, indices, mass, weight, failed)
            else:
                PartOriginFromFlav(is_data, event, indices, mass, weight,
                                   origins[type_of_fake.Prom][section], origins[type_of_fake.Fake][section],
                                   origins[type_of_fake.BDfake][section], origins[type_of_fake.Conv][section], False)


def m4l_plot_config(vbs=VBS):
    """Common mass binning for control regions, estimates and composition."""
    if vbs:
        return {"nbins": 51, "xmin": 180.0, "xmax": 1200.0, "bin_width": 20.0}
    return {"nbins": 40, "xmin": 70.0, "xmax": 870.0, "bin_width": 20.0}


def _book_fr_histograms(tag, ptl_bins_el, ptl_bins_mu):
    hists = {
        "h1D_FRel_EB": ROOT.TH1D("h1D_FRel_EB_" + tag, "h1D_FRel_EB_" + tag, len(ptl_bins_el) - 1, ptl_bins_el),
        "h1D_FRel_EE": ROOT.TH1D("h1D_FRel_EE_" + tag, "h1D_FRel_EE_" + tag, len(ptl_bins_el) - 1, ptl_bins_el),
        "h1D_FRmu_EB": ROOT.TH1D("h1D_FRmu_EB_" + tag, "h1D_FRmu_EB_" + tag, len(ptl_bins_mu) - 1, ptl_bins_mu),
        "h1D_FRmu_EE": ROOT.TH1D("h1D_FRmu_EE_" + tag, "h1D_FRmu_EE_" + tag, len(ptl_bins_mu) - 1, ptl_bins_mu),
        "h1D_FRel_EB_d": ROOT.TH1D("h1D_FRel_EB_d_" + tag, "h1D_FRel_EB_d_" + tag, len(ptl_bins_el) - 1, ptl_bins_el),
        "h1D_FRel_EE_d": ROOT.TH1D("h1D_FRel_EE_d_" + tag, "h1D_FRel_EE_d_" + tag, len(ptl_bins_el) - 1, ptl_bins_el),
        "h1D_FRmu_EB_d": ROOT.TH1D("h1D_FRmu_EB_d_" + tag, "h1D_FRmu_EB_d_" + tag, len(ptl_bins_mu) - 1, ptl_bins_mu),
        "h1D_FRmu_EE_d": ROOT.TH1D("h1D_FRmu_EE_d_" + tag, "h1D_FRmu_EE_d_" + tag, len(ptl_bins_mu) - 1, ptl_bins_mu),
    }
    for hist in hists.values():
        hist.Sumw2()
    return hists


_ORIGIN_HIST_PREFIXES = ("Hist_conv", "Hist_prompt", "Hist_fakes", "Hist_BDfakes")


def _book_origin_histograms(tag, ptl_bins_el, ptl_bins_mu):
    """Book truth-origin numerator/denominator histograms for one FR jet tag."""
    hists = {}
    for prefix in _ORIGIN_HIST_PREFIXES:
        for index, region in enumerate(_ANALYZEZX_FR_ORDER):
            bins = ptl_bins_el if index < barrel_endcap_region.MB_n else ptl_bins_mu
            nbins = len(bins) - 1
            name = "%s%s_%s" % (prefix, region, tag)
            hists["%s%s" % (prefix, region)] = ROOT.TH1D(
                name, name, nbins, bins
            )
            hists["%s%s" % (prefix, region)].Sumw2()
    return hists


def _flatten_jet_fr_hists(jet_fr_hists):
    flat = {}
    for tag in jet_fr_hists:
        for key in _FR_RAW_KEYS:
            flat["%s_%s" % (key, tag)] = _detach_histogram(jet_fr_hists[tag][key])
    return flat


def _flatten_jet_origin_hists(jet_origin_hists):
    flat = {}
    for tag in jet_origin_hists:
        for key, hist in jet_origin_hists[tag].items():
            flat["%s_%s" % (key, tag)] = _detach_histogram(hist)
    return flat


def _fill_fr_hist_set(hists, idL3, etaL3, FillVar, weight, lep_tight):
    if ((abs(idL3) == 11) and (math.fabs(etaL3) < ELECTRON_ETA_BOUNDARY)):
        hists["h1D_FRel_EB_d"].Fill(FillVar, weight)
        if lep_tight:
            hists["h1D_FRel_EB"].Fill(FillVar, weight)

    if ((abs(idL3) == 11) and (math.fabs(etaL3) >= ELECTRON_ETA_BOUNDARY)):
        hists["h1D_FRel_EE_d"].Fill(FillVar, weight)
        if lep_tight:
            hists["h1D_FRel_EE"].Fill(FillVar, weight)

    if ((abs(idL3) == 13) and (math.fabs(etaL3) < 1.2)):
        hists["h1D_FRmu_EB_d"].Fill(FillVar, weight)
        if lep_tight:
            hists["h1D_FRmu_EB"].Fill(FillVar, weight)

    if ((abs(idL3) == 13) and (math.fabs(etaL3) > 1.2)):
        hists["h1D_FRmu_EE_d"].Fill(FillVar, weight)
        if lep_tight:
            hists["h1D_FRmu_EE"].Fill(FillVar, weight)


def _fill_origin_hist_set(
    hists, isData, event, lep_Hindex, region_d, region_n,
    FillVar, weight, passes_numerator
):
    """Fill one jet-tagged truth-origin FR denominator and numerator."""
    region_d_name = _ANALYZEZX_FR_ORDER[region_d]
    region_n_name = _ANALYZEZX_FR_ORDER[region_n]
    PartOriginFromFlav(
        isData, event, lep_Hindex, FillVar, weight,
        hists["Hist_prompt" + region_d_name],
        hists["Hist_fakes" + region_d_name],
        hists["Hist_BDfakes" + region_d_name],
        hists["Hist_conv" + region_d_name],
        False,
    )
    if passes_numerator:
        PartOriginFromFlav(
            isData, event, lep_Hindex, FillVar, weight,
            hists["Hist_prompt" + region_n_name],
            hists["Hist_fakes" + region_n_name],
            hists["Hist_BDfakes" + region_n_name],
            hists["Hist_conv" + region_n_name],
            False,
        )


def _fill_cr_origins(
    cr_hists, cr_region, isData, event, lep_Hindex, fill_value, weight,
    lepton_positions
):
    """Fill one CR origin entry for each failing Z2 lepton.

    Z2 lepton 3 is not guaranteed to be the failing lepton: NanoAOD orders
    the two Z2 leptons by charge, not by tight-ID status. Therefore, 3P1F
    must classify whichever Z2 lepton actually fails, while 2P2F must count
    both failing leptons. Always using lepton 3 would sometimes classify the
    passing lepton in 3P1F and would discard half of the 2P2F information.

    Each failing lepton is filled with weight/N (N = number of failing Z2
    leptons in this event) so a 2P2F event with two failing leptons still
    contributes exactly one event's worth of weight in total -- matching the
    single per-event fill of h1D_m4l_2P2F/3P1F used elsewhere. Without this,
    2P2F origin histograms (used by CRMatchPlot and the composition
    uncertainty) were exactly double the true yield, since both failing
    leptons were filled at full weight. Splitting the weight leaves the
    Fake:BDfake:Conv *ratio* unchanged (it is a per-event normalization),
    so it does not affect the composition fractions -- only the absolute
    yield used for plotting/closure checks.
    """
    per_lepton_weight = weight / len(lepton_positions)
    for lepton_position in lepton_positions:
        PartOriginFromFlav(
            isData,
            event,
            lep_Hindex,
            fill_value,
            per_lepton_weight,
            cr_hists[type_of_fake.Prom][cr_region],
            cr_hists[type_of_fake.Fake][cr_region],
            cr_hists[type_of_fake.BDfake][cr_region],
            cr_hists[type_of_fake.Conv][cr_region],
            False,
            lepton_position=lepton_position,
        )


_ANALYZEZX_CR_SECTION = [
    "2P2F",
    "2P2F4e",
    "2P2F4mu",
    "2P2F2e2mu",
    "2P2F2mu2e",
    "3P1F",
    "3P1F4e",
    "3P1F4mu",
    "3P1F2e2mu",
    "3P1F2mu2e",
    "4P",
    "4P4e",
    "4P4mu",
    "4P2e2mu",
    "4P2mu2e",
]
_ANALYZEZX_FR_ORDER = ["EB_n", "EB_d", "EE_n", "EE_d", "MB_n", "MB_d", "ME_n", "ME_d"]

_MASS_KEYS = ["h1D_m4l_" + region + suffix
              for region in ("2P2F", "3P1F", "4P")
              for suffix in ("", "_4e", "_4mu", "_2e2mu", "_2mu2e")]
_CR_ORIGIN_KEYS = ("CR_Prom", "CR_Fake", "CR_Conv", "CR_BDfake")


def _mass_prefixes(var_name):
    return tuple(map(category_prefix, VBS_CATEGORIES)) if VBS and var_name == "ptl3" else ("",)


def _four_lepton_specs(var_name):
    cfg = m4l_plot_config()
    axes = {"m4l": (cfg["nbins"], cfg["xmin"], cfg["xmax"])}
    if VBS and var_name == "ptl3":
        axes.update(VBS_OBSERVABLES)
    for prefix in _mass_prefixes(var_name):
        for name, bins in axes.items():
            for key in _MASS_KEYS:
                yield prefix + key.replace("m4l", name), bins


def _mass_keys(var_name):
    return [key for key, _ in _four_lepton_specs(var_name)]


_ANALYZEZX_SINGLE_KEYS = list(_FR_RAW_KEYS)
_ANALYZEZX_JET_FR_KEYS = [
    "%s_%s" % (key, tag)
    for tag, _min_jets in VBS_FR_JET_THRESHOLDS
    for key in _FR_RAW_KEYS
]
_ANALYZEZX_SINGLE_KEYS += _ANALYZEZX_JET_FR_KEYS
_ANALYZEZX_JET_ORIGIN_KEYS = [
    "%s%s_%s" % (prefix, region, tag)
    for tag, _min_jets in VBS_FR_JET_THRESHOLDS
    for prefix in _ORIGIN_HIST_PREFIXES
    for region in _ANALYZEZX_FR_ORDER
]
_ANALYZEZX_SINGLE_KEYS += _ANALYZEZX_JET_ORIGIN_KEYS

# Exact-count categories are variable-specific; mEt keeps its existing schema.
_ANALYZEZX_MZ1_JET_KEYS = [
    "%s_%s" % (key, tag)
    for tag, _min_jets, max_jets in MZ1_JET_CATEGORIES
    if max_jets is not None
    for key in _FR_RAW_KEYS + [
        "%s%s" % (prefix, region)
        for prefix in _ORIGIN_HIST_PREFIXES
        for region in _ANALYZEZX_FR_ORDER
    ]
]

_ANALYZEZX_PTL3_JET_KEYS = [
    key for key in _ANALYZEZX_MZ1_JET_KEYS
    if key.endswith(("_eq0j", "_eq1j"))
]

def _list_keys(var_name):
    return [prefix + key for prefix in _mass_prefixes(var_name) for key in _CR_ORIGIN_KEYS] + [
        "Hist_conv", "Hist_prompt", "Hist_fakes", "Hist_BDfakes",
    ]


def setCavasAndStyles(canvasName, c, stat):
    #setup canvas
    c = ROOT.TCanvas(canvasName,"myPlots",0,0,800,600)
    c.cd(1)
    c.SetLogy(0)
    ROOT.gStyle.SetOptStat(stat)
    ROOT.gStyle.SetPalette(1)

class barrel_endcap_region():
        EB_n = 0
        EB_d = 1
        EE_n = 2
        EE_d = 3
        MB_n = 4
        MB_d = 5
        ME_n = 6
        ME_d = 7

class type_of_fake():
    Prom = 0
    Fake = 1
    Conv = 2
    BDfake = 3

class CRregion():
    _2P2F = 0
    _2P2F_4e = 1
    _2P2F_4mu = 2
    _2P2F_2e2mu = 3
    _2P2F_2mu2e = 4
    _3P1F = 5
    _3P1F_4e = 6
    _3P1F_4mu = 7
    _3P1F_2e2mu = 8
    _3P1F_2mu2e = 9
    _4P = 10
    _4P_4e = 11
    _4P_4mu = 12
    _4P_2e2mu = 13
    _4P_2mu2e = 14

def setHistProperties(hist, lineWidth, lineStyle, lineColor, fillStyle, fillColor, xAxisTitle, yAxisTitle):
    if not(hist):
        return -1
    hist.SetLineWidth(lineWidth)
    hist.SetLineStyle(lineStyle)
    hist.SetLineColor(lineColor)
    # fill
    hist.SetFillStyle(fillStyle)
    hist.SetFillColor(fillColor)
    # divisions, offsets, sizes
    hist.GetXaxis().SetNdivisions(510)
    hist.GetYaxis().SetNdivisions(510)
    hist.GetXaxis().SetLabelSize(0.05)
    hist.GetYaxis().SetLabelSize(0.05)
    hist.GetXaxis().SetTitleSize(0.05)
    hist.GetYaxis().SetTitleSize(0.05)
    hist.GetXaxis().SetTitleOffset(1.2)
    hist.GetYaxis().SetTitleOffset(1.2)
    # titles
    if (xAxisTitle!="skip"):
        hist.GetXaxis().SetTitle(xAxisTitle)
    if (yAxisTitle!="skip"):
        hist.GetYaxis().SetTitle(yAxisTitle)
    # return
    return 0

#Reduntant now, after we check that the new version is good
#REMOVE THIS
def setNEvents(processFileName):
    lNEvents = 1
    if (processFileName=="Data"):
        lNEvents = 1
    if (processFileName=="DY10"):
        lNEvents = 37951928.0
    if (processFileName=="DY50"): 
        lNEvents = 99795992.0
    if (processFileName=="TT"): 
        lNEvents = 63667448.0
    if (processFileName=="WZ"):
        lNEvents = 6739437.0
    if (processFileName=="ZZ"):
        lNEvents = 97457264.0
    return lNEvents


def read_genEventSumw_from_events_tree(events_tree):
    """Sum genEventSumw from the Runs tree (per-file MC normalization)."""
    f = events_tree.GetCurrentFile()
    if f is None:
        raise RuntimeError("Cannot read Runs.genEventSumw: Events tree has no associated TFile")
    return read_genEventSumw_from_file(f)


def read_genEventSumw_from_file(tfile):
    """Sum genEventSumw from the Runs tree of one ROOT file."""
    runs = tfile.Get("Runs")
    if runs is None:
        raise RuntimeError("Runs tree not found in %s" % tfile.GetName())
    genEventSumw = 0.0
    for iRun in range(runs.GetEntries()):
        runs.GetEntry(iRun)
        genEventSumw += runs.genEventSumw
    return genEventSumw


def sum_genEventSumw_from_chunk_paths(chunk_paths):
    """Campaign-level genEventSumw for chunked MC (sum over all chunk Runs trees).

    Chunked ntuples store per-chunk Runs.genEventSumw. Histograms merged across
    chunks must all use this full-sample denominator; using each chunk's local
    genEventSumw inflates MC yields by ~the number of chunks.
    """
    total = 0.0
    n_chunks = len(chunk_paths)
    for i, fpath in enumerate(chunk_paths):
        in_file = ROOT.TFile.Open(fpath, "READ")
        if in_file is None or in_file.IsZombie():
            raise RuntimeError("Cannot open chunk file: %s" % fpath)
        total += read_genEventSumw_from_file(in_file)
        in_file.Close()
        if n_chunks > 50 and (i + 1) % 500 == 0:
            print(
                "--- campaign genEventSumw: %d/%d chunks, running sum = %.6g"
                % (i + 1, n_chunks, total)
            )
    return total


def clone_required(tfile, name, out_name=None):
    hist = tfile.Get(name)
    if not hist:
        raise RuntimeError("Missing %s in %s" % (name, tfile.GetName()))
    clone = hist.Clone() if out_name is None else hist.Clone(out_name)
    clone.SetDirectory(0)
    return clone


def _detach_histogram(hist):
    if hist is None:
        return None
    cloned = hist.Clone()
    cloned.SetDirectory(0)
    return cloned


def _analyzeZX_list_length(list_key):
    if not list_key.startswith("Hist_"):
        return len(_ANALYZEZX_CR_SECTION)
    return barrel_endcap_region.ME_d + 1


def _read_histogram_from_file(tfile, name):
    key = tfile.GetKey(name)
    if not key:
        return None
    obj = key.ReadObj()
    if not obj:
        return None
    if not obj.InheritsFrom(ROOT.TH1.Class()):
        raise RuntimeError(
            "Object %s in %s is %s, expected TH1"
            % (name, tfile.GetName(), obj.ClassName())
        )
    cloned = obj.Clone()
    cloned.SetDirectory(0)
    return cloned


def _pack_analyzeZX_histograms(
    h1D_FRel_EB,
    h1D_FRel_EE,
    h1D_FRmu_EB,
    h1D_FRmu_EE,
    h1D_FRel_EB_d,
    h1D_FRel_EE_d,
    h1D_FRmu_EB_d,
    h1D_FRmu_EE_d,
    four_lepton_hists,
    Hist_conv,
    Hist_prompt,
    Hist_fakes,
    Hist_BDfakes,
    jet_fr_hists=None,
    jet_origin_hists=None,
):
    hists = {
        "h1D_FRel_EB": _detach_histogram(h1D_FRel_EB),
        "h1D_FRel_EE": _detach_histogram(h1D_FRel_EE),
        "h1D_FRmu_EB": _detach_histogram(h1D_FRmu_EB),
        "h1D_FRmu_EE": _detach_histogram(h1D_FRmu_EE),
        "h1D_FRel_EB_d": _detach_histogram(h1D_FRel_EB_d),
        "h1D_FRel_EE_d": _detach_histogram(h1D_FRel_EE_d),
        "h1D_FRmu_EB_d": _detach_histogram(h1D_FRmu_EB_d),
        "h1D_FRmu_EE_d": _detach_histogram(h1D_FRmu_EE_d),
        **four_lepton_hists,
        "Hist_conv": [_detach_histogram(h) for h in Hist_conv],
        "Hist_prompt": [_detach_histogram(h) for h in Hist_prompt],
        "Hist_fakes": [_detach_histogram(h) for h in Hist_fakes],
        "Hist_BDfakes": [_detach_histogram(h) for h in Hist_BDfakes],
    }
    if jet_fr_hists is not None:
        hists.update(_flatten_jet_fr_hists(jet_fr_hists))
    if jet_origin_hists is not None:
        hists.update(_flatten_jet_origin_hists(jet_origin_hists))
    return hists


def _merge_analyzeZX_histograms(accumulated, chunk_hists):
    if accumulated.keys() != chunk_hists.keys():
        raise RuntimeError("Incompatible Stage 1 histogram sets")
    for key, target in accumulated.items():
        if isinstance(target, list):
            for i, hist in enumerate(target):
                hist.Add(chunk_hists[key][i])
        else:
            target.Add(chunk_hists[key])


def _is_data_nickname(Nickname):
    return "Data" in Nickname


def _hist_data_mc_label(isData):
    return "Data" if isData else "MC"


def _partial_id_path_for_main(main_path):
    base = os.path.basename(main_path)
    match = re.match(rf"^{YEAR}_Hist_(?:Data|MC)_([^_]+)_([^_]+)_(.+)\.root$", base)
    if match is None:
        raise RuntimeError("Cannot derive Hist_ID path from partial file: %s" % main_path)
    varName, Nickname, suffix = match.groups()
    return year_path(os.path.dirname(main_path), "Hist_ID_%s_%s_%s.root" % (varName, Nickname, suffix))


def _write_analyzeZX_partial(hists, Nickname, varName, isData, out_dir, suffix):
    """Write raw (pre-ratio) histograms for one Condor batch; suffix identifies the chunk range."""
    os.makedirs(out_dir, exist_ok=True)
    isData_string = _hist_data_mc_label(isData)
    main_path = year_path(
        out_dir,
        "Hist_%s_%s_%s_%s.root" % (isData_string, varName, Nickname, suffix),
    )
    id_path = year_path(
        out_dir,
        "Hist_ID_%s_%s_%s.root" % (varName, Nickname, suffix),
    )

    main_file = create_root(main_path)
    single_keys = _ANALYZEZX_SINGLE_KEYS + _mass_keys(varName)
    if varName in ("mZ1", "mEt", "mEtZWindow"):
        single_keys = single_keys + _ANALYZEZX_MZ1_JET_KEYS
    elif varName in ("ptl3", "ptl3wide"):
        single_keys = single_keys + _ANALYZEZX_PTL3_JET_KEYS
    for key in single_keys:
        hist = hists[key]
        hist.SetName(key)
        hist.Write()
    main_file.Close()

    id_file = create_root(id_path)
    for list_key in _list_keys(varName):
        for i, hist in enumerate(hists[list_key]):
            hist.SetName("%s_%d" % (list_key, i))
            hist.Write()
    id_file.Close()

    return main_path, id_path


def _read_analyzeZX_partial(main_path, varName="ptl3"):
    """Load raw histogram dict written by _write_analyzeZX_partial."""
    id_path = _partial_id_path_for_main(main_path)
    if not os.path.isfile(id_path):
        raise RuntimeError("Missing paired Hist_ID partial: %s" % id_path)

    hists = {}
    main_file = ROOT.TFile.Open(main_path, "READ")
    if main_file is None or main_file.IsZombie():
        raise RuntimeError("Cannot open partial Hist file: %s" % main_path)
    single_keys = _ANALYZEZX_SINGLE_KEYS + _mass_keys(varName)
    if varName in ("mZ1", "mEt", "mEtZWindow"):
        single_keys = single_keys + _ANALYZEZX_MZ1_JET_KEYS
    elif varName in ("ptl3", "ptl3wide"):
        single_keys = single_keys + _ANALYZEZX_PTL3_JET_KEYS
    for key in single_keys:
        hist = _read_histogram_from_file(main_file, key)
        if hist is None:
            main_file.Close()
            raise RuntimeError("Missing histogram %s in %s" % (key, main_path))
        hists[key] = hist
    main_file.Close()

    id_file = ROOT.TFile.Open(id_path, "READ")
    if id_file is None or id_file.IsZombie():
        raise RuntimeError("Cannot open partial Hist_ID file: %s" % id_path)
    for list_key in _list_keys(varName):
        hists[list_key] = []
        for i in range(_analyzeZX_list_length(list_key)):
            hist = _read_histogram_from_file(id_file, "%s_%d" % (list_key, i))
            if hist is None:
                id_file.Close()
                raise RuntimeError(
                    "Missing histogram %s_%d in %s" % (list_key, i, id_path)
                )
            hists[list_key].append(hist)
    id_file.Close()
    return hists


def merge_analyzeZX_partials(
    partial_dir, Nickname, varName, isData, final_dir=".", partial_paths=None
):
    """Sum partial Hist_* files for one sample and write the standard stage-1 outputs.

    Pass partial_paths from the current campaign manifest. A bare glob of
    partial_dir would also pick up leftover files from older chunks-per-job
    groupings and double-count events.
    """
    if partial_paths is None:
        isData_string = _hist_data_mc_label(isData)
        pattern = year_path(
            partial_dir,
            "Hist_%s_%s_%s_*.root" % (isData_string, varName, Nickname),
        )
        partial_paths = sorted(glob.glob(pattern))
        if not partial_paths:
            raise RuntimeError("No partial files found: %s" % pattern)
    else:
        partial_paths = list(partial_paths)
        if not partial_paths:
            raise RuntimeError(
                "No manifest partials for %s / %s in %s"
                % (varName, Nickname, partial_dir)
            )
        missing = [path for path in partial_paths if not os.path.isfile(path)]
        if missing:
            raise RuntimeError(
                "Missing %d stage-1 partials for %s / %s, e.g. %s"
                % (len(missing), varName, Nickname, missing[0])
            )

    accumulated = None
    for main_path in partial_paths:
        chunk_hists = _read_analyzeZX_partial(main_path, varName)
        if accumulated is None:
            accumulated = chunk_hists
        else:
            _merge_analyzeZX_histograms(accumulated, chunk_hists)

    _write_analyzeZX_histograms(accumulated, Nickname, varName, isData, out_dir=final_dir)
    return partial_paths


def divide_fake_rate(tight, loose):
    """Divide in place, including the common tight events in both yields."""
    # Valid also after subtracting independent WZ MC with the same event
    # weights for tight and loose. Var(loose - tight) = Var(loose) - Var(tight).
    entries = tight.GetEntries()
    if not tight.GetSumw2N():
        tight.Sumw2()
    for b in range(tight.GetNbinsX() + 2):
        den = loose.GetBinContent(b)
        f = tight.GetBinContent(b) / den if den else 0.0
        passed = tight.GetBinError(b) ** 2
        failed = max(0.0, loose.GetBinError(b) ** 2 - passed)
        variance = (1.0 - f) ** 2 * passed + f ** 2 * failed
        tight.SetBinContent(b, f)
        tight.SetBinError(b, math.sqrt(variance) / abs(den) if den else 0.0)
    tight.SetEntries(entries)


def _write_fr_histograms(hists, *, tagged):
    """Write raw counts before ratios, preserving the original ROOT key order."""
    ratios = {}
    for key, name in FR_HIST_NAMES.items():
        ratio = hists[key].Clone()
        divide_fake_rate(ratio, hists[key + "_d"])
        if not tagged:
            ratio.GetYaxis().SetRangeUser(0.01 if "FRel" in key else 0.04, 0.35)
        ratios[name] = ratio

    for suffix, output_suffix in (("", "_n"), ("_d", "_d")):
        for key, name in FR_HIST_NAMES.items():
            out_name = name + output_suffix
            hist = hists[key + suffix]
            if tagged:
                hist = hist.Clone(out_name)
            hist.SetName(out_name)
            hist.Write()

    for name, hist in ratios.items():
        hist.SetName(name)
        hist.Write()


def _write_analyzeZX_histograms(hists, Nickname, varName, isData, out_dir="."):
    Hist_conv = hists["Hist_conv"]
    Hist_prompt = hists["Hist_prompt"]
    Hist_fakes = hists["Hist_fakes"]
    Hist_BDfakes = hists["Hist_BDfakes"]

    isData_string = _hist_data_mc_label(isData)
    os.makedirs(out_dir, exist_ok=True)

    SaveRootFile = create_root(
        year_path(out_dir, "Hist_%s_%s_%s.root" % (isData_string, varName, Nickname)),
    )

    _write_fr_histograms(hists, tagged=False)

    for key in _mass_keys(varName):
        hists[key].Write(key)

    SaveRootFile.Close()

    if varName in STAGE1_VARIABLES:
        for tag, _min_jets, _max_jets in _fr_jet_categories(varName):
            fr_hists = {key: hists[f"{key}_{tag}"] for key in _FR_RAW_KEYS}
            out_file = create_root(
                stage1_fr_path(out_dir, isData_string, varName, Nickname, tag, for_output=True),
            )
            _write_fr_histograms(fr_hists, tagged=True)
            out_file.Close()

    SaveRootFile_Types_of_fake = create_root(
        year_path(out_dir, "Hist_ID_%s_%s.root" % (varName, Nickname)),
    )

    for prefix in _mass_prefixes(varName):
        for key in _CR_ORIGIN_KEYS:
            for section, hist in zip(_ANALYZEZX_CR_SECTION, hists[prefix + key]):
                hist.Write(prefix + "h1D_m4l_" + key[3:] + "_" + section)

    for count in range(barrel_endcap_region.ME_d + 1):
        region = _ANALYZEZX_FR_ORDER[count]
        Hist_conv[count].SetName("Hist_conv" + region)
        Hist_conv[count].Write()
        Hist_prompt[count].SetName("Hist_prompt" + region)
        Hist_prompt[count].Write()
        Hist_fakes[count].SetName("Hist_fakes" + region)
        Hist_fakes[count].Write()
        Hist_BDfakes[count].SetName("Hist_BDfakes" + region)
        Hist_BDfakes[count].Write()

    SaveRootFile_Types_of_fake.Close()

    if varName in STAGE1_VARIABLES:
        for tag, _min_jets, _max_jets in _fr_jet_categories(varName):
            tagged_id_file = create_root(
                stage1_fr_path(out_dir, "ID", varName, Nickname, tag, for_output=True),
            )
            for prefix in _ORIGIN_HIST_PREFIXES:
                for region in _ANALYZEZX_FR_ORDER:
                    key = "%s%s_%s" % (prefix, region, tag)
                    hist = hists[key].Clone("%s%s" % (prefix, region))
                    hist.SetName("%s%s" % (prefix, region))
                    hist.Write()
            tagged_id_file.Close()


def analyzeZXChunkBatch(
    file_paths, Nickname, varName, out_dir, suffix, mc_genEventSumw=None
):
    """Process a Condor batch of ntuples and write one partial Hist_* pair."""
    if not file_paths:
        raise RuntimeError("No chunk files provided for sample %s" % Nickname)

    accumulated = None
    for i, fpath in enumerate(file_paths):
        chunk_genEventSumw = mc_genEventSumw
        if isinstance(mc_genEventSumw, dict):
            norm_key = _chunk_dirname(fpath).split("_Chunk", 1)[0]
            chunk_genEventSumw = mc_genEventSumw.get(norm_key)
            if chunk_genEventSumw is None:
                raise RuntimeError(
                    "Missing genEventSumw for component %s in sample %s"
                    % (norm_key, Nickname)
                )
        inFile = ROOT.TFile.Open(fpath, "READ")
        if inFile is None or inFile.IsZombie():
            raise RuntimeError("Cannot open chunk file: %s" % fpath)
        tree = inFile.Get("Events")
        if tree is None:
            inFile.Close()
            raise RuntimeError("Events tree not found in: %s" % fpath)
        print(
            "--- Chunk %d/%d: \"%s\" (%d events)"
            % (i + 1, len(file_paths), fpath, tree.GetEntries())
        )
        chunk_hists = analyzeZX(
            tree,
            Nickname,
            varName,
            write_output=False,
            mc_genEventSumw=chunk_genEventSumw,
        )
        inFile.Close()
        if accumulated is None:
            accumulated = chunk_hists
        else:
            _merge_analyzeZX_histograms(accumulated, chunk_hists)

    isData = "Data" in Nickname
    return _write_analyzeZX_partial(accumulated, Nickname, varName, isData, out_dir, suffix)


def analyzeZXFromChunks(file_paths, Nickname, varName="ptl3", mc_genEventSumw=None):
    if not file_paths:
        raise RuntimeError("No chunk files provided for sample %s" % Nickname)

    isData = "Data" in Nickname
    if not isData and mc_genEventSumw is None:
        print(
            "--- Computing campaign genEventSumw for %s (%d chunks)"
            % (Nickname, len(file_paths))
        )
        mc_genEventSumw = sum_genEventSumw_from_chunk_paths(file_paths)
        print("--- Campaign genEventSumw for %s = %.6g" % (Nickname, mc_genEventSumw))

    accumulated = None
    for i, fpath in enumerate(file_paths):
        inFile = ROOT.TFile.Open(fpath, "READ")
        if inFile is None or inFile.IsZombie():
            raise RuntimeError("Cannot open chunk file: %s" % fpath)
        tree = inFile.Get("Events")
        if tree is None:
            inFile.Close()
            raise RuntimeError("Events tree not found in: %s" % fpath)
        print(
            "--- Chunk %d/%d: \"%s\" (%d events)"
            % (i + 1, len(file_paths), fpath, tree.GetEntries())
        )
        chunk_hists = analyzeZX(
            tree,
            Nickname,
            varName,
            write_output=False,
            mc_genEventSumw=mc_genEventSumw,
        )
        inFile.Close()
        if accumulated is None:
            accumulated = chunk_hists
        else:
            _merge_analyzeZX_histograms(accumulated, chunk_hists)

    _write_analyzeZX_histograms(accumulated, Nickname, varName, isData)

def getMET_pt(event):
    """MET pt: PFMET_pt (Nano v13+/2024) or MET_pt (older ntuples)."""
    if hasattr(event, "PFMET_pt"):
        return event.PFMET_pt
    return event.MET_pt


def require_inclusive_jet_mask(tree):
    """Reject old boolean masks, which encode the previous cleaning recipe."""
    leaf = tree.GetLeaf("Jet_ZZMask")
    if not leaf:
        raise RuntimeError("Missing Jet_ZZMask: use the new CJLST trees")
    if leaf.GetTypeName() in ("Bool_t", "bool"):
        raise RuntimeError("Jet_ZZMask is boolean: this is the old cleaning, not the new bitmask")


# Events branches used in the merged-tree workers. Include collection counters
# for variable-length NanoAOD arrays. SR-only samples can lack the CR branches.
_LEPTON_BRANCHES = (
    "nLepton", "nElectron", "nMuon", "Lepton_ZZFullSel", "Lepton_pdgId",
    "Lepton_pt", "Lepton_eta", "Lepton_phi", "Lepton_mass",
)
_CR_BRANCHES = (
    "ZLLbest2P2FIdx", "ZLLbest3P1FIdx", "nZLLCand", "ZLLCand_mass",
    "ZLLCand_Z1l1Idx", "ZLLCand_Z1l2Idx", "ZLLCand_Z2l1Idx", "ZLLCand_Z2l2Idx",
)
_JET_BRANCHES = ("nJet", "Jet_pt", "Jet_eta", "Jet_jetId", "Jet_ZZMask")
VBS_CR_BRANCHES = (
    "ZLLCand_Z1mass", "ZLLCand_Z2mass", "nFsrPhoton",
    "ZLLCand_KD", "Muon_mvaLowPt", "nCleanedJetsPt30",
    "Electron_fsrPhotonIdx", "Muon_fsrPhotonIdx",
    "FsrPhoton_pt", "FsrPhoton_eta", "FsrPhoton_phi",
)


def configure_range_reads(tree, entry_range, is_data, vbs, stage1_var=None):
    """Read and prefetch only the needed columns within this worker's range."""
    branches = _LEPTON_BRANCHES
    if not is_data:
        branches += ("overallEventWeight",)
    if stage1_var is None or stage1_var == "ptl3":
        branches += _CR_BRANCHES
    if vbs or stage1_var is not None:
        branches += _JET_BRANCHES
    if vbs and stage1_var in (None, "ptl3"):
        branches += ("Jet_phi", "Jet_mass") + VBS_CR_BRANCHES
        if stage1_var == "ptl3":
            branches += ("ZZCand_Z1mass", "ZZCand_Z2mass", "ZZCand_KD")
    if stage1_var is not None:
        branches += ("bestZIdx", "ZLCand_lepIdx", "nZCand", "ZCand_l1Idx", "ZCand_l2Idx")
        if not is_data:
            branches += ("Electron_genPartFlav", "Muon_genPartFlav")
        if stage1_var in ("ptl3", "mEt", "mEtZWindow"):
            branches += ("PFMET_pt", "MET_pt")
        if stage1_var == "ptl3":
            branches += (
                "bestCandIdx", "nZZCand", "ZZCand_mass", "ZZCand_Z1l1Idx",
                "ZZCand_Z1l2Idx", "ZZCand_Z2l1Idx", "ZZCand_Z2l2Idx",
            )

    tree.SetBranchStatus("*", 0)
    tree.SetCacheSize(32 * 1024 * 1024)
    tree.SetCacheEntryRange(*entry_range)
    for name in branches:
        if tree.GetBranch(name):
            tree.SetBranchStatus(name, 1)
            tree.AddBranchToCache(name)
    tree.StopCacheLearningPhase()


def iter_tree_entries(tree, entry_range=None):
    """Read a half-open entry range without scanning earlier entries."""
    if entry_range is None:
        yield from tree
        return
    start, stop = entry_range
    if not (0 <= start <= stop <= tree.GetEntries()):
        raise ValueError("Invalid tree entry range: %s" % (entry_range,))
    for index in range(start, stop):
        if tree.GetEntry(index) <= 0:
            raise RuntimeError("Cannot read tree entry %d" % index)
        yield tree


def analyzeZX(
    fTemplateTree, Nickname, varName="ptl3", write_output=True, mc_genEventSumw=None, entry_range=None
):
    print ("--- Initiating the analyzeZX procedure for file nicknamed as: "+ Nickname +".")
    require_inclusive_jet_mask(fTemplateTree)

    lineWidth = 2
    leg_xl = 0.50
    leg_xr = 0.90
    leg_yb = 0.72 
    leg_yt = 0.90
    

    varAxLabel = ""
    
    var_plotHigh = 120
    var_plotLow = 60
    var_nBins = 20
    varAxLabel = "m_{Z1}"
    
    if varName in ("mEt", "mEtZWindow"):
        var_plotHigh = 50
        var_plotLow = 0
        var_nBins = 10
        varAxLabel = "E_{T,miss}"
    

    PtlBins = [5.,10.,20.,30.,40.,50.,80.]
    PtlBins = np.array(PtlBins)
    PtlBinsMu = [5.,7.,10.,20.,30.,40.,50.,80.]
    PtlBinsMu = np.array(PtlBinsMu)
    
    #initiate numerator and denominator histograms for FR computation

    binWidth = ((int) (100*(var_plotHigh - var_plotLow)/var_nBins))/100.
    sUnit = "GeV"    
    
    
    if (varName in ("ptl3", "ptl3wide")):
        h1D_dummy = ROOT.TH1D("dummy", "dummy",6, PtlBins)
        setHistProperties(h1D_dummy,1,1,1,0,0,varAxLabel,"Misidentification rate")
        #define FR numerator histograms

        h1D_FRel_EB   = ROOT.TH1D("h1D_FRel_EB","h1D_FRel_EB",6, PtlBins) 
        h1D_FRel_EB.Sumw2()
        h1D_FRel_EE   = ROOT.TH1D("h1D_FRel_EE","h1D_FRel_EE",6, PtlBins) 
        h1D_FRel_EE.Sumw2()
        
        h1D_FRmu_EB   = ROOT.TH1D("h1D_FRmu_EB","h1D_FRmu_EB",7, PtlBinsMu) 
        h1D_FRmu_EB.Sumw2()
        h1D_FRmu_EE   = ROOT.TH1D("h1D_FRmu_EE","h1D_FRmu_EE",7, PtlBinsMu) 
        h1D_FRmu_EE.Sumw2()
        
        # define FR denominator histograms
        h1D_FRel_EB_d   = ROOT.TH1D("h1D_FRel_EB_d","h1D_FRel_EB_d",6, PtlBins) 
        h1D_FRel_EB_d.Sumw2()
        h1D_FRel_EE_d   = ROOT.TH1D("h1D_FRel_EE_d","h1D_FRel_EE_d",6, PtlBins) 
        h1D_FRel_EE_d.Sumw2()
        
        h1D_FRmu_EB_d   = ROOT.TH1D("h1D_FRmu_EB_d","h1D_FRmu_EB_d",7, PtlBinsMu) 
        h1D_FRmu_EB_d.Sumw2()
        h1D_FRmu_EE_d   = ROOT.TH1D("h1D_FRmu_EE_d","h1D_FRmu_EE_d",7, PtlBinsMu) 
        h1D_FRmu_EE_d.Sumw2()    
    else:

        h1D_dummy = ROOT.TH1D("dummy", "dummy", var_nBins, var_plotLow, var_plotHigh)
        setHistProperties(h1D_dummy,1,1,1,0,0,varAxLabel,"Misidentification rate")

        # define FR numerator histograms
        h1D_FRel_EB   = ROOT.TH1D("h1D_FRel_EB","h1D_FRel_EB",var_nBins, var_plotLow, var_plotHigh)
        h1D_FRel_EB.Sumw2()
        h1D_FRel_EE   = ROOT.TH1D("h1D_FRel_EE","h1D_FRel_EE",var_nBins, var_plotLow, var_plotHigh)
        h1D_FRel_EE.Sumw2()
        h1D_FRmu_EB   = ROOT.TH1D("h1D_FRmu_EB","h1D_FRmu_EB",var_nBins, var_plotLow, var_plotHigh) 
        h1D_FRmu_EB.Sumw2()
        h1D_FRmu_EE   = ROOT.TH1D("h1D_FRmu_EE","h1D_FRmu_EE",var_nBins, var_plotLow, var_plotHigh) 
        h1D_FRmu_EE.Sumw2()
    
        # define FR denominator histograms
        h1D_FRel_EB_d   = ROOT.TH1D("h1D_FRel_EB_d","h1D_FRel_EB_d",var_nBins, var_plotLow, var_plotHigh) 
        h1D_FRel_EB_d.Sumw2()
        h1D_FRel_EE_d   = ROOT.TH1D("h1D_FRel_EE_d","h1D_FRel_EE_d",var_nBins, var_plotLow, var_plotHigh) 
        h1D_FRel_EE_d.Sumw2()
        h1D_FRmu_EB_d   = ROOT.TH1D("h1D_FRmu_EB_d","h1D_FRmu_EB_d",var_nBins, var_plotLow, var_plotHigh) 
        h1D_FRmu_EB_d.Sumw2()
        h1D_FRmu_EE_d   = ROOT.TH1D("h1D_FRmu_EE_d","h1D_FRmu_EE_d",var_nBins, var_plotLow, var_plotHigh) 
        h1D_FRmu_EE_d.Sumw2()


    jet_fr_hists = {}
    jet_origin_hists = {}
    jet_bins_el = PtlBins
    jet_bins_mu = PtlBinsMu
    if varName in ("mZ1", "mEt", "mEtZWindow"):
        jet_bins_el = np.linspace(var_plotLow, var_plotHigh, var_nBins + 1)
        jet_bins_mu = jet_bins_el
    for tag, _min_jets, _max_jets in _fr_jet_categories(varName):
        jet_fr_hists[tag] = _book_fr_histograms(tag, jet_bins_el, jet_bins_mu)
        jet_origin_hists[tag] = _book_origin_histograms(
            tag, jet_bins_el, jet_bins_mu
        )

    cr_cfg = m4l_plot_config()
    CR_var_plotHigh = cr_cfg["xmax"]
    CR_var_plotLow = cr_cfg["xmin"]
    CR_var_nBins = cr_cfg["nbins"]

    def book_mass(name, bins=(CR_var_nBins, CR_var_plotLow, CR_var_plotHigh)):
        hist = ROOT.TH1D(name, name, *bins)
        hist.Sumw2()
        hist.SetDirectory(0)
        return hist

    four_lepton_hists = {key: book_mass(key, bins) for key, bins in _four_lepton_specs(varName)}
    for prefix in _mass_prefixes(varName):
        for key in _CR_ORIGIN_KEYS:
            four_lepton_hists[prefix + key] = [
                book_mass(prefix + "h1D_m4l_" + key[3:] + "_" + section)
                for section in _ANALYZEZX_CR_SECTION
            ]

    isData = ("Data" in Nickname)
    iEvt = -1
    nentries = fTemplateTree.GetEntries()
    lNEvents = setNEvents(Nickname)
     
    # Begin: Define histograms for uncertainty studies (separating fakes per type of fake) 

    order = ["EB_n","EB_d","EE_n","EE_d","MB_n","MB_d","ME_n","ME_d"]
    ## Define numerator/denominator histograms for Prompt/Fake/Converson and BDfakes in Z+1l region   

    Hist_conv = []
    Hist_prompt = []
    Hist_fakes = []
    Hist_BDfakes = []

    for count in range(barrel_endcap_region.ME_d+1):
    
        if (varName in ("ptl3", "ptl3wide")) and (count < barrel_endcap_region.MB_n):
            Hist_conv.append(ROOT.TH1D("Hist_conv"+order[count] ,"Hist_conv"+order[count],6,PtlBins))
            Hist_conv[count].Sumw2()

            Hist_prompt.append(ROOT.TH1D("Hist_prompt"+order[count],"Hist_prompt"+order[count],6,PtlBins))
            Hist_prompt[count].Sumw2()

            Hist_fakes.append(ROOT.TH1D("Hist_fakes"+order[count],"Hist_fakes"+order[count],6,PtlBins))
            Hist_fakes[count].Sumw2()

            Hist_BDfakes.append(ROOT.TH1D("Hist_BDfakes"+order[count],"Hist_BDfakes"+order[count],6,PtlBins))
            Hist_BDfakes[count].Sumw2()

        elif (varName in ("ptl3", "ptl3wide")) and (count >= barrel_endcap_region.MB_n):
            Hist_conv.append(ROOT.TH1D("Hist_conv"+order[count] ,"Hist_conv"+order[count],7,PtlBinsMu))
            Hist_conv[count].Sumw2()

            Hist_prompt.append(ROOT.TH1D("Hist_prompt"+order[count],"Hist_prompt"+order[count],7,PtlBinsMu))
            Hist_prompt[count].Sumw2()

            Hist_fakes.append(ROOT.TH1D("Hist_fakes"+order[count],"Hist_fakes"+order[count],7,PtlBinsMu))
            Hist_fakes[count].Sumw2()

            Hist_BDfakes.append(ROOT.TH1D("Hist_BDfakes"+order[count],"Hist_BDfakes"+order[count],7,PtlBinsMu))
            Hist_BDfakes[count].Sumw2()
        
        else:
            Hist_conv.append(ROOT.TH1D("Hist_conv"+order[count] ,"Hist_conv"+order[count],var_nBins, var_plotLow, var_plotHigh))
            Hist_conv[count].Sumw2()

            Hist_prompt.append(ROOT.TH1D("Hist_prompt"+order[count],"Hist_prompt"+order[count],var_nBins, var_plotLow, var_plotHigh))
            Hist_prompt[count].Sumw2()

            Hist_fakes.append(ROOT.TH1D("Hist_fakes"+order[count],"Hist_fakes"+order[count],var_nBins, var_plotLow, var_plotHigh))
            Hist_fakes[count].Sumw2()

            Hist_BDfakes.append(ROOT.TH1D("Hist_BDfakes"+order[count],"Hist_BDfakes"+order[count],var_nBins, var_plotLow, var_plotHigh))
            Hist_BDfakes[count].Sumw2()
        

    # End: Define histograms for uncertainty studies (separating fakes per type of fake) 
 
    genEventSumw = 1.0
    if not isData:
        LUMI_INT = mc_lumi(fTemplateTree.GetCurrentFile().GetName())
        if mc_genEventSumw is not None:
            genEventSumw = mc_genEventSumw
            print(
                "--- MC normalization: campaign genEventSumw = " + str(genEventSumw)
            )
        else:
            genEventSumw = read_genEventSumw_from_events_tree(fTemplateTree)
            print("--- MC normalization: genEventSumw = " + str(genEventSumw))
        if genEventSumw <= 0:
            raise RuntimeError(
                "Invalid genEventSumw=%s for sample %s" % (genEventSumw, Nickname)
            )

    has_zl_candidate = (
        fTemplateTree.GetBranch("bestZIdx") is not None
        and fTemplateTree.GetBranch("ZLCand_lepIdx") is not None
    )
    has_zll_candidate = (
        fTemplateTree.GetBranch("ZLLbest2P2FIdx") is not None
        and fTemplateTree.GetBranch("ZLLbest3P1FIdx") is not None
    )
    is_sr_only_sample = Nickname in ("HZZ", "ggZZ")
    if not is_sr_only_sample and (
        not has_zl_candidate or not has_zll_candidate
    ):
        raise RuntimeError(
            "Sample %s is missing Z+X control-region branches "
            "(ZLCand/ZLLCand). Check the NanoAOD production configuration."
            % Nickname
        )
    if is_sr_only_sample:
        # HZZ signal and ggZZ continuum samples are only used for nominal 4P
        # H->ZZ SR plots, not as Z+X CR/FR inputs.
        has_zl_candidate = False
        has_zll_candidate = False

    for event in iter_tree_entries(fTemplateTree, entry_range):
        iEvt+=1
        if(iEvt%50000==0):
            print ("---- Processing event: " + str(iEvt) + "/" + str(nentries))     
        # weight
            weight = 1.0
        if not isData:
            weight = LUMI_INT * event.overallEventWeight / genEventSumw

        if (
            varName in ("ptl3", "mZ1", "mEt", "mEtZWindow", "ptl3wide")
            and has_zl_candidate
            and (event.bestZIdx >= 0)
            and (event.ZLCand_lepIdx >= 0)
        ):
            lep_Hindex = [
                event.ZCand_l1Idx[event.bestZIdx],
                event.ZCand_l2Idx[event.bestZIdx],
                event.ZLCand_lepIdx,
            ]

            # ZZFullSel includes isolation for standard ID. LowPtMVA has no separate
            # isolation cut. Requiring relIso < 0.35 here would reject MuMVA-passing
            # probes with nearby activity and bias the fake rate below the SR target.
            lep_tight = event.Lepton_ZZFullSel[lep_Hindex[2]]
            idL3 = event.Lepton_pdgId[lep_Hindex[2]]
            lep = ROOT.TLorentzVector()
            lep.SetPtEtaPhiM(event.Lepton_pt[lep_Hindex[2]],event.Lepton_eta[lep_Hindex[2]],event.Lepton_phi[lep_Hindex[2]],event.Lepton_mass[lep_Hindex[2]])
            pTL3  = lep.Pt()
            etaL3 = lep.Eta()
            phiL3 = lep.Phi()
            
            lep_id = event.Lepton_pdgId

            lep_1 = ROOT.TLorentzVector()
            lep_2 = ROOT.TLorentzVector()
            lep_1.SetPtEtaPhiM(event.Lepton_pt[lep_Hindex[0]],event.Lepton_eta[lep_Hindex[0]],event.Lepton_phi[lep_Hindex[0]],event.Lepton_mass[lep_Hindex[0]])
            lep_2.SetPtEtaPhiM(event.Lepton_pt[lep_Hindex[1]],event.Lepton_eta[lep_Hindex[1]],event.Lepton_phi[lep_Hindex[1]],event.Lepton_mass[lep_Hindex[1]])
            
            massZ1 = (lep_1+lep_2).M()


            TestVar=False
            FillVar=0.
            
            if (varName=="mZ1"):
                TestVar= 1
                FillVar= massZ1
            
            if varName in ("mEt", "mEtZWindow"):
                TestVar = varName == "mEt" or abs(massZ1 - 91.188) < 7
                FillVar = getMET_pt(event)

            if varName == "ptl3wide":
                TestVar = 1
                FillVar = pTL3

            
            if (varName=="ptl3"):
                TestVar = (math.fabs(massZ1 - 91.188) < 7) and (getMET_pt(event) < 25) 
                FillVar= pTL3

            if ((abs(idL3) == 11) and (math.fabs(etaL3) < ELECTRON_ETA_BOUNDARY) and TestVar):
                h1D_FRel_EB_d.Fill(FillVar, weight)
                PartOriginFromFlav(isData, event, lep_Hindex, FillVar, weight, Hist_prompt[barrel_endcap_region.EB_d], Hist_fakes[barrel_endcap_region.EB_d], Hist_BDfakes[barrel_endcap_region.EB_d], Hist_conv[barrel_endcap_region.EB_d], False)
                if (lep_tight and TestVar):
                    PartOriginFromFlav(isData, event, lep_Hindex, FillVar, weight, Hist_prompt[barrel_endcap_region.EB_n], Hist_fakes[barrel_endcap_region.EB_n],Hist_BDfakes[barrel_endcap_region.EB_n],Hist_conv[barrel_endcap_region.EB_n], False)
                    h1D_FRel_EB.Fill(FillVar, weight)

            if ((abs(idL3) == 11) and (math.fabs(etaL3) >= ELECTRON_ETA_BOUNDARY) and TestVar):
                h1D_FRel_EE_d.Fill(FillVar, weight)
                PartOriginFromFlav(isData, event, lep_Hindex, FillVar, weight, Hist_prompt[barrel_endcap_region.EE_d], Hist_fakes[barrel_endcap_region.EE_d],Hist_BDfakes[barrel_endcap_region.EE_d], Hist_conv[barrel_endcap_region.EE_d], False)
                
                if (lep_tight and TestVar):
                    PartOriginFromFlav(isData, event, lep_Hindex, FillVar, weight, Hist_prompt[barrel_endcap_region.EE_n], Hist_fakes[barrel_endcap_region.EE_n], Hist_BDfakes[barrel_endcap_region.EE_n], Hist_conv[barrel_endcap_region.EE_n], False)
                    h1D_FRel_EE.Fill(FillVar, weight)
           
            if ((abs(idL3) == 13) and (math.fabs(etaL3) < 1.2) and TestVar):
                h1D_FRmu_EB_d.Fill(FillVar, weight)
                PartOriginFromFlav(isData, event, lep_Hindex, FillVar, weight, Hist_prompt[barrel_endcap_region.MB_d], Hist_fakes[barrel_endcap_region.MB_d], Hist_BDfakes[barrel_endcap_region.MB_d], Hist_conv[barrel_endcap_region.MB_d], False)
                
                if (lep_tight and TestVar):
                    PartOriginFromFlav(isData, event, lep_Hindex, FillVar, weight, Hist_prompt[barrel_endcap_region.MB_n], Hist_fakes[barrel_endcap_region.MB_n],Hist_BDfakes[barrel_endcap_region.MB_n], Hist_conv[barrel_endcap_region.MB_n], False)
                    h1D_FRmu_EB.Fill(FillVar, weight)

            if ((abs(idL3) == 13) and (math.fabs(etaL3) > 1.2) and TestVar):
                h1D_FRmu_EE_d.Fill(FillVar, weight)
                PartOriginFromFlav(isData, event, lep_Hindex, FillVar, weight, Hist_prompt[barrel_endcap_region.ME_d], Hist_fakes[barrel_endcap_region.ME_d],Hist_BDfakes[barrel_endcap_region.ME_d], Hist_conv[barrel_endcap_region.ME_d], False)
                
                if (lep_tight and TestVar):
                    PartOriginFromFlav(isData, event, lep_Hindex, FillVar, weight, Hist_prompt[barrel_endcap_region.ME_n], Hist_fakes[barrel_endcap_region.ME_n],Hist_BDfakes[barrel_endcap_region.ME_n], Hist_conv[barrel_endcap_region.ME_n], False)
                    h1D_FRmu_EE.Fill(FillVar, weight)
  
            if varName in STAGE1_VARIABLES and TestVar:
                n_cleaned = sum(1 for _ in _cleaned_jet_indices(event))
                for tag, min_jets, max_jets in _fr_jet_categories(varName):
                    if (n_cleaned >= min_jets
                            and (max_jets is None or n_cleaned <= max_jets)):
                        _fill_fr_hist_set(
                            jet_fr_hists[tag],
                            idL3,
                            etaL3,
                            FillVar,
                            weight,
                            lep_tight,
                        )
                        if abs(idL3) == 11 and math.fabs(etaL3) < ELECTRON_ETA_BOUNDARY:
                            _fill_origin_hist_set(
                                jet_origin_hists[tag], isData, event, lep_Hindex,
                                barrel_endcap_region.EB_d,
                                barrel_endcap_region.EB_n,
                                FillVar, weight, lep_tight,
                            )
                        elif abs(idL3) == 11 and math.fabs(etaL3) >= ELECTRON_ETA_BOUNDARY:
                            _fill_origin_hist_set(
                                jet_origin_hists[tag], isData, event, lep_Hindex,
                                barrel_endcap_region.EE_d,
                                barrel_endcap_region.EE_n,
                                FillVar, weight, lep_tight,
                            )
                        elif abs(idL3) == 13 and math.fabs(etaL3) < 1.2:
                            _fill_origin_hist_set(
                                jet_origin_hists[tag], isData, event, lep_Hindex,
                                barrel_endcap_region.MB_d,
                                barrel_endcap_region.MB_n,
                                FillVar, weight,
                                lep_tight,
                            )
                        elif abs(idL3) == 13 and math.fabs(etaL3) > 1.2:
                            _fill_origin_hist_set(
                                jet_origin_hists[tag], isData, event, lep_Hindex,
                                barrel_endcap_region.ME_d,
                                barrel_endcap_region.ME_n,
                                FillVar, weight,
                                lep_tight,
                            )
  

        elif (
            varName == "ptl3" and has_zll_candidate
            and ((event.ZLLbest2P2FIdx >= 0) or (event.ZLLbest3P1FIdx >= 0))
        ):
            for zllIdx in (event.ZLLbest3P1FIdx, event.ZLLbest2P2FIdx):
                if zllIdx < 0:
                    continue

                lep_Hindex = [
                    event.ZLLCand_Z1l1Idx[zllIdx],
                    event.ZLLCand_Z1l2Idx[zllIdx],
                    event.ZLLCand_Z2l1Idx[zllIdx],
                    event.ZLLCand_Z2l2Idx[zllIdx],
                ]

                lep_tight = []
                idL = []
                for k in range(4):
                    lep_tight.append(event.Lepton_ZZFullSel[lep_Hindex[k]])
                    idL.append(event.Lepton_pdgId[lep_Hindex[k]])

                nFailedLeptons3 = not (lep_tight[2] and abs(idL[2]) in (11, 13))
                nFailedLeptons4 = not (lep_tight[3] and abs(idL[3]) in (11, 13))
                # Do not assume that lepton 3 is the fake candidate: Z2 is
                # charge-ordered. Select the actual failing lepton(s) instead.
                failed_z2_positions = [
                    position
                    for position, failed in (
                        (2, nFailedLeptons3),
                        (3, nFailedLeptons4),
                    )
                    if failed
                ]
                m4l = event.ZLLCand_mass[zllIdx]

                values = {"m4l": m4l}
                categories = vbs_categories(
                    event, lep_Hindex, m4l, event.ZLLCand_Z1mass[zllIdx], event.ZLLCand_Z2mass[zllIdx], values
                ) if VBS else (None,)
                if VBS and categories and "ZZ_KD" in VBS_OBSERVABLES:
                    values["ZZ_KD"] = event.ZLLCand_KD[zllIdx]
                if failed_z2_positions:
                    region = "3P1F" if len(failed_z2_positions) == 1 else "2P2F"
                    _fill_four_leptons(four_lepton_hists, categories, region, idL, isData,
                                       event, lep_Hindex, m4l, weight, failed_z2_positions, values)

        elif varName == "ptl3" and event.bestCandIdx >= 0:
            # 4P signal region: full H4l candidates (not ZLL CR indices).
            zzIdx = event.bestCandIdx
            lep_Hindex = [
                event.ZZCand_Z1l1Idx[zzIdx],
                event.ZZCand_Z1l2Idx[zzIdx],
                event.ZZCand_Z2l1Idx[zzIdx],
                event.ZZCand_Z2l2Idx[zzIdx],
            ]
            if _n_failed_leptons(event, lep_Hindex) != 0:
                continue

            idL = [event.Lepton_pdgId[lep_Hindex[k]] for k in range(4)]
            m4l = event.ZZCand_mass[zzIdx]
            values = {"m4l": m4l}
            categories = vbs_categories(
                event, lep_Hindex, m4l, event.ZZCand_Z1mass[zzIdx], event.ZZCand_Z2mass[zzIdx], values
            ) if VBS else (None,)
            if VBS and categories and "ZZ_KD" in VBS_OBSERVABLES:
                values["ZZ_KD"] = event.ZZCand_KD[zzIdx]
            _fill_four_leptons(four_lepton_hists, categories, "4P", idL, isData,
                               event, lep_Hindex, m4l, weight, (), values)

    hists = _pack_analyzeZX_histograms(
        h1D_FRel_EB,
        h1D_FRel_EE,
        h1D_FRmu_EB,
        h1D_FRmu_EE,
        h1D_FRel_EB_d,
        h1D_FRel_EE_d,
        h1D_FRmu_EB_d,
        h1D_FRmu_EE_d,
        four_lepton_hists,
        Hist_conv,
        Hist_prompt,
        Hist_fakes,
        Hist_BDfakes,
        jet_fr_hists,
        jet_origin_hists,
    )

    if write_output:
        _write_analyzeZX_histograms(hists, Nickname, varName, isData)
    else:
        return hists
    
