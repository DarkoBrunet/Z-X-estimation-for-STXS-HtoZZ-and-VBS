from analyzeZX import ELECTRON_ETA_BOUNDARY
from analyzeZX import read_genEventSumw_from_events_tree, sum_genEventSumw_from_chunk_paths, iter_tree_entries, require_inclusive_jet_mask
import glob
import hashlib
import warnings
import math
import os
import ROOT


# ---------------------------------------------------------------------------
# VBS mode
# ---------------------------------------------------------------------------
# When VBS is True, every CR/SR histogram fill is additionally gated by the
# ZZjj-inclusive VBS selection:
#   * on-shell Z bosons : 60 < mZ1, mZ2 < 120 GeV
#   * four-lepton mass   : m4l > 180 GeV
#   * >= 2 tagging jets  : pT > 30 GeV, |eta| < 4.7, cleaned by dR(l,j) > 0.4
#                          against the four ZLL-candidate leptons, mjj > 100 GeV
# The fake-rate measurement and the 2P2F/3P1F CR classification are NOT changed;
# the VBS cuts are simply required on top of the existing logic.
# Flip this single flag by hand: set it to True to run the VBS selection, False
# for the nominal H->ZZ behaviour. Condor jobs import this same module from AFS,
# so the value set here is exactly what the workers use (no env var needed).
# Keep this flag in sync with analyzeZX.py.
# False selects the inclusive H->ZZ workflow and disables VBS jet/m4l cuts.
VBS = False

# VBS selection cut values (ZZjj inclusive, following the VBS analysis note).
VBS_MZ_LOW = 60.0
VBS_MZ_HIGH = 120.0
VBS_M4L_MIN = 180.0
VBS_JET_PT_MIN = 30.0
VBS_JET_ETA_MAX = 4.7
VBS_JET_LEP_DR_MIN = 0.4
VBS_MJJ_MIN = 100.0
VBS_NJET_MIN = 2
# Require tight jet ID (jetId==6, i.e. tight + tightLepVeto) as used by the
# ZZAnalysis jetFiller. Set to None to disable the jet-ID requirement.
VBS_JET_ID = 6


def _detach_histogram(hist):
    if hist is None:
        return None
    cloned = hist.Clone()
    cloned.SetDirectory(0)
    return cloned


_ESTIMATE_SR_KEYS = [
    "h1D_m4l_SR_2P2F",
    "h1D_m4l_SR_3P1F",
    "h1D_m4l_Add_2P2F",
    "h1D_m4l_SR_2P2F_4e",
    "h1D_m4l_SR_3P1F_4e",
    "h1D_m4l_Add_2P2F_4e",
    "h1D_m4l_SR_2P2F_4mu",
    "h1D_m4l_SR_3P1F_4mu",
    "h1D_m4l_Add_2P2F_4mu",
    "h1D_m4l_SR_2P2F_2e2mu",
    "h1D_m4l_SR_3P1F_2e2mu",
    "h1D_m4l_Add_2P2F_2e2mu",
    "h1D_m4l_SR_2P2F_2mu2e",
    "h1D_m4l_SR_3P1F_2mu2e",
    "h1D_m4l_Add_2P2F_2mu2e",
]


_CHANNELS = ("4e", "4mu", "2e2mu", "2mu2e")
_SHIFT_KEYS = ["FRshift_%s_%s" % (cr, channel)
               for cr in ("2P2F", "3P1F") for channel in _CHANNELS]
_STAGE2_KEYS = _ESTIMATE_SR_KEYS + _SHIFT_KEYS


def _merge_estimateZX_histograms(accumulated, chunk_hists):
    for key in _STAGE2_KEYS:
        if key in _SHIFT_KEYS and accumulated[key].GetTitle() != chunk_hists[key].GetTitle():
            raise RuntimeError("Cannot merge different fake-rate inputs for " + key)
        if not accumulated[key].Add(chunk_hists[key]):
            raise RuntimeError("Incompatible Stage 2 histograms: " + key)


def _estimate_output_name(Nickname, varName="ptl3", fr_tag=None):
    if varName == "ptl3":
        base = "estimateZX" + Nickname
    else:
        base = "estimateZX%s_%s" % (Nickname, varName)
    if fr_tag and fr_tag != "nominal":
        return "%s_%s" % (base, fr_tag)
    return base


def _estimate_partial_name(Nickname, varName, suffix, fr_tag=None):
    return "%s_%s.root" % (_estimate_output_name(Nickname, varName, fr_tag), suffix)


def _estimate_plot_config(varName):
    if VBS:
        return {"nbins": 51, "xmin": 180.0, "xmax": 1200.0, "bin_width": 20.0}
    return {"nbins": 40, "xmin": 70.0, "xmax": 870.0, "bin_width": 20.0}


def _load_fake_rate_histograms(fake_rate_file):
    fr_file = ROOT.TFile(fake_rate_file, "READ")
    if not fr_file or fr_file.IsZombie():
        raise RuntimeError("Cannot open fake rate file: %s" % fake_rate_file)
    method = fr_file.Get("FR_stat_method")
    if not method or method.GetTitle() != "nested_v1":
        fr_file.Close()
        raise RuntimeError("Regenerate WZ-subtracted rates with WZremoval_from_FR_comp.py: " + fake_rate_file)
    fr_hists = {}
    for key, hname in (
        ("h1D_FRel_EB", "Data_FRel_EB"),
        ("h1D_FRel_EE", "Data_FRel_EE"),
        ("h1D_FRmu_EB", "Data_FRmu_EB"),
        ("h1D_FRmu_EE", "Data_FRmu_EE"),
    ):
        hist = fr_file.Get(hname)
        # Use "not hist" rather than "is None": a missing key yields a null
        # ROOT pointer (CPyCppyy_NoneType), which is not Python None.
        if not hist:
            fr_file.Close()
            raise RuntimeError("Missing %s in %s" % (hname, fake_rate_file))
        # Detach the clone from the file directory BEFORE closing the file,
        # otherwise ROOT deletes it on Close() and we get a null pointer.
        cloned = hist.Clone()
        cloned.SetDirectory(0)
        fr_hists[key] = cloned
    fr_file.Close()
    return fr_hists


def _write_estimateZX_partial(hists, Nickname, varName, out_dir, suffix, fr_tag=None):
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, _estimate_partial_name(Nickname, varName, suffix, fr_tag))
    out_file = ROOT.TFile(out_path, "RECREATE")
    for key in _STAGE2_KEYS:
        hist = hists[key]
        hist.SetName(key)
        hist.Write()
    out_file.Close()
    return out_path


def _read_estimateZX_partial(partial_path):
    hists = {}
    in_file = ROOT.TFile.Open(partial_path, "READ")
    if in_file is None or in_file.IsZombie():
        raise RuntimeError("Cannot open partial estimateZX file: %s" % partial_path)
    for key in _STAGE2_KEYS:
        key_obj = in_file.GetKey(key)
        if not key_obj:
            in_file.Close()
            raise RuntimeError("Missing histogram %s in %s" % (key, partial_path))
        obj = key_obj.ReadObj()
        if not obj or not obj.InheritsFrom(ROOT.TH1.Class()):
            in_file.Close()
            raise RuntimeError("Object %s in %s is not a TH1" % (key, partial_path))
        cloned = obj.Clone()
        cloned.SetDirectory(0)
        hists[key] = cloned
    in_file.Close()
    return hists


def merge_estimateZX_partials(
    partial_dir,
    Nickname,
    fake_rate_file,
    final_dir=".",
    varName="ptl3",
    fr_tag=None,
    partial_paths=None,
):
    if partial_paths is None:
        pattern = os.path.join(
            partial_dir, "%s_*.root" % _estimate_output_name(Nickname, varName, fr_tag)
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
                "Missing %d stage-2 partials for %s / %s, e.g. %s"
                % (len(missing), varName, Nickname, missing[0])
            )

    accumulated = None
    for partial_path in partial_paths:
        chunk_hists = _read_estimateZX_partial(partial_path)
        if accumulated is None:
            accumulated = chunk_hists
        else:
            _merge_estimateZX_histograms(accumulated, chunk_hists)

    fr_hists = _load_fake_rate_histograms(fake_rate_file)
    _write_estimateZX_histograms(
        accumulated, Nickname, fr_hists, out_dir=final_dir, varName=varName, fr_tag=fr_tag
    )
    return partial_paths


def estimateZXChunkBatch(
    fake_rate_file,
    file_paths,
    Nickname,
    out_dir,
    suffix,
    mc_genEventSumw=None,
    varName="ptl3",
    fr_tag=None,
):
    if not file_paths:
        raise RuntimeError("No chunk files provided for sample %s" % Nickname)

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
        chunk_hists = estimateZX(
            fake_rate_file,
            tree,
            Nickname,
            write_output=False,
            mc_genEventSumw=mc_genEventSumw,
            varName=varName,
        )
        inFile.Close()
        if accumulated is None:
            accumulated = chunk_hists
        else:
            _merge_estimateZX_histograms(accumulated, chunk_hists)

    return _write_estimateZX_partial(
        accumulated, Nickname, varName, out_dir, suffix, fr_tag=fr_tag
    )


def _write_estimateZX_histograms(hists, Nickname, fr_hists, out_dir=".", varName="ptl3", fr_tag=None):
    os.makedirs(out_dir, exist_ok=True)
    if hists[_SHIFT_KEYS[0]].GetTitle() != _rate_signature(fr_hists):
        raise RuntimeError("Stage 2 partials and current fake rates differ for " + Nickname)
    SaveRootFile = ROOT.TFile(
        os.path.join(out_dir, _estimate_output_name(Nickname, varName, fr_tag)), "RECREATE"
    )

    fr_hists["h1D_FRel_EB"].SetName("h1D_FRel_EB")
    fr_hists["h1D_FRel_EB"].Write()
    fr_hists["h1D_FRel_EE"].SetName("h1D_FRel_EE")
    fr_hists["h1D_FRel_EE"].Write()
    fr_hists["h1D_FRmu_EB"].SetName("h1D_FRmu_EB")
    fr_hists["h1D_FRmu_EB"].Write()
    fr_hists["h1D_FRmu_EE"].SetName("h1D_FRmu_EE")
    fr_hists["h1D_FRmu_EE"].Write()

    for key in _STAGE2_KEYS:
        hists[key].SetName(key)
        hists[key].Write()

    SaveRootFile.Close()


def estimateZXFromChunks(
    FakeRateFile, file_paths, Nickname, mc_genEventSumw=None, varName="ptl3", fr_tag=None
):
    if not file_paths:
        raise RuntimeError("No chunk files provided for sample %s" % Nickname)

    fr_hists = _load_fake_rate_histograms(FakeRateFile)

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
        chunk_hists = estimateZX(
            FakeRateFile,
            tree,
            Nickname,
            write_output=False,
            mc_genEventSumw=mc_genEventSumw,
            varName=varName,
        )
        inFile.Close()
        if accumulated is None:
            accumulated = chunk_hists
        else:
            _merge_estimateZX_histograms(accumulated, chunk_hists)

    _write_estimateZX_histograms(
        accumulated, Nickname, fr_hists, out_dir=".", varName=varName, fr_tag=fr_tag
    )


def _rate_signature(rates):
    # Partial files must use identical bin edges, rates and statistical errors.
    values = [(key, h.GetBinLowEdge(b), h.GetBinContent(b), h.GetBinError(b))
              for key, h in sorted(rates.items()) for b in range(h.GetNbinsX() + 2)]
    return "FRstat_v1_" + hashlib.sha256(repr(values).encode()).hexdigest()


def _rate_bins(rates):
    # Each pair of adjacent columns stores signed +1 and -1 sigma shifts.
    # Include flow bins since the nominal lookup also uses FindBin.
    bins = {}
    column = 1
    for key, hist in sorted(rates.items()):
        for b in range(hist.GetNbinsX() + 2):
            bins[key, b] = (column, hist.GetBinContent(b), hist.GetBinError(b))
            column += 2
    return bins


def _lookup_rate(lep_id, pt, eta, rates, bins):
    if abs(lep_id) == 11:
        key = "h1D_FRel_EB" if abs(eta) < ELECTRON_ETA_BOUNDARY else "h1D_FRel_EE"
    elif abs(lep_id) == 13 and abs(eta) != 1.2:
        key = "h1D_FRmu_EB" if abs(eta) < 1.2 else "h1D_FRmu_EE"
    else:
        return (0, 0.0, 0.0)
    return bins[key, rates[key].FindBin(pt)]


def getFR(lep_id, lep_pt, lep_eta, h1D_FRel_EB, h1D_FRel_EE, h1D_FRmu_EB, h1D_FRmu_EE):
    rates = dict(h1D_FRel_EB=h1D_FRel_EB, h1D_FRel_EE=h1D_FRel_EE,
                 h1D_FRmu_EB=h1D_FRmu_EB, h1D_FRmu_EE=h1D_FRmu_EE)
    return _lookup_rate(lep_id, lep_pt, lep_eta, rates, _rate_bins(rates))[1]


def _fill_fr_shifts(hist, mass, weight, failing, nominal):
    # Vary each distinct FR bin once, including both factors if they share it.
    for column, f, error in set(failing):
        if not error:
            continue
        if f + error >= 1.0:
            raise ValueError("FR + sigma reaches the odds pole in column %d: %g +/- %g"
                             % (column, f, error))
        for offset, shift in enumerate((error, -error)):
            varied = 1.0
            for other, rate, _ in failing:
                value = rate + shift if other == column else rate
                varied *= value / (1.0 - value)
            hist.Fill(mass, column + offset, weight * (varied - nominal))


def _fr_variance(shifts):
    # Symmetric RMS of the two excursions, independent across rate bins.
    return 0.5 * sum(delta * delta for delta in shifts)


def build_sr_histograms(data, zz):
    """Return detached SR inputs, totals and integrated (CR, FR, total) errors."""
    inputs2, inputs3, totals, errors = {}, {}, {}, {}
    matrices = {}
    for channel in _CHANNELS:
        for cr, source in (("2P2F", data), ("3P1F", data), ("3P1F", zz)):
            key = "FRshift_%s_%s" % (cr, channel)
            hist = source.Get(key)
            if hist:
                matrices[channel, cr, source.GetName()] = hist
    if not matrices:
        warnings.warn("Legacy Stage 2 files: CR statistics only. Rerun Stage 2 for FR errors.")
        columns = 0
    else:
        shapes = {(h.GetTitle(), h.GetNbinsX(), h.GetNbinsY()) for h in matrices.values()}
        if len(matrices) != 3 * len(_CHANNELS) or len(shapes) != 1:
            raise RuntimeError("Incomplete or inconsistent Stage 2 FR variations in data and ZZ")
        columns = next(iter(matrices.values())).GetNbinsY()

    def read(source, cr, channel):
        key = "h1D_m4l_SR_%s_%s" % (cr, channel)
        hist = source.Get(key)
        if not hist:
            raise RuntimeError("Missing %s in %s" % (key, source.GetName()))
        return _detach_histogram(hist)

    for channel in _CHANNELS:
        suffix = "_" + channel
        inputs2[suffix] = read(data, "2P2F", channel)
        inputs3[suffix] = read(data, "3P1F", channel)
        inputs3[suffix].Add(read(zz, "3P1F", channel), -1)
        totals[suffix] = _detach_histogram(inputs2[suffix])
        totals[suffix].Reset()
    for group in (inputs2, inputs3, totals):
        group[""] = _detach_histogram(group["_4e"])
        group[""].Reset()

    integrated = {s: [0.0] * columns for s in totals}
    cr_variance = {s: 0.0 for s in totals}
    for b in range(1, totals[""].GetNbinsX() + 1):
        sums = [[0.0] * columns for _ in range(3)]
        for channel in _CHANNELS:
            suffix = "_" + channel
            h2, h3, total = inputs2[suffix], inputs3[suffix], totals[suffix]
            a, c = h2.GetBinContent(b), h3.GetBinContent(b)
            nominal = max(a, c - a)
            total.SetBinContent(b, nominal)
            variance = h2.GetBinError(b)**2
            if c > 2 * a:
                variance += h3.GetBinError(b)**2
            total.SetBinError(b, math.sqrt(variance))
            cr_variance[suffix] += variance
            cr_variance[""] += variance

            # Sum counting variances before adding any correlated rate errors.
            for group in (inputs2, inputs3, totals):
                h, combined = group[suffix], group[""]
                combined.AddBinContent(b, h.GetBinContent(b))
                combined.SetBinError(b, math.hypot(combined.GetBinError(b), h.GetBinError(b)))
            if not columns:
                continue
            m2 = matrices[channel, "2P2F", data.GetName()]
            m3 = matrices[channel, "3P1F", data.GetName()]
            mz = matrices[channel, "3P1F", zz.GetName()]
            shifts = [[], [], []]
            for j in range(columns):
                da = m2.GetBinContent(b, j + 1)
                dc = m3.GetBinContent(b, j + 1) - mz.GetBinContent(b, j + 1)
                # Re-evaluate the branch for each coherent variation.
                dy = max(a + da, c + dc - a - da) - nominal
                for k, delta in enumerate((da, dc, dy)):
                    shifts[k].append(delta)
                    sums[k][j] += delta
                integrated[suffix][j] += dy
                integrated[""][j] += dy
            for hist, shift in zip((h2, h3, total), shifts):
                hist.SetBinError(b, math.sqrt(hist.GetBinError(b)**2 + _fr_variance(shift)))
        for group, shift in zip((inputs2, inputs3, totals), sums):
            hist = group[""]
            hist.SetBinError(b, math.sqrt(hist.GetBinError(b)**2 + _fr_variance(shift)))
    for suffix, shifts in integrated.items():
        cr = math.sqrt(cr_variance[suffix])
        fr = math.sqrt(_fr_variance(shifts)) if columns else None
        errors[suffix] = (cr, fr, math.hypot(cr, fr or 0.0))
    return inputs2, inputs3, totals, errors


def _delta_r(eta1, phi1, eta2, phi2):
    deta = eta1 - eta2
    # |delta phi| folded into [0, pi] via acos(cos(.)) to avoid 2pi wrapping
    dphi = math.acos(max(-1.0, min(1.0, math.cos(phi1 - phi2))))
    return math.sqrt(deta * deta + dphi * dphi)


def _pass_vbs_jets(event, lep_etas, lep_phis):
    """ZZjj-inclusive jet requirement for the VBS selection.

    The new inclusive Jet_ZZMask supplies cleaning; our own jet kinematic and
    ID cuts are applied before selecting the leading pair and requiring mjj.
    """
    cleaned = []  # (pt, TLorentzVector) of jets surviving cleaning
    for ij in range(event.nJet):
        jpt = event.Jet_pt[ij]
        if jpt <= VBS_JET_PT_MIN:
            continue
        jeta = event.Jet_eta[ij]
        if abs(jeta) >= VBS_JET_ETA_MAX:
            continue
        if VBS_JET_ID is not None and event.Jet_jetId[ij] != VBS_JET_ID:
            continue
        jphi = event.Jet_phi[ij]
        # Inclusive CJLST cleaning: any set mask bit vetoes the jet.
        # The mask includes relevant leptons and their accepted FSR photons.
        if event.Jet_ZZMask[ij] != 0:
            continue
        jet = ROOT.TLorentzVector()
        jet.SetPtEtaPhiM(jpt, jeta, jphi, event.Jet_mass[ij])
        cleaned.append((jpt, jet))

    if len(cleaned) < VBS_NJET_MIN:
        return False

    cleaned.sort(key=lambda x: x[0], reverse=True)
    mjj = (cleaned[0][1] + cleaned[1][1]).M()
    return mjj > VBS_MJJ_MIN


def _pass_vbs_selection(event, zllIdx, lep_etas, lep_phis, m4l):
    """Full ZZjj-inclusive VBS gate: on-shell Zs, m4l > 180, and tagging jets.

    Applied on top of the existing 2P2F/3P1F CR logic.
    """
    if not (VBS_MZ_LOW < event.ZLLCand_Z1mass[zllIdx] < VBS_MZ_HIGH):
        return False
    if not (VBS_MZ_LOW < event.ZLLCand_Z2mass[zllIdx] < VBS_MZ_HIGH):
        return False
    if not (m4l > VBS_M4L_MIN):
        return False
    return _pass_vbs_jets(event, lep_etas, lep_phis)





def estimateZX(
    FakeRateFile,
    tree,
    Nickname,
    write_output=True,
    mc_genEventSumw=None,
    varName="ptl3",
    fr_tag=None,
    entry_range=None,
):
    rates = _load_fake_rate_histograms(FakeRateFile)
    hists = estimateZX_for_tags(
        tree, Nickname, {fr_tag: rates}, mc_genEventSumw, varName, entry_range
    )[fr_tag]
    if write_output:
        _write_estimateZX_histograms(hists, Nickname, rates, varName=varName, fr_tag=fr_tag)
    else:
        return hists


def estimateZX_for_tags(tree, Nickname, rates_by_tag, mc_genEventSumw, varName, entry_range):
    """Select each CR candidate once and fill independent histograms for each FR tag."""
    LUMI_INT = 109820
    if VBS:
        require_inclusive_jet_mask(tree)
    plot_cfg = _estimate_plot_config(varName)
    rate_bins = {tag: _rate_bins(rates) for tag, rates in rates_by_tag.items()}
    hists_by_tag = {}
    for tag in rates_by_tag:
        hists = {}
        for key in _ESTIMATE_SR_KEYS:
            hist = ROOT.TH1D(key, key, plot_cfg["nbins"], plot_cfg["xmin"], plot_cfg["xmax"])
            hist.SetDirectory(0)
            hist.Sumw2()
            hists[key] = hist
        columns = 2 * len(rate_bins[tag])
        signature = _rate_signature(rates_by_tag[tag])
        for key in _SHIFT_KEYS:
            hist = ROOT.TH2D(key, signature, plot_cfg["nbins"], plot_cfg["xmin"],
                             plot_cfg["xmax"], columns, 0.5, columns + 0.5)
            hist.SetDirectory(0)
            hists[key] = hist
        hists_by_tag[tag] = hists

    isData = ("Data" in Nickname)
    iEvt = -1
    nentries = tree.GetEntries()

    genEventSumw = 1.0
    if not isData:
        if mc_genEventSumw is not None:
            genEventSumw = mc_genEventSumw
            print(
                "--- MC normalization: campaign genEventSumw = " + str(genEventSumw)
            )
        else:
            genEventSumw = read_genEventSumw_from_events_tree(tree)
            print("--- MC normalization: genEventSumw = " + str(genEventSumw))
        if genEventSumw <= 0:
            raise RuntimeError(
                "Invalid genEventSumw=%s for sample %s" % (genEventSumw, Nickname)
            )

    for event in iter_tree_entries(tree, entry_range):
        iEvt+=1
        if(iEvt%50000==0):
            print ("---- Processing event: " + str(iEvt) + "/" + str(nentries))     
        # weight
        weight = 1.0
        if not isData:
            weight = LUMI_INT * event.overallEventWeight / genEventSumw

        if ((event.ZLLbest3P1FIdx >= 0) or (event.ZLLbest2P2FIdx >= 0)):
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
                lep_iso = []
                idL = []
                pTL = []
                etaL = []
                phiL = []
                lep_p4 = []
                for k in range(4):
                    lep_tight.append(event.Lepton_ZZFullSel[lep_Hindex[k]])
                    if lep_Hindex[k] < event.nElectron:
                        lep_iso.append(event.Electron_pfRelIso03FsrCorr[lep_Hindex[k]])
                    else:
                        lep_iso.append(event.Muon_pfRelIso03FsrCorr[lep_Hindex[k] - event.nElectron])
                    idL.append(event.Lepton_pdgId[lep_Hindex[k]])
                    lep = ROOT.TLorentzVector()
                    lep.SetPtEtaPhiM(
                        event.Lepton_pt[lep_Hindex[k]],
                        event.Lepton_eta[lep_Hindex[k]],
                        event.Lepton_phi[lep_Hindex[k]],
                        event.Lepton_mass[lep_Hindex[k]],
                    )
                    pTL.append(lep.Pt())
                    etaL.append(lep.Eta())
                    phiL.append(lep.Phi())
                    lep_p4.append(lep)

                m4l = event.ZLLCand_mass[zllIdx]
                fill_var = m4l


                if VBS and not _pass_vbs_selection(event, zllIdx, etaL, phiL, m4l):
                    continue

                nFailedLeptons3 = not(lep_tight[2] and ((abs(idL[2])==11) or (abs(idL[2])==13 and lep_iso[2]<0.35)))
                nFailedLeptons4 = not(lep_tight[3] and ((abs(idL[3])==11) or (abs(idL[3])==13 and lep_iso[3]<0.35)))
                nFailedLeptonsZ2 = nFailedLeptons3 + nFailedLeptons4
                
                if nFailedLeptonsZ2 == 0:
                    continue
                channel = None
                total_id = sum(abs(pdg) for pdg in idL)
                if total_id == 44:
                    channel = "4e"
                elif total_id == 52:
                    channel = "4mu"
                elif total_id == 48:
                    z2_id = abs(idL[2]) + abs(idL[3])
                    if z2_id == 26:
                        channel = "2e2mu"
                    elif z2_id == 22:
                        channel = "2mu2e"

                for tag, rates in rates_by_tag.items():
                    rate3 = _lookup_rate(idL[2], pTL[2], etaL[2], rates, rate_bins[tag])
                    rate4 = _lookup_rate(idL[3], pTL[3], etaL[3], rates, rate_bins[tag])
                    fr3, fr4 = rate3[1], rate4[1]
                    odds3 = fr3 / (1 - fr3)
                    odds4 = fr4 / (1 - fr4)
                    hists = hists_by_tag[tag]
                    if nFailedLeptonsZ2 == 1:
                        fr = nFailedLeptons3 * odds3 + nFailedLeptons4 * odds4
                        fills = (("h1D_m4l_SR_3P1F", fr),)
                    else:
                        fills = (("h1D_m4l_SR_2P2F", odds3 * odds4),
                                 ("h1D_m4l_Add_2P2F", odds3 + odds4))
                    if channel:
                        failing = [rate for rate, failed in ((rate3, nFailedLeptons3),
                                                             (rate4, nFailedLeptons4)) if failed]
                        cr = "3P1F" if len(failing) == 1 else "2P2F"
                        _fill_fr_shifts(hists["FRshift_" + cr + "_" + channel],
                                        fill_var, weight, failing, fills[0][1])
                    for key, factor in fills:
                        hists[key].Fill(fill_var, weight * factor)
                        if channel:
                            hists[key + "_" + channel].Fill(fill_var, weight * factor)
    return hists_by_tag
