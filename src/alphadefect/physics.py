"""Hot-strip-mill physics features (verbatim from Final_Pipeline_Physics_v6_Corrected.ipynb).

Builds stage-wise statistics, inter-stand draft ratios, mass-flow continuity,
friction/shape, torque/power and looper-tension features from the anonymised
X1..X49 sensor columns. `_build_all_features` mutates the frame in place.
"""
import numpy as np
import pandas as pd

STAGES = {
    "A": ["X4",  "X5",  "X6",  "X7",  "X8",  "X9"],        
    "B": ["X28", "X29", "X30", "X31", "X32", "X33"],         
    "C": ["X20", "X21", "X22"],                              
    "D": ["X34", "X35", "X36", "X37", "X38"],                
    "E": ["X23", "X24", "X25", "X26", "X27"],               
    "T": ["X17", "X18", "X19"],                             
}

TEMP_COLS  = ["X17", "X18", "X19"]
SPEED_COLS = ["X28", "X29", "X30", "X31", "X32", "X33"]
THICK_COLS = ["X23", "X24", "X25", "X26", "X27"]     
SHAPE_COLS = ["X41", "X42", "X43", "X44", "X45", "X46", "X47", "X48", "X49"]
BIMODAL_COLS = ["X34", "X35", "X36", "X37", "X42"]

def _build_all_features(d):
    for tag, cols in STAGES.items():
        avail = [c for c in cols if c in d.columns]
        if not avail: continue
        sub = d[avail]
        d[f"{tag}_mean"]  = sub.mean(axis=1)
        d[f"{tag}_std"]   = sub.std(axis=1)
        d[f"{tag}_range"] = sub.max(axis=1) - sub.min(axis=1)
        
        for i in range(len(avail) - 1):
            c1, c2 = avail[i], avail[i + 1]
            d[f"{tag}_diff_{c1}_{c2}"]  = d[c1] - d[c2]
            d[f"{tag}_ratio_{c1}_{c2}"] = d[c1] / d[c2].replace(0, np.nan)
        d[f"{tag}_total_drop"]  = d[avail[0]] - d[avail[-1]]
        d[f"{tag}_total_ratio"] = d[avail[0]] / d[avail[-1]].replace(0, np.nan)

    if all(c in d.columns for c in ["X17", "X18", "X19"]):
        d["FRT_CT_drop"]          = d["X18"] - d["X19"]
        d["reheat_to_FRT_drop"]   = d["X17"] - d["X18"]
        d["reheat_to_CT_drop"]    = d["X17"] - d["X19"]
        d["FRT_CT_ratio"]         = d["X18"] / (d["X19"] + 1e-9)
        d["reheat_to_CT_ratio"]   = d["X17"] / (d["X19"] + 1e-9)
        d["FRT_above_860"]        = (d["X18"] > 860).astype(int)
        d["FRT_below_840"]        = (d["X18"] < 840).astype(int)
        d["CT_in_range_550_720"]  = ((d["X19"] >= 550) & (d["X19"] <= 720)).astype(int)
        d["CT_below_550"]         = (d["X19"] < 550).astype(int)

    if "X20" in d.columns and "X10" in d.columns:
        d["total_draft"]          = d["X20"] - d["X10"]
        d["draft_ratio"]          = d["total_draft"] / (d["X20"] + 1e-9)
        
    thick_seq = ["X20"] + THICK_COLS + ["X10"]
    for i in range(len(thick_seq) - 1):
        h_in, h_out = thick_seq[i], thick_seq[i + 1]
        if h_in in d.columns and h_out in d.columns:
            d[f"draft_stand_{i+1}"]       = d[h_in] - d[h_out]
            d[f"draft_ratio_stand_{i+1}"] = d[f"draft_stand_{i+1}"] / (d[h_in] + 1e-9)

    sp_th_pairs = list(zip(SPEED_COLS[:5], THICK_COLS)) 
    mf_cols = []
    for i, (spd, thk) in enumerate(sp_th_pairs):
        if spd in d.columns and thk in d.columns:
            col = f"mass_flow_{i+1}"
            d[col] = d[spd] * d[thk]
            mf_cols.append(col)
    if mf_cols:
        d["mass_flow_mean"] = d[mf_cols].mean(axis=1)
        d["mass_flow_std"]  = d[mf_cols].std(axis=1)
        d["mass_flow_cv"]   = d["mass_flow_std"] / (d["mass_flow_mean"].abs() + 1e-9)
        for col in mf_cols:
            d[f"{col}_dev"] = d[col] - d["mass_flow_mean"]

    avail_shape = [c for c in SHAPE_COLS if c in d.columns]
    if avail_shape:
        shape_sub = d[avail_shape]
        d["friction_mean"]   = shape_sub.mean(axis=1)
        d["friction_std"]    = shape_sub.std(axis=1)
        d["friction_range"]  = shape_sub.max(axis=1) - shape_sub.min(axis=1)
        d["alpha_angle_mean"]   = np.arctan(shape_sub.abs().mean(axis=1))
        d["draft_limit_proxy"]  = shape_sub.abs().mean(axis=1) ** 2
        if "total_draft" in d.columns:
            d["draft_vs_limit"] = d["total_draft"] / (d["draft_limit_proxy"] * 1000 + 1e-9)

    crown_cols    = [c for c in ["X41", "X42", "X43"] if c in d.columns]
    flatness_cols = [c for c in ["X44", "X45", "X46"] if c in d.columns]
    edge_cols     = [c for c in ["X47", "X48", "X49"] if c in d.columns]
    if crown_cols:
        d["crown_range"]  = d[crown_cols].max(axis=1) - d[crown_cols].min(axis=1)
        d["crown_mean"]   = d[crown_cols].mean(axis=1)
    if flatness_cols:
        d["flatness_dev"] = d[flatness_cols].std(axis=1)
        d["flatness_mean"] = d[flatness_cols].mean(axis=1)
    if edge_cols:
        d["edge_drop_sum"]  = d[edge_cols].sum(axis=1)
        d["edge_drop_mean"] = d[edge_cols].mean(axis=1)

    for c in BIMODAL_COLS:
        if c in d.columns: d[f"{c}_zero"] = (d[c] == 0).astype(int)

    if "X35" in d.columns and "X36" in d.columns: d["I_X35_X36"] = d["X35"] * d["X36"]
    if "X35" in d.columns and "X34" in d.columns: d["I_X35_X34"] = d["X35"] * d["X34"]
    if "X36" in d.columns and "X34" in d.columns: d["I_X36_X34"] = d["X36"] * d["X34"]
    if "X35" in d.columns: d["I_X35_sq"]   = d["X35"] ** 2
    if "X13" in d.columns: d["I_X13_sq"]   = d["X13"] ** 2
    if "X36" in d.columns: d["I_X36_sq"]   = d["X36"] ** 2
    if "X35" in d.columns and "X13" in d.columns: d["I_X35_X13"] = d["X35"] * d["X13"]
    if "X10" in d.columns and "X36" in d.columns: d["I_X10_X36"] = d["X10"] * d["X36"]
    if "X13" in d.columns and "X32" in d.columns: d["I_X13_X32"] = d["X13"] * d["X32"]
    if "X10" in d.columns and "X32" in d.columns: d["I_X10_X32"] = d["X10"] * d["X32"]
    if "X10" in d.columns and "X33" in d.columns: d["I_X10_X33"] = d["X10"] * d["X33"] 
    if "X18" in d.columns and "X19" in d.columns: d["I_X18_X19"] = d["X18"] * d["X19"] 

    if "B_mean" in d.columns and "D_mean" in d.columns:
        d["BD_mean_ratio"] = d["B_mean"] / d["D_mean"].replace(0, np.nan)
        d["BD_std_diff"]   = d["B_std"]  - d["D_std"]
    if "B_mean" in d.columns and "E_mean" in d.columns:
        d["BE_mean_product"]       = d["B_mean"] * d["E_mean"] 
        d["force_per_thickness_B"] = d["B_mean"] / (d["E_mean"] + 1e-9)

    if "A_mean" in d.columns and "B_mean" in d.columns: d["AB_transition"] = d["A_mean"] - d["B_mean"]
    if "B_mean" in d.columns and "C_mean" in d.columns: d["BC_transition"] = d["B_mean"] - d["C_mean"]
    if "C_mean" in d.columns and "D_mean" in d.columns: d["CD_transition"] = d["C_mean"] - d["D_mean"]
    if "C_mean" in d.columns and "E_mean" in d.columns: d["CE_transition"] = d["C_mean"] - d["E_mean"] 
    
    trans_cols = ["AB_transition", "BC_transition", "CD_transition"]
    avail_trans = [c for c in trans_cols if c in d.columns]
    if avail_trans:
        d["transition_std"] = d[avail_trans].std(axis=1)

    # ─── FIX-J & FIX-K: Advanced Fracture & Constraints ───────────────────────
    if "X17" in d.columns and "X28" in d.columns:
        d["alpha_case_risk"] = d["X17"] / (d["X28"] + 1e-5)
    if "total_draft" in d.columns and "alpha_case_risk" in d.columns:
        d["paris_law_DK_proxy"] = d["total_draft"] * np.sqrt(d["alpha_case_risk"])
    if "X37" in d.columns and "X38" in d.columns:
        d["torque_tension_break"] = (d["X37"] / (d["X38"] + 1e-5)) > 1.05
    if "X13" in d.columns:
        d["I_X13_sq"] = d["X13"] ** 2
        if "X28" in d.columns:
            d["X13_stall_risk"] = d["I_X13_sq"] / (d["X28"] + 1e-5)
        if "total_draft" in d.columns:
            d["X13_draft_ratio"] = d["I_X13_sq"] / (d["total_draft"] + 1e-5)
    if "X34" in d.columns and "X36" in d.columns:
        d["I_X36_X34"] = d["X36"] * d["X34"]
        if "X28" in d.columns and "X30" in d.columns:
            d["power_proxy_F1"] = d["X34"] * d["X28"]
            d["power_proxy_F3"] = d["X36"] * d["X30"]
            d["power_ratio_F3_F1"] = d["power_proxy_F3"] / (d["power_proxy_F1"] + 1e-5)
            d["torque_prod_vs_speed_F3"] = d["I_X36_X34"] * d["X30"]
    if "total_draft" in d.columns and "I_X36_X34" in d.columns:
        d["healthy_torque_draft_ratio"] = d["I_X36_X34"] / (d["total_draft"] + 1e-5)
    
    # # Inside _build_all_features(d):
    # if "X18" in d.columns:
    #     # Non-linear Gaussian penalty peaking at 810°C
    #     d["FRT_dual_phase_risk"] = np.exp(-0.5 * ((d["X18"] - 810) / 20) ** 2)
    #     # Strict binary flag for the trap
    #     d["is_ferrite_austenite_trap"] = ((d["X18"] >= 780) & (d["X18"] <= 840)).astype(int)
    
    # Inside _build_all_features(d), AFTER mf_cols are generated:
    if len(mf_cols) >= 2:
        for i in range(len(mf_cols) - 1):
            stand_in = mf_cols[i]
            stand_out = mf_cols[i+1]
            # Ratio of mass flow between consecutive stands
            d[f"looper_tension_mismatch_{i+1}"] = d[stand_in] / (d[stand_out] + 1e-9)
            
        # The ultimate proxy for a micro-cobble is the maximum tension mismatch across the whole mill
        mismatch_cols = [c for c in d.columns if "looper_tension_mismatch" in c]
        d["max_looper_instability"] = d[mismatch_cols].max(axis=1) - d[mismatch_cols].min(axis=1)
    
    # Inside _build_all_features(d):
    if "crown_mean" in d.columns and "edge_drop_sum" in d.columns:
        # A high value here strongly implies worn work rolls and thermal degradation
        d["roll_wear_proxy"] = d["crown_mean"] * np.abs(d["edge_drop_sum"])
        
    if "X44" in d.columns and "X46" in d.columns: # Assuming flatness/profile symmetry
        d["profile_asymmetry"] = np.abs(d["X44"] - d["X46"])

    # # Force a massive penalty if high draft happens inside the dual-phase zone
    # if "total_draft" in d.columns and "FRT_dual_phase_risk" in d.columns:
    #     d["trap_deformation_severity"] = d["total_draft"] * d["FRT_dual_phase_risk"]
    # # Ratio of Deformation to Heat: High draft + Lower Temp = Cracking Risk
    # if "total_draft" in d.columns and "X18" in d.columns:
    #     d["draft_to_heat_ratio"] = d["total_draft"] / (d["X18"] + 1e-5)
        
        # Simplify to a squared penalty rather than exponential, capped to prevent infinity
        #d["brittle_fracture_risk"] = np.clip((d["draft_to_heat_ratio"] * 10) ** 2, 0, 100)
    if "C_mean" in d.columns and "D_mean" in d.columns:
        d["CD_tension_loss_proxy"] = (d["C_mean"] - d["D_mean"]).abs()
    
    if "X13" in d.columns and "X35" in d.columns:
        d["X13_X35_interaction"] = d["X13"] * d["X35"]

    d.fillna(0, inplace=True)

def engineer_features(df):
    out = df.copy()
    _build_all_features(out)
    return out
