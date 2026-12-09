import shutil
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


REPO = Path(__file__).resolve().parent
FROZEN = REPO / "frozen_results"
TABLES = FROZEN / "summary_tables"
OUT_DIR = REPO / "paper" / "figures"


def apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "text.usetex": bool(shutil.which("latex")),
            "font.family": "serif",
            "font.serif": ["Times"],
            "text.latex.preamble": r"\usepackage{amsmath,amssymb}\DeclareMathAlphabet{\mathcal}{OMS}{cmsy}{m}{n}",
            "font.size": 9.3,
            "axes.titlesize": 9.8,
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 7.9,
            "axes.linewidth": 0.85,
            "axes.edgecolor": "#333333",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "text.color": "#1C2833",
            "xtick.direction": "out",
            "ytick.direction": "out",
        }
    )


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, which="major", color="#D0D5DD", linestyle=":", linewidth=0.65, alpha=0.9)
    ax.set_axisbelow(True)


def draw_exp1() -> None:
    slopes = pd.read_csv(TABLES / "exp1_local_slopes.csv")

    fig, axes = plt.subplots(
        1, 3, figsize=(6.8, 1.95), sharey=True, gridspec_kw={"wspace": 0.11}
    )

    panels = [
        (
            axes[0],
            r"(a) Varying $H$",
            [
                ("Base", r"Base ($H=32$)", "#1B2631"),
                ("H64", r"$H=64$", "#0F766E"),
                ("H128", r"$H=128$", "#C0392B"),
            ],
            True,
        ),
        (
            axes[1],
            r"(b) Varying $|\mathcal{S}|$",
            [
                ("Base", r"Base ($|\mathcal{S}|=100$)", "#1B2631"),
                ("S50", r"$|\mathcal{S}|=50$", "#0F766E"),
                ("S200", r"$|\mathcal{S}|=200$", "#C0392B"),
            ],
            False,
        ),
        (
            axes[2],
            r"(c) Varying $|\mathcal{A}|$",
            [
                ("Base", r"Base ($|\mathcal{A}|=10$)", "#1B2631"),
                ("A5", r"$|\mathcal{A}|=5$", "#0F766E"),
                ("A20", r"$|\mathcal{A}|=20$", "#C0392B"),
            ],
            False,
        ),
    ]

    for ax, title, series, show_y in panels:
        style_axes(ax)
        for key, label, col in series:
            rows = slopes[slopes["setting"] == key].sort_values("q_right")
            ax.plot(
                rows["q_right"],
                rows["slope"],
                color=col,
                linestyle="-",
                linewidth=1.3,
                marker="o",
                markersize=3.2,
                markeredgecolor="white",
                markeredgewidth=0.35,
                label=label,
                zorder=4,
            )

        ax.axhline(-1.0, linestyle="--", color="#444444", linewidth=1.0, zorder=2)
        if show_y:
            ax.text(
                42.5,
                -0.9985,
                r"Theory ($-1$)",
                color="#444444",
                fontsize=7.4,
                va="bottom",
                ha="left",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.35),
                zorder=6,
            )

        ax.set_xscale("log", base=2)
        ax.set_xticks([40, 80, 160, 320, 640])
        ax.set_xticklabels(["40", "80", "160", "320", "640"], fontsize=7.8)
        ax.set_xlim(33, 780)
        ax.set_ylim(-1.053, -0.991)
        ax.set_yticks([-1.05, -1.04, -1.03, -1.02, -1.01, -1.00])
        ax.set_yticklabels(
            [r"$-1.05$", r"$-1.04$", r"$-1.03$", r"$-1.02$", r"$-1.01$", r"$-1.00$"]
        )
        ax.set_xlabel(r"Sample scale $q$", labelpad=2.5, fontsize=8.6)
        ax.set_title(title, pad=4.5, fontsize=9.0)
        if show_y:
            ax.set_ylabel(r"Slope from $q/2$ to $q$", labelpad=2.5, fontsize=8.8)
        else:
            ax.tick_params(labelleft=False)

        ax.legend(
            loc="lower right",
            ncol=1,
            frameon=True,
            facecolor="white",
            framealpha=0.93,
            edgecolor="#E2E8F0",
            fontsize=6.9,
            handlelength=1.35,
            handletextpad=0.3,
            labelspacing=0.18,
            borderpad=0.25,
        )

    fig.subplots_adjust(top=0.87, bottom=0.22, left=0.095, right=0.99)
    fig.savefig(OUT_DIR / "exp1_sample_rate.pdf", bbox_inches="tight")
    plt.close(fig)


def draw_exp2() -> None:
    raw = pd.read_csv(FROZEN / "four_experiments/formal_v4_raw.csv")
    data = raw[raw["experiment"] == "experiment_2"].copy()
    summary = pd.read_csv(TABLES / "exp2_calibration.csv").sort_values("q")

    largest_q = int(summary["q"].iloc[-1])
    group = data[data["q"] == largest_q].copy()
    group["x"] = group["gamma"] / 2.0
    group["y"] = group["n"] * group["loss"] / group["eta"]

    env = (
        group.groupby("environment_index")
        .agg(x=("x", "first"), y=("y", "mean"), reward_scale=("reward_scale", "first"))
        .reset_index()
    )
    lower = min(float(env["x"].min()), float(env["y"].min()))
    upper = max(float(env["x"].max()), float(env["y"].max()))
    pad = 0.06 * (upper - lower)

    scales = [0.05, 0.15, 0.30, 0.45]
    sc_colors = {0.05: "#1F4E79", 0.15: "#117A65", 0.30: "#D97706", 0.45: "#C0392B"}

    fig, (ax_cal, ax_slp) = plt.subplots(
        1, 2, figsize=(6.8, 2.30), gridspec_kw={"wspace": 0.29}
    )
    for ax in (ax_cal, ax_slp):
        style_axes(ax)

    # Scatter of 40 MDP means, small circular dots distinguished by color
    for scale in scales:
        mask = np.isclose(env["reward_scale"], scale)
        ax_cal.scatter(
            env.loc[mask, "x"],
            env.loc[mask, "y"],
            s=9,
            alpha=0.82,
            color=sc_colors[scale],
            marker="o",
            edgecolors="none",
            label=rf"$b_r={scale:.2f}$",
            zorder=3,
        )

    ax_cal.plot(
        [lower - pad, upper + pad],
        [lower - pad, upper + pad],
        linestyle="--",
        color="#555555",
        linewidth=1.05,
        zorder=2,
    )
    ax_cal.set_xlim(lower - pad, upper + pad)
    ax_cal.set_ylim(lower - pad, upper + pad)
    ax_cal.set_xticks([2500, 3000, 3500])
    ax_cal.set_yticks([2500, 3000, 3500])
    ax_cal.set_xlabel(r"Predicted leading term $\Gamma/2$")
    ax_cal.set_ylabel(r"Scaled loss $n\,\overline{\mathcal{L}}/\eta$")
    ax_cal.set_title(rf"(a) Theory vs.\ experiment ($q={largest_q}$)", pad=5)

    last = summary.iloc[-1]
    ax_cal.text(
        0.04,
        0.96,
        (
            f"Slope $= {float(last['calibration_slope']):.3f}$\n"
            f"$\\mathrm{{Corr}}(x,y)^2 = {float(last['r_squared']):.4f}$"
        ),
        transform=ax_cal.transAxes,
        va="top",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#D0D5DD", alpha=0.93),
        zorder=5,
    )
    ax_cal.legend(
        loc="lower right",
        ncol=1,
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        framealpha=0.93,
        edgecolor="#E2E8F0",
        handletextpad=0.25,
        labelspacing=0.22,
        borderpad=0.3,
        markerscale=1.4,
    )

    q_vals = [int(v) for v in summary["q"]]
    yerr = np.vstack(
        [
            (summary["calibration_slope"] - summary["calibration_slope_low"]).to_numpy(),
            (summary["calibration_slope_high"] - summary["calibration_slope"]).to_numpy(),
        ]
    )
    ax_slp.errorbar(
        summary["q"],
        summary["calibration_slope"],
        yerr=yerr,
        marker="o",
        markersize=5.2,
        markeredgecolor="white",
        markeredgewidth=0.6,
        linewidth=1.6,
        capsize=3.2,
        color="#1F4E79",
        zorder=3,
    )
    ax_slp.axhline(1.0, linestyle="--", color="#555555", linewidth=1.1, zorder=2)
    ax_slp.text(
        42,
        1.0012,
        r"Theory ($1$)",
        color="#444444",
        fontsize=8.2,
        va="bottom",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.7),
    )
    ax_slp.text(
        44,
        float(summary["calibration_slope"].iloc[0]) + 0.0025,
        f"{float(summary['calibration_slope'].iloc[0]):.3f}",
        fontsize=7.9,
        color="#1F4E79",
        ha="left",
    )
    ax_slp.text(
        312,
        float(summary["calibration_slope"].iloc[-1]) + 0.0032,
        f"{float(summary['calibration_slope'].iloc[-1]):.3f}",
        fontsize=7.9,
        color="#1F4E79",
        ha="right",
    )

    ax_slp.set_xscale("log", base=2)
    ax_slp.set_xticks(q_vals)
    ax_slp.set_xticklabels([str(v) for v in q_vals])
    ax_slp.set_ylim(0.996, 1.036)
    ax_slp.set_yticks([1.00, 1.01, 1.02, 1.03])
    ax_slp.set_xlabel(r"Sample scale $q$")
    ax_slp.set_ylabel(r"Fitted slope $c_q$")
    ax_slp.set_title(r"(b) Fitted slope vs.\ sample scale", pad=5)

    fig.subplots_adjust(top=0.86, bottom=0.21, left=0.10, right=0.985)
    fig.savefig(OUT_DIR / "exp2_gamma_calibration.pdf", bbox_inches="tight")
    plt.close(fig)


def draw_exp3() -> None:
    horizons = pd.read_csv(TABLES / "exp3_horizon_summary.csv")
    slopes = pd.read_csv(TABLES / "exp3_slope_summary.csv")

    colors = {0.0: "#1F4E79", 0.25: "#117A65", 0.5: "#B9770E", 0.75: "#D35400", 1.0: "#B01E28"}
    markers = {0.0: "o", 0.25: "s", 0.5: "^", 0.75: "D", 1.0: "P"}
    linestyles = {0.0: "-", 0.25: "--", 0.5: "-.", 0.75: ":", 1.0: (0, (5, 1.4))}

    fig, (ax_h, ax_exp) = plt.subplots(
        1, 2, figsize=(6.8, 2.25), gridspec_kw={"wspace": 0.28}
    )
    for ax in (ax_h, ax_exp):
        style_axes(ax)

    for beta in sorted(horizons["beta"].unique()):
        b = float(beta)
        rows = horizons[horizons["beta"] == beta].sort_values("horizon")
        ax_h.plot(
            rows["horizon"],
            rows["loss"],
            marker=markers[b],
            linestyle=linestyles[b],
            markersize=4.4,
            markeredgecolor="white",
            markeredgewidth=0.5,
            linewidth=1.55,
            color=colors[b],
            zorder=3,
        )
        ax_h.fill_between(
            rows["horizon"],
            rows["loss_low"],
            rows["loss_high"],
            color=colors[b],
            alpha=0.15,
            linewidth=0,
            zorder=2,
        )
        y_end = float(rows["loss"].iloc[-1])
        ax_h.text(
            274,
            y_end,
            rf"$\beta={b:g}$",
            color=colors[b],
            fontsize=8.0,
            va="center",
            ha="left",
        )

    h_ticks = sorted(int(v) for v in horizons["horizon"].unique())
    ax_h.set_xscale("log", base=2)
    ax_h.set_yscale("log")
    ax_h.set_xticks(h_ticks)
    ax_h.set_xticklabels([str(v) for v in h_ticks], fontsize=7.8)
    ax_h.set_xlim(28, 490)
    ax_h.set_ylim(5e-4, 0.085)
    ax_h.set_xlabel(r"Horizon $H$")
    ax_h.set_ylabel("Policy loss")
    ax_h.set_title("(a) Policy loss across horizons", pad=5)

    beta_vals = slopes["beta"].to_numpy(dtype=float)
    loss_vals = slopes["loss_slope"].to_numpy(dtype=float)
    yerr = np.vstack(
        [
            loss_vals - slopes["loss_slope_low"].to_numpy(dtype=float),
            slopes["loss_slope_high"].to_numpy(dtype=float) - loss_vals,
        ]
    )
    ax_exp.plot(
        beta_vals,
        slopes["target_slope"],
        linestyle="--",
        linewidth=1.1,
        color="#666666",
        zorder=2,
    )
    ax_exp.plot(
        beta_vals,
        loss_vals,
        linestyle="-",
        linewidth=1.35,
        color="#1F4E79",
        zorder=3,
    )
    ax_exp.errorbar(
        beta_vals,
        loss_vals,
        yerr=yerr,
        fmt="o",
        markersize=5.0,
        color="#1F4E79",
        markerfacecolor="#1F4E79",
        markeredgecolor="white",
        markeredgewidth=0.35,
        elinewidth=0.95,
        capsize=1.8,
        zorder=4,
    )
    ax_exp.plot(
        beta_vals,
        slopes["gamma_slope"],
        marker="o",
        markersize=2.6,
        linestyle="none",
        color="#C0392B",
        markerfacecolor="#C0392B",
        markeredgecolor="white",
        markeredgewidth=0.0,
        zorder=5,
    )
    ax_exp.set_xlim(-0.07, 1.07)
    ax_exp.set_xticks(beta_vals)
    ax_exp.set_xticklabels([f"{v:g}" for v in beta_vals])
    ax_exp.set_ylim(0.92, 2.22)
    ax_exp.set_yticks([1.0, 1.25, 1.5, 1.75, 2.0])
    ax_exp.set_xlabel(r"Persistence parameter $\beta$")
    ax_exp.set_ylabel("Fitted horizon exponent")
    ax_exp.set_title("(b) Growth exponent", pad=5)
    exp_handles = [
        Line2D([0], [0], color="#1F4E79", linestyle="-", linewidth=1.35, marker="o", markersize=5.0, markerfacecolor="#1F4E79", markeredgecolor="white", markeredgewidth=0.35, label="Policy loss"),
        Line2D([0], [0], color="#C0392B", linestyle="none", marker="o", markersize=2.6, markerfacecolor="#C0392B", markeredgecolor="#C0392B", markeredgewidth=0.0, label=r"$\Gamma$"),
        Line2D([0], [0], color="#666666", linestyle="--", linewidth=1.1, label=r"$1+\beta$"),
    ]
    ax_exp.legend(
        handles=exp_handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#E2E8F0",
        fontsize=7.9,
        handlelength=1.7,
        borderpad=0.3,
    )

    fig.subplots_adjust(top=0.86, bottom=0.20, left=0.095, right=0.985)
    fig.savefig(OUT_DIR / "exp3_persistence_scaling.pdf", bbox_inches="tight")
    plt.close(fig)


def draw_exp4() -> None:
    rows = pd.read_csv(FROZEN / "locality_v21_formal/exp4_v21_raw.csv")
    selected = pd.read_csv(TABLES / "exp4_v21_selected.csv")

    q_specs = [
        (20, r"$q=20$", "#1F4E79"),
        (40, r"$q=40$", "#2563EB"),
        (80, r"$q=80$", "#0F766E"),
        (160, r"$q=160$", "#D97706"),
        (320, r"$q=320$", "#C0392B"),
    ]
    eta_window = [1e-3, 3e-3, 1e-2]

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(6.8, 2.25), gridspec_kw={"wspace": 0.28}
    )
    style_axes(ax_l)
    style_axes(ax_r)

    for qv, lbl, col in q_specs:
        meds, q25s, q75s = [], [], []
        for ev in eta_window:
            sub = rows[(rows["q"] == qv) & np.isclose(rows["eta"], ev)]["new_loc"].to_numpy(dtype=float)
            meds.append(float(np.median(sub)))
            q25s.append(float(np.quantile(sub, 0.25)))
            q75s.append(float(np.quantile(sub, 0.75)))
        ax_l.plot(
            eta_window,
            meds,
            color=col,
            linestyle="-",
            linewidth=1.25,
            marker="o",
            markersize=2.8,
            markeredgecolor="white",
            markeredgewidth=0.3,
            label=lbl,
            zorder=3,
        )
        ax_l.fill_between(
            eta_window,
            q25s,
            q75s,
            color=col,
            alpha=0.14,
            linewidth=0,
            zorder=2,
        )

    ax_l.axhline(1.0, color="#444444", linestyle="--", linewidth=1.05, zorder=2)
    ax_l.text(
        9.0e-4,
        1.07,
        r"Threshold $1$",
        color="#444444",
        fontsize=7.4,
        va="bottom",
        ha="left",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.35),
        zorder=5,
    )
    ax_l.set_xscale("log")
    ax_l.set_yscale("log")
    ax_l.set_xlim(8.2e-4, 1.25e-2)
    ax_l.set_ylim(0.17, 6.8)
    ax_l.set_xticks([1e-3, 3e-3, 1e-2])
    ax_l.set_xticklabels([r"$10^{-3}$", r"$3\times 10^{-3}$", r"$10^{-2}$"])
    ax_l.set_yticks([0.2, 0.5, 1.0, 2.0, 5.0])
    ax_l.set_yticklabels(["0.2", "0.5", "1", "2", "5"])
    ax_l.minorticks_off()
    ax_l.set_xlabel(r"KL parameter $\eta$")
    ax_l.set_ylabel(r"$\widehat{L}_{\mathrm{ACI}}(\eta)$")
    ax_l.set_title("(a) Locality check near threshold", pad=5)
    ax_l.legend(
        loc="lower right",
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#E2E8F0",
        fontsize=7.3,
        handlelength=1.4,
        handletextpad=0.3,
        columnspacing=0.75,
        labelspacing=0.2,
        borderpad=0.28,
    )

    q_vals = sorted(int(v) for v in selected["q"].unique())
    sel_etas = [
        float(np.median(selected[selected["q"] == qv]["data_eta"].to_numpy(dtype=float)))
        for qv in q_vals
    ]
    ax_r.plot(
        q_vals,
        sel_etas,
        color="#1F4E79",
        linestyle="-",
        linewidth=1.6,
        marker="o",
        markersize=4.6,
        markeredgecolor="white",
        markeredgewidth=0.45,
        zorder=3,
    )
    ax_r.set_xscale("log", base=2)
    ax_r.set_xticks(q_vals)
    ax_r.set_xticklabels([str(v) for v in q_vals])
    ax_r.set_ylim(0.8e-3, 3.25e-3)
    ax_r.set_yticks([1e-3, 2e-3, 3e-3])
    ax_r.set_yticklabels([r"$10^{-3}$", r"$2\times 10^{-3}$", r"$3\times 10^{-3}$"])
    ax_r.set_xlabel(r"Sample scale $q$")
    ax_r.set_ylabel(r"Largest passing $\eta$")
    ax_r.set_title(r"(b) Data-based choice of $\eta$", pad=5)

    fig.subplots_adjust(top=0.86, bottom=0.20, left=0.095, right=0.985)
    fig.savefig(OUT_DIR / "exp4_locality_check.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    apply_pub_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    draw_exp1()
    draw_exp2()
    draw_exp3()
    draw_exp4()
    print("Generated all 4 updated experiment figures in", OUT_DIR)


if __name__ == "__main__":
    main()
