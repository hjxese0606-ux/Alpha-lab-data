"""
覆盖率诊断：股票池内的股票-月，有多少能在当时拿到一份可用财报。

诊断按以下财报可用规则计算：
    1. 财报用 clean/（已剔除基金）
    2. 报告期末和当月最后交易日必须属于同一段连续的公司–证券链接
    3. 季报在 datadate + 4 个月的月末才可得；若实际公告日 rdq 更晚，推迟到 rdq 次日所在月月末
       （rdq 次日晚于该月市场最后一个交易日时，即月末收盘后公告，再顺延一个月）
    4. 一份季报最多沿用 12 个月（可得之后）
    5. 有财报 = atq 为有限数值（总资产是几乎所有特征的分母）

输出：clean/coverage_report.txt（整体、逐年、按个股的分布）
"""

import argparse
import sys
import warnings
from pathlib import Path

import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(__file__).resolve().parent            # IPCA/：link.parquet、clean/
DAILY = BASE.parent / "Data" / "crsp_clean_daily.parquet"
LAG_MONTHS, MAX_AGE_MONTHS = 4, 12


def require_files(paths):
    missing = [str(p) for p in paths if not Path(p).is_file()]
    if missing:
        sys.exit("缺少输入文件：\n  " + "\n  ".join(missing))

lines = []


def say(s=""):
    print(s)
    lines.append(s)


def rate(value):
    return f"{value:.1%}" if value is not None else "无样本"


def main(daily_path=None, link_path=None, quarter_path=None, report=None):
    lines.clear()
    daily_path = daily_path or DAILY
    link_path = link_path or BASE / "link.parquet"
    quarter_path = quarter_path or BASE / "clean" / "comp_fundq.parquet"
    report = report or BASE / "clean" / "coverage_report.txt"
    require_files([daily_path, link_path, quarter_path])
    report.parent.mkdir(parents=True, exist_ok=True)
    # 退市收益记录不增加股票池交易日；存量文件没有该列时沿用旧口径。
    daily = pl.scan_parquet(daily_path)
    if "delist_event_only" in daily.collect_schema():
        daily = daily.filter(~pl.col("delist_event_only").fill_null(False))
    m = (
        daily.select(pl.col("permno").cast(pl.Int64), pl.col("date").cast(pl.Datetime("ns")))
        .drop_nulls(["permno", "date"])
        .with_columns(pl.col("date").dt.month_end().alias("mo"))
        .group_by(["permno", "mo"]).agg(pl.col("date").max().alias("last_trade"))
        .collect().sort("last_trade")
    )
    link = (
        pl.read_parquet(link_path)
        .select(
            pl.col("gvkey").cast(pl.String), pl.col("permno").cast(pl.Int64),
            pl.col("linkdt", "linkenddt").cast(pl.Datetime("ns")),
        )
        .sort(["permno", "linkdt"])
        # 主副证券和匹配依据的变化不打断同一公司的连续区间。
        .with_columns(
            (
                (pl.col("gvkey") != pl.col("gvkey").shift().over("permno"))
                | (pl.col("linkdt") > pl.col("linkenddt").shift().over("permno") + pl.duration(days=1))
            ).fill_null(True).alias("_new")
        )
        .with_columns(pl.col("_new").cum_sum().over("permno").alias("_run"))
        .group_by(["permno", "_run", "gvkey"])
        .agg(pl.col("linkdt").min(), pl.col("linkenddt").max())
        .sort("linkdt")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m = m.join_asof(link, left_on="last_trade", right_on="linkdt", by="permno")
    m = m.with_columns(
        pl.when(pl.col("last_trade") <= pl.col("linkenddt")).then(pl.col("_run")).alias("_run")
    ).sort("mo")
    fq = pl.read_parquet(
        quarter_path, columns=["gvkey", "datadate", "rdq", "atq"]
    ).with_columns(pl.col("gvkey").cast(pl.String), pl.col("datadate", "rdq").cast(pl.Datetime("ns")))

    fixed = pl.col("datadate").dt.offset_by(f"{LAG_MONTHS}mo").dt.month_end()
    # 可交易日 = rdq + 1 天；晚于所在月市场最后一个交易日（月末收盘后公告）时顺延到下个月末，与引擎一致
    mkt_last = m.group_by("mo").agg(pl.col("last_trade").max().alias("_mkt_last"))
    fq = (
        fq.with_columns((pl.col("rdq") + pl.duration(days=1)).alias("_r1"))
        .join(mkt_last, left_on=pl.col("_r1").dt.month_end(), right_on="mo", how="left")
    )
    late = (
        pl.when(pl.col("_r1") > pl.col("_mkt_last"))
        .then(pl.col("_r1").dt.month_end().dt.offset_by("1mo").dt.month_end())
        .otherwise(pl.col("_r1").dt.month_end())
    )
    rdq_ok = pl.col("rdq").is_not_null() & (pl.col("rdq") >= pl.col("datadate"))
    rpt = (
        fq.join(link, on="gvkey", how="inner")
        .filter(pl.col("datadate").is_between(pl.col("linkdt"), pl.col("linkenddt")))
        .with_columns(
            pl.when(rdq_ok).then(pl.max_horizontal(fixed, late)).otherwise(fixed)
            .cast(pl.Datetime("ns")).alias("avail")
        )
        .select("permno", "_run", "datadate", "avail", "atq")
        .sort("datadate")
        .unique(["permno", "_run", "avail"], keep="last")
        .sort(["permno", "_run", "avail"])
        # 与引擎一致：推迟后旧报表可能晚于新报表可得，删掉，
        # 避免 as-of 合并从新报表倒退回旧报表
        .with_columns(pl.col("datadate").cum_max().shift(1).over(["permno", "_run"]).alias("_seen"))
        .filter(pl.col("_seen").is_null() | (pl.col("datadate") > pl.col("_seen")))
        .drop("_seen")
        .sort("avail")
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = m.join_asof(rpt, left_on="mo", right_on="avail", by=["permno", "_run"], strategy="backward")
    out = out.with_columns(
        (
            pl.col("avail").is_not_null()
            & (pl.col("mo") <= pl.col("avail").dt.offset_by(f"{MAX_AGE_MONTHS}mo").dt.month_end())
            & pl.col("atq").is_finite().fill_null(False)
        ).alias("has_report")
    )

    n = out.height
    if n == 0:
        say("没有股票-月观测。")
        report.write_text("\n".join(lines), encoding="utf-8")
        return
    say("股票-月覆盖率（链接有效期内、扣除披露滞后、12 个月内有一份季报）")
    say("=" * 66)
    say(f"  股票池内股票-月  : {n:,}（{out['mo'].min():%Y-%m} ~ {out['mo'].max():%Y-%m}，{out['permno'].n_unique():,} 只股票）")
    say(f"  有可用财报      : {out['has_report'].sum():,} ({out['has_report'].mean():.1%})")
    for lo, hi in [(1963, 2025), (2000, 2025)]:
        s = out.filter(pl.col("mo").dt.year().is_between(lo, hi))
        say(f"  其中 {lo}-{hi}   : {rate(s['has_report'].mean())}")

    y = (
        out.group_by(pl.col("mo").dt.year().alias("y"))
        .agg(pl.len().alias("tot"), pl.col("has_report").sum().alias("ok"))
        .with_columns((pl.col("ok") / pl.col("tot")).alias("rate"))
        .sort("y")
    )
    say("\n逐年（年份  股票-月  有财报  覆盖率）:")
    for r in y.iter_rows(named=True):
        say(f"  {r['y']}  {r['tot']:>9,}  {r['ok']:>9,}  {r['rate']:>6.1%}")

    per = (
        out.group_by("permno")
        .agg(pl.len().alias("n_mo"), pl.col("has_report").sum().alias("n_ok"))
        .with_columns((pl.col("n_ok") / pl.col("n_mo")).alias("ratio"))
    )
    say("\n按个股（有财报的月份占该股池内月份的比例）:")
    for lo, hi, lab in [
        (0.9999, 1.0001, "100% 全程"), (0.95, 0.9999, "95-99%"), (0.8, 0.95, "80-95%"),
        (0.5, 0.8, "50-80%"), (0.0, 0.5, "1-50%"), (-1.0, 0.0, "完全无"),
    ]:
        k = per.filter((pl.col("ratio") > lo) & (pl.col("ratio") <= hi)).height
        say(f"  {lab:<12} {k:>7,} 只  ({k / per.height:>5.1%})")
    say(f"\n个股覆盖率中位数: {per['ratio'].median():.1%}")

    report.write_text("\n".join(lines), encoding="utf-8")


def cli():
    parser = argparse.ArgumentParser(description="计算股票-月的 Compustat 财报覆盖率。")
    parser.add_argument("--alphalab-data", type=Path, help="解压后 AlphaLabWS 的 Data 目录")
    parser.add_argument("--report", type=Path, help="新覆盖率报告路径")
    args = parser.parse_args()
    if args.alphalab_data is None:
        main(report=args.report)
        return
    root = args.alphalab_data
    report = args.report or Path.cwd() / "coverage_report_alphalab.txt"
    bundled_report = root / "Compustat" / "clean" / "coverage_report.txt"
    if report.resolve() == bundled_report.resolve():
        parser.error("请为诊断结果指定一个新文件路径。")
    main(
        daily_path=root / "CRSP" / "crsp_clean_daily.parquet",
        link_path=root / "Compustat" / "link.parquet",
        quarter_path=root / "Compustat" / "clean" / "comp_fundq.parquet",
        report=report,
    )


if __name__ == "__main__":
    cli()
