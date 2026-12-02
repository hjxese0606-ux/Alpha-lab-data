"""按区间构建 CRSP–Compustat 链接。优先用时点 CUSIP，静态代码只作回退。

输入为清洗后的财报和原始证券表。comp_sec_idhist.parquet（Compustat 历史 CUSIP 及有效期）可选，
缺失或为空时退回只用当前 CUSIP，并打印醒目警告。
输出为 link.parquet 与 link_report.txt。链接为闭区间，保留未覆盖的时间间隔。

匹配规则（第五轮方案，2026-11-28 采用，并修改了表头回退的范围）：
    1. 历史标识：CRSP 区间当时的 CUSIP 与 Compustat 证券 CUSIP 精确一致（8 位）。有 sec_idhist 时，
       链接期取 CRSP 属性区间、Compustat 财报存续期（前后各 366 天）与该 CUSIP 生效期三者的交集；
       没有历史记录的证券用当前 CUSIP（不限生效期）。
    2. 表头回退：用 CRSP 表头 CUSIP 再匹配一次，只接受已由第 1 层唯一确认的 (permno, gvkey)，
       且优先级最低，任何时点只要有第 1 层证据就以第 1 层为准。
       （第五轮原版把做过第 1 层匹配的 CRSP 区间整段排除在回退之外。sec_idhist 多从 1986 年底
       才有记录，区间里 1986 年以前的部分因此两层都不匹配，早期历史大量丢失；这里取消该排除。）
    3. 每个 permno 在每个时点取证据最强的公司；同等强度的证据指向不同公司时该段留空。
    4. 主/副证券按 PRIHISTUSA 的有效期逐段判定；同一 permno、同一 gvkey 任一时点 P 唯一（有检查）。
"""

from collections import defaultdict
from datetime import date, timedelta
import os
import sys
import time
from pathlib import Path

import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(__file__).resolve().parent
RAW = BASE / "raw"
CLEAN = BASE / "clean"
REPORT = BASE / "link_report.txt"
DAY = timedelta(days=1)
OPEN_END = date(9999, 12, 30)
ISSUE = ["gvkey", "iid"]
LINK_COLS = ["gvkey", "permno", "iid", "linkdt", "linkenddt", "linktype", "linkprim", "match_method"]
LINK_SCHEMA = {
    "gvkey": pl.String, "permno": pl.Int64, "iid": pl.String,
    "linkdt": pl.Date, "linkenddt": pl.Date, "linktype": pl.String,
    "linkprim": pl.String, "match_method": pl.String, "n_intervals": pl.UInt32,
}
lines = []


def say(text=""):
    print(text)
    lines.append(text)


def require_files(paths):
    missing = [str(p) for p in paths if not Path(p).is_file()]
    if missing:
        sys.exit("缺少依赖文件，请先运行 01_download_raw.py 和 03_clean_compustat.py：\n  " + "\n  ".join(missing))


def cusip8(column):
    value = pl.col(column).cast(pl.String).str.strip_chars().str.to_uppercase().str.slice(0, 8)
    return pl.when(value.str.contains(r"^[0-9A-Z]{8}$")).then(value)


def ticker(column):
    return pl.col(column).cast(pl.String).str.strip_chars().str.to_uppercase().replace("", None)


def segments(rows, boundaries=()):
    """在证据的变化点切分闭区间，逐段返回生效的记录。"""
    starts, stops = defaultdict(list), defaultdict(list)
    for i, row in enumerate(rows):
        starts[row["linkdt"]].append(i)
        stops[row["linkenddt"] + DAY].append(i)
    dates = sorted(set(starts) | set(stops) | set(boundaries))
    active = {}
    for start, stop in zip(dates, dates[1:]):
        for i in stops.get(start, ()):
            del active[i]
        for i in starts.get(start, ()):
            active[i] = rows[i]
        if active:
            yield start, stop - DAY, active.values()


def issue_candidates(fa, fq):
    reports = pl.concat([fa, fq])
    span = reports.group_by("gvkey").agg(
        (pl.col("datadate").min() - pl.duration(days=366)).alias("comp_start"),
        (pl.col("datadate").max() + pl.duration(days=366)).alias("comp_end"),
    )
    security = pl.read_parquet(RAW / "comp_security.parquet")
    tags = security.select(
        pl.col("gvkey").cast(pl.String), pl.col("iid").cast(pl.String).str.strip_chars(),
        ticker("tic").alias("comp_tic"),
        (pl.col("tpci").cast(pl.String) == "0").fill_null(False).alias("comp_common"),
        cusip8("cusip").alias("cusip8"),
    ).drop_nulls(ISSUE)
    static = tags.drop_nulls("cusip8")
    path = RAW / "comp_sec_idhist.parquet"
    if path.is_file():
        history = (
            pl.read_parquet(path)
            .select(
                pl.col("gvkey").cast(pl.String), pl.col("iid").cast(pl.String).str.strip_chars(),
                cusip8("cusip").alias("cusip8"),
                pl.col("effdate").cast(pl.Date).alias("id_start"),
                pl.col("thrudate").cast(pl.Date).fill_null(OPEN_END).alias("id_end"),
            )
            .drop_nulls(ISSUE + ["cusip8", "id_start"])
            .filter(pl.col("id_start") <= pl.col("id_end"))
            .unique()
            .join(tags.drop("cusip8").unique(), on=ISSUE, how="left")
            .with_columns(pl.col("comp_common").fill_null(False), pl.lit(True).alias("timed"))
        )
    else:
        history = pl.DataFrame(schema={
            "gvkey": pl.String, "iid": pl.String, "cusip8": pl.String, "id_start": pl.Date,
            "id_end": pl.Date, "comp_tic": pl.String, "comp_common": pl.Boolean, "timed": pl.Boolean,
        })
    fallback = (
        reports.with_columns(cusip8("cusip").alias("cusip8"), ticker("tic").alias("comp_tic"))
        .drop_nulls("cusip8")
        .join(pl.concat([static.select("gvkey"), history.select("gvkey")]).unique(), on="gvkey", how="anti")
        .sort(["gvkey", "datadate", "cusip8", "comp_tic"], nulls_last=True, maintain_order=True)
        .unique(subset=["gvkey"], keep="last")
        .select("gvkey", pl.lit("01").alias("iid"), "comp_tic", pl.lit(False).alias("comp_common"), "cusip8")
    )
    static = pl.concat([static, fallback])
    header = static.with_columns(
        pl.lit(None, dtype=pl.Date).alias("id_start"),
        pl.lit(None, dtype=pl.Date).alias("id_end"),
        pl.lit(False).alias("timed"),
    )
    no_history = header.join(history.select(ISSUE).unique(), on=ISSUE, how="anti")
    candidates = pl.concat([history, no_history], how="diagonal").join(span, on="gvkey", how="inner")
    say(f"    历史 CUSIP 记录 {history.height:,}；静态回退证券记录 {no_history.height:,}。")
    if history.height == 0:
        say("    !! 没有可用的 comp_sec_idhist（文件缺失或为空），只能用当前 CUSIP 匹配。")
        say("       CUSIP 换过号的证券会漏配，表头回退在反向合并时可能接错公司；请补齐该文件后重建。")
    return candidates, header.join(span, on="gvkey", how="inner")


def match(crsp, ids, crsp_cusip, header=False):
    result = (
        crsp.join(ids, left_on=crsp_cusip, right_on="cusip8")
        .with_columns(
            pl.max_horizontal("secinfostartdt", "comp_start", "id_start").alias("linkdt"),
            pl.min_horizontal("secinfoenddt", "comp_end", "id_end").alias("linkenddt"),
            (pl.col("comp_tic") == pl.col("crsp_tic")).fill_null(False).alias("tic_match"),
        )
        .filter(pl.col("linkdt") <= pl.col("linkenddt"))
    )
    if header:
        method = pl.lit("hdr_cusip8")
    else:
        method = pl.when("timed").then(pl.lit("hist_idhist_cusip8")).otherwise(pl.lit("hist_cusip8"))
    return result.with_columns(method.alias("match_method"))


def identity_priority(row):
    return (
        row["match_method"] == "hdr_cusip8", not row["timed"], not row["tic_match"],
        not row["comp_common"], -row["secinfostartdt"].toordinal(),
    )


def build_link(candidates, history):
    primary = defaultdict(list)
    for row in history.iter_rows(named=True):
        primary[(row["gvkey"], row["iid"])].append((row["start"], row["end"]))
    by_company = defaultdict(list)
    n_ambiguous = 0
    for group in candidates.partition_by("permno"):
        for start, end, active in segments(group.to_dicts()):
            strongest = min(map(identity_priority, active))
            winners = [row for row in active if identity_priority(row) == strongest]
            if len({row["gvkey"] for row in winners}) > 1:
                n_ambiguous += 1
                continue
            row = min(winners, key=lambda r: (r["iid"], r["crsp_row_id"]))
            by_company[row["gvkey"]].append(dict(row, linkdt=start, linkenddt=end))
    say(f"    同等证据指向不同公司的区段：{n_ambiguous:,} 段，留空。")

    def primary_priority(row, dt):
        listed_primary = any(start <= dt <= end for start, end in primary[(row["gvkey"], row["iid"])])
        return (
            not listed_primary, not row["crsp_common"], not row["crsp_maj_exch"],
            not row["comp_common"], row["permno"], row["iid"],
        )

    output = []
    for gvkey, rows in by_company.items():
        boundaries = {
            point
            for iid in {r["iid"] for r in rows}
            for start, end in primary[(gvkey, iid)]
            for point in (start, end + DAY)
        }
        last = {}
        for start, end, active in segments(rows, boundaries):
            winner = min(active, key=lambda row: primary_priority(row, start))
            for row in active:
                result = {
                    "gvkey": gvkey, "permno": row["permno"], "iid": row["iid"],
                    "linkdt": start, "linkenddt": end,
                    "linktype": "LC" if row["tic_match"] else "LU",
                    "linkprim": "P" if row is winner else "C",
                    "match_method": row["match_method"], "crsp_rows": {row["crsp_row_id"]},
                }
                prev = last.get(row["permno"])
                if prev and prev["linkenddt"] + DAY == start and all(
                    prev[c] == result[c] for c in LINK_COLS if c not in {"linkdt", "linkenddt"}
                ):
                    prev["linkenddt"] = end
                    prev["crsp_rows"].update(result["crsp_rows"])
                else:
                    last[row["permno"]] = result
                    output.append(result)
    for row in output:
        row["n_intervals"] = len(row.pop("crsp_rows"))
    return pl.DataFrame(output, schema=LINK_SCHEMA).sort(["gvkey", "linkdt", "permno"])


def check_overlap(link, key):
    overlaps = (
        link.sort([key, "linkdt", "linkenddt"])
        .with_columns(pl.col("linkenddt").cum_max().shift(1).over(key).alias("previous_end"))
        .filter(pl.col("linkdt") <= pl.col("previous_end"))
    )
    if overlaps.height:
        raise ValueError(f"{key} 有 {overlaps.height} 条重叠链接。")


def main():
    needed = [
        CLEAN / "comp_funda.parquet", CLEAN / "comp_fundq.parquet",
        RAW / "comp_security.parquet", RAW / "comp_sec_history.parquet", RAW / "crsp_secinfo.parquet",
    ]
    lines.clear()
    require_files(needed)
    t0 = time.time()
    say(">>> 读取财报、证券属性与历史标识。")
    fa, fq = [
        pl.read_parquet(p, columns=["gvkey", "datadate", "cusip", "tic"])
        .cast({"gvkey": pl.String, "datadate": pl.Date, "cusip": pl.String, "tic": pl.String})
        .drop_nulls(["gvkey", "datadate"])
        for p in needed[:2]
    ]
    candidates, header = issue_candidates(fa, fq)
    pri = (
        pl.read_parquet(RAW / "comp_sec_history.parquet")
        .filter(pl.col("item") == "PRIHISTUSA")
        .select(
            pl.col("gvkey").cast(pl.String),
            pl.col("itemvalue").cast(pl.String).str.strip_chars().alias("iid"),
            pl.col("effdate").cast(pl.Date).alias("start"),
            pl.col("thrudate").cast(pl.Date).fill_null(OPEN_END).clip(upper_bound=OPEN_END).alias("end"),
        )
        .drop_nulls(["gvkey", "iid", "start"])
        .filter(pl.col("start") <= pl.col("end"))
    )
    crsp = (
        pl.read_parquet(RAW / "crsp_secinfo.parquet")
        .with_columns(
            pl.col("permno").cast(pl.Int64), pl.col("secinfostartdt").cast(pl.Date),
            pl.col("secinfoenddt").cast(pl.Date).fill_null(OPEN_END),
            pl.coalesce(cusip8("cusip"), cusip8("cusip9")).alias("hist_cusip8"),
            cusip8("hdrcusip").alias("hdr_cusip8"), ticker("ticker").alias("crsp_tic"),
            ((pl.col("sharetype") == "NS") & (pl.col("securitytype") == "EQTY")
             & (pl.col("securitysubtype") == "COM")).fill_null(False).alias("crsp_common"),
            pl.col("primaryexch").is_in(["N", "A", "Q"]).fill_null(False).alias("crsp_maj_exch"),
        )
        .drop_nulls(["permno", "secinfostartdt"])
        .filter(pl.col("secinfostartdt") <= pl.col("secinfoenddt"))
        .with_row_index("crsp_row_id")
    )
    exact = match(crsp, candidates, "hist_cusip8")
    verified = (
        exact.select("permno", "gvkey").unique()
        .with_columns(pl.len().over("permno").alias("_companies"))
        .filter(pl.col("_companies") == 1).drop("_companies")
    )
    # 表头回退不排除已做过第 1 层匹配的 CRSP 区间：第 1 层还要与 sec_idhist 生效期取交集，
    # 区间里生效期之前的部分若被排除，就两层都匹配不上。第 1 层证据在 build_link 中优先级更高，
    # 同一时点有第 1 层匹配时回退自动让位
    recovery = match(crsp, header, "hdr_cusip8", header=True).join(verified, on=["permno", "gvkey"], how="semi")
    say(f"    历史标识交集候选 {exact.height:,}；已验证主体的表头回退候选 {recovery.height:,}。")
    link = build_link(pl.concat([exact, recovery], how="diagonal"), pri)
    check_overlap(link, "permno")
    check_overlap(link.filter(pl.col("linkprim") == "P"), "gvkey")
    out_path = BASE / "link.parquet"
    tmp_path = BASE / "link.parquet.tmp"
    link.with_columns(pl.col("linkdt", "linkenddt").cast(pl.Datetime("ns"))).write_parquet(tmp_path, compression="zstd")
    os.replace(tmp_path, out_path)
    say(f"    链接 {link.height:,} 段，覆盖 {link['gvkey'].n_unique():,} 个 gvkey、"
        f"{link['permno'].n_unique():,} 个 PERMNO。重叠区间数为 0。")
    for column in ("linktype", "linkprim", "match_method"):
        say(f"    {column} 分布：{link[column].value_counts().to_dicts()}")

    # ---------------- 5. 财报级匹配率评估（年报 1958-2025 & 季报 1961-2025） ----------------
    say("")
    say(">>> 财报级匹配率核验（限定 linkprim='P' 避免多类股重复计数，且 datadate 落在 [linkdt, linkenddt] 内）")
    lp = link.filter(pl.col("linkprim") == "P")

    fa_m = (
        fa.join(lp, on="gvkey", how="inner")
        .filter(pl.col("datadate").is_between(pl.col("linkdt"), pl.col("linkenddt")))
        .select(["gvkey", "datadate"])
        .unique()
    )
    fq_m = (
        fq.join(lp, on="gvkey", how="inner")
        .filter(pl.col("datadate").is_between(pl.col("linkdt"), pl.col("linkenddt")))
        .select(["gvkey", "datadate"])
        .unique()
    )
    say(f"    年度财报匹配：{fa_m.height:,} / {fa.height:,} ({fa_m.height / max(fa.height, 1):.1%})")
    say(f"    季度财报匹配：{fq_m.height:,} / {fq.height:,} ({fq_m.height / max(fq.height, 1):.1%})")

    say("")
    say("    按年代统计季度财报匹配率（USD 非基金全集，含加拿大/OTC 未在三大交易所上市企业为分母）：")
    fq_dec = (
        fq.with_columns(((pl.col("datadate").dt.year() // 10) * 10).alias("decade"))
        .group_by("decade").agg(pl.len().alias("tot"))
        .join(
            fq_m.with_columns(((pl.col("datadate").dt.year() // 10) * 10).alias("decade"))
            .group_by("decade").agg(pl.len().alias("ok")),
            on="decade", how="left",
        )
        .fill_null(0)
        .sort("decade")
    )
    for r in fq_dec.iter_rows(named=True):
        say(f"      {r['decade']}s: {r['ok']:>8,} / {r['tot']:>8,}  ({r['ok'] / r['tot']:>6.1%})")

    say("")
    say(f">>> 完成，用时 {time.time() - t0:.1f} 秒。已写入 {out_path} 与 {REPORT}")
    REPORT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
