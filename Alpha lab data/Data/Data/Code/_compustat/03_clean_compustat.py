"""
清洗 Compustat 财报：季度表单季化 + 去重，年度表类型转换 + 校验。只读 raw/，结果写到 clean/，原始文件不动。

输入：raw/comp_fundq.parquet、raw/comp_funda.parquet（01_download_raw.py 的输出）
输出：clean/comp_fundq.parquet、clean/comp_funda.parquet，主键均为 (gvkey, datadate) 且唯一
      clean/clean_compustat_report.txt

步骤：
    1. 类型：Compustat 数值列在 parquet 里是 decimal，统一转成 float64
    2. 单季化（在去重之前做）：
       oancfy、capxy、dvy 是财年内累计值（YTD），差分得到单季值 oancfq、capxq、dvq：
           q_val = y_val                       若 fqtr = 1
                 = y_val - 上一季度的 y_val     若 fqtr = 2/3/4，且上一季度存在
                 = 缺失                        其他情况（上一季度缺失或不连续）
       "上一季度"要求 gvkey、fyr、fyearq 都相同且 fqtr 恰好小 1。
       必须在去重之前做：财年变更的公司在新旧两套 fyr 下各有一条序列，先去重会把其中一套序列打断。
    3. 去重（无前视偏差）：公司变更财年结束月（fyr）时，同一个 (gvkey, datadate) 可能在新旧两套口径下各有一条。
       保留优先级依次为：
           a. fqtr 非空（旧口径残留行通常缺 fqtr 和利润表项目）
           b. 非空数值字段更多
           c. fyearq 更大（变更过渡期新财年口径的财年编号通常更新；不用全样本未来最后一期的 fyr，避免前视）
    4. 年度表：类型转换 + (gvkey, datadate) 唯一性校验（极少数早期财年变更重复按非空字段数去重）
    5. 两张表都删除基金类证券（SIC 6722 开放式基金/ETF、6726 封闭式基金/单位信托）：
       年度表优先用当年历史 sich，季度表用不晚于该季度的最近一期年报 sich；sich 缺失时回退 comp.company 的当前 sic。
    6. capxq 为 YTD 差分所得，约 2% 为负（年内追溯调整），保留原值并在报告中计数
"""

import os
import time
import warnings
from pathlib import Path

import polars as pl

BASE = Path(__file__).resolve().parent
SRC = BASE / "raw" / "comp_fundq.parquet"
SRC_A = BASE / "raw" / "comp_funda.parquet"
SRC_CO = BASE / "raw" / "comp_company.parquet"
FUND_SIC_STR = ["6722", "6726"]
FUND_SIC_INT = [6722, 6726]
OUT_DIR = BASE / "clean"
YTD_COLS = {"oancfy": "oancfq", "capxy": "capxq", "dvy": "dvq"}
KEY = ["gvkey", "datadate"]

lines = []


def say(text=""):
    print(text)
    lines.append(text)


def atomic_write_parquet(df: pl.DataFrame, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    df.write_parquet(tmp, compression="zstd")
    os.replace(tmp, path)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(exist_ok=True)
    df = pl.read_parquet(SRC)
    say(f">>> 读取 {SRC.name}：{df.height:,} 行，{df.width} 列（{df['datadate'].min():%Y-%m-%d} ~ {df['datadate'].max():%Y-%m-%d}）")

    # ---------------- 1. decimal -> float64 ----------------
    dec = [c for c, t in df.schema.items() if isinstance(t, pl.Decimal)]
    casts = [pl.col(c).cast(pl.Float64) for c in dec] + [pl.col("fqtr").cast(pl.Int8)]
    df = df.with_columns(casts)
    say(f">>> [1/3] {len(dec)} 个 decimal 列转为 float64")

    # ---------------- 2. 单季化 ----------------
    active_ytd = {y: q for y, q in YTD_COLS.items() if y in df.columns}
    grp = ["gvkey", "fyr", "fyearq"]
    df = df.sort(grp + ["fqtr", "datadate"])
    prev_q = pl.col("fqtr").shift(1).over(grp)
    exprs = []
    for y, q in active_ytd.items():
        prev = pl.col(y).shift(1).over(grp)
        exprs.append(
            pl.when(pl.col("fqtr") == 1).then(pl.col(y))
            .when(prev_q == pl.col("fqtr") - 1).then(pl.col(y) - prev)
            .otherwise(None)
            .alias(q)
        )
    df = df.with_columns(exprs)
    say(">>> [2/3] 单季化（按 gvkey, fyr, fyearq 分组，fqtr 连续才差分）")
    for y, q in active_ytd.items():
        ny, nq = df[y].is_not_null().sum(), df[q].is_not_null().sum()
        say(f"    {y} 非空 {ny:,} -> {q} 非空 {nq:,}（损失 {ny - nq:,}，上一季度缺失）")

    # ---------------- 3. 去重（无前视偏差） ----------------
    num = [c for c, t in df.schema.items() if t == pl.Float64]
    df = df.with_columns(
        pl.col("fqtr").is_not_null().alias("_has_q"),
        pl.sum_horizontal([pl.col(c).is_not_null() for c in num]).alias("_nn"),
        pl.col("fyearq").fill_null(-1).alias("_fy"),
    )
    n_dup = df.height - df.select(KEY).unique().height
    df = (
        df.sort(KEY + ["_has_q", "_nn", "_fy", "fyr"], descending=[False, False, True, True, True, True])
        .unique(subset=KEY, keep="first", maintain_order=True)
        .drop("_has_q", "_nn", "_fy")
        .sort(KEY)
    )
    say(f">>> [3/3] 季度表去重：删除 {n_dup:,} 行，剩 {df.height:,} 行")
    assert df.height == df.select(KEY).unique().height

    # ---------------- 核对 ----------------
    say("")
    say(">>> 核对")
    q1 = df.filter((pl.col("fqtr") == 1) & pl.col("saleq").is_not_null() & pl.col("saley").is_not_null())
    say(f"    Q1 的 saleq == saley：{((q1['saleq'] - q1['saley']).abs() < 0.01).mean():.2%}（应接近 100%）")
    q1 = df.filter((pl.col("fqtr") == 1) & pl.col("oancfq").is_not_null())
    say(f"    Q1 的 oancfq == oancfy：{(q1['oancfq'] == q1['oancfy']).mean():.2%}（应为 100%）")
    if "curcdq" in df.columns:
        say(f"    季度表币种分布：{df['curcdq'].value_counts().to_dicts()}")
    # 差分得到的单季资本开支可能为负（年内追溯调整/重分类），保留原值，由特征构建者决定缩尾或置零
    neg = df.filter(pl.col("capxq") < 0).height
    say(f"    capxq < 0：{neg:,} 行（占非空 {neg / max(df['capxq'].is_not_null().sum(), 1):.2%}），保留原值")

    # ---------------- 5. 删除基金类证券 ----------------
    # 行业码取当时的历史值：用年度表最近一期（datadate 不晚于本季度）的 sich，缺失时回退 comp.company 当前 sic
    co_sic = pl.read_parquet(SRC_CO, columns=["gvkey", "sic"])
    funds_q = co_sic.filter(pl.col("sic").is_in(FUND_SIC_STR))["gvkey"].implode()
    sich = (
        pl.read_parquet(SRC_A, columns=["gvkey", "datadate", "sich"])
        .with_columns(pl.col("sich").cast(pl.Int32))
        .drop_nulls("sich")
        .sort("datadate")
    )
    n0 = df.height
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # 已按 datadate 全局排序
        df = df.sort("datadate").join_asof(sich, on="datadate", by="gvkey", strategy="backward")
    df = (
        df.join(co_sic, on="gvkey", how="left")
        .filter(
            ~pl.when(pl.col("sich").is_not_null())
            .then(pl.col("sich").is_in(FUND_SIC_INT))
            .otherwise(pl.col("sic").is_in(FUND_SIC_STR))
            .fill_null(False)
        )
        .drop(["sich", "sic"])
        .sort(KEY)
    )
    say("")
    say(f">>> 删除 SIC {'/'.join(FUND_SIC_STR)}（基金类）：季度表删除 {n0 - df.height:,} 行，剩 {df.height:,} 行")

    atomic_write_parquet(df, OUT_DIR / "comp_fundq.parquet")
    say(f"    输出 {OUT_DIR / 'comp_fundq.parquet'}：{df.height:,} 行，{df.width} 列")

    # ---------------- 4. 年度表 ----------------
    say("")
    fa = pl.read_parquet(SRC_A)
    say(f">>> 读取 {SRC_A.name}：{fa.height:,} 行，{fa.width} 列（{fa['datadate'].min():%Y-%m-%d} ~ {fa['datadate'].max():%Y-%m-%d}）")
    dec_a = [c for c, t in fa.schema.items() if isinstance(t, pl.Decimal)]
    casts_a = [pl.col(c).cast(pl.Float64) for c in dec_a]
    if "sich" in fa.columns:
        casts_a.append(pl.col("sich").cast(pl.Int32))
    fa = fa.with_columns(casts_a)

    # 年度表去重保护（1950-1999 偶发财年变更同日两条记录）
    n_dup_a = fa.height - fa.select(KEY).unique().height
    if n_dup_a > 0:
        num_a = [c for c, t in fa.schema.items() if t == pl.Float64]
        fa = (
            fa.with_columns(
                pl.sum_horizontal([pl.col(c).is_not_null() for c in num_a]).alias("_nn"),
                pl.col("fyear").fill_null(-1).alias("_fy"),
            )
            .sort(KEY + ["_nn", "_fy", "fyr"], descending=[False, False, True, True, True])
            .unique(subset=KEY, keep="first", maintain_order=True)
            .drop("_nn", "_fy")
            .sort(KEY)
        )
    assert fa.height == fa.select(KEY).unique().height

    n0 = fa.height
    if "sich" in fa.columns:
        # 优先使用当年历史行业码 sich，sich 缺失时回退到 comp_company 的静态 sic
        fa = (
            fa.join(co_sic, on="gvkey", how="left")
            .filter(
                ~pl.when(pl.col("sich").is_not_null())
                .then(pl.col("sich").is_in(FUND_SIC_INT))
                .otherwise(pl.col("sic").is_in(FUND_SIC_STR))
            )
            .drop("sic")
        )
    else:
        fa = fa.filter(~pl.col("gvkey").is_in(funds_q))

    atomic_write_parquet(fa, OUT_DIR / "comp_funda.parquet")
    say(f">>> 年度表 {SRC_A.name}：{len(dec_a)} 个 decimal 列转为 float64，去重 {n_dup_a:,} 行；"
        f"删除基金类 {n0 - fa.height:,} 行")
    say(f"    输出 {OUT_DIR / 'comp_funda.parquet'}：{fa.height:,} 行，{fa.width} 列")

    say("")
    say(f">>> 完成，用时 {time.time() - t0:.1f} 秒。")
    (OUT_DIR / "clean_compustat_report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
