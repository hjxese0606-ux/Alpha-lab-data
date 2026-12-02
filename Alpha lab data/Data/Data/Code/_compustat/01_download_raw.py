"""
下载 IPCA 所需的全部原始数据（全历史版本：Compustat 1958 起 / 季报 1961 起点全覆盖）。

输出目录 raw/，每张表一个 parquet：
    comp_fundq.parquet          Compustat 季度财报（1961 起点全覆盖，USD 口径，含扩展字段）
    comp_funda.parquet          Compustat 年度财报（1958 起，给 1961 留足 3 年预热期，含历史行业码 sich）
    comp_company.parquet        公司静态信息（SIC、NAICS、财年结束月、IPO 日期）
    comp_security.parquet       证券级静态/当前属性（gvkey, iid, cusip, tic, tpci, exchg 等）
    comp_sec_history.parquet    证券级属性变更记录（美股主证券 PRIHISTUSA、交易所等及起止有效期 [effdate, thrudate]；不含历史 CUSIP）
    comp_names.parquet          公司级名称与主证券标识表
    crsp_secinfo.parquet        CRSP 证券属性区间表（1950 起，含 cusip、hdrcusip、ticker、交易所、行业、permco）
    crsp_dsi.parquet            CRSP 市场指数日收益（旧版 SIZ，1958 起，WRDS 只更新到 2024-12-31）
    ff_fivefactors.parquet      Fama-French 五因子 + 动量日频（1963-07 起，float64 小数口径）
    comp_sec_idhist.parquet     Compustat 历史 CUSIP 及有效期 [effdate, thrudate]（建链接表用；返回 0 行时不保存）
    crsp_dsi_ciz.parquet        CRSP CIZ 日指数（补 2025 年以后；与旧版 crsp_dsi 分开保存，不拼接）

设计说明：
    - 每张表先写 .tmp 临时文件再原子改名，再次运行自动跳过已存在的文件（断点续传）
    - Compustat 保留 indfmt='INDL'、datafmt='STD'、popsrc='D'、consol='C' 的合并报表口径，
      并限定美元计价（curcd='USD' / curcdq='USD'，兼容早期美国本土公司 curcd 为 NULL 的历史记录）
    - 本脚本只做下载与基础类型转换（如 FF 因子转 float64），去重和单季化在 03_clean_compustat.py 中完成
"""

import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from ipca_common import connect, query

RAW_DIR = Path(__file__).parent / "raw"
COMP_START_DATE = "1958-01-01"   # 覆盖季报 1961 起点，并为年报留出 1958-1960 预热期（Burn-in）
SECINFO_START = "1950-01-01"     # CRSP 证券属性区间起点
END_DATE = "2025-12-31"

COMP_FILTER_Q = (
    "indfmt = 'INDL' AND datafmt = 'STD' AND popsrc = 'D' AND consol = 'C' "
    "AND (curcdq = 'USD' OR (curcdq IS NULL AND fic = 'USA'))"
)
COMP_FILTER_A = (
    "indfmt = 'INDL' AND datafmt = 'STD' AND popsrc = 'D' AND consol = 'C' "
    "AND (curcd = 'USD' OR (curcd IS NULL AND fic = 'USA'))"
)


SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
MANIFEST = RAW_DIR / "_manifest.json"
PARAMS = {"comp_start": COMP_START_DATE, "end": END_DATE, "secinfo_start": SECINFO_START,
          "filter_q": COMP_FILTER_Q, "filter_a": COMP_FILTER_A}
_saved = {}


def save(df, name, t0):
    path = RAW_DIR / f"{name}.parquet"
    tmp = RAW_DIR / f"{name}.parquet.tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    # 逐表记录实际下载它的脚本版本和参数：部分重下时，其余旧表保留各自原来的记录
    _saved[name] = {
        "rows": len(df), "cols": df.shape[1],
        "written_at": datetime.now().isoformat(timespec="seconds"),
        "script_sha": SCRIPT_SHA, "params": PARAMS,
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    write_manifest()   # 每存一张表就更新清单，中途中断也不丢记录
    print(f"    -> {name}.parquet  {len(df):,} 行  {time.time() - t0:.1f} 秒  {path.stat().st_size / 1e6:.1f} MB")


def load_manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}


def write_manifest():
    """逐表记录下载版本，便于日后判断各原始文件是否来自同一套逻辑。"""
    tables = load_manifest().get("tables", {})
    tables.update(_saved)
    MANIFEST.write_text(json.dumps({"tables": tables}, ensure_ascii=False, indent=2), encoding="utf-8")


def warn_if_stale():
    """逐表检查已有文件的下载口径。

    查询参数（区间、筛选条件）不同或文件被替换过：直接中止，因为续传会跳过这些表，新旧口径会混在一起。
    只是脚本版本不同（参数一致）：仅提示。
    """
    tables = load_manifest().get("tables", {})
    warned, blocked = False, []
    for f in sorted(RAW_DIR.glob("*.parquet")):
        rec = tables.get(f.stem)
        msg = None
        if rec is None:
            msg = "没有下载版本记录"
        elif rec.get("file_sha256") and rec["file_sha256"] != hashlib.sha256(f.read_bytes()).hexdigest():
            msg = "与清单记录的文件哈希不符（文件在脚本外被替换过）"
            blocked.append(f.name)
        elif rec.get("params") != PARAMS:
            msg = f"的下载参数与当前不同：{rec.get('params')}"
            blocked.append(f.name)
        elif rec.get("script_sha") in ("backfilled", "external"):
            msg = None   # 补录或外部提供的文件（见清单 note），参数一致即视为同一口径
        elif rec.get("script_sha") != SCRIPT_SHA:
            msg = f"由脚本版本 {rec.get('script_sha')} 下载，当前为 {SCRIPT_SHA}"
        if msg:
            print(f"    !! {f.name} {msg}")
            warned = True
    if blocked:
        sys.exit(f"以上 {len(blocked)} 个文件与当前下载口径不一致，续传会混用新旧数据。"
                 "请删除这些文件（或换一个空的 raw 目录）后再运行。")
    if warned:
        print("       如需按当前口径重新下载，请先删除 raw/ 下对应的 parquet 文件")


def exists(name):
    return (RAW_DIR / f"{name}.parquet").exists()


def main(ext_conn=None, close_conn=True):
    RAW_DIR.mkdir(exist_ok=True)
    warn_if_stale()
    conn = ext_conn if ext_conn is not None else connect()
    print(f">>> 下载 IPCA 原始数据，区间 {COMP_START_DATE} 至 {END_DATE}")
    print(f"    输出目录：{RAW_DIR}")

    # ---------------- 1. Compustat 季度财报 ----------------
    if exists("comp_fundq"):
        print(">>> [1/11] comp_fundq 已存在，跳过")
    else:
        print(">>> [1/11] 下载 Compustat 季度财报 comp.fundq（1961 起点全覆盖，USD 口径）...")
        t0 = time.time()
        sql = f"""
        SELECT gvkey, datadate, fyearq, fqtr, fyr, datacqtr, datafqtr, rdq,
               cusip, tic, conm, curcdq, fic,
               atq, ceqq, seqq, ltq, pstkq, pstkrq, mibq, txditcq, txdbq,
               cheq, rectq, invtq, actq, lctq, txpq, dlcq, dlttq, ppegtq, ppentq,
               saleq, revtq, cogsq, xsgaq, xrdq, oibdpq, dpq, xintq, ibq, niq,
               oancfy, capxy, dvy, saley, cogsy, niy,
               cshoq, prccq, ajexq, dvpsxq
        FROM comp.fundq
        WHERE datadate BETWEEN %(start)s AND %(end)s AND {COMP_FILTER_Q}
        ORDER BY gvkey, datadate
        """
        df = query(conn, sql, {"start": COMP_START_DATE, "end": END_DATE})
        for c in ("rdq", "datadate"):
            df[c] = pd.to_datetime(df[c])
        save(df, "comp_fundq", t0)
        print(f"        最早 {df['datadate'].min():%Y-%m-%d}，公司数 {df['gvkey'].nunique():,}，"
              f"cusip 缺失 {df['cusip'].isna().mean():.1%}，rdq 缺失 {df['rdq'].isna().mean():.1%}")

    # ---------------- 2. Compustat 年度财报 ----------------
    if exists("comp_funda"):
        print(">>> [2/11] comp_funda 已存在，跳过")
    else:
        print(">>> [2/11] 下载 Compustat 年度财报 comp.funda（1958 起，USD 口径）...")
        t0 = time.time()
        sql = f"""
        SELECT gvkey, datadate, fyear, fyr, pdate, fdate,
               cusip, tic, conm, curcd, fic, sich,
               at, ceq, seq, lt, mib, pstk, pstkrv, pstkl, txditc, txdb, tstk,
               che, invt, act, lct, txp, dlc, dltt, ppegt, ppent,
               sale, revt, cogs, xsga, xrd, oibdp, oiadp, dp, xint, ib, ni,
               oancf, capx, dvc, dvp,
               csho, prcc_f, ajex
        FROM comp.funda
        WHERE datadate BETWEEN %(start)s AND %(end)s AND {COMP_FILTER_A}
        ORDER BY gvkey, datadate
        """
        df = query(conn, sql, {"start": COMP_START_DATE, "end": END_DATE})
        for c in ("datadate", "pdate", "fdate"):
            df[c] = pd.to_datetime(df[c])
        save(df, "comp_funda", t0)
        print(f"        最早 {df['datadate'].min():%Y-%m-%d}，公司数 {df['gvkey'].nunique():,}，"
              f"cusip 缺失 {df['cusip'].isna().mean():.1%}")

    # ---------------- 3. Compustat 公司静态信息 ----------------
    if exists("comp_company"):
        print(">>> [3/11] comp_company 已存在，跳过")
    else:
        print(">>> [3/11] 下载公司静态信息 comp.company...")
        t0 = time.time()
        df = query(conn, "SELECT gvkey, conm, sic, naics, fyrc, fic, ipodate, state, costat FROM comp.company")
        save(df, "comp_company", t0)

    # ---------------- 4. Compustat 证券表 ----------------
    if exists("comp_security"):
        print(">>> [4/11] comp_security 已存在，跳过")
    else:
        print(">>> [4/11] 下载证券属性表 comp.security...")
        t0 = time.time()
        sql = """
        SELECT gvkey, iid, tic, cusip, tpci, exchg, excntry, secstat, dldtei, isin, sedol
        FROM comp.security
        ORDER BY gvkey, iid
        """
        df = query(conn, sql)
        df["dldtei"] = pd.to_datetime(df["dldtei"])
        save(df, "comp_security", t0)

    # ---------------- 5. Compustat 证券属性变更表（主证券、交易所等） ----------------
    if exists("comp_sec_history"):
        print(">>> [5/11] comp_sec_history 已存在，跳过")
    else:
        print(">>> [5/11] 下载历史证券标识变更表 comp.sec_history...")
        t0 = time.time()
        sql = """
        SELECT gvkey, iid, item, itemvalue, effdate, thrudate
        FROM comp.sec_history
        ORDER BY gvkey, iid, effdate
        """
        df = query(conn, sql)
        for c in ("effdate", "thrudate"):
            df[c] = pd.to_datetime(df[c])
        save(df, "comp_sec_history", t0)
        print(f"        item 类型分布：{df['item'].value_counts().to_dict()}")

    # ---------------- 6. Compustat 名称表 ----------------
    if exists("comp_names"):
        print(">>> [6/11] comp_names 已存在，跳过")
    else:
        print(">>> [6/11] 下载公司名称与区间表 comp.names...")
        t0 = time.time()
        df = query(conn, "SELECT gvkey, conm, tic, cusip, cik, sic, naics, year1, year2 FROM comp.names")
        save(df, "comp_names", t0)

    # ---------------- 7. CRSP 证券属性 ----------------
    if exists("crsp_secinfo"):
        print(">>> [7/11] crsp_secinfo 已存在，跳过")
    else:
        print(">>> [7/11] 下载 CRSP 证券属性 crsp.stksecurityinfohist（1950 起）...")
        t0 = time.time()
        sql = """
        SELECT permno::int AS permno, permco::int AS permco,
               secinfostartdt, secinfoenddt, securitybegdt, securityenddt,
               cusip, cusip9, hdrcusip, ticker, tradingsymbol,
               primaryexch, conditionaltype, tradingstatusflg,
               sharetype, securitytype, securitysubtype, issuertype, usincflg,
               siccd::int AS siccd, naics, securitynm
        FROM crsp.stksecurityinfohist
        WHERE secinfoenddt >= %(start)s
        ORDER BY permno, secinfostartdt
        """
        df = query(conn, sql, {"start": SECINFO_START})
        for c in ("secinfostartdt", "secinfoenddt", "securitybegdt", "securityenddt"):
            df[c] = pd.to_datetime(df[c])
        save(df, "crsp_secinfo", t0)
        print(f"        股票数 {df['permno'].nunique():,}，公司数 {df['permco'].nunique():,}，"
              f"cusip 缺失 {df['cusip'].isna().mean():.1%}")

    # ---------------- 8. CRSP 市场指数 ----------------
    if exists("crsp_dsi"):
        print(">>> [8/11] crsp_dsi 已存在，跳过")
    else:
        print(">>> [8/11] 下载 CRSP 市场指数 crsp.dsi...")
        t0 = time.time()
        df = query(
            conn,
            "SELECT date, vwretd::float8 AS vwretd, vwretx::float8 AS vwretx, "
            "ewretd::float8 AS ewretd, ewretx::float8 AS ewretx, sprtrn::float8 AS sprtrn, "
            "spindx::float8 AS spindx, totval::float8 AS totval, totcnt::int AS totcnt "
            "FROM crsp.dsi WHERE date BETWEEN %(start)s AND %(end)s ORDER BY date",
            {"start": COMP_START_DATE, "end": END_DATE},
        )
        df["date"] = pd.to_datetime(df["date"])
        save(df, "crsp_dsi", t0)
        print(f"        {df['date'].min():%Y-%m-%d} 至 {df['date'].max():%Y-%m-%d}")

    # ---------------- 9. FF 五因子 + 动量 ----------------
    if exists("ff_fivefactors"):
        print(">>> [9/11] ff_fivefactors 已存在，跳过")
    else:
        print(">>> [9/11] 下载 FF 五因子 ff.fivefactors_daily（float64 小数口径）...")
        t0 = time.time()
        df = query(
            conn,
            "SELECT date, mktrf::float8 AS mktrf, smb::float8 AS smb, hml::float8 AS hml, "
            "rmw::float8 AS rmw, cma::float8 AS cma, rf::float8 AS rf, umd::float8 AS umd "
            "FROM ff.fivefactors_daily WHERE date BETWEEN %(start)s AND %(end)s ORDER BY date",
            {"start": COMP_START_DATE, "end": END_DATE},
        )
        df["date"] = pd.to_datetime(df["date"])
        fcols = ["mktrf", "smb", "hml", "rmw", "cma", "rf", "umd"]
        df[fcols] = df[fcols].astype("float64")
        if df["rf"].abs().max() > 0.01:
            df[fcols] /= 100.0
        df["mkt"] = df["mktrf"] + df["rf"]
        save(df, "ff_fivefactors", t0)
        print(f"        {df['date'].min():%Y-%m-%d} 至 {df['date'].max():%Y-%m-%d}，共 {len(df):,} 行")

    # ---------------- 10. Compustat 历史 CUSIP（建链接表用） ----------------
    if exists("comp_sec_idhist"):
        print(">>> [10/11] comp_sec_idhist 已存在，跳过")
    else:
        print(">>> [10/11] 下载历史 CUSIP comp.sec_idhist...")
        t0 = time.time()
        df = query(
            conn,
            "SELECT gvkey, iid, itemvalue AS cusip, efffrom AS effdate, effthru AS thrudate "
            "FROM comp.sec_idhist WHERE item = 'CUSIP'",
        )
        if df.empty:
            # 2026-11-28 实测：同一账号有时返回 0 行（不报错），疑为 WRDS 刷新该表期间。
            # 空结果不落盘，否则以后会一直跳过、链接表悄悄退回只用当前 CUSIP
            print("    !! comp.sec_idhist 返回 0 行，未保存。稍后重新运行本脚本再试；"
                  "在此之前 02_build_link.py 只能用当前 CUSIP，会打印警告。")
        else:
            for c in ("effdate", "thrudate"):
                df[c] = pd.to_datetime(df[c]).dt.date
            save(df, "comp_sec_idhist", t0)
            print(f"        {df['gvkey'].nunique():,} 个 gvkey")

    # ---------------- 11. CRSP CIZ 日指数（旧版 crsp.dsi 只更新到 2024-12-31） ----------------
    if exists("crsp_dsi_ciz"):
        print(">>> [11/11] crsp_dsi_ciz 已存在，跳过")
    else:
        print(">>> [11/11] 下载 CRSP CIZ 日指数 crsp.wrds_dailyindexret_query...")
        t0 = time.time()
        df = query(
            conn,
            "SELECT dlycaldt AS date, vwretd::float8 AS vwretd, vwretx::float8 AS vwretx, "
            "ewretd::float8 AS ewretd, ewretx::float8 AS ewretx, sprtrn::float8 AS sprtrn, "
            "spindx::float8 AS spindx "
            "FROM crsp.wrds_dailyindexret_query WHERE dlycaldt BETWEEN %(start)s AND %(end)s ORDER BY dlycaldt",
            {"start": COMP_START_DATE, "end": END_DATE},
        )
        if df.empty:
            print("    !! CIZ 日指数返回 0 行，未保存。")
        else:
            df["date"] = pd.to_datetime(df["date"])
            if df["date"].duplicated().any():
                raise ValueError("CIZ 日指数日期重复")
            save(df, "crsp_dsi_ciz", t0)
            print(f"        {df['date'].min():%Y-%m-%d} 至 {df['date'].max():%Y-%m-%d}，共 {len(df):,} 行")

    if close_conn:
        conn.close()
    if _saved:
        write_manifest()
    print(">>> 全部完成。")


if __name__ == "__main__":
    main()
