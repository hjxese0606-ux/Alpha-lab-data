r"""
从 WRDS 拉取 CRSP 美股日频数据(CIZ / v2 格式),清洗后存为 parquet,用于日频/月频资产定价与策略回测.
(月频直接拉取版本见 DataExtraction_monthly.py)

样本:1958-01 至 2026-12(实际截止到 WRDS 已更新的最新月份,运行时会打印出来)
输出:crsp_clean_daily/ 文件夹,每年一个 parquet 文件(1958.parquet, 1959.parquet ...).
      长表,每行 = 一只股票一个交易日.读取方式:
          pd.read_parquet("crsp_clean_daily")               # 全部年份
          pd.read_parquet("crsp_clean_daily/2020.parquet")  # 单独一年
      ff_factors_daily.parquet:Fama-French 日频因子,用作回测基准.每行 = 一个交易日
      合并成单个文件见 MergeDaily.py

------------------------------------------------------------------
一,用到的四张表(旧版 SIZ 表 crsp.dsf 等在 2024-12 之后不再更新,所以用 CIZ)
    crsp.dsf_v2               日频行情:价格,开高低收,收益,成交量,股本,复权因子.每行 = 一只股票一个交易日
    crsp.stksecurityinfohist  证券属性的历史记录:交易所,股票类型,ticker,permco,siccd,上市首日等.
                              每行 = 一段属性不变的时间区间 [secinfostartdt, secinfoenddt]
    crsp.stkdelists           退市事件:退市日期,退市收益,退市原因.每行 = 一次退市
    ff.factors_daily          Fama-French 日频因子:mktrf,smb,hml,umd,无风险利率 rf.每行 = 一个交易日

二,股票池(在服务器端筛选,对应旧版 shrcd in (10, 11) 且 exchcd in (1, 2, 3))
    sharetype = 'NS',securitytype = 'EQTY',securitysubtype = 'COM'   普通股,无特殊股份类型
    issuertype in ('ACOR', 'CORP')                                    发行人类型为公司
    usincflg = 'Y'                                                    美国注册公司(排除旧版 shrcd = 12)
    primaryexch in ('N', 'A', 'Q')                                    NYSE / AMEX / NASDAQ
    conditionaltype = 'RW'                                            正常交易,排除 when-issued(旧版 exchcd 31/32/33)
    tradingstatusflg = 'A'                                            只保留活跃交易状态(排除停牌,暂停等)
    某个交易日落在一条满足以上条件的属性记录区间内,才保留当天的行情.
    若同一天有多条满足条件的记录,取开始日期最晚的一条(SQL 中的 DISTINCT ON).

三,输出字段
    permno          CRSP 永久证券代码(比 ticker 可靠:ticker 会变更,也会被其他公司重复使用)
    permco          CRSP 永久公司代码(同一家公司的 A/B 多类股共享同一个 permco)
    date            交易日
    ticker          当天的股票代码
    primaryexch     主交易所 N / A / Q;exchcd 为对应的旧版代码 1 = NYSE,2 = AMEX,3 = NASDAQ
    siccd           当天生效的 CRSP 历史四位 SIC 行业代码(无前视偏差)
    securitybegdt   该证券在 CRSP 的首次记录起始日(可用于过滤上市不足 N 日的新股)
    prcflg          价格类型:TR = 当天有成交,prc 为收盘价;BA = 当天无成交,prc 为收盘买卖报价的均值
    prc             收盘价(美元,未复权)
    open/high/low/close   开盘价,最高价,最低价,收盘价(美元,未复权).无成交日(prcflg = BA)为缺失;
                          原始记录 high < low 的少数行(1958-1991 年),high 和 low 置为缺失
    cfacpr/cfacshr        CRSP 累计价格/股数复权因子(dlycumfacpr / dlycumfacshr),以该股票最后一个交易日为基准(= 1)
    adjprc/adjopen/adjhigh/adjlow/adjclose   复权价格 = 未复权价格 / cfacpr,可跨拆股比较价格水平
    ret             CRSP 日收益(含分红再投资,已处理拆股等公司行为)
    delret          退市收益,只出现在退市前最后一个交易日(规则见第四部分)
    delret_imputed  True = 该行 delret 是补的 -0.30(业绩原因退市且 CRSP 无退市收益);False = CRSP 原值或无退市
    tot_ret         含退市收益的总收益,回测用这一列
    rf              当日无风险利率(ff.factors_daily 的一个月期国债利率,日化)
    exret           超额收益 = tot_ret - rf
    vol             成交量(股,CRSP 原值)
    turnover        换手率 = vol / NASDAQ 调整系数 / (shrout * 1000).2004 年前 NASDAQ 成交量存在交易商间重复计数,
                    按 Gao & Ritter (2010) 调整:2001-02 前除以 2.0,2001-02 至 2001-12 除以 1.8,2002-2003 除以 1.6
    shrout          流通股数(千股)
    mktcap          单证券当日市值 = prc * shrout(千美元)
    permco_mktcap   公司级当日总市值 = 同一 permco 下所有池内普通股 mktcap 之和(千美元,与 Compustat 合并算 B/M 等比率时使用)
    mvel1           单证券上一交易日市值(百万美元),用作组合市值加权的权重(规则见第五部分).可能缺失,市值加权前需先过滤
    所有价格 <= 0 一律视为缺失,因此不会出现市值为 0 的观测.
"""

import getpass
import hashlib
import io
import json
import os
import socket
import sys
import threading
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
from tqdm import tqdm

# ==========================================
# 参数
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
WRDS_USER = os.environ.get("WRDS_USER", "你的WRDS用户名")
WRDS_HOST = "wrds-pgdata.wharton.upenn.edu"
WRDS_PORT = 9737
PROXY = os.environ.get("WRDS_PROXY", "127.0.0.1:7897")
SAMPLE_START = date(1958, 1, 1)
DOWNLOAD_START = date(1957, 12, 1)  # 比样本早一个月,用于计算 1958 年第一个交易日的滞后市值
END_DATE = date(2026, 12, 31)
MAX_RETRIES = 3  # 每月下载因网络问题失败时的最大尝试次数
DELIST_MATCH_DAYS = 365  # 退市收益最多往前匹配多少个自然日.破产重整/监管调查常先长期停牌再正式退市,31 天会漏掉这类事件
STATEMENT_TIMEOUT = "1800s"
RAW_DIR = BASE_DIR / "crsp_daily_raw"  # 原始数据,每月一个文件,用于断点续传
OUTPUT_DIR = BASE_DIR / "crsp_clean_daily"  # 清洗后数据,每年一个文件
FF_OUTPUT_PATH = BASE_DIR / "ff_factors_daily.parquet"  # Fama-French 日频因子

REQUIRED_COLUMNS = {
    "crsp.dsf_v2": [
        "permno", "dlycaldt", "dlyprc", "dlyprcflg", "dlyopen", "dlyhigh", "dlylow", "dlyclose",
        "dlyret", "dlyvol", "shrout", "dlydelflg", "dlycumfacpr", "dlycumfacshr",
    ],
    "crsp.stksecurityinfohist": [
        "permno", "permco", "secinfostartdt", "secinfoenddt", "securitybegdt", "siccd",
        "ticker", "primaryexch", "conditionaltype", "tradingstatusflg",
        "sharetype", "securitytype", "securitysubtype", "usincflg", "issuertype",
    ],
    "crsp.stkdelists": [
        "permno", "delistingdt", "delret", "delactiontype", "delstatustype", "delreasontype", "delpaymenttype",
    ],
    "ff.factors_daily": ["date", "mktrf", "smb", "hml", "umd", "rf"],
}

BAD_DELIST_REASONS = [
    "UNAV",   # 原因不明(旧版 500)
    "MVOT",   # 转至场外交易 OTC
    "MTMK",   # 做市商不足
    "SHLD",   # 股东人数不足
    "LP",     # 股价过低
    "INSC",   # 资本不足
    "INSF",   # 流通股不足
    "CORQ",   # 公司申请
    "DERE",   # 注销登记
    "BKPY",   # 破产
    "OFFRE",  # 发行撤销
    "DELQ",   # 未按时提交报告或缴费
    "FARG",   # 未能注册
    "EQRQ",   # 不满足权益要求
    "DEEX",   # 豁免申请被拒
    "FING",   # 不满足财务标准
]

SQL_DAILY = """
COPY (
    SELECT DISTINCT ON (dsf.permno, dsf.dlycaldt)
           dsf.permno::int  AS permno,
           dsf.dlycaldt     AS date,
           ssih.ticker,
           ssih.primaryexch,
           dsf.dlyprcflg    AS prcflg,
           dsf.dlyprc       AS prc,
           dsf.dlyopen      AS open,
           dsf.dlyhigh      AS high,
           dsf.dlylow       AS low,
           dsf.dlyclose     AS close,
           dsf.dlyret       AS ret,
           dsf.dlyvol       AS vol,
           dsf.shrout,
           dsf.dlydelflg    AS delflg
    FROM crsp.dsf_v2 AS dsf
    JOIN crsp.stksecurityinfohist AS ssih
      ON  ssih.permno = dsf.permno
      AND dsf.dlycaldt BETWEEN ssih.secinfostartdt AND ssih.secinfoenddt
    WHERE dsf.dlycaldt BETWEEN %(start)s AND %(end)s
      AND ssih.sharetype = 'NS'
      AND ssih.securitytype = 'EQTY'
      AND ssih.securitysubtype = 'COM'
      AND ssih.usincflg = 'Y'
      AND ssih.issuertype IN ('ACOR', 'CORP')
      AND ssih.primaryexch IN ('N', 'A', 'Q')
      AND ssih.conditionaltype = 'RW'
      AND ssih.tradingstatusflg = 'A'
    ORDER BY dsf.permno, dsf.dlycaldt, ssih.secinfostartdt DESC
) TO STDOUT WITH (FORMAT csv, HEADER true)
"""
RAW_DTYPES = {
    "permno": "int64", "ticker": "string", "primaryexch": "string", "prcflg": "string",
    "prc": "float64", "open": "float64", "high": "float64", "low": "float64", "close": "float64",
    "ret": "float64", "vol": "float64", "shrout": "float64", "delflg": "string",
}

SQL_CUMFAC = """
SELECT permno::int AS permno, dlycaldt AS date,
       dlycumfacpr::float8 AS cfacpr, dlycumfacshr::float8 AS cfacshr
FROM (
    SELECT permno, dlycaldt, dlycumfacpr, dlycumfacshr,
           lag(dlycumfacpr)  OVER w AS prev_pr,
           lag(dlycumfacshr) OVER w AS prev_shr,
           row_number()      OVER w AS rn
    FROM crsp.dsf_v2
    WHERE dlycaldt BETWEEN %(start)s AND %(end)s
    WINDOW w AS (PARTITION BY permno ORDER BY dlycaldt)
) AS t
WHERE rn = 1 OR dlycumfacpr IS DISTINCT FROM prev_pr OR dlycumfacshr IS DISTINCT FROM prev_shr
"""


def start_proxy_tunnel(proxy):
    """在本机开一个端口,把连到这个端口的连接经 HTTP 代理(CONNECT 方法)转发到 WRDS,返回本机端口号."""
    host, port = proxy.rsplit(":", 1)
    proxy_addr = (host, int(port))
    try:
        socket.create_connection(proxy_addr, timeout=5).close()
    except OSError:
        sys.exit(f"连不上代理 {proxy}:请确认代理软件已打开且端口正确,或把 PROXY 改为 None 直连.")

    def pipe(src, dst):
        try:
            while data := src.recv(65536):
                dst.sendall(data)
        except OSError:
            pass
        finally:
            src.close()
            dst.close()

    def handle(client):
        upstream = None
        try:
            upstream = socket.create_connection(proxy_addr, timeout=30)
            dest = f"{WRDS_HOST}:{WRDS_PORT}"
            upstream.sendall(f"CONNECT {dest} HTTP/1.1\r\nHost: {dest}\r\n\r\n".encode())
            resp = b""
            while b"\r\n\r\n" not in resp:
                chunk = upstream.recv(4096)
                if not chunk:
                    raise OSError("代理提前关闭了连接")
                resp += chunk
            status = resp.split(b"\r\n", 1)[0]
            if b" 200 " not in status:
                raise OSError(status.decode(errors="replace"))
        except OSError as e:
            tqdm.write(f"    !! 代理转发建立失败:{e}")
            client.close()
            if upstream is not None:
                upstream.close()
            return
        upstream.settimeout(None)
        upstream.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        threading.Thread(target=pipe, args=(client, upstream), daemon=True).start()
        pipe(upstream, client)

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()

    def serve():
        while True:
            client, _ = server.accept()
            threading.Thread(target=handle, args=(client,), daemon=True).start()

    threading.Thread(target=serve, daemon=True).start()
    return server.getsockname()[1]


class ProgressBuffer(io.BytesIO):
    """接收 COPY 输出的内存缓冲区,同时在进度条上实时显示已下载量,网速和首字节等待时间."""

    def __init__(self, bar, label):
        super().__init__()
        self.bar, self.label = bar, label
        self.t0 = time.time()
        self.ttfb = None
        self.last_show = 0.0
        bar.set_postfix_str(f"{label} 等待服务器响应...")

    def write(self, b):
        n = super().write(b)
        now = time.time()
        if self.ttfb is None:
            self.ttfb = now - self.t0
        if now - self.last_show > 0.5:
            self.last_show = now
            size = self.tell()
            speed = size / max(now - self.t0 - self.ttfb, 1e-3) / 1024
            self.bar.set_postfix_str(
                f"{self.label} {size / 1e6:.1f} MB | {speed:.0f} KB/s | 首字节 {self.ttfb:.1f} 秒"
            )
        return n


def main(ext_conn=None):
    t_start = time.time()

    # ==========================================
    # 第一步:连接 WRDS
    # ==========================================
    print(">>> [1/5] 正在准备 WRDS 连接...")
    target = None
    password = None

    def connect():
        nonlocal target, password
        if WRDS_USER == "你的WRDS用户名":
            sys.exit("请先在脚本中填写 WRDS_USER,或设置环境变量 WRDS_USER.")
        if password is None:
            password = os.environ.get("WRDS_PASSWORD") or getpass.getpass(f"请输入用户 {WRDS_USER} 的 WRDS 密码: ")
        if target is None:
            if PROXY:
                target = {"host": WRDS_HOST, "hostaddr": "127.0.0.1", "port": start_proxy_tunnel(PROXY)}
                print(f"    经代理 {PROXY} 转发连接.")
            else:
                target = {"host": WRDS_HOST, "port": WRDS_PORT}
                print("    直连(未使用代理).")
        tqdm.write(f"    正在连接 {WRDS_HOST}:{WRDS_PORT} ...(如开启了 Duo,请在手机上批准推送)")
        t0 = time.time()
        c = psycopg2.connect(
            **target,
            dbname="wrds",
            user=WRDS_USER,
            password=password,
            sslmode="require",
            connect_timeout=90,
            keepalives=1,
            keepalives_idle=30,
            keepalives_interval=10,
            keepalives_count=5,
            application_name="DataExtraction.py",
        )
        c.autocommit = True
        with c.cursor() as cur:
            cur.execute(f"SET statement_timeout = '{STATEMENT_TIMEOUT}'")
        tqdm.write(f"    连接成功,耗时 {time.time() - t0:.1f} 秒.")
        return c

    if ext_conn is not None and not ext_conn.closed:
        conn = ext_conn
        with conn.cursor() as cur:
            cur.execute(f"SET statement_timeout = '{STATEMENT_TIMEOUT}'")
        print("    复用现有 WRDS 连接.")
    else:
        try:
            conn = connect()
        except psycopg2.OperationalError as e:
            sys.exit(
                f"连接失败:{str(e).strip()}\n"
                "常见原因:\n"
                "  1) 用户名或密码错误\n"
                "  2) Duo 推送未及时批准\n"
                "  3) 网络或代理问题:检查代理软件端口,或把 PROXY 改为 None 直连"
            )

    def run_with_retry(desc, fn):
        nonlocal conn
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                if conn is None or conn.closed:
                    conn = connect()
                return fn()
            except (psycopg2.OperationalError, psycopg2.InterfaceError) as e:
                tqdm.write(f"    !! {desc} 第 {attempt}/{MAX_RETRIES} 次尝试失败:{str(e).strip()}")
                if attempt == MAX_RETRIES:
                    raise
                if conn is not None:
                    try:
                        conn.close()
                    except psycopg2.Error:
                        pass
                conn = None
                tqdm.write(f"    {10 * attempt} 秒后重连重试...")
                time.sleep(10 * attempt)

    def query_df(sql, params=None):
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return pd.DataFrame(cur.fetchall(), columns=[d[0] for d in cur.description])

    # ==========================================
    # 第二步:预检字段,确定下载截止日期
    # ==========================================
    print(">>> [2/5] 正在预检数据表...")
    cols = run_with_retry(
        "字段预检",
        lambda: query_df(
            "SELECT table_schema || '.' || table_name AS tbl, column_name FROM information_schema.columns "
            "WHERE table_schema || '.' || table_name IN %s",
            (tuple(REQUIRED_COLUMNS),),
        ),
    )
    problems = []
    for table, needed in REQUIRED_COLUMNS.items():
        have = set(cols.loc[cols["tbl"] == table, "column_name"])
        if not have:
            problems.append(f"{table} 不存在或无访问权限")
        elif missing := [c for c in needed if c not in have]:
            problems.append(f"{table} 缺少字段 {missing}")
    if problems:
        sys.exit("字段预检未通过:\n  " + "\n  ".join(problems))
    print("    字段预检通过.")

    latest = run_with_retry(
        "查询最新日期", lambda: query_df("SELECT max(dlycaldt) AS d FROM crsp.dsf_v2")
    ).iloc[0, 0]
    last_date = min(END_DATE, pd.Timestamp(latest).date())
    print(f"    WRDS 最新数据日期:{latest},本次下载截止到 {last_date}.")

    # ==========================================
    # 第三步:拉取辅助表:退市事件,证券元数据(permco/siccd),FF 因子,复权因子
    # ==========================================
    print(">>> [3/5] 正在拉取退市事件表 (crsp.stkdelists)...")
    t0 = time.time()
    df_delist = run_with_retry(
        "退市事件表",
        lambda: query_df(
            """
            SELECT permno::int AS permno, delistingdt, delret::float8 AS delret,
                   delactiontype, delstatustype, delreasontype, delpaymenttype
            FROM crsp.stkdelists
            WHERE delistingdt BETWEEN %s AND %s
            """,
            (DOWNLOAD_START, last_date),
        ),
    )
    df_delist["delistingdt"] = pd.to_datetime(df_delist["delistingdt"])
    df_delist["delret"] = df_delist["delret"].astype("float64").where(lambda x: x.ge(-1))  # 收益不可能低于 -100%，异常值置空
    print(f"    完成!共 {len(df_delist):,} 条记录,耗时 {time.time() - t0:.1f} 秒.")

    print("    正在拉取证券历史公司代码与行业元数据 (crsp.stksecurityinfohist)...")
    t0 = time.time()
    sec_meta = run_with_retry(
        "证券元数据",
        lambda: query_df(
            """
            SELECT permno::int AS permno, permco::int AS permco,
                   secinfostartdt, siccd::int AS siccd, securitybegdt
            FROM crsp.stksecurityinfohist
            WHERE secinfoenddt >= %s
            ORDER BY permno, secinfostartdt, secinfoenddt
            """,
            (DOWNLOAD_START,),
        ),
    )
    sec_meta["secinfostartdt"] = pd.to_datetime(sec_meta["secinfostartdt"])
    sec_meta["securitybegdt"] = pd.to_datetime(sec_meta["securitybegdt"])
    sec_meta = (
        sec_meta.drop_duplicates(["permno", "secinfostartdt"], keep="last")
        .sort_values("secinfostartdt", ignore_index=True)
    )
    print(f"    完成!共 {len(sec_meta):,} 条属性区间,耗时 {time.time() - t0:.1f} 秒.")

    print("    正在拉取 Fama-French 日频因子 (ff.factors_daily)...")
    ff = run_with_retry(
        "FF 因子",
        lambda: query_df(
            """
            SELECT date, mktrf::float8 AS mktrf, smb::float8 AS smb, hml::float8 AS hml,
                   umd::float8 AS umd, rf::float8 AS rf
            FROM ff.factors_daily
            WHERE date BETWEEN %s AND %s
            ORDER BY date
            """,
            (DOWNLOAD_START, last_date),
        ),
    )
    ff["date"] = pd.to_datetime(ff["date"])
    ff_cols = ["mktrf", "smb", "hml", "umd", "rf"]
    ff[ff_cols] = ff[ff_cols].astype("float64")
    if ff["rf"].abs().max() > 0.01:
        ff[ff_cols] /= 100.0
        print("    FF 因子以百分数存储,已转换为小数.")
    ff["mkt"] = ff["mktrf"] + ff["rf"]
    ff_out = ff[ff["date"] >= pd.Timestamp(SAMPLE_START)].reset_index(drop=True)
    ff_out.to_parquet(FF_OUTPUT_PATH, index=False)
    print(f"    完成!{ff_out['date'].min():%Y-%m-%d} 至 {ff_out['date'].max():%Y-%m-%d},共 {len(ff_out):,} 个交易日,已存至 {FF_OUTPUT_PATH}")

    # 按 10 年为一段拉取复权因子变化点(仅 7 次查询,兼顾服务端窗口排序速度与稳定性)
    decade_starts = list(range((DOWNLOAD_START.year // 10) * 10, last_date.year + 1, 10))
    cumfac_chunks = []
    for ds in tqdm(decade_starts, desc="    复权因子", unit="段", dynamic_ncols=True):
        start = max(date(ds, 1, 1), DOWNLOAD_START)
        end = min(date(ds + 9, 12, 31), last_date)
        cumfac_chunks.append(
            run_with_retry(
                f"{start.year}-{end.year} 复权因子",
                lambda s=start, e=end: query_df(SQL_CUMFAC, {"start": s, "end": e}),
            )
        )
    cumfac = pd.concat(cumfac_chunks, ignore_index=True)
    cumfac["date"] = pd.to_datetime(cumfac["date"])
    cumfac = (
        cumfac.astype({"permno": "int64", "cfacpr": "float64", "cfacshr": "float64"})
        .drop_duplicates(["permno", "date"], keep="last")
        .sort_values("date", ignore_index=True)
    )
    print(f"    复权因子变化点共 {len(cumfac):,} 条.")

    # ==========================================
    # 第四步:按月下载日频行情(断点续传)
    # ==========================================
    print(">>> [4/5] 正在按月下载日频行情 (crsp.dsf_v2 + crsp.stksecurityinfohist)...")
    RAW_DIR.mkdir(exist_ok=True)
    # 原始文件只按“是否存在”续传。记录下载用的 SQL 指纹，SQL 改过后提醒：旧文件是旧口径，需要删除重下
    manifest_path = RAW_DIR / "_manifest.json"
    sql_sha = hashlib.sha256(SQL_DAILY.encode("utf-8")).hexdigest()[:12]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if manifest and manifest.get("sql_sha") != sql_sha:
        print(f"    !! 现有原始文件由另一版 SQL（{manifest.get('sql_sha')}）下载，当前为 {sql_sha}。")
        print("       续传会混用新旧口径；如筛选条件有变，请先清空 crsp_daily_raw/ 再运行。")
    months = pd.period_range(DOWNLOAD_START, last_date, freq="M")
    # 截止日落在月中时，该月文件只下载到截止日，记在清单 partial 里；之后截止日推后要重下这个月
    partial = manifest.get("partial", {})

    def month_end(m):
        return min(m.end_time.date(), last_date)

    todo = [
        m for m in months
        if not (RAW_DIR / f"{m}.parquet").exists()
        or (str(m) in partial and pd.Timestamp(partial[str(m)]).date() < month_end(m))
    ]
    print(f"    共 {len(months)} 个月,之前已下载 {len(months) - len(todo)} 个,本次需下载 {len(todo)} 个.")

    def download_month(month, bar):
        start, end = month.start_time.date(), month_end(month)
        buf = ProgressBuffer(bar, str(month))
        with conn.cursor() as cur:
            cur.copy_expert(cur.mogrify(SQL_DAILY, {"start": start, "end": end}).decode(), buf)
        n_bytes = buf.tell()
        buf.seek(0)
        df_m = pd.read_csv(buf, dtype=RAW_DTYPES, parse_dates=["date"], keep_default_na=False, na_values=[""])
        return df_m, n_bytes

    total_bytes = 0
    t0 = time.time()
    bar = tqdm(todo, desc="    下载进度", unit="月", dynamic_ncols=True)
    for m in bar:
        df_m, n_bytes = run_with_retry(f"{m} 行情", lambda m=m: download_month(m, bar))
        total_bytes += n_bytes
        tmp = RAW_DIR / f"{m}.parquet.tmp"
        df_m.to_parquet(tmp, index=False)
        os.replace(tmp, RAW_DIR / f"{m}.parquet")
        if month_end(m) < m.end_time.date():
            partial[str(m)] = str(month_end(m))
        else:
            partial.pop(str(m), None)
    bar.close()
    conn.close()
    if todo or not manifest:
        # 首次写入清单时，现有文件按当前 SQL 记录（本版之前的文件都是用这一版 SQL 下载的）
        manifest = {
            "sql_sha": sql_sha,
            "download_start": str(DOWNLOAD_START),
            "last_date": str(last_date),
            "n_months": len(list(RAW_DIR.glob("*-*.parquet"))),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "partial": partial,
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if todo:
        print(
            f"    下载完成:{total_bytes / 1e9:.2f} GB,耗时 {(time.time() - t0) / 60:.1f} 分钟,"
            f"平均 {total_bytes / max(time.time() - t0, 1e-3) / 1024:.0f} KB/s."
        )

    # ==========================================
    # 第五步:本地清洗,逐年写入
    # ==========================================
    print(">>> [5/5] 正在本地清洗...")
    # 只读本次日期范围内的月文件，行也截到 last_date（缓存里可能有更晚截止日留下的文件）
    raw_files = [RAW_DIR / f"{m}.parquet" for m in months]

    # 1. 把每个退市事件匹配到"该股票在退市日当天或之前,股票池内的最后一个交易日"
    delist_permnos = df_delist["permno"].unique()

    def trading_days_of_delisted(f):
        k = pd.read_parquet(f, columns=["permno", "date", "delflg"])
        k = k[k["permno"].isin(delist_permnos) & ~k["delflg"].eq("Y").fillna(False)
              & (k["date"] <= pd.Timestamp(last_date))]
        return k[["permno", "date"]]

    keys = pd.concat([trading_days_of_delisted(f) for f in raw_files], ignore_index=True)
    events = pd.merge_asof(
        df_delist[df_delist["permno"].isin(keys["permno"])].sort_values("delistingdt"),
        keys.rename(columns={"date": "match_date"}).sort_values("match_date"),
        left_on="delistingdt",
        right_on="match_date",
        by="permno",
        direction="backward",
        tolerance=pd.Timedelta(days=DELIST_MATCH_DAYS),
    )
    del keys
    in_sample = events["delistingdt"] >= pd.Timestamp(SAMPLE_START)
    matched = events["match_date"].notna()
    print(
        f"    样本内退市事件 {in_sample.sum():,} 个(股票曾在股票池内):匹配到交易日 {(in_sample & matched).sum():,} 个,"
        f"其中恰好在退市日当天 {(in_sample & events['match_date'].eq(events['delistingdt'])).sum():,} 个"
    )
    gap = (events["delistingdt"] - events["match_date"]).dt.days
    print(
        f"    最后交易日距退市日:<=31 天 {(in_sample & (gap <= 31)).sum():,} 个,"
        f"32-180 天 {(in_sample & gap.between(32, 180)).sum():,} 个,181-365 天 {(in_sample & (gap > 180)).sum():,} 个"
    )
    events["bad_delist"] = (
        events["delactiontype"].eq("GDR")
        & events["delpaymenttype"].eq("PRCF")
        & events["delstatustype"].eq("VCL")
        & events["delreasontype"].isin(BAD_DELIST_REASONS)
    )
    # 同一 (permno, 匹配交易日) 有多条退市事件时只保留一条：先取退市日最晚的；
    # 退市日也相同时，优先 CRSP 实际报告了收益的那条，不依赖数据库返回顺序。
    # 同日两条实际收益互相矛盾时无法判断，报错中止
    events = events[matched].copy()
    events["_has_ret"] = events["delret"].notna()
    last_dt = events.groupby(["permno", "match_date"])["delistingdt"].transform("max")
    same_day = events[events["delistingdt"].eq(last_dt)]
    conflict = (
        same_day[same_day["_has_ret"]].groupby(["permno", "delistingdt"])["delret"].nunique().loc[lambda s: s > 1]
    )
    if len(conflict):
        raise SystemExit(f"同一证券同一退市日有互相矛盾的退市收益:{conflict.index.tolist()[:10]}")
    n_older = int((~events["delistingdt"].eq(last_dt)).sum())
    if n_older:
        print(f"    同一最后交易日匹配到多个退市日期:保留最晚的,舍弃较早事件 {n_older:,} 个")
    events = (
        events.sort_values(["delistingdt", "_has_ret"], kind="mergesort")
        .drop_duplicates(["permno", "match_date"], keep="last")
        .rename(columns={"match_date": "date"})[["permno", "date", "delret", "bad_delist"]]
    )

    OUTPUT_DIR.mkdir(exist_ok=True)
    n_rows, n_dropped, n_imputed, n_compounded, n_no_mvel1, n_no_cfac, n_no_rf, n_bad_hl = 0, 0, 0, 0, 0, 0, 0, 0
    all_permnos, first_day, last_day = set(), None, None
    for year in tqdm(range(SAMPLE_START.year, last_date.year + 1), desc="    清洗进度", unit="年", dynamic_ncols=True):
        files = [f for f in raw_files if f.stem.startswith(f"{year}-")]
        if not files:
            continue
        prev_file = RAW_DIR / f"{year - 1}-12.parquet"
        if prev_file.exists():
            files.insert(0, prev_file)
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        df = df[df["date"] <= pd.Timestamp(last_date)]
        if df.empty:
            continue

        # 2. 删除退市后单独的 dlydelflg = 'Y' 行
        df = df[~df["delflg"].eq("Y").fillna(False)]

        # 3. 价格 <= 0 视为缺失;成交量 < 0 视为缺失;计算市值(千美元)和换手率(NASDAQ 按 Gao & Ritter 2010 调整)
        for c in ["prc", "open", "high", "low", "close"]:
            df[c] = df[c].where(df[c] > 0)
        # CRSP 早期少量记录 high < low（疑为原始数据把两者录反，1958-1991 年共 134 行），
        # 无法判断哪个是对的，两者都置为缺失；prc 和收益不受影响
        bad_hl = df["high"] < df["low"]
        df.loc[bad_hl, ["high", "low"]] = np.nan
        n_bad_hl += int((bad_hl & df["date"].dt.year.eq(year)).sum())
        df["vol"] = df["vol"].where(df["vol"] >= 0)
        df["shrout"] = df["shrout"].where(df["shrout"] > 0)
        df["mktcap"] = df["prc"] * df["shrout"]
        nasdaq_div = np.select(
            [df["date"] < "2001-02-01", df["date"] <= "2001-12-31", df["date"] <= "2003-12-31"],
            [2.0, 1.8, 1.6],
            default=1.0,
        )
        vol_div = np.where(df["primaryexch"].eq("Q").to_numpy(dtype=bool, na_value=False), nasdaq_div, 1.0)
        df["turnover"] = df["vol"] / vol_div / (df["shrout"].where(df["shrout"] > 0) * 1000)

        # 4. 滞后市值 mvel1(百万美元),要求上一条记录恰好是全市场的上一个交易日
        df = df.sort_values(["permno", "date"], ignore_index=True)
        days = np.sort(df["date"].unique())
        prev_trading_day = pd.Series(days[:-1], index=days[1:])
        g = df.groupby("permno")
        is_prev_day = g["date"].shift(1) == df["date"].map(prev_trading_day)
        df["mvel1"] = g["mktcap"].shift(1).where(is_prev_day) / 1000.0
        df = df[df["date"].dt.year == year]
        if df.empty:
            continue

        # 4b. 关联 permco,历史 siccd,上市首日 securitybegdt,并汇总同公司多类股总市值 permco_mktcap(千美元)
        df = pd.merge_asof(
            df.sort_values("date"),
            sec_meta,
            left_on="date",
            right_on="secinfostartdt",
            by="permno",
            direction="backward",
        )
        df["permco"] = df["permco"].astype("Int64")
        df["siccd"] = df["siccd"].astype("Int64")
        pco_sum = (
            df.groupby(["permco", "date"], as_index=False)["mktcap"]
            .sum(min_count=1)
            .rename(columns={"mktcap": "permco_mktcap"})
        )
        df = df.merge(pco_sum, on=["permco", "date"], how="left")

        # 5. 合成总收益 tot_ret
        df = df.merge(events, on=["permno", "date"], how="left")
        impute = df["delret"].isna() & df["bad_delist"].eq(True)
        df.loc[impute, "delret"] = -0.30
        # 标记填补值：CRSP 原值也可能恰好等于 -0.30，不能靠数值区分
        df["delret_imputed"] = impute.to_numpy()
        has_delret = df["delret"].notna()
        df["tot_ret"] = np.where(has_delret, (1 + df["ret"].fillna(0)) * (1 + df["delret"]) - 1, df["ret"])

        # 6. 复权因子:向前填充到每个交易日,计算复权价格
        cumfac_sub = cumfac[cumfac["date"] <= pd.Timestamp(year, 12, 31)]
        df = pd.merge_asof(
            df.sort_values("date"),
            cumfac_sub,
            on="date",
            by="permno",
            direction="backward",
        ).sort_values(["permno", "date"], ignore_index=True)
        cfacpr = df["cfacpr"].where(df["cfacpr"] > 0)
        for c in ["prc", "open", "high", "low", "close"]:
            df["adj" + c] = df[c] / cfacpr

        # 7. 无风险利率与超额收益
        df = df.merge(ff[["date", "rf"]], on="date", how="left")
        df["exret"] = df["tot_ret"] - df["rf"]

        # 8. 删除收益缺失的行,写入当年文件(mvel1 缺失的行保留)
        df["exchcd"] = df["primaryexch"].map({"N": 1, "A": 2, "Q": 3}).astype("Int64")
        out = df.dropna(subset=["tot_ret"])[
            [
                "permno", "permco", "date", "ticker", "primaryexch", "exchcd", "siccd", "securitybegdt",
                "prcflg", "prc", "open", "high", "low", "close",
                "cfacpr", "cfacshr", "adjprc", "adjopen", "adjhigh", "adjlow", "adjclose",
                "ret", "delret", "delret_imputed", "tot_ret", "rf", "exret",
                "vol", "turnover", "shrout", "mktcap", "permco_mktcap", "mvel1",
            ]
        ]
        tmp_out = OUTPUT_DIR / f"{year}.parquet.tmp"
        out.to_parquet(tmp_out, index=False)
        os.replace(tmp_out, OUTPUT_DIR / f"{year}.parquet")

        n_rows += len(out)
        n_dropped += len(df) - len(out)
        n_imputed += int(impute.sum())
        n_compounded += int((has_delret & ~impute).sum())
        n_no_mvel1 += int(out["mvel1"].isna().sum())
        n_no_cfac += int(out["cfacpr"].isna().sum())
        n_no_rf += int(out["rf"].isna().sum())
        all_permnos.update(out["permno"].unique())
        if first_day is None:
            first_day = out["date"].min()
        last_day = out["date"].max()

    print(f"    补 -30% 的业绩原因退市:{n_imputed:,} 个;复合 stkdelists 实际退市收益:{n_compounded:,} 个")
    print(f"    原始记录 high < low 共 {n_bad_hl:,} 行,已把这些行的 high/low 置空")
    print(f"    删除 tot_ret 缺失的行:{n_dropped:,} 行;保留但 mvel1 缺失的行:{n_no_mvel1:,} 行")
    print(f"    缺少复权因子的行:{n_no_cfac:,} 行;缺少无风险利率的行:{n_no_rf:,} 行")
    out_size = sum(f.stat().st_size for f in OUTPUT_DIR.glob("*.parquet"))
    print(f">>> 全部完成!总耗时 {(time.time() - t_start) / 60:.1f} 分钟.")
    print(
        f"    共 {n_rows:,} 行,{len(all_permnos):,} 只股票,{first_day:%Y-%m-%d} 至 {last_day:%Y-%m-%d},"
        f"文件已存至 {OUTPUT_DIR}/({out_size / 1e9:.2f} GB)"
    )


if __name__ == "__main__":
    main()
