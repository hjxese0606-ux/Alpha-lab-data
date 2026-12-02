"""
IPCA 数据准备的公共模块：WRDS 连接与查询。

连接方式与车库根目录的 DataExtraction.py 相同：
    - 环境变量 WRDS_USER / WRDS_PASSWORD，未设置密码时提示输入
    - 经本机 HTTP 代理转发出国（PROXY），不用代理时改为 None
    - 开启 Duo 的账号每次新建连接需要在手机上批准一次推送
"""

import getpass
import os
import socket
import sys
import threading

import pandas as pd
import psycopg2

WRDS_USER = os.environ.get("WRDS_USER", "你的WRDS用户名")
WRDS_HOST = "wrds-pgdata.wharton.upenn.edu"
WRDS_PORT = 9737
PROXY = os.environ.get("WRDS_PROXY", "127.0.0.1:7897")
STATEMENT_TIMEOUT = "1800s"  # 单条查询最长 30 分钟，下载大表时需要


def _start_proxy_tunnel(proxy):
    """在本机开一个端口，把连到这个端口的连接经 HTTP 代理转发到 WRDS，返回本机端口号。"""
    host, port = proxy.rsplit(":", 1)
    proxy_addr = (host, int(port))
    try:
        socket.create_connection(proxy_addr, timeout=5).close()
    except OSError:
        sys.exit(f"连不上代理 {proxy}：请确认代理软件已打开，或把 PROXY 改为 None。")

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
            if b" 200 " not in resp.split(b"\r\n", 1)[0]:
                raise OSError(resp.split(b"\r\n", 1)[0].decode(errors="replace"))
        except OSError as e:
            print(f"    !! 代理转发建立失败：{e}")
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


def connect(verbose=True):
    """建立一条 WRDS 连接。开启了 Duo 的账号需要在手机上批准推送。"""
    if WRDS_USER == "你的WRDS用户名":
        sys.exit("请先设置环境变量 WRDS_USER，或在脚本中填写用户名。")
    password = os.environ.get("WRDS_PASSWORD") or getpass.getpass(f"请输入用户 {WRDS_USER} 的 WRDS 密码: ")

    target = {"host": WRDS_HOST, "port": WRDS_PORT}
    if PROXY:
        target = {"host": WRDS_HOST, "hostaddr": "127.0.0.1", "port": _start_proxy_tunnel(PROXY)}

    if verbose:
        print(f"    正在连接 {WRDS_HOST}...（如开启了 Duo，请在手机上批准推送）")
    conn = psycopg2.connect(
        **target,
        dbname="wrds",
        user=WRDS_USER,
        password=password,
        sslmode="require",
        connect_timeout=180,
        keepalives=1,
        keepalives_idle=30,
        keepalives_interval=10,
        keepalives_count=5,
        application_name="IPCA_prep",
    )
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(f"SET statement_timeout = '{STATEMENT_TIMEOUT}'")
    if verbose:
        print("    连接成功。")
    return conn


def query(conn, sql, params=None):
    """执行一条查询，返回 DataFrame。"""
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[d[0] for d in cur.description])
