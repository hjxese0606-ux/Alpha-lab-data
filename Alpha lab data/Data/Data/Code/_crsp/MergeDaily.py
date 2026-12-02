"""
把 DataExtraction.py 生成的逐年日频文件 crsp_clean_daily/*.parquet 合并成一个文件 crsp_clean_daily.parquet.

做法:用 pyarrow 逐个文件,逐个 row group 读入后直接写出,内存中同一时间只有一小块数据(几百 MB),
      不需要把 3,000 多万行一次性读进内存.各年文件的字段类型统一转换为第一个文件的类型.
顺序:按年份依次写入,每年内部按 (permno, date) 排序,与原文件一致.
校验:写完临时文件后核对总行数与各年行数之和一致,一致才替换成品.
读取:pd.read_parquet("crsp_clean_daily.parquet")                          # 全部读入,需 10~12 GB 内存
      pd.read_parquet("crsp_clean_daily.parquet", columns=["permno", "date", "tot_ret"])  # 只读需要的列,快且省内存
"""

import time
from pathlib import Path

import pyarrow.parquet as pq
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "crsp_clean_daily"
OUTPUT_PATH = BASE_DIR / "crsp_clean_daily.parquet"

t0 = time.time()
files = sorted(INPUT_DIR.glob("*.parquet"))
if not files:
    raise SystemExit(f"{INPUT_DIR}/ 下没有 parquet 文件,请先运行 DataExtraction.py.")

schema = pq.read_schema(files[0])
expected_rows = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
print(f">>> 共 {len(files)} 个文件({files[0].stem} ~ {files[-1].stem}),合计 {expected_rows:,} 行,开始合并...")

# 先写临时文件再改名:合并中途中断不会留下不完整的输出文件
tmp_path = OUTPUT_PATH.with_name(OUTPUT_PATH.name + ".tmp")
with pq.ParquetWriter(tmp_path, schema, compression="zstd") as writer:
    for f in tqdm(files, desc="    合并进度", unit="年"):
        pf = pq.ParquetFile(f)
        for i in range(pf.num_row_groups):
            writer.write_table(pf.read_row_group(i).cast(schema))

# 先核对行数再替换成品：行数不对时保留原来的合并文件，并删掉临时文件
written_rows = pq.ParquetFile(tmp_path).metadata.num_rows
if written_rows != expected_rows:
    tmp_path.unlink()
    raise SystemExit(f"行数不一致:应为 {expected_rows:,} 行,实际写入 {written_rows:,} 行.原合并文件未改动.")
tmp_path.replace(OUTPUT_PATH)
print(
    f">>> 完成!共 {written_rows:,} 行,文件大小 {OUTPUT_PATH.stat().st_size / 1e9:.2f} GB,"
    f"耗时 {time.time() - t0:.1f} 秒,已存至 {OUTPUT_PATH}"
)
