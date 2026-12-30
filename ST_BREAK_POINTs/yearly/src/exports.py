from __future__ import annotations
import io
import zipfile
import pandas as pd


def build_run_zip(
    csv_frames: dict[str, pd.DataFrame],
    metadata_csv_df: pd.DataFrame,
    metadata_json: str,
) -> bytes:
    """各種CSVと実行条件メタデータを1つのZIPにまとめる。"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("run_metadata.csv", metadata_csv_df.to_csv(index=False).encode("utf-8-sig"))
        zf.writestr("run_metadata.json", metadata_json.encode("utf-8"))

        for filename, df in csv_frames.items():
            if df is None or df.empty:
                continue
            safe_name = filename if filename.endswith(".csv") else f"{filename}.csv"
            zf.writestr(safe_name, df.to_csv(index=False).encode("utf-8-sig"))
    buf.seek(0)
    return buf.getvalue()